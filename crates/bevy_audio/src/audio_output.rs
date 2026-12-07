use crate::{
    AudioPlayer, Decodable, DefaultSpatialScale, GlobalVolume, PlaybackMode, PlaybackSettings,
    SpatialAudioSink, SpatialListener,
};
use bevy_asset::{Asset, Assets};
use bevy_ecs::{prelude::*, system::SystemParam};
use bevy_math::Vec3;
use bevy_transform::prelude::GlobalTransform;
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player, Source, SpatialPlayer};
use tracing::warn;

#[cfg(target_os = "ios")]
use std::{
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    time::Duration,
};

use crate::{AudioSink, AudioSinkPlayback};

/// Output device for the audio playback systems.
#[derive(Resource)]
pub struct AudioOutput {
    /// `None` until opened. The web opens it for the first sound the browser cannot play, since
    /// an open stream mixes on the main thread even while silent.
    stream: Option<Option<MixerDeviceSink>>,
    #[cfg(target_os = "ios")]
    render_progress: Option<Arc<AtomicU32>>,
}

impl Default for AudioOutput {
    fn default() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            crate::web::init();
            Self { stream: None }
        }
        #[cfg(not(target_arch = "wasm32"))]
        Self {
            stream: Some(open_stream()),
            #[cfg(target_os = "ios")]
            render_progress: None,
        }
    }
}

#[cfg(target_os = "ios")]
impl AudioOutput {
    /// Insert before [`crate::AudioPlugin`] to manage iOS output activation yourself.
    pub fn closed() -> Self {
        Self {
            stream: Some(None),
            render_progress: None,
        }
    }

    /// Open an output stream if closed. An unsuccessful attempt leaves it closed.
    pub fn open(&mut self) -> Result<(), rodio::DeviceSinkError> {
        if matches!(self.stream, Some(Some(_))) {
            return Ok(());
        }
        let stream = try_open_stream()?;
        let progress = Arc::new(AtomicU32::new(0));
        let render_progress = Arc::clone(&progress);
        let config = stream.config();
        // CPAL 0.17 doesn't report iOS callbacks stopping. Count rendering even
        // with no players, in the device format so this source isn't resampled.
        let probe = rodio::source::Zero::new(config.channel_count(), config.sample_rate())
            .periodic_access(Duration::from_millis(100), move |_| {
                render_progress.fetch_add(1, Ordering::Relaxed);
            });
        stream.mixer().add(probe);
        self.render_progress = Some(progress);
        self.stream = Some(Some(stream));
        Ok(())
    }

    /// A counter that advances when an explicitly opened output renders, even when silent.
    pub fn render_progress(&self) -> Option<u32> {
        self.render_progress
            .as_ref()
            .map(|progress| progress.load(Ordering::Relaxed))
    }

    /// Close the device. Existing sink components still refer to the old mixer
    /// and must be removed before playing through the new device.
    pub fn close(&mut self) {
        self.stream = Some(None);
        self.render_progress = None;
    }
}

impl AudioOutput {
    fn stream(&mut self) -> Option<&MixerDeviceSink> {
        self.stream.get_or_insert_with(open_stream).as_ref()
    }
}

fn open_stream() -> Option<MixerDeviceSink> {
    try_open_stream()
        .inspect_err(|_err| {
            warn!("No audio device found.");
        })
        .ok()
}

fn try_open_stream() -> Result<MixerDeviceSink, rodio::DeviceSinkError> {
    let mut stream = DeviceSinkBuilder::open_default_sink()?;
    stream.log_on_drop(false);
    Ok(stream)
}

/// Marker for internal use, to despawn entities when playback finishes.
#[derive(Component, Default)]
pub struct PlaybackDespawnMarker;

/// Marker for internal use, to remove audio components when playback finishes.
#[derive(Component, Default)]
pub struct PlaybackRemoveMarker;

#[derive(SystemParam)]
pub(crate) struct EarPositions<'w, 's> {
    pub(crate) query: Query<'w, 's, (Entity, &'static GlobalTransform, &'static SpatialListener)>,
}

impl<'w, 's> EarPositions<'w, 's> {
    /// Gets a set of transformed ear positions.
    ///
    /// If there are no listeners, use the default values. If a user has added multiple
    /// listeners for whatever reason, we will return the first value.
    pub(crate) fn get(&self) -> (Vec3, Vec3) {
        let (left_ear, right_ear) = self
            .query
            .iter()
            .next()
            .map(|(_, transform, settings)| {
                (
                    transform.transform_point(settings.left_ear_offset),
                    transform.transform_point(settings.right_ear_offset),
                )
            })
            .unwrap_or_else(|| {
                let settings = SpatialListener::default();
                (settings.left_ear_offset, settings.right_ear_offset)
            });

        (left_ear, right_ear)
    }

    pub(crate) fn multiple_listeners(&self) -> bool {
        self.query.iter().len() > 1
    }
}

/// Plays "queued" audio through the [`AudioOutput`] resource.
///
/// "Queued" audio is any audio entity (with an [`AudioPlayer`] component) that does not have an
/// [`AudioSink`]/[`SpatialAudioSink`] component.
///
/// This system detects such entities, checks if their source asset
/// data is available, and creates/inserts the sink.
pub(crate) fn play_queued_audio_system<Source: Asset + Decodable>(
    mut audio_output: ResMut<AudioOutput>,
    audio_sources: Res<Assets<Source>>,
    global_volume: Res<GlobalVolume>,
    query_nonplaying: Query<
        (
            Entity,
            &AudioPlayer<Source>,
            &PlaybackSettings,
            Option<&GlobalTransform>,
        ),
        (Without<AudioSink>, Without<SpatialAudioSink>),
    >,
    ear_positions: EarPositions,
    default_spatial_scale: Res<DefaultSpatialScale>,
    mut commands: Commands,
) where
    f32: rodio::cpal::FromSample<rodio::Sample>,
{
    for (entity, source_handle, settings, maybe_emitter_transform) in &query_nonplaying {
        let Some(audio_source) = audio_sources.get(&source_handle.0) else {
            continue;
        };
        // audio data is available (has loaded), begin playback and insert sink component
        if settings.spatial {
            let (left_ear, right_ear) = ear_positions.get();

            // We can only use one `SpatialListener`. If there are more than that, then
            // the user may have made a mistake.
            if ear_positions.multiple_listeners() {
                warn!(
                    "Multiple SpatialListeners found. Using {}.",
                    ear_positions.query.iter().next().unwrap().0
                );
            }

            let scale = settings.spatial_scale.unwrap_or(default_spatial_scale.0).0;

            let emitter_translation = if let Some(emitter_transform) = maybe_emitter_transform {
                (emitter_transform.translation() * scale).into()
            } else {
                warn!("Spatial AudioPlayer with no GlobalTransform component. Using zero.");
                Vec3::ZERO.into()
            };

            let Some(stream) = audio_output.stream() else {
                // audio output unavailable; cannot play sound
                continue;
            };
            let sink = SpatialPlayer::connect_new(
                stream.mixer(),
                emitter_translation,
                (left_ear * scale).into(),
                (right_ear * scale).into(),
            );

            let decoder = audio_source.decoder();

            match settings.mode {
                PlaybackMode::Loop => match (settings.start_position, settings.duration) {
                    // custom start position and duration
                    (Some(start_position), Some(duration)) => sink.append(
                        decoder
                            .skip_duration(start_position)
                            .take_duration(duration)
                            .repeat_infinite(),
                    ),

                    // custom start position
                    (Some(start_position), None) => {
                        sink.append(decoder.skip_duration(start_position).repeat_infinite());
                    }

                    // custom duration
                    (None, Some(duration)) => {
                        sink.append(decoder.take_duration(duration).repeat_infinite());
                    }

                    // full clip
                    (None, None) => sink.append(audio_source.looped_decoder()),
                },
                PlaybackMode::Once | PlaybackMode::Despawn | PlaybackMode::Remove => {
                    match (settings.start_position, settings.duration) {
                        (Some(start_position), Some(duration)) => sink.append(
                            decoder
                                .skip_duration(start_position)
                                .take_duration(duration),
                        ),

                        (Some(start_position), None) => {
                            sink.append(decoder.skip_duration(start_position));
                        }

                        (None, Some(duration)) => sink.append(decoder.take_duration(duration)),

                        (None, None) => sink.append(decoder),
                    }
                }
            }

            let mut sink = SpatialAudioSink::new(sink);

            if settings.muted {
                sink.mute();
            }

            sink.set_speed(settings.speed);
            sink.set_volume(settings.volume * global_volume.volume);

            if settings.paused {
                sink.pause();
            }

            match settings.mode {
                PlaybackMode::Loop | PlaybackMode::Once => commands.entity(entity).insert(sink),
                PlaybackMode::Despawn => commands
                    .entity(entity)
                    // PERF: insert as bundle to reduce archetype moves
                    .insert((sink, PlaybackDespawnMarker)),
                PlaybackMode::Remove => commands
                    .entity(entity)
                    // PERF: insert as bundle to reduce archetype moves
                    .insert((sink, PlaybackRemoveMarker)),
            };
        } else {
            #[cfg(target_arch = "wasm32")]
            if let Some(sink) = crate::web::sink(audio_source, &source_handle.0, settings) {
                insert_sink(&mut commands, entity, sink, settings, &global_volume);
                continue;
            }
            let Some(stream) = audio_output.stream() else {
                // audio output unavailable; cannot play sound
                continue;
            };
            let sink = Player::connect_new(stream.mixer());
            let decoder = audio_source.decoder();

            match settings.mode {
                PlaybackMode::Loop => match (settings.start_position, settings.duration) {
                    // custom start position and duration
                    (Some(start_position), Some(duration)) => sink.append(
                        decoder
                            .skip_duration(start_position)
                            .take_duration(duration)
                            .repeat_infinite(),
                    ),

                    // custom start position
                    (Some(start_position), None) => {
                        sink.append(decoder.skip_duration(start_position).repeat_infinite());
                    }

                    // custom duration
                    (None, Some(duration)) => {
                        sink.append(decoder.take_duration(duration).repeat_infinite());
                    }

                    // full clip
                    (None, None) => sink.append(audio_source.looped_decoder()),
                },
                PlaybackMode::Once | PlaybackMode::Despawn | PlaybackMode::Remove => {
                    match (settings.start_position, settings.duration) {
                        (Some(start_position), Some(duration)) => sink.append(
                            decoder
                                .skip_duration(start_position)
                                .take_duration(duration),
                        ),

                        (Some(start_position), None) => {
                            sink.append(decoder.skip_duration(start_position));
                        }

                        (None, Some(duration)) => sink.append(decoder.take_duration(duration)),

                        (None, None) => sink.append(decoder),
                    }
                }
            }

            insert_sink(
                &mut commands,
                entity,
                AudioSink::new(sink),
                settings,
                &global_volume,
            );
        }
    }
}

fn insert_sink(
    commands: &mut Commands,
    entity: Entity,
    mut sink: AudioSink,
    settings: &PlaybackSettings,
    global_volume: &GlobalVolume,
) {
    if settings.muted {
        sink.mute();
    }

    sink.set_speed(settings.speed);
    sink.set_volume(settings.volume * global_volume.volume);

    if settings.paused {
        sink.pause();
    }

    match settings.mode {
        PlaybackMode::Loop | PlaybackMode::Once => commands.entity(entity).insert(sink),
        PlaybackMode::Despawn => commands
            .entity(entity)
            // PERF: insert as bundle to reduce archetype moves
            .insert((sink, PlaybackDespawnMarker)),
        PlaybackMode::Remove => commands
            .entity(entity)
            // PERF: insert as bundle to reduce archetype moves
            .insert((sink, PlaybackRemoveMarker)),
    };
}

pub(crate) fn cleanup_finished_audio<T: Decodable + Asset>(
    mut commands: Commands,
    query_nonspatial_despawn: Query<
        (Entity, &AudioSink),
        (With<PlaybackDespawnMarker>, With<AudioPlayer<T>>),
    >,
    query_spatial_despawn: Query<
        (Entity, &SpatialAudioSink),
        (With<PlaybackDespawnMarker>, With<AudioPlayer<T>>),
    >,
    query_nonspatial_remove: Query<
        (Entity, &AudioSink),
        (With<PlaybackRemoveMarker>, With<AudioPlayer<T>>),
    >,
    query_spatial_remove: Query<
        (Entity, &SpatialAudioSink),
        (With<PlaybackRemoveMarker>, With<AudioPlayer<T>>),
    >,
) {
    for (entity, sink) in &query_nonspatial_despawn {
        if sink.sink.empty() {
            commands.entity(entity).despawn();
        }
    }
    for (entity, sink) in &query_spatial_despawn {
        if sink.sink.empty() {
            commands.entity(entity).despawn();
        }
    }
    for (entity, sink) in &query_nonspatial_remove {
        if sink.sink.empty() {
            commands.entity(entity).remove::<(
                AudioPlayer<T>,
                AudioSink,
                PlaybackSettings,
                PlaybackRemoveMarker,
            )>();
        }
    }
    for (entity, sink) in &query_spatial_remove {
        if sink.sink.empty() {
            commands.entity(entity).remove::<(
                AudioPlayer<T>,
                SpatialAudioSink,
                PlaybackSettings,
                PlaybackRemoveMarker,
            )>();
        }
    }
}

/// Run Condition to only play audio if the audio output is available
pub(crate) fn audio_output_available(audio_output: Res<AudioOutput>) -> bool {
    // The browser plays most web audio without the stream.
    cfg!(target_arch = "wasm32") || !matches!(audio_output.stream, Some(None))
}

/// Updates spatial audio sinks when emitter positions change.
pub(crate) fn update_emitter_positions(
    mut emitters: Query<
        (&GlobalTransform, &SpatialAudioSink, &PlaybackSettings),
        Or<(Changed<GlobalTransform>, Changed<PlaybackSettings>)>,
    >,
    default_spatial_scale: Res<DefaultSpatialScale>,
) {
    for (transform, sink, settings) in emitters.iter_mut() {
        let scale = settings.spatial_scale.unwrap_or(default_spatial_scale.0).0;

        let translation = transform.translation() * scale;
        sink.set_emitter_position(translation);
    }
}

/// Updates spatial audio sink ear positions when spatial listeners change.
pub(crate) fn update_listener_positions(
    mut emitters: Query<(&SpatialAudioSink, &PlaybackSettings)>,
    changed_listener: Query<
        (),
        (
            Or<(
                Changed<SpatialListener>,
                Changed<GlobalTransform>,
                Changed<PlaybackSettings>,
            )>,
            With<SpatialListener>,
        ),
    >,
    ear_positions: EarPositions,
    default_spatial_scale: Res<DefaultSpatialScale>,
) {
    if !default_spatial_scale.is_changed() && changed_listener.is_empty() {
        return;
    }

    let (left_ear, right_ear) = ear_positions.get();

    for (sink, settings) in emitters.iter_mut() {
        let scale = settings.spatial_scale.unwrap_or(default_spatial_scale.0).0;

        sink.set_ears_position(left_ear * scale, right_ear * scale);
    }
}
