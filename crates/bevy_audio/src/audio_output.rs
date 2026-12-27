use crate::{
    AudioPlayer, Decodable, DefaultSpatialScale, GlobalVolume, PlaybackMode, PlaybackSettings,
    SpatialAudioSink, SpatialListener,
};
use alloc::sync::Arc;
use bevy_asset::{Asset, AssetId, Assets};
use bevy_ecs::{prelude::*, system::SystemParam};
use bevy_math::Vec3;
use bevy_transform::prelude::GlobalTransform;
use core::sync::atomic::{AtomicBool, Ordering};
use rodio::{
    cpal::StreamError,
    mixer::{Mixer, MixerSource},
    ChannelCount, DeviceSinkBuilder, MixerDeviceSink, Player, SampleRate, Source, SpatialPlayer,
};
use std::{panic::resume_unwind, thread::JoinHandle};
use tracing::{error, warn};

#[cfg(target_os = "ios")]
use crate::ios_output::{AudioCallbackTimings, IosStream};

use crate::{AudioSink, AudioSinkPlayback};

/// Output device for the audio playback systems.
#[derive(Resource)]
pub struct AudioOutput {
    /// `None` until opened. The web opens it for the first sound the browser cannot play, since
    /// an open stream mixes on the main thread even while silent.
    stream: Option<Option<MixerDeviceSink>>,
    /// Mixes in place of a device when set, see [`Self::manual`].
    manual: Option<Mixer>,
    /// Set by `stream`'s error callback when its device disappears.
    device_lost: Arc<AtomicBool>,
    #[cfg(target_os = "ios")]
    ios_stream: Option<IosStream>,
    /// Opens `ios_stream`. Dropping it closes the stream as soon as it is open.
    #[cfg(target_os = "ios")]
    ios_opening: Option<JoinHandle<Result<IosStream, rodio::DeviceSinkError>>>,
}

impl Default for AudioOutput {
    fn default() -> Self {
        let device_lost = Arc::default();
        #[cfg(target_arch = "wasm32")]
        {
            crate::web::init();
            Self {
                stream: None,
                manual: None,
                device_lost,
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        Self {
            stream: Some(open_stream(&device_lost)),
            manual: None,
            device_lost,
            #[cfg(target_os = "ios")]
            ios_stream: None,
            #[cfg(target_os = "ios")]
            ios_opening: None,
        }
    }
}

#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
impl AudioOutput {
    /// Whether the output device disappeared, for example when headphones were unplugged.
    /// The stream stays silent until [`Self::reopen`].
    pub fn device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Relaxed)
    }

    /// Drop the stream; the next sound opens the current default device. The device stays
    /// lost until an open succeeds, so callers can retry. Existing sink components still
    /// refer to the old mixer and must be removed to play again.
    pub fn reopen(&mut self) {
        self.stream = None;
    }
}

#[cfg(target_os = "ios")]
impl AudioOutput {
    /// Insert before [`crate::AudioPlugin`] to manage iOS output activation yourself.
    pub fn closed() -> Self {
        Self {
            stream: Some(None),
            manual: None,
            device_lost: Arc::default(),
            ios_stream: None,
            ios_opening: None,
        }
    }

    /// Start opening an output stream if closed. iOS can take 90 ms for it, so a thread of its own
    /// does it, and sounds wait until [`Self::opened`] has taken the stream over.
    /// Leave callback timing off when the caller only needs render progress.
    pub fn open(&mut self, measure_callbacks: bool) {
        if self.ios_stream.is_none()
            && self.ios_opening.is_none()
            && !matches!(self.stream, Some(Some(_)))
        {
            self.ios_opening = Some(std::thread::spawn(move || {
                IosStream::open(measure_callbacks)
            }));
        }
    }

    /// Says once how the last [`Self::open`] ended. An unsuccessful one leaves the output closed.
    pub fn opened(&mut self) -> Option<Result<(), rodio::DeviceSinkError>> {
        let opening = self.ios_opening.take_if(|opening| opening.is_finished())?;
        let stream = opening.join().unwrap_or_else(|panic| resume_unwind(panic));
        Some(stream.map(|stream| self.ios_stream = Some(stream)))
    }

    /// A counter that advances when an explicitly opened output renders, even when silent.
    pub fn render_progress(&self) -> Option<u32> {
        self.ios_stream.as_ref().map(IosStream::render_progress)
    }

    /// Read callback progress and drain anomalies, if timing is enabled.
    pub fn take_callback_timings(&self) -> Option<AudioCallbackTimings> {
        self.ios_stream.as_ref().and_then(IosStream::take_timings)
    }

    /// Close the device. Existing sink components still refer to the old mixer
    /// and must be removed before playing through the new device.
    pub fn close(&mut self) {
        self.stream = Some(None);
        self.ios_stream = None;
        self.ios_opening = None;
    }
}

impl AudioOutput {
    /// An output that opens no device. Insert it before [`crate::AudioPlugin`]; everything
    /// plays into the returned source, which the caller pulls at its own pace, for example
    /// to record audio in step with game time. Nothing is heard.
    ///
    /// The source yields `None` while nothing plays; treat that as silence and keep pulling,
    /// since playback positions only advance as samples are pulled.
    pub fn manual(channels: ChannelCount, sample_rate: SampleRate) -> (Self, MixerSource) {
        let (mixer, source) = rodio::mixer::mixer(channels, sample_rate);
        let output = Self {
            stream: Some(None),
            manual: Some(mixer),
            device_lost: Arc::default(),
            #[cfg(target_os = "ios")]
            ios_stream: None,
            #[cfg(target_os = "ios")]
            ios_opening: None,
        };
        (output, source)
    }

    fn mixer(&mut self) -> Option<&Mixer> {
        if let Some(mixer) = &self.manual {
            return Some(mixer);
        }
        #[cfg(target_os = "ios")]
        if let Some(stream) = &self.ios_stream {
            return Some(&stream.mixer);
        }
        let device_lost = &self.device_lost;
        self.stream
            .get_or_insert_with(|| open_stream(device_lost))
            .as_ref()
            .map(MixerDeviceSink::mixer)
    }
}

fn open_stream(device_lost: &Arc<AtomicBool>) -> Option<MixerDeviceSink> {
    try_open_stream(device_lost)
        .inspect_err(|_err| {
            warn!("No audio device found.");
        })
        .ok()
}

fn try_open_stream(
    device_lost: &Arc<AtomicBool>,
) -> Result<MixerDeviceSink, rodio::DeviceSinkError> {
    let lost = device_lost.clone();
    let on_error = move |err: StreamError| match err {
        StreamError::DeviceNotAvailable | StreamError::StreamInvalidated => {
            if !lost.swap(true, Ordering::Relaxed) {
                warn!("audio output device lost: {err}");
            }
        }
        err => error!("audio stream error: {err}"),
    };
    // Prefer the default device so its loss is observable; other devices remain a fallback.
    let mut stream = DeviceSinkBuilder::from_default_device()
        .and_then(|builder| {
            builder
                .with_error_callback(on_error)
                .open_sink_or_fallback()
        })
        .or_else(|_| DeviceSinkBuilder::open_default_sink())?;
    stream.log_on_drop(false);
    device_lost.store(false, Ordering::Relaxed);
    Ok(stream)
}

/// Marker for internal use, to despawn entities when playback finishes.
#[derive(Component, Default)]
pub struct PlaybackDespawnMarker;

/// Marker for internal use, to remove audio components when playback finishes.
#[derive(Component, Default)]
pub struct PlaybackRemoveMarker;

/// The file of a sound that starts once this has opened it, see [`Decodable::open_looped`].
#[derive(Component)]
pub(crate) struct OpeningSound<T: Asset> {
    id: AssetId<T>,
    thread: Option<JoinHandle<Box<dyn Source + Send>>>,
}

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
    mut query_nonplaying: Query<
        (
            Entity,
            &AudioPlayer<Source>,
            &PlaybackSettings,
            Option<&GlobalTransform>,
            Option<&mut OpeningSound<Source>>,
        ),
        (Without<AudioSink>, Without<SpatialAudioSink>),
    >,
    ear_positions: EarPositions,
    default_spatial_scale: Res<DefaultSpatialScale>,
    mut commands: Commands,
) where
    f32: rodio::cpal::FromSample<rodio::Sample>,
{
    for (entity, source_handle, settings, maybe_emitter_transform, opening) in &mut query_nonplaying
    {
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

            let Some(mixer) = audio_output.mixer() else {
                // audio output unavailable; cannot play sound
                continue;
            };
            let sink = SpatialPlayer::connect_new(
                mixer,
                emitter_translation,
                (left_ear * scale).into(),
                (right_ear * scale).into(),
            );

            // a whole loop opens the file by itself
            let decoder = || audio_source.decoder();

            match settings.mode {
                PlaybackMode::Loop => match (settings.start_position, settings.duration) {
                    // custom start position and duration
                    (Some(start_position), Some(duration)) => sink.append(
                        decoder()
                            .skip_duration(start_position)
                            .take_duration(duration)
                            .repeat_infinite(),
                    ),

                    // custom start position
                    (Some(start_position), None) => {
                        sink.append(decoder().skip_duration(start_position).repeat_infinite());
                    }

                    // custom duration
                    (None, Some(duration)) => {
                        sink.append(decoder().take_duration(duration).repeat_infinite());
                    }

                    // full clip
                    (None, None) => sink.append(audio_source.looped_decoder()),
                },
                PlaybackMode::Once | PlaybackMode::Despawn | PlaybackMode::Remove => {
                    match (settings.start_position, settings.duration) {
                        (Some(start_position), Some(duration)) => sink.append(
                            decoder()
                                .skip_duration(start_position)
                                .take_duration(duration),
                        ),

                        (Some(start_position), None) => {
                            sink.append(decoder().skip_duration(start_position));
                        }

                        (None, Some(duration)) => sink.append(decoder().take_duration(duration)),

                        (None, None) => sink.append(decoder()),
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
            let Some(mixer) = audio_output.mixer() else {
                // audio output unavailable; cannot play sound
                continue;
            };
            let mut opened = None;
            if let PlaybackSettings {
                mode: PlaybackMode::Loop,
                start_position: None,
                duration: None,
                ..
            } = settings
            {
                let id = source_handle.0.id();
                if let Some(mut opening) = opening.filter(|opening| opening.id == id) {
                    let Some(thread) = opening.thread.take_if(|thread| thread.is_finished()) else {
                        continue;
                    };
                    opened = Some(thread.join().unwrap_or_else(|panic| resume_unwind(panic)));
                    commands.entity(entity).remove::<OpeningSound<Source>>();
                } else if let Some(thread) = audio_source.open_looped() {
                    commands.entity(entity).insert(OpeningSound {
                        id,
                        thread: Some(thread),
                    });
                    continue;
                }
            }
            let sink = Player::connect_new(mixer);
            // a whole loop opens the file by itself
            let decoder = || audio_source.decoder();

            match settings.mode {
                PlaybackMode::Loop => match (settings.start_position, settings.duration) {
                    // custom start position and duration
                    (Some(start_position), Some(duration)) => sink.append(
                        decoder()
                            .skip_duration(start_position)
                            .take_duration(duration)
                            .repeat_infinite(),
                    ),

                    // custom start position
                    (Some(start_position), None) => {
                        sink.append(decoder().skip_duration(start_position).repeat_infinite());
                    }

                    // custom duration
                    (None, Some(duration)) => {
                        sink.append(decoder().take_duration(duration).repeat_infinite());
                    }

                    // full clip
                    (None, None) => match opened {
                        Some(opened) => sink.append(opened),
                        None => sink.append(audio_source.looped_decoder()),
                    },
                },
                PlaybackMode::Once | PlaybackMode::Despawn | PlaybackMode::Remove => {
                    match (settings.start_position, settings.duration) {
                        (Some(start_position), Some(duration)) => sink.append(
                            decoder()
                                .skip_duration(start_position)
                                .take_duration(duration),
                        ),

                        (Some(start_position), None) => {
                            sink.append(decoder().skip_duration(start_position));
                        }

                        (None, Some(duration)) => sink.append(decoder().take_duration(duration)),

                        (None, None) => sink.append(decoder()),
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
    if audio_output.manual.is_some() {
        return true;
    }
    #[cfg(target_os = "ios")]
    if audio_output.ios_stream.is_some() {
        return true;
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AudioSinkPlayback, Pitch, SpatialScale};
    use bevy_ecs::system::RunSystemOnce;
    use core::{num::NonZero, time::Duration};

    #[test]
    fn manual_output_plays_only_as_far_as_pulled() {
        let (output, mut source) =
            AudioOutput::manual(NonZero::new(2).unwrap(), NonZero::new(48_000).unwrap());
        let mut world = World::new();
        world.insert_resource(output);
        world.init_resource::<Assets<Pitch>>();
        world.init_resource::<GlobalVolume>();
        world.insert_resource(DefaultSpatialScale(SpatialScale::default()));
        let tone = world
            .resource_mut::<Assets<Pitch>>()
            .add(Pitch::new(440.0, Duration::from_secs(1)));
        let entity = world
            .spawn((AudioPlayer(tone), PlaybackSettings::ONCE))
            .id();

        assert!(world.run_system_once(audio_output_available).unwrap());
        world
            .run_system_once(play_queued_audio_system::<Pitch>)
            .unwrap();

        // A tenth of a second of stereo frames.
        let samples: Vec<f32> = (0..9_600).map(|_| source.next().unwrap_or(0.0)).collect();
        assert!(samples.iter().any(|sample| sample.abs() > 0.1));
        let position = world.get::<AudioSink>(entity).unwrap().position();
        assert!(
            position <= Duration::from_millis(100),
            "position {position:?} ran ahead of the pulled audio"
        );
    }

    #[test]
    #[cfg(feature = "vorbis")]
    fn long_loops_start_once_their_file_is_open() {
        use crate::{AudioSource, Decodable};

        let short = include_bytes!("../../../assets/sounds/breakout_collision.ogg").as_slice();
        let long = include_bytes!("../../../assets/sounds/Mysterious acoustic guitar.ogg");
        let long = AudioSource {
            bytes: long.as_slice().into(),
        };
        let format = (NonZero::new(2).unwrap(), NonZero::new(44_100).unwrap());
        let (mixer, source) = rodio::mixer::mixer(format.0, format.1);
        let direct = Player::connect_new(&mixer);
        direct.append(long.looped_decoder());
        let expected: Vec<f32> = source.take(100_000).collect();
        assert!(expected.iter().any(|sample| *sample != 0.0));
        let (output, source) = AudioOutput::manual(format.0, format.1);

        let mut world = World::new();
        world.insert_resource(output);
        world.init_resource::<GlobalVolume>();
        world.insert_resource(DefaultSpatialScale(SpatialScale::default()));
        let mut sources = Assets::<AudioSource>::default();
        let [short, long] =
            [short.into(), long.bytes].map(|bytes| sources.add(AudioSource { bytes }));
        world.insert_resource(sources);
        let play = |world: &mut World| {
            world
                .run_system_once(play_queued_audio_system::<AudioSource>)
                .unwrap();
        };

        let effect = world
            .spawn((AudioPlayer(short), PlaybackSettings::LOOP))
            .id();
        play(&mut world);
        assert!(world.get::<AudioSink>(effect).is_some());
        world.despawn(effect);

        let music = world
            .spawn((AudioPlayer(long), PlaybackSettings::LOOP))
            .id();
        play(&mut world);
        assert!(world.get::<AudioSink>(music).is_none());
        let begin = std::time::Instant::now();
        while world.get::<AudioSink>(music).is_none() {
            assert!(begin.elapsed() < Duration::from_secs(30));
            std::thread::sleep(Duration::from_millis(1));
            play(&mut world);
        }
        assert!(world.get::<OpeningSound<AudioSource>>(music).is_none());

        // It plays the same as a sound that opens its file as it starts.
        let played: Vec<f32> = source.take(expected.len()).collect();
        assert!(played == expected);
    }
}
