use alloc::sync::Arc;
use bevy_asset::{io::Reader, Asset, AssetLoader, LoadContext};
use bevy_reflect::TypePath;
use std::{io::Cursor, thread::JoinHandle};
#[cfg(all(feature = "vorbis", feature = "wav", not(target_arch = "wasm32")))]
use {
    alloc::collections::VecDeque,
    bevy_asset::{AssetEvent, AssetId, Assets},
    bevy_ecs::prelude::*,
    bevy_tasks::{futures::check_ready, AsyncComputeTaskPool, Task},
};

/// Larger files are music, which plays rarely and would take several megabytes decoded.
const MAX_SHORT_CLIP: usize = 128 * 1024;

/// A source of audio data
#[derive(Asset, Debug, Clone, TypePath)]
pub struct AudioSource {
    /// Raw data of the audio source.
    ///
    /// The data must be one of the file formats supported by Bevy (`wav`, `ogg`, `flac`, or `mp3`).
    /// However, support for these file formats is not part of Bevy's [`default feature set`](https://docs.rs/bevy/latest/bevy/index.html#default-features).
    /// In order to be able to use these file formats, you will have to enable the appropriate [`optional features`](https://docs.rs/bevy/latest/bevy/index.html#optional-features).
    ///
    /// It is decoded using [`rodio::decoder::Decoder`](https://docs.rs/rodio/latest/rodio/decoder/struct.Decoder.html).
    /// The decoder has conditionally compiled methods
    /// depending on the features enabled.
    /// If the format used is not enabled,
    /// then this will panic with an `UnrecognizedFormat` error.
    pub bytes: Arc<[u8]>,
}

impl AsRef<[u8]> for AudioSource {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

/// Loads files as [`AudioSource`] [`Assets`](bevy_asset::Assets)
///
/// This asset loader supports different audio formats based on the enable Bevy features.
/// The feature `bevy/vorbis` enables loading from `.ogg` files and is enabled by default.
/// Other file extensions can be loaded from with additional features:
/// `.mp3` with `bevy/mp3`
/// `.flac` with `bevy/flac` or `bevy/symphonia-flac`
/// `.wav` with `bevy/wav` or `bevy/symphonia-wav`
/// The `bevy/audio-all-formats` feature collection will enable all supported audio formats.
#[derive(Default, TypePath)]
pub struct AudioLoader;

impl AssetLoader for AudioLoader {
    type Asset = AudioSource;
    type Settings = ();
    type Error = std::io::Error;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &Self::Settings,
        _load_context: &mut LoadContext<'_>,
    ) -> Result<AudioSource, Self::Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        Ok(AudioSource {
            bytes: bytes.into(),
        })
    }

    fn extensions(&self) -> &[&str] {
        &[
            #[cfg(feature = "mp3")]
            "mp3",
            #[cfg(any(feature = "flac", feature = "symphonia-flac"))]
            "flac",
            #[cfg(any(feature = "wav", feature = "symphonia-wav"))]
            "wav",
            #[cfg(any(feature = "vorbis", feature = "symphonia-vorbis"))]
            "oga",
            #[cfg(any(feature = "vorbis", feature = "symphonia-vorbis"))]
            "ogg",
            #[cfg(any(feature = "vorbis", feature = "symphonia-vorbis"))]
            "spx",
        ]
    }
}

/// Decodes the short Vorbis clips once they are loaded, one after the other.
///
/// Each play opens the file on the app's thread, and opening Vorbis builds all of its Huffman
/// trees. That takes 15 to 30 ms on a slow phone. A WAV file opens at once, and leaves the output
/// thread nothing to decode.
///
/// Decoding takes even longer, so it must not hold up other files or, with many clips at a time,
/// the shaders that compile on the same threads. A clip that plays before its turn opens as Vorbis.
#[cfg(all(feature = "vorbis", feature = "wav", not(target_arch = "wasm32")))]
pub(crate) fn decode_short_clips(
    mut events: MessageReader<AssetEvent<AudioSource>>,
    mut waiting: Local<VecDeque<AssetId<AudioSource>>>,
    mut running: Local<Option<(AssetId<AudioSource>, Task<Option<Arc<[u8]>>>)>>,
    mut sources: ResMut<Assets<AudioSource>>,
) {
    waiting.extend(events.read().filter_map(|event| match event {
        AssetEvent::Added { id } => Some(*id),
        _ => None,
    }));
    if let Some((id, task)) = &mut *running {
        let Some(wav) = check_ready(task) else {
            return;
        };
        if let (Some(wav), Some(mut source)) = (wav, sources.get_mut(*id)) {
            source.bytes = wav;
        }
        *running = None;
    }
    while let Some(id) = waiting.pop_front() {
        if let Some(source) = sources.get(id)
            && source.bytes.len() <= MAX_SHORT_CLIP
        {
            let source = source.clone();
            let task = AsyncComputeTaskPool::get().spawn(async move { vorbis_to_wav(source) });
            *running = Some((id, task));
            break;
        }
    }
}

/// Turns a Vorbis file into a 16-bit WAV file.
#[cfg(all(feature = "vorbis", feature = "wav", not(target_arch = "wasm32")))]
fn vorbis_to_wav(source: AudioSource) -> Option<Arc<[u8]>> {
    use rodio::Source;

    let decoder = rodio::Decoder::new_vorbis(Cursor::new(source)).ok()?;
    let channels = decoder.channels().get();
    let sample_rate = decoder.sample_rate().get();
    let samples: Vec<u8> = decoder
        .flat_map(|sample| ((sample * 32768.) as i16).to_le_bytes())
        .collect();
    let size = samples.len() as u32;
    let frame = channels * 2;

    let mut wav = Vec::with_capacity(44 + samples.len());
    wav.extend(b"RIFF");
    wav.extend((36 + size).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes()); // integer samples
    wav.extend(channels.to_le_bytes());
    wav.extend(sample_rate.to_le_bytes());
    wav.extend((sample_rate * u32::from(frame)).to_le_bytes());
    wav.extend(frame.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(size.to_le_bytes());
    wav.extend(samples);
    Some(wav.into())
}

/// A type implementing this trait can be converted to a [`rodio::Source`] type.
///
/// It must be [`Send`] and [`Sync`] in order to be registered.
/// Types that implement this trait usually contain raw sound data that can be converted into an iterator of samples.
/// This trait is implemented for [`AudioSource`].
/// Check the example [`decodable`](https://github.com/bevyengine/bevy/blob/latest/examples/audio/decodable.rs) for how to implement this trait on a custom type.
pub trait Decodable: Send + Sync + 'static {
    /// The type of the iterator of the audio samples,
    /// which iterates over samples of type [`rodio::Sample`].
    /// Must be a [`rodio::Source`] so that it can provide information on the audio it is iterating over.
    type Decoder: rodio::Source + Send + Iterator<Item = rodio::Sample>;

    /// Build and return a [`Self::Decoder`] of the implementing type
    fn decoder(&self) -> Self::Decoder;

    /// Build a decoder that repeats the whole clip forever.
    ///
    /// The default keeps every decoded sample of the first pass in memory.
    /// Override it when the decoder can restart from its encoded data instead.
    fn looped_decoder(&self) -> impl rodio::Source + Send + use<Self> {
        rodio::Source::repeat_infinite(self.decoder())
    }

    /// Builds [`Self::looped_decoder`] on a thread of its own, for a file that takes long enough to
    /// open to hold up a frame. The sound starts in the first frame after that.
    ///
    /// The default builds it as the sound starts.
    fn open_looped(&self) -> Option<JoinHandle<Box<dyn rodio::Source + Send>>> {
        None
    }

    /// The encoded file, if any. On the web, the browser decodes and plays it instead of
    /// [`Self::decoder`].
    fn encoded(&self) -> Option<&[u8]> {
        None
    }
}

impl Decodable for AudioSource {
    type Decoder = rodio::Decoder<Cursor<AudioSource>>;

    fn decoder(&self) -> Self::Decoder {
        rodio::Decoder::builder()
            .with_byte_len(self.bytes.len() as u64)
            .with_data(Cursor::new(self.clone()))
            .build()
            .unwrap()
    }

    fn looped_decoder(&self) -> impl rodio::Source + Send + use<> {
        // Restarting from the encoded bytes avoids buffering a decoded copy of
        // the clip, which is large for music.
        rodio::Decoder::builder()
            .with_byte_len(self.bytes.len() as u64)
            .with_data(Cursor::new(self.clone()))
            .build_looped()
            .unwrap()
    }

    fn open_looped(&self) -> Option<JoinHandle<Box<dyn rodio::Source + Send>>> {
        // The task pools can be busy for longer than a late start goes unheard. The web has no threads.
        let on_thread = cfg!(not(target_arch = "wasm32")) && self.bytes.len() > MAX_SHORT_CLIP;
        on_thread.then(|| {
            let source = self.clone();
            std::thread::spawn(move || Box::new(source.looped_decoder()) as _)
        })
    }

    fn encoded(&self) -> Option<&[u8]> {
        Some(&self.bytes)
    }
}

/// A trait that allows adding a custom audio source to the object.
/// This is implemented for [`App`][bevy_app::App] to allow registering custom [`Decodable`] types.
pub trait AddAudioSource {
    /// Registers an audio source.
    /// The type must implement [`Decodable`],
    /// so that it can be converted to a [`rodio::Source`] type,
    /// and [`Asset`], so that it can be registered as an asset.
    /// To use this method on [`App`][bevy_app::App],
    /// the [audio][super::AudioPlugin] and [asset][bevy_asset::AssetPlugin] plugins must be added first.
    fn add_audio_source<T>(&mut self) -> &mut Self
    where
        T: Decodable + Asset,
        f32: rodio::cpal::FromSample<rodio::Sample>;
}

#[cfg(all(test, feature = "vorbis", feature = "wav", not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use rodio::Source;

    #[test]
    fn a_short_clip_sounds_the_same_after_it_was_decoded() {
        let encoded = include_bytes!("../../../assets/sounds/breakout_collision.ogg");
        let decoded = vorbis_to_wav(AudioSource {
            bytes: encoded.as_slice().into(),
        })
        .unwrap();
        let open = |bytes: &[u8]| {
            AudioSource {
                bytes: bytes.into(),
            }
            .decoder()
        };

        let (before, after) = (open(encoded), open(&decoded));
        assert_eq!(before.channels(), after.channels());
        assert_eq!(before.sample_rate(), after.sample_rate());
        let (before, after): (Vec<_>, Vec<_>) = (before.collect(), after.collect());
        assert_eq!(before.len(), after.len());
        for (before, after) in before.into_iter().zip(after) {
            assert!((before.clamp(-1., 1.) - after).abs() < 1. / 16384.);
        }
    }
}
