use std::{
    sync::atomic::{AtomicU32, Ordering::Relaxed},
    time::Duration,
};

const MIN_CALLBACK_GAP: Duration = Duration::from_millis(150);

/// Render timing for an explicitly managed iOS audio stream.
pub struct AudioCallbackTimings {
    /// Advances at callback entry and exit. Odd values mean a callback is in flight.
    pub sequence: u32,
    /// Longest qualifying time between the end of one callback and the start of the next.
    pub longest_gap_us: u32,
    /// Largest amount by which a callback exceeded the duration of its output buffer.
    pub worst_overrun_us: u32,
}

#[derive(Default)]
struct Measurements {
    sequence: AtomicU32,
    longest_gap_us: AtomicU32,
    worst_overrun_us: AtomicU32,
}

impl Measurements {
    fn started(&self, sequence: u32, idle: Duration, budget: Duration) {
        self.sequence.store(sequence, Relaxed);
        if idle >= MIN_CALLBACK_GAP.max(budget * 2) {
            self.longest_gap_us.fetch_max(micros(idle), Relaxed);
        }
    }

    fn finished(&self, sequence: u32, processing: Duration, budget: Duration) {
        if processing > budget {
            self.worst_overrun_us
                .fetch_max(micros(processing.saturating_sub(budget)), Relaxed);
        }
        self.rendered(sequence);
    }

    fn rendered(&self, sequence: u32) {
        self.sequence.store(sequence, Relaxed);
    }

    fn take(&self) -> AudioCallbackTimings {
        AudioCallbackTimings {
            sequence: self.sequence.load(Relaxed),
            longest_gap_us: take_peak(&self.longest_gap_us),
            worst_overrun_us: take_peak(&self.worst_overrun_us),
        }
    }
}

fn take_peak(peak: &AtomicU32) -> u32 {
    // Keep the normal game-thread sample read-only. An anomaly arriving after
    // a zero load remains available for the next sample.
    if peak.load(Relaxed) == 0 {
        0
    } else {
        peak.swap(0, Relaxed)
    }
}

fn micros(duration: Duration) -> u32 {
    u32::try_from(duration.as_micros()).unwrap_or(u32::MAX)
}

#[cfg(target_os = "ios")]
mod platform {
    use std::{num::NonZero, sync::Arc, time::Instant};

    use rodio::{
        cpal::{
            self,
            traits::{DeviceTrait, HostTrait, StreamTrait},
            BufferSize, SampleFormat,
        },
        mixer::{mixer, Mixer},
        DeviceSinkError,
    };

    use super::*;

    pub(crate) struct IosStream {
        _stream: cpal::Stream,
        pub(crate) mixer: Mixer,
        measurements: Arc<Measurements>,
        measure_callbacks: bool,
    }

    impl IosStream {
        pub(crate) fn open(measure_callbacks: bool) -> Result<Self, DeviceSinkError> {
            // CPAL's iOS backend exposes one default RemoteIO device with f32
            // samples. Use the same format and buffer preference as Rodio's
            // default sink; build the callback here to time the whole mix.
            let device = cpal::default_host()
                .default_output_device()
                .ok_or(DeviceSinkError::NoDevice)?;
            let supported = device
                .default_output_config()
                .map_err(DeviceSinkError::DefaultSinkConfigError)?;
            if supported.sample_format() != SampleFormat::F32 {
                return Err(DeviceSinkError::UnsupportedSampleFormat);
            }
            let mut config = supported.config();
            let target = (config.sample_rate / 20).max(1);
            let upper = target.next_power_of_two();
            let lower = (upper >> 1).max(1);
            config.buffer_size = BufferSize::Fixed(if target - lower <= upper - target {
                lower
            } else {
                upper
            });
            let channels = NonZero::new(config.channels).expect("CPAL output has channels");
            let sample_rate = NonZero::new(config.sample_rate).expect("CPAL output has a rate");
            let samples_per_second = u64::from(sample_rate.get()) * u64::from(channels.get());
            let (mixer, mut samples) = mixer(channels, sample_rate);
            let measurements = Arc::new(Measurements::default());
            let callback = Arc::clone(&measurements);
            let mut sequence = 0u32;
            let mut last_end = None;
            let mut buffer_samples = 0;
            let mut budget = Duration::ZERO;
            let stream = device
                .build_output_stream(
                    &config,
                    move |data: &mut [f32], _| {
                        let start = if measure_callbacks {
                            let start = Instant::now();
                            let previous_budget = budget;
                            if buffer_samples != data.len() {
                                buffer_samples = data.len();
                                budget = Duration::from_nanos(
                                    buffer_samples as u64 * 1_000_000_000 / samples_per_second,
                                );
                            }
                            callback.started(
                                sequence.wrapping_add(1),
                                last_end.map_or(Duration::ZERO, |end| start - end),
                                budget.max(previous_budget),
                            );
                            Some(start)
                        } else {
                            None
                        };
                        for sample in data {
                            *sample = samples.next().unwrap_or(0.0);
                        }
                        sequence = sequence.wrapping_add(2);
                        if let Some(start) = start {
                            let end = Instant::now();
                            callback.finished(sequence, end - start, budget);
                            last_end = Some(end);
                        } else {
                            callback.rendered(sequence);
                        }
                    },
                    |error| tracing::error!(target: "rodio::stream", "audio stream error: {error}"),
                    None,
                )
                .map_err(DeviceSinkError::BuildError)?;
            stream.play().map_err(DeviceSinkError::PlayError)?;
            Ok(Self {
                _stream: stream,
                mixer,
                measurements,
                measure_callbacks,
            })
        }

        pub(crate) fn render_progress(&self) -> u32 {
            self.measurements.sequence.load(Relaxed) / 2
        }

        pub(crate) fn take_timings(&self) -> Option<AudioCallbackTimings> {
            self.measure_callbacks.then(|| self.measurements.take())
        }
    }
}

#[cfg(target_os = "ios")]
pub(crate) use platform::IosStream;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_callback_gaps_and_processing_overruns_separately() {
        let measurements = Measurements::default();
        let budget = Duration::from_millis(20);
        measurements.started(1, Duration::from_millis(15), budget);
        let running = measurements.take();
        assert_eq!(running.sequence, 1);
        assert_eq!(running.longest_gap_us, 0);
        measurements.finished(2, Duration::from_millis(120), budget);
        measurements.started(3, Duration::from_millis(350), budget);
        measurements.finished(4, Duration::from_millis(2), budget);
        let timings = measurements.take();
        assert_eq!(timings.sequence, 4);
        assert_eq!(timings.longest_gap_us, 350_000);
        assert_eq!(timings.worst_overrun_us, 100_000);
        let drained = measurements.take();
        assert_eq!(drained.longest_gap_us, 0);
        assert_eq!(drained.worst_overrun_us, 0);
    }
}
