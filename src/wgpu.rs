use crate::mel::SparseMelFilterbank;
use crate::stft::hann_window;
use ::wgpu::util::DeviceExt;
use bytemuck::{Pod, Zeroable};
use rustfft::{num_complex::Complex as FftComplex64, FftPlanner};
use std::fmt;
use std::sync::{mpsc, Mutex};

const SHADER: &str = include_str!("wgpu.wgsl");
const MAX_DISPATCH_GROUPS: u32 = 65_535;
const WORKGROUP_SIZE: u32 = 64;
const MAX_SHARED_FFT_SIZE: usize = 1024;

#[derive(Debug)]
pub enum WgpuError {
    AdapterUnavailable,
    BufferMap(String),
    DevicePoll(String),
    RequestAdapter(String),
    RequestDevice(String),
    UnsupportedFftSize(usize),
}

impl fmt::Display for WgpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AdapterUnavailable => write!(f, "no suitable GPU adapter was found"),
            Self::BufferMap(msg) => write!(f, "failed to map GPU buffer: {msg}"),
            Self::DevicePoll(msg) => write!(f, "failed while waiting for GPU work: {msg}"),
            Self::RequestAdapter(msg) => write!(f, "failed to request GPU adapter: {msg}"),
            Self::RequestDevice(msg) => write!(f, "failed to request GPU device: {msg}"),
            Self::UnsupportedFftSize(size) => {
                write!(f, "wgpu backend does not support fft_size={size}")
            }
        }
    }
}

impl std::error::Error for WgpuError {}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Complex32 {
    re: f32,
    im: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMelBand {
    start_bin: u32,
    offset: u32,
    len: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FusedMelUniforms {
    fft_size: u32,
    hop_size: u32,
    num_frames: u32,
    log2_size: u32,
    convolution_size: u32,
    live_bins: u32,
    n_mels: u32,
    frame_offset: u32,
    inverse_scale: f32,
    log10_scale: f32,
    epsilon: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SparseMelUniforms {
    num_frames: u32,
    n_mels: u32,
    live_bins: u32,
    frame_offset: u32,
    log10_scale: f32,
    epsilon: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WindowUniforms {
    fft_size: u32,
    hop_size: u32,
    num_frames: u32,
    dispatch_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BitReverseUniforms {
    fft_size: u32,
    num_frames: u32,
    log2_size: u32,
    dispatch_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StageUniforms {
    fft_size: u32,
    num_frames: u32,
    stage_len: u32,
    half_len: u32,
    dispatch_offset: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BluesteinPrepareUniforms {
    fft_size: u32,
    convolution_size: u32,
    num_frames: u32,
    dispatch_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PointwiseUniforms {
    fft_size: u32,
    num_frames: u32,
    dispatch_offset: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConjugateUniforms {
    total_len: u32,
    dispatch_offset: u32,
    scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BluesteinPostUniforms {
    fft_size: u32,
    convolution_size: u32,
    num_frames: u32,
    dispatch_offset: u32,
    inverse_scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PowerExtractUniforms {
    fft_size: u32,
    live_bins: u32,
    num_frames: u32,
    dispatch_offset: u32,
}

#[derive(Default)]
struct WgpuScratch {
    sample_buffer: Option<(::wgpu::Buffer, u64)>,
    power_buffer: Option<(::wgpu::Buffer, u64)>,
    mel_buffer: Option<(::wgpu::Buffer, u64)>,
    readback_buffer: Option<(::wgpu::Buffer, u64)>,
}

impl WgpuScratch {
    fn ensure_buffer<'a>(
        slot: &'a mut Option<(::wgpu::Buffer, u64)>,
        device: &::wgpu::Device,
        label: &'static str,
        min_bytes: u64,
        usage: ::wgpu::BufferUsages,
    ) -> &'a ::wgpu::Buffer {
        let size = min_bytes.max(4);
        let needs_alloc = match slot {
            Some((_, cap)) => *cap < size,
            None => true,
        };
        if needs_alloc {
            let buf = device.create_buffer(&::wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            });
            *slot = Some((buf, size));
        }
        &slot.as_ref().expect("buffer allocated").0
    }
}

pub struct WgpuMelSpectrogram {
    adapter_info: ::wgpu::AdapterInfo,
    device: ::wgpu::Device,
    queue: ::wgpu::Queue,
    fft_size: usize,
    hop_size: usize,
    n_mels: usize,
    use_shared_fft: bool,
    window_buffer: ::wgpu::Buffer,
    fused_tables_buffer: Option<::wgpu::Buffer>,
    mel_bands_buffer: ::wgpu::Buffer,
    mel_weights_buffer: ::wgpu::Buffer,
    bluestein_convolution_size: Option<usize>,
    bluestein_chirp_buffer: Option<::wgpu::Buffer>,
    bluestein_kernel_buffer: Option<::wgpu::Buffer>,

    // Single-pass fused shared-memory layout & pipelines
    fused_mel_bgl: ::wgpu::BindGroupLayout,
    shared_radix2_mel_pipeline: ::wgpu::ComputePipeline,
    shared_bluestein_mel_pipeline: ::wgpu::ComputePipeline,

    // Multi-pass fallback layouts & pipelines (large FFT sizes)
    sparse_mel_bgl: ::wgpu::BindGroupLayout,
    sparse_mel_pipeline: ::wgpu::ComputePipeline,
    two_read_one_write_bgl: ::wgpu::BindGroupLayout,
    one_read_one_write_bgl: ::wgpu::BindGroupLayout,
    window_pipeline: ::wgpu::ComputePipeline,
    bitreverse_pipeline: ::wgpu::ComputePipeline,
    stage_pipeline: ::wgpu::ComputePipeline,
    bluestein_prepare_pipeline: ::wgpu::ComputePipeline,
    pointwise_pipeline: ::wgpu::ComputePipeline,
    conjugate_pipeline: ::wgpu::ComputePipeline,
    bluestein_post_pipeline: ::wgpu::ComputePipeline,
    power_extract_pipeline: ::wgpu::ComputePipeline,

    scratch: Mutex<WgpuScratch>,
}

impl WgpuMelSpectrogram {
    pub fn new(
        fft_size: usize,
        hop_size: usize,
        sampling_rate: f64,
        n_mels: usize,
    ) -> Result<Self, WgpuError> {
        if fft_size == 0 || hop_size == 0 || n_mels == 0 {
            return Err(WgpuError::UnsupportedFftSize(fft_size));
        }

        let instance = ::wgpu::Instance::default();
        let adapter =
            pollster::block_on(instance.request_adapter(&::wgpu::RequestAdapterOptions {
                power_preference: ::wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            }))
            .map_err(|err| WgpuError::RequestAdapter(err.to_string()))?;

        let adapter_info = adapter.get_info();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&::wgpu::DeviceDescriptor {
                label: Some("mel-spec wgpu device"),
                required_features: ::wgpu::Features::empty(),
                required_limits: ::wgpu::Limits::default(),
                memory_hints: ::wgpu::MemoryHints::Performance,
                trace: ::wgpu::Trace::Off,
                experimental_features: Default::default(),
            }))
            .map_err(|err| WgpuError::RequestDevice(err.to_string()))?;

        let shader = device.create_shader_module(::wgpu::ShaderModuleDescriptor {
            label: Some("mel-spec wgpu shader"),
            source: ::wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let one_read_one_write_bgl =
            device.create_bind_group_layout(&::wgpu::BindGroupLayoutDescriptor {
                label: Some("mel-spec 1r1w bgl"),
                entries: &[
                    storage_layout_entry(0, true),
                    storage_layout_entry(1, false),
                    uniform_layout_entry(2),
                ],
            });

        let two_read_one_write_bgl =
            device.create_bind_group_layout(&::wgpu::BindGroupLayoutDescriptor {
                label: Some("mel-spec 2r1w bgl"),
                entries: &[
                    storage_layout_entry(0, true),
                    storage_layout_entry(1, true),
                    storage_layout_entry(2, false),
                    uniform_layout_entry(3),
                ],
            });

        let fused_mel_bgl = device.create_bind_group_layout(&::wgpu::BindGroupLayoutDescriptor {
            label: Some("mel-spec fused mel bgl"),
            entries: &[
                storage_layout_entry(0, true),
                storage_layout_entry(1, true),
                storage_layout_entry(2, true),
                storage_layout_entry(3, true),
                storage_layout_entry(4, true),
                storage_layout_entry(5, false),
                uniform_layout_entry(6),
            ],
        });

        let sparse_mel_bgl =
            device.create_bind_group_layout(&::wgpu::BindGroupLayoutDescriptor {
                label: Some("mel-spec sparse mel bgl"),
                entries: &[
                    storage_layout_entry(0, true),
                    storage_layout_entry(1, true),
                    storage_layout_entry(2, true),
                    storage_layout_entry(3, false),
                    uniform_layout_entry(4),
                ],
            });

        let shared_radix2_mel_pipeline = create_pipeline(
            &device,
            &shader,
            &fused_mel_bgl,
            "shared_radix2_mel_main",
            "shared radix2 mel",
        );
        let shared_bluestein_mel_pipeline = create_pipeline(
            &device,
            &shader,
            &fused_mel_bgl,
            "shared_bluestein_mel_main",
            "shared bluestein mel",
        );
        let sparse_mel_pipeline = create_pipeline(
            &device,
            &shader,
            &sparse_mel_bgl,
            "sparse_mel_norm_main",
            "sparse mel norm",
        );

        let window_pipeline = create_pipeline(
            &device,
            &shader,
            &two_read_one_write_bgl,
            "window_frames_main",
            "window frames",
        );
        let bitreverse_pipeline = create_pipeline(
            &device,
            &shader,
            &one_read_one_write_bgl,
            "bitreverse_main",
            "bitreverse",
        );
        let stage_pipeline = create_pipeline(
            &device,
            &shader,
            &one_read_one_write_bgl,
            "fft_stage_main",
            "fft stage",
        );
        let bluestein_prepare_pipeline = create_pipeline(
            &device,
            &shader,
            &two_read_one_write_bgl,
            "bluestein_prepare_main",
            "bluestein prepare",
        );
        let pointwise_pipeline = create_pipeline(
            &device,
            &shader,
            &two_read_one_write_bgl,
            "pointwise_main",
            "pointwise multiply",
        );
        let conjugate_pipeline = create_pipeline(
            &device,
            &shader,
            &one_read_one_write_bgl,
            "conjugate_main",
            "conjugate",
        );
        let bluestein_post_pipeline = create_pipeline(
            &device,
            &shader,
            &two_read_one_write_bgl,
            "bluestein_post_main",
            "bluestein post",
        );
        let power_extract_pipeline = create_pipeline(
            &device,
            &shader,
            &one_read_one_write_bgl,
            "power_extract_main",
            "power extract",
        );

        let window_f32: Vec<f32> = hann_window(fft_size).into_iter().map(|v| v as f32).collect();
        let window_buffer = device.create_buffer_init(&::wgpu::util::BufferInitDescriptor {
            label: Some("mel-spec hann window"),
            contents: bytemuck::cast_slice(&window_f32),
            usage: ::wgpu::BufferUsages::STORAGE,
        });

        let sparse_filters =
            SparseMelFilterbank::from_mel(sampling_rate, fft_size, n_mels, None, None, false, true);
        let bands: Vec<GpuMelBand> = sparse_filters
            .gpu_bands()
            .into_iter()
            .map(|(start_bin, offset, len)| GpuMelBand {
                start_bin,
                offset,
                len,
                _pad: 0,
            })
            .collect();
        let mel_bands_buffer = device.create_buffer_init(&::wgpu::util::BufferInitDescriptor {
            label: Some("mel-spec sparse bands"),
            contents: bytemuck::cast_slice(&bands),
            usage: ::wgpu::BufferUsages::STORAGE,
        });
        let weights = sparse_filters.band_weights_f32();
        let weights_slice: &[f32] = if weights.is_empty() { &[0.0] } else { weights };
        let mel_weights_buffer = device.create_buffer_init(&::wgpu::util::BufferInitDescriptor {
            label: Some("mel-spec sparse weights"),
            contents: bytemuck::cast_slice(weights_slice),
            usage: ::wgpu::BufferUsages::STORAGE,
        });

        let (
            bluestein_convolution_size,
            bluestein_chirp_buffer,
            bluestein_kernel_buffer,
            fused_tables_buffer,
            use_shared_fft,
        ) = if fft_size.is_power_of_two() {
            let use_shared = fft_size <= MAX_SHARED_FFT_SIZE;
            let fused_tables = if use_shared {
                let twiddles = build_radix2_twiddles(fft_size);
                let slice = if twiddles.is_empty() {
                    &[Complex32 { re: 1.0, im: 0.0 }][..]
                } else {
                    &twiddles[..]
                };
                Some(
                    device.create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec radix2 twiddles"),
                        contents: bytemuck::cast_slice(slice),
                        usage: ::wgpu::BufferUsages::STORAGE,
                    }),
                )
            } else {
                None
            };
            (None, None, None, fused_tables, use_shared)
        } else {
            let (convolution_size, chirp, kernel_fft) = build_bluestein_tables(fft_size);
            let use_shared = convolution_size <= MAX_SHARED_FFT_SIZE;
            if use_shared {
                let twiddles = build_radix2_twiddles(convolution_size);
                let mut packed =
                    Vec::with_capacity(chirp.len() + kernel_fft.len() + twiddles.len());
                packed.extend_from_slice(&chirp);
                packed.extend_from_slice(&kernel_fft);
                packed.extend_from_slice(&twiddles);
                let tables_buf =
                    device.create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec bluestein fused tables"),
                        contents: bytemuck::cast_slice(&packed),
                        usage: ::wgpu::BufferUsages::STORAGE,
                    });
                (Some(convolution_size), None, None, Some(tables_buf), true)
            } else {
                let chirp_buffer =
                    device.create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec bluestein chirp"),
                        contents: bytemuck::cast_slice(&chirp),
                        usage: ::wgpu::BufferUsages::STORAGE,
                    });
                let kernel_buffer =
                    device.create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec bluestein kernel"),
                        contents: bytemuck::cast_slice(&kernel_fft),
                        usage: ::wgpu::BufferUsages::STORAGE,
                    });
                (
                    Some(convolution_size),
                    Some(chirp_buffer),
                    Some(kernel_buffer),
                    None,
                    false,
                )
            }
        };

        Ok(Self {
            adapter_info,
            device,
            queue,
            fft_size,
            hop_size,
            n_mels,
            use_shared_fft,
            window_buffer,
            fused_tables_buffer,
            mel_bands_buffer,
            mel_weights_buffer,
            bluestein_convolution_size,
            bluestein_chirp_buffer,
            bluestein_kernel_buffer,
            fused_mel_bgl,
            shared_radix2_mel_pipeline,
            shared_bluestein_mel_pipeline,
            sparse_mel_bgl,
            sparse_mel_pipeline,
            two_read_one_write_bgl,
            one_read_one_write_bgl,
            window_pipeline,
            bitreverse_pipeline,
            stage_pipeline,
            bluestein_prepare_pipeline,
            pointwise_pipeline,
            conjugate_pipeline,
            bluestein_post_pipeline,
            power_extract_pipeline,
            scratch: Mutex::new(WgpuScratch::default()),
        })
    }

    pub fn adapter_info(&self) -> &::wgpu::AdapterInfo {
        &self.adapter_info
    }

    pub fn compute_mel_spectrogram(&self, samples: &[f32]) -> Result<Vec<Vec<f32>>, WgpuError> {
        let (flat, num_frames) = self.compute_mel_spectrogram_flat(samples)?;
        if num_frames == 0 {
            return Ok(Vec::new());
        }
        Ok(flat
            .chunks_exact(self.n_mels)
            .map(|row| row.to_vec())
            .collect())
    }

    /// Computes normalized Whisper mel spectrograms into a single contiguous
    /// `[num_frames * n_mels]` buffer (frame-major), avoiding per-frame allocations.
    pub fn compute_mel_spectrogram_flat(
        &self,
        samples: &[f32],
    ) -> Result<(Vec<f32>, usize), WgpuError> {
        if samples.len() < self.fft_size {
            return Ok((Vec::new(), 0));
        }
        let total_frames = (samples.len() - self.fft_size) / self.hop_size + 1;
        let max_batch = self.max_frames_per_batch();

        let mut output = Vec::with_capacity(total_frames * self.n_mels);
        let mut frame_start = 0usize;
        while frame_start < total_frames {
            let batch_frames = max_batch.min(total_frames - frame_start);
            let sample_start = frame_start * self.hop_size;
            let sample_end = sample_start + (batch_frames - 1) * self.hop_size + self.fft_size;
            self.compute_batch_into(
                &samples[sample_start..sample_end],
                batch_frames,
                &mut output,
            )?;
            frame_start += batch_frames;
        }

        Ok((output, total_frames))
    }

    fn compute_batch_into(
        &self,
        batch_samples: &[f32],
        num_frames: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), WgpuError> {
        let live_bins = self.fft_size / 2;
        let sample_bytes = size_bytes::<f32>(batch_samples.len());
        let power_bytes = size_bytes::<f32>((num_frames * live_bins).max(1));
        let mel_values_len = num_frames * self.n_mels;
        let mel_bytes = size_bytes::<f32>(mel_values_len);

        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let sample_buffer = WgpuScratch::ensure_buffer(
            &mut scratch.sample_buffer,
            &self.device,
            "mel-spec raw samples",
            sample_bytes,
            ::wgpu::BufferUsages::STORAGE | ::wgpu::BufferUsages::COPY_DST,
        )
        .clone();
        let mel_buffer = WgpuScratch::ensure_buffer(
            &mut scratch.mel_buffer,
            &self.device,
            "mel-spec mel buffer",
            mel_bytes,
            ::wgpu::BufferUsages::STORAGE | ::wgpu::BufferUsages::COPY_SRC,
        )
        .clone();
        let readback_buffer = WgpuScratch::ensure_buffer(
            &mut scratch.readback_buffer,
            &self.device,
            "mel-spec mel readback",
            mel_bytes,
            ::wgpu::BufferUsages::COPY_DST | ::wgpu::BufferUsages::MAP_READ,
        )
        .clone();

        self.queue
            .write_buffer(&sample_buffer, 0, bytemuck::cast_slice(batch_samples));

        let mut encoder = self
            .device
            .create_command_encoder(&::wgpu::CommandEncoderDescriptor {
                label: Some("mel-spec wgpu encoder"),
            });

        if self.use_shared_fft {
            self.encode_fused_shared_mel(
                &mut encoder,
                &sample_buffer,
                &mel_buffer,
                num_frames,
                live_bins,
            );
        } else {
            let power_buffer = WgpuScratch::ensure_buffer(
                &mut scratch.power_buffer,
                &self.device,
                "mel-spec power buffer",
                power_bytes,
                ::wgpu::BufferUsages::STORAGE,
            )
            .clone();
            self.encode_fallback_fft_power(
                &mut encoder,
                &sample_buffer,
                &power_buffer,
                num_frames,
                live_bins,
            );
            self.encode_sparse_mel_norm(
                &mut encoder,
                &power_buffer,
                &mel_buffer,
                num_frames,
                live_bins,
            );
        }

        encoder.copy_buffer_to_buffer(&mel_buffer, 0, &readback_buffer, 0, mel_bytes);

        let submission = self.queue.submit(Some(encoder.finish()));
        let slice = readback_buffer.slice(0..mel_bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(::wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });

        self.device
            .poll(::wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|err| WgpuError::DevicePoll(err.to_string()))?;

        rx.recv()
            .map_err(|err| WgpuError::BufferMap(err.to_string()))?
            .map_err(|err| WgpuError::BufferMap(err.to_string()))?;

        let view = slice.get_mapped_range();
        let mel_values: &[f32] = bytemuck::cast_slice(&view);
        out.extend_from_slice(mel_values);
        drop(view);
        readback_buffer.unmap();

        Ok(())
    }

    fn encode_fused_shared_mel(
        &self,
        encoder: &mut ::wgpu::CommandEncoder,
        sample_buffer: &::wgpu::Buffer,
        mel_buffer: &::wgpu::Buffer,
        num_frames: usize,
        live_bins: usize,
    ) {
        let conv_size = self.bluestein_convolution_size.unwrap_or(self.fft_size);
        let log2_size = conv_size.ilog2();
        let inverse_scale = 1.0 / conv_size as f32;
        let tables_buffer = self
            .fused_tables_buffer
            .as_ref()
            .expect("fused tables exist for shared FFT path");
        let pipeline = if self.bluestein_convolution_size.is_none() {
            &self.shared_radix2_mel_pipeline
        } else {
            &self.shared_bluestein_mel_pipeline
        };

        for frame_offset in (0..num_frames as u32).step_by(MAX_DISPATCH_GROUPS as usize) {
            let chunk_frames = (num_frames as u32 - frame_offset).min(MAX_DISPATCH_GROUPS);
            let uniforms = FusedMelUniforms {
                fft_size: self.fft_size as u32,
                hop_size: self.hop_size as u32,
                num_frames: num_frames as u32,
                log2_size,
                convolution_size: conv_size as u32,
                live_bins: live_bins as u32,
                n_mels: self.n_mels as u32,
                frame_offset,
                inverse_scale,
                log10_scale: std::f32::consts::LOG10_E,
                epsilon: 1.0e-10,
                _pad: 0,
            };
            let uniform_buffer =
                self.device
                    .create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec fused mel uniforms"),
                        contents: bytemuck::bytes_of(&uniforms),
                        usage: ::wgpu::BufferUsages::UNIFORM,
                    });
            let bind_group = self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
                label: Some("mel-spec fused mel bg"),
                layout: &self.fused_mel_bgl,
                entries: &[
                    ::wgpu::BindGroupEntry {
                        binding: 0,
                        resource: sample_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.window_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 2,
                        resource: tables_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.mel_bands_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.mel_weights_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 5,
                        resource: mel_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 6,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                ],
            });
            dispatch_compute(encoder, pipeline, &bind_group, chunk_frames);
        }
    }

    fn encode_sparse_mel_norm(
        &self,
        encoder: &mut ::wgpu::CommandEncoder,
        power_buffer: &::wgpu::Buffer,
        mel_buffer: &::wgpu::Buffer,
        num_frames: usize,
        live_bins: usize,
    ) {
        for frame_offset in (0..num_frames as u32).step_by(MAX_DISPATCH_GROUPS as usize) {
            let chunk_frames = (num_frames as u32 - frame_offset).min(MAX_DISPATCH_GROUPS);
            let uniforms = SparseMelUniforms {
                num_frames: num_frames as u32,
                n_mels: self.n_mels as u32,
                live_bins: live_bins as u32,
                frame_offset,
                log10_scale: std::f32::consts::LOG10_E,
                epsilon: 1.0e-10,
                _pad0: 0,
                _pad1: 0,
            };
            let uniform_buffer =
                self.device
                    .create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec sparse mel uniforms"),
                        contents: bytemuck::bytes_of(&uniforms),
                        usage: ::wgpu::BufferUsages::UNIFORM,
                    });
            let bind_group = self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
                label: Some("mel-spec sparse mel bg"),
                layout: &self.sparse_mel_bgl,
                entries: &[
                    ::wgpu::BindGroupEntry {
                        binding: 0,
                        resource: power_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.mel_bands_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.mel_weights_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 3,
                        resource: mel_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 4,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                ],
            });
            dispatch_compute(encoder, &self.sparse_mel_pipeline, &bind_group, chunk_frames);
        }
    }

    fn encode_fallback_fft_power(
        &self,
        encoder: &mut ::wgpu::CommandEncoder,
        sample_buffer: &::wgpu::Buffer,
        power_buffer: &::wgpu::Buffer,
        num_frames: usize,
        live_bins: usize,
    ) {
        let max_invocations = MAX_DISPATCH_GROUPS * WORKGROUP_SIZE;
        let complex_bytes = size_bytes::<Complex32>(num_frames * self.fft_size);
        let input_buffer = create_storage_buffer(
            &self.device,
            "mel-spec fft input",
            complex_bytes,
            ::wgpu::BufferUsages::empty(),
        );

        let win_total = (num_frames * self.fft_size) as u32;
        for dispatch_offset in (0..win_total).step_by(max_invocations as usize) {
            let chunk = (win_total - dispatch_offset).min(max_invocations);
            let uniforms = WindowUniforms {
                fft_size: self.fft_size as u32,
                hop_size: self.hop_size as u32,
                num_frames: num_frames as u32,
                dispatch_offset,
            };
            let uniform_buffer =
                self.device
                    .create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec window uniforms"),
                        contents: bytemuck::bytes_of(&uniforms),
                        usage: ::wgpu::BufferUsages::UNIFORM,
                    });
            let bg = self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
                label: Some("mel-spec window bg"),
                layout: &self.two_read_one_write_bgl,
                entries: &[
                    ::wgpu::BindGroupEntry {
                        binding: 0,
                        resource: sample_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.window_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 2,
                        resource: input_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                ],
            });
            dispatch_compute(encoder, &self.window_pipeline, &bg, dispatch_count(chunk));
        }

        let fft_buffer = if self.fft_size.is_power_of_two() {
            let scratch_buffer = create_storage_buffer(
                &self.device,
                "mel-spec fft scratch",
                complex_bytes,
                ::wgpu::BufferUsages::empty(),
            );
            self.encode_radix2_fft(
                encoder,
                &input_buffer,
                &scratch_buffer,
                num_frames,
                self.fft_size,
                max_invocations,
            )
        } else {
            let output_buffer = create_storage_buffer(
                &self.device,
                "mel-spec bluestein output",
                complex_bytes,
                ::wgpu::BufferUsages::empty(),
            );
            self.encode_bluestein_fft(
                encoder,
                &input_buffer,
                &output_buffer,
                num_frames,
                max_invocations,
            );
            output_buffer
        };

        if live_bins == 0 {
            return;
        }
        let pwr_total = (num_frames * live_bins) as u32;
        for dispatch_offset in (0..pwr_total).step_by(max_invocations as usize) {
            let chunk = (pwr_total - dispatch_offset).min(max_invocations);
            let uniforms = PowerExtractUniforms {
                fft_size: self.fft_size as u32,
                live_bins: live_bins as u32,
                num_frames: num_frames as u32,
                dispatch_offset,
            };
            let uniform_buffer =
                self.device
                    .create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec power extract uniforms"),
                        contents: bytemuck::bytes_of(&uniforms),
                        usage: ::wgpu::BufferUsages::UNIFORM,
                    });
            let bg = self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
                label: Some("mel-spec power extract bg"),
                layout: &self.one_read_one_write_bgl,
                entries: &[
                    ::wgpu::BindGroupEntry {
                        binding: 0,
                        resource: fft_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 1,
                        resource: power_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                ],
            });
            dispatch_compute(
                encoder,
                &self.power_extract_pipeline,
                &bg,
                dispatch_count(chunk),
            );
        }
    }

    fn max_frames_per_batch(&self) -> usize {
        let max_storage = self.device.limits().max_storage_buffer_binding_size;
        let max_sample_bytes = max_storage.saturating_sub(size_bytes::<f32>(self.fft_size));
        let hop_bytes = size_bytes::<f32>(self.hop_size);
        let max_sample_frames = (max_sample_bytes / hop_bytes).saturating_add(1).max(1) as usize;
        let power_frame_bytes = size_bytes::<f32>((self.fft_size / 2).max(1));
        let max_power_frames = (max_storage / power_frame_bytes).max(1) as usize;
        let mel_frame_bytes = size_bytes::<f32>(self.n_mels);
        let max_mel_frames = (max_storage / mel_frame_bytes).max(1) as usize;

        let mut limit = max_sample_frames.min(max_power_frames).min(max_mel_frames);
        if !self.use_shared_fft {
            let complex_fft_size = self.bluestein_convolution_size.unwrap_or(self.fft_size);
            let complex_frame_bytes = size_bytes::<Complex32>(complex_fft_size);
            let max_fft_frames = (max_storage / complex_frame_bytes).max(1) as usize;
            limit = limit.min(max_fft_frames);
        }
        limit.max(1)
    }

    fn encode_radix2_fft(
        &self,
        encoder: &mut ::wgpu::CommandEncoder,
        input_buffer: &::wgpu::Buffer,
        scratch_buffer: &::wgpu::Buffer,
        num_frames: usize,
        fft_size: usize,
        max_invocations_per_dispatch: u32,
    ) -> ::wgpu::Buffer {
        let bitreverse_total = (num_frames * fft_size) as u32;
        for dispatch_offset in (0..bitreverse_total).step_by(max_invocations_per_dispatch as usize)
        {
            let chunk_invocations =
                (bitreverse_total - dispatch_offset).min(max_invocations_per_dispatch);
            let bitreverse_uniforms = BitReverseUniforms {
                fft_size: fft_size as u32,
                num_frames: num_frames as u32,
                log2_size: fft_size.ilog2(),
                dispatch_offset,
            };
            let bitreverse_uniform_buffer =
                self.device
                    .create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec bitreverse uniforms"),
                        contents: bytemuck::bytes_of(&bitreverse_uniforms),
                        usage: ::wgpu::BufferUsages::UNIFORM,
                    });
            let bitreverse_bind_group =
                self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
                    label: Some("mel-spec bitreverse bind group"),
                    layout: &self.one_read_one_write_bgl,
                    entries: &[
                        ::wgpu::BindGroupEntry {
                            binding: 0,
                            resource: input_buffer.as_entire_binding(),
                        },
                        ::wgpu::BindGroupEntry {
                            binding: 1,
                            resource: scratch_buffer.as_entire_binding(),
                        },
                        ::wgpu::BindGroupEntry {
                            binding: 2,
                            resource: bitreverse_uniform_buffer.as_entire_binding(),
                        },
                    ],
                });

            dispatch_compute(
                encoder,
                &self.bitreverse_pipeline,
                &bitreverse_bind_group,
                dispatch_count(chunk_invocations),
            );
        }

        let mut read_from_scratch = true;
        let mut stage_len = 2usize;
        while stage_len <= fft_size {
            let half_len = stage_len / 2;
            let (src_buffer, dst_buffer) = if read_from_scratch {
                (scratch_buffer, input_buffer)
            } else {
                (input_buffer, scratch_buffer)
            };

            let stage_total = (num_frames * fft_size / 2) as u32;
            for dispatch_offset in (0..stage_total).step_by(max_invocations_per_dispatch as usize) {
                let chunk_invocations =
                    (stage_total - dispatch_offset).min(max_invocations_per_dispatch);
                let stage_uniforms = StageUniforms {
                    fft_size: fft_size as u32,
                    num_frames: num_frames as u32,
                    stage_len: stage_len as u32,
                    half_len: half_len as u32,
                    dispatch_offset,
                    _pad: 0,
                };
                let stage_uniform_buffer =
                    self.device
                        .create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                            label: Some("mel-spec stage uniforms"),
                            contents: bytemuck::bytes_of(&stage_uniforms),
                            usage: ::wgpu::BufferUsages::UNIFORM,
                        });

                let stage_bind_group =
                    self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
                        label: Some("mel-spec stage bind group"),
                        layout: &self.one_read_one_write_bgl,
                        entries: &[
                            ::wgpu::BindGroupEntry {
                                binding: 0,
                                resource: src_buffer.as_entire_binding(),
                            },
                            ::wgpu::BindGroupEntry {
                                binding: 1,
                                resource: dst_buffer.as_entire_binding(),
                            },
                            ::wgpu::BindGroupEntry {
                                binding: 2,
                                resource: stage_uniform_buffer.as_entire_binding(),
                            },
                        ],
                    });

                dispatch_compute(
                    encoder,
                    &self.stage_pipeline,
                    &stage_bind_group,
                    dispatch_count(chunk_invocations),
                );
            }

            read_from_scratch = !read_from_scratch;
            stage_len *= 2;
        }

        if read_from_scratch {
            scratch_buffer.clone()
        } else {
            input_buffer.clone()
        }
    }

    fn encode_bluestein_fft(
        &self,
        encoder: &mut ::wgpu::CommandEncoder,
        input_buffer: &::wgpu::Buffer,
        output_buffer: &::wgpu::Buffer,
        num_frames: usize,
        max_invocations_per_dispatch: u32,
    ) {
        let convolution_size = self
            .bluestein_convolution_size
            .expect("bluestein size is only needed for non-power-of-two FFTs");
        let chirp_buffer = self
            .bluestein_chirp_buffer
            .as_ref()
            .expect("bluestein chirp buffer is only needed for non-power-of-two FFTs");
        let kernel_buffer = self
            .bluestein_kernel_buffer
            .as_ref()
            .expect("bluestein kernel buffer is only needed for non-power-of-two FFTs");
        let convolution_bytes = size_bytes::<Complex32>(num_frames * convolution_size);

        let prepared_buffer = create_storage_buffer(
            &self.device,
            "mel-spec bluestein prepared",
            convolution_bytes,
            ::wgpu::BufferUsages::empty(),
        );
        let scratch_buffer = create_storage_buffer(
            &self.device,
            "mel-spec bluestein scratch",
            convolution_bytes,
            ::wgpu::BufferUsages::empty(),
        );
        let pointwise_buffer = create_storage_buffer(
            &self.device,
            "mel-spec bluestein pointwise",
            convolution_bytes,
            ::wgpu::BufferUsages::empty(),
        );

        self.encode_bluestein_prepare(
            encoder,
            input_buffer,
            chirp_buffer,
            &prepared_buffer,
            num_frames,
            convolution_size,
            max_invocations_per_dispatch,
        );

        let prepared_fft = self.encode_radix2_fft(
            encoder,
            &prepared_buffer,
            &scratch_buffer,
            num_frames,
            convolution_size,
            max_invocations_per_dispatch,
        );

        self.encode_pointwise_multiply(
            encoder,
            &prepared_fft,
            kernel_buffer,
            &pointwise_buffer,
            num_frames,
            convolution_size,
        );

        self.encode_conjugate(
            encoder,
            &pointwise_buffer,
            &prepared_buffer,
            num_frames * convolution_size,
            max_invocations_per_dispatch,
            1.0,
        );

        let inverse_fft_ready = self.encode_radix2_fft(
            encoder,
            &prepared_buffer,
            &scratch_buffer,
            num_frames,
            convolution_size,
            max_invocations_per_dispatch,
        );

        self.encode_bluestein_postprocess(
            encoder,
            &inverse_fft_ready,
            chirp_buffer,
            output_buffer,
            num_frames,
            convolution_size,
            max_invocations_per_dispatch,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bluestein_prepare(
        &self,
        encoder: &mut ::wgpu::CommandEncoder,
        input_buffer: &::wgpu::Buffer,
        chirp_buffer: &::wgpu::Buffer,
        output_buffer: &::wgpu::Buffer,
        num_frames: usize,
        convolution_size: usize,
        max_invocations_per_dispatch: u32,
    ) {
        let total = (num_frames * convolution_size) as u32;
        for dispatch_offset in (0..total).step_by(max_invocations_per_dispatch as usize) {
            let chunk_invocations = (total - dispatch_offset).min(max_invocations_per_dispatch);
            let uniforms = BluesteinPrepareUniforms {
                fft_size: self.fft_size as u32,
                convolution_size: convolution_size as u32,
                num_frames: num_frames as u32,
                dispatch_offset,
            };
            let uniform_buffer =
                self.device
                    .create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec bluestein prepare uniforms"),
                        contents: bytemuck::bytes_of(&uniforms),
                        usage: ::wgpu::BufferUsages::UNIFORM,
                    });
            let bind_group = self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
                label: Some("mel-spec bluestein prepare bind group"),
                layout: &self.two_read_one_write_bgl,
                entries: &[
                    ::wgpu::BindGroupEntry {
                        binding: 0,
                        resource: input_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 1,
                        resource: chirp_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 2,
                        resource: output_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                ],
            });

            dispatch_compute(
                encoder,
                &self.bluestein_prepare_pipeline,
                &bind_group,
                dispatch_count(chunk_invocations),
            );
        }
    }

    fn encode_pointwise_multiply(
        &self,
        encoder: &mut ::wgpu::CommandEncoder,
        left_buffer: &::wgpu::Buffer,
        right_buffer: &::wgpu::Buffer,
        output_buffer: &::wgpu::Buffer,
        num_frames: usize,
        fft_size: usize,
    ) {
        let max_invocations_per_dispatch = MAX_DISPATCH_GROUPS * WORKGROUP_SIZE;
        let total = (num_frames * fft_size) as u32;
        for dispatch_offset in (0..total).step_by(max_invocations_per_dispatch as usize) {
            let chunk_invocations = (total - dispatch_offset).min(max_invocations_per_dispatch);
            let uniforms = PointwiseUniforms {
                fft_size: fft_size as u32,
                num_frames: num_frames as u32,
                dispatch_offset,
                _pad: 0,
            };
            let uniform_buffer =
                self.device
                    .create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec pointwise uniforms"),
                        contents: bytemuck::bytes_of(&uniforms),
                        usage: ::wgpu::BufferUsages::UNIFORM,
                    });
            let bind_group = self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
                label: Some("mel-spec pointwise bind group"),
                layout: &self.two_read_one_write_bgl,
                entries: &[
                    ::wgpu::BindGroupEntry {
                        binding: 0,
                        resource: left_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 1,
                        resource: right_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 2,
                        resource: output_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                ],
            });

            dispatch_compute(
                encoder,
                &self.pointwise_pipeline,
                &bind_group,
                dispatch_count(chunk_invocations),
            );
        }
    }

    fn encode_conjugate(
        &self,
        encoder: &mut ::wgpu::CommandEncoder,
        input_buffer: &::wgpu::Buffer,
        output_buffer: &::wgpu::Buffer,
        total_len: usize,
        max_invocations_per_dispatch: u32,
        scale: f32,
    ) {
        let total = total_len as u32;
        for dispatch_offset in (0..total).step_by(max_invocations_per_dispatch as usize) {
            let chunk_invocations = (total - dispatch_offset).min(max_invocations_per_dispatch);
            let uniforms = ConjugateUniforms {
                total_len: total,
                dispatch_offset,
                scale,
                _pad: 0,
            };
            let uniform_buffer =
                self.device
                    .create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec conjugate uniforms"),
                        contents: bytemuck::bytes_of(&uniforms),
                        usage: ::wgpu::BufferUsages::UNIFORM,
                    });
            let bind_group = self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
                label: Some("mel-spec conjugate bind group"),
                layout: &self.one_read_one_write_bgl,
                entries: &[
                    ::wgpu::BindGroupEntry {
                        binding: 0,
                        resource: input_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 1,
                        resource: output_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                ],
            });

            dispatch_compute(
                encoder,
                &self.conjugate_pipeline,
                &bind_group,
                dispatch_count(chunk_invocations),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bluestein_postprocess(
        &self,
        encoder: &mut ::wgpu::CommandEncoder,
        input_buffer: &::wgpu::Buffer,
        chirp_buffer: &::wgpu::Buffer,
        output_buffer: &::wgpu::Buffer,
        num_frames: usize,
        convolution_size: usize,
        max_invocations_per_dispatch: u32,
    ) {
        let total = (num_frames * self.fft_size) as u32;
        for dispatch_offset in (0..total).step_by(max_invocations_per_dispatch as usize) {
            let chunk_invocations = (total - dispatch_offset).min(max_invocations_per_dispatch);
            let uniforms = BluesteinPostUniforms {
                fft_size: self.fft_size as u32,
                convolution_size: convolution_size as u32,
                num_frames: num_frames as u32,
                dispatch_offset,
                inverse_scale: 1.0 / convolution_size as f32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let uniform_buffer =
                self.device
                    .create_buffer_init(&::wgpu::util::BufferInitDescriptor {
                        label: Some("mel-spec bluestein post uniforms"),
                        contents: bytemuck::bytes_of(&uniforms),
                        usage: ::wgpu::BufferUsages::UNIFORM,
                    });
            let bind_group = self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
                label: Some("mel-spec bluestein post bind group"),
                layout: &self.two_read_one_write_bgl,
                entries: &[
                    ::wgpu::BindGroupEntry {
                        binding: 0,
                        resource: input_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 1,
                        resource: chirp_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 2,
                        resource: output_buffer.as_entire_binding(),
                    },
                    ::wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                ],
            });

            dispatch_compute(
                encoder,
                &self.bluestein_post_pipeline,
                &bind_group,
                dispatch_count(chunk_invocations),
            );
        }
    }
}

/// Precomputes radix-2 twiddle factors `exp(-2*pi*i*k/N)` for `k in 0..N/2` in `f64`.
fn build_radix2_twiddles(n: usize) -> Vec<Complex32> {
    let half = n / 2;
    (0..half)
        .map(|k| {
            let angle = -2.0 * std::f64::consts::PI * (k as f64) / (n as f64);
            let (sin_a, cos_a) = angle.sin_cos();
            Complex32 {
                re: cos_a as f32,
                im: sin_a as f32,
            }
        })
        .collect()
}

/// Builds the Bluestein chirp `exp(-i * pi * n^2 / N)` and kernel FFT in `f64`
/// using exact modular reduction `n^2 mod (2 * N)` so phase stays exact even
/// for large `fft_size`.
fn build_bluestein_tables(fft_size: usize) -> (usize, Vec<Complex32>, Vec<Complex32>) {
    let convolution_size = (fft_size.saturating_mul(2).saturating_sub(1)).next_power_of_two();
    let modulus = (fft_size as u128) * 2;
    let mut chirp = Vec::with_capacity(fft_size);
    let mut kernel = vec![FftComplex64::new(0.0, 0.0); convolution_size];

    for n in 0..fft_size {
        let sq = ((n as u128) * (n as u128)) % modulus;
        let angle = std::f64::consts::PI * (sq as f64) / (fft_size as f64);
        let (sin_a, cos_a) = angle.sin_cos();
        chirp.push(Complex32 {
            re: cos_a as f32,
            im: (-sin_a) as f32,
        });
        let k_val = FftComplex64::new(cos_a, sin_a);
        kernel[n] = k_val;
        if n != 0 {
            kernel[convolution_size - n] = k_val;
        }
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(convolution_size);
    fft.process(&mut kernel);

    let kernel_f32 = kernel
        .into_iter()
        .map(|value| Complex32 {
            re: value.re as f32,
            im: value.im as f32,
        })
        .collect();

    (convolution_size, chirp, kernel_f32)
}

fn create_pipeline(
    device: &::wgpu::Device,
    shader: &::wgpu::ShaderModule,
    bind_group_layout: &::wgpu::BindGroupLayout,
    entry_point: &'static str,
    label: &'static str,
) -> ::wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&::wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    });

    device.create_compute_pipeline(&::wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: ::wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn create_storage_buffer(
    device: &::wgpu::Device,
    label: &'static str,
    size: u64,
    extra_usage: ::wgpu::BufferUsages,
) -> ::wgpu::Buffer {
    device.create_buffer(&::wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4),
        usage: ::wgpu::BufferUsages::STORAGE | extra_usage,
        mapped_at_creation: false,
    })
}

fn storage_layout_entry(binding: u32, read_only: bool) -> ::wgpu::BindGroupLayoutEntry {
    ::wgpu::BindGroupLayoutEntry {
        binding,
        visibility: ::wgpu::ShaderStages::COMPUTE,
        ty: ::wgpu::BindingType::Buffer {
            ty: ::wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_layout_entry(binding: u32) -> ::wgpu::BindGroupLayoutEntry {
    ::wgpu::BindGroupLayoutEntry {
        binding,
        visibility: ::wgpu::ShaderStages::COMPUTE,
        ty: ::wgpu::BindingType::Buffer {
            ty: ::wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn dispatch_compute(
    encoder: &mut ::wgpu::CommandEncoder,
    pipeline: &::wgpu::ComputePipeline,
    bind_group: &::wgpu::BindGroup,
    x_groups: u32,
) {
    let mut pass = encoder.begin_compute_pass(&::wgpu::ComputePassDescriptor {
        label: Some("mel-spec compute pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(x_groups, 1, 1);
}

fn dispatch_count(total_invocations: u32) -> u32 {
    total_invocations.div_ceil(WORKGROUP_SIZE)
}

fn size_bytes<T>(len: usize) -> u64 {
    (std::mem::size_of::<T>() * len) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn assert_wgpu_matches_cpu(fft_size: usize, hop_size: usize, n_mels: usize, max_tol: f32) {
        let sampling_rate = 16_000.0;
        let samples = (0..16_384)
            .map(|i| {
                let t = i as f32 / sampling_rate as f32;
                0.6 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.10 * (2.0 * std::f32::consts::PI * 880.0 * t).sin()
                    + 0.05 * (2.0 * std::f32::consts::PI * 1760.0 * t).sin()
            })
            .collect::<Vec<_>>();

        let cpu = crate::stft::Spectrogram::compute_mel_spectrogram_cpu(
            &samples,
            fft_size,
            hop_size,
            n_mels,
            sampling_rate,
        );

        let gpu = match WgpuMelSpectrogram::new(fft_size, hop_size, sampling_rate, n_mels) {
            Ok(gpu) => gpu,
            Err(err) => {
                eprintln!("Skipping wgpu fft_size={fft_size} test: {err}");
                return;
            }
        };

        let gpu_out = gpu
            .compute_mel_spectrogram(&samples)
            .expect("wgpu mel spectrogram");

        assert_eq!(cpu.len(), gpu_out.len(), "frame count mismatch");

        let mut max_delta = 0.0f32;
        let mut sum_delta = 0.0f32;
        let mut count = 0usize;
        for (cpu_frame, gpu_frame) in cpu.iter().zip(gpu_out.iter()) {
            assert_eq!(cpu_frame.len(), gpu_frame.len(), "mel width mismatch");
            for (&cpu_value, &gpu_value) in cpu_frame.iter().zip(gpu_frame.iter()) {
                let delta = (cpu_value - gpu_value).abs();
                max_delta = max_delta.max(delta);
                sum_delta += delta;
                count += 1;
            }
        }

        let mean_delta = sum_delta / count as f32;
        eprintln!(
            "wgpu fft_size={fft_size} n_mels={n_mels}: max_delta={max_delta:.6}, mean_delta={mean_delta:.6}"
        );
        assert!(
            max_delta < max_tol,
            "fft_size={fft_size} max delta too large: {max_delta}, mean delta: {mean_delta}"
        );
        assert!(
            mean_delta < 0.005,
            "fft_size={fft_size} mean delta too large: {mean_delta}"
        );
    }

    #[test]
    fn wgpu_matches_cpu_for_power_of_two_fft() {
        assert_wgpu_matches_cpu(512, 160, 80, 0.002);
    }

    #[test]
    fn wgpu_matches_cpu_for_whisper_fft_400() {
        assert_wgpu_matches_cpu(400, 160, 80, 0.002);
    }

    #[test]
    fn wgpu_matches_cpu_for_large_fallback_ffts_and_128_mels() {
        // Large power-of-two fallback (> 1024)
        assert_wgpu_matches_cpu(2048, 512, 128, 0.002);
        // Large Bluestein fallback (convolution_size = 2048 > 1024)
        assert_wgpu_matches_cpu(600, 160, 80, 0.002);
    }

    #[test]
    #[ignore]
    fn benchmark_wgpu_vs_cpu() {
        let fft_size = 512;
        let hop_size = 160;
        let n_mels = 80;
        let sampling_rate = 16_000.0;

        let startup_begin = Instant::now();
        let gpu = match WgpuMelSpectrogram::new(fft_size, hop_size, sampling_rate, n_mels) {
            Ok(gpu) => gpu,
            Err(err) => {
                eprintln!("Skipping wgpu benchmark: {err}");
                return;
            }
        };
        let startup_elapsed = startup_begin.elapsed();
        let adapter = gpu.adapter_info();
        println!(
            "GPU adapter: {} {} ({:?})",
            adapter.vendor, adapter.name, adapter.backend
        );
        println!(
            "GPU startup: {:.2} ms",
            startup_elapsed.as_secs_f64() * 1000.0
        );

        for seconds in [10usize, 60usize, 300usize] {
            let sample_count = seconds * sampling_rate as usize;
            let samples = (0..sample_count)
                .map(|i| {
                    let t = i as f32 / sampling_rate as f32;
                    0.6 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                        + 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                        + 0.10 * (2.0 * std::f32::consts::PI * 880.0 * t).sin()
                        + 0.05 * (2.0 * std::f32::consts::PI * 1760.0 * t).sin()
                })
                .collect::<Vec<_>>();

            let warmup = gpu
                .compute_mel_spectrogram(&samples)
                .expect("wgpu warmup mel spectrogram");
            assert!(!warmup.is_empty(), "expected non-empty warmup output");

            let cpu_begin = Instant::now();
            let cpu = crate::stft::Spectrogram::compute_mel_spectrogram_cpu(
                &samples,
                fft_size,
                hop_size,
                n_mels,
                sampling_rate,
            );
            let cpu_elapsed = cpu_begin.elapsed();

            let gpu_begin = Instant::now();
            let gpu_out = gpu
                .compute_mel_spectrogram(&samples)
                .expect("wgpu mel spectrogram");
            let gpu_elapsed = gpu_begin.elapsed();

            let flat_begin = Instant::now();
            let (_, flat_frames) = gpu
                .compute_mel_spectrogram_flat(&samples)
                .expect("wgpu flat mel spectrogram");
            let flat_elapsed = flat_begin.elapsed();

            assert_eq!(cpu.len(), gpu_out.len(), "frame count mismatch");
            assert_eq!(cpu.len(), flat_frames, "flat frame count mismatch");

            let speedup = cpu_elapsed.as_secs_f64() / gpu_elapsed.as_secs_f64().max(f64::EPSILON);
            let flat_speedup =
                cpu_elapsed.as_secs_f64() / flat_elapsed.as_secs_f64().max(f64::EPSILON);
            println!(
                "{}s audio: CPU {:.2} ms, GPU {:.2} ms (x{:.2}), GPU flat {:.2} ms (x{:.2})",
                seconds,
                cpu_elapsed.as_secs_f64() * 1000.0,
                gpu_elapsed.as_secs_f64() * 1000.0,
                speedup,
                flat_elapsed.as_secs_f64() * 1000.0,
                flat_speedup
            );
        }
    }

    #[test]
    #[ignore]
    fn benchmark_wgpu_vs_cpu_whisper_fft_400() {
        let fft_size = 400;
        let hop_size = 160;
        let n_mels = 80;
        let sampling_rate = 16_000.0;

        let startup_begin = Instant::now();
        let gpu = match WgpuMelSpectrogram::new(fft_size, hop_size, sampling_rate, n_mels) {
            Ok(gpu) => gpu,
            Err(err) => {
                eprintln!("Skipping wgpu benchmark: {err}");
                return;
            }
        };
        let startup_elapsed = startup_begin.elapsed();
        let adapter = gpu.adapter_info();
        println!(
            "GPU adapter: {} {} ({:?})",
            adapter.vendor, adapter.name, adapter.backend
        );
        println!(
            "GPU startup: {:.2} ms",
            startup_elapsed.as_secs_f64() * 1000.0
        );

        for seconds in [10usize, 60usize, 300usize] {
            let sample_count = seconds * sampling_rate as usize;
            let samples = (0..sample_count)
                .map(|i| {
                    let t = i as f32 / sampling_rate as f32;
                    0.6 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                        + 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                        + 0.10 * (2.0 * std::f32::consts::PI * 880.0 * t).sin()
                        + 0.05 * (2.0 * std::f32::consts::PI * 1760.0 * t).sin()
                })
                .collect::<Vec<_>>();

            let warmup = gpu
                .compute_mel_spectrogram(&samples)
                .expect("wgpu warmup mel spectrogram");
            assert!(!warmup.is_empty(), "expected non-empty warmup output");

            let cpu_begin = Instant::now();
            let cpu = crate::stft::Spectrogram::compute_mel_spectrogram_cpu(
                &samples,
                fft_size,
                hop_size,
                n_mels,
                sampling_rate,
            );
            let cpu_elapsed = cpu_begin.elapsed();

            let gpu_begin = Instant::now();
            let gpu_out = gpu
                .compute_mel_spectrogram(&samples)
                .expect("wgpu mel spectrogram");
            let gpu_elapsed = gpu_begin.elapsed();

            let flat_begin = Instant::now();
            let (_, flat_frames) = gpu
                .compute_mel_spectrogram_flat(&samples)
                .expect("wgpu flat mel spectrogram");
            let flat_elapsed = flat_begin.elapsed();

            assert_eq!(cpu.len(), gpu_out.len(), "frame count mismatch");
            assert_eq!(cpu.len(), flat_frames, "flat frame count mismatch");

            let speedup = cpu_elapsed.as_secs_f64() / gpu_elapsed.as_secs_f64().max(f64::EPSILON);
            let flat_speedup =
                cpu_elapsed.as_secs_f64() / flat_elapsed.as_secs_f64().max(f64::EPSILON);
            println!(
                "{}s audio: CPU {:.2} ms, GPU {:.2} ms (x{:.2}), GPU flat {:.2} ms (x{:.2})",
                seconds,
                cpu_elapsed.as_secs_f64() * 1000.0,
                gpu_elapsed.as_secs_f64() * 1000.0,
                speedup,
                flat_elapsed.as_secs_f64() * 1000.0,
                flat_speedup
            );
        }
    }
}
