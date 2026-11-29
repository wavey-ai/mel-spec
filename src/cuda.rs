use crate::mel::SparseMelFilterbank;
use crate::stft::hann_window;
use std::ffi::c_void;
use std::fmt;
use std::mem::size_of;
use std::ptr;
use std::slice;

const TARGET_BATCH_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug)]
pub enum CudaError {
    Runtime(String),
    Unavailable(&'static str),
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runtime(msg) => write!(f, "CUDA error: {msg}"),
            Self::Unavailable(msg) => write!(f, "CUDA unavailable: {msg}"),
        }
    }
}

impl std::error::Error for CudaError {}

pub struct CudaMelSpectrogram {
    d_window: ffi::DeviceBuf,
    d_bands: ffi::DeviceBuf,
    d_weights: ffi::DeviceBuf,
    d_samples: ffi::DeviceBuf,
    d_samples_cap: usize,
    d_mel_out: ffi::DeviceBuf,
    h_mel_out: ffi::PinnedHostBuf<f32>,
    fft_size: usize,
    hop_size: usize,
    max_frames_per_batch: usize,
    n_mels: usize,
    plan: ffi::CudaPlan,
}

impl CudaMelSpectrogram {
    pub fn new(
        fft_size: usize,
        hop_size: usize,
        sampling_rate: f64,
        n_mels: usize,
    ) -> Result<Self, CudaError> {
        if fft_size == 0 || hop_size == 0 || n_mels == 0 {
            return Err(CudaError::Unavailable(
                "fft_size, hop_size, and n_mels must be non-zero",
            ));
        }

        let max_frames_per_batch = max_frames_per_batch(fft_size, n_mels);
        let plan = ffi::CudaPlan::new(fft_size, max_frames_per_batch)?;

        let window = hann_window(fft_size);
        let window_bytes = size_bytes::<f64>(window.len());
        let d_window = ffi::DeviceBuf::alloc(window_bytes)?;
        ffi::memcpy_h2d_async(
            d_window.as_mut_ptr(),
            window.as_ptr() as *const c_void,
            window_bytes,
            plan.stream(),
        )?;

        let sparse =
            SparseMelFilterbank::from_mel(sampling_rate, fft_size, n_mels, None, None, false, true);
        let bands: Vec<ffi::GpuMelBand> = sparse
            .gpu_bands()
            .into_iter()
            .map(|(start_bin, offset, len)| ffi::GpuMelBand {
                start_bin: start_bin as i32,
                offset: offset as i32,
                len: len as i32,
            })
            .collect();
        let band_bytes = size_bytes::<ffi::GpuMelBand>(bands.len());
        let d_bands = ffi::DeviceBuf::alloc(band_bytes)?;
        ffi::memcpy_h2d_async(
            d_bands.as_mut_ptr(),
            bands.as_ptr() as *const c_void,
            band_bytes,
            plan.stream(),
        )?;

        let weights = sparse.band_weights_f64();
        let weights_slice: &[f64] = if weights.is_empty() { &[0.0] } else { weights };
        let weight_bytes = size_bytes::<f64>(weights_slice.len());
        let d_weights = ffi::DeviceBuf::alloc(weight_bytes)?;
        ffi::memcpy_h2d_async(
            d_weights.as_mut_ptr(),
            weights_slice.as_ptr() as *const c_void,
            weight_bytes,
            plan.stream(),
        )?;
        ffi::stream_sync(plan.stream())?;

        let init_samples = (max_frames_per_batch - 1) * hop_size + fft_size;
        let d_samples = ffi::DeviceBuf::alloc(size_bytes::<f32>(init_samples))?;

        let mel_output_bytes = size_bytes::<f32>(max_frames_per_batch * n_mels);
        let d_mel_out = ffi::DeviceBuf::alloc(mel_output_bytes)?;
        let h_mel_out = ffi::PinnedHostBuf::<f32>::alloc(max_frames_per_batch * n_mels)?;

        Ok(Self {
            d_window,
            d_bands,
            d_weights,
            d_samples,
            d_samples_cap: init_samples,
            d_mel_out,
            h_mel_out,
            fft_size,
            hop_size,
            max_frames_per_batch,
            n_mels,
            plan,
        })
    }

    pub fn max_frames_per_batch(&self) -> usize {
        self.max_frames_per_batch
    }

    pub fn compute_mel_spectrogram(&mut self, samples: &[f32]) -> Result<Vec<Vec<f32>>, CudaError> {
        let (flat, total_frames) = self.compute_mel_spectrogram_flat(samples)?;
        if total_frames == 0 {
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
        &mut self,
        samples: &[f32],
    ) -> Result<(Vec<f32>, usize), CudaError> {
        if samples.len() < self.fft_size {
            return Ok((Vec::new(), 0));
        }

        let total_frames = (samples.len() - self.fft_size) / self.hop_size + 1;
        let mut output = Vec::with_capacity(total_frames * self.n_mels);
        let mut frame_start = 0usize;

        while frame_start < total_frames {
            let batch_frames = self.max_frames_per_batch.min(total_frames - frame_start);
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
        &mut self,
        batch_samples: &[f32],
        frames: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), CudaError> {
        if batch_samples.len() > self.d_samples_cap {
            self.d_samples = ffi::DeviceBuf::alloc(size_bytes::<f32>(batch_samples.len()))?;
            self.d_samples_cap = batch_samples.len();
        }

        let sample_bytes = size_bytes::<f32>(batch_samples.len());
        ffi::memcpy_h2d_async(
            self.d_samples.as_mut_ptr(),
            batch_samples.as_ptr() as *const c_void,
            sample_bytes,
            self.plan.stream(),
        )?;

        ffi::launch_window_frames(
            self.d_samples.as_ptr() as *const f32,
            self.d_window.as_ptr() as *const f64,
            self.plan.input_device_ptr(),
            frames,
            self.fft_size,
            self.hop_size,
            self.plan.stream(),
        )?;

        self.plan.exec_d2z(frames)?;

        ffi::launch_sparse_mel_norm(
            self.plan.output_device_ptr(),
            self.d_mel_out.as_mut_ptr() as *mut f32,
            self.d_bands.as_ptr() as *const ffi::GpuMelBand,
            self.d_weights.as_ptr() as *const f64,
            frames,
            self.fft_size,
            self.n_mels,
            self.plan.stream(),
        )?;

        let mel_count = frames * self.n_mels;
        let mel_output_bytes = size_bytes::<f32>(mel_count);
        ffi::memcpy_d2h_async(
            self.h_mel_out.as_mut_ptr() as *mut c_void,
            self.d_mel_out.as_ptr(),
            mel_output_bytes,
            self.plan.stream(),
        )?;
        ffi::stream_sync(self.plan.stream())?;

        let host_mels = unsafe { slice::from_raw_parts(self.h_mel_out.as_ptr(), mel_count) };
        out.extend_from_slice(host_mels);

        Ok(())
    }
}

fn max_frames_per_batch(fft_size: usize, n_mels: usize) -> usize {
    let fft_in_bytes = size_bytes::<f64>(fft_size);
    let fft_out_bytes = size_bytes::<ffi::CufftDoubleComplex>(fft_size / 2 + 1);
    let mel_frame_bytes = size_bytes::<f32>(n_mels);
    let bytes_per_frame = fft_in_bytes + fft_out_bytes + mel_frame_bytes;
    ((TARGET_BATCH_BYTES / bytes_per_frame).max(1) as usize).min(8192)
}

fn size_bytes<T>(len: usize) -> u64 {
    (size_of::<T>() * len) as u64
}

mod ffi {
    use super::{c_void, ptr, size_of, CudaError};

    const CUDA_SUCCESS: i32 = 0;
    const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
    const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
    const CUDA_HOST_ALLOC_DEFAULT: u32 = 0;

    const CUFFT_SUCCESS: i32 = 0;
    const CUFFT_D2Z: i32 = 0x6a;

    type CudaErrorCode = i32;
    type CufftResult = i32;
    type CufftHandle = i32;
    pub type CudaStream = *mut c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CufftDoubleComplex {
        pub x: f64,
        pub y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct GpuMelBand {
        pub start_bin: i32,
        pub offset: i32,
        pub len: i32,
    }

    unsafe extern "C" {
        fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> CudaErrorCode;
        fn cudaFree(dev_ptr: *mut c_void) -> CudaErrorCode;
        fn cudaHostAlloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> CudaErrorCode;
        fn cudaFreeHost(ptr: *mut c_void) -> CudaErrorCode;
        fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            count: usize,
            kind: i32,
            stream: CudaStream,
        ) -> CudaErrorCode;
        fn cudaStreamCreate(stream: *mut CudaStream) -> CudaErrorCode;
        fn cudaStreamDestroy(stream: CudaStream) -> CudaErrorCode;
        fn cudaStreamSynchronize(stream: CudaStream) -> CudaErrorCode;

        fn cufftPlan1d(plan: *mut CufftHandle, nx: i32, fft_type: i32, batch: i32) -> CufftResult;
        fn cufftDestroy(plan: CufftHandle) -> CufftResult;
        fn cufftSetStream(plan: CufftHandle, stream: CudaStream) -> CufftResult;
        fn cufftExecD2Z(
            plan: CufftHandle,
            input: *mut f64,
            output: *mut CufftDoubleComplex,
        ) -> CufftResult;

        fn launch_window_frames_kernel(
            samples: *const f32,
            window: *const f64,
            out: *mut f64,
            frames: i32,
            fft_size: i32,
            hop_size: i32,
            stream: CudaStream,
        ) -> CudaErrorCode;

        fn launch_sparse_mel_norm_kernel(
            fft: *const CufftDoubleComplex,
            out: *mut f32,
            bands: *const GpuMelBand,
            weights: *const f64,
            frames: i32,
            fft_size: i32,
            n_mels: i32,
            stream: CudaStream,
        ) -> CudaErrorCode;
    }

    /// RAII guard for device memory allocated with `cudaMalloc`.
    pub struct DeviceBuf {
        ptr: *mut c_void,
    }

    impl DeviceBuf {
        pub fn alloc(size: u64) -> Result<Self, CudaError> {
            let mut ptr: *mut c_void = ptr::null_mut();
            let alloc_size = (size as usize).max(1);
            let result = unsafe { cudaMalloc(&mut ptr as *mut *mut c_void, alloc_size) };
            if result != CUDA_SUCCESS {
                return Err(CudaError::Runtime("cudaMalloc failed".into()));
            }
            Ok(Self { ptr })
        }

        pub fn as_ptr(&self) -> *const c_void {
            self.ptr as *const c_void
        }

        pub fn as_mut_ptr(&self) -> *mut c_void {
            self.ptr
        }
    }

    impl Drop for DeviceBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = cudaFree(self.ptr);
                }
            }
        }
    }

    /// RAII guard for pinned host memory allocated with `cudaHostAlloc`.
    pub struct PinnedHostBuf<T> {
        ptr: *mut T,
    }

    impl<T> PinnedHostBuf<T> {
        pub fn alloc(len: usize) -> Result<Self, CudaError> {
            let mut ptr: *mut c_void = ptr::null_mut();
            let bytes = (len * size_of::<T>()).max(1);
            let result = unsafe {
                cudaHostAlloc(&mut ptr as *mut *mut c_void, bytes, CUDA_HOST_ALLOC_DEFAULT)
            };
            if result != CUDA_SUCCESS {
                return Err(CudaError::Runtime("cudaHostAlloc failed".into()));
            }
            Ok(Self {
                ptr: ptr as *mut T,
            })
        }

        pub fn as_ptr(&self) -> *const T {
            self.ptr as *const T
        }

        pub fn as_mut_ptr(&self) -> *mut T {
            self.ptr
        }
    }

    impl<T> Drop for PinnedHostBuf<T> {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = cudaFreeHost(self.ptr as *mut c_void);
                }
            }
        }
    }

    struct CufftPlanGuard {
        handle: CufftHandle,
    }

    impl CufftPlanGuard {
        fn new_d2z(fft_size: usize, batch: usize, stream: CudaStream) -> Result<Self, CudaError> {
            let mut handle: CufftHandle = 0;
            let plan_result = unsafe {
                cufftPlan1d(
                    &mut handle as *mut CufftHandle,
                    fft_size as i32,
                    CUFFT_D2Z,
                    batch as i32,
                )
            };
            if plan_result != CUFFT_SUCCESS {
                return Err(CudaError::Unavailable("cufftPlan1d failed"));
            }
            let set_stream_result = unsafe { cufftSetStream(handle, stream) };
            if set_stream_result != CUFFT_SUCCESS {
                unsafe {
                    let _ = cufftDestroy(handle);
                }
                return Err(CudaError::Unavailable("cufftSetStream failed"));
            }
            Ok(Self { handle })
        }
    }

    impl Drop for CufftPlanGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = cufftDestroy(self.handle);
            }
        }
    }

    struct CudaStreamGuard {
        stream: CudaStream,
    }

    impl CudaStreamGuard {
        fn new() -> Result<Self, CudaError> {
            let mut stream: CudaStream = ptr::null_mut();
            let result = unsafe { cudaStreamCreate(&mut stream as *mut CudaStream) };
            if result != CUDA_SUCCESS {
                return Err(CudaError::Unavailable("cudaStreamCreate failed"));
            }
            Ok(Self { stream })
        }

        fn raw(&self) -> CudaStream {
            self.stream
        }
    }

    impl Drop for CudaStreamGuard {
        fn drop(&mut self) {
            if !self.stream.is_null() {
                unsafe {
                    let _ = cudaStreamSynchronize(self.stream);
                    let _ = cudaStreamDestroy(self.stream);
                }
            }
        }
    }

    pub struct CudaPlan {
        max_batch: usize,
        fft_size: usize,
        // Drop order is declaration order: plans and device buffers drop before `stream`.
        tail_plan: Option<(usize, CufftPlanGuard)>,
        full_plan: CufftPlanGuard,
        d_out: DeviceBuf,
        d_in: DeviceBuf,
        stream: CudaStreamGuard,
    }

    impl CudaPlan {
        pub fn new(fft_size: usize, max_batch: usize) -> Result<Self, CudaError> {
            let stream = CudaStreamGuard::new()?;
            let full_plan = CufftPlanGuard::new_d2z(fft_size, max_batch, stream.raw())?;
            let d_in = DeviceBuf::alloc((fft_size * max_batch * size_of::<f64>()) as u64)?;
            let fft_bins = fft_size / 2 + 1;
            let d_out = DeviceBuf::alloc(
                (fft_bins * max_batch * size_of::<CufftDoubleComplex>()) as u64,
            )?;

            Ok(Self {
                max_batch,
                fft_size,
                tail_plan: None,
                full_plan,
                d_out,
                d_in,
                stream,
            })
        }

        pub fn stream(&self) -> CudaStream {
            self.stream.raw()
        }

        pub fn input_device_ptr(&self) -> *mut f64 {
            self.d_in.as_mut_ptr() as *mut f64
        }

        pub fn output_device_ptr(&self) -> *const CufftDoubleComplex {
            self.d_out.as_ptr() as *const CufftDoubleComplex
        }

        /// Executes D2Z FFT for exactly `frames` frames (avoiding executing unused
        /// batch slots on short clips or tail batches).
        pub fn exec_d2z(&mut self, frames: usize) -> Result<(), CudaError> {
            if frames == 0 || frames > self.max_batch {
                return Err(CudaError::Runtime("invalid batch size".into()));
            }

            let handle = if frames == self.max_batch {
                self.full_plan.handle
            } else {
                let needs_new = !matches!(&self.tail_plan, Some((cached, _)) if *cached == frames);
                if needs_new {
                    let plan = CufftPlanGuard::new_d2z(self.fft_size, frames, self.stream.raw())?;
                    self.tail_plan = Some((frames, plan));
                }
                self.tail_plan.as_ref().expect("tail plan created").1.handle
            };

            let exec_result = unsafe {
                cufftExecD2Z(
                    handle,
                    self.d_in.as_mut_ptr() as *mut f64,
                    self.d_out.as_mut_ptr() as *mut CufftDoubleComplex,
                )
            };
            if exec_result != CUFFT_SUCCESS {
                return Err(CudaError::Runtime("cufftExecD2Z failed".into()));
            }

            Ok(())
        }
    }

    pub fn memcpy_h2d_async(
        dst: *mut c_void,
        src: *const c_void,
        size: u64,
        stream: CudaStream,
    ) -> Result<(), CudaError> {
        let result =
            unsafe { cudaMemcpyAsync(dst, src, size as usize, CUDA_MEMCPY_HOST_TO_DEVICE, stream) };
        if result != CUDA_SUCCESS {
            return Err(CudaError::Runtime("cudaMemcpyAsync H2D failed".into()));
        }
        Ok(())
    }

    pub fn memcpy_d2h_async(
        dst: *mut c_void,
        src: *const c_void,
        size: u64,
        stream: CudaStream,
    ) -> Result<(), CudaError> {
        let result =
            unsafe { cudaMemcpyAsync(dst, src, size as usize, CUDA_MEMCPY_DEVICE_TO_HOST, stream) };
        if result != CUDA_SUCCESS {
            return Err(CudaError::Runtime("cudaMemcpyAsync D2H failed".into()));
        }
        Ok(())
    }

    pub fn stream_sync(stream: CudaStream) -> Result<(), CudaError> {
        let result = unsafe { cudaStreamSynchronize(stream) };
        if result != CUDA_SUCCESS {
            return Err(CudaError::Runtime("cudaStreamSynchronize failed".into()));
        }
        Ok(())
    }

    pub fn launch_window_frames(
        samples: *const f32,
        window: *const f64,
        out: *mut f64,
        frames: usize,
        fft_size: usize,
        hop_size: usize,
        stream: CudaStream,
    ) -> Result<(), CudaError> {
        let result = unsafe {
            launch_window_frames_kernel(
                samples,
                window,
                out,
                frames as i32,
                fft_size as i32,
                hop_size as i32,
                stream,
            )
        };
        if result != CUDA_SUCCESS {
            return Err(CudaError::Runtime(
                "launch_window_frames_kernel failed".into(),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_sparse_mel_norm(
        fft: *const CufftDoubleComplex,
        out: *mut f32,
        bands: *const GpuMelBand,
        weights: *const f64,
        frames: usize,
        fft_size: usize,
        n_mels: usize,
        stream: CudaStream,
    ) -> Result<(), CudaError> {
        let result = unsafe {
            launch_sparse_mel_norm_kernel(
                fft,
                out,
                bands,
                weights,
                frames as i32,
                fft_size as i32,
                n_mels as i32,
                stream,
            )
        };
        if result != CUDA_SUCCESS {
            return Err(CudaError::Runtime(
                "launch_sparse_mel_norm_kernel failed".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stft::Spectrogram;
    use std::time::Instant;

    #[test]
    fn cuda_matches_cpu_for_whisper_fft_400() {
        let fft_size = 400;
        let hop_size = 160;
        let n_mels = 80;
        let sampling_rate = 16_000.0;
        let samples = (0..16_000)
            .map(|i| {
                let t = i as f32 / sampling_rate as f32;
                0.6 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.10 * (2.0 * std::f32::consts::PI * 880.0 * t).sin()
                    + 0.05 * (2.0 * std::f32::consts::PI * 1760.0 * t).sin()
            })
            .collect::<Vec<_>>();

        let cpu = Spectrogram::compute_mel_spectrogram_cpu(
            &samples,
            fft_size,
            hop_size,
            n_mels,
            sampling_rate,
        );

        let mut cuda = match CudaMelSpectrogram::new(fft_size, hop_size, sampling_rate, n_mels) {
            Ok(cuda) => cuda,
            Err(err) => {
                eprintln!("Skipping cuda test: {err}");
                return;
            }
        };

        let gpu = cuda
            .compute_mel_spectrogram(&samples)
            .expect("cuda mel spectrogram");

        assert_eq!(cpu.len(), gpu.len(), "frame count mismatch");

        let mut max_delta = 0.0f32;
        let mut sum_delta = 0.0f32;
        let mut count = 0usize;
        for (cpu_frame, gpu_frame) in cpu.iter().zip(gpu.iter()) {
            assert_eq!(cpu_frame.len(), gpu_frame.len(), "mel width mismatch");
            for (&cpu_value, &gpu_value) in cpu_frame.iter().zip(gpu_frame.iter()) {
                let delta = (cpu_value - gpu_value).abs();
                max_delta = max_delta.max(delta);
                sum_delta += delta;
                count += 1;
            }
        }

        let mean_delta = sum_delta / count as f32;
        assert!(
            max_delta < 1e-4,
            "max delta too large: {max_delta}, mean delta: {mean_delta}"
        );
        assert!(mean_delta < 1e-5, "mean delta too large: {mean_delta}");
    }

    #[test]
    #[ignore]
    fn benchmark_cuda_vs_cpu_whisper_fft_400() {
        let fft_size = 400;
        let hop_size = 160;
        let n_mels = 80;
        let sampling_rate = 16_000.0;

        let startup_begin = Instant::now();
        let mut cuda = match CudaMelSpectrogram::new(fft_size, hop_size, sampling_rate, n_mels) {
            Ok(cuda) => cuda,
            Err(err) => {
                eprintln!("Skipping cuda benchmark: {err}");
                return;
            }
        };
        let startup_elapsed = startup_begin.elapsed();
        println!(
            "CUDA startup: {:.2} ms",
            startup_elapsed.as_secs_f64() * 1000.0
        );
        println!("CUDA batch size: {}", cuda.max_frames_per_batch());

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

            let warmup = cuda
                .compute_mel_spectrogram(&samples)
                .expect("cuda warmup mel spectrogram");
            assert!(!warmup.is_empty(), "expected non-empty warmup output");

            let cpu_begin = Instant::now();
            let cpu = Spectrogram::compute_mel_spectrogram_cpu(
                &samples,
                fft_size,
                hop_size,
                n_mels,
                sampling_rate,
            );
            let cpu_elapsed = cpu_begin.elapsed();

            let cuda_begin = Instant::now();
            let cuda_out = cuda
                .compute_mel_spectrogram(&samples)
                .expect("cuda mel spectrogram");
            let cuda_elapsed = cuda_begin.elapsed();

            assert_eq!(cpu.len(), cuda_out.len(), "frame count mismatch");

            let speedup = cpu_elapsed.as_secs_f64() / cuda_elapsed.as_secs_f64().max(f64::EPSILON);
            println!(
                "{}s audio: CPU {:.2} ms, CUDA {:.2} ms, speedup x{:.2}",
                seconds,
                cpu_elapsed.as_secs_f64() * 1000.0,
                cuda_elapsed.as_secs_f64() * 1000.0,
                speedup
            );
        }
    }

    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    #[test]
    #[ignore]
    fn benchmark_cuda_vs_wgpu_whisper_fft_400() {
        use crate::wgpu::WgpuMelSpectrogram;

        let fft_size = 400;
        let hop_size = 160;
        let n_mels = 80;
        let sampling_rate = 16_000.0;

        let mut cuda = match CudaMelSpectrogram::new(fft_size, hop_size, sampling_rate, n_mels) {
            Ok(cuda) => cuda,
            Err(err) => {
                eprintln!("Skipping cuda benchmark: {err}");
                return;
            }
        };
        let wgpu = match WgpuMelSpectrogram::new(fft_size, hop_size, sampling_rate, n_mels) {
            Ok(wgpu) => Some(wgpu),
            Err(err) => {
                eprintln!("Skipping wgpu portion of mixed benchmark: {err}");
                None
            }
        };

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

            let cuda_begin = Instant::now();
            let cuda_out = cuda
                .compute_mel_spectrogram(&samples)
                .expect("cuda mel spectrogram");
            let cuda_elapsed = cuda_begin.elapsed();
            println!(
                "{}s audio: CUDA {:.2} ms ({} frames)",
                seconds,
                cuda_elapsed.as_secs_f64() * 1000.0,
                cuda_out.len()
            );

            if let Some(wgpu) = &wgpu {
                let wgpu_begin = Instant::now();
                match wgpu.compute_mel_spectrogram(&samples) {
                    Ok(wgpu_out) => {
                        let wgpu_elapsed = wgpu_begin.elapsed();
                        assert_eq!(cuda_out.len(), wgpu_out.len(), "frame count mismatch");
                        let ratio = wgpu_elapsed.as_secs_f64()
                            / cuda_elapsed.as_secs_f64().max(f64::EPSILON);
                        println!(
                            "{}s audio: wgpu {:.2} ms, CUDA speed ratio x{:.2}",
                            seconds,
                            wgpu_elapsed.as_secs_f64() * 1000.0,
                            ratio
                        );
                    }
                    Err(err) => {
                        eprintln!("Skipping wgpu run for {}s audio: {err}", seconds);
                    }
                }
            }
        }
    }
}
