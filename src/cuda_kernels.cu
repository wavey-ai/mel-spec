#include <cuda_runtime.h>
#include <cufft.h>
#include <float.h>
#include <math.h>
#include <stddef.h>

struct GpuMelBand {
    int start_bin;
    int offset;
    int len;
};

extern "C" __global__ void window_frames_kernel(const float* samples,
                                                const double* window,
                                                double* out,
                                                int frames,
                                                int fft_size,
                                                int hop_size) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(frames) * static_cast<size_t>(fft_size);
    if (idx >= total) {
        return;
    }

    size_t frame_idx = idx / static_cast<size_t>(fft_size);
    size_t lane = idx % static_cast<size_t>(fft_size);
    size_t sample_idx = frame_idx * static_cast<size_t>(hop_size) + lane;
    out[idx] = static_cast<double>(samples[sample_idx]) * window[lane];
}

// Sparse mel projection + log10 + per-frame Whisper normalization.
// Expects D2Z FFT output with stride `fft_bins = fft_size / 2 + 1` per frame.
// Drops the Nyquist bin (`live_bins = fft_size / 2`) to match CPU and wgpu.
// One block of 128 threads processes one frame.
extern "C" __global__ void sparse_mel_norm_kernel(const cufftDoubleComplex* fft,
                                                  float* out,
                                                  const GpuMelBand* bands,
                                                  const double* weights,
                                                  int frames,
                                                  int fft_bins,
                                                  int live_bins,
                                                  int n_mels) {
    int frame_idx = blockIdx.x;
    if (frame_idx >= frames) {
        return;
    }

    int tid = threadIdx.x;
    const cufftDoubleComplex* frame_fft =
        fft + static_cast<size_t>(frame_idx) * static_cast<size_t>(fft_bins);
    float* frame_out = out + static_cast<size_t>(frame_idx) * static_cast<size_t>(n_mels);

    __shared__ double smax[128];
    double local_max = -DBL_MAX;

    for (int mel_idx = tid; mel_idx < n_mels; mel_idx += blockDim.x) {
        GpuMelBand band = bands[mel_idx];
        int end_bin = band.start_bin + band.len;
        if (end_bin > live_bins) {
            end_bin = live_bins;
        }
        double sum = 0.0;
        for (int bin = band.start_bin, w = band.offset; bin < end_bin; ++bin, ++w) {
            double re = frame_fft[bin].x;
            double im = frame_fft[bin].y;
            sum += (re * re + im * im) * weights[w];
        }
        if (sum < 1e-10) {
            sum = 1e-10;
        }
        double log_val = log10(sum);
        frame_out[mel_idx] = static_cast<float>(log_val);
        if (log_val > local_max) {
            local_max = log_val;
        }
    }

    smax[tid] = local_max;
    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double other = smax[tid + stride];
            if (other > smax[tid]) {
                smax[tid] = other;
            }
        }
        __syncthreads();
    }

    double mmax = smax[0] - 8.0;
    for (int mel_idx = tid; mel_idx < n_mels; mel_idx += blockDim.x) {
        double val = static_cast<double>(frame_out[mel_idx]);
        if (val < mmax) {
            val = mmax;
        }
        frame_out[mel_idx] = static_cast<float>((val + 4.0) * 0.25);
    }
}

extern "C" cudaError_t launch_window_frames_kernel(const float* samples,
                                                   const double* window,
                                                   double* out,
                                                   int frames,
                                                   int fft_size,
                                                   int hop_size,
                                                   cudaStream_t stream) {
    if (frames <= 0 || fft_size <= 0 || hop_size <= 0) {
        return cudaErrorInvalidValue;
    }

    size_t total = static_cast<size_t>(frames) * static_cast<size_t>(fft_size);
    int threads = 256;
    int blocks = static_cast<int>((total + static_cast<size_t>(threads) - 1) /
                                  static_cast<size_t>(threads));
    window_frames_kernel<<<blocks, threads, 0, stream>>>(
        samples, window, out, frames, fft_size, hop_size);
    return cudaGetLastError();
}

extern "C" cudaError_t launch_sparse_mel_norm_kernel(const cufftDoubleComplex* fft,
                                                     float* out,
                                                     const GpuMelBand* bands,
                                                     const double* weights,
                                                     int frames,
                                                     int fft_size,
                                                     int n_mels,
                                                     cudaStream_t stream) {
    if (frames <= 0 || fft_size <= 0 || n_mels <= 0) {
        return cudaErrorInvalidValue;
    }

    int fft_bins = (fft_size / 2) + 1;
    int live_bins = fft_size / 2;
    int threads = 128;
    sparse_mel_norm_kernel<<<frames, threads, 0, stream>>>(
        fft, out, bands, weights, frames, fft_bins, live_bins, n_mels);
    return cudaGetLastError();
}
