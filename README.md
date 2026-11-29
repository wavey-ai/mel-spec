# Mel Spec

[![CI](https://github.com/wavey-ai/mel-spec/actions/workflows/ci.yml/badge.svg)](https://github.com/wavey-ai/mel-spec/actions/workflows/ci.yml)

Pure-Rust mel spectrogram, Kaldi filterbank, and model-free VAD components for streaming and batch ASR — aligned to `whisper.cpp`, PyTorch/NeMo, `librosa`, and `kaldi_native_fbank`, with zero Python or C++ runtime dependencies.

## Why `mel-spec`? (Faster Than C/C++ Where It Counts)

In `0.6.0`, `mel-spec` combines real-input FFTs, contiguous sparse filterbank bands, 8-frame SIMD projection, fused preprocessing, and `opt-level = 3` codegen:

- **Faster than C++/libtorch (NeMo Parakeet featurizer):** On the 11 s JFK benchmark (`128×1101` features, pre-emphasis `0.97`, per-feature normalization), a TorchScript CPU trace of the NeMo Parakeet featurizer (`featurizer_cpu.pt`) runs in **`2.244 ms`** (4,902× RT) on Apple M1. Pure-Rust `BatchLogMelSpectrogram` cut that to **`1.13 ms`** (**~2.0× faster than C++/libtorch** on the same M1 core in `0.5.0`, even under `opt-level = 'z'`), and `0.6.0` adds another **2.41×** speedup — hitting **`0.798 ms`** (**13,790× realtime**) on a single Apple M4 core with zero libtorch dependency.
- **Matches C++ `kaldi_native_fbank` to `7e-6` mean diff:** `Fbank` uses Kaldi's Mel-linear triangular filters, Povey window, edge-replicated pre-emphasis, and `f64` CMN — matching `kaldi_native_fbank` on JFK to **`0.000007` avg diff** (`0.00167` max, `f64` vs `f32` floor) at **`1.20 ms`** for 11 s (**9,150× realtime**), without linking Kaldi C++.
- **7×–12× faster than neural C++/ONNX VAD:** The model-free Sobel VAD runs end-to-end (WAV + STFT + mel + VAD) at **1,293× realtime** on the TEN-VAD testset (Apple M4; **820×** on M1) vs **110× realtime** for Silero ONNX, and **`0.119 ms`** (**92,373× realtime**) on precomputed mel frames.
- **Single-pass GPU acceleration (`wgpu` & `cuda`):** The `wgpu` backend fuses raw PCM upload, windowing, shared-memory FFT/Bluestein (with precomputed twiddles), sparse mel projection, and Whisper normalization into one compute pass — **7×–10× faster** than `0.5.0` and up to **1.8× faster than CPU** on Apple M4 Metal (`2.3e-5` max diff vs `f64` CPU).

## Features

| Feature | API | Use |
| --- | --- | --- |
| Batch log-mel frontend | `BatchLogMelSpectrogram`, `BatchLogMelScratch` | Whole-utterance log-mel features (Parakeet/NeMo) with centered framing, pre-emphasis, padding, `f64`-accumulated per-feature normalization, and interleaved downmix (`compute_interleaved_with_scratch`). |
| Whisper-compatible mel | `CpuMelSpectrogram`, `Spectrogram`, `MelSpectrogram` | Reusable batch (`CpuMelSpectrogram`) and streaming (`Spectrogram` + `MelSpectrogram`) log-mel spectrograms aligned to `whisper.cpp`, PyTorch, and `librosa`. |
| Kaldi-compatible fbank | `Fbank`, `FbankScratch` | Kaldi filterbank features (Povey window, Mel-linear triangles, pre-emphasis, CMN) matching `kaldi_native_fbank` to `7e-6` avg diff. |
| Mel filterbanks | `mel`, `SparseMelFilterbank` | Slaney or HTK dense reference matrices and their contiguous-band sparse execution form. |
| Streaming ring buffer | `RingBuffer` | Bounded sample buffer emitting one mel frame per hop (optional lock-free `rtrb` feature). |
| Model-free VAD | `VoiceActivityDetector`, `vad_boundaries` | Speech activity decisions and STFT timestamps from mel spectrogram edge structure. |
| TGA mel images | `tga_8bit`, `save_tga_8bit`, `load_tga_8bit` | Compact 8-bit quantized mel spectrograms for inspection, storage, and direct Whisper inference. |
| WASM worker | `SpeechToMel` (`wasm` feature) | Streaming mel frames, 8-bit quantization, and VAD in a browser worker (use `--profile wasm-release` for size-optimized bundles). |
| GPU backends | `WgpuMelSpectrogram` (`wgpu`), `CudaMelSpectrogram` (`cuda`) | Single-pass `wgpu` (Metal/Vulkan/DX12) and `CUFFT_D2Z` + sparse-mel CUDA backends. |

## Quick Start

### Whisper Mel Spectrogram (CPU Batch)

```rust
use mel_spec::prelude::*;

let samples = vec![0.0_f32; 16_000];
let mel_frames = Spectrogram::compute_mel_spectrogram_cpu(
    &samples,
    400,
    160,
    80,
    16_000.0,
);

println!("frames={}", mel_frames.len());
```

For repeated calls, keep a `CpuMelSpectrogram` and scratch buffer to reuse the FFT plan, Hann window, and sparse filterbank:

```rust
use mel_spec::prelude::*;

let frontend = CpuMelSpectrogram::new(400, 160, 16_000.0, 80);
let mut scratch = frontend.scratch();
let samples = vec![0.0_f32; 16_000];
let (flat_mels, num_frames) = frontend.compute_mel_spectrogram_flat_with_scratch(&samples, &mut scratch);
assert_eq!(flat_mels.len(), num_frames * 80);
```

### Whole-Utterance Log-Mel (Parakeet / NeMo)

```rust
use mel_spec::prelude::*;

let frontend = BatchLogMelSpectrogram::new(BatchLogMelConfig::default()).unwrap();
let mut scratch = frontend.scratch();
let samples = vec![0.0_f32; 16_000];
let features = frontend.compute_with_scratch(&samples, &mut scratch).unwrap();

assert_eq!(features.shape(), &[80, 101]);
```

For multichannel audio, use `compute_interleaved` or `compute_interleaved_with_scratch` to average channels into mono before extraction.

### Kaldi Filterbank (`Fbank`)

```rust
use mel_spec::fbank::{Fbank, FbankConfig};

let fbank = Fbank::new(FbankConfig::default());
let mut scratch = fbank.scratch();
let samples = vec![0.0_f32; 16_000];
let features = fbank.compute_with_scratch(&samples, &mut scratch);
assert_eq!(features.ncols(), 80);
```

## Performance

### CPU Single-Core (`0.5.0` vs `0.6.0`, 11 s JFK Sample, Apple M4)

| Path | `0.5.0` | `0.6.0` | Realtime factor | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `BatchLogMelSpectrogram` (Parakeet 128, pre-emph 0.97, norm) | 1.921 ms | **0.798 ms** | **13,790×** | 2.41× |
| `BatchLogMelSpectrogram` (default 80) | 1.627 ms | **0.666 ms** | **16,513×** | 2.44× |
| `Spectrogram::compute_mel_spectrogram_cpu` (Whisper) | 2.721 ms | **1.326 ms** | **8,298×** | 2.05× |
| `CpuMelSpectrogram::compute_mel_spectrogram_flat_with_scratch` | — | **1.192 ms** | **9,230×** | 2.28× |
| `Spectrogram::add` + `MelSpectrogram::add` (streaming) | 3.015 ms | **1.512 ms** | **7,276×** | 1.99× |
| `RingBuffer` | 2.842 ms | **1.524 ms** | **7,219×** | 1.86× |
| `Fbank::compute` / `compute_with_scratch` (Kaldi) | 3.916 ms | **1.202 ms** | **9,150×** | 3.26× |
| `VoiceActivityDetector::add_activity` | 0.324 ms | **0.119 ms** | **92,373×** | 2.72× |

### Parakeet / NeMo Frontend vs C++/libtorch (11 s JFK, `128×1101`)

Direct head-to-head comparison from `parakeet_featurizer_bench` (`asr-torch`) on one Apple M1 core, alongside `0.5.0` and `0.6.0` release measurements:

| Featurizer | Hardware | Time | Realtime factor | vs C++/libtorch |
| --- | --- | ---: | ---: | ---: |
| TorchScript CPU trace (`featurizer_cpu.pt`, C++/libtorch) | Apple M1 | 2.244 ms | 4,902× | 1.0× |
| `mel-spec` `0.4.0` | Apple M1 | 2.341 ms | 4,700× | 0.96× |
| `mel-spec` `0.5.0` (`opt-level = 'z'`) | Apple M1 | 1.130 ms | 9,700× | **1.99× faster** |
| `mel-spec` `0.5.0` (`opt-level = 'z'`) | Apple M4 | 1.921 ms | 5,726× | — |
| `mel-spec` `0.6.0` (`opt-level = 3`) | Apple M4 | **0.798 ms** | **13,790×** | **2.41× over `0.5.0`** |

Full-tensor parity against the TorchScript trace (`0.4.0` baseline): MAE `0.001183`, RMSE `0.023699`, correlation `0.999719`. Dense filterbanks match `testdata/mel_filters.npz` (Whisper) and `testdata/nemo_mel_filters.npz` (NeMo) within `1e-7`.

### GPU Backend (`wgpu` on Apple M4 Metal, 300 s Audio)

| Config | `0.5.0` GPU | `0.6.0` GPU | `0.6.0` CPU | GPU speedup vs `0.5.0` | Max diff vs `f64` CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fft_size = 512`, `n_mels = 80` | 177.62 ms | **17.05–19.58 ms** | 26.75–30.92 ms | **~10×** (1.5–1.6× vs CPU) | `2.3e-5` |
| `fft_size = 400` (Whisper Bluestein), `n_mels = 80` | 264.92 ms | **37.21–37.97 ms** (flat) | 34.03–35.35 ms | **~7×** | `2.9e-5` |

Native NVIDIA GPU support is also available behind the `cuda` feature (`CUFFT_D2Z` + GPU windowing + fused sparse mel/norm kernel).

## Voice Activity Detection

`mel-spec` includes a lightweight, model-free VAD that detects speech-like Sobel edge structure directly in mel spectrogram frames and attaches STFT-derived timestamps — no neural runtime or model weights required.

Evaluated on the vendored 30-file TEN-VAD testset:

| System | Setting | Macro precision | Macro recall | Macro F1 | Macro FPR | RTFx |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mel-spec` (`0.6.0`, M4) | balanced default | 0.8751 | 0.8785 | 0.8566 | 0.3946 | **1,292.7** |
| `mel-spec` (`0.5.0`, M1) | balanced default | 0.8751 | 0.8785 | 0.8566 | 0.3946 | 819.6 |
| `mel-spec` | high-F1 sweep result | 0.8165 | 0.9635 | 0.8769 | 0.6459 | 828.9 |
| Silero (ONNX/C++) | tuned threshold `0.13` | 0.8897 | 0.9388 | 0.9088 | 0.3602 | 110.3 |
| Silero (ONNX/C++) | default threshold `0.50` | 0.9379 | 0.8630 | 0.8826 | 0.1778 | 110.6 |

The balanced default is not trying to beat learned VADs at strict endpointing; it is a fast built-in prefilter that reuses ASR mel features without another model dependency. Detailed method, provenance, commands, and per-file results are in [doc/vad/README.md](doc/vad/README.md).

## TGA Spectrograms & Quantization

TGA spectrograms provide a compact interchange format for mel features that can be inspected as images, spliced, stored, and passed directly to Whisper without keeping the original PCM audio around.

This path runs live in Hush for local browser ASR: the browser computes Whisper-compatible log-mel frames with `mel-spec` in WASM, stores captured speech as 8-bit TGA images, decodes them to an 80-mel `Float32Array`, and passes the tensor straight to `whisper_set_mel` in a custom `whisper.cpp` WASM binding — transcribing locally without sending microphone audio to a server.

![image](doc/cutsec_46997.png)
_"the quest for peace."_

Mel spectrograms are also robust under heavy quantization. Eight-bit TGA images preserve the structure Whisper relies on, and even coarse rounding retains useful transcription quality:

```text
Original: [0.158, 0.266, 0.076, 0.196, 0.167, ...]
Rounded:  [0.2,   0.3,   0.1,   0.2,   0.2,   ...]
```

![original quantized mel spectrogram](doc/quantized_mel.png)
![coarsely rounded quantized mel spectrogram](doc/quantized_mel_e1.png)
_(top: original mel values, bottom: values rounded to `1.0e-1` before 8-bit image quantization)_

## Hush Live Browser Demo

The Hush live browser demo is active at:

```text
https://wavey.ai/code/hush/?v=20261003-36
```

Source: [wavey-ai/hush](https://github.com/wavey-ai/hush). It runs `mel-spec` in a browser worker for live spectrogram debugging, Sobel edge/VAD prefiltering, and local Whisper WASM transcription.

![image](doc/browser.png)

## Examples & Build Checks

| Example | Description |
| --- | --- |
| [browser](examples/browser) | Stream microphone or WAV audio to a WASM mel worker. |
| [mel_tga](examples/mel_tga) | Convert raw audio to TGA mel spectrogram images. |
| [tga_whisper](examples/tga_whisper) | Transcribe precomputed TGA mel spectrograms with `whisper.cpp`. |
| [stream_whisper](examples/stream_whisper) | Stream ffmpeg audio through mel, VAD, and Whisper. |
| [vad_ten_eval](examples/vad_ten_eval) | Evaluate `mel-spec` VAD against the vendored TEN-VAD testset. |

```bash
cargo test --release
MEL_SPEC_FUZZ_SCALE=50 cargo test --release fuzz_
cargo test --release --features rtrb
cargo test --release --features wgpu
cargo check --target wasm32-unknown-unknown --features wasm
cargo run --release --manifest-path examples/vad_ten_eval/Cargo.toml
```

For size-optimized WASM builds, use `--profile wasm-release` (`opt-level = 'z'`). The Whisper CLI examples compile against the `wavey-ai/whisper-rs` fork and require a GGML Whisper model for inference.
