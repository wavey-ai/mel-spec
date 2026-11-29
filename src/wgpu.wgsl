const PI: f32 = 3.14159265358979323846;
const NEG_INF_F32: f32 = -3.40282347e+38;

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

struct MelBand {
    start_bin: u32,
    offset: u32,
    len: u32,
    _pad: u32,
}

// Fallback multi-pass uniform structs (used when fft_size > 1024 or Bluestein conv_size > 1024).
struct WindowUniforms {
    fft_size: u32,
    hop_size: u32,
    num_frames: u32,
    dispatch_offset: u32,
}

struct BitReverseUniforms {
    fft_size: u32,
    num_frames: u32,
    log2_size: u32,
    dispatch_offset: u32,
}

struct StageUniforms {
    fft_size: u32,
    num_frames: u32,
    stage_len: u32,
    half_len: u32,
    dispatch_offset: u32,
    _pad: u32,
}

struct BluesteinPrepareUniforms {
    fft_size: u32,
    convolution_size: u32,
    num_frames: u32,
    dispatch_offset: u32,
}

struct PointwiseUniforms {
    fft_size: u32,
    num_frames: u32,
    dispatch_offset: u32,
    _pad: u32,
}

struct ConjugateUniforms {
    total_len: u32,
    dispatch_offset: u32,
    scale: f32,
    _pad: u32,
}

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

struct PowerExtractUniforms {
    fft_size: u32,
    live_bins: u32,
    num_frames: u32,
    dispatch_offset: u32,
}

// Single-pass fused shared-memory bindings (used by both radix-2 and Bluestein):
// For radix-2: `fused_tables` = twiddles[0..fft_size/2].
// For Bluestein: `fused_tables` = [chirp[0..fft_size] | kernel[0..conv_size] | twiddles[0..conv_size/2]].
@group(0) @binding(0)
var<storage, read> fused_samples: array<f32>;
@group(0) @binding(1)
var<storage, read> fused_window: array<f32>;
@group(0) @binding(2)
var<storage, read> fused_tables: array<vec2<f32>>;
@group(0) @binding(3)
var<storage, read> fused_mel_bands: array<MelBand>;
@group(0) @binding(4)
var<storage, read> fused_mel_weights: array<f32>;
@group(0) @binding(5)
var<storage, read_write> fused_mel_output: array<f32>;
@group(0) @binding(6)
var<uniform> fused_uniforms: FusedMelUniforms;

// Standalone sparse mel + norm bindings (used by large-FFT fallback path)
@group(0) @binding(0)
var<storage, read> mel_power: array<f32>;
@group(0) @binding(1)
var<storage, read> mel_bands: array<MelBand>;
@group(0) @binding(2)
var<storage, read> mel_weights: array<f32>;
@group(0) @binding(3)
var<storage, read_write> mel_output: array<f32>;
@group(0) @binding(4)
var<uniform> sparse_mel_uniforms: SparseMelUniforms;

// Fallback multi-pass bindings
@group(0) @binding(0)
var<storage, read> win_samples: array<f32>;
@group(0) @binding(1)
var<storage, read> win_weights: array<f32>;
@group(0) @binding(2)
var<storage, read_write> win_output: array<vec2<f32>>;
@group(0) @binding(3)
var<uniform> win_uniforms: WindowUniforms;

@group(0) @binding(0)
var<storage, read> bitrev_input: array<vec2<f32>>;
@group(0) @binding(1)
var<storage, read_write> bitrev_output: array<vec2<f32>>;
@group(0) @binding(2)
var<uniform> bitrev_uniforms: BitReverseUniforms;

@group(0) @binding(0)
var<storage, read> stage_input: array<vec2<f32>>;
@group(0) @binding(1)
var<storage, read_write> stage_output: array<vec2<f32>>;
@group(0) @binding(2)
var<uniform> stage_uniforms: StageUniforms;

@group(0) @binding(0)
var<storage, read> bluestein_prepare_input: array<vec2<f32>>;
@group(0) @binding(1)
var<storage, read> bluestein_prepare_chirp: array<vec2<f32>>;
@group(0) @binding(2)
var<storage, read_write> bluestein_prepare_output: array<vec2<f32>>;
@group(0) @binding(3)
var<uniform> bluestein_prepare_uniforms: BluesteinPrepareUniforms;

@group(0) @binding(0)
var<storage, read> pointwise_left: array<vec2<f32>>;
@group(0) @binding(1)
var<storage, read> pointwise_right: array<vec2<f32>>;
@group(0) @binding(2)
var<storage, read_write> pointwise_output: array<vec2<f32>>;
@group(0) @binding(3)
var<uniform> pointwise_uniforms: PointwiseUniforms;

@group(0) @binding(0)
var<storage, read> conjugate_input: array<vec2<f32>>;
@group(0) @binding(1)
var<storage, read_write> conjugate_output: array<vec2<f32>>;
@group(0) @binding(2)
var<uniform> conjugate_uniforms: ConjugateUniforms;

@group(0) @binding(0)
var<storage, read> bluestein_post_input: array<vec2<f32>>;
@group(0) @binding(1)
var<storage, read> bluestein_post_chirp: array<vec2<f32>>;
@group(0) @binding(2)
var<storage, read_write> bluestein_post_output: array<vec2<f32>>;
@group(0) @binding(3)
var<uniform> bluestein_post_uniforms: BluesteinPostUniforms;

@group(0) @binding(0)
var<storage, read> pwr_fft: array<vec2<f32>>;
@group(0) @binding(1)
var<storage, read_write> pwr_out: array<f32>;
@group(0) @binding(2)
var<uniform> pwr_uniforms: PowerExtractUniforms;

var<workgroup> smem_fft: array<vec2<f32>, 1024>;
var<workgroup> smem_max: array<f32, 256>;

fn reverse_bits(value: u32, bits: u32) -> u32 {
    var x = value;
    var out = 0u;
    for (var i = 0u; i < bits; i = i + 1u) {
        out = (out << 1u) | (x & 1u);
        x = x >> 1u;
    }
    return out;
}

fn complex_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        a.x * b.x - a.y * b.y,
        a.x * b.y + a.y * b.x,
    );
}

fn complex_conj(value: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(value.x, -value.y);
}

fn run_shared_radix2_fft(n: u32, tid: u32, twiddle_base: u32) {
    let half_n = n >> 1u;
    var stage_len = 2u;
    var twiddle_step = half_n;
    while (stage_len <= n) {
        let half_len = stage_len >> 1u;
        var b = tid;
        while (b < half_n) {
            let group = b / half_len;
            let pair = b % half_len;
            let i = group * stage_len + pair;
            let j = i + half_len;
            let twiddle = fused_tables[twiddle_base + pair * twiddle_step];
            let even = smem_fft[i];
            let odd = complex_mul(smem_fft[j], twiddle);
            smem_fft[i] = even + odd;
            smem_fft[j] = even - odd;
            b = b + 256u;
        }
        workgroupBarrier();
        stage_len = stage_len << 1u;
        twiddle_step = twiddle_step >> 1u;
    }
}

/// Projects power values stored in `smem_fft[0..live_bins].x` through the sparse
/// mel filterbank, applies log10 + per-frame Whisper normalization, and writes
/// the final normalized mel frame directly to `fused_mel_output`.
fn finish_shared_sparse_mel_norm(frame: u32, tid: u32) {
    let n_mels = fused_uniforms.n_mels;
    let live_bins = fused_uniforms.live_bins;
    let out_base = frame * n_mels;

    var local_max = NEG_INF_F32;
    var mel = tid;
    while (mel < n_mels) {
        let band = fused_mel_bands[mel];
        var sum = 0.0;
        let end_bin = min(band.start_bin + band.len, live_bins);
        if (end_bin > band.start_bin) {
            let count = end_bin - band.start_bin;
            for (var i = 0u; i < count; i = i + 1u) {
                sum = sum + smem_fft[band.start_bin + i].x * fused_mel_weights[band.offset + i];
            }
        }
        let log_val = log(max(sum, fused_uniforms.epsilon)) * fused_uniforms.log10_scale;
        fused_mel_output[out_base + mel] = log_val;
        local_max = max(local_max, log_val);
        mel = mel + 256u;
    }

    smem_max[tid] = local_max;
    workgroupBarrier();

    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            smem_max[tid] = max(smem_max[tid], smem_max[tid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let mmax = smem_max[0] - 8.0;
    mel = tid;
    while (mel < n_mels) {
        let v = fused_mel_output[out_base + mel];
        fused_mel_output[out_base + mel] = (max(v, mmax) + 4.0) * 0.25;
        mel = mel + 256u;
    }
}

/// Single-pass fused windowing + shared-memory radix-2 FFT + power + sparse mel + norm.
/// Supports power-of-two `fft_size <= 1024`. One workgroup processes one frame.
@compute @workgroup_size(256, 1, 1)
fn shared_radix2_mel_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let frame = fused_uniforms.frame_offset + wid.x;
    if (frame >= fused_uniforms.num_frames) {
        return;
    }
    let tid = lid.x;
    let n = fused_uniforms.fft_size;
    let log2_n = fused_uniforms.log2_size;
    let sample_base = frame * fused_uniforms.hop_size;

    var idx = tid;
    while (idx < n) {
        let rev = reverse_bits(idx, log2_n);
        smem_fft[rev] = vec2<f32>(fused_samples[sample_base + idx] * fused_window[idx], 0.0);
        idx = idx + 256u;
    }
    workgroupBarrier();

    run_shared_radix2_fft(n, tid, 0u);

    let live_bins = fused_uniforms.live_bins;
    idx = tid;
    while (idx < live_bins) {
        let v = smem_fft[idx];
        smem_fft[idx].x = v.x * v.x + v.y * v.y;
        idx = idx + 256u;
    }
    workgroupBarrier();

    finish_shared_sparse_mel_norm(frame, tid);
}

/// Single-pass fused windowing + shared-memory Bluestein FFT + power + sparse mel + norm.
/// Supports non-power-of-two `fft_size` with `convolution_size <= 1024` (e.g. Whisper 400).
@compute @workgroup_size(256, 1, 1)
fn shared_bluestein_mel_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let frame = fused_uniforms.frame_offset + wid.x;
    if (frame >= fused_uniforms.num_frames) {
        return;
    }
    let tid = lid.x;
    let n = fused_uniforms.fft_size;
    let conv_n = fused_uniforms.convolution_size;
    let log2_conv = fused_uniforms.log2_size;
    let sample_base = frame * fused_uniforms.hop_size;
    let kernel_base = n;
    let twiddle_base = n + conv_n;

    // Load windowed real input * precomputed chirp directly into bit-reversed shared memory.
    var idx = tid;
    while (idx < conv_n) {
        let rev = reverse_bits(idx, log2_conv);
        if (idx < n) {
            let windowed = fused_samples[sample_base + idx] * fused_window[idx];
            smem_fft[rev] = fused_tables[idx] * windowed;
        } else {
            smem_fft[rev] = vec2<f32>(0.0, 0.0);
        }
        idx = idx + 256u;
    }
    workgroupBarrier();

    // Forward radix-2 FFT of length conv_n.
    run_shared_radix2_fft(conv_n, tid, twiddle_base);

    // Pointwise multiply by kernel FFT and conjugate for inverse FFT via forward FFT.
    idx = tid;
    while (idx < conv_n) {
        smem_fft[idx] = complex_conj(complex_mul(smem_fft[idx], fused_tables[kernel_base + idx]));
        idx = idx + 256u;
    }
    workgroupBarrier();

    // In-place bit-reversal permutation before inverse radix-2 FFT.
    idx = tid;
    while (idx < conv_n) {
        let rev = reverse_bits(idx, log2_conv);
        if (idx < rev) {
            let tmp = smem_fft[idx];
            smem_fft[idx] = smem_fft[rev];
            smem_fft[rev] = tmp;
        }
        idx = idx + 256u;
    }
    workgroupBarrier();

    // Inverse radix-2 FFT (via forward FFT of conjugated spectrum).
    run_shared_radix2_fft(conv_n, tid, twiddle_base);

    // Post-chirp scaling and power extraction into smem_fft[0..live_bins].x.
    let live_bins = fused_uniforms.live_bins;
    let inv_scale = fused_uniforms.inverse_scale;
    idx = tid;
    while (idx < live_bins) {
        let val = complex_conj(smem_fft[idx]) * inv_scale;
        let spec = complex_mul(val, fused_tables[idx]);
        smem_fft[idx].x = spec.x * spec.x + spec.y * spec.y;
        idx = idx + 256u;
    }
    workgroupBarrier();

    finish_shared_sparse_mel_norm(frame, tid);
}

// ---------- Fallback multi-pass kernels for large FFT sizes ----------

@compute @workgroup_size(128, 1, 1)
fn sparse_mel_norm_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let frame = sparse_mel_uniforms.frame_offset + wid.x;
    if (frame >= sparse_mel_uniforms.num_frames) {
        return;
    }
    let tid = lid.x;
    let n_mels = sparse_mel_uniforms.n_mels;
    let live_bins = sparse_mel_uniforms.live_bins;
    let power_base = frame * live_bins;
    let out_base = frame * n_mels;

    var local_max = NEG_INF_F32;
    var mel = tid;
    while (mel < n_mels) {
        let band = mel_bands[mel];
        var sum = 0.0;
        let end_bin = min(band.start_bin + band.len, live_bins);
        if (end_bin > band.start_bin) {
            let count = end_bin - band.start_bin;
            for (var i = 0u; i < count; i = i + 1u) {
                sum = sum + mel_power[power_base + band.start_bin + i] * mel_weights[band.offset + i];
            }
        }
        let log_val = log(max(sum, sparse_mel_uniforms.epsilon)) * sparse_mel_uniforms.log10_scale;
        mel_output[out_base + mel] = log_val;
        local_max = max(local_max, log_val);
        mel = mel + 128u;
    }

    smem_max[tid] = local_max;
    workgroupBarrier();

    var stride = 64u;
    while (stride > 0u) {
        if (tid < stride) {
            smem_max[tid] = max(smem_max[tid], smem_max[tid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let mmax = smem_max[0] - 8.0;
    mel = tid;
    while (mel < n_mels) {
        let v = mel_output[out_base + mel];
        mel_output[out_base + mel] = (max(v, mmax) + 4.0) * 0.25;
        mel = mel + 128u;
    }
}

@compute @workgroup_size(64, 1, 1)
fn window_frames_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = win_uniforms.dispatch_offset + gid.x;
    let total = win_uniforms.fft_size * win_uniforms.num_frames;
    if (idx >= total) {
        return;
    }
    let frame = idx / win_uniforms.fft_size;
    let lane = idx % win_uniforms.fft_size;
    let sample_idx = frame * win_uniforms.hop_size + lane;
    win_output[idx] = vec2<f32>(win_samples[sample_idx] * win_weights[lane], 0.0);
}

@compute @workgroup_size(64, 1, 1)
fn bitreverse_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = bitrev_uniforms.dispatch_offset + gid.x;
    let total = bitrev_uniforms.fft_size * bitrev_uniforms.num_frames;
    if (idx >= total) {
        return;
    }

    let frame = idx / bitrev_uniforms.fft_size;
    let lane = idx % bitrev_uniforms.fft_size;
    let src_lane = reverse_bits(lane, bitrev_uniforms.log2_size);
    let src_index = frame * bitrev_uniforms.fft_size + src_lane;
    bitrev_output[idx] = bitrev_input[src_index];
}

@compute @workgroup_size(64, 1, 1)
fn fft_stage_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let butterfly = stage_uniforms.dispatch_offset + gid.x;
    let butterflies_per_frame = stage_uniforms.fft_size / 2u;
    let total = stage_uniforms.num_frames * butterflies_per_frame;
    if (butterfly >= total) {
        return;
    }

    let frame = butterfly / butterflies_per_frame;
    let local = butterfly % butterflies_per_frame;
    let group = local / stage_uniforms.half_len;
    let pair = local % stage_uniforms.half_len;
    let i = group * stage_uniforms.stage_len + pair;
    let j = i + stage_uniforms.half_len;
    let base = frame * stage_uniforms.fft_size;

    let angle = -2.0 * PI * f32(pair) / f32(stage_uniforms.stage_len);
    let twiddle = vec2<f32>(cos(angle), sin(angle));
    let even = stage_input[base + i];
    let odd = complex_mul(stage_input[base + j], twiddle);

    stage_output[base + i] = even + odd;
    stage_output[base + j] = even - odd;
}

@compute @workgroup_size(64, 1, 1)
fn bluestein_prepare_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = bluestein_prepare_uniforms.dispatch_offset + gid.x;
    let total = bluestein_prepare_uniforms.num_frames * bluestein_prepare_uniforms.convolution_size;
    if (idx >= total) {
        return;
    }

    let frame = idx / bluestein_prepare_uniforms.convolution_size;
    let lane = idx % bluestein_prepare_uniforms.convolution_size;
    if (lane >= bluestein_prepare_uniforms.fft_size) {
        bluestein_prepare_output[idx] = vec2<f32>(0.0, 0.0);
        return;
    }

    let input_idx = frame * bluestein_prepare_uniforms.fft_size + lane;
    let chirp = bluestein_prepare_chirp[lane];
    bluestein_prepare_output[idx] = complex_mul(bluestein_prepare_input[input_idx], chirp);
}

@compute @workgroup_size(64, 1, 1)
fn pointwise_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = pointwise_uniforms.dispatch_offset + gid.x;
    let total = pointwise_uniforms.num_frames * pointwise_uniforms.fft_size;
    if (idx >= total) {
        return;
    }

    let lane = idx % pointwise_uniforms.fft_size;
    pointwise_output[idx] = complex_mul(pointwise_left[idx], pointwise_right[lane]);
}

@compute @workgroup_size(64, 1, 1)
fn conjugate_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = conjugate_uniforms.dispatch_offset + gid.x;
    if (idx >= conjugate_uniforms.total_len) {
        return;
    }

    let value = complex_conj(conjugate_input[idx]);
    conjugate_output[idx] = value * conjugate_uniforms.scale;
}

@compute @workgroup_size(64, 1, 1)
fn bluestein_post_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = bluestein_post_uniforms.dispatch_offset + gid.x;
    let total = bluestein_post_uniforms.num_frames * bluestein_post_uniforms.fft_size;
    if (idx >= total) {
        return;
    }

    let frame = idx / bluestein_post_uniforms.fft_size;
    let bin = idx % bluestein_post_uniforms.fft_size;
    let conv_idx = frame * bluestein_post_uniforms.convolution_size + bin;
    let chirp = bluestein_post_chirp[bin];
    let value = complex_conj(bluestein_post_input[conv_idx]) * bluestein_post_uniforms.inverse_scale;
    bluestein_post_output[idx] = complex_mul(value, chirp);
}

@compute @workgroup_size(64, 1, 1)
fn power_extract_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = pwr_uniforms.dispatch_offset + gid.x;
    let total = pwr_uniforms.num_frames * pwr_uniforms.live_bins;
    if (idx >= total) {
        return;
    }
    let frame = idx / pwr_uniforms.live_bins;
    let bin = idx % pwr_uniforms.live_bins;
    let v = pwr_fft[frame * pwr_uniforms.fft_size + bin];
    pwr_out[idx] = v.x * v.x + v.y * v.y;
}
