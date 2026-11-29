use image::{ImageBuffer, Rgb};
use ndarray::{concatenate, Array2, Axis};
use std::collections::HashSet;

#[derive(Copy, Clone)]
pub struct DetectionSettings {
    pub min_energy: f64,
    pub min_y: usize,
    pub min_x: usize,
    pub min_mel: usize,
}

impl Default for DetectionSettings {
    fn default() -> Self {
        Self {
            min_energy: 0.98,
            min_y: 11,
            min_x: 5,
            min_mel: 2,
        }
    }
}

/// The purpose of these settings is to detect the "edges" of features in the
/// mel spectrogram, favouring gradients that are longer in the time axis and
/// above a certain power threshold.
///
/// Speech is characteristic for occupying several mel frequency bins at once
/// and continuing for several frames.
///
/// We naively sketch these waves as vectors, and find vertical columns where
/// there are no intersections above certain threshold - ie, short gaps in
/// speech.
///
/// `min_energy`: the relative power of the signal, set around `0.98` to
///  discard noise while preserving speech edges.
/// `min_y`: this refers to the number of mel bins the gradient intersects.
/// `min_x`: the number of distinct gradients that must
///  cross a column on the x-asis for it to be considered generally
///  intersected. The reasoning here is that speech will always occupy more
///  than one mel frequency bin so a time frame with speech will have several
///  or more intersections.
///  `min_mel`: bins below this wont be counted. Useful if the signal
///  is noisy in the very low (first couple of bins) frequencies.
///
/// See `doc/jfk_vad_boundaries.png` for a visualisation.
impl DetectionSettings {
    pub fn new(min_energy: f64, min_y: usize, min_x: usize, min_mel: usize) -> Self {
        Self {
            min_energy,
            min_y,
            min_x,
            min_mel,
        }
    }

    /// Signals below this threshold will not be counted in edge detection.
    /// `0.98` is a good default.
    pub fn min_energy(&self) -> f64 {
        self.min_energy
    }

    /// The min length of a detectable gradient in x-asis frames.
    /// `11` is a good default.
    pub fn min_y(&self) -> usize {
        self.min_y
    }

    /// The min number of gradients allowed to intersect an x-axis before it is
    /// discounted from being a speech boundary.
    /// `5` is the default.
    pub fn min_x(&self) -> usize {
        self.min_x
    }

    /// Ignore mel bands below this setting.
    /// `2` is a good default.
    pub fn min_mel(&self) -> usize {
        self.min_mel
    }
}

pub struct VoiceActivityDetector {
    /// The last `min_x` frames, oldest first.
    mel_buffer: Vec<Array2<f64>>,
    settings: DetectionSettings,
    frame_index: usize,
    timing: Option<VadFrameTiming>,
    scratch: VadScratch,
    /// Raw classification of the column triple that starts at each buffered
    /// frame. It is valid only while every buffered frame is one column of the
    /// same height, which is the streaming case: a new frame then needs only
    /// one new triple.
    column_cache: Vec<bool>,
    column_cache_valid: bool,
}

/// Buffers reused across [`VoiceActivityDetector::add_activity`] calls.
#[derive(Default)]
struct VadScratch {
    columns: Vec<ColumnSource>,
    raw: Vec<bool>,
    prefix_true: Vec<usize>,
    smoothed: Vec<bool>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VadFrameTiming {
    pub fft_size: usize,
    pub hop_size: usize,
    pub sampling_rate: f64,
}

impl VadFrameTiming {
    pub fn new(fft_size: usize, hop_size: usize, sampling_rate: f64) -> Self {
        Self {
            fft_size,
            hop_size,
            sampling_rate,
        }
    }

    pub fn timestamps_for_frame(&self, frame_index: usize) -> VoiceActivityTimestamps {
        let start_sample = frame_index.saturating_mul(self.hop_size);
        let center_sample = start_sample.saturating_add(self.fft_size / 2);
        let end_sample = start_sample.saturating_add(self.fft_size);

        VoiceActivityTimestamps {
            start_ms: sample_to_ms(start_sample, self.sampling_rate),
            center_ms: sample_to_ms(center_sample, self.sampling_rate),
            end_ms: sample_to_ms(end_sample, self.sampling_rate),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VoiceActivityTimestamps {
    pub start_ms: usize,
    pub center_ms: usize,
    pub end_ms: usize,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VoiceActivity {
    pub active: bool,
    pub frame_index: usize,
    pub leading_active_columns: usize,
    pub active_columns: usize,
    pub window_columns: usize,
    pub confidence: f64,
    pub timestamps: Option<VoiceActivityTimestamps>,
}

impl VoiceActivityDetector {
    pub fn new(settings: &DetectionSettings) -> Self {
        let mel_buffer: Vec<Array2<f64>> = Vec::new();

        Self {
            mel_buffer,
            settings: settings.to_owned(),
            frame_index: 0,
            timing: None,
            scratch: VadScratch::default(),
            column_cache: Vec::new(),
            column_cache_valid: false,
        }
    }

    pub fn new_with_timing(settings: &DetectionSettings, timing: VadFrameTiming) -> Self {
        let mut vad = Self::new(settings);
        vad.timing = Some(timing);
        vad
    }

    /// Add Mel spectrogram - should be a single frame.
    pub fn add(&mut self, frame: &Array2<f64>) -> Option<bool> {
        let min_x = self.settings.min_x;
        let _frame_index = self.push_frame(frame);
        if self.mel_buffer.len() < min_x {
            return None;
        }
        if self.column_cache_valid {
            // Smoothed column 0 looks at window [0..=4] of the raw mask.
            let end = 5.min(self.column_cache.len());
            if end == 0 {
                return Some(false);
            }
            let count_true = self.column_cache[..end]
                .iter()
                .filter(|&&active| active)
                .count();
            return Some(count_true * 2 >= end);
        }
        classify_window(&self.mel_buffer, &self.settings, &mut self.scratch);
        Some(self.scratch.smoothed.first().copied().unwrap_or(false))
    }

    /// Add a single Mel spectrogram frame and return the activity decision with
    /// its STFT frame index and optional timestamps.
    ///
    /// Note: `frame_index` and `timestamps` correspond to the frame just added
    /// (the newest frame in the `min_x`-frame lookahead window).
    pub fn add_activity(&mut self, frame: &Array2<f64>) -> Option<VoiceActivity> {
        let frame_index = self.push_frame(frame);
        let min_x = self.settings.min_x;
        if self.mel_buffer.len() < min_x {
            return None;
        }

        // check if we are at cutable frame position
        if self.column_cache_valid {
            smooth_mask(
                &self.column_cache,
                4,
                &mut self.scratch.prefix_true,
                &mut self.scratch.smoothed,
            );
        } else {
            classify_window(&self.mel_buffer, &self.settings, &mut self.scratch);
        }
        let smoothed = &self.scratch.smoothed;
        let active_columns = smoothed.iter().filter(|active| **active).count();
        let window_columns = smoothed.len();
        let leading_active_columns = smoothed.iter().take_while(|active| **active).count();
        let active = smoothed.first().copied().unwrap_or(false);

        Some(VoiceActivity {
            active,
            frame_index,
            leading_active_columns,
            active_columns,
            window_columns,
            confidence: if window_columns == 0 {
                0.0
            } else {
                active_columns as f64 / window_columns as f64
            },
            timestamps: self
                .timing
                .map(|timing| timing.timestamps_for_frame(frame_index)),
        })
    }

    fn push_frame(&mut self, frame: &Array2<f64>) -> usize {
        let frame_index = self.frame_index;
        self.frame_index = self.frame_index.wrapping_add(1);

        let min_x = self.settings.min_x;
        if min_x > 0 {
            let removed_oldest = self.mel_buffer.len() == min_x;
            if removed_oldest {
                // Reuse the storage of the oldest frame for the new frame.
                let mut oldest = self.mel_buffer.remove(0);
                if oldest.dim() == frame.dim() {
                    oldest.assign(frame);
                } else {
                    oldest = frame.as_standard_layout().into_owned();
                }
                self.mel_buffer.push(oldest);
            } else {
                self.mel_buffer
                    .push(frame.as_standard_layout().into_owned());
            }
            self.update_column_cache(removed_oldest);
        }
        frame_index
    }

    /// Updates `column_cache` after the newest frame was appended and, if
    /// `removed_oldest`, the oldest frame was dropped.
    fn update_column_cache(&mut self, removed_oldest: bool) {
        let height = self.mel_buffer[0].nrows();
        let single_column = |frame: &Array2<f64>| frame.ncols() == 1 && frame.nrows() == height;
        // Single-column windows of fewer than 3 frames have no column triple,
        // and classify_window handles them.
        let cacheable = self.settings.min_x >= 3 && height >= 3;

        let newest = self.mel_buffer.len() - 1;
        if self.column_cache_valid && cacheable && single_column(&self.mel_buffer[newest]) {
            if removed_oldest && !self.column_cache.is_empty() {
                self.column_cache.remove(0);
            }
            if self.mel_buffer.len() >= 3 {
                let active = self.classify_triple(newest - 2);
                self.column_cache.push(active);
            }
            return;
        }

        self.column_cache.clear();
        self.column_cache_valid = cacheable && self.mel_buffer.iter().all(single_column);
        if self.column_cache_valid {
            for start in 0..self.mel_buffer.len().saturating_sub(2) {
                let active = self.classify_triple(start);
                self.column_cache.push(active);
            }
        }
    }

    /// Raw classification of the single-column frames `start..start + 3`.
    fn classify_triple(&self, start: usize) -> bool {
        let frames = &self.mel_buffer[start..start + 3];
        classify_single_column_triple(
            frame_data(&frames[0]),
            frame_data(&frames[1]),
            frame_data(&frames[2]),
            self.settings.min_mel,
            self.settings.min_y,
            min_energy_sq(self.settings.min_energy),
        )
    }
}

#[inline]
fn min_energy_sq(min_energy: f64) -> f64 {
    if min_energy <= 0.0 {
        0.0
    } else {
        min_energy * min_energy
    }
}

fn sample_to_ms(sample: usize, sampling_rate: f64) -> usize {
    ((sample as f64 / sampling_rate) * 1000.0).round() as usize
}

pub fn vad_on(edge_info: &EdgeInfo, n: usize) -> bool {
    if n == 0 {
        return true;
    }
    let intersected_columns = &edge_info.intersected_columns;

    if intersected_columns.is_empty() {
        return false;
    }

    let mut contiguous_count = 1;
    if contiguous_count >= n {
        return true;
    }
    let mut prev_index = intersected_columns[0];

    for &index in &intersected_columns[1..] {
        if index == prev_index + 1 {
            contiguous_count += 1;
        } else {
            contiguous_count = 1;
        }

        if contiguous_count >= n {
            return true;
        }

        prev_index = index;
    }

    false
}

pub fn vad_boundaries(frames: &[Array2<f64>], settings: &DetectionSettings) -> EdgeInfo {
    let mut scratch = VadScratch::default();
    classify_window(frames, settings, &mut scratch);

    // Split the smoothed results into active (intersected) and inactive (non-intersected) columns.
    let mut intersected_columns = Vec::new();
    let mut non_intersected_columns = Vec::new();
    for (x, &active) in scratch.smoothed.iter().enumerate() {
        if active {
            intersected_columns.push(x);
        } else {
            non_intersected_columns.push(x);
        }
    }

    // We leave gradient_positions empty in this version.
    let gradient_positions = HashSet::new();

    EdgeInfo::new(
        non_intersected_columns,
        intersected_columns,
        gradient_positions,
    )
}

/// Classifies each column of the window and writes the smoothed mask to
/// `scratch.smoothed`. The mask is empty when the window is too small.
fn classify_window(frames: &[Array2<f64>], settings: &DetectionSettings, scratch: &mut VadScratch) {
    scratch.raw.clear();
    scratch.smoothed.clear();

    let Some(first_frame) = frames.first() else {
        return;
    };

    // The column classifiers read each frame as a row-major slice.
    if frames.iter().any(|frame| !frame.is_standard_layout()) {
        let frames = frames
            .iter()
            .map(|frame| frame.as_standard_layout().into_owned())
            .collect::<Vec<_>>();
        classify_window(&frames, settings, scratch);
        return;
    }

    let height = first_frame.nrows();
    let width: usize = frames
        .iter()
        .map(|frame| {
            debug_assert_eq!(frame.nrows(), height);
            frame.ncols()
        })
        .sum();

    if height < 3 || width < 3 {
        return;
    }

    scratch.raw.resize(width - 2, false);
    let min_energy_sq = min_energy_sq(settings.min_energy);

    if frames.len() == 1 {
        let frame = &frames[0];
        let data = frame
            .as_slice()
            .expect("VAD expects contiguous spectrogram frames");
        classify_columns_in_frame(
            data,
            frame.ncols(),
            height,
            settings.min_mel,
            settings.min_y,
            min_energy_sq,
            &mut scratch.raw,
        );
    } else {
        scratch.columns.clear();
        for (frame_index, frame) in frames.iter().enumerate() {
            scratch
                .columns
                .extend((0..frame.ncols()).map(|local_x| ColumnSource {
                    frame_index,
                    local_x,
                }));
        }

        classify_columns_across_frames(
            frames,
            &scratch.columns,
            height,
            settings.min_mel,
            settings.min_y,
            min_energy_sq,
            &mut scratch.raw,
        );
    }

    // Apply temporal smoothing via a moving-window majority vote.
    // For each index, we consider a window of neighboring columns (window size can be adjusted).
    smooth_mask(
        &scratch.raw,
        4,
        &mut scratch.prefix_true,
        &mut scratch.smoothed,
    );
}

/// Applies a simple temporal smoothing (moving-window majority vote) over a binary mask.
/// For each index, we look at the window of values [i-window, i+window] and set the smoothed
/// value to true if at least half of the values in that window are true.
fn smooth_mask(
    mask: &[bool],
    window: usize,
    prefix_true: &mut Vec<usize>,
    smoothed: &mut Vec<bool>,
) {
    let n = mask.len();
    prefix_true.clear();
    prefix_true.push(0);
    let mut count = 0;
    for &value in mask {
        count += usize::from(value);
        prefix_true.push(count);
    }

    smoothed.clear();
    smoothed.extend((0..n).map(|i| {
        let start = i.saturating_sub(window);
        let end = (i + window + 1).min(n);
        let count_true = prefix_true[end] - prefix_true[start];
        count_true * 2 >= (end - start)
    }));
}

#[derive(Copy, Clone)]
struct ColumnSource {
    frame_index: usize,
    local_x: usize,
}

fn frame_data(frame: &Array2<f64>) -> &[f64] {
    frame
        .as_slice()
        .expect("VAD expects contiguous spectrogram frames")
}

/// Fast path for three contiguous single-column frames, reusing each row
/// across consecutive Sobel 3x3 windows (3 loads per row instead of 8).
fn classify_single_column_triple(
    c0: &[f64],
    c1: &[f64],
    c2: &[f64],
    min_mel: usize,
    min_y: usize,
    min_energy_sq: f64,
) -> bool {
    if min_y == 0 {
        return true;
    }
    let height = c0.len();
    let end_y = height.saturating_sub(2);
    let start_y = min_mel.min(end_y);
    if start_y >= end_y {
        return false;
    }

    let mut tl = c0[start_y];
    let mut tc = c1[start_y];
    let mut tr = c2[start_y];
    let mut ml = c0[start_y + 1];
    let mut mc = c1[start_y + 1];
    let mut mr = c2[start_y + 1];
    let mut count = 0;

    for y in start_y..end_y {
        let bl = c0[y + 2];
        let bc = c1[y + 2];
        let br = c2[y + 2];

        if sobel_gradient_sq([tl, tc, tr], [ml, mr], [bl, bc, br]) >= min_energy_sq {
            count += 1;
            if count >= min_y {
                return true;
            }
        }

        tl = ml;
        tc = mc;
        tr = mr;
        ml = bl;
        mc = bc;
        mr = br;
    }
    false
}

fn classify_columns_in_frame(
    frame: &[f64],
    width: usize,
    height: usize,
    min_mel: usize,
    min_y: usize,
    min_energy_sq: f64,
    output: &mut [bool],
) {
    if min_y == 0 {
        output.fill(true);
        return;
    }

    let end_y = height - 2;
    let start_y = min_mel.min(end_y);
    if start_y >= end_y {
        return;
    }

    for (x, is_active) in output.iter_mut().enumerate() {
        let row0 = start_y * width + x;
        let row1 = row0 + width;
        let mut tl = frame[row0];
        let mut tc = frame[row0 + 1];
        let mut tr = frame[row0 + 2];
        let mut ml = frame[row1];
        let mut mc = frame[row1 + 1];
        let mut mr = frame[row1 + 2];
        let mut count = 0;

        let mut row2 = row1 + width;
        for _ in start_y..end_y {
            let bl = frame[row2];
            let bc = frame[row2 + 1];
            let br = frame[row2 + 2];

            if sobel_gradient_sq([tl, tc, tr], [ml, mr], [bl, bc, br]) >= min_energy_sq {
                count += 1;
                if count >= min_y {
                    *is_active = true;
                    break;
                }
            }

            tl = ml;
            tc = mc;
            tr = mr;
            ml = bl;
            mc = bc;
            mr = br;
            row2 += width;
        }
    }
}

fn classify_columns_across_frames(
    frames: &[Array2<f64>],
    columns: &[ColumnSource],
    height: usize,
    min_mel: usize,
    min_y: usize,
    min_energy_sq: f64,
    output: &mut [bool],
) {
    if min_y == 0 {
        output.fill(true);
        return;
    }

    let start_y = min_mel.min(height - 2);

    for (x, is_active) in output.iter_mut().enumerate() {
        let c0 = columns[x];
        let c1 = columns[x + 1];
        let c2 = columns[x + 2];
        let (f0, w0) = (
            frame_data(&frames[c0.frame_index]),
            frames[c0.frame_index].ncols(),
        );
        let (f1, w1) = (
            frame_data(&frames[c1.frame_index]),
            frames[c1.frame_index].ncols(),
        );
        let (f2, w2) = (
            frame_data(&frames[c2.frame_index]),
            frames[c2.frame_index].ncols(),
        );
        let mut count = 0;

        for y in start_y..(height - 2) {
            let row00 = (y * w0) + c0.local_x;
            let row01 = (y * w1) + c1.local_x;
            let row02 = (y * w2) + c2.local_x;
            let row10 = row00 + w0;
            let row12 = row02 + w2;
            let row20 = row10 + w0;
            let row21 = row01 + (2 * w1);
            let row22 = row12 + w2;

            let tl = f0[row00];
            let tc = f1[row01];
            let tr = f2[row02];
            let ml = f0[row10];
            let mr = f2[row12];
            let bl = f0[row20];
            let bc = f1[row21];
            let br = f2[row22];

            if sobel_gradient_sq([tl, tc, tr], [ml, mr], [bl, bc, br]) >= min_energy_sq {
                count += 1;
                if count >= min_y {
                    *is_active = true;
                    break;
                }
            }
        }
    }
}

/// Squared Sobel gradient of a 3x3 neighborhood without its center value.
#[inline]
fn sobel_gradient_sq([tl, tc, tr]: [f64; 3], [ml, mr]: [f64; 2], [bl, bc, br]: [f64; 3]) -> f64 {
    let gradient_x = (tr + (2.0 * mr) + br) - (tl + (2.0 * ml) + bl);
    let gradient_y = (bl + (2.0 * bc) + br) - (tl + (2.0 * tc) + tr);
    (gradient_x * gradient_x) + (gradient_y * gradient_y)
}

/// EdgeInfo is the result of Voice Activity Detection.
/// `non_intersected_columns` are good places to cut and send to speech-to-text
#[derive(Debug)]
pub struct EdgeInfo {
    non_intersected_columns: Vec<usize>,
    intersected_columns: Vec<usize>,
    gradient_positions: HashSet<(usize, usize)>,
}

impl EdgeInfo {
    pub fn new(
        non_intersected_columns: Vec<usize>,
        intersected_columns: Vec<usize>,
        gradient_positions: HashSet<(usize, usize)>,
    ) -> Self {
        EdgeInfo {
            non_intersected_columns,
            intersected_columns,
            gradient_positions,
        }
    }

    /// The x-index of frames that don't intersect an edge.
    pub fn non_intersected(&self) -> Vec<usize> {
        self.non_intersected_columns.clone()
    }

    /// The x-index of frames that intersect an edge.
    pub fn intersected(&self) -> Vec<usize> {
        self.intersected_columns.clone()
    }

    /// A bitmap of detected gradient positions.
    pub fn gradient_positions(&self) -> HashSet<(usize, usize)> {
        self.gradient_positions.clone()
    }
}

/// An image of the mel spectrogram, useful for testing detection settings.
/// Edge detection is overlayed in red and boundary detection in green.
pub fn as_image(
    frames: &[Array2<f64>],
    non_intersected_columns: &[usize],
    gradient_positions: &HashSet<(usize, usize)>,
) -> ImageBuffer<Rgb<u8>, Vec<u8>> {
    let array_views: Vec<_> = frames.iter().map(|a| a.view()).collect();
    let array_view = concatenate(Axis(1), &array_views).unwrap();
    let shape = array_view.raw_dim();
    let width = shape[1];
    let height = shape[0];
    let mut img_buffer = ImageBuffer::new(width as u32, height as u32);

    let max_val = array_view.fold(0.0, |acc: f64, &val| acc.max(val));
    let scale = if max_val > 0.0 && max_val.is_finite() {
        255.0 / max_val
    } else {
        0.0
    };
    let scaled_image: Array2<u8> = array_view.mapv(|val| (val * scale).clamp(0.0, 255.0) as u8);

    let mut non_intersected_mask = vec![false; width];
    for &col in non_intersected_columns {
        if col < width {
            non_intersected_mask[col] = true;
        }
    }

    let tint_value = 200;

    for (y, row) in scaled_image.outer_iter().rev().enumerate() {
        for (x, &val) in row.into_iter().enumerate() {
            let mut rgb_pixel = Rgb([val, val, val]);

            if non_intersected_mask[x] {
                if y < 10 {
                    // Set the pixel to be entirely green for the top 10 rows
                    let green_tint = Rgb([0, 255, 0]);
                    rgb_pixel = green_tint;
                } else {
                    // Apply a subtle green tint to the pixel for the rest of the rows
                    let green_tint_value = 60;
                    let green_tint = Rgb([val, val.saturating_add(green_tint_value), val]);
                    rgb_pixel = green_tint;
                }
            }

            let inverted_y = height.saturating_sub(y + 3);
            if gradient_positions.contains(&(x, inverted_y)) {
                let tint = Rgb([tint_value, 0, 0]);
                rgb_pixel = Rgb([
                    rgb_pixel[0].saturating_add(tint[0]),
                    rgb_pixel[1].saturating_add(tint[1]),
                    rgb_pixel[2].saturating_add(tint[2]),
                ]);
            }

            img_buffer.put_pixel(x as u32, y as u32, rgb_pixel);
        }
    }

    img_buffer
}

/// Returns number of FFT frames are needed for nth milliseconds
pub fn n_frames_for_duration(hop_size: usize, sampling_rate: f64, duration_ms: usize) -> usize {
    let frame_duration = hop_size as f32 / sampling_rate as f32 * 1000.0;
    let total_frames = (duration_ms as f32 / frame_duration).ceil() as u32;
    total_frames as usize
}

/// Returns milliseconds nth FFT frames represent
pub fn duration_ms_for_n_frames(hop_size: usize, sampling_rate: f64, total_frames: usize) -> usize {
    let frame_duration = hop_size as f64 / sampling_rate * 1000.0;
    (total_frames as f64 * frame_duration) as usize
}

/// Formats milliseconds to HH:MM:SS.MS
pub fn format_milliseconds(milliseconds: u64) -> String {
    let total_seconds = milliseconds / 1000;
    let ms = milliseconds % 1000;
    let seconds = total_seconds % 60;
    let total_minutes = total_seconds / 60;
    let minutes = total_minutes % 60;
    let hours = total_minutes / 60;

    format!("{:02}:{:02}:{:02}.{:03}", hours, minutes, seconds, ms)
}

/// Smoke test - see the generated `./test/vad.png`.
/// green lines are the cutsecs predicted to not intersect speech,
/// red pixels are the detected gradients.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{load_tga_8bit, to_array2};
    use crate::test_support::{fuzz_cases, Rng};
    use ndarray::ShapeBuilder;

    #[test]
    fn test_detection_settings_default() {
        let settings = DetectionSettings::default();
        assert_eq!(settings.min_energy, 0.98);
        assert_eq!(settings.min_y, 11);
        assert_eq!(settings.min_x, 5);
        assert_eq!(settings.min_mel, 2);
    }

    #[test]
    fn test_speech_detection() {
        let n_mels = 80;
        let min_x = 10;
        let settings = DetectionSettings {
            min_energy: 1.0,
            min_y: 10,
            min_x,
            min_mel: 0,
        };

        let ids = vec![21168, 23760, 41492, 41902, 63655, 7497, 39744];
        for id in ids {
            let file_path = format!("./testdata/blank/frame_{}.tga", id);
            let dequantized_mel = load_tga_8bit(&file_path).unwrap();
            let frames = to_array2(&dequantized_mel, n_mels);

            let edge_info = vad_boundaries(std::slice::from_ref(&frames), &settings);
            dbg!(file_path);
            assert!(!vad_on(&edge_info, min_x));
        }

        let ids = vec![11648, 2889, 4694, 4901, 27125];
        for id in ids {
            let file_path = format!("./testdata/speech/frame_{}.tga", id);
            let dequantized_mel = load_tga_8bit(&file_path).unwrap();
            let frames = to_array2(&dequantized_mel, n_mels);

            let edge_info = vad_boundaries(std::slice::from_ref(&frames), &settings);
            assert!(vad_on(&edge_info, min_x));

            //assert!(edge_info.gradient_count > 800);
        }
    }

    #[ignore]
    #[test]
    fn test_vad_debug() {
        let n_mels = 80;
        let settings = DetectionSettings {
            min_energy: 1.0,
            min_y: 6,
            min_x: 1,
            min_mel: 0,
        };

        let start = std::time::Instant::now();
        let file_path = "./testdata/jfk_full_speech_chunk0_golden.tga";
        let dequantized_mel = load_tga_8bit(file_path).unwrap();
        let frames = to_array2(&dequantized_mel, n_mels);

        let edge_info = vad_boundaries(std::slice::from_ref(&frames), &settings);

        let elapsed = start.elapsed().as_millis();
        eprintln!("test_vad_debug elapsed={elapsed}ms");
        let img = as_image(
            std::slice::from_ref(&frames),
            &edge_info.non_intersected(),
            &edge_info.gradient_positions(),
        );

        img.save("./doc/debug.png").unwrap();
    }

    #[test]
    fn test_vad_boundaries() {
        let n_mels = 80;
        let settings = DetectionSettings {
            min_energy: 1.0,
            min_y: 3,
            min_x: 6,
            min_mel: 0,
        };

        let start = std::time::Instant::now();
        let file_path = "./testdata/quantized_mel_golden.tga";
        let dequantized_mel = load_tga_8bit(file_path).unwrap();

        let frames = to_array2(&dequantized_mel, n_mels);

        let edge_info = vad_boundaries(std::slice::from_ref(&frames), &settings);

        let elapsed = start.elapsed().as_millis();
        eprintln!("test_vad_boundaries elapsed={elapsed}ms");
        assert!(!edge_info.intersected().is_empty());
    }

    #[ignore]
    #[test]
    fn test_stage() {
        let n_mels = 80;
        let settings = DetectionSettings {
            min_energy: 1.0,
            min_y: 3,
            min_x: 3,
            min_mel: 0,
        };
        let mut stage = VoiceActivityDetector::new(&settings);

        let file_path = "./testdata/quantized_mel_golden.tga";
        let dequantized_mel = load_tga_8bit(file_path).unwrap();
        let frames = to_array2(&dequantized_mel, n_mels);
        let chunk_size = 1;
        let chunks: Vec<Array2<f64>> = frames
            .axis_chunks_iter(Axis(1), chunk_size)
            .map(|chunk| chunk.to_owned())
            .collect();

        let start = std::time::Instant::now();

        for mel in &chunks {
            let _ = stage.add(mel).is_some();
        }
        let elapsed = start.elapsed().as_millis();
        eprintln!("test_stage elapsed={elapsed}ms");
    }

    fn random_frame(rng: &mut Rng, height: usize, width: usize) -> Array2<f64> {
        let scale = [0.1, 1.0, 4.0][rng.range(0, 2)];
        let flat = rng.chance(0.2);
        let column_major = rng.chance(0.2);
        Array2::from_shape_fn((height, width).set_f(column_major), |_| {
            if flat {
                1.0
            } else {
                rng.unit() * scale
            }
        })
    }

    fn random_settings(rng: &mut Rng, height: usize) -> DetectionSettings {
        DetectionSettings {
            min_energy: [0.0, 0.5, 0.98, 2.0, rng.unit() * 3.0][rng.range(0, 4)],
            min_y: rng.range(0, 12),
            min_x: rng.range(0, 12),
            min_mel: rng.range(0, height + 2),
        }
    }

    /// Streaming decisions must equal `vad_boundaries` over the last `min_x`
    /// frames, for single-column and multi-column frames.
    #[test]
    fn fuzz_streaming_vad_matches_window_boundaries() {
        let mut rng = Rng::new(8);
        for case in 0..fuzz_cases(200) {
            let height = if rng.chance(0.1) {
                rng.range(1, 2)
            } else {
                rng.range(3, 40)
            };
            let settings = random_settings(&mut rng, height);
            let multi_column = rng.chance(0.3);
            let frames = (0..rng.range(0, 60))
                .map(|_| {
                    let width = if multi_column && rng.chance(0.2) {
                        rng.range(2, 3)
                    } else {
                        1
                    };
                    random_frame(&mut rng, height, width)
                })
                .collect::<Vec<_>>();

            let mut vad = VoiceActivityDetector::new(&settings);
            for (frame_idx, frame) in frames.iter().enumerate() {
                let label = format!("case {case} frame {frame_idx}");
                let activity = vad.add_activity(frame);
                if frame_idx + 1 < settings.min_x {
                    assert!(activity.is_none(), "{label}");
                    continue;
                }
                let activity = activity.unwrap_or_else(|| panic!("{label}: missing decision"));
                let window = &frames[frame_idx + 1 - settings.min_x..=frame_idx];
                let edge_info = vad_boundaries(window, &settings);
                let intersected = edge_info.intersected();
                let window_columns = intersected.len() + edge_info.non_intersected().len();
                let leading = intersected
                    .iter()
                    .enumerate()
                    .take_while(|(expected, column)| *expected == **column)
                    .count();
                assert_eq!(activity.frame_index, frame_idx, "{label}");
                assert_eq!(activity.active, intersected.first() == Some(&0), "{label}");
                assert_eq!(activity.active_columns, intersected.len(), "{label}");
                assert_eq!(activity.window_columns, window_columns, "{label}");
                assert_eq!(activity.leading_active_columns, leading, "{label}");
            }
        }
    }

    /// `vad_boundaries` classifies a list of frames and the same columns in
    /// one frame through different code paths. Both must agree.
    #[test]
    fn fuzz_vad_boundaries_frame_split_does_not_change_result() {
        let mut rng = Rng::new(9);
        for case in 0..fuzz_cases(300) {
            let height = rng.range(1, 30);
            let settings = random_settings(&mut rng, height);
            let frames = (0..rng.range(1, 12))
                .map(|_| {
                    let width = rng.range(1, 4);
                    random_frame(&mut rng, height, width)
                })
                .collect::<Vec<_>>();
            let views = frames.iter().map(|frame| frame.view()).collect::<Vec<_>>();
            let joined = concatenate(Axis(1), &views).unwrap();

            let split = vad_boundaries(&frames, &settings);
            let whole = vad_boundaries(&[joined], &settings);
            assert_eq!(split.intersected(), whole.intersected(), "case {case}");
            assert_eq!(
                split.non_intersected(),
                whole.non_intersected(),
                "case {case}"
            );
        }
    }

    #[test]
    fn vad_on_handles_small_n_and_single_column() {
        let one = EdgeInfo::new(vec![], vec![5], HashSet::new());
        assert!(vad_on(&one, 0));
        assert!(vad_on(&one, 1));
        assert!(!vad_on(&one, 2));

        let empty = EdgeInfo::new(vec![0, 1], vec![], HashSet::new());
        assert!(vad_on(&empty, 0));
        assert!(!vad_on(&empty, 1));
    }

    #[test]
    fn negative_min_energy_and_zero_image_do_not_fail() {
        let frame = Array2::from_elem((8, 6), -1.0_f64);
        let settings = DetectionSettings::new(-0.5, 1, 3, 0);
        let info = vad_boundaries(std::slice::from_ref(&frame), &settings);
        assert_eq!(info.intersected(), vec![0, 1, 2, 3]);

        let img = as_image(
            std::slice::from_ref(&frame),
            &info.non_intersected(),
            &HashSet::new(),
        );
        assert_eq!(img.dimensions(), (6, 8));
    }
}
