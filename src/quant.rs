use ndarray::{s, Array2};
use std::fs::File;
use std::io::{self, Read, Write};

#[derive(Debug)]
pub struct QuantizationRange {
    pub min: f32,
    pub max: f32,
}

/// Create a TARGA format image data for the spectrogram. `data` must be interleaved in major row order:
/// use ['mel::interleave_frames`] on the spectrogram first.
///
/// The min/max range used in quantization is stored in the header.
pub fn save_tga_8bit(data: &[f32], n_mels: usize, path: &str) -> io::Result<()> {
    assert!(n_mels > 0, "n_mels must be greater than zero");
    assert_eq!(
        data.len() % n_mels,
        0,
        "data length must be divisible by n_mels"
    );
    let width = data.len() / n_mels;
    assert!(
        width < u16::MAX as usize,
        "width greater than TARGA max, use [`tga_8bit`]"
    );
    assert!(
        n_mels <= u16::MAX as usize,
        "n_mels greater than TARGA max"
    );

    let data = tga_8bit_data(data, n_mels);
    let mut file = File::create(path)?;
    file.write_all(&data)?;

    Ok(())
}

pub fn tga_8bit(data: &[f32], n_mels: usize) -> Vec<Vec<u8>> {
    let mut result = Vec::new();
    for chunk in chunk_frames_into_strides(data.to_vec(), n_mels, u16::MAX as usize) {
        result.push(tga_8bit_data(&chunk, n_mels));
    }

    result
}

pub fn tga_8bit_data(data: &[f32], n_mels: usize) -> Vec<u8> {
    assert!(n_mels > 0, "n_mels must be greater than zero");
    assert_eq!(
        data.len() % n_mels,
        0,
        "data length must be divisible by n_mels"
    );
    let width = data.len() / n_mels;
    assert!(
        width <= u16::MAX as usize,
        "width greater than TARGA max, use [`tga_8bit`]"
    );
    assert!(
        n_mels <= u16::MAX as usize,
        "n_mels greater than TARGA max"
    );

    // Quantize the floating-point data to 8-bit grayscale
    let (tga_data, range) = quantize(data);

    let width = width as u16;
    let height = n_mels as u16;

    // Combine the TGA header (18 bytes) + 8-byte image ID (min/max f32) and image data
    let mut tga_image = Vec::with_capacity(26 + tga_data.len());
    tga_image.push(8u8); // ID len
    tga_image.push(0u8); // color map type (unused)
    tga_image.push(3u8); // Uncompressed, black and white images.
    tga_image.extend_from_slice(&[0u8; 5]); // color map spec (unused)
    tga_image.extend_from_slice(&[0u8; 4]); // X and Y Origin (unused)
    tga_image.extend_from_slice(&width.to_le_bytes()); // Image Width (little-endian)
    tga_image.extend_from_slice(&height.to_le_bytes()); // Image Height (little-endian)
    tga_image.push(8u8); // Bits per Pixel (8 bits)
    tga_image.push(0u8);
    tga_image.extend_from_slice(&range.min.to_le_bytes());
    tga_image.extend_from_slice(&range.max.to_le_bytes());
    tga_image.extend_from_slice(&tga_data);

    tga_image
}

pub fn parse_tga_8bit(data: &[u8]) -> io::Result<Vec<f32>> {
    let mut cursor = io::Cursor::new(data);
    let mut tga_data = Vec::new();
    let mut min_bytes = [0u8; 4];
    let mut max_bytes = [0u8; 4];

    // Discard TGA header (18 bytes)
    cursor.set_position(18);

    cursor.read_exact(&mut min_bytes)?;
    cursor.read_exact(&mut max_bytes)?;

    let min = f32::from_le_bytes(min_bytes);
    let max = f32::from_le_bytes(max_bytes);

    let range = QuantizationRange { min, max };

    cursor.read_to_end(&mut tga_data)?;

    let mel = dequantize(&tga_data, &range);

    Ok(mel)
}

/// Load a TARGA file from disk, returning the interleaved frame data.
pub fn load_tga_8bit(path: &str) -> io::Result<Vec<f32>> {
    let mut file = File::open(path)?;
    let mut tga_data = Vec::new();
    file.read_to_end(&mut tga_data)?;

    parse_tga_8bit(&tga_data)
}

/// Utility function to chunk a major row-order interleaved spectrogram
pub fn chunk_frames_into_strides(
    frames: Vec<f32>,
    n_mels: usize,
    stride_size: usize,
) -> Vec<Vec<f32>> {
    assert!(n_mels > 0, "n_mels must be greater than zero");
    assert!(stride_size > 0, "stride_size must be greater than zero");
    let width = frames.len() / n_mels;
    let height = n_mels;

    if width <= stride_size && height <= stride_size {
        return vec![frames];
    }

    // Create a 2D ndarray from the image data
    let ndarray_image = Array2::from_shape_vec((height, width), frames).unwrap();

    // Create a vector to store the chunks
    let mut chunks = Vec::new();

    // Chunk the frames array into smaller strides
    for y in (0..height).step_by(stride_size) {
        for x in (0..width).step_by(stride_size) {
            let end_y = (y + stride_size).min(height);
            let end_x = (x + stride_size).min(width);

            // Create a 2D slice representing the chunk and flatten it into a Vec<f32>
            let chunk = ndarray_image
                .slice(s![y..end_y, x..end_x])
                .to_owned()
                .into_raw_vec_and_offset()
                .0;
            chunks.push(chunk);
        }
    }

    chunks
}

/// Quantize an interleaved spectrogram, returning u8 bytes suitable for
/// grayscale.
pub fn quantize(frame: &[f32]) -> (Vec<u8>, QuantizationRange) {
    if frame.is_empty() {
        return (
            Vec::new(),
            QuantizationRange {
                min: 0.0,
                max: 0.0,
            },
        );
    }

    let min = frame.iter().copied().fold(f32::INFINITY, f32::min);
    let max = frame.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = max - min;
    if !span.is_finite() || span == 0.0 {
        return (vec![0u8; frame.len()], QuantizationRange { min, max });
    }

    let mut result: Vec<u8> = Vec::with_capacity(frame.len());
    let scale = 255.0 / span;

    for &value in frame {
        let scaled_value = ((value - min) * scale).round().clamp(0.0, 255.0);
        result.push(scaled_value as u8);
    }

    (result, QuantizationRange { min, max })
}

/// Dequantize u8 bytes to original f32 values.
pub fn dequantize(data: &[u8], range: &QuantizationRange) -> Vec<f32> {
    let mut result = Vec::with_capacity(data.len());
    let scale = (range.max - range.min) / 255.0;

    for &value in data {
        let scaled_value = value as f32 * scale + range.min;
        result.push(scaled_value);
    }

    result
}

/// De-interleave from major row order back into an `Array2<f64>`
pub fn to_array2(frames: &[f32], n_mels: usize) -> Array2<f64> {
    Array2::from_shape_vec(
        (n_mels, frames.len() / n_mels),
        frames.iter().map(|v| *v as f64).collect::<Vec<_>>(),
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_handles_constant_and_empty_slices() {
        let (q_empty, r_empty) = quantize(&[]);
        assert!(q_empty.is_empty());
        assert_eq!(r_empty.min, 0.0);
        assert_eq!(r_empty.max, 0.0);

        let (q_const, r_const) = quantize(&[-10.0; 16]);
        assert_eq!(q_const, vec![0u8; 16]);
        assert_eq!(r_const.min, -10.0);
        assert_eq!(r_const.max, -10.0);
        assert_eq!(dequantize(&q_const, &r_const), vec![-10.0; 16]);
    }

    #[test]
    fn tga_round_trip_small_and_constant() {
        let data = vec![-1.5_f32; 80 * 4];
        let chunks = tga_8bit(&data, 80);
        assert_eq!(chunks.len(), 1);
        let parsed = parse_tga_8bit(&chunks[0]).unwrap();
        assert_eq!(parsed, data);
    }

    #[test]
    #[should_panic(expected = "width greater than TARGA max")]
    fn save_tga_8bit_rejects_width_wrapping_u16() {
        let data = vec![0.0_f32; (u16::MAX as usize) + 1];
        let _ = save_tga_8bit(&data, 1, "/tmp/should_not_be_created.tga");
    }
}
