//! Baseline and progressive JPEG decoder, baseline JPEG encoder, and
//! JFIF/EXIF metadata inspection.

use super::{Bitmap, ColorModel, ImageFormat, ImageInfo};

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// ITU-T T.81 Annex K.1 luminance quantization table (in zigzag order).
const LUMA_QUANT_ZZ: [i32; 64] = [
    16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40, 26, 24, 22, 22, 24, 49, 35, 37,
    29, 40, 58, 51, 61, 60, 57, 51, 56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56, 80, 109, 81,
    87, 95, 98, 103, 104, 103, 62, 77, 113, 121, 112, 100, 120, 92, 101, 103, 99,
];

/// ITU-T T.81 Annex K.1 chrominance quantization table (in zigzag order).
const CHROMA_QUANT_ZZ: [i32; 64] = [
    17, 18, 18, 24, 21, 24, 47, 26, 26, 47, 99, 66, 56, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

// ITU-T T.81 Annex K.3 standard Huffman tables.
const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_LUMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_CHROMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
const AC_LUMA_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
const AC_CHROMA_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

fn be16(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

/// Precomputed orthonormal 1D DCT basis `0.5 * alpha(u) * cos((2x + 1) * u * pi / 16)`.
fn dct_basis() -> &'static [[f64; 8]; 8] {
    static BASIS: std::sync::OnceLock<[[f64; 8]; 8]> = std::sync::OnceLock::new();
    BASIS.get_or_init(|| {
        let mut table = [[0.0f64; 8]; 8];
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        for (u, row) in table.iter_mut().enumerate() {
            let alpha = if u == 0 { inv_sqrt2 } else { 1.0 };
            for (x, cell) in row.iter_mut().enumerate() {
                let angle = (2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0;
                *cell = 0.5 * alpha * angle.cos();
            }
        }
        table
    })
}

/// Parse EXIF TIFF block (from APP1 `Exif\0\0` payload or WebP EXIF chunk)
/// for orientation and resolution metadata.
pub(crate) fn parse_exif_metadata(tiff: &[u8]) -> (Option<u32>, Option<f64>, Option<f64>) {
    let little = match tiff.get(0..2) {
        Some(b"II") => true,
        Some(b"MM") => false,
        _ => return (None, None, None),
    };
    let r16 = |at: usize| -> Option<u16> {
        let b: [u8; 2] = tiff.get(at..at + 2)?.try_into().ok()?;
        Some(if little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let r32 = |at: usize| -> Option<u32> {
        let b: [u8; 4] = tiff.get(at..at + 4)?.try_into().ok()?;
        Some(if little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    if r16(2) != Some(42) {
        return (None, None, None);
    }
    let Some(ifd) = r32(4).map(|v| v as usize) else {
        return (None, None, None);
    };
    let Some(count) = r16(ifd).map(|v| v as usize) else {
        return (None, None, None);
    };
    let mut orientation = None;
    let mut x_res = None;
    let mut y_res = None;
    let mut unit = 2u16; // inches by default in TIFF/EXIF
    for i in 0..count {
        let at = ifd + 2 + i * 12;
        let (Some(tag), Some(kind), Some(cnt)) = (r16(at), r16(at + 2), r32(at + 4)) else {
            break;
        };
        match tag {
            274 if kind == 3 && cnt >= 1 => {
                if let Some(val) = r16(at + 8).filter(|v| (1..=8).contains(v)) {
                    orientation = Some(u32::from(val));
                }
            }
            282 | 283 if kind == 5 && cnt >= 1 => {
                if let Some(offset) = r32(at + 8).map(|v| v as usize)
                    && let (Some(num), Some(den)) = (r32(offset), r32(offset + 4))
                    && den != 0
                    && num != 0
                {
                    let v = f64::from(num) / f64::from(den);
                    if tag == 282 {
                        x_res = Some(v);
                    } else {
                        y_res = Some(v);
                    }
                }
            }
            296 if kind == 3 && cnt >= 1 => {
                if let Some(val) = r16(at + 8) {
                    unit = val;
                }
            }
            _ => {}
        }
    }
    let scale = match unit {
        3 => Some(2.54),
        2 => Some(1.0),
        _ => None,
    };
    let dpi_x = scale.and_then(|s| x_res.map(|v| v * s));
    let dpi_y = scale.and_then(|s| y_res.map(|v| v * s));
    (orientation, dpi_x, dpi_y)
}

/// Inspect a JPEG header without decoding entropy data.
pub(crate) fn inspect(bytes: &[u8]) -> Option<ImageInfo> {
    if !bytes.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let mut at = 2usize;
    let mut dpi_x: Option<f64> = None;
    let mut dpi_y: Option<f64> = None;
    let mut orientation = 1u32;
    let mut sof: Option<(u32, u32, u32, u8)> = None;

    while at < bytes.len() {
        if bytes[at] != 0xff {
            return None;
        }
        while at < bytes.len() && bytes[at] == 0xff {
            at += 1;
        }
        if at >= bytes.len() {
            break;
        }
        let marker = bytes[at];
        at += 1;
        match marker {
            0x00 | 0x01 | 0xd0..=0xd7 | 0xd8 => continue,
            0xd9 | 0xda => break,
            _ => {}
        }
        let seg_len = be16(bytes, at)? as usize;
        if seg_len < 2 || at + seg_len > bytes.len() {
            return None;
        }
        let payload = &bytes[at + 2..at + seg_len];
        match marker {
            0xe0 if payload.starts_with(b"JFIF\0") && payload.len() >= 12 => {
                let units = payload[7];
                let x = be16(payload, 8).unwrap_or(0);
                let y = be16(payload, 10).unwrap_or(0);
                if x > 0 && y > 0 {
                    match units {
                        1 => {
                            dpi_x.get_or_insert(f64::from(x));
                            dpi_y.get_or_insert(f64::from(y));
                        }
                        2 => {
                            dpi_x.get_or_insert(f64::from(x) * 2.54);
                            dpi_y.get_or_insert(f64::from(y) * 2.54);
                        }
                        _ => {}
                    }
                }
            }
            0xe1 if payload.starts_with(b"Exif\0\0") => {
                let (orient, ex_x, ex_y) = parse_exif_metadata(&payload[6..]);
                if let Some(o) = orient {
                    orientation = o;
                }
                if let Some(x) = ex_x {
                    dpi_x = Some(x);
                }
                if let Some(y) = ex_y {
                    dpi_y = Some(y);
                }
            }
            0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf if payload.len() >= 6 => {
                let precision = u32::from(payload[0]);
                let height = u32::from(be16(payload, 1)?);
                let width = u32::from(be16(payload, 3)?);
                let comps = payload[5];
                if width == 0 || height == 0 || comps == 0 {
                    return None;
                }
                sof = Some((width, height, precision, comps));
            }
            _ => {}
        }
        at += seg_len;
    }

    let (width, height, depth, comps) = sof?;
    let color_model = match comps {
        1 => ColorModel::Gray,
        4 => ColorModel::Cmyk,
        _ => ColorModel::Rgb,
    };
    Some(ImageInfo {
        format: ImageFormat::Jpeg,
        width,
        height,
        depth,
        has_alpha: false,
        color_model,
        orientation,
        dpi_x,
        dpi_y,
        is_indexed: false,
    })
}

// --- Encoder ---

struct BitWriter {
    out: Vec<u8>,
    acc: u32,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, value: u16, count: u8) {
        self.acc = (self.acc << count) | u32::from(value & ((1u32 << count) - 1) as u16);
        self.bits += count;
        while self.bits >= 8 {
            self.bits -= 8;
            let byte = (self.acc >> self.bits) as u8;
            self.out.push(byte);
            if byte == 0xff {
                self.out.push(0x00);
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            let pad = 8 - self.bits;
            self.write_bits((1u16 << pad) - 1, pad);
        }
        self.out
    }
}

fn build_encode_table(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
    let mut table = [(0u16, 0u8); 256];
    let mut code = 0u16;
    let mut idx = 0usize;
    for (len_idx, &count) in bits.iter().enumerate() {
        let len = (len_idx + 1) as u8;
        for _ in 0..count {
            if let Some(&sym) = vals.get(idx) {
                table[sym as usize] = (code, len);
            }
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    table
}

fn scale_quant_table(base: &[i32; 64], quality: f64) -> [u8; 64] {
    let q = (quality.clamp(0.0, 1.0) * 100.0).round().clamp(1.0, 100.0) as i32;
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut out = [1u8; 64];
    for (dst, &src) in out.iter_mut().zip(base.iter()) {
        *dst = ((src * scale + 50) / 100).clamp(1, 255) as u8;
    }
    out
}

fn fdct_8x8(block: &[f64; 64]) -> [f64; 64] {
    let basis = dct_basis();
    let mut temp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += block[y * 8 + x] * basis[u][x];
            }
            temp[y * 8 + u] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += temp[y * 8 + u] * basis[v][y];
            }
            out[v * 8 + u] = sum;
        }
    }
    out
}

fn bit_category(value: i32) -> (u8, u16) {
    if value == 0 {
        return (0, 0);
    }
    let mag = value.unsigned_abs();
    let cat = (32 - mag.leading_zeros()) as u8;
    let bits = if value > 0 {
        value as u16
    } else {
        (value + (1 << cat) - 1) as u16
    };
    (cat, bits)
}

fn encode_block(
    writer: &mut BitWriter,
    samples: &[f64; 64],
    quant: &[u8; 64],
    dc_table: &[(u16, u8); 256],
    ac_table: &[(u16, u8); 256],
    prev_dc: &mut i32,
) {
    let dct = fdct_8x8(samples);
    let mut zz = [0i32; 64];
    for i in 0..64 {
        let q = f64::from(quant[i]);
        zz[i] = (dct[ZIGZAG[i]] / q).round() as i32;
    }
    zz[0] = zz[0].clamp(-1023, 1023);
    for c in &mut zz[1..] {
        *c = (*c).clamp(-1023, 1023);
    }

    let dc_diff = zz[0] - *prev_dc;
    *prev_dc = zz[0];
    let (dc_cat, dc_bits) = bit_category(dc_diff);
    let (code, len) = dc_table[dc_cat as usize];
    writer.write_bits(code, len);
    if dc_cat > 0 {
        writer.write_bits(dc_bits, dc_cat);
    }

    let mut last_nonzero = 0usize;
    for i in (1..64).rev() {
        if zz[i] != 0 {
            last_nonzero = i;
            break;
        }
    }
    let mut zero_run = 0u8;
    for &coeff in &zz[1..=last_nonzero] {
        if coeff == 0 {
            zero_run += 1;
        } else {
            while zero_run >= 16 {
                let (zrl_code, zrl_len) = ac_table[0xf0];
                writer.write_bits(zrl_code, zrl_len);
                zero_run -= 16;
            }
            let (cat, bits) = bit_category(coeff);
            let sym = ((zero_run << 4) | cat) as usize;
            let (ac_code, ac_len) = ac_table[sym];
            writer.write_bits(ac_code, ac_len);
            writer.write_bits(bits, cat);
            zero_run = 0;
        }
    }
    if last_nonzero < 63 {
        let (eob_code, eob_len) = ac_table[0x00];
        writer.write_bits(eob_code, eob_len);
    }
}

fn push_dht(out: &mut Vec<u8>, class_id: u8, bits: &[u8; 16], vals: &[u8]) {
    let seg_len = (2 + 1 + 16 + vals.len()) as u16;
    out.extend_from_slice(&[0xff, 0xc4]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.push(class_id);
    out.extend_from_slice(bits);
    out.extend_from_slice(vals);
}

/// Encode `bitmap` as a Baseline JFIF JPEG (4:4:4 YCbCr) with `quality` in `0.0..=1.0`.
pub(crate) fn encode(
    bitmap: &Bitmap,
    quality: f64,
    dpi_x: Option<f64>,
    dpi_y: Option<f64>,
) -> Option<Vec<u8>> {
    if bitmap.width == 0
        || bitmap.height == 0
        || bitmap.width > u32::from(u16::MAX)
        || bitmap.height > u32::from(u16::MAX)
    {
        return None;
    }
    let width = bitmap.width as usize;
    let height = bitmap.height as usize;
    let expected = width.checked_mul(height)?.checked_mul(4)?;
    if bitmap.pixels.len() < expected {
        return None;
    }

    let luma_q = scale_quant_table(&LUMA_QUANT_ZZ, quality);
    let chroma_q = scale_quant_table(&CHROMA_QUANT_ZZ, quality);
    let dc_luma = build_encode_table(&DC_LUMA_BITS, &DC_LUMA_VALS);
    let ac_luma = build_encode_table(&AC_LUMA_BITS, &AC_LUMA_VALS);
    let dc_chroma = build_encode_table(&DC_CHROMA_BITS, &DC_CHROMA_VALS);
    let ac_chroma = build_encode_table(&AC_CHROMA_BITS, &AC_CHROMA_VALS);

    let x_density = dpi_x
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(72u16, |v| v.round().clamp(1.0, 65535.0) as u16);
    let y_density = dpi_y
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(72u16, |v| v.round().clamp(1.0, 65535.0) as u16);

    let mut out = Vec::with_capacity(width * height + 1024);
    // SOI
    out.extend_from_slice(&[0xff, 0xd8]);
    // APP0 JFIF 1.01
    out.extend_from_slice(&[0xff, 0xe0, 0x00, 0x10]);
    out.extend_from_slice(b"JFIF\0");
    out.extend_from_slice(&[1, 1, 1]);
    out.extend_from_slice(&x_density.to_be_bytes());
    out.extend_from_slice(&y_density.to_be_bytes());
    out.extend_from_slice(&[0, 0]);

    // DQT (luma = 0, chroma = 1)
    for (id, table) in [(0u8, &luma_q), (1u8, &chroma_q)] {
        out.extend_from_slice(&[0xff, 0xdb, 0x00, 67, id]);
        out.extend_from_slice(table);
    }

    // SOF0 (Baseline DCT, 8-bit, 3 components, 1x1 sampling)
    out.extend_from_slice(&[0xff, 0xc0, 0x00, 17, 8]);
    out.extend_from_slice(&(bitmap.height as u16).to_be_bytes());
    out.extend_from_slice(&(bitmap.width as u16).to_be_bytes());
    out.push(3);
    out.extend_from_slice(&[1, 0x11, 0]);
    out.extend_from_slice(&[2, 0x11, 1]);
    out.extend_from_slice(&[3, 0x11, 1]);

    // DHT
    push_dht(&mut out, 0x00, &DC_LUMA_BITS, &DC_LUMA_VALS);
    push_dht(&mut out, 0x10, &AC_LUMA_BITS, &AC_LUMA_VALS);
    push_dht(&mut out, 0x01, &DC_CHROMA_BITS, &DC_CHROMA_VALS);
    push_dht(&mut out, 0x11, &AC_CHROMA_BITS, &AC_CHROMA_VALS);

    // SOS
    out.extend_from_slice(&[0xff, 0xda, 0x00, 12, 3]);
    out.extend_from_slice(&[1, 0x00, 2, 0x11, 3, 0x11]);
    out.extend_from_slice(&[0, 63, 0]);

    let mut writer = BitWriter::new();
    let mut prev_dc = [0i32; 3];
    let mut y_block = [0.0f64; 64];
    let mut cb_block = [0.0f64; 64];
    let mut cr_block = [0.0f64; 64];

    for by in (0..height).step_by(8) {
        for bx in (0..width).step_by(8) {
            for dy in 0..8 {
                let sy = (by + dy).min(height - 1);
                for dx in 0..8 {
                    let sx = (bx + dx).min(width - 1);
                    let off = (sy * width + sx) * 4;
                    let (r0, g0, b0, a) = (
                        bitmap.pixels[off],
                        bitmap.pixels[off + 1],
                        bitmap.pixels[off + 2],
                        bitmap.pixels[off + 3],
                    );
                    let flatten = |c: u8| -> f64 {
                        if a == 255 {
                            f64::from(c)
                        } else {
                            let inv = 255 - u32::from(a);
                            ((u32::from(c) * u32::from(a) + 255 * inv + 127) / 255) as f64
                        }
                    };
                    let (r, g, b) = (flatten(r0), flatten(g0), flatten(b0));
                    let i = dy * 8 + dx;
                    y_block[i] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                    cb_block[i] = -0.168736 * r - 0.331264 * g + 0.5 * b;
                    cr_block[i] = 0.5 * r - 0.418688 * g - 0.081312 * b;
                }
            }
            encode_block(
                &mut writer,
                &y_block,
                &luma_q,
                &dc_luma,
                &ac_luma,
                &mut prev_dc[0],
            );
            encode_block(
                &mut writer,
                &cb_block,
                &chroma_q,
                &dc_chroma,
                &ac_chroma,
                &mut prev_dc[1],
            );
            encode_block(
                &mut writer,
                &cr_block,
                &chroma_q,
                &dc_chroma,
                &ac_chroma,
                &mut prev_dc[2],
            );
        }
    }

    out.extend_from_slice(&writer.finish());
    // EOI
    out.extend_from_slice(&[0xff, 0xd9]);
    Some(out)
}

// --- Decoder ---

#[derive(Clone)]
struct HuffmanDecode {
    /// For each bit length `1..=16`: `(min_code, max_code, val_offset)`.
    levels: [(i32, i32, usize); 16],
    vals: Vec<u8>,
}

impl HuffmanDecode {
    fn from_dht(bits: &[u8; 16], vals: &[u8]) -> Option<Self> {
        let total: usize = bits.iter().map(|&b| b as usize).sum();
        if total > vals.len() {
            return None;
        }
        let mut levels = [(0i32, -1i32, 0usize); 16];
        let mut code = 0i32;
        let mut offset = 0usize;
        for (i, &count) in bits.iter().enumerate() {
            let count = count as usize;
            if count > 0 {
                levels[i] = (code, code + count as i32 - 1, offset);
                code += count as i32;
                offset += count;
            }
            code <<= 1;
        }
        Some(Self {
            levels,
            vals: vals[..total].to_vec(),
        })
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    at: usize,
    acc: u32,
    bits: u8,
    marker_hit: Option<u8>,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8], at: usize) -> Self {
        Self {
            bytes,
            at,
            acc: 0,
            bits: 0,
            marker_hit: None,
        }
    }

    fn next_byte(&mut self) -> Option<u8> {
        if self.marker_hit.is_some() {
            return Some(0);
        }
        if self.at >= self.bytes.len() {
            return None;
        }
        let b = self.bytes[self.at];
        self.at += 1;
        if b != 0xff {
            return Some(b);
        }
        while self.at < self.bytes.len() && self.bytes[self.at] == 0xff {
            self.at += 1;
        }
        if self.at >= self.bytes.len() {
            return None;
        }
        let next = self.bytes[self.at];
        self.at += 1;
        if next == 0x00 {
            return Some(0xff);
        }
        self.marker_hit = Some(next);
        Some(0)
    }

    fn read_bit(&mut self) -> Option<u32> {
        if self.bits == 0 {
            let b = self.next_byte()?;
            self.acc = u32::from(b);
            self.bits = 8;
        }
        self.bits -= 1;
        Some((self.acc >> self.bits) & 1)
    }

    fn read_bits(&mut self, count: u8) -> Option<u32> {
        let mut out = 0u32;
        for _ in 0..count {
            out = (out << 1) | self.read_bit()?;
        }
        Some(out)
    }

    fn decode_huffman(&mut self, table: &HuffmanDecode) -> Option<u8> {
        let mut code = 0i32;
        for &(min_code, max_code, offset) in &table.levels {
            code = (code << 1) | (self.read_bit()? as i32);
            if code <= max_code && code >= min_code {
                let idx = offset + (code - min_code) as usize;
                return table.vals.get(idx).copied();
            }
        }
        None
    }

    fn consume_restart(&mut self) -> Option<()> {
        self.acc = 0;
        self.bits = 0;
        if let Some(marker) = self.marker_hit.take() {
            return (0xd0..=0xd7).contains(&marker).then_some(());
        }
        while self.at < self.bytes.len() && self.bytes[self.at] != 0xff {
            self.at += 1;
        }
        while self.at < self.bytes.len() && self.bytes[self.at] == 0xff {
            self.at += 1;
        }
        let marker = *self.bytes.get(self.at)?;
        self.at += 1;
        (0xd0..=0xd7).contains(&marker).then_some(())
    }

    /// Position of the next marker after entropy-coded data finishes.
    fn finish_scan(&mut self) -> usize {
        if self.marker_hit.is_some() {
            // Rewind past the two marker bytes (`0xFF`, `marker`).
            return self.at.saturating_sub(2);
        }
        while self.at + 1 < self.bytes.len() {
            if self.bytes[self.at] == 0xff && self.bytes[self.at + 1] != 0x00 {
                if self.bytes[self.at + 1] == 0xff {
                    self.at += 1;
                    continue;
                }
                return self.at;
            }
            self.at += 1;
        }
        self.bytes.len()
    }
}

fn extend_sign(bits: u32, count: u8) -> i32 {
    if count == 0 {
        return 0;
    }
    let half = 1u32 << (count - 1);
    if bits < half {
        bits as i32 - ((1i32 << count) - 1)
    } else {
        bits as i32
    }
}

#[derive(Clone)]
struct Component {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qt_id: usize,
    blocks_w: usize,
    blocks_h: usize,
    coeffs: Vec<[i32; 64]>,
}

fn idct_8x8(zz_coeffs: &[i32; 64], quant: &[u16; 64]) -> [u8; 64] {
    let basis = dct_basis();
    let mut grid = [0.0f64; 64];
    for i in 0..64 {
        grid[ZIGZAG[i]] = f64::from(zz_coeffs[i]) * f64::from(quant[i]);
    }
    let mut temp = [0.0f64; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += grid[v * 8 + u] * basis[u][x];
            }
            temp[v * 8 + x] = sum;
        }
    }
    let mut out = [0u8; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += temp[v * 8 + x] * basis[v][y];
            }
            out[y * 8 + x] = (sum + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn decode_sequential_block(
    reader: &mut BitReader<'_>,
    dc_table: &HuffmanDecode,
    ac_table: &HuffmanDecode,
    prev_dc: &mut i32,
    coeffs: &mut [i32; 64],
) -> Option<()> {
    let dc_cat = reader.decode_huffman(dc_table)?;
    if dc_cat > 15 {
        return None;
    }
    let dc_diff = if dc_cat > 0 {
        extend_sign(reader.read_bits(dc_cat)?, dc_cat)
    } else {
        0
    };
    *prev_dc = prev_dc.wrapping_add(dc_diff);
    coeffs[0] = *prev_dc;

    let mut k = 1usize;
    while k < 64 {
        let sym = reader.decode_huffman(ac_table)?;
        let run = (sym >> 4) as usize;
        let cat = sym & 0x0f;
        if cat == 0 {
            if run == 15 {
                k += 16;
                continue;
            }
            break;
        }
        k += run;
        if k >= 64 {
            return None;
        }
        coeffs[k] = extend_sign(reader.read_bits(cat)?, cat);
        k += 1;
    }
    Some(())
}

fn decode_progressive_ac_first(
    reader: &mut BitReader<'_>,
    ac_table: &HuffmanDecode,
    ss: usize,
    se: usize,
    al: u8,
    eob_run: &mut usize,
    coeffs: &mut [i32; 64],
) -> Option<()> {
    if *eob_run > 0 {
        *eob_run -= 1;
        return Some(());
    }
    let mut k = ss;
    while k <= se {
        let sym = reader.decode_huffman(ac_table)?;
        let run = (sym >> 4) as usize;
        let cat = sym & 0x0f;
        if cat == 0 {
            if run == 15 {
                k += 16;
                continue;
            }
            let extra = if run > 0 {
                reader.read_bits(run as u8)? as usize
            } else {
                0
            };
            *eob_run = ((1usize << run) + extra) - 1;
            break;
        }
        k += run;
        if k > se {
            return None;
        }
        coeffs[k] = extend_sign(reader.read_bits(cat)?, cat) << al;
        k += 1;
    }
    Some(())
}

fn decode_progressive_ac_refine(
    reader: &mut BitReader<'_>,
    ac_table: &HuffmanDecode,
    ss: usize,
    se: usize,
    al: u8,
    eob_run: &mut usize,
    coeffs: &mut [i32; 64],
) -> Option<()> {
    let bit = 1i32 << al;
    let refine_nonzero = |reader: &mut BitReader<'_>, coeff: &mut i32| -> Option<()> {
        if reader.read_bit()? != 0 {
            if *coeff > 0 {
                *coeff += bit;
            } else {
                *coeff -= bit;
            }
        }
        Some(())
    };
    let mut k = ss;
    if *eob_run == 0 {
        while k <= se {
            let sym = reader.decode_huffman(ac_table)?;
            let mut run = (sym >> 4) as usize;
            let cat = sym & 0x0f;
            let new_val = if cat == 0 {
                if run != 15 {
                    let extra = if run > 0 {
                        reader.read_bits(run as u8)? as usize
                    } else {
                        0
                    };
                    *eob_run = (1usize << run) + extra;
                    break;
                }
                0
            } else if cat == 1 {
                if reader.read_bit()? != 0 { bit } else { -bit }
            } else {
                return None;
            };
            while k <= se {
                if coeffs[k] != 0 {
                    refine_nonzero(reader, &mut coeffs[k])?;
                } else if run == 0 {
                    if cat == 1 {
                        coeffs[k] = new_val;
                    }
                    k += 1;
                    break;
                } else {
                    run -= 1;
                }
                k += 1;
            }
        }
    }
    if *eob_run > 0 {
        while k <= se {
            if coeffs[k] != 0 {
                refine_nonzero(reader, &mut coeffs[k])?;
            }
            k += 1;
        }
        *eob_run -= 1;
    }
    Some(())
}

/// Decode a baseline (SOF0), extended sequential (SOF1), or progressive (SOF2) JPEG.
pub(crate) fn decode(bytes: &[u8]) -> Option<Bitmap> {
    if !bytes.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let mut quant_tables: [Option<[u16; 64]>; 4] = [None; 4];
    let mut dc_tables: [Option<HuffmanDecode>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<HuffmanDecode>; 4] = [None, None, None, None];
    let mut width = 0usize;
    let mut height = 0usize;
    let mut progressive = false;
    let mut components: Vec<Component> = Vec::new();
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    let mut mcu_w = 0usize;
    let mut mcu_h = 0usize;
    let mut restart_interval = 0usize;
    let mut adobe_transform: Option<u8> = None;
    let mut decoded_scan = false;

    let mut at = 2usize;
    while at < bytes.len() {
        if bytes[at] != 0xff {
            return None;
        }
        while at < bytes.len() && bytes[at] == 0xff {
            at += 1;
        }
        if at >= bytes.len() {
            break;
        }
        let marker = bytes[at];
        at += 1;
        match marker {
            0x00 | 0x01 | 0xd0..=0xd7 | 0xd8 => continue,
            0xd9 => break,
            _ => {}
        }
        let seg_len = be16(bytes, at)? as usize;
        if seg_len < 2 || at + seg_len > bytes.len() {
            return None;
        }
        let payload = &bytes[at + 2..at + seg_len];
        at += seg_len;

        match marker {
            // APP14 Adobe color transform
            0xee if payload.len() >= 12 && payload.starts_with(b"Adobe") => {
                adobe_transform = Some(payload[11]);
            }
            // DQT
            0xdb => {
                let mut pos = 0usize;
                while pos < payload.len() {
                    let info = payload[pos];
                    pos += 1;
                    let prec = info >> 4;
                    let id = (info & 0x0f) as usize;
                    if id >= 4 || prec > 1 {
                        return None;
                    }
                    let mut table = [0u16; 64];
                    if prec == 0 {
                        let slice = payload.get(pos..pos + 64)?;
                        for (dst, &v) in table.iter_mut().zip(slice.iter()) {
                            *dst = u16::from(v);
                        }
                        pos += 64;
                    } else {
                        let slice = payload.get(pos..pos + 128)?;
                        for (i, dst) in table.iter_mut().enumerate() {
                            *dst = u16::from_be_bytes([slice[i * 2], slice[i * 2 + 1]]);
                        }
                        pos += 128;
                    }
                    quant_tables[id] = Some(table);
                }
            }
            // DHT
            0xc4 => {
                let mut pos = 0usize;
                while pos < payload.len() {
                    let info = payload[pos];
                    pos += 1;
                    let class = info >> 4;
                    let id = (info & 0x0f) as usize;
                    if id >= 4 || class > 1 {
                        return None;
                    }
                    let bits: [u8; 16] = payload.get(pos..pos + 16)?.try_into().ok()?;
                    pos += 16;
                    let total: usize = bits.iter().map(|&b| b as usize).sum();
                    let vals = payload.get(pos..pos + total)?;
                    pos += total;
                    let table = HuffmanDecode::from_dht(&bits, vals)?;
                    if class == 0 {
                        dc_tables[id] = Some(table);
                    } else {
                        ac_tables[id] = Some(table);
                    }
                }
            }
            // DRI
            0xdd if payload.len() == 2 => {
                restart_interval = be16(payload, 0)? as usize;
            }
            // SOF0 / SOF1 / SOF2
            0xc0..=0xc2 => {
                if payload.len() < 6 || payload[0] != 8 {
                    return None;
                }
                progressive = marker == 0xc2;
                height = be16(payload, 1)? as usize;
                width = be16(payload, 3)? as usize;
                let n = payload[5] as usize;
                if width == 0 || height == 0 || !matches!(n, 1 | 3 | 4) || payload.len() < 6 + n * 3
                {
                    return None;
                }
                components.clear();
                max_h = 1;
                max_v = 1;
                for i in 0..n {
                    let id = payload[6 + i * 3];
                    let samp = payload[6 + i * 3 + 1];
                    let h = (samp >> 4) as usize;
                    let v = (samp & 0x0f) as usize;
                    let qt = payload[6 + i * 3 + 2] as usize;
                    if h == 0 || v == 0 || h > 4 || v > 4 || qt >= 4 {
                        return None;
                    }
                    max_h = max_h.max(h);
                    max_v = max_v.max(v);
                    components.push(Component {
                        id,
                        h_samp: h,
                        v_samp: v,
                        qt_id: qt,
                        blocks_w: 0,
                        blocks_h: 0,
                        coeffs: Vec::new(),
                    });
                }
                mcu_w = width.div_ceil(max_h * 8);
                mcu_h = height.div_ceil(max_v * 8);
                for comp in &mut components {
                    comp.blocks_w = mcu_w.checked_mul(comp.h_samp)?;
                    comp.blocks_h = mcu_h.checked_mul(comp.v_samp)?;
                    let total_blocks = comp.blocks_w.checked_mul(comp.blocks_h)?;
                    if total_blocks > 64 * 1024 * 1024 / 64 {
                        return None;
                    }
                    comp.coeffs = vec![[0i32; 64]; total_blocks];
                }
            }
            // Unsupported SOF types (arithmetic / lossless)
            0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => return None,
            // SOS
            0xda => {
                if components.is_empty() || payload.is_empty() {
                    return None;
                }
                let ns = payload[0] as usize;
                if ns == 0 || payload.len() < 1 + ns * 2 + 3 {
                    return None;
                }
                let mut scan_comps = Vec::with_capacity(ns);
                for i in 0..ns {
                    let cid = payload[1 + i * 2];
                    let td_ta = payload[1 + i * 2 + 1];
                    let comp_idx = components.iter().position(|c| c.id == cid)?;
                    let dc_id = (td_ta >> 4) as usize;
                    let ac_id = (td_ta & 0x0f) as usize;
                    if dc_id >= 4 || ac_id >= 4 {
                        return None;
                    }
                    scan_comps.push((comp_idx, dc_id, ac_id));
                }
                let ss = payload[1 + ns * 2] as usize;
                let se = payload[1 + ns * 2 + 1] as usize;
                let ah_al = payload[1 + ns * 2 + 2];
                let ah = ah_al >> 4;
                let al = ah_al & 0x0f;
                if ss > se || se >= 64 {
                    return None;
                }

                let mut reader = BitReader::new(bytes, at);
                let mut prev_dc = vec![0i32; components.len()];
                let mut eob_run = 0usize;
                let mut mcus_since_restart = 0usize;

                if !progressive {
                    let total_mcus = if ns == 1 {
                        let c = &components[scan_comps[0].0];
                        c.blocks_w * c.blocks_h
                    } else {
                        mcu_w * mcu_h
                    };
                    if ns == 1 {
                        let (ci, dc_id, ac_id) = scan_comps[0];
                        let dc_t = dc_tables[dc_id].as_ref()?;
                        let ac_t = ac_tables[ac_id].as_ref()?;
                        let bw = components[ci].blocks_w;
                        let bh = components[ci].blocks_h;
                        let used_w = width
                            .checked_mul(components[ci].h_samp)?
                            .div_ceil(max_h * 8);
                        let used_h = height
                            .checked_mul(components[ci].v_samp)?
                            .div_ceil(max_v * 8);
                        for by in 0..used_h.min(bh) {
                            for bx in 0..used_w.min(bw) {
                                if restart_interval > 0 && mcus_since_restart == restart_interval {
                                    reader.consume_restart()?;
                                    prev_dc.fill(0);
                                    mcus_since_restart = 0;
                                }
                                decode_sequential_block(
                                    &mut reader,
                                    dc_t,
                                    ac_t,
                                    &mut prev_dc[ci],
                                    &mut components[ci].coeffs[by * bw + bx],
                                )?;
                                mcus_since_restart += 1;
                            }
                        }
                    } else {
                        for mcu_idx in 0..total_mcus {
                            if restart_interval > 0 && mcus_since_restart == restart_interval {
                                reader.consume_restart()?;
                                prev_dc.fill(0);
                                mcus_since_restart = 0;
                            }
                            let mx = mcu_idx % mcu_w;
                            let my = mcu_idx / mcu_w;
                            for &(ci, dc_id, ac_id) in &scan_comps {
                                let dc_t = dc_tables[dc_id].as_ref()?;
                                let ac_t = ac_tables[ac_id].as_ref()?;
                                let comp = &mut components[ci];
                                for vy in 0..comp.v_samp {
                                    for hx in 0..comp.h_samp {
                                        let bx = mx * comp.h_samp + hx;
                                        let by = my * comp.v_samp + vy;
                                        let idx = by * comp.blocks_w + bx;
                                        decode_sequential_block(
                                            &mut reader,
                                            dc_t,
                                            ac_t,
                                            &mut prev_dc[ci],
                                            &mut comp.coeffs[idx],
                                        )?;
                                    }
                                }
                            }
                            mcus_since_restart += 1;
                        }
                    }
                } else if ss == 0 && se == 0 {
                    // Progressive DC scan (interleaved or non-interleaved).
                    if ns == 1 {
                        let (ci, dc_id, _) = scan_comps[0];
                        let bw = components[ci].blocks_w;
                        let used_w = width
                            .checked_mul(components[ci].h_samp)?
                            .div_ceil(max_h * 8);
                        let used_h = height
                            .checked_mul(components[ci].v_samp)?
                            .div_ceil(max_v * 8);
                        for by in 0..used_h.min(components[ci].blocks_h) {
                            for bx in 0..used_w.min(bw) {
                                if restart_interval > 0 && mcus_since_restart == restart_interval {
                                    reader.consume_restart()?;
                                    prev_dc.fill(0);
                                    mcus_since_restart = 0;
                                }
                                let coeff = &mut components[ci].coeffs[by * bw + bx][0];
                                if ah == 0 {
                                    let dc_t = dc_tables[dc_id].as_ref()?;
                                    let cat = reader.decode_huffman(dc_t)?;
                                    let diff = if cat > 0 {
                                        extend_sign(reader.read_bits(cat)?, cat)
                                    } else {
                                        0
                                    };
                                    prev_dc[ci] = prev_dc[ci].wrapping_add(diff);
                                    *coeff = prev_dc[ci] << al;
                                } else if reader.read_bit()? != 0 {
                                    *coeff |= 1i32 << al;
                                }
                                mcus_since_restart += 1;
                            }
                        }
                    } else {
                        for my in 0..mcu_h {
                            for mx in 0..mcu_w {
                                if restart_interval > 0 && mcus_since_restart == restart_interval {
                                    reader.consume_restart()?;
                                    prev_dc.fill(0);
                                    mcus_since_restart = 0;
                                }
                                for &(ci, dc_id, _) in &scan_comps {
                                    let comp = &mut components[ci];
                                    for vy in 0..comp.v_samp {
                                        for hx in 0..comp.h_samp {
                                            let idx = (my * comp.v_samp + vy) * comp.blocks_w
                                                + (mx * comp.h_samp + hx);
                                            let coeff = &mut comp.coeffs[idx][0];
                                            if ah == 0 {
                                                let dc_t = dc_tables[dc_id].as_ref()?;
                                                let cat = reader.decode_huffman(dc_t)?;
                                                let diff = if cat > 0 {
                                                    extend_sign(reader.read_bits(cat)?, cat)
                                                } else {
                                                    0
                                                };
                                                prev_dc[ci] = prev_dc[ci].wrapping_add(diff);
                                                *coeff = prev_dc[ci] << al;
                                            } else if reader.read_bit()? != 0 {
                                                *coeff |= 1i32 << al;
                                            }
                                        }
                                    }
                                }
                                mcus_since_restart += 1;
                            }
                        }
                    }
                } else {
                    // Progressive AC scan: always a single component per T.81.
                    if ns != 1 {
                        return None;
                    }
                    let (ci, _, ac_id) = scan_comps[0];
                    let ac_t = ac_tables[ac_id].as_ref()?;
                    let bw = components[ci].blocks_w;
                    let used_w = width
                        .checked_mul(components[ci].h_samp)?
                        .div_ceil(max_h * 8);
                    let used_h = height
                        .checked_mul(components[ci].v_samp)?
                        .div_ceil(max_v * 8);
                    for by in 0..used_h.min(components[ci].blocks_h) {
                        for bx in 0..used_w.min(bw) {
                            if restart_interval > 0 && mcus_since_restart == restart_interval {
                                reader.consume_restart()?;
                                eob_run = 0;
                                mcus_since_restart = 0;
                            }
                            let block = &mut components[ci].coeffs[by * bw + bx];
                            if ah == 0 {
                                decode_progressive_ac_first(
                                    &mut reader,
                                    ac_t,
                                    ss,
                                    se,
                                    al,
                                    &mut eob_run,
                                    block,
                                )?;
                            } else {
                                decode_progressive_ac_refine(
                                    &mut reader,
                                    ac_t,
                                    ss,
                                    se,
                                    al,
                                    &mut eob_run,
                                    block,
                                )?;
                            }
                            mcus_since_restart += 1;
                        }
                    }
                }
                decoded_scan = true;
                at = reader.finish_scan();
            }
            _ => {}
        }
    }

    if !decoded_scan || components.is_empty() || width == 0 || height == 0 {
        return None;
    }

    // Reconstruct spatial planes per component.
    let mut planes: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(components.len());
    for comp in &components {
        let qt = quant_tables[comp.qt_id].as_ref()?;
        let pw = comp.blocks_w * 8;
        let ph = comp.blocks_h * 8;
        let mut plane = vec![0u8; pw * ph];
        for by in 0..comp.blocks_h {
            for bx in 0..comp.blocks_w {
                let block = idct_8x8(&comp.coeffs[by * comp.blocks_w + bx], qt);
                for dy in 0..8 {
                    let row = (by * 8 + dy) * pw + bx * 8;
                    plane[row..row + 8].copy_from_slice(&block[dy * 8..dy * 8 + 8]);
                }
            }
        }
        planes.push((pw, ph, plane));
    }

    let sample = |ci: usize, x: usize, y: usize| -> u8 {
        let comp = &components[ci];
        let (pw, ph, ref plane) = planes[ci];
        let sx = (x * comp.h_samp / max_h).min(pw - 1);
        let sy = (y * comp.v_samp / max_v).min(ph - 1);
        plane[sy * pw + sx]
    };

    let direct_rgb = components.len() == 3
        && (adobe_transform == Some(0)
            || (components[0].id == b'R' && components[1].id == b'G' && components[2].id == b'B'));

    let mut out = Bitmap::new(width as u32, height as u32);
    for y in 0..height {
        for x in 0..width {
            let dst = (y * width + x) * 4;
            let [r, g, b] = match components.len() {
                1 => {
                    let v = sample(0, x, y);
                    [v, v, v]
                }
                3 if direct_rgb => [sample(0, x, y), sample(1, x, y), sample(2, x, y)],
                3 => {
                    let yv = f64::from(sample(0, x, y));
                    let cb = f64::from(sample(1, x, y)) - 128.0;
                    let cr = f64::from(sample(2, x, y)) - 128.0;
                    [
                        (yv + 1.402 * cr).round().clamp(0.0, 255.0) as u8,
                        (yv - 0.344136 * cb - 0.714136 * cr)
                            .round()
                            .clamp(0.0, 255.0) as u8,
                        (yv + 1.772 * cb).round().clamp(0.0, 255.0) as u8,
                    ]
                }
                4 => {
                    // Adobe CMYK or YCCK: stored inverted in Adobe JPEGs.
                    let (c, m, y_c, k) = if adobe_transform == Some(2) {
                        let yv = f64::from(sample(0, x, y));
                        let cb = f64::from(sample(1, x, y)) - 128.0;
                        let cr = f64::from(sample(2, x, y)) - 128.0;
                        let c = (yv + 1.402 * cr).round().clamp(0.0, 255.0);
                        let m = (yv - 0.344136 * cb - 0.714136 * cr)
                            .round()
                            .clamp(0.0, 255.0);
                        let y_c = (yv + 1.772 * cb).round().clamp(0.0, 255.0);
                        (c, m, y_c, f64::from(sample(3, x, y)))
                    } else {
                        (
                            f64::from(sample(0, x, y)),
                            f64::from(sample(1, x, y)),
                            f64::from(sample(2, x, y)),
                            f64::from(sample(3, x, y)),
                        )
                    };
                    [
                        (c * k / 255.0).round().clamp(0.0, 255.0) as u8,
                        (m * k / 255.0).round().clamp(0.0, 255.0) as u8,
                        (y_c * k / 255.0).round().clamp(0.0, 255.0) as u8,
                    ]
                }
                _ => return None,
            };
            out.pixels[dst..dst + 4].copy_from_slice(&[r, g, b, 255]);
        }
    }
    Some(out)
}
