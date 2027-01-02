//! GIF87a/89a decoder (multi-frame, LZW, transparency, interlacing) and
//! GIF89a encoder.

use std::collections::HashMap;

use super::{Bitmap, ColorModel, ImageFormat, ImageInfo};

fn le16(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

struct GifFrameDesc<'a> {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
    interlaced: bool,
    local_palette: Option<&'a [u8]>,
    min_code_size: u8,
    lzw_data: Vec<u8>,
    transparent_index: Option<u8>,
    disposal: u8,
}

struct ParsedGif<'a> {
    width: u32,
    height: u32,
    global_palette: Option<&'a [u8]>,
    frames: Vec<GifFrameDesc<'a>>,
}

fn parse(bytes: &[u8]) -> Option<ParsedGif<'_>> {
    if !(bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) || bytes.len() < 13 {
        return None;
    }
    let width = u32::from(le16(bytes, 6)?);
    let height = u32::from(le16(bytes, 8)?);
    if width == 0 || height == 0 {
        return None;
    }
    let packed = bytes[10];
    let mut at = 13usize;
    let global_palette = if packed & 0x80 != 0 {
        let len = 3usize * (1usize << ((packed & 0x07) + 1));
        let pal = bytes.get(at..at + len)?;
        at += len;
        Some(pal)
    } else {
        None
    };

    let mut frames = Vec::new();
    let mut gce_transparent: Option<u8> = None;
    let mut gce_disposal: u8 = 0;

    while at < bytes.len() {
        let intro = bytes[at];
        at += 1;
        match intro {
            0x3b => break,
            0x21 => {
                let label = *bytes.get(at)?;
                at += 1;
                if label == 0xf9 {
                    let size = *bytes.get(at)? as usize;
                    at += 1;
                    if size >= 4 {
                        let data = bytes.get(at..at + size)?;
                        let flags = data[0];
                        gce_disposal = (flags >> 2) & 0x07;
                        gce_transparent = if flags & 0x01 != 0 {
                            Some(data[3])
                        } else {
                            None
                        };
                    }
                    at = at.checked_add(size)?;
                    // Skip any remaining sub-blocks.
                    while at < bytes.len() {
                        let sub = bytes[at] as usize;
                        at += 1;
                        if sub == 0 {
                            break;
                        }
                        at = at.checked_add(sub)?;
                    }
                } else {
                    while at < bytes.len() {
                        let sub = bytes[at] as usize;
                        at += 1;
                        if sub == 0 {
                            break;
                        }
                        at = at.checked_add(sub)?;
                    }
                }
            }
            0x2c => {
                if at + 9 > bytes.len() {
                    return None;
                }
                let left = le16(bytes, at)? as usize;
                let top = le16(bytes, at + 2)? as usize;
                let fw = le16(bytes, at + 4)? as usize;
                let fh = le16(bytes, at + 6)? as usize;
                let fpacked = bytes[at + 8];
                at += 9;
                let local_palette = if fpacked & 0x80 != 0 {
                    let len = 3usize * (1usize << ((fpacked & 0x07) + 1));
                    let pal = bytes.get(at..at + len)?;
                    at += len;
                    Some(pal)
                } else {
                    None
                };
                let min_code_size = *bytes.get(at)?;
                at += 1;
                if !(2..=8).contains(&min_code_size) {
                    return None;
                }
                let mut lzw_data = Vec::new();
                while at < bytes.len() {
                    let sub = bytes[at] as usize;
                    at += 1;
                    if sub == 0 {
                        break;
                    }
                    lzw_data.extend_from_slice(bytes.get(at..at + sub)?);
                    at += sub;
                }
                frames.push(GifFrameDesc {
                    left,
                    top,
                    width: fw,
                    height: fh,
                    interlaced: (fpacked & 0x40) != 0,
                    local_palette,
                    min_code_size,
                    lzw_data,
                    transparent_index: gce_transparent.take(),
                    disposal: std::mem::take(&mut gce_disposal),
                });
            }
            // Skip stray padding bytes before trailer.
            0x00 => continue,
            _ => break,
        }
    }

    if frames.is_empty() {
        return None;
    }
    Some(ParsedGif {
        width,
        height,
        global_palette,
        frames,
    })
}

pub(crate) fn frame_count(bytes: &[u8]) -> usize {
    parse(bytes).map_or(0, |gif| gif.frames.len())
}

pub(crate) fn inspect(bytes: &[u8], index: usize) -> Option<ImageInfo> {
    let gif = parse(bytes)?;
    let frame = gif.frames.get(index)?;
    Some(ImageInfo {
        format: ImageFormat::Gif,
        width: gif.width,
        height: gif.height,
        depth: 8,
        has_alpha: frame.transparent_index.is_some(),
        color_model: ColorModel::Rgb,
        orientation: 1,
        dpi_x: None,
        dpi_y: None,
        is_indexed: true,
    })
}

fn lzw_decode(data: &[u8], min_code_size: u8, expected: usize) -> Option<Vec<u8>> {
    let clear_code = 1u16 << min_code_size;
    let eoi_code = clear_code + 1;

    let mut code_size = min_code_size + 1;
    let mut next_code = eoi_code + 1;
    let mut prefix = [0u16; 4096];
    let mut suffix = [0u8; 4096];
    for i in 0..clear_code {
        suffix[i as usize] = i as u8;
    }

    let mut out = Vec::with_capacity(expected);
    let mut stack = Vec::with_capacity(4096);
    let mut bit_buf = 0u32;
    let mut bit_count = 0u8;
    let mut byte_idx = 0usize;
    let mut prev_code: Option<u16> = None;
    let mut first_char = 0u8;

    loop {
        while bit_count < code_size {
            let Some(&b) = data.get(byte_idx) else {
                return Some(out);
            };
            byte_idx += 1;
            bit_buf |= u32::from(b) << bit_count;
            bit_count += 8;
        }
        let code = (bit_buf & ((1u32 << code_size) - 1)) as u16;
        bit_buf >>= code_size;
        bit_count -= code_size;

        if code == clear_code {
            code_size = min_code_size + 1;
            next_code = eoi_code + 1;
            prev_code = None;
            continue;
        }
        if code == eoi_code {
            break;
        }

        let in_code = code;
        stack.clear();
        let mut cur = if code < next_code {
            code
        } else if code == next_code {
            let prev = prev_code?;
            stack.push(first_char);
            prev
        } else {
            return None;
        };

        let mut guard = 0usize;
        while cur >= clear_code {
            stack.push(suffix[cur as usize]);
            cur = prefix[cur as usize];
            guard += 1;
            if guard > 4096 {
                return None;
            }
        }
        first_char = suffix[cur as usize];
        stack.push(first_char);

        while let Some(b) = stack.pop() {
            if out.len() < expected {
                out.push(b);
            }
        }

        if let Some(prev) = prev_code
            && next_code < 4096
        {
            prefix[next_code as usize] = prev;
            suffix[next_code as usize] = first_char;
            next_code += 1;
            if next_code == (1u16 << code_size) && code_size < 12 {
                code_size += 1;
            }
        }
        prev_code = Some(in_code);
    }

    Some(out)
}

pub(crate) fn decode(bytes: &[u8], target_index: usize) -> Option<Bitmap> {
    let gif = parse(bytes)?;
    if target_index >= gif.frames.len() {
        return None;
    }
    let canvas_w = gif.width as usize;
    let canvas_h = gif.height as usize;
    let mut canvas = vec![0u8; canvas_w.checked_mul(canvas_h)?.checked_mul(4)?];
    let mut saved: Option<Vec<u8>> = None;

    for (idx, frame) in gif.frames.iter().enumerate() {
        if frame.disposal == 3 {
            saved = Some(canvas.clone());
        }
        let palette = frame.local_palette.or(gif.global_palette)?;
        let expected = frame.width.checked_mul(frame.height)?;
        let indices = lzw_decode(&frame.lzw_data, frame.min_code_size, expected)?;

        let row_map = |y: usize| -> usize {
            if !frame.interlaced {
                return y;
            }
            const STARTS: [usize; 4] = [0, 4, 2, 1];
            const STEPS: [usize; 4] = [8, 8, 4, 2];
            let mut rem = y;
            for (&start, &step) in STARTS.iter().zip(STEPS.iter()) {
                if start >= frame.height {
                    continue;
                }
                let rows = (frame.height - start).div_ceil(step);
                if rem < rows {
                    return start + rem * step;
                }
                rem -= rows;
            }
            y
        };

        for fy in 0..frame.height {
            let dy = frame.top + row_map(fy);
            if dy >= canvas_h {
                continue;
            }
            for fx in 0..frame.width {
                let dx = frame.left + fx;
                if dx >= canvas_w {
                    continue;
                }
                let Some(&ci) = indices.get(fy * frame.width + fx) else {
                    continue;
                };
                if frame.transparent_index == Some(ci) {
                    continue;
                }
                let off = ci as usize * 3;
                if off + 3 > palette.len() {
                    continue;
                }
                let dst = (dy * canvas_w + dx) * 4;
                canvas[dst] = palette[off];
                canvas[dst + 1] = palette[off + 1];
                canvas[dst + 2] = palette[off + 2];
                canvas[dst + 3] = 0xff;
            }
        }

        if idx == target_index {
            return Some(Bitmap {
                width: gif.width,
                height: gif.height,
                pixels: canvas,
            });
        }

        match frame.disposal {
            2 => {
                for fy in 0..frame.height {
                    let dy = frame.top + fy;
                    if dy >= canvas_h {
                        continue;
                    }
                    for fx in 0..frame.width {
                        let dx = frame.left + fx;
                        if dx >= canvas_w {
                            continue;
                        }
                        let dst = (dy * canvas_w + dx) * 4;
                        canvas[dst..dst + 4].copy_from_slice(&[0, 0, 0, 0]);
                    }
                }
            }
            3 => {
                if let Some(prev) = saved.take() {
                    canvas = prev;
                }
            }
            _ => {}
        }
    }
    None
}

// --- Encoder ---

/// Quantize a frame into at most 256 palette entries (reserving the last index
/// for transparency if any pixel has alpha < 128).
fn quantize_frame(bitmap: &Bitmap) -> (Vec<[u8; 3]>, Vec<u8>, Option<u8>) {
    let pixel_count = bitmap.width as usize * bitmap.height as usize;
    let has_trans = bitmap.pixels[..pixel_count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .any(|p| p[3] < 128);
    let max_colors = if has_trans { 255usize } else { 256usize };

    let mut exact_map: HashMap<[u8; 3], u8> = HashMap::new();
    let mut exact_palette: Vec<[u8; 3]> = Vec::new();
    let mut overflowed = false;
    for p in bitmap.pixels[..pixel_count * 4].as_chunks::<4>().0 {
        if p[3] < 128 {
            continue;
        }
        let rgb = [p[0], p[1], p[2]];
        if let std::collections::hash_map::Entry::Vacant(e) = exact_map.entry(rgb) {
            if exact_palette.len() >= max_colors {
                overflowed = true;
                break;
            }
            let idx = exact_palette.len() as u8;
            e.insert(idx);
            exact_palette.push(rgb);
        }
    }

    if !overflowed {
        let trans_idx = if has_trans {
            let idx = exact_palette.len() as u8;
            exact_palette.push([0, 0, 0]);
            Some(idx)
        } else {
            None
        };
        if exact_palette.is_empty() {
            exact_palette.push([0, 0, 0]);
        }
        let mut indices = Vec::with_capacity(pixel_count);
        for p in bitmap.pixels[..pixel_count * 4].as_chunks::<4>().0 {
            if let Some(t) = trans_idx
                && p[3] < 128
            {
                indices.push(t);
            } else {
                indices.push(exact_map[&[p[0], p[1], p[2]]]);
            }
        }
        return (exact_palette, indices, trans_idx);
    }

    // Standard 6x6x6 RGB cube (216 colors) + 32 grayscale ramp = 248 colors.
    let mut palette = Vec::with_capacity(256);
    for r in 0..6u8 {
        for g in 0..6u8 {
            for b in 0..6u8 {
                palette.push([r * 51, g * 51, b * 51]);
            }
        }
    }
    for i in 0..32u8 {
        let v = (u16::from(i) * 255 / 31) as u8;
        palette.push([v, v, v]);
    }
    let trans_idx = if has_trans {
        let idx = palette.len() as u8;
        palette.push([0, 0, 0]);
        Some(idx)
    } else {
        None
    };

    let mut indices = Vec::with_capacity(pixel_count);
    for p in bitmap.pixels[..pixel_count * 4].as_chunks::<4>().0 {
        if let Some(t) = trans_idx
            && p[3] < 128
        {
            indices.push(t);
            continue;
        }
        let ri = ((u16::from(p[0]) * 5 + 127) / 255) as usize;
        let gi = ((u16::from(p[1]) * 5 + 127) / 255) as usize;
        let bi = ((u16::from(p[2]) * 5 + 127) / 255) as usize;
        let mut best = (ri * 36 + gi * 6 + bi) as u8;
        let cube = palette[best as usize];
        let mut best_dist = color_dist(p, &cube);
        // Check grayscale ramp for neutral pixels.
        let gray_idx = ((u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2])) * 31 + 382) / 765;
        let gi_pal = 216 + gray_idx.min(31) as usize;
        let gd = color_dist(p, &palette[gi_pal]);
        if gd < best_dist {
            best_dist = gd;
            best = gi_pal as u8;
        }
        let _ = best_dist;
        indices.push(best);
    }
    (palette, indices, trans_idx)
}

fn color_dist(a: &[u8; 4], b: &[u8; 3]) -> i32 {
    let dr = i32::from(a[0]) - i32::from(b[0]);
    let dg = i32::from(a[1]) - i32::from(b[1]);
    let db = i32::from(a[2]) - i32::from(b[2]);
    dr * dr + dg * dg + db * db
}

fn lzw_encode(indices: &[u8], min_code_size: u8) -> Vec<u8> {
    let clear_code = 1u16 << min_code_size;
    let eoi_code = clear_code + 1;

    let mut raw = Vec::new();
    let mut bit_buf = 0u32;
    let mut bit_count = 0u8;
    let emit =
        |code: u16, code_size: u8, bit_buf: &mut u32, bit_count: &mut u8, out: &mut Vec<u8>| {
            *bit_buf |= u32::from(code) << *bit_count;
            *bit_count += code_size;
            while *bit_count >= 8 {
                out.push((*bit_buf & 0xff) as u8);
                *bit_buf >>= 8;
                *bit_count -= 8;
            }
        };

    let mut code_size = min_code_size + 1;
    let mut next_code = eoi_code + 1;
    let mut table: HashMap<(u16, u8), u16> = HashMap::new();

    emit(
        clear_code,
        code_size,
        &mut bit_buf,
        &mut bit_count,
        &mut raw,
    );
    if let Some((&first, rest)) = indices.split_first() {
        let mut prefix = u16::from(first);
        for &byte in rest {
            if let Some(&existing) = table.get(&(prefix, byte)) {
                prefix = existing;
            } else {
                emit(prefix, code_size, &mut bit_buf, &mut bit_count, &mut raw);
                if next_code < 4096 {
                    table.insert((prefix, byte), next_code);
                    if next_code == (1u16 << code_size) && code_size < 12 {
                        code_size += 1;
                    }
                    next_code += 1;
                } else {
                    emit(
                        clear_code,
                        code_size,
                        &mut bit_buf,
                        &mut bit_count,
                        &mut raw,
                    );
                    table.clear();
                    code_size = min_code_size + 1;
                    next_code = eoi_code + 1;
                }
                prefix = u16::from(byte);
            }
        }
        emit(prefix, code_size, &mut bit_buf, &mut bit_count, &mut raw);
    }
    emit(eoi_code, code_size, &mut bit_buf, &mut bit_count, &mut raw);
    if bit_count > 0 {
        raw.push((bit_buf & 0xff) as u8);
    }
    raw
}

pub(crate) fn encode(frames: &[Bitmap]) -> Option<Vec<u8>> {
    let first = frames.first()?;
    if first.width == 0
        || first.height == 0
        || first.width > u32::from(u16::MAX)
        || first.height > u32::from(u16::MAX)
    {
        return None;
    }
    for frame in frames {
        let needed = (frame.width as usize)
            .checked_mul(frame.height as usize)?
            .checked_mul(4)?;
        if frame.width == 0 || frame.height == 0 || frame.pixels.len() < needed {
            return None;
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GIF89a");
    out.extend_from_slice(&(first.width as u16).to_le_bytes());
    out.extend_from_slice(&(first.height as u16).to_le_bytes());
    // Color resolution = 7 (8 bits), no global color table (each frame carries a local one).
    out.extend_from_slice(&[0x70, 0x00, 0x00]);

    if frames.len() > 1 {
        // NETSCAPE2.0 infinite loop extension.
        out.extend_from_slice(&[
            0x21, 0xff, 0x0b, b'N', b'E', b'T', b'S', b'C', b'A', b'P', b'E', b'2', b'.', b'0',
            0x03, 0x01, 0x00, 0x00, 0x00,
        ]);
    }

    for frame in frames {
        let (palette, indices, trans_idx) = quantize_frame(frame);
        let mut table_bits = 1u8;
        while (1usize << table_bits) < palette.len().max(2) {
            table_bits += 1;
        }
        let table_size = 1usize << table_bits;

        if trans_idx.is_some() || frames.len() > 1 {
            let flags = if trans_idx.is_some() { 0x09u8 } else { 0x04u8 };
            out.extend_from_slice(&[0x21, 0xf9, 0x04, flags, 10, 0, trans_idx.unwrap_or(0), 0x00]);
        }

        // Image Descriptor
        out.push(0x2c);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(frame.width as u16).to_le_bytes());
        out.extend_from_slice(&(frame.height as u16).to_le_bytes());
        out.push(0x80 | (table_bits - 1));

        for i in 0..table_size {
            let rgb = palette.get(i).copied().unwrap_or([0, 0, 0]);
            out.extend_from_slice(&rgb);
        }

        let min_code_size = table_bits.max(2);
        out.push(min_code_size);
        let compressed = lzw_encode(&indices, min_code_size);
        for chunk in compressed.chunks(255) {
            out.push(chunk.len() as u8);
            out.extend_from_slice(chunk);
        }
        out.push(0x00);
    }

    out.push(0x3b);
    Some(out)
}
