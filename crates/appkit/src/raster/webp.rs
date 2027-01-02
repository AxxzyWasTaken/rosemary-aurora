//! WebP container inspection (VP8, VP8L, VP8X, EXIF) and RFC 9649 lossless
//! (VP8L) encoder and decoder.

use super::{Bitmap, ColorModel, ImageFormat, ImageInfo};

fn le16(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

fn le32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn le24(bytes: &[u8], at: usize) -> Option<u32> {
    let b = bytes.get(at..at + 3)?;
    Some(u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16))
}

struct WebPChunks<'a> {
    width: u32,
    height: u32,
    has_alpha: bool,
    vp8l: Option<&'a [u8]>,
    anmf_count: usize,
    orientation: u32,
    dpi_x: Option<f64>,
    dpi_y: Option<f64>,
}

fn parse_chunks(bytes: &[u8]) -> Option<WebPChunks<'_>> {
    if bytes.len() < 12 || !bytes.starts_with(b"RIFF") || &bytes[8..12] != b"WEBP" {
        return None;
    }
    let riff_end = (le32(bytes, 4)? as usize).checked_add(8)?.min(bytes.len());
    let mut at = 12usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut has_alpha = false;
    let mut vp8l: Option<&[u8]> = None;
    let mut anmf_count = 0usize;
    let mut orientation = 1u32;
    let mut dpi_x = None;
    let mut dpi_y = None;

    while at + 8 <= riff_end {
        let kind = &bytes[at..at + 4];
        let size = le32(bytes, at + 4)? as usize;
        let payload = bytes.get(at + 8..at + 8 + size)?;
        match kind {
            b"VP8 " if payload.len() >= 10 => {
                // Keyframe bit 0 == 0 and start code 0x9d 0x01 0x2a.
                if payload[0] & 1 == 0 && payload[3..6] == [0x9d, 0x01, 0x2a] {
                    width = u32::from(le16(payload, 6)? & 0x3fff);
                    height = u32::from(le16(payload, 8)? & 0x3fff);
                }
            }
            b"VP8L" if payload.len() >= 5 && payload[0] == 0x2f => {
                let bits = le32(payload, 1)?;
                if (bits >> 29) & 0x7 == 0 {
                    if width == 0 || height == 0 {
                        width = (bits & 0x3fff) + 1;
                        height = ((bits >> 14) & 0x3fff) + 1;
                    }
                    has_alpha |= ((bits >> 28) & 1) != 0;
                    vp8l = Some(payload);
                }
            }
            b"VP8X" if payload.len() >= 10 => {
                has_alpha |= (payload[0] & 0x10) != 0;
                width = le24(payload, 4)? + 1;
                height = le24(payload, 7)? + 1;
            }
            b"ANMF" => {
                anmf_count += 1;
            }
            b"EXIF" => {
                let tiff = payload.strip_prefix(b"Exif\0\0").unwrap_or(payload);
                let (o, dx, dy) = super::jpeg::parse_exif_metadata(tiff);
                if let Some(o) = o {
                    orientation = o;
                }
                if dx.is_some() {
                    dpi_x = dx;
                }
                if dy.is_some() {
                    dpi_y = dy;
                }
            }
            _ => {}
        }
        let step = size + (size & 1);
        at = at.checked_add(8)?.checked_add(step)?;
    }

    if width == 0 || height == 0 {
        return None;
    }
    Some(WebPChunks {
        width,
        height,
        has_alpha,
        vp8l,
        anmf_count,
        orientation,
        dpi_x,
        dpi_y,
    })
}

pub(crate) fn frame_count(bytes: &[u8]) -> usize {
    parse_chunks(bytes).map_or(0, |c| c.anmf_count.max(1))
}

pub(crate) fn inspect(bytes: &[u8]) -> Option<ImageInfo> {
    let c = parse_chunks(bytes)?;
    Some(ImageInfo {
        format: ImageFormat::WebP,
        width: c.width,
        height: c.height,
        depth: 8,
        has_alpha: c.has_alpha,
        color_model: ColorModel::Rgb,
        orientation: c.orientation,
        dpi_x: c.dpi_x,
        dpi_y: c.dpi_y,
        is_indexed: false,
    })
}

// --- VP8L Encoder (RFC 9649) ---

const CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

struct LsbWriter {
    out: Vec<u8>,
    acc: u64,
    bits: u8,
}

impl LsbWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, value: u32, count: u8) {
        self.acc |= u64::from(value & ((1u64 << count) - 1) as u32) << self.bits;
        self.bits += count;
        while self.bits >= 8 {
            self.out.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.acc & 0xff) as u8);
        }
        self.out
    }
}

enum ChannelCode {
    Single,
    Pair(u8),
    Full8Bit,
}

fn write_channel_code(w: &mut LsbWriter, alphabet_size: usize, unique: &[u8]) -> ChannelCode {
    match unique {
        [] => {
            // Simple 1-symbol code for symbol 0.
            w.write_bits(1, 1);
            w.write_bits(0, 1);
            w.write_bits(0, 1);
            w.write_bits(0, 1);
            ChannelCode::Single
        }
        &[s] => {
            w.write_bits(1, 1);
            w.write_bits(0, 1);
            if s <= 1 {
                w.write_bits(0, 1);
                w.write_bits(u32::from(s), 1);
            } else {
                w.write_bits(1, 1);
                w.write_bits(u32::from(s), 8);
            }
            ChannelCode::Single
        }
        &[s0, s1] => {
            w.write_bits(1, 1);
            w.write_bits(1, 1);
            if s0 <= 1 {
                w.write_bits(0, 1);
                w.write_bits(u32::from(s0), 1);
            } else {
                w.write_bits(1, 1);
                w.write_bits(u32::from(s0), 8);
            }
            w.write_bits(u32::from(s1), 8);
            ChannelCode::Pair(s0)
        }
        _ => {
            // Normal prefix code: symbols 0..256 have fixed code length 8, any
            // trailing symbols (256..280 for Green) have code length 0.
            w.write_bits(0, 1); // normal code
            // First 12 entries of CODE_LENGTH_ORDER include 18 (idx 1), 16 (idx 8), 8 (idx 11).
            w.write_bits(12 - 4, 4);
            let need_zeros = alphabet_size > 256;
            for (idx, &sym) in CODE_LENGTH_ORDER.iter().take(12).enumerate() {
                let _ = idx;
                let len = match sym {
                    8 => 1u32,
                    16 => {
                        if need_zeros {
                            2
                        } else {
                            1
                        }
                    }
                    18 if need_zeros => 2,
                    _ => 0,
                };
                w.write_bits(len, 3);
            }
            w.write_bits(0, 1); // use_max_symbol = 0
            // Canonical codes:
            // - if !need_zeros: sym 8 -> 0 (1 bit), sym 16 -> 1 (1 bit)
            // - if need_zeros:  sym 8 -> 0 (1 bit), sym 16 -> 10 (rev: 01, 2 bits), sym 18 -> 11 (2 bits)
            w.write_bits(0, 1); // first symbol has length 8
            let (code16, bits16) = if need_zeros { (0b01u32, 2u8) } else { (1, 1) };
            // Repeat length 8 for the remaining 255 symbols: 42 * 6 + 3 = 255.
            for _ in 0..42 {
                w.write_bits(code16, bits16);
                w.write_bits(3, 2); // repeat 3 + 3 = 6
            }
            w.write_bits(code16, bits16);
            w.write_bits(0, 2); // repeat 3 + 0 = 3
            if need_zeros {
                let trailing = alphabet_size - 256;
                // sym 18 repeats zero (11 + extra) times; for 24 zeros -> extra = 13.
                w.write_bits(0b11, 2);
                w.write_bits((trailing - 11) as u32, 7);
            }
            ChannelCode::Full8Bit
        }
    }
}

fn emit_channel_symbol(w: &mut LsbWriter, code: &ChannelCode, value: u8) {
    match *code {
        ChannelCode::Single => {}
        ChannelCode::Pair(s0) => w.write_bits(u32::from(value != s0), 1),
        ChannelCode::Full8Bit => w.write_bits(u32::from(value.reverse_bits()), 8),
    }
}

fn collect_unique_up_to_three(pixels: &[[u8; 4]], channel: usize) -> Vec<u8> {
    let mut unique = Vec::with_capacity(3);
    for p in pixels {
        let v = p[channel];
        if !unique.contains(&v) {
            unique.push(v);
            if unique.len() == 3 {
                break;
            }
        }
    }
    unique
}

/// Encode `bitmap` as a valid RFC 9649 Lossless WebP (`RIFF....WEBP` + `VP8L`).
pub(crate) fn encode(bitmap: &Bitmap, has_alpha: bool) -> Option<Vec<u8>> {
    if bitmap.width == 0 || bitmap.height == 0 || bitmap.width > 16384 || bitmap.height > 16384 {
        return None;
    }
    let pixel_count = (bitmap.width as usize).checked_mul(bitmap.height as usize)?;
    if bitmap.pixels.len() < pixel_count.checked_mul(4)? {
        return None;
    }
    let pixels = bitmap.pixels[..pixel_count * 4].as_chunks::<4>().0;
    let alpha_used = has_alpha || pixels.iter().any(|p| p[3] != 255);

    let mut w = LsbWriter::new();
    w.write_bits(0x2f, 8);
    w.write_bits(bitmap.width - 1, 14);
    w.write_bits(bitmap.height - 1, 14);
    w.write_bits(u32::from(alpha_used), 1);
    w.write_bits(0, 3); // version 0

    w.write_bits(0, 1); // no transforms
    w.write_bits(0, 1); // no color cache
    w.write_bits(0, 1); // no meta prefix codes

    let u_g = collect_unique_up_to_three(pixels, 1);
    let u_r = collect_unique_up_to_three(pixels, 0);
    let u_b = collect_unique_up_to_three(pixels, 2);
    let u_a = if alpha_used {
        collect_unique_up_to_three(pixels, 3)
    } else {
        vec![255]
    };

    let code_g = write_channel_code(&mut w, 280, &u_g);
    let code_r = write_channel_code(&mut w, 256, &u_r);
    let code_b = write_channel_code(&mut w, 256, &u_b);
    let code_a = write_channel_code(&mut w, 256, &u_a);
    let _code_d = write_channel_code(&mut w, 40, &[0]);

    for p in pixels {
        emit_channel_symbol(&mut w, &code_g, p[1]);
        emit_channel_symbol(&mut w, &code_r, p[0]);
        emit_channel_symbol(&mut w, &code_b, p[2]);
        emit_channel_symbol(&mut w, &code_a, if alpha_used { p[3] } else { 255 });
    }

    let vp8l = w.finish();
    let pad = vp8l.len() & 1;
    let riff_size = (4 + 8 + vp8l.len() + pad) as u32;
    let mut out = Vec::with_capacity(riff_size as usize + 8);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(b"VP8L");
    out.extend_from_slice(&(vp8l.len() as u32).to_le_bytes());
    out.extend_from_slice(&vp8l);
    if pad == 1 {
        out.push(0);
    }
    Some(out)
}

// --- VP8L Decoder (RFC 9649) ---

struct LsbReader<'a> {
    bytes: &'a [u8],
    at: usize,
    acc: u64,
    bits: u8,
}

impl<'a> LsbReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            at: 0,
            acc: 0,
            bits: 0,
        }
    }

    fn refill(&mut self) {
        while self.bits <= 56 && self.at < self.bytes.len() {
            self.acc |= u64::from(self.bytes[self.at]) << self.bits;
            self.at += 1;
            self.bits += 8;
        }
    }

    fn read_bits(&mut self, count: u8) -> Option<u32> {
        if count == 0 {
            return Some(0);
        }
        self.refill();
        if self.bits < count {
            return None;
        }
        let val = (self.acc & ((1u64 << count) - 1)) as u32;
        self.acc >>= count;
        self.bits -= count;
        Some(val)
    }

    fn peek_bits(&mut self, count: u8) -> u32 {
        self.refill();
        (self.acc & ((1u64 << count) - 1)) as u32
    }

    fn consume(&mut self, count: u8) -> Option<()> {
        if self.bits < count {
            return None;
        }
        self.acc >>= count;
        self.bits -= count;
        Some(())
    }
}

#[derive(Clone)]
struct PrefixTree {
    /// For each bit length `1..=15`: `(reversed_code -> symbol)` or direct lookup.
    single: Option<u16>,
    /// Lookup entries indexed by bit-reversed code of length `max_bits`, storing `(symbol, len)`.
    table: Vec<(u16, u8)>,
    max_bits: u8,
}

impl PrefixTree {
    fn single(symbol: u16) -> Self {
        Self {
            single: Some(symbol),
            table: Vec::new(),
            max_bits: 0,
        }
    }

    fn pair(s0: u16, s1: u16) -> Self {
        Self {
            single: None,
            table: vec![(s0, 1), (s1, 1)],
            max_bits: 1,
        }
    }

    fn from_lengths(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0u32; 16];
        let mut max_bits = 0u8;
        let mut nonzero = 0usize;
        let mut last_sym = 0u16;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 15 {
                return None;
            }
            if len > 0 {
                counts[len as usize] += 1;
                max_bits = max_bits.max(len);
                nonzero += 1;
                last_sym = sym as u16;
            }
        }
        if nonzero == 0 {
            return Some(Self::single(0));
        }
        if nonzero == 1 {
            return Some(Self::single(last_sym));
        }

        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + counts[bits - 1]) << 1;
            next_code[bits] = code;
        }
        // Verify canonical table does not oversubscribe.
        if (code + counts[15]) > (1u32 << 15) {
            return None;
        }

        let table_size = 1usize << max_bits;
        let mut table = vec![(0u16, 0u8); table_size];
        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            if c >= (1u32 << len) {
                return None;
            }
            let rev = ((c as u16).reverse_bits() >> (16 - len)) as usize;
            let step = 1usize << len;
            let mut idx = rev;
            while idx < table_size {
                table[idx] = (sym as u16, len);
                idx += step;
            }
        }
        Some(Self {
            single: None,
            table,
            max_bits,
        })
    }

    fn decode(&self, reader: &mut LsbReader<'_>) -> Option<u16> {
        if let Some(sym) = self.single {
            return Some(sym);
        }
        let peek = reader.peek_bits(self.max_bits) as usize;
        let (sym, len) = self.table[peek];
        if len == 0 {
            return None;
        }
        reader.consume(len)?;
        Some(sym)
    }
}

fn read_prefix_tree(reader: &mut LsbReader<'_>, alphabet_size: usize) -> Option<PrefixTree> {
    let simple = reader.read_bits(1)?;
    if simple == 1 {
        let num_symbols = reader.read_bits(1)? + 1;
        let first_8bits = reader.read_bits(1)?;
        let s0 = reader.read_bits(if first_8bits == 1 { 8 } else { 1 })? as u16;
        if num_symbols == 1 {
            return Some(PrefixTree::single(s0));
        }
        let s1 = reader.read_bits(8)? as u16;
        return Some(PrefixTree::pair(s0, s1));
    }

    let num_code_lengths = reader.read_bits(4)? as usize + 4;
    if num_code_lengths > CODE_LENGTH_ORDER.len() {
        return None;
    }
    let mut cl_lengths = [0u8; 19];
    for &sym in CODE_LENGTH_ORDER.iter().take(num_code_lengths) {
        cl_lengths[sym] = reader.read_bits(3)? as u8;
    }
    let cl_tree = PrefixTree::from_lengths(&cl_lengths)?;

    let mut max_symbol = if reader.read_bits(1)? == 1 {
        let length_nbits = 2 + 2 * reader.read_bits(3)? as u8;
        let m = 2 + reader.read_bits(length_nbits)? as usize;
        if m > alphabet_size {
            return None;
        }
        m
    } else {
        alphabet_size
    };

    let mut lengths = vec![0u8; alphabet_size];
    let mut symbol = 0usize;
    let mut prev_len = 8u8;
    while symbol < alphabet_size {
        if max_symbol == 0 {
            break;
        }
        max_symbol -= 1;
        let code = cl_tree.decode(reader)?;
        match code {
            0..=15 => {
                lengths[symbol] = code as u8;
                symbol += 1;
                if code != 0 {
                    prev_len = code as u8;
                }
            }
            16 => {
                let repeat = reader.read_bits(2)? as usize + 3;
                if symbol + repeat > alphabet_size {
                    return None;
                }
                for _ in 0..repeat {
                    lengths[symbol] = prev_len;
                    symbol += 1;
                }
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                if symbol + repeat > alphabet_size {
                    return None;
                }
                symbol += repeat;
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                if symbol + repeat > alphabet_size {
                    return None;
                }
                symbol += repeat;
            }
            _ => return None,
        }
    }
    PrefixTree::from_lengths(&lengths)
}

#[derive(Clone)]
struct HuffmanGroup {
    green: PrefixTree,
    red: PrefixTree,
    blue: PrefixTree,
    alpha: PrefixTree,
    dist: PrefixTree,
}

fn read_huffman_group(reader: &mut LsbReader<'_>, cache_size: usize) -> Option<HuffmanGroup> {
    Some(HuffmanGroup {
        green: read_prefix_tree(reader, 256 + 24 + cache_size)?,
        red: read_prefix_tree(reader, 256)?,
        blue: read_prefix_tree(reader, 256)?,
        alpha: read_prefix_tree(reader, 256)?,
        dist: read_prefix_tree(reader, 40)?,
    })
}

fn read_lz77_prefix(reader: &mut LsbReader<'_>, prefix_code: u16) -> Option<usize> {
    if prefix_code < 4 {
        return Some(prefix_code as usize + 1);
    }
    let extra_bits = ((prefix_code - 2) >> 1) as u8;
    let offset = (2 + (usize::from(prefix_code) & 1)) << extra_bits;
    let extra = reader.read_bits(extra_bits)? as usize;
    Some(offset + extra + 1)
}

const DISTANCE_MAP: [(i32, i32); 120] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (-1, 2),
    (2, 1),
    (-2, 1),
    (2, 2),
    (-2, 2),
    (0, 3),
    (3, 0),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
    (2, 3),
    (-2, 3),
    (3, 2),
    (-3, 2),
    (0, 4),
    (4, 0),
    (1, 4),
    (-1, 4),
    (4, 1),
    (-4, 1),
    (3, 3),
    (-3, 3),
    (2, 4),
    (-2, 4),
    (4, 2),
    (-4, 2),
    (0, 5),
    (3, 4),
    (-3, 4),
    (4, 3),
    (-4, 3),
    (5, 0),
    (1, 5),
    (-1, 5),
    (5, 1),
    (-5, 1),
    (2, 5),
    (-2, 5),
    (5, 2),
    (-5, 2),
    (4, 4),
    (-4, 4),
    (3, 5),
    (-3, 5),
    (5, 3),
    (-5, 3),
    (0, 6),
    (6, 0),
    (1, 6),
    (-1, 6),
    (6, 1),
    (-6, 1),
    (2, 6),
    (-2, 6),
    (6, 2),
    (-6, 2),
    (4, 5),
    (-4, 5),
    (5, 4),
    (-5, 4),
    (3, 6),
    (-3, 6),
    (6, 3),
    (-6, 3),
    (0, 7),
    (7, 0),
    (1, 7),
    (-1, 7),
    (5, 5),
    (-5, 5),
    (7, 1),
    (-7, 1),
    (4, 6),
    (-4, 6),
    (6, 4),
    (-6, 4),
    (2, 7),
    (-2, 7),
    (7, 2),
    (-7, 2),
    (3, 7),
    (-3, 7),
    (7, 3),
    (-7, 3),
    (5, 6),
    (-5, 6),
    (6, 5),
    (-6, 5),
    (8, 0),
    (4, 7),
    (-4, 7),
    (7, 4),
    (-7, 4),
    (8, 1),
    (8, 2),
    (6, 6),
    (-6, 6),
    (8, 3),
    (5, 7),
    (-5, 7),
    (7, 5),
    (-7, 5),
    (8, 4),
    (6, 7),
    (-6, 7),
    (7, 6),
    (-7, 6),
    (8, 5),
    (7, 7),
    (-7, 7),
    (8, 6),
    (8, 7),
];

fn plane_code_to_distance(xsize: usize, code: usize) -> usize {
    if code > 120 {
        return code - 120;
    }
    let (xi, yi) = DISTANCE_MAP[code - 1];
    let dist = yi * xsize as i32 + xi;
    dist.max(1) as usize
}

enum Transform {
    Predictor {
        bits: u8,
        data: Vec<u32>,
    },
    Color {
        bits: u8,
        data: Vec<u32>,
    },
    SubtractGreen,
    ColorIndexing {
        orig_width: usize,
        width_bits: u8,
        palette: Vec<u32>,
    },
}

fn decode_image_stream(
    reader: &mut LsbReader<'_>,
    width: usize,
    height: usize,
    is_top_level: bool,
) -> Option<Vec<u32>> {
    let color_cache_bits = if reader.read_bits(1)? == 1 {
        let bits = reader.read_bits(4)? as u8;
        if !(1..=11).contains(&bits) {
            return None;
        }
        bits
    } else {
        0
    };
    let cache_size = if color_cache_bits > 0 {
        1usize << color_cache_bits
    } else {
        0
    };

    let (huff_bits, huff_image, num_groups) = if is_top_level && reader.read_bits(1)? == 1 {
        let bits = reader.read_bits(3)? as u8 + 2;
        let hw = width.div_ceil(1 << bits);
        let hh = height.div_ceil(1 << bits);
        let img = decode_image_stream(reader, hw, hh, false)?;
        let mut max_group = 0usize;
        for &p in &img {
            let g = ((p >> 8) & 0xffff) as usize;
            max_group = max_group.max(g);
        }
        (bits, Some((hw, img)), max_group + 1)
    } else {
        (0u8, None, 1usize)
    };

    let mut groups = Vec::with_capacity(num_groups);
    for _ in 0..num_groups {
        groups.push(read_huffman_group(reader, cache_size)?);
    }

    let total = width.checked_mul(height)?;
    let mut pixels = vec![0u32; total];
    let mut cache = vec![0u32; cache_size];
    let mut i = 0usize;

    while i < total {
        let group = match &huff_image {
            Some((hw, img)) => {
                let x = i % width;
                let y = i / width;
                let g = ((img[(y >> huff_bits) * hw + (x >> huff_bits)] >> 8) & 0xffff) as usize;
                groups.get(g)?
            }
            None => &groups[0],
        };
        let sym = group.green.decode(reader)?;
        if sym < 256 {
            let r = u32::from(group.red.decode(reader)?);
            let b = u32::from(group.blue.decode(reader)?);
            let a = u32::from(group.alpha.decode(reader)?);
            let argb = (a << 24) | (r << 16) | (u32::from(sym) << 8) | b;
            pixels[i] = argb;
            if color_cache_bits > 0 {
                let key = (0x1e35a7bd_u32.wrapping_mul(argb) >> (32 - color_cache_bits)) as usize;
                cache[key] = argb;
            }
            i += 1;
        } else if sym < 256 + 24 {
            let len = read_lz77_prefix(reader, sym - 256)?;
            let dist_sym = group.dist.decode(reader)?;
            let dist_code = read_lz77_prefix(reader, dist_sym)?;
            let dist = plane_code_to_distance(width, dist_code);
            if dist > i || i + len > total {
                return None;
            }
            for _ in 0..len {
                let argb = pixels[i - dist];
                pixels[i] = argb;
                if color_cache_bits > 0 {
                    let key =
                        (0x1e35a7bd_u32.wrapping_mul(argb) >> (32 - color_cache_bits)) as usize;
                    cache[key] = argb;
                }
                i += 1;
            }
        } else {
            let idx = (sym - 256 - 24) as usize;
            let argb = *cache.get(idx)?;
            pixels[i] = argb;
            i += 1;
        }
    }
    Some(pixels)
}

fn add_pixels(a: u32, b: u32) -> u32 {
    let aa = ((a >> 24) + (b >> 24)) & 0xff;
    let rr = (((a >> 16) & 0xff) + ((b >> 16) & 0xff)) & 0xff;
    let gg = (((a >> 8) & 0xff) + ((b >> 8) & 0xff)) & 0xff;
    let bb = ((a & 0xff) + (b & 0xff)) & 0xff;
    (aa << 24) | (rr << 16) | (gg << 8) | bb
}

fn average2(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefe_fefe) >> 1).wrapping_add(a & b)
}

fn clamp_add_sub_full(a: u32, b: u32, c: u32) -> u32 {
    let ch = |shift: u32| -> u32 {
        let va = ((a >> shift) & 0xff) as i32;
        let vb = ((b >> shift) & 0xff) as i32;
        let vc = ((c >> shift) & 0xff) as i32;
        (va + vb - vc).clamp(0, 255) as u32
    };
    (ch(24) << 24) | (ch(16) << 16) | (ch(8) << 8) | ch(0)
}

fn clamp_add_sub_half(a: u32, b: u32) -> u32 {
    let ch = |shift: u32| -> u32 {
        let va = ((a >> shift) & 0xff) as i32;
        let vb = ((b >> shift) & 0xff) as i32;
        (va + (va - vb) / 2).clamp(0, 255) as u32
    };
    (ch(24) << 24) | (ch(16) << 16) | (ch(8) << 8) | ch(0)
}

fn select_predictor(l: u32, t: u32, tl: u32) -> u32 {
    let mut pa = 0i32;
    let mut pb = 0i32;
    for shift in [0u32, 8, 16, 24] {
        let vl = ((l >> shift) & 0xff) as i32;
        let vt = ((t >> shift) & 0xff) as i32;
        let vtl = ((tl >> shift) & 0xff) as i32;
        let p = vl + vt - vtl;
        pa += (p - vl).abs();
        pb += (p - vt).abs();
    }
    if pa <= pb { l } else { t }
}

fn color_transform_delta(t: i8, c: i8) -> i8 {
    ((i32::from(t) * i32::from(c)) >> 5) as i8
}

/// Decode a Lossless WebP (`VP8L`). Lossy `VP8 ` WebP returns `None`.
// FIXME (ACCURACY): lossy `VP8 ` WebP bitstream decoding is not implemented yet;
// only lossless `VP8L` WebP images are decoded to pixels, while both lossy and
// lossless WebP headers are inspected by `inspect`.
pub(crate) fn decode(bytes: &[u8]) -> Option<Bitmap> {
    let chunks = parse_chunks(bytes)?;
    let vp8l = chunks.vp8l?;
    let mut reader = LsbReader::new(vp8l);
    if reader.read_bits(8)? != 0x2f {
        return None;
    }
    let orig_width = reader.read_bits(14)? as usize + 1;
    let height = reader.read_bits(14)? as usize + 1;
    let _has_alpha = reader.read_bits(1)?;
    if reader.read_bits(3)? != 0 {
        return None;
    }

    let mut cur_width = orig_width;
    let mut transforms = Vec::new();
    while reader.read_bits(1)? == 1 {
        match reader.read_bits(2)? {
            0 => {
                let bits = reader.read_bits(3)? as u8 + 2;
                let tw = cur_width.div_ceil(1 << bits);
                let th = height.div_ceil(1 << bits);
                let data = decode_image_stream(&mut reader, tw, th, false)?;
                transforms.push(Transform::Predictor { bits, data });
            }
            1 => {
                let bits = reader.read_bits(3)? as u8 + 2;
                let tw = cur_width.div_ceil(1 << bits);
                let th = height.div_ceil(1 << bits);
                let data = decode_image_stream(&mut reader, tw, th, false)?;
                transforms.push(Transform::Color { bits, data });
            }
            2 => transforms.push(Transform::SubtractGreen),
            3 => {
                let size = reader.read_bits(8)? as usize + 1;
                let mut palette = decode_image_stream(&mut reader, size, 1, false)?;
                for i in 1..palette.len() {
                    palette[i] = add_pixels(palette[i], palette[i - 1]);
                }
                let width_bits = if size <= 2 {
                    3
                } else if size <= 4 {
                    2
                } else if size <= 16 {
                    1
                } else {
                    0
                };
                let saved_width = cur_width;
                cur_width = cur_width.div_ceil(1 << width_bits);
                transforms.push(Transform::ColorIndexing {
                    orig_width: saved_width,
                    width_bits,
                    palette,
                });
            }
            _ => return None,
        }
    }

    let mut pixels = decode_image_stream(&mut reader, cur_width, height, true)?;

    for transform in transforms.into_iter().rev() {
        match transform {
            Transform::SubtractGreen => {
                for p in &mut pixels {
                    let g = (*p >> 8) & 0xff;
                    let r = ((*p >> 16) + g) & 0xff;
                    let b = (*p + g) & 0xff;
                    *p = (*p & 0xff00_ff00) | (r << 16) | b;
                }
            }
            Transform::Color { bits, data } => {
                let tw = cur_width.div_ceil(1 << bits);
                for y in 0..height {
                    for x in 0..cur_width {
                        let t = data[(y >> bits) * tw + (x >> bits)];
                        let g_to_r = (t & 0xff) as i8;
                        let g_to_b = ((t >> 8) & 0xff) as i8;
                        let r_to_b = ((t >> 16) & 0xff) as i8;
                        let p = pixels[y * cur_width + x];
                        let g = ((p >> 8) & 0xff) as i8;
                        let r = (((p >> 16) & 0xff) as i8)
                            .wrapping_add(color_transform_delta(g_to_r, g));
                        let b = ((p & 0xff) as i8)
                            .wrapping_add(color_transform_delta(g_to_b, g))
                            .wrapping_add(color_transform_delta(r_to_b, r));
                        pixels[y * cur_width + x] =
                            (p & 0xff00_ff00) | (u32::from(r as u8) << 16) | u32::from(b as u8);
                    }
                }
            }
            Transform::Predictor { bits, data } => {
                let tw = cur_width.div_ceil(1 << bits);
                // Top-left pixel predicted as opaque black.
                pixels[0] = add_pixels(pixels[0], 0xff00_0000);
                for x in 1..cur_width {
                    pixels[x] = add_pixels(pixels[x], pixels[x - 1]);
                }
                for y in 1..height {
                    pixels[y * cur_width] =
                        add_pixels(pixels[y * cur_width], pixels[(y - 1) * cur_width]);
                    for x in 1..cur_width {
                        let mode = (data[(y >> bits) * tw + (x >> bits)] >> 8) & 0xff;
                        let l = pixels[y * cur_width + x - 1];
                        let t = pixels[(y - 1) * cur_width + x];
                        let tl = pixels[(y - 1) * cur_width + x - 1];
                        let tr = if x + 1 < cur_width {
                            pixels[(y - 1) * cur_width + x + 1]
                        } else {
                            pixels[y * cur_width]
                        };
                        let pred = match mode {
                            0 => 0xff00_0000,
                            1 => l,
                            2 => t,
                            3 => tr,
                            4 => tl,
                            5 => average2(average2(l, tr), t),
                            6 => average2(l, tl),
                            7 => average2(l, t),
                            8 => average2(tl, t),
                            9 => average2(t, tr),
                            10 => average2(average2(l, tl), average2(t, tr)),
                            11 => select_predictor(l, t, tl),
                            12 => clamp_add_sub_full(l, t, tl),
                            13 => clamp_add_sub_half(average2(l, t), tl),
                            _ => return None,
                        };
                        pixels[y * cur_width + x] = add_pixels(pixels[y * cur_width + x], pred);
                    }
                }
            }
            Transform::ColorIndexing {
                orig_width,
                width_bits,
                palette,
            } => {
                let mut unpacked = vec![0u32; orig_width * height];
                let pixels_per_byte = 1usize << width_bits;
                let bits_per_pixel = 8 >> width_bits;
                let mask = (1u32 << bits_per_pixel) - 1;
                for y in 0..height {
                    for x in 0..orig_width {
                        let packed = (pixels[y * cur_width + (x >> width_bits)] >> 8) & 0xff;
                        let shift = (x & (pixels_per_byte - 1)) * bits_per_pixel;
                        let idx = ((packed >> shift) & mask) as usize;
                        unpacked[y * orig_width + x] = palette.get(idx).copied().unwrap_or(0);
                    }
                }
                pixels = unpacked;
                cur_width = orig_width;
            }
        }
    }

    if cur_width != orig_width {
        return None;
    }
    let mut out = Bitmap::new(orig_width as u32, height as u32);
    for (dst, &argb) in out.pixels.as_chunks_mut::<4>().0.iter_mut().zip(&pixels) {
        *dst = [
            ((argb >> 16) & 0xff) as u8,
            ((argb >> 8) & 0xff) as u8,
            (argb & 0xff) as u8,
            ((argb >> 24) & 0xff) as u8,
        ];
    }
    Some(out)
}
