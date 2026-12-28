mod gif;
mod jpeg;
mod webp;

/// An image in memory: RGBA, top row first, `width * height * 4` bytes.
#[derive(Clone, PartialEq)]
pub struct Bitmap {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Image container formats supported by ImageIO here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    Png,
    Jpeg,
    Tiff,
    Bmp,
    Gif,
    WebP,
    Icns,
}

impl ImageFormat {
    pub const fn uti(self) -> &'static str {
        match self {
            ImageFormat::Png => "public.png",
            ImageFormat::Jpeg => "public.jpeg",
            ImageFormat::Tiff => "public.tiff",
            ImageFormat::Bmp => "com.microsoft.bmp",
            ImageFormat::Gif => "com.compuserve.gif",
            ImageFormat::WebP => "org.webmproject.webp",
            ImageFormat::Icns => "com.apple.icns",
        }
    }

    pub fn from_uti(uti: &str) -> Option<ImageFormat> {
        if uti.eq_ignore_ascii_case("public.png") {
            Some(ImageFormat::Png)
        } else if uti.eq_ignore_ascii_case("public.jpeg") || uti.eq_ignore_ascii_case("public.jpg")
        {
            Some(ImageFormat::Jpeg)
        } else if uti.eq_ignore_ascii_case("public.tiff") {
            Some(ImageFormat::Tiff)
        } else if uti.eq_ignore_ascii_case("com.microsoft.bmp") {
            Some(ImageFormat::Bmp)
        } else if uti.eq_ignore_ascii_case("com.compuserve.gif") {
            Some(ImageFormat::Gif)
        } else if uti.eq_ignore_ascii_case("org.webmproject.webp") {
            Some(ImageFormat::WebP)
        } else if uti.eq_ignore_ascii_case("com.apple.icns") {
            Some(ImageFormat::Icns)
        } else {
            None
        }
    }

    /// Detect the container format from magic bytes alone.
    pub fn detect(bytes: &[u8]) -> Option<ImageFormat> {
        if bytes.starts_with(PNG_SIGNATURE) {
            Some(ImageFormat::Png)
        } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
            Some(ImageFormat::Jpeg)
        } else if (bytes.starts_with(b"II\x2a\x00")) || (bytes.starts_with(b"MM\x00\x2a")) {
            Some(ImageFormat::Tiff)
        } else if bytes.starts_with(b"BM") {
            Some(ImageFormat::Bmp)
        } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
            Some(ImageFormat::Gif)
        } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
            Some(ImageFormat::WebP)
        } else if bytes.starts_with(b"icns") {
            Some(ImageFormat::Icns)
        } else {
            None
        }
    }

    pub const fn can_encode(self) -> bool {
        !matches!(self, ImageFormat::Icns)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorModel {
    Rgb,
    Gray,
    Cmyk,
}

impl ColorModel {
    pub const fn as_str(self) -> &'static str {
        match self {
            ColorModel::Rgb => "RGB",
            ColorModel::Gray => "Gray",
            ColorModel::Cmyk => "CMYK",
        }
    }
}

/// Metadata extracted from an image header without decoding pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageInfo {
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub has_alpha: bool,
    pub color_model: ColorModel,
    pub orientation: u32,
    pub dpi_x: Option<f64>,
    pub dpi_y: Option<f64>,
    pub is_indexed: bool,
}

/// Options supplied to [`encode`].
#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    /// Lossy quality in `0.0..=1.0` (used by JPEG).
    pub quality: f64,
    pub dpi_x: Option<f64>,
    pub dpi_y: Option<f64>,
    pub has_alpha: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            quality: 0.8,
            dpi_x: None,
            dpi_y: None,
            has_alpha: true,
        }
    }
}

impl std::fmt::Debug for Bitmap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Bitmap {}x{} ({} bytes)",
            self.width,
            self.height,
            self.pixels.len()
        )
    }
}

impl Bitmap {
    pub fn new(width: u32, height: u32) -> Bitmap {
        Bitmap {
            width,
            height,
            pixels: vec![0; width as usize * height as usize * 4],
        }
    }

    pub fn bytes_per_row(&self) -> usize {
        self.width as usize * 4
    }
}

/// The uniform type identifiers of the containers [`decode`] reads.
pub const TYPE_IDENTIFIERS: &[&str] = &[
    "public.png",
    "public.jpeg",
    "public.tiff",
    "com.microsoft.bmp",
    "com.compuserve.gif",
    "org.webmproject.webp",
    "com.apple.icns",
];

/// The uniform type identifiers [`encode`] writes.
pub const ENCODE_TYPE_IDENTIFIERS: &[&str] = &[
    "public.png",
    "public.jpeg",
    "public.tiff",
    "com.microsoft.bmp",
    "com.compuserve.gif",
    "org.webmproject.webp",
];

/// Number of images/frames contained in `bytes`, or 0 if invalid/unrecognized.
pub fn frame_count(bytes: &[u8]) -> usize {
    match ImageFormat::detect(bytes) {
        Some(ImageFormat::Png) => usize::from(inspect_png(bytes).is_some()),
        Some(ImageFormat::Jpeg) => usize::from(jpeg::inspect(bytes).is_some()),
        Some(ImageFormat::Tiff) => tiff_ifd_offsets(bytes).len(),
        Some(ImageFormat::Bmp) => usize::from(inspect_bmp(bytes).is_some()),
        Some(ImageFormat::Gif) => gif::frame_count(bytes),
        Some(ImageFormat::WebP) => webp::frame_count(bytes),
        Some(ImageFormat::Icns) => usize::from(inspect_icns(bytes).is_some()),
        None => 0,
    }
}

/// Inspect image metadata for the frame at `index`.
pub fn inspect_at(bytes: &[u8], index: usize) -> Option<ImageInfo> {
    match ImageFormat::detect(bytes)? {
        ImageFormat::Png if index == 0 => inspect_png(bytes),
        ImageFormat::Jpeg if index == 0 => jpeg::inspect(bytes),
        ImageFormat::Tiff => inspect_tiff(bytes, index),
        ImageFormat::Bmp if index == 0 => inspect_bmp(bytes),
        ImageFormat::Gif => gif::inspect(bytes, index),
        ImageFormat::WebP if index < webp::frame_count(bytes) => webp::inspect(bytes),
        ImageFormat::Icns if index == 0 => inspect_icns(bytes),
        _ => None,
    }
}

/// Decode the image/frame at `index`, or `None` if unsupported or out of range.
pub fn decode_at(bytes: &[u8], index: usize) -> Option<Bitmap> {
    match ImageFormat::detect(bytes)? {
        ImageFormat::Png if index == 0 => png(bytes),
        ImageFormat::Jpeg if index == 0 => jpeg::decode(bytes),
        ImageFormat::Tiff => tiff_at(bytes, index),
        ImageFormat::Bmp if index == 0 => bmp(bytes),
        ImageFormat::Gif => gif::decode(bytes, index),
        ImageFormat::WebP if index == 0 => webp::decode(bytes),
        ImageFormat::Icns if index == 0 => icns(bytes),
        _ => None,
    }
}

/// Decode whatever `bytes` is, or `None` for a container this cannot read.
pub fn decode(bytes: &[u8]) -> Option<Bitmap> {
    decode_at(bytes, 0)
}

/// Encode one or more frames into `format`.
pub fn encode(format: ImageFormat, frames: &[Bitmap], options: &EncodeOptions) -> Option<Vec<u8>> {
    let first = frames.first()?;
    match format {
        ImageFormat::Png => encode_png(first, options),
        ImageFormat::Jpeg => jpeg::encode(first, options.quality, options.dpi_x, options.dpi_y),
        ImageFormat::Tiff => encode_tiff_frames(frames, options),
        ImageFormat::Bmp => encode_bmp(first, options),
        ImageFormat::Gif => gif::encode(frames),
        ImageFormat::WebP => webp::encode(first, options.has_alpha),
        ImageFormat::Icns => None,
    }
}

/// Bilinear resize of an RGBA bitmap to `(new_width, new_height)`.
pub fn resize_bilinear(bitmap: &Bitmap, new_width: u32, new_height: u32) -> Bitmap {
    let new_width = new_width.max(1);
    let new_height = new_height.max(1);
    if bitmap.width == 0 || bitmap.height == 0 {
        return Bitmap::new(new_width, new_height);
    }
    if bitmap.width == new_width && bitmap.height == new_height {
        return bitmap.clone();
    }
    let sw = bitmap.width as usize;
    let sh = bitmap.height as usize;
    let dw = new_width as usize;
    let dh = new_height as usize;
    let mut out = Bitmap::new(new_width, new_height);
    let x_scale = sw as f64 / dw as f64;
    let y_scale = sh as f64 / dh as f64;

    for dy in 0..dh {
        let fy = ((dy as f64 + 0.5) * y_scale - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f64;
        for dx in 0..dw {
            let fx = ((dx as f64 + 0.5) * x_scale - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f64;
            let p00 = (y0 * sw + x0) * 4;
            let p10 = (y0 * sw + x1) * 4;
            let p01 = (y1 * sw + x0) * 4;
            let p11 = (y1 * sw + x1) * 4;
            let dst = (dy * dw + dx) * 4;
            for c in 0..4 {
                let top = f64::from(bitmap.pixels[p00 + c]) * (1.0 - wx)
                    + f64::from(bitmap.pixels[p10 + c]) * wx;
                let bot = f64::from(bitmap.pixels[p01 + c]) * (1.0 - wx)
                    + f64::from(bitmap.pixels[p11 + c]) * wx;
                let val = top * (1.0 - wy) + bot * wy;
                out.pixels[dst + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Apply EXIF orientation `1..=8` to `bitmap`.
pub fn apply_orientation(bitmap: Bitmap, orientation: u32) -> Bitmap {
    let w = bitmap.width as usize;
    let h = bitmap.height as usize;
    if orientation <= 1 || orientation > 8 || w == 0 || h == 0 {
        return bitmap;
    }
    let (nw, nh) = if orientation >= 5 { (h, w) } else { (w, h) };
    let mut out = Bitmap::new(nw as u32, nh as u32);
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = match orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (h - 1 - y, x),
                7 => (h - 1 - y, w - 1 - x),
                8 => (y, w - 1 - x),
                _ => (x, y),
            };
            let src = (y * w + x) * 4;
            let dst = (dy * nw + dx) * 4;
            out.pixels[dst..dst + 4].copy_from_slice(&bitmap.pixels[src..src + 4]);
        }
    }
    out
}

fn le16(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

fn le32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// An uncompressed Windows BMP of 24 or 32 bits per pixel.
///
/// The two things that are easy to get wrong: rows are padded to a multiple of
/// four bytes, and a positive height means the rows are stored bottom-up. A
/// decoder that ignores either produces an image that is skewed or upside down,
/// both of which look like a drawing bug much later.
fn bmp(bytes: &[u8]) -> Option<Bitmap> {
    let pixel_offset = le32(bytes, 10)? as usize;
    let header_size = le32(bytes, 14)?;
    if header_size < 40 {
        // A `BITMAPCOREHEADER` has twelve-bit fields in different places. Not
        // read rather than misread.
        return None;
    }
    let width = le32(bytes, 18)? as i32;
    let signed_height = le32(bytes, 22)? as i32;
    let bits = le16(bytes, 28)?;
    let compression = le32(bytes, 30)?;
    // 0 is `BI_RGB`, the only uncompressed one. `BI_BITFIELDS` (3) names its
    // channel masks in three words after the header and is not read here.
    if compression != 0 || !matches!(bits, 24 | 32) || width <= 0 || signed_height == 0 {
        return None;
    }

    let width = width as u32;
    let height = signed_height.unsigned_abs();
    let bottom_up = signed_height > 0;
    let source_bytes_per_pixel = bits as usize / 8;
    // Rows are padded to four bytes, which for 32-bit is already the case.
    let stride = (width as usize * source_bytes_per_pixel).next_multiple_of(4);

    let mut out = Bitmap::new(width, height);
    for row in 0..height as usize {
        let source_row = match bottom_up {
            true => height as usize - 1 - row,
            false => row,
        };
        let start = pixel_offset.checked_add(source_row.checked_mul(stride)?)?;
        let source = bytes.get(start..start + width as usize * source_bytes_per_pixel)?;
        let destination = row * out.bytes_per_row();
        for x in 0..width as usize {
            let p = &source[x * source_bytes_per_pixel..];
            // BMP stores blue, green, red - and alpha where it has one.
            out.pixels[destination + x * 4] = p[2];
            out.pixels[destination + x * 4 + 1] = p[1];
            out.pixels[destination + x * 4 + 2] = p[0];
            out.pixels[destination + x * 4 + 3] = match source_bytes_per_pixel {
                4 => p[3],
                _ => 0xff,
            };
        }
    }
    Some(out)
}

fn inspect_bmp(bytes: &[u8]) -> Option<ImageInfo> {
    if !bytes.starts_with(b"BM") {
        return None;
    }
    let pixel_offset = le32(bytes, 10)? as usize;
    let header_size = le32(bytes, 14)?;
    if header_size < 40 {
        return None;
    }
    let width = le32(bytes, 18)? as i32;
    let signed_height = le32(bytes, 22)? as i32;
    let bits = le16(bytes, 28)?;
    let compression = le32(bytes, 30)?;
    if compression != 0 || !matches!(bits, 24 | 32) || width <= 0 || signed_height == 0 {
        return None;
    }
    let width = width as u32;
    let height = signed_height.unsigned_abs();
    let stride = (width as usize * (bits as usize / 8)).next_multiple_of(4);
    let end = pixel_offset.checked_add((height as usize).checked_mul(stride)?)?;
    if end > bytes.len() {
        return None;
    }
    let xpels = le32(bytes, 38).unwrap_or(0) as i32;
    let ypels = le32(bytes, 42).unwrap_or(0) as i32;
    let dpi_x = (xpels > 0).then(|| f64::from(xpels) * 0.0254);
    let dpi_y = (ypels > 0).then(|| f64::from(ypels) * 0.0254);
    Some(ImageInfo {
        format: ImageFormat::Bmp,
        width,
        height,
        depth: 8,
        has_alpha: bits == 32,
        color_model: ColorModel::Rgb,
        orientation: 1,
        dpi_x,
        dpi_y,
        is_indexed: false,
    })
}

fn encode_bmp(bitmap: &Bitmap, options: &EncodeOptions) -> Option<Vec<u8>> {
    if bitmap.width == 0 || bitmap.height == 0 {
        return None;
    }
    let width = bitmap.width as usize;
    let height = bitmap.height as usize;
    let expected = width.checked_mul(height)?.checked_mul(4)?;
    if bitmap.pixels.len() < expected {
        return None;
    }
    let bpp = if options.has_alpha { 4usize } else { 3usize };
    let stride = (width * bpp).next_multiple_of(4);
    let image_size = stride.checked_mul(height)?;
    let file_size = u32::try_from(54usize.checked_add(image_size)?).ok()?;
    let image_size_u32 = u32::try_from(image_size).ok()?;
    let width_i32 = i32::try_from(bitmap.width).ok()?;
    let height_i32 = i32::try_from(bitmap.height).ok()?;
    let xpels = options
        .dpi_x
        .filter(|d| d.is_finite() && *d > 0.0)
        .map_or(0i32, |d| (d / 0.0254).round() as i32);
    let ypels = options
        .dpi_y
        .or(options.dpi_x)
        .filter(|d| d.is_finite() && *d > 0.0)
        .map_or(0i32, |d| (d / 0.0254).round() as i32);

    let mut out = Vec::with_capacity(file_size as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&width_i32.to_le_bytes());
    out.extend_from_slice(&height_i32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&((bpp * 8) as u16).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&image_size_u32.to_le_bytes());
    out.extend_from_slice(&xpels.to_le_bytes());
    out.extend_from_slice(&ypels.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let pad = stride - width * bpp;
    for row in (0..height).rev() {
        let row_start = row * width * 4;
        for x in 0..width {
            let p = &bitmap.pixels[row_start + x * 4..row_start + x * 4 + 4];
            out.push(p[2]);
            out.push(p[1]);
            out.push(p[0]);
            if bpp == 4 {
                out.push(p[3]);
            }
        }
        out.resize(out.len() + pad, 0);
    }
    Some(out)
}

/// The TIFF tags this module writes and reads.
mod tag {
    pub const WIDTH: u16 = 256;
    pub const HEIGHT: u16 = 257;
    pub const BITS_PER_SAMPLE: u16 = 258;
    pub const COMPRESSION: u16 = 259;
    pub const PHOTOMETRIC: u16 = 262;
    pub const STRIP_OFFSETS: u16 = 273;
    pub const ORIENTATION: u16 = 274;
    pub const SAMPLES_PER_PIXEL: u16 = 277;
    pub const ROWS_PER_STRIP: u16 = 278;
    pub const STRIP_BYTE_COUNTS: u16 = 279;
    pub const X_RESOLUTION: u16 = 282;
    pub const Y_RESOLUTION: u16 = 283;
    pub const PLANAR_CONFIGURATION: u16 = 284;
    pub const RESOLUTION_UNIT: u16 = 296;
    pub const EXTRA_SAMPLES: u16 = 338;

    pub const TYPE_SHORT: u16 = 3;
    pub const TYPE_LONG: u16 = 4;
    pub const TYPE_RATIONAL: u16 = 5;
}

/// `bitmap` as an uncompressed little-endian RGBA TIFF.
pub fn encode_tiff(bitmap: &Bitmap) -> Vec<u8> {
    // Eleven entries, each twelve bytes, after a two-byte count and before a
    // four-byte "no next directory" - so the data area starts at a fixed place
    // and the two out-of-line values go there in a known order.
    const ENTRIES: usize = 11;
    let ifd_at = 8usize;
    let data_at = ifd_at + 2 + ENTRIES * 12 + 4;
    let bits_at = data_at;
    let pixels_at = bits_at + 8;

    let mut out = Vec::with_capacity(pixels_at + bitmap.pixels.len());
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&(ifd_at as u32).to_le_bytes());

    out.extend_from_slice(&(ENTRIES as u16).to_le_bytes());
    let mut entry = |tag: u16, kind: u16, count: u32, value: u32| {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        // A value narrower than four bytes sits in the low end of the field
        // rather than being right-justified, which is the rule most often got
        // backwards.
        out.extend_from_slice(&value.to_le_bytes());
    };
    entry(tag::WIDTH, tag::TYPE_LONG, 1, bitmap.width);
    entry(tag::HEIGHT, tag::TYPE_LONG, 1, bitmap.height);
    entry(tag::BITS_PER_SAMPLE, tag::TYPE_SHORT, 4, bits_at as u32);
    entry(tag::COMPRESSION, tag::TYPE_SHORT, 1, 1);
    // 2 is RGB.
    entry(tag::PHOTOMETRIC, tag::TYPE_SHORT, 1, 2);
    entry(tag::STRIP_OFFSETS, tag::TYPE_LONG, 1, pixels_at as u32);
    entry(tag::SAMPLES_PER_PIXEL, tag::TYPE_SHORT, 1, 4);
    entry(tag::ROWS_PER_STRIP, tag::TYPE_LONG, 1, bitmap.height);
    entry(
        tag::STRIP_BYTE_COUNTS,
        tag::TYPE_LONG,
        1,
        bitmap.pixels.len() as u32,
    );
    entry(tag::PLANAR_CONFIGURATION, tag::TYPE_SHORT, 1, 1);
    // 2 is "unassociated alpha", which is what an un-premultiplied RGBA is.
    entry(tag::EXTRA_SAMPLES, tag::TYPE_SHORT, 1, 2);
    out.extend_from_slice(&0u32.to_le_bytes());

    debug_assert_eq!(out.len(), bits_at);
    for _ in 0..4 {
        out.extend_from_slice(&8u16.to_le_bytes());
    }
    debug_assert_eq!(out.len(), pixels_at);
    out.extend_from_slice(&bitmap.pixels);
    out
}

/// Encode one or more frames as an uncompressed little-endian TIFF.
fn encode_tiff_frames(frames: &[Bitmap], options: &EncodeOptions) -> Option<Vec<u8>> {
    if frames.is_empty() {
        return None;
    }
    let samples = if options.has_alpha { 4usize } else { 3usize };
    let dpi_x = options.dpi_x.filter(|d| d.is_finite() && *d > 0.0);
    let dpi_y = options
        .dpi_y
        .or(dpi_x)
        .filter(|d| d.is_finite() && *d > 0.0);
    let has_dpi = dpi_x.is_some() && dpi_y.is_some();

    let mut entries_per_ifd = 10usize;
    if has_dpi {
        entries_per_ifd += 3;
    }
    if options.has_alpha {
        entries_per_ifd += 1;
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());

    for (frame_index, bitmap) in frames.iter().enumerate() {
        if bitmap.width == 0 || bitmap.height == 0 {
            return None;
        }
        let pixel_count = (bitmap.width as usize).checked_mul(bitmap.height as usize)?;
        if bitmap.pixels.len() < pixel_count.checked_mul(4)? {
            return None;
        }
        let strip_bytes = u32::try_from(pixel_count.checked_mul(samples)?).ok()?;
        let ifd_at = out.len();
        let data_at = ifd_at + 2 + entries_per_ifd * 12 + 4;
        let bits_at = data_at;
        let mut cursor = bits_at + samples * 2;
        let xres_at = cursor;
        if has_dpi {
            cursor += 8;
        }
        let yres_at = cursor;
        if has_dpi {
            cursor += 8;
        }
        let pixels_at = cursor;
        let next_ifd_offset = if frame_index + 1 < frames.len() {
            let end = pixels_at.checked_add(strip_bytes as usize)?;
            // Keep subsequent IFDs 2-byte aligned per TIFF 6.0.
            u32::try_from(end.next_multiple_of(2)).ok()?
        } else {
            0u32
        };

        out.extend_from_slice(&(entries_per_ifd as u16).to_le_bytes());
        let mut entry = |tag_id: u16, kind: u16, count: u32, value: u32| {
            out.extend_from_slice(&tag_id.to_le_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        };
        // Tags must be written in strictly ascending numeric order.
        entry(tag::WIDTH, tag::TYPE_LONG, 1, bitmap.width);
        entry(tag::HEIGHT, tag::TYPE_LONG, 1, bitmap.height);
        entry(
            tag::BITS_PER_SAMPLE,
            tag::TYPE_SHORT,
            samples as u32,
            u32::try_from(bits_at).ok()?,
        );
        entry(tag::COMPRESSION, tag::TYPE_SHORT, 1, 1);
        entry(tag::PHOTOMETRIC, tag::TYPE_SHORT, 1, 2);
        entry(
            tag::STRIP_OFFSETS,
            tag::TYPE_LONG,
            1,
            u32::try_from(pixels_at).ok()?,
        );
        entry(tag::SAMPLES_PER_PIXEL, tag::TYPE_SHORT, 1, samples as u32);
        entry(tag::ROWS_PER_STRIP, tag::TYPE_LONG, 1, bitmap.height);
        entry(tag::STRIP_BYTE_COUNTS, tag::TYPE_LONG, 1, strip_bytes);
        if has_dpi {
            entry(
                tag::X_RESOLUTION,
                tag::TYPE_RATIONAL,
                1,
                u32::try_from(xres_at).ok()?,
            );
            entry(
                tag::Y_RESOLUTION,
                tag::TYPE_RATIONAL,
                1,
                u32::try_from(yres_at).ok()?,
            );
        }
        entry(tag::PLANAR_CONFIGURATION, tag::TYPE_SHORT, 1, 1);
        if has_dpi {
            entry(tag::RESOLUTION_UNIT, tag::TYPE_SHORT, 1, 2);
        }
        if options.has_alpha {
            entry(tag::EXTRA_SAMPLES, tag::TYPE_SHORT, 1, 2);
        }
        out.extend_from_slice(&next_ifd_offset.to_le_bytes());

        debug_assert_eq!(out.len(), bits_at);
        for _ in 0..samples {
            out.extend_from_slice(&8u16.to_le_bytes());
        }
        if let (Some(dx), Some(dy)) = (dpi_x, dpi_y) {
            debug_assert_eq!(out.len(), xres_at);
            out.extend_from_slice(&((dx * 10_000.0).round() as u32).to_le_bytes());
            out.extend_from_slice(&10_000u32.to_le_bytes());
            debug_assert_eq!(out.len(), yres_at);
            out.extend_from_slice(&((dy * 10_000.0).round() as u32).to_le_bytes());
            out.extend_from_slice(&10_000u32.to_le_bytes());
        }
        debug_assert_eq!(out.len(), pixels_at);
        if options.has_alpha {
            out.extend_from_slice(&bitmap.pixels[..pixel_count * 4]);
        } else {
            out.reserve(pixel_count * 3);
            for p in bitmap.pixels[..pixel_count * 4].as_chunks::<4>().0 {
                out.extend_from_slice(&p[..3]);
            }
        }
        if next_ifd_offset != 0 && out.len() % 2 != 0 {
            out.push(0);
        }
    }
    Some(out)
}

struct TiffReader<'a> {
    bytes: &'a [u8],
    big_endian: bool,
}

impl<'a> TiffReader<'a> {
    fn new(bytes: &'a [u8]) -> Option<Self> {
        let big_endian = if bytes.starts_with(b"II") {
            false
        } else if bytes.starts_with(b"MM") {
            true
        } else {
            return None;
        };
        let reader = Self { bytes, big_endian };
        (reader.u16_at(2)? == 42).then_some(reader)
    }

    fn u16_at(&self, at: usize) -> Option<u16> {
        let raw: [u8; 2] = self.bytes.get(at..at + 2)?.try_into().ok()?;
        Some(if self.big_endian {
            u16::from_be_bytes(raw)
        } else {
            u16::from_le_bytes(raw)
        })
    }

    fn u32_at(&self, at: usize) -> Option<u32> {
        let raw: [u8; 4] = self.bytes.get(at..at + 4)?.try_into().ok()?;
        Some(if self.big_endian {
            u32::from_be_bytes(raw)
        } else {
            u32::from_le_bytes(raw)
        })
    }

    fn rational_at(&self, at: usize) -> Option<f64> {
        let num = self.u32_at(at)?;
        let den = self.u32_at(at + 4)?;
        (den != 0).then(|| f64::from(num) / f64::from(den))
    }

    fn ifd_entries(&self, ifd: usize) -> Option<(Vec<TiffEntry>, usize)> {
        let count = self.u16_at(ifd)? as usize;
        let next_pos = ifd.checked_add(2)?.checked_add(count.checked_mul(12)?)?;
        let next = self.u32_at(next_pos)? as usize;
        let mut entries = Vec::with_capacity(count);
        for i in 0..count {
            let at = ifd + 2 + i * 12;
            entries.push(TiffEntry {
                tag: self.u16_at(at)?,
                kind: self.u16_at(at + 2)?,
                count: self.u32_at(at + 4)?,
                value_offset: at + 8,
            });
        }
        Some((entries, next))
    }

    fn entry_u32_values(&self, entry: TiffEntry) -> Option<Vec<u32>> {
        let count = entry.count as usize;
        if count == 0 || count > 65_536 {
            return None;
        }
        match entry.kind {
            tag::TYPE_SHORT => {
                let start = if count <= 2 {
                    entry.value_offset
                } else {
                    self.u32_at(entry.value_offset)? as usize
                };
                let mut out = Vec::with_capacity(count);
                for i in 0..count {
                    out.push(u32::from(self.u16_at(start + i * 2)?));
                }
                Some(out)
            }
            tag::TYPE_LONG => {
                let start = if count == 1 {
                    entry.value_offset
                } else {
                    self.u32_at(entry.value_offset)? as usize
                };
                let mut out = Vec::with_capacity(count);
                for i in 0..count {
                    out.push(self.u32_at(start + i * 4)?);
                }
                Some(out)
            }
            _ => None,
        }
    }

    fn entry_scalar(&self, entry: TiffEntry) -> Option<u32> {
        match entry.kind {
            tag::TYPE_SHORT => Some(u32::from(self.u16_at(entry.value_offset)?)),
            tag::TYPE_LONG => self.u32_at(entry.value_offset),
            _ => None,
        }
    }

    fn entry_rational(&self, entry: TiffEntry) -> Option<f64> {
        if entry.kind != tag::TYPE_RATIONAL || entry.count == 0 {
            return None;
        }
        let offset = self.u32_at(entry.value_offset)? as usize;
        self.rational_at(offset)
    }
}

#[derive(Clone, Copy)]
struct TiffEntry {
    tag: u16,
    kind: u16,
    count: u32,
    value_offset: usize,
}

fn tiff_ifd_offsets(bytes: &[u8]) -> Vec<usize> {
    let Some(reader) = TiffReader::new(bytes) else {
        return Vec::new();
    };
    let Some(mut ifd) = reader.u32_at(4).map(|v| v as usize) else {
        return Vec::new();
    };
    let mut offsets = Vec::new();
    while ifd != 0 && offsets.len() < 1024 {
        if offsets.contains(&ifd) {
            break;
        }
        let Some((entries, next)) = reader.ifd_entries(ifd) else {
            break;
        };
        let has_dims = entries.iter().any(|e| e.tag == tag::WIDTH)
            && entries.iter().any(|e| e.tag == tag::HEIGHT);
        if !has_dims {
            break;
        }
        offsets.push(ifd);
        ifd = next;
    }
    offsets
}

fn inspect_tiff(bytes: &[u8], index: usize) -> Option<ImageInfo> {
    let reader = TiffReader::new(bytes)?;
    let ifd = *tiff_ifd_offsets(bytes).get(index)?;
    let (entries, _) = reader.ifd_entries(ifd)?;
    let find = |wanted: u16| entries.iter().find(|e| e.tag == wanted).copied();
    let scalar = |wanted: u16| find(wanted).and_then(|e| reader.entry_scalar(e));

    let width = scalar(tag::WIDTH)?;
    let height = scalar(tag::HEIGHT)?;
    if width == 0 || height == 0 {
        return None;
    }
    let samples = scalar(tag::SAMPLES_PER_PIXEL).unwrap_or(1);
    let photometric = scalar(tag::PHOTOMETRIC).unwrap_or(2);
    let depth = find(tag::BITS_PER_SAMPLE)
        .and_then(|e| reader.entry_u32_values(e))
        .and_then(|v| v.first().copied())
        .unwrap_or(8);
    let color_model = match photometric {
        0 | 1 => ColorModel::Gray,
        5 => ColorModel::Cmyk,
        _ => ColorModel::Rgb,
    };
    let has_alpha = find(tag::EXTRA_SAMPLES).is_some()
        || match color_model {
            ColorModel::Gray => samples >= 2,
            ColorModel::Rgb => samples >= 4,
            ColorModel::Cmyk => samples >= 5,
        };
    let orientation = scalar(tag::ORIENTATION)
        .filter(|&o| (1..=8).contains(&o))
        .unwrap_or(1);
    let res_unit = scalar(tag::RESOLUTION_UNIT).unwrap_or(2);
    let scale = match res_unit {
        2 => Some(1.0),
        3 => Some(2.54),
        _ => None,
    };
    let dpi_x = scale.and_then(|s| {
        find(tag::X_RESOLUTION)
            .and_then(|e| reader.entry_rational(e))
            .filter(|v| *v > 0.0)
            .map(|v| v * s)
    });
    let dpi_y = scale.and_then(|s| {
        find(tag::Y_RESOLUTION)
            .and_then(|e| reader.entry_rational(e))
            .filter(|v| *v > 0.0)
            .map(|v| v * s)
    });

    Some(ImageInfo {
        format: ImageFormat::Tiff,
        width,
        height,
        depth,
        has_alpha,
        color_model,
        orientation,
        dpi_x,
        dpi_y,
        is_indexed: photometric == 3,
    })
}

/// An uncompressed TIFF (little- or big-endian, single- or multi-strip).
fn tiff_at(bytes: &[u8], index: usize) -> Option<Bitmap> {
    let reader = TiffReader::new(bytes)?;
    let ifd = *tiff_ifd_offsets(bytes).get(index)?;
    let (entries, _) = reader.ifd_entries(ifd)?;
    let find = |wanted: u16| entries.iter().find(|e| e.tag == wanted).copied();
    let scalar = |wanted: u16| find(wanted).and_then(|e| reader.entry_scalar(e));

    let width = scalar(tag::WIDTH)?;
    let height = scalar(tag::HEIGHT)?;
    if width == 0 || height == 0 {
        return None;
    }
    let samples = scalar(tag::SAMPLES_PER_PIXEL).unwrap_or(1);
    let compression = scalar(tag::COMPRESSION).unwrap_or(1);
    let planar = scalar(tag::PLANAR_CONFIGURATION).unwrap_or(1);
    let photometric = scalar(tag::PHOTOMETRIC).unwrap_or(2);
    if compression != 1 || planar != 1 || !matches!(samples, 1..=4) {
        return None;
    }
    let bits = find(tag::BITS_PER_SAMPLE).and_then(|e| reader.entry_u32_values(e))?;
    if bits.len() < samples as usize || !bits.iter().all(|&b| b == 8) {
        return None;
    }

    let rows_per_strip = scalar(tag::ROWS_PER_STRIP).unwrap_or(height).max(1) as usize;
    let strip_offsets = find(tag::STRIP_OFFSETS).and_then(|e| reader.entry_u32_values(e))?;
    if strip_offsets.is_empty() {
        return None;
    }

    let source_bytes_per_pixel = samples as usize;
    let stride = (width as usize).checked_mul(source_bytes_per_pixel)?;
    let mut out = Bitmap::new(width, height);
    let mut row = 0usize;
    let total_rows = height as usize;
    for &strip_offset in &strip_offsets {
        if row >= total_rows {
            break;
        }
        let strip_rows = rows_per_strip.min(total_rows - row);
        for local_row in 0..strip_rows {
            let start = (strip_offset as usize).checked_add(local_row.checked_mul(stride)?)?;
            let source = bytes.get(start..start + stride)?;
            let destination = (row + local_row) * out.bytes_per_row();
            for x in 0..width as usize {
                let p = &source[x * source_bytes_per_pixel..];
                let rgba = match source_bytes_per_pixel {
                    1 => {
                        let g = if photometric == 0 { 255 - p[0] } else { p[0] };
                        [g, g, g, 0xff]
                    }
                    2 => {
                        let g = if photometric == 0 { 255 - p[0] } else { p[0] };
                        [g, g, g, p[1]]
                    }
                    3 => [p[0], p[1], p[2], 0xff],
                    4 => [p[0], p[1], p[2], p[3]],
                    _ => unreachable!(),
                };
                out.pixels[destination + x * 4..destination + x * 4 + 4].copy_from_slice(&rgba);
            }
        }
        row += strip_rows;
    }
    (row == total_rows).then_some(out)
}

// zlib's one-shot deflate/inflate: the same copy of the library the guest's own
// zlib imports are forwarded to, reached here by name rather than through a slot.
#[link(name = "z")]
unsafe extern "C" {
    fn uncompress(
        dest: *mut u8,
        dest_len: *mut std::ffi::c_ulong,
        source: *const u8,
        source_len: std::ffi::c_ulong,
    ) -> std::ffi::c_int;
    fn compressBound(source_len: std::ffi::c_ulong) -> std::ffi::c_ulong;
    fn compress2(
        dest: *mut u8,
        dest_len: *mut std::ffi::c_ulong,
        source: *const u8,
        source_len: std::ffi::c_ulong,
        level: std::ffi::c_int,
    ) -> std::ffi::c_int;
}

fn deflate_zlib(source: &[u8]) -> Option<Vec<u8>> {
    const Z_OK: std::ffi::c_int = 0;
    const Z_DEFAULT_COMPRESSION: std::ffi::c_int = -1;
    let bound = unsafe { compressBound(source.len() as std::ffi::c_ulong) } as usize;
    let mut out = vec![0u8; bound.max(16)];
    let mut length = out.len() as std::ffi::c_ulong;
    // SAFETY: both buffers are live and their lengths match the arguments.
    let status = unsafe {
        compress2(
            out.as_mut_ptr(),
            &mut length,
            source.as_ptr(),
            source.len() as std::ffi::c_ulong,
            Z_DEFAULT_COMPRESSION,
        )
    };
    if status != Z_OK {
        return None;
    }
    out.truncate(length as usize);
    Some(out)
}

/// A whole zlib stream inflated, for data whose inflated size is not known
/// up front: the one-shot call is retried with a larger buffer until it fits.
pub(crate) fn inflate(source: &[u8]) -> Option<Vec<u8>> {
    const Z_OK: std::ffi::c_int = 0;
    const Z_BUF_ERROR: std::ffi::c_int = -5;
    let mut capacity = source.len().saturating_mul(4).max(1024);
    loop {
        let mut out = vec![0u8; capacity];
        let mut length = capacity as std::ffi::c_ulong;
        // SAFETY: both buffers are live and their lengths are the ones passed.
        let status = unsafe {
            uncompress(
                out.as_mut_ptr(),
                &mut length,
                source.as_ptr(),
                source.len() as std::ffi::c_ulong,
            )
        };
        match status {
            Z_OK => {
                out.truncate(length as usize);
                return Some(out);
            }
            // Short of room only when the buffer was filled; otherwise the
            // input ran out, which more room does not fix.
            Z_BUF_ERROR if length as usize == capacity && capacity < 256 << 20 => capacity *= 4,
            _ => return None,
        }
    }
}

const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

fn be32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// `IHDR`, which is everything the rest of the decoder branches on.
struct PngHeader {
    width: u32,
    height: u32,
    depth: u8,
    colour: u8,
    interlace: u8,
}

impl PngHeader {
    /// Samples per pixel for this colour type, or `None` for one that is not a
    /// colour type at all.
    fn channels(&self) -> Option<usize> {
        match self.colour {
            0 => Some(1),
            2 => Some(3),
            3 => Some(1),
            4 => Some(2),
            6 => Some(4),
            _ => None,
        }
    }
}

fn crc32_ieee(parts: &[&[u8]]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for part in parts {
        for &byte in *part {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32_ieee(&[kind, data]).to_be_bytes());
}

fn inspect_png(bytes: &[u8]) -> Option<ImageInfo> {
    if !bytes.starts_with(PNG_SIGNATURE) {
        return None;
    }
    let mut header = None;
    let mut has_trns = false;
    let mut has_idat = false;
    let mut dpi_x = None;
    let mut dpi_y = None;

    let mut at = PNG_SIGNATURE.len();
    while at + 8 <= bytes.len() {
        let length = be32(bytes, at)? as usize;
        let kind = bytes.get(at + 4..at + 8)?;
        let data = bytes.get(at + 8..at + 8 + length)?;
        match kind {
            b"IHDR" if length >= 13 => {
                header = Some(PngHeader {
                    width: be32(data, 0)?,
                    height: be32(data, 4)?,
                    depth: *data.get(8)?,
                    colour: *data.get(9)?,
                    interlace: *data.get(12)?,
                });
            }
            b"tRNS" => has_trns = true,
            b"pHYs" if length == 9 && data[8] == 1 => {
                let px = be32(data, 0)?;
                let py = be32(data, 4)?;
                if px > 0 {
                    dpi_x = Some(f64::from(px) * 0.0254);
                }
                if py > 0 {
                    dpi_y = Some(f64::from(py) * 0.0254);
                }
            }
            b"IDAT" if length > 0 => has_idat = true,
            b"IEND" => break,
            _ => {}
        }
        at = at.checked_add(12)?.checked_add(length)?;
    }

    let header = header?;
    let depth = header.depth as usize;
    let depth_allowed = match header.colour {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        2 | 4 | 6 => matches!(depth, 8 | 16),
        _ => false,
    };
    if !depth_allowed || header.width == 0 || header.height == 0 || !has_idat {
        return None;
    }
    let color_model = match header.colour {
        0 | 4 => ColorModel::Gray,
        _ => ColorModel::Rgb,
    };
    let has_alpha = matches!(header.colour, 4 | 6) || has_trns;
    Some(ImageInfo {
        format: ImageFormat::Png,
        width: header.width,
        height: header.height,
        depth: header.depth as u32,
        has_alpha,
        color_model,
        orientation: 1,
        dpi_x,
        dpi_y,
        is_indexed: header.colour == 3,
    })
}

fn encode_png(bitmap: &Bitmap, options: &EncodeOptions) -> Option<Vec<u8>> {
    if bitmap.width == 0 || bitmap.height == 0 {
        return None;
    }
    let width = bitmap.width as usize;
    let height = bitmap.height as usize;
    let pixel_count = width.checked_mul(height)?;
    if bitmap.pixels.len() < pixel_count.checked_mul(4)? {
        return None;
    }
    let (colour_type, bpp) = if options.has_alpha {
        (6u8, 4usize)
    } else {
        (2u8, 3usize)
    };
    let stride = width.checked_mul(bpp)?;
    let mut raw = Vec::with_capacity((stride + 1).checked_mul(height)?);
    let mut row_buf = vec![0u8; stride];
    for y in 0..height {
        let src = &bitmap.pixels[y * width * 4..(y + 1) * width * 4];
        if options.has_alpha {
            row_buf.copy_from_slice(src);
        } else {
            for (x, p) in src.as_chunks::<4>().0.iter().enumerate() {
                row_buf[x * 3] = p[0];
                row_buf[x * 3 + 1] = p[1];
                row_buf[x * 3 + 2] = p[2];
            }
        }
        // Filter type 1 (Sub): lossless and predicts horizontal runs cleanly.
        raw.push(1);
        for i in 0..stride {
            let left = if i >= bpp { row_buf[i - bpp] } else { 0 };
            raw.push(row_buf[i].wrapping_sub(left));
        }
    }
    let compressed = deflate_zlib(&raw)?;

    let mut out = Vec::with_capacity(64 + compressed.len());
    out.extend_from_slice(PNG_SIGNATURE);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&bitmap.width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&bitmap.height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = colour_type;
    write_png_chunk(&mut out, b"IHDR", &ihdr);

    if let Some(dx) = options.dpi_x.filter(|d| d.is_finite() && *d > 0.0) {
        let dy = options
            .dpi_y
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or(dx);
        let mut phys = [0u8; 9];
        phys[0..4].copy_from_slice(&((dx / 0.0254).round() as u32).to_be_bytes());
        phys[4..8].copy_from_slice(&((dy / 0.0254).round() as u32).to_be_bytes());
        phys[8] = 1;
        write_png_chunk(&mut out, b"pHYs", &phys);
    }

    write_png_chunk(&mut out, b"IDAT", &compressed);
    write_png_chunk(&mut out, b"IEND", &[]);
    Some(out)
}

/// A non-interlaced PNG of any bit depth, each sample scaled to eight bits as
/// drawing into an eight-bit context does.
///
/// Adam7 is declined rather than approximated: an interlaced file read as if
/// it were not is seven overlapping thumbnails.
fn png(bytes: &[u8]) -> Option<Bitmap> {
    let mut header = None;
    let mut palette: &[u8] = &[];
    let mut transparency: &[u8] = &[];
    let mut deflated: Vec<u8> = Vec::new();

    let mut at = PNG_SIGNATURE.len();
    while at + 8 <= bytes.len() {
        let length = be32(bytes, at)? as usize;
        let kind = bytes.get(at + 4..at + 8)?;
        let data = bytes.get(at + 8..at + 8 + length)?;
        match kind {
            b"IHDR" => {
                header = Some(PngHeader {
                    width: be32(data, 0)?,
                    height: be32(data, 4)?,
                    depth: *data.get(8)?,
                    colour: *data.get(9)?,
                    interlace: *data.get(12)?,
                })
            }
            b"PLTE" => palette = data,
            b"tRNS" => transparency = data,
            b"IDAT" => deflated.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        // Length, type, data, then a four-byte CRC this decoder does not check:
        // a corrupt icon is not a threat model, and a file that fails to
        // inflate is refused below anyway.
        at += 12 + length;
    }

    let header = header?;
    let depth = header.depth as usize;
    let depth_allowed = match header.colour {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        _ => matches!(depth, 8 | 16),
    };
    if !depth_allowed || header.interlace != 0 || header.width == 0 || header.height == 0 {
        return None;
    }
    let channels = header.channels()?;
    let width = header.width as usize;
    let height = header.height as usize;
    let stride = width.checked_mul(channels * depth)?.div_ceil(8);
    // The filters predict from the previous whole pixel, or the previous
    // byte when a pixel is smaller than one.
    let filter_unit = (channels * depth / 8).max(1);

    // Every row is one filter byte followed by its samples, so the inflated
    // size is known exactly - which is what lets this use the one-shot
    // `uncompress` instead of driving a stream.
    let mut raw = vec![0u8; (stride + 1).checked_mul(height)?];
    let mut produced = raw.len() as std::ffi::c_ulong;
    // SAFETY: `raw` has room for `produced` bytes and `deflated` is that many
    // valid bytes of input.
    let status = unsafe {
        uncompress(
            raw.as_mut_ptr(),
            &mut produced,
            deflated.as_ptr(),
            deflated.len() as std::ffi::c_ulong,
        )
    };
    if status != 0 || produced as usize != raw.len() {
        return None;
    }

    // A sample as stored, and as eight bits.
    let max = (1u32 << depth) - 1;
    let sample_at = |row: &[u8], index: usize| -> u32 {
        match depth {
            16 => u16::from_be_bytes([row[index * 2], row[index * 2 + 1]]) as u32,
            8 => row[index] as u32,
            _ => {
                let bit = index * depth;
                (row[bit / 8] as u32 >> (8 - depth - bit % 8)) & max
            }
        }
    };
    let scale = |value: u32| ((value * 255 + max / 2) / max) as u8;
    // `tRNS` for grey and RGB is one colour, at the image's own depth, that
    // is fully transparent.
    let transparent: Vec<u32> = match header.colour {
        0 | 2 => transparency
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_be_bytes(*pair) as u32)
            .collect(),
        _ => Vec::new(),
    };

    let mut out = Bitmap::new(header.width, header.height);
    let mut previous = vec![0u8; stride];
    let mut row = vec![0u8; stride];
    let mut samples = vec![0u32; channels];
    for y in 0..height {
        let start = y * (stride + 1);
        let filter = raw[start];
        row.copy_from_slice(&raw[start + 1..start + 1 + stride]);
        unfilter(filter, &mut row, &previous, filter_unit)?;
        let destination = y * out.bytes_per_row();
        for x in 0..width {
            for (channel, sample) in samples.iter_mut().enumerate() {
                *sample = sample_at(&row, x * channels + channel);
            }
            let keyed = !transparent.is_empty() && samples[..] == transparent[..channels];
            let opaque = match keyed {
                true => 0,
                false => 0xff,
            };
            let rgba = match header.colour {
                0 => {
                    let grey = scale(samples[0]);
                    [grey, grey, grey, opaque]
                }
                2 => [
                    scale(samples[0]),
                    scale(samples[1]),
                    scale(samples[2]),
                    opaque,
                ],
                3 => {
                    let index = samples[0] as usize;
                    let entry = palette.get(index * 3..index * 3 + 3)?;
                    let alpha = transparency.get(index).copied().unwrap_or(0xff);
                    [entry[0], entry[1], entry[2], alpha]
                }
                4 => {
                    let grey = scale(samples[0]);
                    [grey, grey, grey, scale(samples[1])]
                }
                _ => [
                    scale(samples[0]),
                    scale(samples[1]),
                    scale(samples[2]),
                    scale(samples[3]),
                ],
            };
            out.pixels[destination + x * 4..destination + x * 4 + 4].copy_from_slice(&rgba);
        }
        std::mem::swap(&mut previous, &mut row);
    }
    Some(out)
}

/// Undo one row's filter, given the row above it already undone.
///
/// The filters predict from the byte to the left, the byte above and the byte
/// diagonally above-left; outside the image each of those reads as zero, which
/// is what the first row and the first pixel of every row rely on.
fn unfilter(filter: u8, row: &mut [u8], previous: &[u8], unit: usize) -> Option<()> {
    for i in 0..row.len() {
        let left = match i >= unit {
            true => row[i - unit] as i32,
            false => 0,
        };
        let above = previous.get(i).copied().unwrap_or(0) as i32;
        let diagonal = match i >= unit {
            true => previous.get(i - unit).copied().unwrap_or(0) as i32,
            false => 0,
        };
        let predicted = match filter {
            0 => 0,
            1 => left,
            2 => above,
            3 => (left + above) / 2,
            4 => paeth(left, above, diagonal),
            _ => return None,
        };
        row[i] = (row[i] as i32).wrapping_add(predicted) as u8;
    }
    Some(())
}

fn paeth(left: i32, above: i32, diagonal: i32) -> i32 {
    let estimate = left + above - diagonal;
    let (dl, da, dd) = (
        (estimate - left).abs(),
        (estimate - above).abs(),
        (estimate - diagonal).abs(),
    );
    if dl <= da && dl <= dd {
        left
    } else if da <= dd {
        above
    } else {
        diagonal
    }
}

/// The classic entries: a 24-bit image, the 8-bit mask that goes with it, and
/// the side both are.
///
/// An `.icns` with none of the PNG entries is not old enough to be rare -
/// Subnautica's is exactly this and nothing else - so these are read rather
/// than skipped past.
const CLASSIC: &[(&[u8; 4], &[u8; 4], u32)] = &[
    (b"is32", b"s8mk", 16),
    (b"il32", b"l8mk", 32),
    (b"ih32", b"h8mk", 48),
    (b"it32", b"t8mk", 128),
];

/// The straight ARGB entries, which carry their own alpha.
const ARGB: &[(&[u8; 4], u32)] = &[(b"ic04", 16), (b"ic05", 32)];

/// The largest representation worth taking out of an `.icns`.
///
/// A window icon is scaled by the window server from whatever it is given, and
/// the 1024-pixel entry a modern bundle carries is four megabytes to hand over
/// for something drawn at 128.
const ICON_SIDE_LIMIT: u32 = 512;

/// One representation inside an `.icns`, before it is decoded.
///
/// Chosen by side and decoded afterwards rather than the other way round: a
/// bundle may carry ten of these, and decoding all of them to compare sizes
/// would inflate a megabyte of PNG to throw nine tenths of it away.
enum Rep<'a> {
    Png(&'a [u8]),
    Classic {
        data: &'a [u8],
        mask: Option<&'a [u8]>,
        side: u32,
        leading_header: bool,
    },
    Argb(&'a [u8], u32),
}

fn inspect_icns(bytes: &[u8]) -> Option<ImageInfo> {
    if !bytes.starts_with(b"icns") || bytes.len() < 8 {
        return None;
    }
    let mut sides: Vec<u32> = Vec::new();
    let mut at = 8usize;
    while at + 8 <= bytes.len() {
        let kind: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
        let length = be32(bytes, at + 4)? as usize;
        if length < 8 {
            break;
        }
        if let Some(data) = bytes.get(at + 8..at + length) {
            if data.starts_with(PNG_SIGNATURE)
                && let Some(side) = be32(data, 16)
                && side > 0
            {
                sides.push(side);
            } else if let Some((_, _, side)) = CLASSIC.iter().find(|(t, ..)| *t == &kind) {
                sides.push(*side);
            } else if let Some((_, side)) = ARGB.iter().find(|(t, _)| *t == &kind)
                && data.starts_with(b"ARGB")
            {
                sides.push(*side);
            }
        }
        at = at.checked_add(length)?;
    }
    let best = sides
        .iter()
        .copied()
        .filter(|&side| side <= ICON_SIDE_LIMIT)
        .max()
        .or_else(|| sides.iter().copied().min())?;
    Some(ImageInfo {
        format: ImageFormat::Icns,
        width: best,
        height: best,
        depth: 8,
        has_alpha: true,
        color_model: ColorModel::Rgb,
        orientation: 1,
        dpi_x: None,
        dpi_y: None,
        is_indexed: false,
    })
}

/// The `.icns` representation nearest [`ICON_SIDE_LIMIT`] from below, or the
/// smallest one when every entry is larger.
fn icns(bytes: &[u8]) -> Option<Bitmap> {
    let mut entries: Vec<([u8; 4], &[u8])> = Vec::new();
    let mut at = 8;
    while at + 8 <= bytes.len() {
        let kind: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
        let length = be32(bytes, at + 4)? as usize;
        if length < 8 {
            break;
        }
        if let Some(data) = bytes.get(at + 8..at + length) {
            entries.push((kind, data));
        }
        at += length;
    }
    let entry = |wanted: &[u8; 4]| {
        entries
            .iter()
            .find(|(kind, _)| kind == wanted)
            .map(|(_, data)| *data)
    };

    let mut reps: Vec<(u32, Rep)> = Vec::new();
    for (kind, data) in &entries {
        if data.starts_with(PNG_SIGNATURE)
            && let Some(side) = be32(data, 16)
        {
            reps.push((side, Rep::Png(data)));
            continue;
        }
        if let Some((_, mask, side)) = CLASSIC.iter().find(|(t, ..)| *t == kind) {
            reps.push((
                *side,
                Rep::Classic {
                    data,
                    mask: entry(mask),
                    side: *side,
                    leading_header: kind == b"it32",
                },
            ));
            continue;
        }
        if let Some((_, side)) = ARGB.iter().find(|(t, _)| *t == kind)
            && let Some(planes) = data.strip_prefix(b"ARGB")
        {
            reps.push((*side, Rep::Argb(planes, *side)));
        }
    }

    let best = reps
        .iter()
        .filter(|(side, _)| *side <= ICON_SIDE_LIMIT)
        .max_by_key(|(side, _)| *side)
        .or_else(|| reps.iter().min_by_key(|(side, _)| *side))?;
    match &best.1 {
        Rep::Png(data) => png(data),
        Rep::Classic {
            data,
            mask,
            side,
            leading_header,
        } => classic(data, *mask, *side, *leading_header),
        Rep::Argb(data, side) => argb(data, *side),
    }
}

/// A 24-bit `.icns` entry and its separate mask.
///
/// The three colour planes are stored one after another in a single run-length
/// stream, so one unpack of `3 * pixels` bytes covers all of them. A missing
/// mask is opaque rather than an error: the mask is a separate entry and an
/// encoder is free to leave it out.
fn classic(data: &[u8], mask: Option<&[u8]>, side: u32, leading_header: bool) -> Option<Bitmap> {
    let pixels = (side as usize).checked_mul(side as usize)?;
    // The 128-pixel entry begins with four zero bytes that are not part of the
    // stream.
    let data = match leading_header && data.starts_with(&[0, 0, 0, 0]) {
        true => &data[4..],
        false => data,
    };
    let planes = match data.len() == pixels * 3 {
        true => data.to_vec(),
        false => unpack(data, pixels * 3)?,
    };

    let mut out = Bitmap::new(side, side);
    for i in 0..pixels {
        out.pixels[i * 4] = planes[i];
        out.pixels[i * 4 + 1] = planes[pixels + i];
        out.pixels[i * 4 + 2] = planes[pixels * 2 + i];
        out.pixels[i * 4 + 3] = mask.and_then(|m| m.get(i).copied()).unwrap_or(0xff);
    }
    Some(out)
}

/// An `ARGB` entry: four run-length planes, alpha first.
fn argb(data: &[u8], side: u32) -> Option<Bitmap> {
    let pixels = (side as usize).checked_mul(side as usize)?;
    let planes = unpack(data, pixels * 4)?;
    let mut out = Bitmap::new(side, side);
    for i in 0..pixels {
        out.pixels[i * 4] = planes[pixels + i];
        out.pixels[i * 4 + 1] = planes[pixels * 2 + i];
        out.pixels[i * 4 + 2] = planes[pixels * 3 + i];
        out.pixels[i * 4 + 3] = planes[i];
    }
    Some(out)
}

/// The `.icns` run-length encoding: a control byte with the high bit set is a
/// run of `control - 125` copies of the byte after it, and one without is
/// `control + 1` literal bytes.
fn unpack(mut data: &[u8], length: usize) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(length);
    while out.len() < length {
        let (&control, rest) = data.split_first()?;
        data = rest;
        if control & 0x80 != 0 {
            let (&value, rest) = data.split_first()?;
            data = rest;
            out.extend(std::iter::repeat_n(value, control as usize - 125));
        } else {
            let count = control as usize + 1;
            out.extend_from_slice(data.get(..count)?);
            data = &data[count..];
        }
    }
    out.truncate(length);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Bitmap {
        let mut bitmap = Bitmap::new(3, 2);
        for (i, byte) in bitmap.pixels.iter_mut().enumerate() {
            *byte = i as u8;
        }
        bitmap
    }

    /// The encoder and the decoder are each other's inverse, which is the whole
    /// claim: `-TIFFRepresentation` is a round trip through this pair, because
    /// the guest hands the bytes straight back to `NSBitmapImageRep`.
    #[test]
    fn a_tiff_round_trips() {
        let original = sample();
        let encoded = encode_tiff(&original);
        assert_eq!(decode(&encoded).as_ref(), Some(&original));
    }

    /// A BMP's rows are stored bottom-up when its height is positive, and the
    /// decoder has to put them back the other way.
    #[test]
    fn a_bottom_up_bmp_comes_back_the_right_way_up() {
        // Two rows of one pixel, 24-bit: each row is one pixel plus padding to
        // four bytes. The first row stored is the *bottom* one.
        let mut file = b"BM".to_vec();
        file.resize(10, 0);
        file.extend_from_slice(&54u32.to_le_bytes()); // pixel offset
        file.extend_from_slice(&40u32.to_le_bytes()); // header size
        file.extend_from_slice(&1i32.to_le_bytes()); // width
        file.extend_from_slice(&2i32.to_le_bytes()); // height, positive
        file.extend_from_slice(&1u16.to_le_bytes()); // planes
        file.extend_from_slice(&24u16.to_le_bytes()); // bits
        file.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
        file.resize(54, 0);
        // Bottom row blue, top row red - written bottom first.
        file.extend_from_slice(&[0xff, 0x00, 0x00, 0]);
        file.extend_from_slice(&[0x00, 0x00, 0xff, 0]);

        let decoded = decode(&file).expect("a 24-bit BMP");
        assert_eq!(decoded.width, 1);
        assert_eq!(decoded.height, 2);
        // Row 0 is the top row, which is the one stored last: red.
        assert_eq!(&decoded.pixels[0..4], &[0xff, 0x00, 0x00, 0xff]);
        assert_eq!(&decoded.pixels[4..8], &[0x00, 0x00, 0xff, 0xff]);
    }

    /// A top-down BMP says so with a negative height, and is not flipped twice.
    #[test]
    fn a_top_down_bmp_is_not_flipped() {
        let mut file = b"BM".to_vec();
        file.resize(10, 0);
        file.extend_from_slice(&54u32.to_le_bytes());
        file.extend_from_slice(&40u32.to_le_bytes());
        file.extend_from_slice(&1i32.to_le_bytes());
        file.extend_from_slice(&(-2i32).to_le_bytes());
        file.extend_from_slice(&1u16.to_le_bytes());
        file.extend_from_slice(&24u16.to_le_bytes());
        file.extend_from_slice(&0u32.to_le_bytes());
        file.resize(54, 0);
        file.extend_from_slice(&[0x00, 0x00, 0xff, 0]);
        file.extend_from_slice(&[0xff, 0x00, 0x00, 0]);

        let decoded = decode(&file).expect("a top-down BMP");
        assert_eq!(&decoded.pixels[0..4], &[0xff, 0x00, 0x00, 0xff]);
    }

    /// A zlib stream of one stored block, so a test can write a PNG without a
    /// compressor.
    fn stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01, 0x01];
        out.extend_from_slice(&(data.len() as u16).to_le_bytes());
        out.extend_from_slice(&(!(data.len() as u16)).to_le_bytes());
        out.extend_from_slice(data);
        let (mut a, mut b) = (1u32, 0u32);
        for byte in data {
            a = (a + *byte as u32) % 65521;
            b = (b + a) % 65521;
        }
        out.extend_from_slice(&((b << 16) | a).to_be_bytes());
        out
    }

    fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        // The CRC, which the decoder does not check.
        out.extend_from_slice(&[0; 4]);
        out
    }

    /// A PNG of `width * height` RGBA rows, each with the filter byte in front.
    fn png_file(width: u32, height: u32, colour: u8, rows: &[u8]) -> Vec<u8> {
        let mut header = width.to_be_bytes().to_vec();
        header.extend_from_slice(&height.to_be_bytes());
        header.extend_from_slice(&[8, colour, 0, 0, 0]);

        let mut file = PNG_SIGNATURE.to_vec();
        file.extend_from_slice(&chunk(b"IHDR", &header));
        file.extend_from_slice(&chunk(b"IDAT", &stored(rows)));
        file.extend_from_slice(&chunk(b"IEND", &[]));
        file
    }

    /// The unfiltering is the whole of a PNG decoder that can be wrong without
    /// failing, so the two rows here are filtered differently: `Sub` predicts
    /// from the pixel to the left and `Up` from the row above.
    #[test]
    fn a_filtered_png_comes_back_unfiltered() {
        let rows = [
            // Sub: red, then a delta of one per channel.
            1, 10, 20, 30, 40, 1, 1, 1, 1, //
            // Up: a delta of two per channel against the row above.
            2, 2, 2, 2, 2, 2, 2, 2, 2,
        ];
        let decoded = decode(&png_file(2, 2, 6, &rows)).expect("an RGBA PNG");
        assert_eq!(decoded.width, 2);
        assert_eq!(decoded.height, 2);
        assert_eq!(&decoded.pixels[0..8], &[10, 20, 30, 40, 11, 21, 31, 41]);
        assert_eq!(&decoded.pixels[8..16], &[12, 22, 32, 42, 13, 23, 33, 43]);
    }

    /// A colour type with no alpha channel is opaque rather than transparent,
    /// which is the difference between an icon and an empty rectangle.
    #[test]
    fn a_png_without_alpha_is_opaque() {
        let decoded = decode(&png_file(1, 1, 2, &[0, 1, 2, 3])).expect("an RGB PNG");
        assert_eq!(&decoded.pixels[..], &[1, 2, 3, 0xff]);
    }

    /// Sixteen-bit samples are rounded to eight bits, as drawing them into
    /// an eight-bit context does.
    #[test]
    fn a_sixteen_bit_png_is_rounded_to_eight_bits() {
        let mut file = png_file(
            1,
            1,
            6,
            &[0, 0xff, 0xff, 0x80, 0x80, 0x00, 0x7f, 0x12, 0x34],
        );
        file[24] = 16;
        let decoded = decode(&file).expect("a sixteen-bit RGBA PNG");
        assert_eq!(&decoded.pixels[..], &[0xff, 0x80, 0x00, 0x12]);
    }

    /// Below eight bits, samples are packed several to a byte, high bits first.
    #[test]
    fn a_two_bit_grey_png_unpacks_its_samples() {
        let mut file = png_file(4, 1, 0, &[0, 0b00_01_10_11]);
        file[24] = 2;
        let decoded = decode(&file).expect("a two-bit grey PNG");
        let greys: Vec<u8> = decoded.pixels.chunks(4).map(|p| p[0]).collect();
        assert_eq!(greys, [0x00, 0x55, 0xaa, 0xff]);
    }

    /// Adam7 would have to be reassembled, so it is declined - a decoder that
    /// ignored it would answer with a plausible wrong image.
    #[test]
    fn an_interlaced_png_is_declined() {
        let mut interlaced = png_file(1, 1, 6, &[0; 5]);
        interlaced[28] = 1;
        assert_eq!(decode(&interlaced), None);
    }

    fn icns_file(entries: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut body = Vec::new();
        for (kind, data) in entries {
            body.extend_from_slice(*kind);
            body.extend_from_slice(&(data.len() as u32 + 8).to_be_bytes());
            body.extend_from_slice(data);
        }
        let mut file = b"icns".to_vec();
        file.extend_from_slice(&(body.len() as u32 + 8).to_be_bytes());
        file.extend_from_slice(&body);
        file
    }

    /// The classic entries, which are all a bundle predating retina icons has:
    /// three colour planes in one run-length stream, and the alpha in a
    /// separate entry.
    #[test]
    fn a_classic_icns_entry_is_read_with_its_mask() {
        // Two runs of a hundred and twenty-eight per plane - the encoding's
        // longest run is a hundred and thirty - red, then green, then blue.
        let mut runs = Vec::new();
        for value in [0x10, 0x20, 0x30] {
            runs.extend_from_slice(&[128 + 125, value, 128 + 125, value]);
        }
        let icns = icns_file(&[(b"is32", runs), (b"s8mk", vec![0x40; 16 * 16])]);
        let decoded = decode(&icns).expect("a classic icns");
        assert_eq!((decoded.width, decoded.height), (16, 16));
        assert!(
            decoded
                .pixels
                .chunks(4)
                .all(|p| p == [0x10, 0x20, 0x30, 0x40])
        );
    }

    /// The entry a window wants is the largest one that is not extravagant: a
    /// bundle carrying a 1024-pixel icon is asking for four megabytes to draw
    /// something the window server will scale down anyway.
    #[test]
    fn the_largest_icns_entry_under_the_limit_wins() {
        let small = png_file(32, 32, 6, &vec![0; (32 * 4 + 1) * 32]);
        // Its pixels are never inflated, because its header is enough to rule
        // it out - which is the point of choosing before decoding.
        let large = png_file(1024, 1024, 6, &[]);
        let decoded =
            decode(&icns_file(&[(b"ic11", small), (b"ic10", large)])).expect("an icns of two PNGs");
        assert_eq!(decoded.width, 32);
    }

    /// A compression this module cannot read is declined rather than read as if
    /// it were not compressed.
    #[test]
    fn a_compressed_bmp_is_declined() {
        let mut file = b"BM".to_vec();
        file.resize(10, 0);
        file.extend_from_slice(&54u32.to_le_bytes());
        file.extend_from_slice(&40u32.to_le_bytes());
        file.extend_from_slice(&1i32.to_le_bytes());
        file.extend_from_slice(&1i32.to_le_bytes());
        file.extend_from_slice(&1u16.to_le_bytes());
        file.extend_from_slice(&24u16.to_le_bytes());
        // `BI_BITFIELDS`.
        file.extend_from_slice(&3u32.to_le_bytes());
        file.resize(64, 0);
        assert_eq!(decode(&file), None);
    }

    fn pattern_bitmap(width: u32, height: u32, with_alpha: bool) -> Bitmap {
        let mut bitmap = Bitmap::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let i = (y as usize * width as usize + x as usize) * 4;
                bitmap.pixels[i] = ((x * 37 + y * 13) & 0xff) as u8;
                bitmap.pixels[i + 1] = ((x * 11 + y * 53 + 40) & 0xff) as u8;
                bitmap.pixels[i + 2] = ((x * 71 + y * 29 + 80) & 0xff) as u8;
                bitmap.pixels[i + 3] = if with_alpha {
                    ((x * 19 + y * 41) & 0xff) as u8
                } else {
                    0xff
                };
            }
        }
        bitmap
    }

    #[test]
    fn png_round_trips_rgba_and_rgb_with_dpi() {
        let rgba = pattern_bitmap(9, 7, true);
        let opts = EncodeOptions {
            dpi_x: Some(144.0),
            dpi_y: Some(144.0),
            has_alpha: true,
            ..EncodeOptions::default()
        };
        let encoded =
            encode(ImageFormat::Png, std::slice::from_ref(&rgba), &opts).expect("encode RGBA PNG");
        assert_eq!(frame_count(&encoded), 1);
        let info = inspect_at(&encoded, 0).expect("inspect RGBA PNG");
        assert_eq!(info.format, ImageFormat::Png);
        assert_eq!((info.width, info.height, info.depth), (9, 7, 8));
        assert!(info.has_alpha);
        assert_eq!(info.color_model, ColorModel::Rgb);
        assert!((info.dpi_x.expect("dpi_x") - 144.0).abs() < 0.2);
        assert!((info.dpi_y.expect("dpi_y") - 144.0).abs() < 0.2);
        assert_eq!(decode(&encoded).as_ref(), Some(&rgba));

        let rgb = pattern_bitmap(5, 4, false);
        let rgb_opts = EncodeOptions {
            has_alpha: false,
            ..EncodeOptions::default()
        };
        let encoded_rgb = encode(ImageFormat::Png, std::slice::from_ref(&rgb), &rgb_opts)
            .expect("encode RGB PNG");
        let rgb_info = inspect_at(&encoded_rgb, 0).expect("inspect RGB PNG");
        assert!(!rgb_info.has_alpha);
        assert_eq!(decode(&encoded_rgb).as_ref(), Some(&rgb));
    }

    #[test]
    fn jpeg_round_trips_dimensions_colors_and_quality() {
        // Four solid 8x8 color blocks (red, green, blue, gray) so DCT quantization stays tight.
        let mut bitmap = Bitmap::new(16, 16);
        for y in 0..16u32 {
            for x in 0..16u32 {
                let color = match (x < 8, y < 8) {
                    (true, true) => [220, 30, 30, 255],
                    (false, true) => [30, 200, 40, 255],
                    (true, false) => [40, 60, 220, 255],
                    (false, false) => [180, 180, 180, 255],
                };
                let i = (y as usize * 16 + x as usize) * 4;
                bitmap.pixels[i..i + 4].copy_from_slice(&color);
            }
        }
        let high_opts = EncodeOptions {
            quality: 0.95,
            dpi_x: Some(300.0),
            dpi_y: Some(300.0),
            has_alpha: false,
        };
        let low_opts = EncodeOptions {
            quality: 0.15,
            ..high_opts
        };
        let high = encode(ImageFormat::Jpeg, std::slice::from_ref(&bitmap), &high_opts)
            .expect("high JPEG");
        let low =
            encode(ImageFormat::Jpeg, std::slice::from_ref(&bitmap), &low_opts).expect("low JPEG");
        assert!(high.len() > low.len());

        let info = inspect_at(&high, 0).expect("inspect JPEG");
        assert_eq!(info.format, ImageFormat::Jpeg);
        assert_eq!((info.width, info.height, info.depth), (16, 16, 8));
        assert!(!info.has_alpha);
        assert_eq!(info.color_model, ColorModel::Rgb);
        assert_eq!(info.dpi_x, Some(300.0));
        assert_eq!(info.dpi_y, Some(300.0));

        let decoded = decode(&high).expect("decode JPEG");
        assert_eq!((decoded.width, decoded.height), (16, 16));
        let check = |x: usize, y: usize, expected: [u8; 3]| {
            let p = &decoded.pixels[(y * 16 + x) * 4..];
            assert_eq!(p[3], 255);
            for c in 0..3 {
                assert!(
                    p[c].abs_diff(expected[c]) <= 12,
                    "pixel ({x},{y}) channel {c}: got {}, expected {}",
                    p[c],
                    expected[c]
                );
            }
        };
        check(4, 4, [220, 30, 30]);
        check(12, 4, [30, 200, 40]);
        check(4, 12, [40, 60, 220]);
        check(12, 12, [180, 180, 180]);
    }

    #[test]
    fn bmp_round_trips_24bit_and_32bit_with_dpi() {
        let rgb = pattern_bitmap(5, 3, false);
        let opts24 = EncodeOptions {
            dpi_x: Some(96.0),
            dpi_y: Some(96.0),
            has_alpha: false,
            ..EncodeOptions::default()
        };
        let enc24 =
            encode(ImageFormat::Bmp, std::slice::from_ref(&rgb), &opts24).expect("24-bit BMP");
        let info24 = inspect_at(&enc24, 0).expect("inspect 24-bit BMP");
        assert!(!info24.has_alpha);
        assert!((info24.dpi_x.expect("dpi_x") - 96.0).abs() < 0.2);
        assert_eq!(decode(&enc24).as_ref(), Some(&rgb));

        let rgba = pattern_bitmap(4, 3, true);
        let opts32 = EncodeOptions {
            has_alpha: true,
            ..EncodeOptions::default()
        };
        let enc32 =
            encode(ImageFormat::Bmp, std::slice::from_ref(&rgba), &opts32).expect("32-bit BMP");
        assert!(inspect_at(&enc32, 0).expect("inspect 32-bit BMP").has_alpha);
        assert_eq!(decode(&enc32).as_ref(), Some(&rgba));
    }

    #[test]
    fn gif_round_trips_multi_frame_and_transparency() {
        let mut frame0 = Bitmap::new(4, 3);
        for p in frame0.pixels.as_chunks_mut::<4>().0 {
            p.copy_from_slice(&[200, 40, 60, 255]);
        }
        frame0.pixels[0..4].copy_from_slice(&[0, 0, 0, 0]);
        let mut frame1 = Bitmap::new(4, 3);
        for p in frame1.pixels.as_chunks_mut::<4>().0 {
            p.copy_from_slice(&[30, 150, 210, 255]);
        }

        let encoded = encode(
            ImageFormat::Gif,
            &[frame0.clone(), frame1.clone()],
            &EncodeOptions::default(),
        )
        .expect("encode GIF");
        assert_eq!(frame_count(&encoded), 2);
        let info0 = inspect_at(&encoded, 0).expect("inspect frame 0");
        assert!(info0.is_indexed);
        assert!(info0.has_alpha);
        let dec0 = decode_at(&encoded, 0).expect("decode frame 0");
        assert_eq!(&dec0.pixels[0..4], &[0, 0, 0, 0]);
        assert_eq!(&dec0.pixels[4..8], &[200, 40, 60, 255]);
        let dec1 = decode_at(&encoded, 1).expect("decode frame 1");
        assert_eq!(&dec1.pixels[0..4], &[30, 150, 210, 255]);
    }

    #[test]
    fn tiff_round_trips_multi_page_and_dpi() {
        let page0 = pattern_bitmap(4, 3, true);
        let page1 = pattern_bitmap(3, 5, true);
        let opts = EncodeOptions {
            dpi_x: Some(200.0),
            dpi_y: Some(200.0),
            has_alpha: true,
            ..EncodeOptions::default()
        };
        let encoded =
            encode(ImageFormat::Tiff, &[page0.clone(), page1.clone()], &opts).expect("encode TIFF");
        assert_eq!(frame_count(&encoded), 2);
        let info0 = inspect_at(&encoded, 0).expect("inspect page 0");
        let info1 = inspect_at(&encoded, 1).expect("inspect page 1");
        assert_eq!((info0.width, info0.height), (4, 3));
        assert_eq!((info1.width, info1.height), (3, 5));
        assert!((info0.dpi_x.expect("dpi_x") - 200.0).abs() < 0.01);
        assert_eq!(decode_at(&encoded, 0).as_ref(), Some(&page0));
        assert_eq!(decode_at(&encoded, 1).as_ref(), Some(&page1));
    }

    #[test]
    fn webp_lossless_round_trips_single_pair_and_full_palettes() {
        // 1-color solid (1-symbol simple code).
        let mut solid = Bitmap::new(3, 2);
        for p in solid.pixels.as_chunks_mut::<4>().0 {
            p.copy_from_slice(&[12, 34, 56, 255]);
        }
        let enc_solid = encode(
            ImageFormat::WebP,
            std::slice::from_ref(&solid),
            &EncodeOptions {
                has_alpha: false,
                ..EncodeOptions::default()
            },
        )
        .expect("encode solid WebP");
        assert_eq!(decode(&enc_solid).as_ref(), Some(&solid));

        // 2-color unordered pair (exercises 2-symbol simple code ordering).
        let mut pair = Bitmap::new(4, 2);
        for (idx, p) in pair.pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let color = if idx % 2 == 0 {
                [240, 10, 200, 255]
            } else {
                [15, 220, 30, 128]
            };
            p.copy_from_slice(&color);
        }
        let enc_pair = encode(
            ImageFormat::WebP,
            std::slice::from_ref(&pair),
            &EncodeOptions::default(),
        )
        .expect("encode 2-color WebP");
        assert_eq!(decode(&enc_pair).as_ref(), Some(&pair));

        // Multi-color RGBA pattern (full 8-bit normal prefix codes).
        let full = pattern_bitmap(11, 7, true);
        let enc_full = encode(
            ImageFormat::WebP,
            std::slice::from_ref(&full),
            &EncodeOptions::default(),
        )
        .expect("encode full WebP");
        let info = inspect_at(&enc_full, 0).expect("inspect WebP");
        assert_eq!(info.format, ImageFormat::WebP);
        assert_eq!((info.width, info.height), (11, 7));
        assert!(info.has_alpha);
        assert_eq!(decode(&enc_full).as_ref(), Some(&full));
    }
}
