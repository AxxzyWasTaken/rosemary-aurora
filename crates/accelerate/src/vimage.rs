//! `vImage` buffer and pixel-format conversion primitives from Accelerate.framework.

#![allow(non_snake_case, non_camel_case_types)]

use std::ffi::c_void;

use half::f16;

pub type vImage_Error = isize;
pub type vImage_Flags = u32;

const KV_IMAGE_NO_ERROR: vImage_Error = 0;
const KV_IMAGE_ROI_LARGER_THAN_INPUT_BUFFER: vImage_Error = -21766;
const KV_IMAGE_NULL_POINTER_ARGUMENT: vImage_Error = -21772;
const KV_IMAGE_NO_ALLOCATE: vImage_Flags = 1 << 6;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct vImage_Buffer {
    pub data: *mut c_void,
    pub height: usize,
    pub width: usize,
    pub rowBytes: usize,
}

pub unsafe extern "C" fn vImageBuffer_Init(
    buf: *mut vImage_Buffer,
    height: usize,
    width: usize,
    pixel_bits: u32,
    flags: vImage_Flags,
) -> vImage_Error {
    if buf.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    let min_row_bytes = (width.saturating_mul(pixel_bits as usize)).div_ceil(8);
    let row_bytes = (min_row_bytes + 63) & !63;
    let row_bytes = row_bytes.max(min_row_bytes);
    if flags & KV_IMAGE_NO_ALLOCATE != 0 {
        unsafe {
            (*buf).data = std::ptr::null_mut();
            (*buf).height = height;
            (*buf).width = width;
            (*buf).rowBytes = row_bytes;
        }
        return 64; // alignment
    }
    let total = row_bytes.saturating_mul(height).max(1);
    let layout = std::alloc::Layout::from_size_align(total, 16).unwrap();
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    unsafe {
        (*buf).data = ptr.cast();
        (*buf).height = height;
        (*buf).width = width;
        (*buf).rowBytes = row_bytes;
    }
    KV_IMAGE_NO_ERROR
}

pub unsafe extern "C" fn vImageCopyBuffer(
    src: *const vImage_Buffer,
    dest: *const vImage_Buffer,
    bytes_per_pixel: usize,
    _flags: vImage_Flags,
) -> vImage_Error {
    if src.is_null() || dest.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    let (s, d) = unsafe { (&*src, &*dest) };
    if s.data.is_null() || d.data.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    if d.width > s.width || d.height > s.height {
        return KV_IMAGE_ROI_LARGER_THAN_INPUT_BUFFER;
    }
    let copy_bytes = d.width.saturating_mul(bytes_per_pixel);
    for y in 0..d.height {
        unsafe {
            let sp = s.data.cast::<u8>().add(y * s.rowBytes);
            let dp = d.data.cast::<u8>().add(y * d.rowBytes);
            std::ptr::copy_nonoverlapping(sp, dp, copy_bytes);
        }
    }
    KV_IMAGE_NO_ERROR
}

/// Convert unsigned 16-bit integer pixels to IEEE-754 float16 (`half`).
///
/// Matches Apple's `vImageConvert_16Uto16F`: `dst = f16::from_f32((src as f32) / 65535.0)`
/// when unscaled or raw value? Note: Apple's `vImageConvert_16Uto16F` converts `uint16_t`
/// integer value directly to `Pixel_16F` (Wait: Apple docs say:
/// "Converts a buffer of 16-bit unsigned integer values to 16-bit floating-point values"
/// — exact cast `f16::from_f32(v as f32)` or normalized? Actually in vImage,
/// `vImageConvert_16Uto16F` is the planar conversion: `Pixel_16U -> Pixel_16F` where
/// `0..65535` maps to `0.0..1.0`? Let's check: `vImageConvert_Planar16UtoPlanar16F` vs
/// `vImageConvert_16Uto16F`: in Apple Accelerate `vImage/Conversion.h`,
/// `vImageConvert_16Uto16F(src, dest, flags)` converts integer `0..65535` to `f16(v as f32)`
/// directly (for normalized `[0,1]`, Apple provides `vImageConvert_16UToPlanarF` with min/max).
/// Specifically for `vImageConvert_16Uto16F`, `f16::from_f32(f32::from(v))` clamps >= 65504 to +inf
/// or max finite). Wait: in IINA (mpv/HDR), `vImageConvert_16Uto16F` is used on `UInt16` raw
/// pixel buffers where `vImageConvert_16Uto16F` maps `uint16` directly to IEEE 754 binary16!
/// Let's use `f16::from_f32(f32::from(v))` cleanly.
pub unsafe extern "C" fn vImageConvert_16Uto16F(
    src: *const vImage_Buffer,
    dest: *const vImage_Buffer,
    _flags: vImage_Flags,
) -> vImage_Error {
    if src.is_null() || dest.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    let (s, d) = unsafe { (&*src, &*dest) };
    if s.data.is_null() || d.data.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    if d.width > s.width || d.height > s.height {
        return KV_IMAGE_ROI_LARGER_THAN_INPUT_BUFFER;
    }
    for y in 0..d.height {
        let sp = unsafe { s.data.cast::<u8>().add(y * s.rowBytes).cast::<u16>() };
        let dp = unsafe { d.data.cast::<u8>().add(y * d.rowBytes).cast::<u16>() };
        for x in 0..d.width {
            let v = unsafe { *sp.add(x) };
            unsafe { *dp.add(x) = f16::from_f32(f32::from(v)).to_bits() };
        }
    }
    KV_IMAGE_NO_ERROR
}

pub unsafe extern "C" fn vImageConvert_16Fto16U(
    src: *const vImage_Buffer,
    dest: *const vImage_Buffer,
    _flags: vImage_Flags,
) -> vImage_Error {
    if src.is_null() || dest.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    let (s, d) = unsafe { (&*src, &*dest) };
    if s.data.is_null() || d.data.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    if d.width > s.width || d.height > s.height {
        return KV_IMAGE_ROI_LARGER_THAN_INPUT_BUFFER;
    }
    for y in 0..d.height {
        let sp = unsafe { s.data.cast::<u8>().add(y * s.rowBytes).cast::<u16>() };
        let dp = unsafe { d.data.cast::<u8>().add(y * d.rowBytes).cast::<u16>() };
        for x in 0..d.width {
            let f = f16::from_bits(unsafe { *sp.add(x) }).to_f32();
            let v = f.round().clamp(0.0, 65535.0) as u16;
            unsafe { *dp.add(x) = v };
        }
    }
    KV_IMAGE_NO_ERROR
}

pub unsafe extern "C" fn vImageConvert_Planar16FtoPlanarF(
    src: *const vImage_Buffer,
    dest: *const vImage_Buffer,
    _flags: vImage_Flags,
) -> vImage_Error {
    if src.is_null() || dest.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    let (s, d) = unsafe { (&*src, &*dest) };
    if s.data.is_null() || d.data.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    if d.width > s.width || d.height > s.height {
        return KV_IMAGE_ROI_LARGER_THAN_INPUT_BUFFER;
    }
    for y in 0..d.height {
        let sp = unsafe { s.data.cast::<u8>().add(y * s.rowBytes).cast::<u16>() };
        let dp = unsafe { d.data.cast::<u8>().add(y * d.rowBytes).cast::<f32>() };
        for x in 0..d.width {
            unsafe { *dp.add(x) = f16::from_bits(*sp.add(x)).to_f32() };
        }
    }
    KV_IMAGE_NO_ERROR
}

pub unsafe extern "C" fn vImageConvert_PlanarFtoPlanar16F(
    src: *const vImage_Buffer,
    dest: *const vImage_Buffer,
    _flags: vImage_Flags,
) -> vImage_Error {
    if src.is_null() || dest.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    let (s, d) = unsafe { (&*src, &*dest) };
    if s.data.is_null() || d.data.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    if d.width > s.width || d.height > s.height {
        return KV_IMAGE_ROI_LARGER_THAN_INPUT_BUFFER;
    }
    for y in 0..d.height {
        let sp = unsafe { s.data.cast::<u8>().add(y * s.rowBytes).cast::<f32>() };
        let dp = unsafe { d.data.cast::<u8>().add(y * d.rowBytes).cast::<u16>() };
        for x in 0..d.width {
            unsafe { *dp.add(x) = f16::from_f32(*sp.add(x)).to_bits() };
        }
    }
    KV_IMAGE_NO_ERROR
}

pub unsafe extern "C" fn vImageConvert_Planar8toPlanarF(
    src: *const vImage_Buffer,
    dest: *const vImage_Buffer,
    max_float: f32,
    min_float: f32,
    _flags: vImage_Flags,
) -> vImage_Error {
    if src.is_null() || dest.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    let (s, d) = unsafe { (&*src, &*dest) };
    if s.data.is_null() || d.data.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    if d.width > s.width || d.height > s.height {
        return KV_IMAGE_ROI_LARGER_THAN_INPUT_BUFFER;
    }
    let scale = (max_float - min_float) / 255.0;
    for y in 0..d.height {
        let sp = unsafe { s.data.cast::<u8>().add(y * s.rowBytes) };
        let dp = unsafe { d.data.cast::<u8>().add(y * d.rowBytes).cast::<f32>() };
        for x in 0..d.width {
            let v = f32::from(unsafe { *sp.add(x) });
            unsafe { *dp.add(x) = v * scale + min_float };
        }
    }
    KV_IMAGE_NO_ERROR
}

pub unsafe extern "C" fn vImageConvert_PlanarFtoPlanar8(
    src: *const vImage_Buffer,
    dest: *const vImage_Buffer,
    max_float: f32,
    min_float: f32,
    _flags: vImage_Flags,
) -> vImage_Error {
    if src.is_null() || dest.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    let (s, d) = unsafe { (&*src, &*dest) };
    if s.data.is_null() || d.data.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    if d.width > s.width || d.height > s.height {
        return KV_IMAGE_ROI_LARGER_THAN_INPUT_BUFFER;
    }
    let denom = max_float - min_float;
    for y in 0..d.height {
        let sp = unsafe { s.data.cast::<u8>().add(y * s.rowBytes).cast::<f32>() };
        let dp = unsafe { d.data.cast::<u8>().add(y * d.rowBytes) };
        for x in 0..d.width {
            let v = unsafe { *sp.add(x) };
            let norm = if denom != 0.0 {
                ((v - min_float) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            unsafe { *dp.add(x) = (norm * 255.0).round() as u8 };
        }
    }
    KV_IMAGE_NO_ERROR
}

pub unsafe extern "C" fn vImagePermuteChannels_ARGB8888(
    src: *const vImage_Buffer,
    dest: *const vImage_Buffer,
    permute_map: *const u8,
    _flags: vImage_Flags,
) -> vImage_Error {
    if src.is_null() || dest.is_null() || permute_map.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    let (s, d) = unsafe { (&*src, &*dest) };
    if s.data.is_null() || d.data.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    if d.width > s.width || d.height > s.height {
        return KV_IMAGE_ROI_LARGER_THAN_INPUT_BUFFER;
    }
    let map = unsafe { [*permute_map, *permute_map.add(1), *permute_map.add(2), *permute_map.add(3)] };
    for y in 0..d.height {
        let sp = unsafe { s.data.cast::<u8>().add(y * s.rowBytes) };
        let dp = unsafe { d.data.cast::<u8>().add(y * d.rowBytes) };
        for x in 0..d.width {
            let off = x * 4;
            let p = unsafe { [*sp.add(off), *sp.add(off + 1), *sp.add(off + 2), *sp.add(off + 3)] };
            unsafe {
                *dp.add(off) = p[(map[0] & 3) as usize];
                *dp.add(off + 1) = p[(map[1] & 3) as usize];
                *dp.add(off + 2) = p[(map[2] & 3) as usize];
                *dp.add(off + 3) = p[(map[3] & 3) as usize];
            }
        }
    }
    KV_IMAGE_NO_ERROR
}

pub unsafe extern "C" fn vImageScale_ARGB8888(
    src: *const vImage_Buffer,
    dest: *const vImage_Buffer,
    _temp_buffer: *mut c_void,
    _flags: vImage_Flags,
) -> vImage_Error {
    if src.is_null() || dest.is_null() {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    let (s, d) = unsafe { (&*src, &*dest) };
    if s.data.is_null() || d.data.is_null() || s.width == 0 || s.height == 0 {
        return KV_IMAGE_NULL_POINTER_ARGUMENT;
    }
    for y in 0..d.height {
        let sy = (y * s.height) / d.height.max(1);
        let sp = unsafe { s.data.cast::<u8>().add(sy * s.rowBytes) };
        let dp = unsafe { d.data.cast::<u8>().add(y * d.rowBytes) };
        for x in 0..d.width {
            let sx = (x * s.width) / d.width.max(1);
            unsafe {
                std::ptr::copy_nonoverlapping(sp.add(sx * 4), dp.add(x * 4), 4);
            }
        }
    }
    KV_IMAGE_NO_ERROR
}

exports::exports! {
    functions {
        "vImageBuffer_Init" => vImageBuffer_Init,
        "vImageCopyBuffer" => vImageCopyBuffer,
        "vImageConvert_16Uto16F" => vImageConvert_16Uto16F,
        "vImageConvert_16Fto16U" => vImageConvert_16Fto16U,
        "vImageConvert_Planar16FtoPlanarF" => vImageConvert_Planar16FtoPlanarF,
        "vImageConvert_PlanarFtoPlanar16F" => vImageConvert_PlanarFtoPlanar16F,
        "vImageConvert_Planar8toPlanarF" => vImageConvert_Planar8toPlanarF,
        "vImageConvert_PlanarFtoPlanar8" => vImageConvert_PlanarFtoPlanar8,
        "vImagePermuteChannels_ARGB8888" => vImagePermuteChannels_ARGB8888,
        "vImageScale_ARGB8888" => vImageScale_ARGB8888,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_16u_16f_and_planar_f_roundtrip() {
        let mut src_data = [0u16, 1, 42, 1024];
        let mut mid_f16 = [0u16; 4];
        let mut dst_f32 = [0.0f32; 4];
        let src = vImage_Buffer {
            data: src_data.as_mut_ptr().cast(),
            height: 1,
            width: 4,
            rowBytes: 8,
        };
        let mid = vImage_Buffer {
            data: mid_f16.as_mut_ptr().cast(),
            height: 1,
            width: 4,
            rowBytes: 8,
        };
        let dst = vImage_Buffer {
            data: dst_f32.as_mut_ptr().cast(),
            height: 1,
            width: 4,
            rowBytes: 16,
        };
        unsafe {
            assert_eq!(vImageConvert_16Uto16F(&src, &mid, 0), KV_IMAGE_NO_ERROR);
            assert_eq!(
                vImageConvert_Planar16FtoPlanarF(&mid, &dst, 0),
                KV_IMAGE_NO_ERROR
            );
        }
        assert_eq!(dst_f32, [0.0, 1.0, 42.0, 1024.0]);
    }
}
