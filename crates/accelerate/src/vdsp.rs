//! `vDSP` vector, matrix, complex, and FFT primitives from Accelerate/vecLib.

#![allow(non_snake_case, non_camel_case_types)]

use std::ffi::c_void;
use std::f64::consts::PI;

pub type vDSP_Stride = isize;
pub type vDSP_Length = usize;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DSPComplex {
    pub real: f32,
    pub imag: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DSPDoubleComplex {
    pub real: f64,
    pub imag: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DSPSplitComplex {
    pub realp: *mut f32,
    pub imagp: *mut f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DSPDoubleSplitComplex {
    pub realp: *mut f64,
    pub imagp: *mut f64,
}

pub type FFTSetup = *mut c_void;
pub type FFTSetupD = *mut c_void;
pub type FFTDirection = i32;
pub type FFTRadix = i32;

const FFT_FORWARD: i32 = 1;

#[inline]
unsafe fn read_s<T: Copy>(ptr: *const T, stride: isize, i: usize) -> T {
    unsafe { *ptr.offset((i as isize) * stride) }
}

#[inline]
unsafe fn write_s<T>(ptr: *mut T, stride: isize, i: usize, val: T) {
    unsafe { *ptr.offset((i as isize) * stride) = val };
}

// =========================================================================
// Vector arithmetic (f32 & f64)
// =========================================================================

pub unsafe extern "C" fn vDSP_vadd(
    a: *const f32,
    ia: vDSP_Stride,
    b: *const f32,
    ib: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) + read_s(b, ib, i)) };
    }
}

pub unsafe extern "C" fn vDSP_vaddD(
    a: *const f64,
    ia: vDSP_Stride,
    b: *const f64,
    ib: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) + read_s(b, ib, i)) };
    }
}

/// Note Apple vDSP convention: `vDSP_vsub(B, IB, A, IA, C, IC, N)` computes `C = A - B`.
pub unsafe extern "C" fn vDSP_vsub(
    b: *const f32,
    ib: vDSP_Stride,
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) - read_s(b, ib, i)) };
    }
}

pub unsafe extern "C" fn vDSP_vsubD(
    b: *const f64,
    ib: vDSP_Stride,
    a: *const f64,
    ia: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) - read_s(b, ib, i)) };
    }
}

pub unsafe extern "C" fn vDSP_vmul(
    a: *const f32,
    ia: vDSP_Stride,
    b: *const f32,
    ib: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) * read_s(b, ib, i)) };
    }
}

pub unsafe extern "C" fn vDSP_vmulD(
    a: *const f64,
    ia: vDSP_Stride,
    b: *const f64,
    ib: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) * read_s(b, ib, i)) };
    }
}

/// Apple vDSP convention: `vDSP_vdiv(B, IB, A, IA, C, IC, N)` computes `C = A / B`.
pub unsafe extern "C" fn vDSP_vdiv(
    b: *const f32,
    ib: vDSP_Stride,
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) / read_s(b, ib, i)) };
    }
}

pub unsafe extern "C" fn vDSP_vdivD(
    b: *const f64,
    ib: vDSP_Stride,
    a: *const f64,
    ia: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) / read_s(b, ib, i)) };
    }
}

pub unsafe extern "C" fn vDSP_vma(
    a: *const f32,
    ia: vDSP_Stride,
    b: *const f32,
    ib: vDSP_Stride,
    c: *const f32,
    ic: vDSP_Stride,
    d: *mut f32,
    id: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe {
            write_s(
                d,
                id,
                i,
                read_s(a, ia, i).mul_add(read_s(b, ib, i), read_s(c, ic, i)),
            );
        }
    }
}

pub unsafe extern "C" fn vDSP_vmaD(
    a: *const f64,
    ia: vDSP_Stride,
    b: *const f64,
    ib: vDSP_Stride,
    c: *const f64,
    ic: vDSP_Stride,
    d: *mut f64,
    id: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe {
            write_s(
                d,
                id,
                i,
                read_s(a, ia, i).mul_add(read_s(b, ib, i), read_s(c, ic, i)),
            );
        }
    }
}

/// `D[i] = A[i] * (*B) + C[i]`
pub unsafe extern "C" fn vDSP_vsma(
    a: *const f32,
    ia: vDSP_Stride,
    b: *const f32,
    c: *const f32,
    ic: vDSP_Stride,
    d: *mut f32,
    id: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *b };
    for i in 0..n {
        unsafe { write_s(d, id, i, read_s(a, ia, i).mul_add(s, read_s(c, ic, i))) };
    }
}

pub unsafe extern "C" fn vDSP_vsmaD(
    a: *const f64,
    ia: vDSP_Stride,
    b: *const f64,
    c: *const f64,
    ic: vDSP_Stride,
    d: *mut f64,
    id: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *b };
    for i in 0..n {
        unsafe { write_s(d, id, i, read_s(a, ia, i).mul_add(s, read_s(c, ic, i))) };
    }
}

/// `D[i] = A[i] * B[i] + (*C)`
pub unsafe extern "C" fn vDSP_vmsa(
    a: *const f32,
    ia: vDSP_Stride,
    b: *const f32,
    ib: vDSP_Stride,
    c: *const f32,
    d: *mut f32,
    id: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *c };
    for i in 0..n {
        unsafe { write_s(d, id, i, read_s(a, ia, i).mul_add(read_s(b, ib, i), s)) };
    }
}

pub unsafe extern "C" fn vDSP_vmsaD(
    a: *const f64,
    ia: vDSP_Stride,
    b: *const f64,
    ib: vDSP_Stride,
    c: *const f64,
    d: *mut f64,
    id: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *c };
    for i in 0..n {
        unsafe { write_s(d, id, i, read_s(a, ia, i).mul_add(read_s(b, ib, i), s)) };
    }
}

/// `D[i] = A[i] * (*B) + (*C)`
pub unsafe extern "C" fn vDSP_vsmsa(
    a: *const f32,
    ia: vDSP_Stride,
    b: *const f32,
    c: *const f32,
    d: *mut f32,
    id: vDSP_Stride,
    n: vDSP_Length,
) {
    let mul = unsafe { *b };
    let add = unsafe { *c };
    for i in 0..n {
        unsafe { write_s(d, id, i, read_s(a, ia, i).mul_add(mul, add)) };
    }
}

pub unsafe extern "C" fn vDSP_vsmsaD(
    a: *const f64,
    ia: vDSP_Stride,
    b: *const f64,
    c: *const f64,
    d: *mut f64,
    id: vDSP_Stride,
    n: vDSP_Length,
) {
    let mul = unsafe { *b };
    let add = unsafe { *c };
    for i in 0..n {
        unsafe { write_s(d, id, i, read_s(a, ia, i).mul_add(mul, add)) };
    }
}

pub unsafe extern "C" fn vDSP_vsmul(
    a: *const f32,
    ia: vDSP_Stride,
    b: *const f32,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *b };
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) * s) };
    }
}

pub unsafe extern "C" fn vDSP_vsmulD(
    a: *const f64,
    ia: vDSP_Stride,
    b: *const f64,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *b };
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) * s) };
    }
}

pub unsafe extern "C" fn vDSP_vsadd(
    a: *const f32,
    ia: vDSP_Stride,
    b: *const f32,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *b };
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) + s) };
    }
}

pub unsafe extern "C" fn vDSP_vsaddD(
    a: *const f64,
    ia: vDSP_Stride,
    b: *const f64,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *b };
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) + s) };
    }
}

/// `C[i] = A[i] / (*B)`
pub unsafe extern "C" fn vDSP_vsdiv(
    a: *const f32,
    ia: vDSP_Stride,
    b: *const f32,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *b };
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) / s) };
    }
}

pub unsafe extern "C" fn vDSP_vsdivD(
    a: *const f64,
    ia: vDSP_Stride,
    b: *const f64,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *b };
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) / s) };
    }
}

/// `C[i] = (*A) / B[i]`
pub unsafe extern "C" fn vDSP_svdiv(
    a: *const f32,
    b: *const f32,
    ib: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *a };
    for i in 0..n {
        unsafe { write_s(c, ic, i, s / read_s(b, ib, i)) };
    }
}

pub unsafe extern "C" fn vDSP_svdivD(
    a: *const f64,
    b: *const f64,
    ib: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let s = unsafe { *a };
    for i in 0..n {
        unsafe { write_s(c, ic, i, s / read_s(b, ib, i)) };
    }
}

pub unsafe extern "C" fn vDSP_vneg(
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, -read_s(a, ia, i)) };
    }
}

pub unsafe extern "C" fn vDSP_vnegD(
    a: *const f64,
    ia: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, -read_s(a, ia, i)) };
    }
}

pub unsafe extern "C" fn vDSP_vabs(
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i).abs()) };
    }
}

pub unsafe extern "C" fn vDSP_vabsD(
    a: *const f64,
    ia: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i).abs()) };
    }
}

pub unsafe extern "C" fn vDSP_vsq(
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) };
        unsafe { write_s(c, ic, i, v * v) };
    }
}

pub unsafe extern "C" fn vDSP_vsqD(
    a: *const f64,
    ia: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) };
        unsafe { write_s(c, ic, i, v * v) };
    }
}

pub unsafe extern "C" fn vDSP_vclr(c: *mut f32, ic: vDSP_Stride, n: vDSP_Length) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, 0.0f32) };
    }
}

pub unsafe extern "C" fn vDSP_vclrD(c: *mut f64, ic: vDSP_Stride, n: vDSP_Length) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, 0.0f64) };
    }
}

pub unsafe extern "C" fn vDSP_vfill(a: *const f32, c: *mut f32, ic: vDSP_Stride, n: vDSP_Length) {
    let v = unsafe { *a };
    for i in 0..n {
        unsafe { write_s(c, ic, i, v) };
    }
}

pub unsafe extern "C" fn vDSP_vfillD(a: *const f64, c: *mut f64, ic: vDSP_Stride, n: vDSP_Length) {
    let v = unsafe { *a };
    for i in 0..n {
        unsafe { write_s(c, ic, i, v) };
    }
}

pub unsafe extern "C" fn vDSP_vramp(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let start = unsafe { *a };
    let step = unsafe { *b };
    for i in 0..n {
        unsafe { write_s(c, ic, i, start + (i as f32) * step) };
    }
}

pub unsafe extern "C" fn vDSP_vrampD(
    a: *const f64,
    b: *const f64,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let start = unsafe { *a };
    let step = unsafe { *b };
    for i in 0..n {
        unsafe { write_s(c, ic, i, start + (i as f64) * step) };
    }
}

pub unsafe extern "C" fn vDSP_vclip(
    a: *const f32,
    ia: vDSP_Stride,
    low: *const f32,
    high: *const f32,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let lo = unsafe { *low };
    let hi = unsafe { *high };
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) }.clamp(lo, hi);
        unsafe { write_s(c, ic, i, v) };
    }
}

pub unsafe extern "C" fn vDSP_vclipD(
    a: *const f64,
    ia: vDSP_Stride,
    low: *const f64,
    high: *const f64,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let lo = unsafe { *low };
    let hi = unsafe { *high };
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) }.clamp(lo, hi);
        unsafe { write_s(c, ic, i, v) };
    }
}

// =========================================================================
// Reductions
// =========================================================================

pub unsafe extern "C" fn vDSP_dotpr(
    a: *const f32,
    ia: vDSP_Stride,
    b: *const f32,
    ib: vDSP_Stride,
    c: *mut f32,
    n: vDSP_Length,
) {
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += f64::from(unsafe { read_s(a, ia, i) }) * f64::from(unsafe { read_s(b, ib, i) });
    }
    unsafe { *c = sum as f32 };
}

pub unsafe extern "C" fn vDSP_dotprD(
    a: *const f64,
    ia: vDSP_Stride,
    b: *const f64,
    ib: vDSP_Stride,
    c: *mut f64,
    n: vDSP_Length,
) {
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += unsafe { read_s(a, ia, i) } * unsafe { read_s(b, ib, i) };
    }
    unsafe { *c = sum };
}

pub unsafe extern "C" fn vDSP_sve(a: *const f32, ia: vDSP_Stride, c: *mut f32, n: vDSP_Length) {
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += f64::from(unsafe { read_s(a, ia, i) });
    }
    unsafe { *c = sum as f32 };
}

pub unsafe extern "C" fn vDSP_sveD(a: *const f64, ia: vDSP_Stride, c: *mut f64, n: vDSP_Length) {
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += unsafe { read_s(a, ia, i) };
    }
    unsafe { *c = sum };
}

pub unsafe extern "C" fn vDSP_svesq(a: *const f32, ia: vDSP_Stride, c: *mut f32, n: vDSP_Length) {
    let mut sum = 0.0f64;
    for i in 0..n {
        let v = f64::from(unsafe { read_s(a, ia, i) });
        sum += v * v;
    }
    unsafe { *c = sum as f32 };
}

pub unsafe extern "C" fn vDSP_svesqD(a: *const f64, ia: vDSP_Stride, c: *mut f64, n: vDSP_Length) {
    let mut sum = 0.0f64;
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) };
        sum += v * v;
    }
    unsafe { *c = sum };
}

pub unsafe extern "C" fn vDSP_meanv(a: *const f32, ia: vDSP_Stride, c: *mut f32, n: vDSP_Length) {
    if n == 0 {
        unsafe { *c = 0.0 };
        return;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += f64::from(unsafe { read_s(a, ia, i) });
    }
    unsafe { *c = (sum / n as f64) as f32 };
}

pub unsafe extern "C" fn vDSP_meanvD(a: *const f64, ia: vDSP_Stride, c: *mut f64, n: vDSP_Length) {
    if n == 0 {
        unsafe { *c = 0.0 };
        return;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += unsafe { read_s(a, ia, i) };
    }
    unsafe { *c = sum / n as f64 };
}

pub unsafe extern "C" fn vDSP_rmsqv(a: *const f32, ia: vDSP_Stride, c: *mut f32, n: vDSP_Length) {
    if n == 0 {
        unsafe { *c = 0.0 };
        return;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let v = f64::from(unsafe { read_s(a, ia, i) });
        sum += v * v;
    }
    unsafe { *c = (sum / n as f64).sqrt() as f32 };
}

pub unsafe extern "C" fn vDSP_rmsqvD(a: *const f64, ia: vDSP_Stride, c: *mut f64, n: vDSP_Length) {
    if n == 0 {
        unsafe { *c = 0.0 };
        return;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) };
        sum += v * v;
    }
    unsafe { *c = (sum / n as f64).sqrt() };
}

pub unsafe extern "C" fn vDSP_maxv(a: *const f32, ia: vDSP_Stride, c: *mut f32, n: vDSP_Length) {
    let mut best = f32::NEG_INFINITY;
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) };
        if v > best {
            best = v;
        }
    }
    unsafe { *c = best };
}

pub unsafe extern "C" fn vDSP_maxvD(a: *const f64, ia: vDSP_Stride, c: *mut f64, n: vDSP_Length) {
    let mut best = f64::NEG_INFINITY;
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) };
        if v > best {
            best = v;
        }
    }
    unsafe { *c = best };
}

pub unsafe extern "C" fn vDSP_minv(a: *const f32, ia: vDSP_Stride, c: *mut f32, n: vDSP_Length) {
    let mut best = f32::INFINITY;
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) };
        if v < best {
            best = v;
        }
    }
    unsafe { *c = best };
}

pub unsafe extern "C" fn vDSP_minvD(a: *const f64, ia: vDSP_Stride, c: *mut f64, n: vDSP_Length) {
    let mut best = f64::INFINITY;
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) };
        if v < best {
            best = v;
        }
    }
    unsafe { *c = best };
}

pub unsafe extern "C" fn vDSP_maxvi(
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut f32,
    ci: *mut vDSP_Length,
    n: vDSP_Length,
) {
    let mut best = f32::NEG_INFINITY;
    let mut idx = 0usize;
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) };
        if v > best {
            best = v;
            idx = (i as isize * ia) as usize;
        }
    }
    unsafe {
        *c = best;
        if !ci.is_null() {
            *ci = idx;
        }
    }
}

pub unsafe extern "C" fn vDSP_minvi(
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut f32,
    ci: *mut vDSP_Length,
    n: vDSP_Length,
) {
    let mut best = f32::INFINITY;
    let mut idx = 0usize;
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) };
        if v < best {
            best = v;
            idx = (i as isize * ia) as usize;
        }
    }
    unsafe {
        *c = best;
        if !ci.is_null() {
            *ci = idx;
        }
    }
}

pub unsafe extern "C" fn vDSP_maxmgv(a: *const f32, ia: vDSP_Stride, c: *mut f32, n: vDSP_Length) {
    let mut best = 0.0f32;
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) }.abs();
        if v > best {
            best = v;
        }
    }
    unsafe { *c = best };
}

pub unsafe extern "C" fn vDSP_maxmgvD(a: *const f64, ia: vDSP_Stride, c: *mut f64, n: vDSP_Length) {
    let mut best = 0.0f64;
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) }.abs();
        if v > best {
            best = v;
        }
    }
    unsafe { *c = best };
}

// =========================================================================
// Type conversions
// =========================================================================

pub unsafe extern "C" fn vDSP_vspdp(
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, f64::from(read_s(a, ia, i))) };
    }
}

pub unsafe extern "C" fn vDSP_vdpsp(
    a: *const f64,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) as f32) };
    }
}

pub unsafe extern "C" fn vDSP_vflt16(
    a: *const i16,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, f32::from(read_s(a, ia, i))) };
    }
}

pub unsafe extern "C" fn vDSP_vflt32(
    a: *const i32,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) as f32) };
    }
}

pub unsafe extern "C" fn vDSP_vflt16D(
    a: *const i16,
    ia: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, f64::from(read_s(a, ia, i))) };
    }
}

pub unsafe extern "C" fn vDSP_vflt32D(
    a: *const i32,
    ia: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, f64::from(read_s(a, ia, i))) };
    }
}

pub unsafe extern "C" fn vDSP_vfltu16(
    a: *const u16,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, f32::from(read_s(a, ia, i))) };
    }
}

pub unsafe extern "C" fn vDSP_vfltu32(
    a: *const u32,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        unsafe { write_s(c, ic, i, read_s(a, ia, i) as f32) };
    }
}

pub unsafe extern "C" fn vDSP_vfix16(
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut i16,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) }.trunc().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
        unsafe { write_s(c, ic, i, v) };
    }
}

pub unsafe extern "C" fn vDSP_vfix32(
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut i32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) }.trunc().clamp(i32::MIN as f32, 2_147_483_520.0) as i32;
        unsafe { write_s(c, ic, i, v) };
    }
}

pub unsafe extern "C" fn vDSP_vfixr16(
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut i16,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) }.round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
        unsafe { write_s(c, ic, i, v) };
    }
}

pub unsafe extern "C" fn vDSP_vfixr32(
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut i32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    for i in 0..n {
        let v = unsafe { read_s(a, ia, i) }.round().clamp(i32::MIN as f32, 2_147_483_520.0) as i32;
        unsafe { write_s(c, ic, i, v) };
    }
}

// =========================================================================
// Matrix operations
// =========================================================================

pub unsafe extern "C" fn vDSP_mmul(
    a: *const f32,
    ia: vDSP_Stride,
    b: *const f32,
    ib: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    m: vDSP_Length,
    n: vDSP_Length,
    p: vDSP_Length,
) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for k in 0..p {
                let av = unsafe { read_s(a, ia, i * p + k) };
                let bv = unsafe { read_s(b, ib, k * n + j) };
                sum += f64::from(av) * f64::from(bv);
            }
            unsafe { write_s(c, ic, i * n + j, sum as f32) };
        }
    }
}

pub unsafe extern "C" fn vDSP_mmulD(
    a: *const f64,
    ia: vDSP_Stride,
    b: *const f64,
    ib: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    m: vDSP_Length,
    n: vDSP_Length,
    p: vDSP_Length,
) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for k in 0..p {
                let av = unsafe { read_s(a, ia, i * p + k) };
                let bv = unsafe { read_s(b, ib, k * n + j) };
                sum += av * bv;
            }
            unsafe { write_s(c, ic, i * n + j, sum) };
        }
    }
}

pub unsafe extern "C" fn vDSP_mtrans(
    a: *const f32,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    m: vDSP_Length,
    n: vDSP_Length,
) {
    // A is N x M, C is M x N (C[i, j] = A[j, i]).
    for i in 0..m {
        for j in 0..n {
            let v = unsafe { read_s(a, ia, j * m + i) };
            unsafe { write_s(c, ic, i * n + j, v) };
        }
    }
}

pub unsafe extern "C" fn vDSP_mtransD(
    a: *const f64,
    ia: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    m: vDSP_Length,
    n: vDSP_Length,
) {
    for i in 0..m {
        for j in 0..n {
            let v = unsafe { read_s(a, ia, j * m + i) };
            unsafe { write_s(c, ic, i * n + j, v) };
        }
    }
}

// =========================================================================
// Split-complex conversions & ops
// =========================================================================

/// Interleaved `DSPComplex` -> `DSPSplitComplex`.
/// Note Apple's stride rule: `ic` is in *float* units (so `ic = 2` means adjacent `DSPComplex`!).
pub unsafe extern "C" fn vDSP_ctoz(
    c: *const DSPComplex,
    ic: vDSP_Stride,
    z: *const DSPSplitComplex,
    iz: vDSP_Stride,
    n: vDSP_Length,
) {
    let base = c.cast::<f32>();
    let z = unsafe { &*z };
    for i in 0..n {
        let off = (i as isize) * ic;
        unsafe {
            write_s(z.realp, iz, i, *base.offset(off));
            write_s(z.imagp, iz, i, *base.offset(off + 1));
        }
    }
}

pub unsafe extern "C" fn vDSP_ctozD(
    c: *const DSPDoubleComplex,
    ic: vDSP_Stride,
    z: *const DSPDoubleSplitComplex,
    iz: vDSP_Stride,
    n: vDSP_Length,
) {
    let base = c.cast::<f64>();
    let z = unsafe { &*z };
    for i in 0..n {
        let off = (i as isize) * ic;
        unsafe {
            write_s(z.realp, iz, i, *base.offset(off));
            write_s(z.imagp, iz, i, *base.offset(off + 1));
        }
    }
}

/// `DSPSplitComplex` -> interleaved `DSPComplex`.
pub unsafe extern "C" fn vDSP_ztoc(
    z: *const DSPSplitComplex,
    iz: vDSP_Stride,
    c: *mut DSPComplex,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let base = c.cast::<f32>();
    let z = unsafe { &*z };
    for i in 0..n {
        let off = (i as isize) * ic;
        unsafe {
            *base.offset(off) = read_s(z.realp, iz, i);
            *base.offset(off + 1) = read_s(z.imagp, iz, i);
        }
    }
}

pub unsafe extern "C" fn vDSP_ztocD(
    z: *const DSPDoubleSplitComplex,
    iz: vDSP_Stride,
    c: *mut DSPDoubleComplex,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let base = c.cast::<f64>();
    let z = unsafe { &*z };
    for i in 0..n {
        let off = (i as isize) * ic;
        unsafe {
            *base.offset(off) = read_s(z.realp, iz, i);
            *base.offset(off + 1) = read_s(z.imagp, iz, i);
        }
    }
}

pub unsafe extern "C" fn vDSP_zvmags(
    a: *const DSPSplitComplex,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let a = unsafe { &*a };
    for i in 0..n {
        let re = unsafe { read_s(a.realp, ia, i) };
        let im = unsafe { read_s(a.imagp, ia, i) };
        unsafe { write_s(c, ic, i, re * re + im * im) };
    }
}

pub unsafe extern "C" fn vDSP_zvmagsD(
    a: *const DSPDoubleSplitComplex,
    ia: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let a = unsafe { &*a };
    for i in 0..n {
        let re = unsafe { read_s(a.realp, ia, i) };
        let im = unsafe { read_s(a.imagp, ia, i) };
        unsafe { write_s(c, ic, i, re * re + im * im) };
    }
}

pub unsafe extern "C" fn vDSP_zvabs(
    a: *const DSPSplitComplex,
    ia: vDSP_Stride,
    c: *mut f32,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let a = unsafe { &*a };
    for i in 0..n {
        let re = unsafe { read_s(a.realp, ia, i) };
        let im = unsafe { read_s(a.imagp, ia, i) };
        unsafe { write_s(c, ic, i, re.hypot(im)) };
    }
}

pub unsafe extern "C" fn vDSP_zvabsD(
    a: *const DSPDoubleSplitComplex,
    ia: vDSP_Stride,
    c: *mut f64,
    ic: vDSP_Stride,
    n: vDSP_Length,
) {
    let a = unsafe { &*a };
    for i in 0..n {
        let re = unsafe { read_s(a.realp, ia, i) };
        let im = unsafe { read_s(a.imagp, ia, i) };
        unsafe { write_s(c, ic, i, re.hypot(im)) };
    }
}

pub unsafe extern "C" fn vDSP_zvmul(
    a: *const DSPSplitComplex,
    ia: vDSP_Stride,
    b: *const DSPSplitComplex,
    ib: vDSP_Stride,
    c: *const DSPSplitComplex,
    ic: vDSP_Stride,
    n: vDSP_Length,
    conjugate: i32,
) {
    let a = unsafe { &*a };
    let b = unsafe { &*b };
    let c = unsafe { &*c };
    let conj = conjugate < 0;
    for i in 0..n {
        let ar = unsafe { read_s(a.realp, ia, i) };
        let ai = if conj {
            -unsafe { read_s(a.imagp, ia, i) }
        } else {
            unsafe { read_s(a.imagp, ia, i) }
        };
        let br = unsafe { read_s(b.realp, ib, i) };
        let bi = unsafe { read_s(b.imagp, ib, i) };
        unsafe {
            write_s(c.realp, ic, i, ar * br - ai * bi);
            write_s(c.imagp, ic, i, ar * bi + ai * br);
        }
    }
}

pub unsafe extern "C" fn vDSP_zvmulD(
    a: *const DSPDoubleSplitComplex,
    ia: vDSP_Stride,
    b: *const DSPDoubleSplitComplex,
    ib: vDSP_Stride,
    c: *const DSPDoubleSplitComplex,
    ic: vDSP_Stride,
    n: vDSP_Length,
    conjugate: i32,
) {
    let a = unsafe { &*a };
    let b = unsafe { &*b };
    let c = unsafe { &*c };
    let conj = conjugate < 0;
    for i in 0..n {
        let ar = unsafe { read_s(a.realp, ia, i) };
        let ai = if conj {
            -unsafe { read_s(a.imagp, ia, i) }
        } else {
            unsafe { read_s(a.imagp, ia, i) }
        };
        let br = unsafe { read_s(b.realp, ib, i) };
        let bi = unsafe { read_s(b.imagp, ib, i) };
        unsafe {
            write_s(c.realp, ic, i, ar * br - ai * bi);
            write_s(c.imagp, ic, i, ar * bi + ai * br);
        }
    }
}

// =========================================================================
// Radix-2 Cooley-Tukey Complex & Real Split-Complex FFT
// =========================================================================

struct FftSetupState {
    _max_log2n: usize,
}

pub unsafe extern "C" fn vDSP_create_fftsetup(
    log2n: vDSP_Length,
    _radix: FFTRadix,
) -> FFTSetup {
    Box::into_raw(Box::new(FftSetupState { _max_log2n: log2n })).cast()
}

pub unsafe extern "C" fn vDSP_create_fftsetupD(
    log2n: vDSP_Length,
    _radix: FFTRadix,
) -> FFTSetupD {
    Box::into_raw(Box::new(FftSetupState { _max_log2n: log2n })).cast()
}

pub unsafe extern "C" fn vDSP_destroy_fftsetup(setup: FFTSetup) {
    if !setup.is_null() {
        unsafe { drop(Box::from_raw(setup.cast::<FftSetupState>())) };
    }
}

pub unsafe extern "C" fn vDSP_destroy_fftsetupD(setup: FFTSetupD) {
    if !setup.is_null() {
        unsafe { drop(Box::from_raw(setup.cast::<FftSetupState>())) };
    }
}

/// Standard unnormalized radix-2 complex FFT in f64 precision.
/// `forward = true` uses `exp(-i * 2pi * k * n / N)`; inverse uses `+i`.
fn complex_fft_f64(re: &mut [f64], im: &mut [f64], forward: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    if n <= 1 {
        return;
    }
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if forward { -1.0f64 } else { 1.0f64 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f64);
        let (w_sin, w_cos) = angle.sin_cos();
        for start in (0..n).step_by(len) {
            let (mut wr, mut wi) = (1.0f64, 0.0f64);
            for k in 0..half {
                let u_r = re[start + k];
                let u_i = im[start + k];
                let v_r = re[start + k + half] * wr - im[start + k + half] * wi;
                let v_i = re[start + k + half] * wi + im[start + k + half] * wr;
                re[start + k] = u_r + v_r;
                im[start + k] = u_i + v_i;
                re[start + k + half] = u_r - v_r;
                im[start + k + half] = u_i - v_i;
                let nwr = wr * w_cos - wi * w_sin;
                let nwi = wr * w_sin + wi * w_cos;
                wr = nwr;
                wi = nwi;
            }
        }
        len <<= 1;
    }
}

/// Real split-complex FFT following Apple vDSP's exact packed format and 2x forward scale:
/// Input/output `re[0..half]`, `im[0..half]` where `half = N / 2`:
/// - Forward: input has `x[2k]` in `re[k]`, `x[2k+1]` in `im[k]`.
///   Output has `2 * DC` in `re[0]`, `2 * Nyquist` in `im[0]`, and `2 * X[k]` for `1 <= k < N/2`.
/// - Inverse: takes the forward output and produces `2 * N * x[2k]` in `re[k]`,
///   `2 * N * x[2k+1]` in `im[k]` (wait: Apple's `vDSP_fft_zrip` inverse produces `N * x` from
///   `2 * X`, i.e., `inverse(forward(x)) = 2 * N * x` — exact Apple spec!).
fn real_fft_f64(re: &mut [f64], im: &mut [f64], forward: bool) {
    let half = re.len();
    let n = half * 2;
    if half == 0 {
        return;
    }
    if forward {
        // Build length-N complex signal and compute 2 * DFT(x).
        let mut full_r = vec![0.0f64; n];
        let mut full_i = vec![0.0f64; n];
        for k in 0..half {
            full_r[2 * k] = re[k];
            full_r[2 * k + 1] = im[k];
        }
        complex_fft_f64(&mut full_r, &mut full_i, true);
        re[0] = 2.0 * full_r[0];
        im[0] = 2.0 * full_r[half];
        for k in 1..half {
            re[k] = 2.0 * full_r[k];
            im[k] = 2.0 * full_i[k];
        }
    } else {
        // Reconstruct Hermitian-symmetric full spectrum and run unscaled IDFT * 0.5
        // so that IDFT(2 * X) * 0.5 = N * x -> wait: Apple's vDSP_fft_zrip spec says:
        // Forward: Z_out = 2 * DFT(x).
        // Inverse: x_out[n] = sum_{k=0}^{N-1} Z[k] * exp(+i 2pi k n / N) = 2 * N * x[n]
        // (divided by 2 inside zrip? Let's match Apple vDSP Programming Guide:
        //  "Forward real FFT scales by 2. Inverse real FFT scales by 1.
        //   Therefore inverse(forward(x)) = 2 * N * x.")
        let mut full_r = vec![0.0f64; n];
        let mut full_i = vec![0.0f64; n];
        full_r[0] = re[0];
        full_r[half] = im[0];
        for k in 1..half {
            full_r[k] = re[k];
            full_i[k] = im[k];
            full_r[n - k] = re[k];
            full_i[n - k] = -im[k];
        }
        complex_fft_f64(&mut full_r, &mut full_i, false);
        for k in 0..half {
            re[k] = full_r[2 * k];
            im[k] = full_r[2 * k + 1];
        }
    }
}

pub unsafe extern "C" fn vDSP_fft_zip(
    _setup: FFTSetup,
    c: *const DSPSplitComplex,
    ic: vDSP_Stride,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    let n = 1usize << log2n;
    let c = unsafe { &*c };
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for i in 0..n {
        re[i] = f64::from(unsafe { read_s(c.realp, ic, i) });
        im[i] = f64::from(unsafe { read_s(c.imagp, ic, i) });
    }
    complex_fft_f64(&mut re, &mut im, direction == FFT_FORWARD);
    for i in 0..n {
        unsafe {
            write_s(c.realp, ic, i, re[i] as f32);
            write_s(c.imagp, ic, i, im[i] as f32);
        }
    }
}

pub unsafe extern "C" fn vDSP_fft_zipD(
    _setup: FFTSetupD,
    c: *const DSPDoubleSplitComplex,
    ic: vDSP_Stride,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    let n = 1usize << log2n;
    let c = unsafe { &*c };
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for i in 0..n {
        re[i] = unsafe { read_s(c.realp, ic, i) };
        im[i] = unsafe { read_s(c.imagp, ic, i) };
    }
    complex_fft_f64(&mut re, &mut im, direction == FFT_FORWARD);
    for i in 0..n {
        unsafe {
            write_s(c.realp, ic, i, re[i]);
            write_s(c.imagp, ic, i, im[i]);
        }
    }
}

pub unsafe extern "C" fn vDSP_fft_zipt(
    setup: FFTSetup,
    c: *const DSPSplitComplex,
    ic: vDSP_Stride,
    _buffer: *const DSPSplitComplex,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    unsafe { vDSP_fft_zip(setup, c, ic, log2n, direction) };
}

pub unsafe extern "C" fn vDSP_fft_ziptD(
    setup: FFTSetupD,
    c: *const DSPDoubleSplitComplex,
    ic: vDSP_Stride,
    _buffer: *const DSPDoubleSplitComplex,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    unsafe { vDSP_fft_zipD(setup, c, ic, log2n, direction) };
}

pub unsafe extern "C" fn vDSP_fft_zop(
    _setup: FFTSetup,
    a: *const DSPSplitComplex,
    ia: vDSP_Stride,
    c: *const DSPSplitComplex,
    ic: vDSP_Stride,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    let n = 1usize << log2n;
    let a = unsafe { &*a };
    let c = unsafe { &*c };
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for i in 0..n {
        re[i] = f64::from(unsafe { read_s(a.realp, ia, i) });
        im[i] = f64::from(unsafe { read_s(a.imagp, ia, i) });
    }
    complex_fft_f64(&mut re, &mut im, direction == FFT_FORWARD);
    for i in 0..n {
        unsafe {
            write_s(c.realp, ic, i, re[i] as f32);
            write_s(c.imagp, ic, i, im[i] as f32);
        }
    }
}

pub unsafe extern "C" fn vDSP_fft_zopD(
    _setup: FFTSetupD,
    a: *const DSPDoubleSplitComplex,
    ia: vDSP_Stride,
    c: *const DSPDoubleSplitComplex,
    ic: vDSP_Stride,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    let n = 1usize << log2n;
    let a = unsafe { &*a };
    let c = unsafe { &*c };
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for i in 0..n {
        re[i] = unsafe { read_s(a.realp, ia, i) };
        im[i] = unsafe { read_s(a.imagp, ia, i) };
    }
    complex_fft_f64(&mut re, &mut im, direction == FFT_FORWARD);
    for i in 0..n {
        unsafe {
            write_s(c.realp, ic, i, re[i]);
            write_s(c.imagp, ic, i, im[i]);
        }
    }
}

pub unsafe extern "C" fn vDSP_fft_zrip(
    _setup: FFTSetup,
    c: *const DSPSplitComplex,
    ic: vDSP_Stride,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    let half = 1usize << (log2n.saturating_sub(1));
    let c = unsafe { &*c };
    let mut re = vec![0.0f64; half];
    let mut im = vec![0.0f64; half];
    for i in 0..half {
        re[i] = f64::from(unsafe { read_s(c.realp, ic, i) });
        im[i] = f64::from(unsafe { read_s(c.imagp, ic, i) });
    }
    real_fft_f64(&mut re, &mut im, direction == FFT_FORWARD);
    for i in 0..half {
        unsafe {
            write_s(c.realp, ic, i, re[i] as f32);
            write_s(c.imagp, ic, i, im[i] as f32);
        }
    }
}

pub unsafe extern "C" fn vDSP_fft_zripD(
    _setup: FFTSetupD,
    c: *const DSPDoubleSplitComplex,
    ic: vDSP_Stride,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    let half = 1usize << (log2n.saturating_sub(1));
    let c = unsafe { &*c };
    let mut re = vec![0.0f64; half];
    let mut im = vec![0.0f64; half];
    for i in 0..half {
        re[i] = unsafe { read_s(c.realp, ic, i) };
        im[i] = unsafe { read_s(c.imagp, ic, i) };
    }
    real_fft_f64(&mut re, &mut im, direction == FFT_FORWARD);
    for i in 0..half {
        unsafe {
            write_s(c.realp, ic, i, re[i]);
            write_s(c.imagp, ic, i, im[i]);
        }
    }
}

pub unsafe extern "C" fn vDSP_fft_zript(
    setup: FFTSetup,
    c: *const DSPSplitComplex,
    ic: vDSP_Stride,
    _buffer: *const DSPSplitComplex,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    unsafe { vDSP_fft_zrip(setup, c, ic, log2n, direction) };
}

pub unsafe extern "C" fn vDSP_fft_zriptD(
    setup: FFTSetupD,
    c: *const DSPDoubleSplitComplex,
    ic: vDSP_Stride,
    _buffer: *const DSPDoubleSplitComplex,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    unsafe { vDSP_fft_zripD(setup, c, ic, log2n, direction) };
}

pub unsafe extern "C" fn vDSP_fft_zrop(
    _setup: FFTSetup,
    a: *const DSPSplitComplex,
    ia: vDSP_Stride,
    c: *const DSPSplitComplex,
    ic: vDSP_Stride,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    let half = 1usize << (log2n.saturating_sub(1));
    let a = unsafe { &*a };
    let c = unsafe { &*c };
    let mut re = vec![0.0f64; half];
    let mut im = vec![0.0f64; half];
    for i in 0..half {
        re[i] = f64::from(unsafe { read_s(a.realp, ia, i) });
        im[i] = f64::from(unsafe { read_s(a.imagp, ia, i) });
    }
    real_fft_f64(&mut re, &mut im, direction == FFT_FORWARD);
    for i in 0..half {
        unsafe {
            write_s(c.realp, ic, i, re[i] as f32);
            write_s(c.imagp, ic, i, im[i] as f32);
        }
    }
}

pub unsafe extern "C" fn vDSP_fft_zropD(
    _setup: FFTSetupD,
    a: *const DSPDoubleSplitComplex,
    ia: vDSP_Stride,
    c: *const DSPDoubleSplitComplex,
    ic: vDSP_Stride,
    log2n: vDSP_Length,
    direction: FFTDirection,
) {
    let half = 1usize << (log2n.saturating_sub(1));
    let a = unsafe { &*a };
    let c = unsafe { &*c };
    let mut re = vec![0.0f64; half];
    let mut im = vec![0.0f64; half];
    for i in 0..half {
        re[i] = unsafe { read_s(a.realp, ia, i) };
        im[i] = unsafe { read_s(a.imagp, ia, i) };
    }
    real_fft_f64(&mut re, &mut im, direction == FFT_FORWARD);
    for i in 0..half {
        unsafe {
            write_s(c.realp, ic, i, re[i]);
            write_s(c.imagp, ic, i, im[i]);
        }
    }
}

exports::exports! {
    functions {
        "vDSP_vadd" => vDSP_vadd,
        "vDSP_vaddD" => vDSP_vaddD,
        "vDSP_vsub" => vDSP_vsub,
        "vDSP_vsubD" => vDSP_vsubD,
        "vDSP_vmul" => vDSP_vmul,
        "vDSP_vmulD" => vDSP_vmulD,
        "vDSP_vdiv" => vDSP_vdiv,
        "vDSP_vdivD" => vDSP_vdivD,
        "vDSP_vma" => vDSP_vma,
        "vDSP_vmaD" => vDSP_vmaD,
        "vDSP_vsma" => vDSP_vsma,
        "vDSP_vsmaD" => vDSP_vsmaD,
        "vDSP_vmsa" => vDSP_vmsa,
        "vDSP_vmsaD" => vDSP_vmsaD,
        "vDSP_vsmsa" => vDSP_vsmsa,
        "vDSP_vsmsaD" => vDSP_vsmsaD,
        "vDSP_vsmul" => vDSP_vsmul,
        "vDSP_vsmulD" => vDSP_vsmulD,
        "vDSP_vsadd" => vDSP_vsadd,
        "vDSP_vsaddD" => vDSP_vsaddD,
        "vDSP_vsdiv" => vDSP_vsdiv,
        "vDSP_vsdivD" => vDSP_vsdivD,
        "vDSP_svdiv" => vDSP_svdiv,
        "vDSP_svdivD" => vDSP_svdivD,
        "vDSP_vneg" => vDSP_vneg,
        "vDSP_vnegD" => vDSP_vnegD,
        "vDSP_vabs" => vDSP_vabs,
        "vDSP_vabsD" => vDSP_vabsD,
        "vDSP_vsq" => vDSP_vsq,
        "vDSP_vsqD" => vDSP_vsqD,
        "vDSP_vclr" => vDSP_vclr,
        "vDSP_vclrD" => vDSP_vclrD,
        "vDSP_vfill" => vDSP_vfill,
        "vDSP_vfillD" => vDSP_vfillD,
        "vDSP_vramp" => vDSP_vramp,
        "vDSP_vrampD" => vDSP_vrampD,
        "vDSP_vclip" => vDSP_vclip,
        "vDSP_vclipD" => vDSP_vclipD,
        "vDSP_dotpr" => vDSP_dotpr,
        "vDSP_dotprD" => vDSP_dotprD,
        "vDSP_sve" => vDSP_sve,
        "vDSP_sveD" => vDSP_sveD,
        "vDSP_svesq" => vDSP_svesq,
        "vDSP_svesqD" => vDSP_svesqD,
        "vDSP_meanv" => vDSP_meanv,
        "vDSP_meanvD" => vDSP_meanvD,
        "vDSP_rmsqv" => vDSP_rmsqv,
        "vDSP_rmsqvD" => vDSP_rmsqvD,
        "vDSP_maxv" => vDSP_maxv,
        "vDSP_maxvD" => vDSP_maxvD,
        "vDSP_minv" => vDSP_minv,
        "vDSP_minvD" => vDSP_minvD,
        "vDSP_maxvi" => vDSP_maxvi,
        "vDSP_minvi" => vDSP_minvi,
        "vDSP_maxmgv" => vDSP_maxmgv,
        "vDSP_maxmgvD" => vDSP_maxmgvD,
        "vDSP_vspdp" => vDSP_vspdp,
        "vDSP_vdpsp" => vDSP_vdpsp,
        "vDSP_vflt16" => vDSP_vflt16,
        "vDSP_vflt32" => vDSP_vflt32,
        "vDSP_vflt16D" => vDSP_vflt16D,
        "vDSP_vflt32D" => vDSP_vflt32D,
        "vDSP_vfltu16" => vDSP_vfltu16,
        "vDSP_vfltu32" => vDSP_vfltu32,
        "vDSP_vfix16" => vDSP_vfix16,
        "vDSP_vfix32" => vDSP_vfix32,
        "vDSP_vfixr16" => vDSP_vfixr16,
        "vDSP_vfixr32" => vDSP_vfixr32,
        "vDSP_mmul" => vDSP_mmul,
        "vDSP_mmulD" => vDSP_mmulD,
        "vDSP_mtrans" => vDSP_mtrans,
        "vDSP_mtransD" => vDSP_mtransD,
        "vDSP_ctoz" => vDSP_ctoz,
        "vDSP_ctozD" => vDSP_ctozD,
        "vDSP_ztoc" => vDSP_ztoc,
        "vDSP_ztocD" => vDSP_ztocD,
        "vDSP_zvmags" => vDSP_zvmags,
        "vDSP_zvmagsD" => vDSP_zvmagsD,
        "vDSP_zvabs" => vDSP_zvabs,
        "vDSP_zvabsD" => vDSP_zvabsD,
        "vDSP_zvmul" => vDSP_zvmul,
        "vDSP_zvmulD" => vDSP_zvmulD,
        "vDSP_create_fftsetup" => vDSP_create_fftsetup,
        "vDSP_create_fftsetupD" => vDSP_create_fftsetupD,
        "vDSP_destroy_fftsetup" => vDSP_destroy_fftsetup,
        "vDSP_destroy_fftsetupD" => vDSP_destroy_fftsetupD,
        "vDSP_fft_zip" => vDSP_fft_zip,
        "vDSP_fft_zipD" => vDSP_fft_zipD,
        "vDSP_fft_zipt" => vDSP_fft_zipt,
        "vDSP_fft_ziptD" => vDSP_fft_ziptD,
        "vDSP_fft_zop" => vDSP_fft_zop,
        "vDSP_fft_zopD" => vDSP_fft_zopD,
        "vDSP_fft_zrip" => vDSP_fft_zrip,
        "vDSP_fft_zripD" => vDSP_fft_zripD,
        "vDSP_fft_zript" => vDSP_fft_zript,
        "vDSP_fft_zriptD" => vDSP_fft_zriptD,
        "vDSP_fft_zrop" => vDSP_fft_zrop,
        "vDSP_fft_zropD" => vDSP_fft_zropD,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_ops_and_reductions_are_accurate() {
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [10.0f32, 20.0, 30.0, 40.0];
        let mut out = [0.0f32; 4];
        unsafe {
            vDSP_vadd(a.as_ptr(), 1, b.as_ptr(), 1, out.as_mut_ptr(), 1, 4);
            assert_eq!(out, [11.0, 22.0, 33.0, 44.0]);

            // vDSP_vsub(B, IB, A, IA, C, IC, N) => C = A - B
            vDSP_vsub(a.as_ptr(), 1, b.as_ptr(), 1, out.as_mut_ptr(), 1, 4);
            assert_eq!(out, [9.0, 18.0, 27.0, 36.0]);

            let mut dot = 0.0f32;
            vDSP_dotpr(a.as_ptr(), 1, b.as_ptr(), 1, &mut dot, 4);
            assert!((dot - 300.0).abs() < 1e-5);

            let mut mean = 0.0f32;
            vDSP_meanv(a.as_ptr(), 1, &mut mean, 4);
            assert!((mean - 2.5).abs() < 1e-5);

            let mut rms = 0.0f32;
            vDSP_rmsqv(a.as_ptr(), 1, &mut rms, 4);
            assert!((rms - (30.0f32 / 4.0).sqrt()).abs() < 1e-5);
        }
    }

    #[test]
    fn real_fft_roundtrip_matches_apple_scaling() {
        let input = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut re = [0.0f32; 4];
        let mut im = [0.0f32; 4];
        let split = DSPSplitComplex {
            realp: re.as_mut_ptr(),
            imagp: im.as_mut_ptr(),
        };
        unsafe {
            let setup = vDSP_create_fftsetup(3, 2);
            vDSP_ctoz(input.as_ptr().cast(), 2, &split, 1, 4);
            vDSP_fft_zrip(setup, &split, 1, 3, FFT_FORWARD);
            // DC component is 2 * sum(input) = 2 * 36 = 72.
            assert!((re[0] - 72.0).abs() < 1e-4);
            // Inverse produces 2 * N * input = 16 * input.
            vDSP_fft_zrip(setup, &split, 1, 3, -1);
            let mut out = [0.0f32; 8];
            vDSP_ztoc(&split, 1, out.as_mut_ptr().cast(), 2, 4);
            for (got, want) in out.iter().zip(input.iter()) {
                assert!((got / 16.0 - want).abs() < 1e-4, "got={got}, want={want}");
            }
            vDSP_destroy_fftsetup(setup);
        }
    }
}
