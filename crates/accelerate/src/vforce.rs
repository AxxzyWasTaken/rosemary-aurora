//! `vForce` vectorized math functions from Accelerate/vecLib (`libvMisc.dylib`).

#![allow(non_snake_case)]

#[inline]
unsafe fn count(n: *const i32) -> usize {
    if n.is_null() {
        return 0;
    }
    let v = unsafe { *n };
    v.max(0) as usize
}

macro_rules! unary_f32 {
    ($name:ident, $op:expr) => {
        pub unsafe extern "C" fn $name(out: *mut f32, x: *const f32, n: *const i32) {
            let len = unsafe { count(n) };
            for i in 0..len {
                unsafe { *out.add(i) = ($op)(*x.add(i)) };
            }
        }
    };
}

macro_rules! unary_f64 {
    ($name:ident, $op:expr) => {
        pub unsafe extern "C" fn $name(out: *mut f64, x: *const f64, n: *const i32) {
            let len = unsafe { count(n) };
            for i in 0..len {
                unsafe { *out.add(i) = ($op)(*x.add(i)) };
            }
        }
    };
}

unary_f32!(vvsqrtf, f32::sqrt);
unary_f64!(vvsqrt, f64::sqrt);
unary_f32!(vvrsqrtf, |v: f32| 1.0 / v.sqrt());
unary_f64!(vvrsqrt, |v: f64| 1.0 / v.sqrt());
unary_f32!(vvrecf, |v: f32| 1.0 / v);
unary_f64!(vvrec, |v: f64| 1.0 / v);
unary_f32!(vvexpf, f32::exp);
unary_f64!(vvexp, f64::exp);
unary_f32!(vvexp2f, f32::exp2);
unary_f64!(vvexp2, f64::exp2);
unary_f32!(vvexpm1f, f32::exp_m1);
unary_f64!(vvexpm1, f64::exp_m1);
unary_f32!(vvlogf, f32::ln);
unary_f64!(vvlog, f64::ln);
unary_f32!(vvlog10f, f32::log10);
unary_f64!(vvlog10, f64::log10);
unary_f32!(vvlog2f, f32::log2);
unary_f64!(vvlog2, f64::log2);
unary_f32!(vvlog1pf, f32::ln_1p);
unary_f64!(vvlog1p, f64::ln_1p);
unary_f32!(vvsinf, f32::sin);
unary_f64!(vvsin, f64::sin);
unary_f32!(vvcosf, f32::cos);
unary_f64!(vvcos, f64::cos);
unary_f32!(vvtanf, f32::tan);
unary_f64!(vvtan, f64::tan);
unary_f32!(vvasinf, f32::asin);
unary_f64!(vvasin, f64::asin);
unary_f32!(vvacosf, f32::acos);
unary_f64!(vvacos, f64::acos);
unary_f32!(vvatanf, f32::atan);
unary_f64!(vvatan, f64::atan);
unary_f32!(vvsinhf, f32::sinh);
unary_f64!(vvsinh, f64::sinh);
unary_f32!(vvcoshf, f32::cosh);
unary_f64!(vvcosh, f64::cosh);
unary_f32!(vvtanhf, f32::tanh);
unary_f64!(vvtanh, f64::tanh);
unary_f32!(vvfabsf, f32::abs);
unary_f64!(vvfabs, f64::abs);
unary_f32!(vvceilf, f32::ceil);
unary_f64!(vvceil, f64::ceil);
unary_f32!(vvfloorf, f32::floor);
unary_f64!(vvfloor, f64::floor);
unary_f32!(vvintf, f32::trunc);
unary_f64!(vvint, f64::trunc);
unary_f32!(vvnintf, f32::round);
unary_f64!(vvnint, f64::round);

pub unsafe extern "C" fn vvsincosf(
    sin_out: *mut f32,
    cos_out: *mut f32,
    x: *const f32,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        let (s, c) = unsafe { *x.add(i) }.sin_cos();
        unsafe {
            *sin_out.add(i) = s;
            *cos_out.add(i) = c;
        }
    }
}

pub unsafe extern "C" fn vvsincos(
    sin_out: *mut f64,
    cos_out: *mut f64,
    x: *const f64,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        let (s, c) = unsafe { *x.add(i) }.sin_cos();
        unsafe {
            *sin_out.add(i) = s;
            *cos_out.add(i) = c;
        }
    }
}

pub unsafe extern "C" fn vvatan2f(
    out: *mut f32,
    y: *const f32,
    x: *const f32,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        unsafe { *out.add(i) = (*y.add(i)).atan2(*x.add(i)) };
    }
}

pub unsafe extern "C" fn vvatan2(
    out: *mut f64,
    y: *const f64,
    x: *const f64,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        unsafe { *out.add(i) = (*y.add(i)).atan2(*x.add(i)) };
    }
}

/// Note Apple vForce convention: `vvpowf(z, y, x, n)` computes `z[i] = powf(x[i], y[i])`.
pub unsafe extern "C" fn vvpowf(
    out: *mut f32,
    y: *const f32,
    x: *const f32,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        unsafe { *out.add(i) = (*x.add(i)).powf(*y.add(i)) };
    }
}

pub unsafe extern "C" fn vvpow(
    out: *mut f64,
    y: *const f64,
    x: *const f64,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        unsafe { *out.add(i) = (*x.add(i)).powf(*y.add(i)) };
    }
}

pub unsafe extern "C" fn vvpowsf(
    out: *mut f32,
    y: *const f32,
    x: *const f32,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    let exp = unsafe { *y };
    for i in 0..len {
        unsafe { *out.add(i) = (*x.add(i)).powf(exp) };
    }
}

pub unsafe extern "C" fn vvpows(
    out: *mut f64,
    y: *const f64,
    x: *const f64,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    let exp = unsafe { *y };
    for i in 0..len {
        unsafe { *out.add(i) = (*x.add(i)).powf(exp) };
    }
}

pub unsafe extern "C" fn vvdivf(
    out: *mut f32,
    num: *const f32,
    den: *const f32,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        unsafe { *out.add(i) = *num.add(i) / *den.add(i) };
    }
}

pub unsafe extern "C" fn vvdiv(
    out: *mut f64,
    num: *const f64,
    den: *const f64,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        unsafe { *out.add(i) = *num.add(i) / *den.add(i) };
    }
}

pub unsafe extern "C" fn vvfmodf(
    out: *mut f32,
    x: *const f32,
    y: *const f32,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        unsafe { *out.add(i) = *x.add(i) % *y.add(i) };
    }
}

pub unsafe extern "C" fn vvfmod(
    out: *mut f64,
    x: *const f64,
    y: *const f64,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        unsafe { *out.add(i) = *x.add(i) % *y.add(i) };
    }
}

pub unsafe extern "C" fn vvcopysignf(
    out: *mut f32,
    mag: *const f32,
    sign: *const f32,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        unsafe { *out.add(i) = (*mag.add(i)).copysign(*sign.add(i)) };
    }
}

pub unsafe extern "C" fn vvcopysign(
    out: *mut f64,
    mag: *const f64,
    sign: *const f64,
    n: *const i32,
) {
    let len = unsafe { count(n) };
    for i in 0..len {
        unsafe { *out.add(i) = (*mag.add(i)).copysign(*sign.add(i)) };
    }
}

exports::exports! {
    functions {
        "vvsqrtf" => vvsqrtf,
        "vvsqrt" => vvsqrt,
        "vvrsqrtf" => vvrsqrtf,
        "vvrsqrt" => vvrsqrt,
        "vvrecf" => vvrecf,
        "vvrec" => vvrec,
        "vvexpf" => vvexpf,
        "vvexp" => vvexp,
        "vvexp2f" => vvexp2f,
        "vvexp2" => vvexp2,
        "vvexpm1f" => vvexpm1f,
        "vvexpm1" => vvexpm1,
        "vvlogf" => vvlogf,
        "vvlog" => vvlog,
        "vvlog10f" => vvlog10f,
        "vvlog10" => vvlog10,
        "vvlog2f" => vvlog2f,
        "vvlog2" => vvlog2,
        "vvlog1pf" => vvlog1pf,
        "vvlog1p" => vvlog1p,
        "vvsinf" => vvsinf,
        "vvsin" => vvsin,
        "vvcosf" => vvcosf,
        "vvcos" => vvcos,
        "vvtanf" => vvtanf,
        "vvtan" => vvtan,
        "vvsincosf" => vvsincosf,
        "vvsincos" => vvsincos,
        "vvasinf" => vvasinf,
        "vvasin" => vvasin,
        "vvacosf" => vvacosf,
        "vvacos" => vvacos,
        "vvatanf" => vvatanf,
        "vvatan" => vvatan,
        "vvatan2f" => vvatan2f,
        "vvatan2" => vvatan2,
        "vvsinhf" => vvsinhf,
        "vvsinh" => vvsinh,
        "vvcoshf" => vvcoshf,
        "vvcosh" => vvcosh,
        "vvtanhf" => vvtanhf,
        "vvtanh" => vvtanh,
        "vvpowf" => vvpowf,
        "vvpow" => vvpow,
        "vvpowsf" => vvpowsf,
        "vvpows" => vvpows,
        "vvfabsf" => vvfabsf,
        "vvfabs" => vvfabs,
        "vvceilf" => vvceilf,
        "vvceil" => vvceil,
        "vvfloorf" => vvfloorf,
        "vvfloor" => vvfloor,
        "vvintf" => vvintf,
        "vvint" => vvint,
        "vvnintf" => vvnintf,
        "vvnint" => vvnint,
        "vvdivf" => vvdivf,
        "vvdiv" => vvdiv,
        "vvfmodf" => vvfmodf,
        "vvfmod" => vvfmod,
        "vvcopysignf" => vvcopysignf,
        "vvcopysign" => vvcopysign,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vforce_math_matches_stdlib() {
        let n = 4i32;
        let x = [1.0f32, 4.0, 9.0, 16.0];
        let mut out = [0.0f32; 4];
        let mut s = [0.0f32; 4];
        let mut c = [0.0f32; 4];
        unsafe {
            vvsqrtf(out.as_mut_ptr(), x.as_ptr(), &n);
            assert_eq!(out, [1.0, 2.0, 3.0, 4.0]);

            vvrsqrtf(out.as_mut_ptr(), x.as_ptr(), &n);
            assert!((out[1] - 0.5).abs() < 1e-6);

            let exp = [2.0f32, 3.0, 0.5, 1.0];
            vvpowf(out.as_mut_ptr(), exp.as_ptr(), x.as_ptr(), &n);
            assert!((out[1] - 64.0).abs() < 1e-4);
            assert!((out[2] - 3.0).abs() < 1e-5);

            vvsincosf(s.as_mut_ptr(), c.as_mut_ptr(), x.as_ptr(), &n);
            for i in 0..4 {
                assert!((s[i] * s[i] + c[i] * c[i] - 1.0).abs() < 1e-5);
            }
        }
    }
}
