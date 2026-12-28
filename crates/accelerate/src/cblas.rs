//! CBLAS Level 1, 2, and 3 (`libBLAS.dylib` / `Accelerate.framework`).

#![allow(non_snake_case, non_camel_case_types)]

const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_COL_MAJOR: i32 = 102;
const CBLAS_NO_TRANS: i32 = 111;

#[inline]
fn vec_idx(n: i32, i: i32, inc: i32) -> isize {
    if inc >= 0 {
        (i as isize) * (inc as isize)
    } else {
        ((i - n + 1) as isize) * (inc as isize)
    }
}

pub unsafe extern "C" fn cblas_sdot(
    n: i32,
    x: *const f32,
    incx: i32,
    y: *const f32,
    incy: i32,
) -> f32 {
    if n <= 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let xv = unsafe { *x.offset(vec_idx(n, i, incx)) };
        let yv = unsafe { *y.offset(vec_idx(n, i, incy)) };
        sum += f64::from(xv) * f64::from(yv);
    }
    sum as f32
}

pub unsafe extern "C" fn cblas_ddot(
    n: i32,
    x: *const f64,
    incx: i32,
    y: *const f64,
    incy: i32,
) -> f64 {
    if n <= 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let xv = unsafe { *x.offset(vec_idx(n, i, incx)) };
        let yv = unsafe { *y.offset(vec_idx(n, i, incy)) };
        sum += xv * yv;
    }
    sum
}

pub unsafe extern "C" fn cblas_saxpy(
    n: i32,
    alpha: f32,
    x: *const f32,
    incx: i32,
    y: *mut f32,
    incy: i32,
) {
    if n <= 0 || alpha == 0.0 {
        return;
    }
    for i in 0..n {
        unsafe {
            let yp = y.offset(vec_idx(n, i, incy));
            *yp = alpha.mul_add(*x.offset(vec_idx(n, i, incx)), *yp);
        }
    }
}

pub unsafe extern "C" fn cblas_daxpy(
    n: i32,
    alpha: f64,
    x: *const f64,
    incx: i32,
    y: *mut f64,
    incy: i32,
) {
    if n <= 0 || alpha == 0.0 {
        return;
    }
    for i in 0..n {
        unsafe {
            let yp = y.offset(vec_idx(n, i, incy));
            *yp = alpha.mul_add(*x.offset(vec_idx(n, i, incx)), *yp);
        }
    }
}

pub unsafe extern "C" fn cblas_sscal(n: i32, alpha: f32, x: *mut f32, incx: i32) {
    if n <= 0 || incx <= 0 {
        return;
    }
    for i in 0..n {
        unsafe { *x.offset((i as isize) * (incx as isize)) *= alpha };
    }
}

pub unsafe extern "C" fn cblas_dscal(n: i32, alpha: f64, x: *mut f64, incx: i32) {
    if n <= 0 || incx <= 0 {
        return;
    }
    for i in 0..n {
        unsafe { *x.offset((i as isize) * (incx as isize)) *= alpha };
    }
}

pub unsafe extern "C" fn cblas_scopy(
    n: i32,
    x: *const f32,
    incx: i32,
    y: *mut f32,
    incy: i32,
) {
    for i in 0..n {
        unsafe { *y.offset(vec_idx(n, i, incy)) = *x.offset(vec_idx(n, i, incx)) };
    }
}

pub unsafe extern "C" fn cblas_dcopy(
    n: i32,
    x: *const f64,
    incx: i32,
    y: *mut f64,
    incy: i32,
) {
    for i in 0..n {
        unsafe { *y.offset(vec_idx(n, i, incy)) = *x.offset(vec_idx(n, i, incx)) };
    }
}

pub unsafe extern "C" fn cblas_sswap(
    n: i32,
    x: *mut f32,
    incx: i32,
    y: *mut f32,
    incy: i32,
) {
    for i in 0..n {
        unsafe {
            std::ptr::swap(x.offset(vec_idx(n, i, incx)), y.offset(vec_idx(n, i, incy)));
        }
    }
}

pub unsafe extern "C" fn cblas_dswap(
    n: i32,
    x: *mut f64,
    incx: i32,
    y: *mut f64,
    incy: i32,
) {
    for i in 0..n {
        unsafe {
            std::ptr::swap(x.offset(vec_idx(n, i, incx)), y.offset(vec_idx(n, i, incy)));
        }
    }
}

pub unsafe extern "C" fn cblas_snrm2(n: i32, x: *const f32, incx: i32) -> f32 {
    if n <= 0 || incx <= 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let v = f64::from(unsafe { *x.offset((i as isize) * (incx as isize)) });
        sum += v * v;
    }
    sum.sqrt() as f32
}

pub unsafe extern "C" fn cblas_dnrm2(n: i32, x: *const f64, incx: i32) -> f64 {
    if n <= 0 || incx <= 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let v = unsafe { *x.offset((i as isize) * (incx as isize)) };
        sum += v * v;
    }
    sum.sqrt()
}

pub unsafe extern "C" fn cblas_sasum(n: i32, x: *const f32, incx: i32) -> f32 {
    if n <= 0 || incx <= 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += f64::from(unsafe { *x.offset((i as isize) * (incx as isize)) }.abs());
    }
    sum as f32
}

pub unsafe extern "C" fn cblas_dasum(n: i32, x: *const f64, incx: i32) -> f64 {
    if n <= 0 || incx <= 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        sum += unsafe { *x.offset((i as isize) * (incx as isize)) }.abs();
    }
    sum
}

pub unsafe extern "C" fn cblas_isamax(n: i32, x: *const f32, incx: i32) -> i32 {
    if n <= 0 || incx <= 0 {
        return 0;
    }
    let mut best = -1.0f32;
    let mut idx = 0i32;
    for i in 0..n {
        let v = unsafe { *x.offset((i as isize) * (incx as isize)) }.abs();
        if v > best {
            best = v;
            idx = i;
        }
    }
    idx
}

pub unsafe extern "C" fn cblas_idamax(n: i32, x: *const f64, incx: i32) -> i32 {
    if n <= 0 || incx <= 0 {
        return 0;
    }
    let mut best = -1.0f64;
    let mut idx = 0i32;
    for i in 0..n {
        let v = unsafe { *x.offset((i as isize) * (incx as isize)) }.abs();
        if v > best {
            best = v;
            idx = i;
        }
    }
    idx
}

pub unsafe extern "C" fn cblas_sgemv(
    order: i32,
    trans: i32,
    m: i32,
    n: i32,
    alpha: f32,
    a: *const f32,
    lda: i32,
    x: *const f32,
    incx: i32,
    beta: f32,
    y: *mut f32,
    incy: i32,
) {
    if m <= 0 || n <= 0 {
        return;
    }
    let no_trans = trans == CBLAS_NO_TRANS;
    let (rows, cols) = if no_trans { (m, n) } else { (n, m) };
    let row_major = order == CBLAS_ROW_MAJOR;
    for i in 0..rows {
        let mut sum = 0.0f64;
        for j in 0..cols {
            let (ar, ac) = if no_trans { (i, j) } else { (j, i) };
            let a_off = if row_major {
                ar as isize * lda as isize + ac as isize
            } else {
                ac as isize * lda as isize + ar as isize
            };
            let av = unsafe { *a.offset(a_off) };
            let xv = unsafe { *x.offset(vec_idx(cols, j, incx)) };
            sum += f64::from(av) * f64::from(xv);
        }
        unsafe {
            let yp = y.offset(vec_idx(rows, i, incy));
            let prev = if beta == 0.0 { 0.0 } else { f64::from(beta) * f64::from(*yp) };
            *yp = (f64::from(alpha) * sum + prev) as f32;
        }
    }
}

pub unsafe extern "C" fn cblas_dgemv(
    order: i32,
    trans: i32,
    m: i32,
    n: i32,
    alpha: f64,
    a: *const f64,
    lda: i32,
    x: *const f64,
    incx: i32,
    beta: f64,
    y: *mut f64,
    incy: i32,
) {
    if m <= 0 || n <= 0 {
        return;
    }
    let no_trans = trans == CBLAS_NO_TRANS;
    let (rows, cols) = if no_trans { (m, n) } else { (n, m) };
    let row_major = order == CBLAS_ROW_MAJOR;
    for i in 0..rows {
        let mut sum = 0.0f64;
        for j in 0..cols {
            let (ar, ac) = if no_trans { (i, j) } else { (j, i) };
            let a_off = if row_major {
                ar as isize * lda as isize + ac as isize
            } else {
                ac as isize * lda as isize + ar as isize
            };
            let av = unsafe { *a.offset(a_off) };
            let xv = unsafe { *x.offset(vec_idx(cols, j, incx)) };
            sum += av * xv;
        }
        unsafe {
            let yp = y.offset(vec_idx(rows, i, incy));
            let prev = if beta == 0.0 { 0.0 } else { beta * *yp };
            *yp = alpha * sum + prev;
        }
    }
}

pub unsafe extern "C" fn cblas_sgemm(
    order: i32,
    trans_a: i32,
    trans_b: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    a: *const f32,
    lda: i32,
    b: *const f32,
    ldb: i32,
    beta: f32,
    c: *mut f32,
    ldc: i32,
) {
    if m <= 0 || n <= 0 || k < 0 {
        return;
    }
    let row_major = order == CBLAS_ROW_MAJOR;
    let a_no_trans = trans_a == CBLAS_NO_TRANS;
    let b_no_trans = trans_b == CBLAS_NO_TRANS;
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for l in 0..k {
                let (ar, ac) = if a_no_trans { (i, l) } else { (l, i) };
                let (br, bc) = if b_no_trans { (l, j) } else { (j, l) };
                let a_off = if row_major {
                    ar as isize * lda as isize + ac as isize
                } else {
                    ac as isize * lda as isize + ar as isize
                };
                let b_off = if row_major {
                    br as isize * ldb as isize + bc as isize
                } else {
                    bc as isize * ldb as isize + br as isize
                };
                sum += f64::from(unsafe { *a.offset(a_off) })
                    * f64::from(unsafe { *b.offset(b_off) });
            }
            let c_off = if row_major {
                i as isize * ldc as isize + j as isize
            } else {
                j as isize * ldc as isize + i as isize
            };
            unsafe {
                let cp = c.offset(c_off);
                let prev = if beta == 0.0 { 0.0 } else { f64::from(beta) * f64::from(*cp) };
                *cp = (f64::from(alpha) * sum + prev) as f32;
            }
        }
    }
}

pub unsafe extern "C" fn cblas_dgemm(
    order: i32,
    trans_a: i32,
    trans_b: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: f64,
    a: *const f64,
    lda: i32,
    b: *const f64,
    ldb: i32,
    beta: f64,
    c: *mut f64,
    ldc: i32,
) {
    if m <= 0 || n <= 0 || k < 0 {
        return;
    }
    let row_major = order == CBLAS_ROW_MAJOR;
    let a_no_trans = trans_a == CBLAS_NO_TRANS;
    let b_no_trans = trans_b == CBLAS_NO_TRANS;
    let _ = CBLAS_COL_MAJOR;
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for l in 0..k {
                let (ar, ac) = if a_no_trans { (i, l) } else { (l, i) };
                let (br, bc) = if b_no_trans { (l, j) } else { (j, l) };
                let a_off = if row_major {
                    ar as isize * lda as isize + ac as isize
                } else {
                    ac as isize * lda as isize + ar as isize
                };
                let b_off = if row_major {
                    br as isize * ldb as isize + bc as isize
                } else {
                    bc as isize * ldb as isize + br as isize
                };
                sum += unsafe { *a.offset(a_off) } * unsafe { *b.offset(b_off) };
            }
            let c_off = if row_major {
                i as isize * ldc as isize + j as isize
            } else {
                j as isize * ldc as isize + i as isize
            };
            unsafe {
                let cp = c.offset(c_off);
                let prev = if beta == 0.0 { 0.0 } else { beta * *cp };
                *cp = alpha * sum + prev;
            }
        }
    }
}

exports::exports! {
    functions {
        "cblas_sdot" => cblas_sdot,
        "cblas_ddot" => cblas_ddot,
        "cblas_saxpy" => cblas_saxpy,
        "cblas_daxpy" => cblas_daxpy,
        "cblas_sscal" => cblas_sscal,
        "cblas_dscal" => cblas_dscal,
        "cblas_scopy" => cblas_scopy,
        "cblas_dcopy" => cblas_dcopy,
        "cblas_sswap" => cblas_sswap,
        "cblas_dswap" => cblas_dswap,
        "cblas_snrm2" => cblas_snrm2,
        "cblas_dnrm2" => cblas_dnrm2,
        "cblas_sasum" => cblas_sasum,
        "cblas_dasum" => cblas_dasum,
        "cblas_isamax" => cblas_isamax,
        "cblas_idamax" => cblas_idamax,
        "cblas_sgemv" => cblas_sgemv,
        "cblas_dgemv" => cblas_dgemv,
        "cblas_sgemm" => cblas_sgemm,
        "cblas_dgemm" => cblas_dgemm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgemm_row_major_and_col_major_match() {
        // A (2x3) * B (3x2) = C (2x2)
        // A = [[1, 2, 3], [4, 5, 6]], B = [[7, 8], [9, 10], [11, 12]]
        // A*B = [[58, 64], [139, 154]]
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut c = [1.0f32, 2.0, 3.0, 4.0];
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                2,
                2,
                3,
                1.0,
                a.as_ptr(),
                3,
                b.as_ptr(),
                2,
                2.0,
                c.as_mut_ptr(),
                2,
            );
        }
        assert_eq!(c, [60.0, 68.0, 145.0, 162.0]);

        // Col-major transpose test: A^T (2x2) * I
        let a_col = [1.0f64, 3.0, 2.0, 4.0]; // col-major [[1, 2], [3, 4]]
        let eye = [1.0f64, 0.0, 0.0, 1.0];
        let mut out = [0.0f64; 4];
        unsafe {
            cblas_dgemm(
                CBLAS_COL_MAJOR,
                112, // CblasTrans
                CBLAS_NO_TRANS,
                2,
                2,
                2,
                1.0,
                a_col.as_ptr(),
                2,
                eye.as_ptr(),
                2,
                0.0,
                out.as_mut_ptr(),
                2,
            );
        }
        // A^T = [[1, 3], [2, 4]] -> col-major [1, 2, 3, 4]
        assert_eq!(out, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn level1_and_level2_ops() {
        let x = [3.0f32, 4.0];
        let mut y = [1.0f32, 2.0];
        unsafe {
            assert!((cblas_snrm2(2, x.as_ptr(), 1) - 5.0).abs() < 1e-6);
            assert!((cblas_sdot(2, x.as_ptr(), 1, y.as_ptr(), 1) - 11.0).abs() < 1e-6);
            cblas_saxpy(2, 2.0, x.as_ptr(), 1, y.as_mut_ptr(), 1);
            assert_eq!(y, [7.0, 10.0]);
        }
    }
}
