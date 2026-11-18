//! The LAPACK routines SciPy/NumPy reach through OpenBLAS, reproduced with
//! OpenBLAS's operation order (Prescott / no-FMA kernels) for small systems.
//! Python models checked against the library: `verify/blas_models/`.

#![expect(
    clippy::needless_range_loop,
    reason = "line-by-line port of OpenBLAS getf2_k.c and trsv: index loops over parallel arrays and work-array offsets keep a 1:1 correspondence with the reference source, which is how bit-exactness is audited; iterator rewrites compute the same values but break that mapping"
)]

/// LU factorization with partial pivoting (column-major, pivots 1-based).
/// SciPy's LSODA calls OpenBLAS `dgetrf`, which for n <= 15 (Prescott:
/// GEMM_UNROLL_N = 4) goes straight to the left-looking `getf2_k.c`. This
/// reproduces its operation order exactly: strided `ddot` (dot_sse2.S, four
/// scalar accumulators) for the U part and `dgemv_n` (buffer path:
/// `y + (0 + sum a_k * (-x_k))`) for the L part of each column.
pub fn dgetrf(n: usize, a: &mut [f64], ipiv: &mut [i64]) -> i32 {
    let mut info = 0;
    let mut xs = vec![0.0f64; n];
    for j in 0..n {
        let cj = j * n;
        for i in 0..j {
            let ip = (ipiv[i] - 1) as usize;
            if ip != i {
                a.swap(cj + i, cj + ip);
            }
        }
        for i in 1..j {
            let mut acc = [0.0f64; 4];
            let mut k = 0;
            for _ in 0..i >> 2 {
                for q in 0..4 {
                    acc[q] += a[i + (k + q) * n] * a[cj + k + q];
                }
                k += 4;
            }
            for _ in 0..i & 3 {
                acc[0] += a[i + k * n] * a[cj + k];
                k += 1;
            }
            a[cj + i] -= (acc[0] + acc[1]) + (acc[2] + acc[3]);
        }
        if j > 0 {
            for k in 0..j {
                xs[k] = -a[cj + k];
            }
            for i in j..n {
                let mut s = 0.0;
                for k in 0..j {
                    s += a[i + k * n] * xs[k];
                }
                a[cj + i] += s;
            }
        }
        let mut jp = j;
        let mut amax = a[cj + j].abs();
        for i in j + 1..n {
            if a[cj + i].abs() > amax {
                amax = a[cj + i].abs();
                jp = i;
            }
        }
        ipiv[j] = (jp + 1) as i64;
        let t = a[cj + jp];
        if t != 0.0 {
            if t.abs() >= f64::MIN_POSITIVE {
                let r = 1.0 / t;
                if jp != j {
                    for k in 0..=j {
                        a.swap(j + k * n, jp + k * n);
                    }
                }
                for i in j + 1..n {
                    a[cj + i] *= r;
                }
            }
        } else if info == 0 {
            info = (j + 1) as i32;
        }
    }
    info
}

/// LAPACK `dgetrs` (no transpose, one right-hand side). OpenBLAS uses
/// `laswp` + `trsv_NLU` + `trsv_NUN`; for n < DTB_ENTRIES the triangular
/// solves are plain column `axpy`s, i.e. this order.
pub fn dgetrs(n: usize, a: &[f64], ipiv: &[i64], b: &mut [f64]) {
    for i in 0..n {
        let ip = (ipiv[i] - 1) as usize;
        if ip != i {
            b.swap(i, ip);
        }
    }
    // L (unit lower)
    for j in 0..n {
        let t = b[j];
        if t != 0.0 {
            for i in j + 1..n {
                b[i] -= t * a[i + j * n];
            }
        }
    }
    // U
    for j in (0..n).rev() {
        if b[j] != 0.0 {
            b[j] /= a[j + j * n];
            let t = b[j];
            for i in 0..j {
                b[i] -= t * a[i + j * n];
            }
        }
    }
}

/// `numpy.linalg.solve(a, b)` for a square system (`dgesv`): `a` row-major.
/// Returns `None` when the matrix is singular (NumPy raises `LinAlgError`).
pub fn dgesv(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut lu: Vec<f64> = (0..n * n).map(|k| a[k % n][k / n]).collect();
    let mut ipiv = vec![0i64; n];
    if dgetrf(n, &mut lu, &mut ipiv) != 0 {
        return None;
    }
    let mut x = b.to_vec();
    dgetrs(n, &lu, &ipiv, &mut x);
    Some(x)
}
