//! Port of MINPACK `hybrd` as used by `scipy.optimize.fsolve` (SciPy 1.18.1,
//! `scipy/optimize/src/minpack.c`, kept in third_party/scipy_minpack/).
//!
//! The translation keeps the C code's statement order and array layout
//! (column-major `fjac`, packed upper-triangular `r`) so results are
//! bit-identical to SciPy. Only the paths `fsolve` reaches without a
//! Jacobian are implemented: `qrfac` without pivoting, `nprint = 0`.

#![expect(
    clippy::needless_range_loop,
    clippy::explicit_counter_loop,
    clippy::manual_memcpy,
    reason = "line-by-line port of SciPy's minpack.c: index loops over packed/column-major work \
              arrays (with the C code's 1-based offsets in r1updt) keep a 1:1 correspondence with \
              the reference source, which is how bit-exactness is audited; iterator rewrites \
              compute the same values but break that mapping"
)]

use crate::pymath::PyPow;

const EPSMCH: f64 = 2.220446049250313e-16;
const GIANT: f64 = 1.7976931348623157e+308;

/// Result of [`fsolve`].
#[derive(Clone, Debug)]
pub struct FsolveResult {
    pub x: Vec<f64>,
    /// MINPACK `info` (1 = converged; 2..5 = stopped, see SciPy's messages).
    pub info: i32,
    pub nfev: usize,
}

/// `scipy.optimize.fsolve(func, x0)` with default options
/// (`xtol = 1.49012e-8`, `maxfev = 200 (n + 1)`, `ml = mu = n - 1`,
/// `epsfcn = eps`, `factor = 100`, `diag = None`).
///
/// Like SciPy's wrapper, `func` is called once before `hybrd` starts (to
/// determine the output shape); that call has no effect on the result.
pub fn fsolve(func: &mut dyn FnMut(&[f64]) -> Vec<f64>, x0: &[f64]) -> FsolveResult {
    let n = x0.len();
    let _ = func(x0); // shape probe in _minpackmodule.c (call_python_function)
    let ml = n as i64 - 1;
    let mu = n as i64 - 1;
    let maxfev = 200 * (n + 1);
    let mut x = x0.to_vec();
    let mut f = |x: &[f64], out: &mut [f64]| {
        let v = func(x);
        out.copy_from_slice(&v[..out.len()]);
    };
    let (info, nfev) = hybrd(&mut f, &mut x, 1.49012e-8, maxfev, ml, mu, EPSMCH, 100.0);
    FsolveResult { x, info, nfev }
}

/// MINPACK `enorm`: Euclidean norm with scaling against over/underflow.
pub fn enorm(x: &[f64]) -> f64 {
    let n = x.len();
    let rgiant = 2.0f64.pw(63.5);
    let rdwarf = 0.5 / rgiant;
    let (mut s1, mut s2, mut s3, mut x1max, mut x3max) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let agiant = rgiant / n as f64;
    for i in 0..n {
        let xabs = x[i].abs();
        if xabs <= rdwarf || xabs >= agiant {
            if xabs > rdwarf {
                if xabs > x1max {
                    s1 = 1.0 + s1 * (x1max / xabs).pw(2.0);
                    x1max = xabs;
                } else {
                    s1 += (xabs / x1max).pw(2.0);
                }
            } else if xabs > x3max {
                s3 = 1.0 + s3 * (x3max / xabs).pw(2.0);
                x3max = xabs;
            } else if xabs != 0.0 {
                s3 += (xabs / x3max).pw(2.0);
            }
        } else {
            s2 += xabs * xabs;
        }
    }
    if s1 != 0.0 {
        return x1max * (s1 + (s2 / x1max) / x1max).sqrt();
    }
    if s2 != 0.0 {
        if s2 >= x3max {
            return (s2 * (1.0 + (x3max / s2) * (x3max * s3))).sqrt();
        }
        return (x3max * ((s2 / x3max) + (x3max * s3))).sqrt();
    }
    x3max * s3.sqrt()
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors MINPACK `hybrd` (minus the outputs fsolve discards) argument for argument"
)]
fn hybrd(
    fcn: &mut dyn FnMut(&[f64], &mut [f64]),
    x: &mut [f64],
    xtol: f64,
    maxfev: usize,
    ml: i64,
    mu: i64,
    epsfcn: f64,
    factor: f64,
) -> (i32, usize) {
    let n = x.len();
    let ldfjac = n;
    let lr = n * (n + 1) / 2;
    let mut fvec = vec![0.0; n];
    let mut diag = vec![0.0; n];
    let mut fjac = vec![0.0; n * n];
    let mut r = vec![0.0; lr];
    let mut qtf = vec![0.0; n];
    let (mut wa1, mut wa2, mut wa3, mut wa4) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut info = 0;
    if n == 0 || xtol < 0.0 || maxfev == 0 || ml < 0 || mu < 0 || factor <= 0.0 {
        return (info, 0);
    }
    fcn(x, &mut fvec);
    let mut nfev = 1usize;
    let mut fnorm = enorm(&fvec);
    let msum = if ml + mu + 1 > n as i64 {
        n
    } else {
        (ml + mu + 1) as usize
    };
    let mut iter = 1;
    let (mut ncsuc, mut ncfail, mut nslow1, mut nslow2) = (0, 0, 0, 0);
    let mut delta = 0.0;
    let mut xnorm = 0.0;
    let mut sing;
    loop {
        let mut jeval = true;
        fdjac1(
            fcn, x, &fvec, &mut fjac, ldfjac, ml, mu, epsfcn, &mut wa1, &mut wa2,
        );
        nfev += msum;
        qrfac(n, n, &mut fjac, ldfjac, &mut wa1, &mut wa2, &mut wa3);
        if iter == 1 {
            for j in 0..n {
                diag[j] = wa2[j];
                if wa2[j] == 0.0 {
                    diag[j] = 1.0;
                }
            }
            for j in 0..n {
                wa3[j] = diag[j] * x[j];
            }
            xnorm = enorm(&wa3);
            delta = if factor * xnorm == 0.0 {
                factor
            } else {
                factor * xnorm
            };
        }
        qtf[..n].copy_from_slice(&fvec[..n]);
        for j in 0..n {
            if fjac[j + ldfjac * j] != 0.0 {
                let mut ssum = 0.0;
                for i in j..n {
                    ssum += fjac[i + ldfjac * j] * qtf[i];
                }
                let temp = -ssum / fjac[j + ldfjac * j];
                for i in j..n {
                    qtf[i] += fjac[i + ldfjac * j] * temp;
                }
            }
        }
        sing = false;
        for j in 0..n {
            let mut l = j;
            for i in 0..j {
                r[l] = fjac[i + ldfjac * j];
                l += n - i - 1;
            }
            r[l] = wa1[j];
            if wa1[j] == 0.0 {
                sing = true;
            }
        }
        let _ = sing;
        qform(n, n, &mut fjac, ldfjac, &mut wa1);
        for j in 0..n {
            diag[j] = diag[j].max(wa2[j]);
        }
        loop {
            dogleg(n, &r, &diag, &qtf, delta, &mut wa1, &mut wa2, &mut wa3);
            for j in 0..n {
                wa1[j] = -wa1[j];
                wa2[j] = x[j] + wa1[j];
                wa3[j] = diag[j] * wa1[j];
            }
            let pnorm = enorm(&wa3);
            if iter == 1 {
                delta = delta.min(pnorm);
            }
            fcn(&wa2, &mut wa4);
            nfev += 1;
            let fnorm1 = enorm(&wa4);
            let actred = if fnorm1 < fnorm {
                1.0 - (fnorm1 / fnorm).pw(2.0)
            } else {
                -1.0
            };
            let mut l = 0;
            for i in 0..n {
                let mut ssum = 0.0;
                for j in i..n {
                    ssum += r[l] * wa1[j];
                    l += 1;
                }
                wa3[i] = qtf[i] + ssum;
            }
            let temp = enorm(&wa3);
            let prered = if temp < fnorm {
                1.0 - (temp / fnorm).pw(2.0)
            } else {
                0.0
            };
            let ratio = if prered > 0.0 { actred / prered } else { 0.0 };
            if ratio < 0.1 {
                ncsuc = 0;
                ncfail += 1;
                delta *= 0.5;
            } else {
                ncfail = 0;
                ncsuc += 1;
                if ratio >= 0.5 || ncsuc > 1 {
                    delta = delta.max(pnorm / 0.5);
                }
                if (ratio - 1.0).abs() <= 0.1 {
                    delta = pnorm / 0.5;
                }
            }
            if ratio >= 0.0001 {
                for j in 0..n {
                    x[j] = wa2[j];
                    wa2[j] = diag[j] * x[j];
                    fvec[j] = wa4[j];
                }
                xnorm = enorm(&wa2);
                fnorm = fnorm1;
                iter += 1;
            }
            nslow1 += 1;
            if actred >= 0.001 {
                nslow1 = 0;
            }
            if jeval {
                nslow2 += 1;
            }
            if actred >= 0.1 {
                nslow2 = 0;
            }
            if delta <= xtol * xnorm || fnorm == 0.0 {
                info = 1;
            }
            if info != 0 {
                return (info, nfev);
            }
            if nfev >= maxfev {
                info = 2;
            }
            if 0.1 * (0.1 * delta).max(pnorm) <= EPSMCH * xnorm {
                info = 3;
            }
            if nslow2 == 5 {
                info = 4;
            }
            if nslow1 == 10 {
                info = 5;
            }
            if info != 0 {
                return (info, nfev);
            }
            if ncfail == 2 {
                break;
            }
            for j in 0..n {
                let mut ssum = 0.0;
                for i in 0..n {
                    ssum += fjac[i + ldfjac * j] * wa4[i];
                }
                wa2[j] = (ssum - wa3[j]) / pnorm;
                wa1[j] = diag[j] * ((diag[j] * wa1[j]) / pnorm);
                if ratio >= 0.0001 {
                    qtf[j] = ssum;
                }
            }
            r1updt(n, n, &mut r, &wa1, &mut wa2, &mut wa3);
            r1mpyq(n, n, &mut fjac, ldfjac, &wa2, &wa3);
            r1mpyq(1, n, &mut qtf, 1, &wa2, &wa3);
            jeval = false;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors MINPACK `dogleg` argument for argument"
)]
fn dogleg(
    n: usize,
    r: &[f64],
    diag: &[f64],
    qtb: &[f64],
    delta: f64,
    x: &mut [f64],
    wa1: &mut [f64],
    wa2: &mut [f64],
) {
    let mut jj = (n * (n + 1)) / 2;
    for k in 0..n {
        let j = n - k - 1;
        jj -= k + 1;
        let mut l = jj + 1;
        let mut ssum = 0.0;
        if n - 1 > j {
            for i in j + 1..n {
                ssum += r[l] * x[i];
                l += 1;
            }
        }
        let mut temp = r[jj];
        if temp == 0.0 {
            let mut l = j;
            for i in 0..=j {
                temp = temp.max(r[l].abs());
                l += n - i - 1;
            }
            temp *= EPSMCH;
            if temp == 0.0 {
                temp = EPSMCH;
            }
        }
        x[j] = (qtb[j] - ssum) / temp;
    }
    for j in 0..n {
        wa1[j] = 0.0;
        wa2[j] = diag[j] * x[j];
    }
    let qnorm = enorm(wa2);
    if qnorm <= delta {
        return;
    }
    let mut l = 0;
    for j in 0..n {
        let temp = qtb[j];
        for i in j..n {
            wa1[i] += r[l] * temp;
            l += 1;
        }
        wa1[j] /= diag[j];
    }
    let gnorm = enorm(wa1);
    let mut sgnorm = 0.0;
    let mut alpha = delta / qnorm;
    if gnorm != 0.0 {
        for j in 0..n {
            wa1[j] /= gnorm;
            wa1[j] /= diag[j];
        }
        let mut l = 0;
        for j in 0..n {
            let mut ssum = 0.0;
            for i in j..n {
                ssum += r[l] * wa1[i];
                l += 1;
            }
            wa2[j] = ssum;
        }
        let temp = enorm(wa2);
        sgnorm = (gnorm / temp) / temp;
        alpha = 0.0;
        if sgnorm < delta {
            let bnorm = enorm(qtb);
            let mut temp = (bnorm / gnorm) * (bnorm / qnorm) * (sgnorm / delta);
            temp = temp - (delta / qnorm) * (sgnorm / delta).pw(2.0)
                + ((temp - (delta / qnorm)).pw(2.0)
                    + ((1.0 - (delta / qnorm).pw(2.0)) * (1.0 - (sgnorm / delta).pw(2.0))))
                .sqrt();
            alpha = ((delta / qnorm) * (1.0 - (sgnorm / delta).pw(2.0))) / temp;
        }
    }
    let temp = (1.0 - alpha) * sgnorm.min(delta);
    for j in 0..n {
        x[j] = temp * wa1[j] + alpha * x[j];
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors MINPACK `fdjac1` argument for argument"
)]
fn fdjac1(
    fcn: &mut dyn FnMut(&[f64], &mut [f64]),
    x: &mut [f64],
    fvec: &[f64],
    fjac: &mut [f64],
    ldfjac: usize,
    ml: i64,
    mu: i64,
    epsfcn: f64,
    wa1: &mut [f64],
    wa2: &mut [f64],
) {
    let n = x.len();
    let eps = epsfcn.max(EPSMCH).sqrt();
    let msum = ml + mu + 1;
    if msum >= n as i64 {
        for j in 0..n {
            let temp = x[j];
            let mut h = eps * temp.abs();
            if h == 0.0 {
                h = eps;
            }
            x[j] = temp + h;
            fcn(x, wa1);
            x[j] = temp;
            for i in 0..n {
                fjac[i + ldfjac * j] = (wa1[i] - fvec[i]) / h;
            }
        }
        return;
    }
    let msum = msum as usize;
    for k in 1..=msum {
        let mut j = k;
        while j <= n {
            wa2[j - 1] = x[j - 1];
            let mut h = eps * wa2[j - 1].abs();
            if h == 0.0 {
                h = eps;
            }
            x[j - 1] = wa2[j - 1] + h;
            j += msum;
        }
        fcn(x, wa1);
        let mut j = k;
        while j <= n {
            x[j - 1] = wa2[j - 1];
            let mut h = eps * wa2[j - 1].abs();
            if h == 0.0 {
                h = eps;
            }
            for i in 1..=n {
                fjac[(i - 1) + ldfjac * (j - 1)] = 0.0;
                if (i as i64) >= j as i64 - mu && (i as i64) <= j as i64 + ml {
                    fjac[(i - 1) + ldfjac * (j - 1)] = (wa1[i - 1] - fvec[i - 1]) / h;
                }
            }
            j += msum;
        }
    }
}

fn qform(m: usize, n: usize, q: &mut [f64], ldq: usize, wa: &mut [f64]) {
    let minmn = m.min(n);
    if minmn > 1 {
        for j in 1..minmn {
            for i in 0..j {
                q[i + j * ldq] = 0.0;
            }
        }
    }
    if m > n {
        for j in n..m {
            for i in 0..m {
                q[i + j * ldq] = 0.0;
            }
            q[j + j * ldq] = 1.0;
        }
    }
    for l in 0..minmn {
        let k = minmn - l - 1;
        for i in k..m {
            wa[i] = q[i + ldq * k];
            q[i + ldq * k] = 0.0;
        }
        q[k + ldq * k] = 1.0;
        if wa[k] != 0.0 {
            for j in k..m {
                let mut ssum = 0.0;
                for i in k..m {
                    ssum += q[i + ldq * j] * wa[i];
                }
                let temp = ssum / wa[k];
                for i in k..m {
                    q[i + ldq * j] -= temp * wa[i];
                }
            }
        }
    }
}

/// `qrfac` with `pivot = 0` (the only mode `hybrd` uses).
fn qrfac(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    rdiag: &mut [f64],
    acnorm: &mut [f64],
    wa: &mut [f64],
) {
    for j in 0..n {
        acnorm[j] = enorm(&a[j * lda..j * lda + m]);
        rdiag[j] = acnorm[j];
        wa[j] = rdiag[j];
    }
    let minmn = m.min(n);
    for j in 0..minmn {
        let mut ajnorm = enorm(&a[lda * j + j..lda * j + m]);
        if ajnorm == 0.0 {
            rdiag[j] = -ajnorm;
            continue;
        }
        if a[lda * j + j] < 0.0 {
            ajnorm = -ajnorm;
        }
        for i in j..m {
            a[i + lda * j] /= ajnorm;
        }
        a[j + lda * j] += 1.0;
        if j == n - 1 {
            rdiag[j] = -ajnorm;
            continue;
        }
        for k in j + 1..n {
            let mut ssum = 0.0;
            for i in j..m {
                ssum += a[i + lda * j] * a[i + lda * k];
            }
            let temp = ssum / a[j + lda * j];
            for i in j..m {
                a[i + lda * k] -= temp * a[i + lda * j];
            }
        }
        rdiag[j] = -ajnorm;
    }
}

fn r1mpyq(m: usize, n: usize, a: &mut [f64], lda: usize, v: &[f64], w: &[f64]) {
    if n < 2 {
        return;
    }
    for k in 0..n - 1 {
        let j = n - k - 2;
        let (ccos, ssin);
        if v[j].abs() > 1.0 {
            ccos = 1.0 / v[j];
            ssin = (1.0 - ccos * ccos).sqrt();
        } else {
            ssin = v[j];
            ccos = (1.0 - ssin * ssin).sqrt();
        }
        for i in 0..m {
            let temp = ccos * a[i + j * lda] - ssin * a[i + (n - 1) * lda];
            a[i + (n - 1) * lda] = ssin * a[i + j * lda] + ccos * a[i + (n - 1) * lda];
            a[i + j * lda] = temp;
        }
    }
    for j in 0..n - 1 {
        let (ccos, ssin);
        if w[j].abs() > 1.0 {
            ccos = 1.0 / w[j];
            ssin = (1.0 - ccos * ccos).sqrt();
        } else {
            ssin = w[j];
            ccos = (1.0 - ssin * ssin).sqrt();
        }
        for i in 0..m {
            let temp = ccos * a[i + lda * j] + ssin * a[i + (n - 1) * lda];
            a[i + (n - 1) * lda] = -ssin * a[i + j * lda] + ccos * a[i + (n - 1) * lda];
            a[i + lda * j] = temp;
        }
    }
}

/// `r1updt`; returns MINPACK's `sing` flag (unused by `hybrd`).
fn r1updt(m: usize, n: usize, s: &mut [f64], u: &[f64], v: &mut [f64], w: &mut [f64]) -> bool {
    let mut jj = (n * (2 * m - n + 1)) / 2 - (m - n);
    let mut l = jj;
    for i in n..=m {
        w[i - 1] = s[l - 1];
        l += 1;
    }
    let nm1 = n - 1;
    if nm1 >= 1 {
        for nmj in 1..=nm1 {
            let j = n - nmj;
            jj -= m - j + 1;
            w[j - 1] = 0.0;
            if v[j - 1] != 0.0 {
                let (ccos, ssin, tau);
                if v[n - 1].abs() < v[j - 1].abs() {
                    let ccotan = v[n - 1] / v[j - 1];
                    ssin = 0.5 / (0.25 + 0.25 * (ccotan * ccotan)).sqrt();
                    ccos = ssin * ccotan;
                    tau = if ccos.abs() * GIANT > 1.0 {
                        1.0 / ccos
                    } else {
                        1.0
                    };
                } else {
                    let ttan = v[j - 1] / v[n - 1];
                    ccos = 0.5 / (0.25 + 0.25 * (ttan * ttan)).sqrt();
                    ssin = ccos * ttan;
                    tau = ssin;
                }
                v[n - 1] = ssin * v[j - 1] + ccos * v[n - 1];
                v[j - 1] = tau;
                let mut l = jj;
                for i in j..=m {
                    let temp = ccos * s[l - 1] - ssin * w[i - 1];
                    w[i - 1] = ssin * s[l - 1] + ccos * w[i - 1];
                    s[l - 1] = temp;
                    l += 1;
                }
            }
        }
    }
    for i in 0..m {
        w[i] += v[n - 1] * u[i];
    }
    let mut sing = false;
    if nm1 >= 1 {
        for j in 1..=nm1 {
            if w[j - 1] != 0.0 {
                let (ccos, ssin, tau);
                if s[jj - 1].abs() < w[j - 1].abs() {
                    let ccotan = s[jj - 1] / w[j - 1];
                    ssin = 0.5 / (0.25 + 0.25 * ccotan.pw(2.0)).sqrt();
                    ccos = ssin * ccotan;
                    tau = if ccos.abs() * GIANT > 1.0 {
                        1.0 / ccos
                    } else {
                        1.0
                    };
                } else {
                    let ttan = w[j - 1] / s[jj - 1];
                    ccos = 0.5 / (0.25 + 0.25 * ttan.pw(2.0)).sqrt();
                    ssin = ccos * ttan;
                    tau = ssin;
                }
                let mut l = jj;
                for i in j..=m {
                    let temp = ccos * s[l - 1] + ssin * w[i - 1];
                    w[i - 1] = -ssin * s[l - 1] + ccos * w[i - 1];
                    s[l - 1] = temp;
                    l += 1;
                }
                w[j - 1] = tau;
            }
            if s[jj - 1] == 0.0 {
                sing = true;
            }
            jj += m - j + 1;
        }
    }
    let mut l = jj;
    for i in n..=m {
        s[l - 1] = w[i - 1];
        l += 1;
    }
    if s[jj - 1] == 0.0 {
        sing = true;
    }
    sing
}
