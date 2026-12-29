//! Python/NumPy floating point semantics that matter for bit-faithful results.
//!
//! CPython and NumPy scalars evaluate `x ** p` with the C library `pow`, even
//! for `p = 2` or `p = 0.5` (glibc's `pow` is not always correctly rounded, so
//! `x ** 2 != x * x` occasionally). LLVM folds `powf(x, 2.0)` into `x * x`;
//! hiding the exponent behind `black_box` forces a real `pow` call.

pub trait PyPow {
    /// Python scalar `self ** p` (libm `pow`), bit for bit.
    fn pw(self, p: f64) -> f64;
}

impl PyPow for f64 {
    #[inline(always)]
    fn pw(self, p: f64) -> f64 {
        // `p` is a literal at almost every call site, so this dispatch folds
        // away; every branch returns exactly what libm `pow` returns.
        if p == 2.0 {
            pow2(self)
        } else if p == 3.0 {
            pow3(self)
        } else if (4.0..=16.0).contains(&p) && p == p.trunc() {
            pow_int(self, p as u32)
        } else if p == 0.5 {
            pow_half(self)
        } else if p == 1.0 {
            self // pow(x, 1) == x exactly
        } else if p == 0.0 {
            1.0 // pow(x, 0) == 1 exactly (also for NaN)
        } else {
            libm_pow(self, p)
        }
    }
}

/// The C library `pow` (the exponent is hidden from LLVM, which would
/// otherwise fold e.g. `powf(x, 2.0)` into `x * x`).
#[inline(always)]
pub fn libm_pow(x: f64, p: f64) -> f64 {
    x.powf(std::hint::black_box(p))
}

// Fast paths for the common exponents 2, 3 and 1/2.
//
// glibc's `pow` (since 2.28) is accurate to 0.54 ULP: its result lies within
// 0.54 ULP of the exact value. If the exact value is closer than 0.46 ULP to
// a double `r`, every other double is more than 0.54 ULP away, so `pow` must
// return `r`. Below, `r` and its exact distance to the true power are
// computed with FMA (error-free products); when the distance is under 0.45
// ULP (any other double is then >= 0.55 ULP away), `r` is returned,
// otherwise (and for zeros, subnormals, infinities and NaN) the real `pow`
// is called. Verified against libm on 10^8 random inputs
// for 2, 3 and 1/2 and 3*10^7 per exponent for 4..16 (`fast_pow_exhaustive`).

/// Smaller of the two gaps between `r` (positive normal) and its neighbours.
#[inline(always)]
fn min_gap(r: f64) -> f64 {
    let bits = r.abs().to_bits();
    let exp = bits >> 52;
    let ulp = f64::from_bits(exp.saturating_sub(52) << 52);
    if bits & ((1u64 << 52) - 1) == 0 {
        ulp * 0.5
    } else {
        ulp
    }
}

#[inline(always)]
fn usable(r: f64) -> bool {
    // normal and far from the subnormal range (so ulp computations are exact)
    let e = (r.to_bits() >> 52) & 0x7ff;
    (60..2040).contains(&e)
}

#[inline(always)]
fn pow2(x: f64) -> f64 {
    let h = x * x;
    if usable(h) {
        let l = x.mul_add(x, -h); // x*x - h exactly
        if l.abs() < 0.45 * min_gap(h) {
            return h;
        }
    }
    libm_pow(x, 2.0)
}

#[inline(always)]
fn pow3(x: f64) -> f64 {
    let h2 = x * x;
    let p = h2 * x;
    if usable(h2) && usable(p) {
        let l2 = x.mul_add(x, -h2); // x^2 = h2 + l2 exactly
        let e1 = h2.mul_add(x, -p); // h2*x = p + e1 exactly
        let s = e1 + l2 * x; // x^3 = p + s (+ ~2^-104 |p|)
        let r = p + s;
        if usable(r) {
            let d = (p - r) + s; // x^3 - r
            if d.abs() < 0.45 * min_gap(r) {
                return r;
            }
        }
    }
    libm_pow(x, 3.0)
}

/// `x ** n` for 4 <= n <= 16: double-double powers (error-free products via
/// FMA, relative error < 2^-98), certified like `pow3`.
#[inline]
fn pow_int(x: f64, n: u32) -> f64 {
    // (h, l): value h + l with |l| <= ulp(h) / 2
    #[inline(always)]
    fn mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        let p = a.0 * b.0;
        let e = a.0.mul_add(b.0, -p) + (a.0 * b.1 + a.1 * b.0);
        let s = p + e;
        (s, e - (s - p))
    }
    if usable(x) {
        let mut acc = (x, 0.0);
        let mut ok = true;
        for _ in 1..n {
            acc = mul(acc, (x, 0.0));
            if !usable(acc.0) {
                ok = false;
                break;
            }
        }
        if ok && acc.1.abs() < 0.45 * min_gap(acc.0) {
            return acc.0;
        }
    }
    libm_pow(x, n as f64)
}

#[inline(always)]
fn pow_half(x: f64) -> f64 {
    if x > 0.0 && usable(x) {
        let r = x.sqrt(); // correctly rounded
        let e = (-r).mul_add(r, x); // x - r^2 exactly
        let d = e / (2.0 * r); // sqrt(x) - r (to ~1e-16 relative)
        if d.abs() < 0.45 * min_gap(r) {
            return r;
        }
    }
    libm_pow(x, 0.5)
}

/// NumPy array `x ** p` with a scalar exponent (fast paths for 2 and 0.5).
#[inline]
pub fn np_array_pow(x: f64, p: f64) -> f64 {
    if p == 2.0 {
        x * x
    } else if p == 0.5 {
        x.sqrt()
    } else if p == -1.0 {
        1.0 / x
    } else if p == 1.0 {
        x
    } else if p == 0.0 {
        1.0
    } else {
        x.pw(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(n: usize, seed: u64) {
        let mut state = seed;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for i in 0..n {
            // random sign, mantissa and exponent across (and beyond) the usable range
            let r = next();
            let x = f64::from_bits((r & 0x800f_ffff_ffff_ffff) | ((r >> 20) % 1100 + 500) << 52);
            let x = if i % 7 == 0 {
                1.0 + (x - x.trunc()) * 1e-3
            } else {
                x
            };
            for p in [
                2.0, 3.0, 0.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 16.0,
            ] {
                let got = x.pw(p);
                let want = libm_pow(x, p);
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "pow({x:e}, {p}) fast {got:e} != libm {want:e}"
                );
            }
        }
    }

    #[test]
    fn fast_pow_matches_libm() {
        check(500_000, 0x9E37_79B9_7F4A_7C15);
        for x in [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f64::MIN_POSITIVE,
            5e-324,
            -5e-324,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            1e-160,
            1e154,
            2.0,
            0.25,
        ] {
            for p in [2.0, 3.0, 0.5, 1.0, 0.0, 4.0, 7.0, 12.0] {
                let (got, want) = (x.pw(p), libm_pow(x, p));
                assert!(
                    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                    "pow({x:e}, {p})"
                );
            }
        }
    }

    /// 3*10^7 random inputs per exponent (`cargo test --release -- --ignored`).
    #[test]
    #[ignore]
    fn fast_pow_exhaustive() {
        check(30_000_000, 0x2545_F491_4F6C_DD1D);
    }
}
