//! Python/NumPy floating point semantics that matter for bit-faithful results.
//!
//! CPython and NumPy scalars evaluate `x ** p` with the C library `pow`, even
//! for `p = 2` or `p = 0.5` (glibc's `pow` is not always correctly rounded, so
//! `x ** 2 != x * x` occasionally). LLVM folds `powf(x, 2.0)` into `x * x`;
//! hiding the exponent behind `black_box` forces a real `pow` call.

pub trait PyPow {
    /// Python scalar `self ** p` (libm `pow`).
    fn pw(self, p: f64) -> f64;
}

impl PyPow for f64 {
    #[inline(always)]
    fn pw(self, p: f64) -> f64 {
        self.powf(std::hint::black_box(p))
    }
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
