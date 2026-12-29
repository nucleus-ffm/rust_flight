//! Minimal complex number type mirroring Python/NumPy complex arithmetic.
//!
//! RocketPy computes several derivatives with the complex-step method
//! (`Function.differentiate_complex_step`), evaluating composed Python
//! lambdas at `x + 1e-200j`. To reproduce those derivatives bit for bit,
//! every callable `Function` in this crate is evaluated on this type.
//!
//! Two flavours exist, as in RocketPy:
//! * CPython `complex` (`np == false`): the complex-step input and the
//!   `t = x - x_i` offsets inside interpolators;
//! * NumPy `complex128` (`np == true`): every value produced by evaluating an
//!   array-based Function (`np.float64 * complex -> np.complex128`) and every
//!   result of an operation involving such a value. NumPy differs from CPython
//!   in division (it multiplies by a reciprocal) and in integer powers.
//!
//! A purely real value (`im == 0`, `np == false`) behaves like a Python float.

use crate::pymath::PyPow;
use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct C {
    pub re: f64,
    pub im: f64,
    /// true for NumPy complex128 values
    pub np: bool,
}

impl C {
    /// A CPython complex number.
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        C { re, im, np: false }
    }
    /// A NumPy complex128 number.
    #[inline]
    pub const fn npc(re: f64, im: f64) -> Self {
        C { re, im, np: true }
    }
    /// A Python float.
    #[inline]
    pub const fn real(re: f64) -> Self {
        C {
            re,
            im: 0.0,
            np: false,
        }
    }
    #[inline]
    pub fn is_real(self) -> bool {
        self.im == 0.0 && !self.np
    }

    /// `self ** p` with a real exponent (Python float/complex or NumPy semantics).
    pub fn pw(self, p: f64) -> C {
        if self.is_real() {
            return C::real(self.re.pw(p));
        }
        if self.np {
            if p == 0.0 {
                return C::npc(1.0, 0.0);
            }
            if p == p.floor() && p.abs() < 100.0 {
                return np_powi(self, p as i64);
            }
            let r = libm_c::cpow(self, C::real(p));
            return C::npc(r.re, r.im);
        }
        if p == p.floor() && p.abs() <= 100.0 {
            c_powi(self, p as i64)
        } else {
            c_pow(self, C::real(p))
        }
    }
}

impl C {
    /// `np.arccos(x)`: libm `acos` for real input, glibc `cacos` for complex
    /// (NumPy's complex ufuncs call the C library; checked bit for bit).
    pub fn acos(self) -> C {
        if self.is_real() {
            C::real(self.re.acos())
        } else {
            libm_c::cacos(self).as_np()
        }
    }
    /// `np.sin(x)` (libm `sin` / glibc `csin`).
    pub fn sin(self) -> C {
        if self.is_real() {
            C::real(self.re.sin())
        } else {
            libm_c::csin(self).as_np()
        }
    }
    /// `np.sqrt(x)` (libm `sqrt` / glibc `csqrt`).
    pub fn sqrt(self) -> C {
        if self.is_real() {
            C::real(self.re.sqrt())
        } else {
            libm_c::csqrt(self).as_np()
        }
    }
    fn as_np(self) -> C {
        C::npc(self.re, self.im)
    }
    /// NumPy's complex ordering: by real part, then imaginary part.
    fn np_lt(a: C, b: C) -> bool {
        a.re < b.re || (a.re == b.re && a.im < b.im)
    }
    /// Python `min(self, other)` on NumPy scalars (returns `self` unless
    /// `other < self`).
    pub fn py_min(self, other: C) -> C {
        if C::np_lt(other, self) { other } else { self }
    }
    /// Python `max(self, other)` on NumPy scalars (returns `self` unless
    /// `other > self`).
    pub fn py_max(self, other: C) -> C {
        if C::np_lt(self, other) { other } else { self }
    }
}

/// The C library's complex functions, which NumPy's complex128 ufuncs use
/// (`npy_cacos` -> `cacos`, ...). A `#[repr(C)]` pair of doubles has the same
/// calling convention as C99 `double complex` on x86_64 SysV and AArch64.
mod libm_c {
    use super::C;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Cx {
        re: f64,
        im: f64,
    }

    unsafe extern "C" {
        #[link_name = "cacos"]
        fn c_cacos(z: Cx) -> Cx;
        #[link_name = "csin"]
        fn c_csin(z: Cx) -> Cx;
        #[link_name = "csqrt"]
        fn c_csqrt(z: Cx) -> Cx;
        #[link_name = "cpow"]
        fn c_cpow(a: Cx, b: Cx) -> Cx;
    }

    fn wrap(f: unsafe extern "C" fn(Cx) -> Cx, z: C) -> C {
        // SAFETY: pure libm functions on plain values.
        let r = unsafe { f(Cx { re: z.re, im: z.im }) };
        C::new(r.re, r.im)
    }
    pub fn cacos(z: C) -> C {
        wrap(c_cacos, z)
    }
    pub fn csin(z: C) -> C {
        wrap(c_csin, z)
    }
    pub fn csqrt(z: C) -> C {
        wrap(c_csqrt, z)
    }
    pub fn cpow(a: C, b: C) -> C {
        // SAFETY: pure libm function on plain values.
        let r = unsafe { c_cpow(Cx { re: a.re, im: a.im }, Cx { re: b.re, im: b.im }) };
        C::new(r.re, r.im)
    }
}

#[inline]
fn c_prod(a: C, b: C) -> C {
    C::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// CPython `_Py_c_quot`.
fn c_quot(a: C, b: C) -> C {
    let abs_breal = b.re.abs();
    let abs_bimag = b.im.abs();
    if abs_breal >= abs_bimag {
        if abs_breal == 0.0 {
            C::new(0.0, 0.0)
        } else {
            let ratio = b.im / b.re;
            let denom = b.re + b.im * ratio;
            C::new((a.re + a.im * ratio) / denom, (a.im - a.re * ratio) / denom)
        }
    } else if abs_bimag >= abs_breal {
        let ratio = b.re / b.im;
        let denom = b.re * ratio + b.im;
        C::new((a.re * ratio + a.im) / denom, (a.im * ratio - a.re) / denom)
    } else {
        C::new(f64::NAN, f64::NAN)
    }
}

/// NumPy complex division (`loops.c.src`: Smith's method with a reciprocal).
fn np_quot(a: C, b: C) -> C {
    let (in1r, in1i, in2r, in2i) = (a.re, a.im, b.re, b.im);
    let in2r_abs = in2r.abs();
    let in2i_abs = in2i.abs();
    if in2r_abs >= in2i_abs {
        if in2r_abs == 0.0 && in2i_abs == 0.0 {
            C::npc(in1r / in2r_abs, in1i / in2r_abs)
        } else {
            let rat = in2i / in2r;
            let scl = 1.0 / (in2r + in2i * rat);
            C::npc((in1r + in1i * rat) * scl, (in1i - in1r * rat) * scl)
        }
    } else {
        let rat = in2r / in2i;
        let scl = 1.0 / (in2i + in2r * rat);
        C::npc((in1r * rat + in1i) * scl, (in1i * rat - in1r) * scl)
    }
}

/// NumPy `nc_pow` for small integer exponents.
fn np_powi(a: C, n: i64) -> C {
    let mul = |x: C, y: C| C::npc(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re);
    match n {
        1 => C::npc(a.re, a.im),
        2 => mul(a, a),
        3 => mul(mul(a, a), a),
        _ => {
            let un = n.abs();
            let mut mask: i64 = 1;
            let mut aa = C::npc(1.0, 0.0);
            let mut p = C::npc(a.re, a.im);
            loop {
                if un & mask != 0 {
                    aa = mul(aa, p);
                }
                mask <<= 1;
                if un < mask || mask <= 0 {
                    break;
                }
                p = mul(p, p);
            }
            if n < 0 {
                np_quot(C::npc(1.0, 0.0), aa)
            } else {
                aa
            }
        }
    }
}

fn c_powu(x: C, n: i64) -> C {
    let mut r = C::new(1.0, 0.0);
    let mut p = x;
    let mut mask: i64 = 1;
    while mask > 0 && n >= mask {
        if n & mask != 0 {
            r = c_prod(r, p);
        }
        mask <<= 1;
        p = c_prod(p, p);
    }
    r
}

fn c_powi(x: C, n: i64) -> C {
    if n > 0 {
        c_powu(x, n)
    } else {
        c_quot(C::new(1.0, 0.0), c_powu(x, -n))
    }
}

/// CPython `_Py_c_pow`.
fn c_pow(a: C, b: C) -> C {
    if b.re == 0.0 && b.im == 0.0 {
        return C::new(1.0, 0.0);
    }
    if a.re == 0.0 && a.im == 0.0 {
        return C::new(0.0, 0.0);
    }
    let vabs = a.re.hypot(a.im);
    let mut len = vabs.pw(b.re);
    let at = a.im.atan2(a.re);
    let mut phase = at * b.re;
    if b.im != 0.0 {
        len /= (at * b.im).exp();
        phase += b.im * vabs.ln();
    }
    C::new(len * phase.cos(), len * phase.sin())
}

// Python >= 3.14 mixed-mode semantics: a real (float) operand of a CPython
// complex does not get a zero imaginary part. NumPy always promotes to
// complex; the resulting values are identical except for signed zeros (which
// never matter here), so the same formulas are used and only the `np` flag
// propagates.
impl Add for C {
    type Output = C;
    #[inline]
    fn add(self, o: C) -> C {
        let np = self.np || o.np;
        let (re, im) = if o.im == 0.0 && !o.np {
            (self.re + o.re, self.im)
        } else if self.im == 0.0 && !self.np {
            (self.re + o.re, o.im)
        } else {
            (self.re + o.re, self.im + o.im)
        };
        C { re, im, np }
    }
}
impl Sub for C {
    type Output = C;
    #[inline]
    fn sub(self, o: C) -> C {
        let np = self.np || o.np;
        let (re, im) = if o.im == 0.0 && !o.np {
            (self.re - o.re, self.im)
        } else if self.im == 0.0 && !self.np {
            (self.re - o.re, -o.im)
        } else {
            (self.re - o.re, self.im - o.im)
        };
        C { re, im, np }
    }
}
impl Mul for C {
    type Output = C;
    #[inline]
    fn mul(self, o: C) -> C {
        let np = self.np || o.np;
        let r = if o.im == 0.0 && !o.np {
            C::new(self.re * o.re, self.im * o.re)
        } else if self.im == 0.0 && !self.np {
            C::new(self.re * o.re, self.re * o.im)
        } else {
            c_prod(self, o)
        };
        C {
            re: r.re,
            im: r.im,
            np,
        }
    }
}
impl Div for C {
    type Output = C;
    #[inline]
    fn div(self, o: C) -> C {
        if self.np || o.np {
            return np_quot(self, o);
        }
        if o.is_real() {
            return C::new(self.re / o.re, self.im / o.re);
        }
        c_quot(self, o)
    }
}
impl Neg for C {
    type Output = C;
    #[inline]
    fn neg(self) -> C {
        C {
            re: -self.re,
            im: -self.im,
            np: self.np,
        }
    }
}
impl Add<f64> for C {
    type Output = C;
    #[inline]
    fn add(self, o: f64) -> C {
        self + C::real(o)
    }
}
impl Sub<f64> for C {
    type Output = C;
    #[inline]
    fn sub(self, o: f64) -> C {
        self - C::real(o)
    }
}
impl Mul<f64> for C {
    type Output = C;
    #[inline]
    fn mul(self, o: f64) -> C {
        self * C::real(o)
    }
}
impl Div<f64> for C {
    type Output = C;
    #[inline]
    fn div(self, o: f64) -> C {
        self / C::real(o)
    }
}
