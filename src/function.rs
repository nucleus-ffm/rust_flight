//! Port of `rocketpy.mathutils.function.Function` (1-D part).
//!
//! The semantics deliberately mirror RocketPy, because the numerical results
//! of a simulation depend on them:
//! * array sources are interpolated with linear / natural cubic spline /
//!   akima / pchip / polynomial and extrapolated with constant / natural / zero;
//! * arithmetic between two array Functions on the *same* grid yields an
//!   array Function (using the left operand's interpolation), otherwise a lazy
//!   callable is created;
//! * scalar operands keep the grid of the array operand;
//! * callables are evaluated on complex numbers so complex-step derivatives
//!   are available, exactly as RocketPy does with Python lambdas.

use crate::complex::C;
use crate::pymath::PyPow;
use std::cell::{Cell, OnceCell};
use std::fmt;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interp {
    Linear,
    Spline,
    Akima,
    Pchip,
    Polynomial,
}

impl Interp {
    pub fn parse(s: &str) -> Interp {
        match s.to_lowercase().as_str() {
            "linear" => Interp::Linear,
            "akima" => Interp::Akima,
            "pchip" => Interp::Pchip,
            "polynomial" => Interp::Polynomial,
            _ => Interp::Spline,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extrap {
    Constant,
    Natural,
    Zero,
}

impl Extrap {
    pub fn parse(s: &str) -> Extrap {
        match s.to_lowercase().as_str() {
            "natural" => Extrap::Natural,
            "zero" => Extrap::Zero,
            _ => Extrap::Constant,
        }
    }
}

enum Poly {
    Linear {
        slopes: Vec<f64>,
    },
    Cubic {
        a: Vec<f64>,
        b: Vec<f64>,
        c: Vec<f64>,
        d: Vec<f64>,
    },
    /// Ascending coefficients.
    Polynomial {
        coeffs: Vec<f64>,
    },
}

/// A 1-D sampled function with its interpolation/extrapolation strategy.
pub struct ArrayFn {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub interp: Interp,
    pub extrap: Extrap,
    poly: Poly,
    cum: OnceCell<Vec<f64>>,
    /// Last interval found (evaluations mostly move forward in time).
    hint: Cell<usize>,
}

/// numpy.linspace(start, stop, num) with endpoint=True.
pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return vec![];
    }
    if num == 1 {
        return vec![start];
    }
    let div = (num - 1) as f64;
    let step = (stop - start) / div;
    let mut v: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    v[num - 1] = stop;
    v
}

/// `bisect_left(x, xq)` clamped like RocketPy's `_find_index`; returns the
/// interval index `i` (i.e. `_find_index(...) - 1`).
#[inline]
fn interval_index(x: &[f64], xq: f64) -> usize {
    let n = x.len();
    let idx = x.partition_point(|&v| v < xq);
    let idx = if idx < 1 {
        1
    } else if idx < n {
        idx
    } else {
        n - 1
    };
    idx - 1
}

/// Port of LAPACK `dgtsv` for a single right-hand side (what
/// `scipy.linalg.solve_banded((1, 1), ...)` calls).
fn dgtsv(mut dl: Vec<f64>, mut d: Vec<f64>, mut du: Vec<f64>, mut b: Vec<f64>) -> Vec<f64> {
    let n = d.len();
    if n == 0 {
        return b;
    }
    if n == 1 {
        b[0] /= d[0];
        return b;
    }
    // Forward elimination with partial pivoting (0-based indices).
    for i in 0..n.saturating_sub(2) {
        if d[i].abs() >= dl[i].abs() {
            let fact = dl[i] / d[i];
            d[i + 1] -= fact * du[i];
            b[i + 1] -= fact * b[i];
            dl[i] = 0.0;
        } else {
            let fact = d[i] / dl[i];
            d[i] = dl[i];
            let temp = d[i + 1];
            d[i + 1] = du[i] - fact * temp;
            dl[i] = du[i + 1];
            du[i + 1] = -fact * dl[i];
            du[i] = temp;
            let temp = b[i];
            b[i] = b[i + 1];
            b[i + 1] = temp - fact * b[i + 1];
        }
    }
    let i = n - 2;
    if d[i].abs() >= dl[i].abs() {
        let fact = dl[i] / d[i];
        d[i + 1] -= fact * du[i];
        b[i + 1] -= fact * b[i];
    } else {
        let fact = d[i] / dl[i];
        d[i] = dl[i];
        let temp = d[i + 1];
        d[i + 1] = du[i] - fact * temp;
        du[i] = temp;
        let temp = b[i];
        b[i] = b[i + 1];
        b[i + 1] = temp - fact * b[i + 1];
    }
    // Back substitution.
    b[n - 1] /= d[n - 1];
    b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2];
    for i in (0..n.saturating_sub(2)).rev() {
        b[i] = (b[i] - du[i] * b[i + 1] - dl[i] * b[i + 2]) / d[i];
    }
    b
}

fn diff(v: &[f64]) -> Vec<f64> {
    v.windows(2).map(|w| w[1] - w[0]).collect()
}

fn fit_spline(x: &[f64], y: &[f64]) -> Poly {
    let n = x.len();
    let h = diff(x);
    // banded rows: 0 = super, 1 = diag, 2 = sub (scipy layout)
    let mut sup = vec![0.0; n];
    let mut diag = vec![0.0; n];
    let mut sub = vec![0.0; n];
    diag[0] = 1.0;
    diag[n - 1] = 1.0;
    let k = n.saturating_sub(2);
    sub[..k].copy_from_slice(&h[..k]);
    for j in 1..n.saturating_sub(1) {
        diag[j] = 2.0 * (h[j - 1] + h[j]);
    }
    if n > 2 {
        sup[2..n].copy_from_slice(&h[1..n - 1]);
    }
    let mut rhs = vec![0.0; n];
    for i in 1..n.saturating_sub(1) {
        rhs[i] = 3.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
    }
    let du: Vec<f64> = sup[1..].to_vec();
    let dl: Vec<f64> = sub[..n - 1].to_vec();
    let c = dgtsv(dl, diag, du, rhs);
    let mut a = Vec::with_capacity(n - 1);
    let mut b = Vec::with_capacity(n - 1);
    let mut cc = Vec::with_capacity(n - 1);
    let mut d = Vec::with_capacity(n - 1);
    for i in 0..n - 1 {
        a.push(y[i]);
        b.push((y[i + 1] - y[i]) / h[i] - h[i] * (2.0 * c[i] + c[i + 1]) / 3.0);
        cc.push(c[i]);
        d.push((c[i + 1] - c[i]) / (3.0 * h[i]));
    }
    Poly::Cubic { a, b, c: cc, d }
}

fn hermite_from_slopes(x: &[f64], y: &[f64], t: &[f64]) -> Poly {
    let n = x.len();
    let h = diff(x);
    let m: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
    let mut a = Vec::with_capacity(n - 1);
    let mut b = Vec::with_capacity(n - 1);
    let mut c = Vec::with_capacity(n - 1);
    let mut d = Vec::with_capacity(n - 1);
    for i in 0..n - 1 {
        a.push(y[i]);
        b.push(t[i]);
        c.push((3.0 * m[i] - 2.0 * t[i] - t[i + 1]) / h[i]);
        d.push((t[i] + t[i + 1] - 2.0 * m[i]) / (h[i] * h[i]));
    }
    Poly::Cubic { a, b, c, d }
}

fn fit_akima(x: &[f64], y: &[f64]) -> Poly {
    let n = x.len();
    let h = diff(x);
    let m: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
    if n == 2 {
        return Poly::Cubic {
            a: vec![y[0]],
            b: vec![m[0]],
            c: vec![0.0],
            d: vec![0.0],
        };
    }
    let mut me = vec![0.0; n + 3];
    me[2..n + 1].copy_from_slice(&m);
    me[1] = 2.0 * m[0] - m[1];
    me[0] = 2.0 * me[1] - m[0];
    me[n + 1] = 2.0 * m[n - 2] - m[n - 3];
    me[n + 2] = 2.0 * me[n + 1] - m[n - 2];
    let dm: Vec<f64> = me.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
    let mut t = vec![0.0; n];
    for i in 0..n {
        let w1 = dm[i + 2];
        let w2 = dm[i];
        let ml = me[i + 1];
        let mr = me[i + 2];
        let wsum = w1 + w2;
        t[i] = if wsum > 0.0 {
            (w1 * ml + w2 * mr) / wsum
        } else {
            0.5 * (ml + mr)
        };
    }
    hermite_from_slopes(x, y, &t)
}

fn pchip_edge_slope(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    let mut t = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    let sign = |v: f64| {
        if v > 0.0 {
            1.0
        } else if v < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    if sign(t) != sign(m0) {
        t = 0.0;
    } else if sign(m0) != sign(m1) && t.abs() > 3.0 * m0.abs() {
        t = 3.0 * m0;
    }
    t
}

fn fit_pchip(x: &[f64], y: &[f64]) -> Poly {
    let n = x.len();
    let h = diff(x);
    let m: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
    let mut t = vec![0.0; n];
    if n > 2 {
        for i in 1..n - 1 {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            if m[i - 1] * m[i] <= 0.0 {
                t[i] = 0.0;
            } else {
                t[i] = (w1 + w2) / (w1 / m[i - 1] + w2 / m[i]);
            }
        }
    }
    let (h1a, m1a) = if n > 2 { (h[1], m[1]) } else { (h[0], m[0]) };
    t[0] = pchip_edge_slope(h[0], h1a, m[0], m1a);
    let (hb, mb) = if n > 2 {
        (h[n - 3], m[n - 3])
    } else {
        (h[n - 2], m[n - 2])
    };
    t[n - 1] = pchip_edge_slope(h[n - 2], hb, m[n - 2], mb);
    hermite_from_slopes(x, y, &t)
}

fn fit_polynomial(x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
    let n = x.len();
    let deg = (n - 1) as f64;
    let amax = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if amax.pw(deg) > 1e308 {
        return None;
    }
    // np.vander(x, increasing=True): powers by cumulative product.
    let v: Vec<Vec<f64>> = x
        .iter()
        .map(|&xi| {
            let mut row = vec![1.0; n];
            if n > 1 {
                row[1] = xi;
                for k in 2..n {
                    row[k] = row[k - 1] * xi;
                }
            }
            row
        })
        .collect();
    crate::lapack::dgesv(&v, y)
}

impl ArrayFn {
    /// Build from already sorted, unique x values.
    pub fn new(x: Vec<f64>, y: Vec<f64>, interp: Interp, extrap: Extrap) -> ArrayFn {
        assert_eq!(x.len(), y.len());
        assert!(!x.is_empty(), "empty Function source");
        let mut interp = interp;
        let poly = if x.len() < 2 {
            Poly::Linear { slopes: vec![] }
        } else {
            match interp {
                Interp::Linear => Poly::Linear {
                    slopes: (0..x.len() - 1)
                        .map(|i| (y[i + 1] - y[i]) / (x[i + 1] - x[i]))
                        .collect(),
                },
                Interp::Spline => fit_spline(&x, &y),
                Interp::Akima => fit_akima(&x, &y),
                Interp::Pchip => fit_pchip(&x, &y),
                Interp::Polynomial => match fit_polynomial(&x, &y) {
                    Some(coeffs) => Poly::Polynomial { coeffs },
                    None => {
                        interp = Interp::Spline;
                        fit_spline(&x, &y)
                    }
                },
            }
        };
        ArrayFn {
            x,
            y,
            interp,
            extrap,
            poly,
            cum: OnceCell::new(),
            hint: Cell::new(0),
        }
    }

    #[inline]
    pub fn x_min(&self) -> f64 {
        self.x[0]
    }
    #[inline]
    pub fn x_max(&self) -> f64 {
        *self.x.last().unwrap()
    }

    // ---------------- interpolator (polynomial pieces) ----------------
    /// `interval_index(&self.x, xq)`, trying the last interval and its
    /// successor before the binary search. Interval `j` is the answer
    /// exactly when `x[j] < xq <= x[j + 1]` (open at the clamped ends).
    #[inline]
    fn find(&self, xq: f64) -> usize {
        let x = &self.x;
        let n = x.len();
        if n < 2 {
            return interval_index(x, xq);
        }
        let fits = |j: usize| (j == 0 || x[j] < xq) && (j == n - 2 || xq <= x[j + 1]);
        let h = self.hint.get();
        if h + 1 < n {
            if fits(h) {
                return h;
            }
            if h + 2 < n && fits(h + 1) {
                self.hint.set(h + 1);
                return h + 1;
            }
        }
        let j = interval_index(x, xq);
        self.hint.set(j);
        j
    }

    fn interp_eval(&self, xq: f64) -> f64 {
        self.interp_eval_v(xq, false)
    }

    /// `vec = true` mirrors RocketPy's vectorized (numpy array) evaluation,
    /// where `t**2` is computed as `t*t`.
    fn interp_eval_v(&self, xq: f64, vec: bool) -> f64 {
        match &self.poly {
            Poly::Linear { slopes } => {
                if slopes.is_empty() {
                    return self.y[0];
                }
                let i = self.find(xq);
                self.y[i] + slopes[i] * (xq - self.x[i])
            }
            Poly::Cubic { a, b, c, d } => {
                let i = self.find(xq);
                let t = xq - self.x[i];
                let t2 = if vec { t * t } else { t.pw(2.0) };
                a[i] + b[i] * t + c[i] * t2 + d[i] * t.pw(3.0)
            }
            Poly::Polynomial { coeffs } => {
                let mut r = coeffs[coeffs.len() - 1];
                for c in coeffs.iter().rev().skip(1) {
                    r = r * xq + c;
                }
                r
            }
        }
    }

    fn interp_eval_c(&self, xq: C) -> C {
        match &self.poly {
            Poly::Linear { slopes } => {
                if slopes.is_empty() {
                    return C::real(self.y[0]);
                }
                let i = self.find(xq.re);
                C::npc(self.y[i], 0.0) + C::npc(slopes[i], 0.0) * (xq - self.x[i])
            }
            Poly::Cubic { a, b, c, d } => {
                let i = self.find(xq.re);
                let t = xq - self.x[i];
                C::npc(a[i], 0.0)
                    + C::npc(b[i], 0.0) * t
                    + C::npc(c[i], 0.0) * t.pw(2.0)
                    + C::npc(d[i], 0.0) * t.pw(3.0)
            }
            Poly::Polynomial { coeffs } => {
                let mut r = C::npc(coeffs[coeffs.len() - 1], 0.0);
                for c in coeffs.iter().rev().skip(1) {
                    r = r * xq + C::npc(*c, 0.0);
                }
                r
            }
        }
    }

    fn interp_deriv(&self, xq: f64) -> f64 {
        self.interp_deriv_v(xq, false)
    }

    /// `vec = true`: NumPy-vectorized evaluation (`t**2` is `t*t`).
    fn interp_deriv_v(&self, xq: f64, vec: bool) -> f64 {
        match &self.poly {
            Poly::Linear { slopes } => {
                if slopes.is_empty() {
                    return 0.0;
                }
                slopes[self.find(xq)]
            }
            Poly::Cubic { b, c, d, .. } => {
                let i = self.find(xq);
                let t = xq - self.x[i];
                let t2 = if vec { t * t } else { t.pw(2.0) };
                b[i] + 2.0 * c[i] * t + 3.0 * d[i] * t2
            }
            Poly::Polynomial { coeffs } => {
                let dc: Vec<f64> = if coeffs.len() > 1 {
                    (1..coeffs.len()).map(|k| coeffs[k] * k as f64).collect()
                } else {
                    vec![0.0]
                };
                let mut r = dc[dc.len() - 1];
                for c in dc.iter().rev().skip(1) {
                    r = r * xq + c;
                }
                r
            }
        }
    }

    fn interp_deriv2(&self, xq: f64) -> f64 {
        match &self.poly {
            Poly::Linear { .. } => 0.0,
            Poly::Cubic { c, d, .. } => {
                let i = self.find(xq);
                let t = xq - self.x[i];
                2.0 * c[i] + 6.0 * d[i] * t
            }
            Poly::Polynomial { coeffs } => {
                if coeffs.len() < 3 {
                    return 0.0;
                }
                let dc: Vec<f64> = (2..coeffs.len())
                    .map(|k| coeffs[k] * (k * (k - 1)) as f64)
                    .collect();
                let mut r = dc[dc.len() - 1];
                for c in dc.iter().rev().skip(1) {
                    r = r * xq + c;
                }
                r
            }
        }
    }

    fn cum(&self) -> &Vec<f64> {
        self.cum.get_or_init(|| {
            let n = self.x.len();
            let mut cum = vec![0.0; n];
            match &self.poly {
                Poly::Linear { .. } => {
                    for i in 0..n - 1 {
                        let h = self.x[i + 1] - self.x[i];
                        let area = 0.5 * (self.y[i] + self.y[i + 1]) * h;
                        cum[i + 1] = cum[i] + area;
                    }
                }
                Poly::Cubic { a, b, c, d } => {
                    for i in 0..n - 1 {
                        let h = self.x[i + 1] - self.x[i];
                        let h2 = h * h;
                        let h3 = h2 * h;
                        let h4 = h3 * h;
                        let piece = a[i] * h + b[i] * h2 / 2.0 + c[i] * h3 / 3.0 + d[i] * h4 / 4.0;
                        cum[i + 1] = cum[i] + piece;
                    }
                }
                Poly::Polynomial { .. } => {}
            }
            cum
        })
    }

    /// Antiderivative of the interpolating polynomial pieces.
    fn interp_integral(&self, xq: f64) -> f64 {
        self.interp_integral_v(xq, false)
    }

    fn interp_integral_v(&self, xq: f64, vec: bool) -> f64 {
        match &self.poly {
            Poly::Linear { slopes } => {
                if slopes.is_empty() {
                    return self.y[0] * (xq - self.x[0]);
                }
                let cum = self.cum();
                let i = self.find(xq);
                let t = xq - self.x[i];
                let t2 = if vec { t * t } else { t.pw(2.0) };
                cum[i] + self.y[i] * t + slopes[i] * t2 / 2.0
            }
            Poly::Cubic { a, b, c, d } => {
                let cum = self.cum();
                let i = self.find(xq);
                let t = xq - self.x[i];
                let t2 = if vec { t * t } else { t.pw(2.0) };
                cum[i]
                    + a[i] * t
                    + b[i] * t2 / 2.0
                    + c[i] * t.pw(3.0) / 3.0
                    + d[i] * t.pw(4.0) / 4.0
            }
            Poly::Polynomial { coeffs } => {
                // antiderivative coefficients [0, c0/1, c1/2, ...]
                let mut ic = vec![0.0];
                for (k, c) in coeffs.iter().enumerate() {
                    ic.push(c / (k + 1) as f64);
                }
                let mut r = ic[ic.len() - 1];
                for c in ic.iter().rev().skip(1) {
                    r = r * xq + c;
                }
                r
            }
        }
    }

    fn interp_definite(&self, a: f64, b: f64) -> f64 {
        self.interp_integral(b) - self.interp_integral(a)
    }

    // ---------------- extrapolators ----------------
    fn extrap_eval(&self, xq: f64) -> f64 {
        match self.extrap {
            Extrap::Zero => 0.0,
            Extrap::Constant => {
                if xq < self.x_min() {
                    self.y[0]
                } else if xq > self.x_max() {
                    *self.y.last().unwrap()
                } else {
                    f64::NAN
                }
            }
            Extrap::Natural => self.interp_eval(xq),
        }
    }

    fn extrap_definite(&self, a: f64, b: f64) -> f64 {
        match self.extrap {
            Extrap::Zero => 0.0,
            Extrap::Constant => self.extrap_eval((a + b) / 2.0) * (b - a),
            Extrap::Natural => self.interp_definite(a, b),
        }
    }

    // ---------------- evaluator (routing) ----------------
    #[inline]
    pub fn eval(&self, xq: f64) -> f64 {
        if self.extrap == Extrap::Natural {
            return self.interp_eval(xq);
        }
        if self.x_min() <= xq && xq <= self.x_max() {
            self.interp_eval(xq)
        } else {
            self.extrap_eval(xq)
        }
    }

    /// Vectorized evaluation (RocketPy uses it for 10 or more points).
    pub fn eval_vec(&self, xq: f64) -> f64 {
        if self.extrap == Extrap::Natural {
            return self.interp_eval_v(xq, true);
        }
        if self.x_min() <= xq && xq <= self.x_max() {
            self.interp_eval_v(xq, true)
        } else {
            match self.extrap {
                Extrap::Zero => 0.0,
                Extrap::Constant => {
                    if xq < self.x_min() {
                        self.y[0]
                    } else {
                        *self.y.last().unwrap()
                    }
                }
                Extrap::Natural => unreachable!(),
            }
        }
    }

    /// Vectorized evaluator antiderivative (`PolationEvaluator1D.integral`
    /// with an array argument).
    pub fn integral_vec(&self, xq: f64) -> f64 {
        if self.extrap == Extrap::Natural {
            return self.interp_integral_v(xq, true);
        }
        if xq < self.x_min() {
            -self.extrap_definite(xq, self.x_min())
        } else if xq <= self.x_max() {
            self.interp_integral_v(xq, true) - self.interp_integral(self.x_min())
        } else {
            let base = self.interp_definite(self.x_min(), self.x_max());
            base + self.extrap_definite(self.x_max(), xq)
        }
    }

    pub fn eval_c(&self, xq: C) -> C {
        if xq.is_real() {
            return C::real(self.eval(xq.re));
        }
        if self.extrap == Extrap::Natural {
            return self.interp_eval_c(xq);
        }
        if self.x_min() <= xq.re && xq.re <= self.x_max() {
            self.interp_eval_c(xq)
        } else {
            // constant / zero extrapolators return real floats
            C::real(self.extrap_eval(xq.re))
        }
    }

    pub fn derivative(&self, xq: f64) -> f64 {
        if self.extrap == Extrap::Natural || (self.x_min() <= xq && xq <= self.x_max()) {
            self.interp_deriv(xq)
        } else {
            0.0
        }
    }

    /// Vectorized evaluator derivative (`_evaluator.derivative(array)`).
    pub fn derivative_vec(&self, xq: f64) -> f64 {
        if self.extrap == Extrap::Natural || (self.x_min() <= xq && xq <= self.x_max()) {
            self.interp_deriv_v(xq, true)
        } else {
            0.0
        }
    }

    pub fn second_derivative(&self, xq: f64) -> f64 {
        if self.extrap == Extrap::Natural || (self.x_min() <= xq && xq <= self.x_max()) {
            self.interp_deriv2(xq)
        } else {
            0.0
        }
    }

    /// Evaluator antiderivative anchored at x_min.
    pub fn integral(&self, xq: f64) -> f64 {
        if self.extrap == Extrap::Natural {
            return self.interp_integral(xq);
        }
        if xq < self.x_min() {
            -self.extrap_definite(xq, self.x_min())
        } else if xq <= self.x_max() {
            self.interp_definite(self.x_min(), xq)
        } else {
            let base = self.interp_definite(self.x_min(), self.x_max());
            base + self.extrap_definite(self.x_max(), xq)
        }
    }

    pub fn definite_integral(&self, a: f64, b: f64) -> f64 {
        self.integral(b) - self.integral(a)
    }
}

type Callable = Rc<dyn Fn(C) -> C>;

/// A 1-D RocketPy `Function`.
#[derive(Clone)]
pub enum Function {
    Scalar(f64),
    Array(Rc<ArrayFn>),
    Callable(Callable),
}

impl fmt::Debug for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Function::Scalar(v) => write!(f, "Function::Scalar({v})"),
            Function::Array(a) => write!(
                f,
                "Function::Array(n={}, {:?}, {:?})",
                a.x.len(),
                a.interp,
                a.extrap
            ),
            Function::Callable(_) => write!(f, "Function::Callable"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[inline]
fn op_c(op: Op, a: C, b: C) -> C {
    match op {
        Op::Add => a + b,
        Op::Sub => a - b,
        Op::Mul => a * b,
        Op::Div => a / b,
        Op::Pow => {
            debug_assert!(b.is_real());
            a.pw(b.re)
        }
    }
}

#[inline]
fn op_f(op: Op, a: f64, b: f64) -> f64 {
    match op {
        Op::Add => a + b,
        Op::Sub => a - b,
        Op::Mul => a * b,
        Op::Div => a / b,
        Op::Pow => a.pw(b),
    }
}

/// numpy elementwise op as used by RocketPy on array images. Division uses
/// `_safe_truediv` (nan_to_num). `scalar_exponent` enables numpy's fast
/// paths for `array ** scalar`.
#[inline]
fn op_np(op: Op, a: f64, b: f64, scalar_exponent: bool) -> f64 {
    match op {
        Op::Div => {
            let r = a / b;
            if r.is_nan() {
                0.0
            } else if r == f64::INFINITY {
                f64::MAX
            } else if r == f64::NEG_INFINITY {
                -f64::MAX
            } else {
                r
            }
        }
        Op::Pow if scalar_exponent => crate::pymath::np_array_pow(a, b),
        _ => op_f(op, a, b),
    }
}

impl Function {
    // ---------------------------------------------------------------- builders
    pub fn constant(v: f64) -> Function {
        Function::Scalar(v)
    }

    /// Array Function from (x, y) points. Points are sorted by x (like
    /// RocketPy's validation). `interp`/`extrap` default to spline/constant.
    pub fn from_points(
        points: &[(f64, f64)],
        interp: Option<Interp>,
        extrap: Option<Extrap>,
    ) -> Function {
        let mut pts = points.to_vec();
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let x = pts.iter().map(|p| p.0).collect();
        let y = pts.iter().map(|p| p.1).collect();
        Function::from_sorted(x, y, interp, extrap)
    }

    pub fn from_sorted(
        x: Vec<f64>,
        y: Vec<f64>,
        interp: Option<Interp>,
        extrap: Option<Extrap>,
    ) -> Function {
        Function::Array(Rc::new(ArrayFn::new(
            x,
            y,
            interp.unwrap_or(Interp::Spline),
            extrap.unwrap_or(Extrap::Constant),
        )))
    }

    pub fn from_fn<F: Fn(C) -> C + 'static>(f: F) -> Function {
        Function::Callable(Rc::new(f))
    }

    /// A callable that only makes sense on real inputs (complex-step derivative
    /// is not available, like Python callables using `min`/`max`).
    pub fn from_real_fn<F: Fn(f64) -> f64 + 'static>(f: F) -> Function {
        Function::Callable(Rc::new(move |x: C| C::real(f(x.re))))
    }

    /// `Function(other_function, interpolation, extrapolation)` copy
    /// constructor: array sources get fresh interpolation settings
    /// (defaults spline/constant).
    pub fn recast(&self, interp: Option<Interp>, extrap: Option<Extrap>) -> Function {
        match self {
            Function::Array(a) => Function::from_sorted(a.x.clone(), a.y.clone(), interp, extrap),
            other => other.clone(),
        }
    }

    // ---------------------------------------------------------------- queries
    pub fn is_array(&self) -> bool {
        matches!(self, Function::Array(_))
    }

    pub fn array(&self) -> Option<&ArrayFn> {
        match self {
            Function::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn x_array(&self) -> &[f64] {
        &self.array().expect("array Function expected").x
    }

    pub fn y_array(&self) -> &[f64] {
        &self.array().expect("array Function expected").y
    }

    /// `get_value_opt(x)`.
    #[inline]
    pub fn get(&self, x: f64) -> f64 {
        match self {
            Function::Scalar(v) => *v,
            Function::Array(a) => a.eval(x),
            Function::Callable(f) => f(C::real(x)).re,
        }
    }

    #[inline]
    pub fn get_c(&self, x: C) -> C {
        match self {
            Function::Scalar(v) => C::real(*v),
            Function::Array(a) => a.eval_c(x),
            Function::Callable(f) => f(x),
        }
    }

    /// `get_value(array)`: arrays with 10 or more points use numpy's
    /// vectorized arithmetic, smaller ones are evaluated point by point.
    pub fn get_vectorized(&self, xs: &[f64]) -> Vec<f64> {
        match self {
            Function::Array(a) if xs.len() >= 10 => xs.iter().map(|&x| a.eval_vec(x)).collect(),
            _ => xs.iter().map(|&x| self.get(x)).collect(),
        }
    }

    pub fn get_many(&self, xs: &[f64]) -> Vec<f64> {
        xs.iter().map(|&x| self.get(x)).collect()
    }

    /// `Function.differentiate(x, dx, order)`.
    pub fn differentiate(&self, x: f64, dx: f64, order: u8) -> f64 {
        if let Function::Array(a) = self {
            return if order == 1 {
                a.derivative(x)
            } else {
                a.second_derivative(x)
            };
        }
        if order == 1 {
            (self.get(x + dx) - self.get(x - dx)) / (2.0 * dx)
        } else {
            (self.get(x + dx) - 2.0 * self.get(x) + self.get(x - dx)) / dx.pw(2.0)
        }
    }

    /// `Function.differentiate_complex_step(x)` with dx = 1e-200.
    pub fn differentiate_complex_step(&self, x: f64) -> f64 {
        let dx = 1e-200;
        self.get_c(C::new(x, dx)).im / dx
    }

    /// `differentiate_complex_step(x)` for a NumPy float64 `x`: the step
    /// `x + 1e-200j` is then a NumPy complex128 (`np.float64 + complex`).
    pub fn differentiate_complex_step_np(&self, x: f64) -> f64 {
        let dx = 1e-200;
        self.get_c(C::npc(x, dx)).im / dx
    }

    /// Definite integral (analytic for arrays, adaptive Gauss-Kronrod otherwise).
    pub fn integral(&self, a: f64, b: f64) -> f64 {
        let (mut a, mut b) = (a, b);
        let sign = if b > a {
            1.0
        } else if b < a {
            std::mem::swap(&mut a, &mut b);
            -1.0
        } else {
            return 0.0;
        };
        match self {
            Function::Array(arr) => sign * arr.definite_integral(a, b),
            _ => sign * adaptive_gk(&|x| self.get(x), a, b, 1e-4, 1e-3, 0),
        }
    }

    /// `Function.integral_function()` for array sources (100 datapoints).
    pub fn integral_function(&self, datapoints: usize) -> Function {
        match self {
            Function::Array(arr) => {
                let lower = arr.x_min();
                let upper = arr.x_max();
                let xs = linspace(lower, upper, datapoints);
                let base = arr.integral(lower);
                let ys = xs.iter().map(|&x| arr.integral_vec(x) - base).collect();
                Function::from_sorted(xs, ys, None, None)
            }
            Function::Scalar(c) => {
                let c = *c;
                Function::from_fn(move |x| (x - 0.0) * c)
            }
            Function::Callable(_) => {
                let f = self.clone();
                Function::from_real_fn(move |x| f.integral(0.0, x))
            }
        }
    }

    /// `set_discrete(lower, upper, samples, interpolation, extrapolation)`.
    pub fn set_discrete(
        &self,
        lower: f64,
        upper: f64,
        samples: usize,
        interp: Interp,
        extrap: Extrap,
    ) -> Function {
        let xs = linspace(lower, upper, samples);
        let ys = self.get_vectorized(&xs);
        Function::from_sorted(xs, ys, Some(interp), Some(extrap))
    }

    /// `set_discrete_based_on_model(model)` (keep_self=True).
    pub fn set_discrete_based_on_model(&self, model: &Function) -> Function {
        let xs = model.x_array().to_vec();
        let ys = self.get_vectorized(&xs);
        let (interp, extrap) = match self {
            Function::Array(a) => (a.interp, a.extrap),
            _ => (Interp::Spline, Extrap::Constant),
        };
        Function::from_sorted(xs, ys, Some(interp), Some(extrap))
    }

    /// `integral_function(lower, upper, datapoints)` for array sources:
    /// `definite_integral(lower, linspace(lower, upper, datapoints))`.
    pub fn integral_function_between(&self, lower: f64, upper: f64, datapoints: usize) -> Function {
        let arr = self
            .array()
            .expect("integral_function_between needs an array source");
        let xs = linspace(lower, upper, datapoints);
        let base = arr.integral(lower);
        let ys = xs.iter().map(|&x| arr.integral_vec(x) - base).collect();
        Function::from_sorted(xs, ys, None, None)
    }

    /// `Function.compose(func)` (`self @ func`): for two arrays the result
    /// lives on `func`'s grid with `self`'s interpolation; panics like
    /// RocketPy when `func`'s image leaves `self`'s domain.
    pub fn compose(&self, inner: &Function) -> Function {
        match (self, inner) {
            (Function::Array(a), Function::Array(b)) => {
                let (lo, hi) = (inner.y_min(), inner.y_max());
                if lo < a.x_min() || hi > a.x_max() {
                    panic!(
                        "Input Function image ({lo}, {hi}) must be within the domain of the Function ({}, {}).",
                        a.x_min(),
                        a.x_max()
                    );
                }
                Function::from_sorted(
                    b.x.clone(),
                    self.get_vectorized(&b.y),
                    Some(a.interp),
                    Some(a.extrap),
                )
            }
            _ => {
                let (f, g) = (self.clone(), inner.clone());
                Function::from_fn(move |x| f.get_c(g.get_c(x)))
            }
        }
    }

    /// `Function.identity_function()`.
    pub fn identity_function(&self) -> Function {
        match self {
            Function::Array(a) => Function::from_sorted(
                a.x.clone(),
                a.x.clone(),
                Some(Interp::Linear),
                Some(Extrap::Natural),
            ),
            _ => Function::from_fn(|x| x),
        }
    }

    /// `Function.max` / `Function.min` (of the y values).
    pub fn y_max(&self) -> f64 {
        self.y_array()
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max)
    }
    pub fn y_min(&self) -> f64 {
        self.y_array().iter().cloned().fold(f64::INFINITY, f64::min)
    }

    /// `Function.average(lower, upper)`.
    pub fn average(&self, lower: f64, upper: f64) -> f64 {
        self.integral(lower, upper) / (upper - lower)
    }

    /// `Function.derivative_function()` (first order).
    pub fn derivative_function(&self) -> Function {
        match self {
            Function::Scalar(_) => Function::constant(0.0),
            Function::Array(a) => {
                let ys = a.x.iter().map(|&x| a.derivative_vec(x)).collect();
                Function::from_sorted(a.x.clone(), ys, Some(a.interp), Some(a.extrap))
            }
            Function::Callable(_) => {
                let f = self.clone();
                Function::from_real_fn(move |x| f.differentiate(x, 1e-6, 1))
            }
        }
    }

    /// Copy of an array Function with new y values (RocketPy code that
    /// edits `y_array` in place and then calls `set_interpolation()` /
    /// `set_extrapolation()`).
    pub fn with_y(&self, y: Vec<f64>, interp: Interp, extrap: Extrap) -> Function {
        Function::from_sorted(self.x_array().to_vec(), y, Some(interp), Some(extrap))
    }

    /// `inverse_function()` for array sources.
    pub fn inverse_function(&self) -> Function {
        let a = self
            .array()
            .expect("inverse_function needs an array source");
        let pts: Vec<(f64, f64)> = a.x.iter().zip(a.y.iter()).map(|(&x, &y)| (y, x)).collect();
        Function::from_points(&pts, Some(a.interp), Some(a.extrap))
    }

    pub fn with_interp(&self, interp: Interp) -> Function {
        match self {
            Function::Array(a) if a.interp != interp => {
                Function::from_sorted(a.x.clone(), a.y.clone(), Some(interp), Some(a.extrap))
            }
            other => other.clone(),
        }
    }

    pub fn with_extrap(&self, extrap: Extrap) -> Function {
        match self {
            Function::Array(a) if a.extrap != extrap => {
                Function::from_sorted(a.x.clone(), a.y.clone(), Some(a.interp), Some(extrap))
            }
            other => other.clone(),
        }
    }

    // ---------------------------------------------------------------- algebra
    /// `self <op> other` with RocketPy's `__arithmetic_operation` semantics.
    pub fn op(&self, other: &Function, op: Op) -> Function {
        if let Function::Scalar(s) = other {
            return self.op_scalar(*s, op);
        }
        match (self, other) {
            (Function::Scalar(sv), Function::Array(o)) => {
                let y = o.y.iter().map(|&v| op_np(op, *sv, v, false)).collect();
                Function::from_sorted(o.x.clone(), y, Some(o.interp), Some(o.extrap))
            }
            (Function::Scalar(sv), g) => {
                let sv = *sv;
                let g = g.clone();
                Function::from_fn(move |x| op_c(op, C::real(sv), g.get_c(x)))
            }
            (Function::Array(a), Function::Array(b)) if a.x == b.x => {
                let y =
                    a.y.iter()
                        .zip(b.y.iter())
                        .map(|(&p, &q)| op_np(op, p, q, false))
                        .collect();
                Function::from_sorted(a.x.clone(), y, Some(a.interp), Some(a.extrap))
            }
            (f, g) => {
                let f = f.clone();
                let g = g.clone();
                Function::from_fn(move |x| op_c(op, f.get_c(x), g.get_c(x)))
            }
        }
    }

    /// `self <op> number`.
    pub fn op_scalar(&self, s: f64, op: Op) -> Function {
        match self {
            Function::Scalar(sv) => Function::Scalar(op_f(op, *sv, s)),
            Function::Array(a) => {
                let y = a.y.iter().map(|&v| op_np(op, v, s, true)).collect();
                Function::from_sorted(a.x.clone(), y, Some(a.interp), Some(a.extrap))
            }
            Function::Callable(f) => {
                let f = f.clone();
                Function::from_fn(move |x| op_c(op, f(x), C::real(s)))
            }
        }
    }

    /// `number <op> self`.
    pub fn rop_scalar(&self, s: f64, op: Op) -> Function {
        match self {
            Function::Scalar(sv) => Function::Scalar(op_f(op, s, *sv)),
            Function::Array(a) => {
                let y = a.y.iter().map(|&v| op_np(op, s, v, false)).collect();
                Function::from_sorted(a.x.clone(), y, Some(a.interp), Some(a.extrap))
            }
            Function::Callable(f) => {
                let f = f.clone();
                Function::from_fn(move |x| op_c(op, C::real(s), f(x)))
            }
        }
    }

    pub fn neg(&self) -> Function {
        match self {
            Function::Scalar(v) => Function::Scalar(-v),
            Function::Array(a) => {
                let y = a.y.iter().map(|v| -v).collect();
                Function::from_sorted(a.x.clone(), y, Some(a.interp), Some(a.extrap))
            }
            Function::Callable(f) => {
                let f = f.clone();
                Function::from_fn(move |x| -f(x))
            }
        }
    }

    // Convenience wrappers --------------------------------------------------
    pub fn add(&self, o: &Function) -> Function {
        self.op(o, Op::Add)
    }
    pub fn sub(&self, o: &Function) -> Function {
        self.op(o, Op::Sub)
    }
    pub fn mul(&self, o: &Function) -> Function {
        self.op(o, Op::Mul)
    }
    pub fn div(&self, o: &Function) -> Function {
        self.op(o, Op::Div)
    }
    pub fn adds(&self, s: f64) -> Function {
        self.op_scalar(s, Op::Add)
    }
    pub fn subs(&self, s: f64) -> Function {
        self.op_scalar(s, Op::Sub)
    }
    pub fn muls(&self, s: f64) -> Function {
        self.op_scalar(s, Op::Mul)
    }
    pub fn divs(&self, s: f64) -> Function {
        self.op_scalar(s, Op::Div)
    }
    pub fn pows(&self, s: f64) -> Function {
        self.op_scalar(s, Op::Pow)
    }
    /// `s * self` (Python `__rmul__`).
    pub fn rmuls(&self, s: f64) -> Function {
        self.rop_scalar(s, Op::Mul)
    }
    pub fn radds(&self, s: f64) -> Function {
        self.rop_scalar(s, Op::Add)
    }
    pub fn rsubs(&self, s: f64) -> Function {
        self.rop_scalar(s, Op::Sub)
    }
    pub fn rdivs(&self, s: f64) -> Function {
        self.rop_scalar(s, Op::Div)
    }
}

/// Two-column CSV as read by `Function("file.csv")`: optional single-line
/// header, comma separated.
pub fn load_csv_points(path: &str) -> Vec<(f64, f64)> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut pts = vec![];
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Result<Vec<f64>, _> = line.split(',').map(|c| c.trim().parse::<f64>()).collect();
        match cols {
            Ok(c) if c.len() == 2 => pts.push((c[0], c[1])),
            Err(_) if i == 0 => continue, // header line
            _ => panic!("unsupported CSV line in {path}: {line}"),
        }
    }
    pts
}

/// Adaptive Gauss-Kronrod (7-15) quadrature (stand-in for scipy.integrate.quad).
#[expect(
    clippy::excessive_precision,
    reason = "nodes/weights copied verbatim from QUADPACK dqk15 so they can be diffed against it; the literals round to the same f64, hand-truncating them only risks typos"
)]
pub fn adaptive_gk(
    f: &dyn Fn(f64) -> f64,
    a: f64,
    b: f64,
    epsabs: f64,
    epsrel: f64,
    depth: u32,
) -> f64 {
    const XGK: [f64; 8] = [
        0.991455371120812639206854697526329,
        0.949107912342758524526189684047851,
        0.864864423359769072789712788640926,
        0.741531185599394439863864773280788,
        0.586087235467691130294144845693013,
        0.405845151377397166906606412076961,
        0.207784955007898467600689403773245,
        0.000000000000000000000000000000000,
    ];
    const WGK: [f64; 8] = [
        0.022935322010529224963732008058970,
        0.063092092629978553290700663189204,
        0.104790010322250183839876322541518,
        0.140653259715525918745189590510238,
        0.169004726639267902826583426598550,
        0.190350578064785409913256402421014,
        0.204432940075298892414161999234649,
        0.209482141084727828012999174891714,
    ];
    const WG: [f64; 4] = [
        0.129484966168869693270611432679082,
        0.279705391489276667901467771423780,
        0.381830050505118944950369775488975,
        0.417959183673469387755102040816327,
    ];
    let c = 0.5 * (a + b);
    let h = 0.5 * (b - a);
    let fc = f(c);
    let mut rk = fc * WGK[7];
    let mut rg = fc * WG[3];
    for j in 0..7 {
        let dx = h * XGK[j];
        let s = f(c - dx) + f(c + dx);
        rk += WGK[j] * s;
        if j % 2 == 1 {
            rg += WG[j / 2] * s;
        }
    }
    let rk = rk * h;
    let rg = rg * h;
    let err = (rk - rg).abs();
    if err <= epsabs.max(epsrel * rk.abs()) || depth > 40 {
        rk
    } else {
        adaptive_gk(f, a, c, epsabs / 2.0, epsrel, depth + 1)
            + adaptive_gk(f, c, b, epsabs / 2.0, epsrel, depth + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_interp_and_extrap() {
        let f = Function::from_points(
            &[(0.0, 0.0), (1.0, 2.0), (2.0, 3.0)],
            Some(Interp::Linear),
            None,
        );
        assert_eq!(f.get(0.5), 1.0);
        assert_eq!(f.get(1.5), 2.5);
        assert_eq!(f.get(-1.0), 0.0);
        assert_eq!(f.get(5.0), 3.0);
        assert!((f.integral(0.0, 2.0) - 3.5).abs() < 1e-15);
    }

    #[test]
    fn spline_reproduces_cubic_like_data() {
        let xs: Vec<f64> = (0..20).map(|i| i as f64 * 0.3).collect();
        let pts: Vec<(f64, f64)> = xs.iter().map(|&x| (x, x.sin())).collect();
        let f = Function::from_points(&pts, None, None);
        for k in 0..50 {
            let x = k as f64 * 0.11;
            assert!((f.get(x) - x.sin()).abs() < 2e-3, "x={x}");
        }
    }

    #[test]
    fn complex_step_matches_analytic() {
        let g = Function::from_fn(|x| x.pw(3.0) * 2.0);
        let d = g.differentiate_complex_step(1.5);
        assert!((d - 6.0 * 1.5 * 1.5).abs() < 1e-12);
    }

    #[test]
    fn dgtsv_solves() {
        // [[4,1,0],[1,4,1],[0,1,4]] x = [1,2,3]
        let x = dgtsv(
            vec![1.0, 1.0],
            vec![4.0, 4.0, 4.0],
            vec![1.0, 1.0],
            vec![1.0, 2.0, 3.0],
        );
        let r0 = 4.0 * x[0] + x[1] - 1.0;
        let r1 = x[0] + 4.0 * x[1] + x[2] - 2.0;
        let r2 = x[1] + 4.0 * x[2] - 3.0;
        assert!(r0.abs() + r1.abs() + r2.abs() < 1e-14);
    }
}
