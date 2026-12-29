//! Exact ports of SciPy's explicit Runge-Kutta solvers (`RK23`, `RK45`,
//! `DOP853`) from `scipy.integrate._ivp.rk`, including step-size control and
//! dense output, so that trajectories follow the same step sequence as
//! RocketPy run with the corresponding `ode_solver`.

#![expect(
    clippy::needless_range_loop,
    reason = "line-by-line port of SciPy rk.py and OpenBLAS ddot: index loops over parallel arrays and work-array offsets keep a 1:1 correspondence with the reference source, which is how bit-exactness is audited; iterator rewrites compute the same values but break that mapping"
)]

use crate::pymath::PyPow;
use crate::rk_coefficients::{dop853, rk23, rk45};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    RK23,
    RK45,
    DOP853,
    LSODA,
}

impl Method {
    pub fn parse(s: &str) -> Option<Method> {
        match s.to_uppercase().as_str() {
            "RK23" => Some(Method::RK23),
            "RK45" => Some(Method::RK45),
            "DOP853" => Some(Method::DOP853),
            "LSODA" => Some(Method::LSODA),
            _ => None,
        }
    }
    fn n_stages(self) -> usize {
        match self {
            Method::RK23 => 3,
            Method::RK45 => 6,
            Method::DOP853 => dop853::N_STAGES,
            Method::LSODA => unreachable!("LSODA is not a Runge-Kutta method"),
        }
    }
    fn error_estimator_order(self) -> i32 {
        match self {
            Method::RK23 => 2,
            Method::RK45 => 4,
            Method::DOP853 => 7,
            Method::LSODA => unreachable!(),
        }
    }
    fn c(self, s: usize) -> f64 {
        match self {
            Method::RK23 => rk23::C[s],
            Method::RK45 => rk45::C[s],
            Method::DOP853 => dop853::C[s],
            Method::LSODA => unreachable!(),
        }
    }
    fn a(self, s: usize, j: usize) -> f64 {
        match self {
            Method::RK23 => rk23::A[s][j],
            Method::RK45 => rk45::A[s][j],
            Method::DOP853 => dop853::A[s][j],
            Method::LSODA => unreachable!(),
        }
    }
    fn b(self, j: usize) -> f64 {
        match self {
            Method::RK23 => rk23::B[j],
            Method::RK45 => rk45::B[j],
            Method::DOP853 => dop853::B[j],
            Method::LSODA => unreachable!(),
        }
    }
}

const SAFETY: f64 = 0.9;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;
const EPS: f64 = f64::EPSILON;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Running,
    Finished,
    Failed,
}

pub type OdeFn<'a> = dyn FnMut(f64, &[f64]) -> Vec<f64> + 'a;
/// Event function `g(t, y)`; a sign change from + to - stops `solve_ivp`.
pub type EventFn<'a> = dyn Fn(f64, &[f64]) -> f64 + 'a;
/// Accepted step times and states.
pub type Trajectory = (Vec<f64>, Vec<Vec<f64>>);

/// `numpy.linalg.norm(x) / sqrt(n)`.
fn rms_norm(x: &[f64]) -> f64 {
    l2(x) / (x.len() as f64).pw(0.5)
}

/// `numpy.linalg.norm(x)` = `sqrt(x.dot(x))`, with the dot product summed in
/// the order of OpenBLAS's SSE2 `ddot` kernel (four two-lane accumulators,
/// blocks of 16/8/4/2/1 elements). This is what NumPy executes on the
/// reference (no-FMA) BLAS path, so step-size decisions match bit for bit.
fn l2(x: &[f64]) -> f64 {
    blas_ddot(x, x).sqrt()
}

/// `numpy.dot(A, x)` for a C-ordered `A` (n rows, m columns, n >= 2).
/// NumPy calls `cblas_dgemv(RowMajor, NoTrans)`, which OpenBLAS maps to the
/// transposed kernel `dgemv_t_4.c` (third_party/openblas) with m/n swapped.
/// Reproduces its summation order exactly (Prescott / no-FMA build):
/// the first `m & !3` columns go through the 4x4 (C), 4x2 (SSE, even/odd
/// lanes) and 4x1 (SSE, 4 lanes) kernels, the `m % 4` tail is added after.
/// For n == 1 NumPy uses `ddot` instead, see `blas_ddot`.
pub fn gemv_t(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    (0..a.len()).map(|i| gemv_t_row(a, x, i)).collect()
}

/// Row `i` of [`gemv_t`]. In OpenBLAS's `dgemv_t_4.c` every output row is
/// accumulated independently (which kernel handles it depends only on the
/// row index), so a single row can be computed alone, bit for bit.
pub fn gemv_t_row(a: &[Vec<f64>], x: &[f64], i: usize) -> f64 {
    let n = a.len();
    if n == 1 {
        return blas_ddot(&a[0], x);
    }
    let m = x.len();
    let m3 = m & 3;
    let nb = m - m3;
    let r = &a[i];
    let mut y = 0.0f64;
    if nb > 0 {
        let n4 = n & !3;
        if i < n4 {
            // 4x4 kernel (C)
            let mut t = 0.0;
            for k in (0..nb).step_by(4) {
                t += ((r[k] * x[k] + r[k + 1] * x[k + 1]) + r[k + 2] * x[k + 2])
                    + r[k + 3] * x[k + 3];
            }
            y = 0.0 + t;
        } else if n & 2 != 0 && i < n4 + 2 {
            // 4x2 kernel (SSE, even/odd lanes)
            let (mut e, mut o) = (0.0, 0.0);
            for k in (0..nb).step_by(2) {
                e += r[k] * x[k];
                o += r[k + 1] * x[k + 1];
            }
            y += e + o;
        } else {
            // 4x1 kernel (SSE, four lanes)
            let mut l = [0.0f64; 4];
            for k in (0..nb).step_by(4) {
                for q in 0..4 {
                    l[q] += r[k + q] * x[k + q];
                }
            }
            y += (l[0] + l[2]) + (l[1] + l[3]);
        }
    }
    if m3 > 0 {
        let mut s = r[nb] * x[nb];
        for q in 1..m3 {
            s += r[nb + q] * x[nb + q];
        }
        y += s;
    }
    y
}

pub fn blas_ddot(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    let mut acc = [[0.0f64; 2]; 4];
    let mut i = 0;
    let add = |acc: &mut [[f64; 2]; 4], k: usize, j: usize| {
        acc[k][0] += x[j] * y[j];
        acc[k][1] += x[j + 1] * y[j + 1];
    };
    for _ in 0..n / 16 {
        for _ in 0..2 {
            for k in 0..4 {
                add(&mut acc, k, i + 2 * k);
            }
            i += 8;
        }
    }
    if n & 8 != 0 {
        for k in 0..4 {
            add(&mut acc, k, i + 2 * k);
        }
        i += 8;
    }
    if n & 4 != 0 {
        add(&mut acc, 0, i);
        add(&mut acc, 1, i + 2);
        i += 4;
    }
    if n & 2 != 0 {
        add(&mut acc, 0, i);
        i += 2;
    }
    if n & 1 != 0 {
        acc[0][0] += x[i] * y[i];
    }
    let x0 = [acc[0][0] + acc[1][0], acc[0][1] + acc[1][1]];
    let x2 = [acc[2][0] + acc[3][0], acc[2][1] + acc[3][1]];
    let x0 = [x0[0] + x2[0], x0[1] + x2[1]];
    x0[0] + x0[1]
}

pub struct RkSolver {
    pub method: Method,
    pub n: usize,
    pub t: f64,
    pub y: Vec<f64>,
    pub t_old: Option<f64>,
    pub y_old: Vec<f64>,
    pub f: Vec<f64>,
    pub t_bound: f64,
    pub direction: f64,
    pub max_step: f64,
    pub rtol: f64,
    pub atol: Vec<f64>,
    pub h_abs: f64,
    pub h_previous: f64,
    pub status: Status,
    pub nfev: usize,
    k: Vec<Vec<f64>>,
}

impl RkSolver {
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the `scipy.integrate.RK45/RK23/DOP853(...)` signature argument for argument; a parameter struct would obscure the 1:1 mapping"
    )]
    pub fn new(
        fun: &mut OdeFn,
        method: Method,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        max_step: f64,
        rtol: f64,
        atol: &[f64],
    ) -> RkSolver {
        let n = y0.len();
        let rtol = if rtol < 100.0 * EPS {
            100.0 * EPS
        } else {
            rtol
        };
        let atol = if atol.len() == 1 {
            vec![atol[0]; n]
        } else {
            atol.to_vec()
        };
        let direction = if t_bound != t0 {
            (t_bound - t0).signum()
        } else {
            1.0
        };
        let n_ext = match method {
            Method::DOP853 => dop853::N_STAGES_EXTENDED,
            _ => method.n_stages() + 1,
        };
        let mut s = RkSolver {
            method,
            n,
            t: t0,
            y: y0.to_vec(),
            t_old: None,
            y_old: vec![],
            f: vec![],
            t_bound,
            direction,
            max_step,
            rtol,
            atol,
            h_abs: 0.0,
            h_previous: 0.0,
            status: Status::Running,
            nfev: 0,
            k: vec![vec![0.0; n]; n_ext],
        };
        s.f = s.call(fun, t0, y0);
        s.h_abs = s.select_initial_step(fun);
        s
    }

    fn call(&mut self, fun: &mut OdeFn, t: f64, y: &[f64]) -> Vec<f64> {
        self.nfev += 1;
        fun(t, y)
    }

    pub fn step_size(&self) -> Option<f64> {
        self.t_old.map(|to| (self.t - to).abs())
    }

    fn select_initial_step(&mut self, fun: &mut OdeFn) -> f64 {
        if self.n == 0 {
            return f64::INFINITY;
        }
        let interval_length = (self.t_bound - self.t).abs();
        if interval_length == 0.0 {
            return 0.0;
        }
        let order = self.method.error_estimator_order();
        let scale: Vec<f64> = (0..self.n)
            .map(|i| self.atol[i] + self.y[i].abs() * self.rtol)
            .collect();
        let d0 = rms_norm(
            &self
                .y
                .iter()
                .zip(&scale)
                .map(|(a, b)| a / b)
                .collect::<Vec<_>>(),
        );
        let d1 = rms_norm(
            &self
                .f
                .iter()
                .zip(&scale)
                .map(|(a, b)| a / b)
                .collect::<Vec<_>>(),
        );
        let mut h0 = if d0 < 1e-5 || d1 < 1e-5 {
            1e-6
        } else {
            0.01 * d0 / d1
        };
        h0 = h0.min(interval_length);
        let hd = h0 * self.direction;
        let y1: Vec<f64> = (0..self.n).map(|i| self.y[i] + hd * self.f[i]).collect();
        let t = self.t;
        let f1 = self.call(fun, t + h0 * self.direction, &y1);
        let d2 = rms_norm(
            &(0..self.n)
                .map(|i| (f1[i] - self.f[i]) / scale[i])
                .collect::<Vec<_>>(),
        ) / h0;
        let h1 = if d1 <= 1e-15 && d2 <= 1e-15 {
            (1e-6f64).max(h0 * 1e-3)
        } else {
            (0.01 / d1.max(d2)).pw(1.0 / (order as f64 + 1.0))
        };
        (100.0 * h0).min(h1).min(interval_length).min(self.max_step)
    }

    fn rk_step(&mut self, fun: &mut OdeFn, t: f64, h: f64) -> (Vec<f64>, Vec<f64>) {
        let n = self.n;
        let ns = self.method.n_stages();
        self.k[0].copy_from_slice(&self.f);
        for s in 1..ns {
            let mut ys = vec![0.0; n];
            for i in 0..n {
                let mut acc = 0.0;
                for j in 0..s {
                    acc += self.k[j][i] * self.method.a(s, j);
                }
                ys[i] = self.y[i] + acc * h;
            }
            let c = self.method.c(s);
            let ks = self.call(fun, t + c * h, &ys);
            self.k[s] = ks;
        }
        let mut y_new = vec![0.0; n];
        for i in 0..n {
            let mut acc = 0.0;
            for j in 0..ns {
                acc += self.k[j][i] * self.method.b(j);
            }
            y_new[i] = self.y[i] + h * acc;
        }
        let f_new = self.call(fun, t + h, &y_new);
        self.k[ns] = f_new.clone();
        (y_new, f_new)
    }

    fn error_norm(&self, h: f64, scale: &[f64]) -> f64 {
        let n = self.n;
        let ns1 = self.method.n_stages() + 1;
        match self.method {
            Method::RK23 | Method::RK45 => {
                let e: &[f64] = if self.method == Method::RK23 {
                    &rk23::E
                } else {
                    &rk45::E
                };
                let v: Vec<f64> = (0..n)
                    .map(|i| {
                        let mut acc = 0.0;
                        for j in 0..ns1 {
                            acc += self.k[j][i] * e[j];
                        }
                        acc * h / scale[i]
                    })
                    .collect();
                rms_norm(&v)
            }
            Method::DOP853 => {
                let mut err5 = vec![0.0; n];
                let mut err3 = vec![0.0; n];
                for i in 0..n {
                    let mut a5 = 0.0;
                    let mut a3 = 0.0;
                    for j in 0..ns1 {
                        a5 += self.k[j][i] * dop853::E5[j];
                        a3 += self.k[j][i] * dop853::E3[j];
                    }
                    err5[i] = a5 / scale[i];
                    err3[i] = a3 / scale[i];
                }
                let e5 = l2(&err5).pw(2.0);
                let e3 = l2(&err3).pw(2.0);
                if e5 == 0.0 && e3 == 0.0 {
                    return 0.0;
                }
                let denom = e5 + 0.01 * e3;
                h.abs() * e5 / (denom * scale.len() as f64).sqrt()
            }
            Method::LSODA => unreachable!(),
        }
    }

    fn step_impl(&mut self, fun: &mut OdeFn) -> bool {
        let t = self.t;
        let max_step = self.max_step;
        let next = if self.direction > 0.0 {
            t.next_up()
        } else {
            t.next_down()
        };
        let min_step = 10.0 * (next - t).abs();
        let mut h_abs = if self.h_abs > max_step {
            max_step
        } else if self.h_abs < min_step {
            min_step
        } else {
            self.h_abs
        };
        let exponent = -1.0 / (self.method.error_estimator_order() as f64 + 1.0);
        let mut step_accepted = false;
        let mut step_rejected = false;
        let mut y_new = vec![];
        let mut f_new = vec![];
        let mut t_new = t;
        let mut h = 0.0;
        while !step_accepted {
            if h_abs < min_step {
                return false;
            }
            h = h_abs * self.direction;
            t_new = t + h;
            if self.direction * (t_new - self.t_bound) > 0.0 {
                t_new = self.t_bound;
            }
            h = t_new - t;
            h_abs = h.abs();
            let (yn, fnew) = self.rk_step(fun, t, h);
            y_new = yn;
            f_new = fnew;
            let scale: Vec<f64> = (0..self.n)
                .map(|i| self.atol[i] + self.y[i].abs().max(y_new[i].abs()) * self.rtol)
                .collect();
            let error_norm = self.error_norm(h, &scale);
            if error_norm < 1.0 {
                let mut factor = if error_norm == 0.0 {
                    MAX_FACTOR
                } else {
                    MAX_FACTOR.min(SAFETY * error_norm.pw(exponent))
                };
                if step_rejected {
                    factor = factor.min(1.0);
                }
                h_abs *= factor;
                step_accepted = true;
            } else {
                h_abs *= MIN_FACTOR.max(SAFETY * error_norm.pw(exponent));
                step_rejected = true;
            }
        }
        self.h_previous = h;
        self.y_old = std::mem::replace(&mut self.y, y_new);
        self.t = t_new;
        self.h_abs = h_abs;
        self.f = f_new;
        true
    }

    /// `OdeSolver.step()`.
    pub fn step(&mut self, fun: &mut OdeFn) {
        assert_eq!(
            self.status,
            Status::Running,
            "attempt to step a finished solver"
        );
        if self.n == 0 || self.t == self.t_bound {
            self.t_old = Some(self.t);
            self.t = self.t_bound;
            self.status = Status::Finished;
        } else {
            let t = self.t;
            if !self.step_impl(fun) {
                self.status = Status::Failed;
            } else {
                self.t_old = Some(t);
                if self.direction * (self.t - self.t_bound) >= 0.0 {
                    self.status = Status::Finished;
                }
            }
        }
    }

    /// `OdeSolver.dense_output()` for the last step.
    pub fn dense_output(&mut self, fun: &mut OdeFn) -> DenseOutput {
        let t_old = self.t_old.expect("dense output requires a completed step");
        if self.n == 0 || self.t == t_old {
            return DenseOutput::Constant {
                value: self.y.clone(),
            };
        }
        let n = self.n;
        match self.method {
            Method::RK23 | Method::RK45 => {
                let ns1 = self.method.n_stages() + 1;
                let ncol = if self.method == Method::RK23 { 3 } else { 4 };
                let mut q = vec![vec![0.0; ncol]; n];
                for i in 0..n {
                    for c in 0..ncol {
                        let mut acc = 0.0;
                        for j in 0..ns1 {
                            let p = if self.method == Method::RK23 {
                                rk23::P[j][c]
                            } else {
                                rk45::P[j][c]
                            };
                            acc += self.k[j][i] * p;
                        }
                        q[i][c] = acc;
                    }
                }
                DenseOutput::Rk {
                    t_old,
                    h: self.t - t_old,
                    y_old: self.y_old.clone(),
                    q,
                }
            }
            Method::DOP853 => {
                let h = self.h_previous;
                let ns = dop853::N_STAGES;
                for s in ns + 1..dop853::N_STAGES_EXTENDED {
                    let mut ys = vec![0.0; n];
                    for i in 0..n {
                        let mut acc = 0.0;
                        for j in 0..s {
                            acc += self.k[j][i] * dop853::A[s][j];
                        }
                        ys[i] = self.y_old[i] + acc * h;
                    }
                    let tt = t_old + dop853::C[s] * h;
                    let ks = self.call(fun, tt, &ys);
                    self.k[s] = ks;
                }
                let mut fm = vec![vec![0.0; n]; dop853::INTERPOLATOR_POWER];
                for i in 0..n {
                    let f_old = self.k[0][i];
                    let delta_y = self.y[i] - self.y_old[i];
                    fm[0][i] = delta_y;
                    fm[1][i] = h * f_old - delta_y;
                    fm[2][i] = 2.0 * delta_y - h * (self.f[i] + f_old);
                    for r in 0..4 {
                        let mut acc = 0.0;
                        for j in 0..dop853::N_STAGES_EXTENDED {
                            acc += dop853::D[r][j] * self.k[j][i];
                        }
                        fm[3 + r][i] = h * acc;
                    }
                }
                DenseOutput::Dop853 {
                    t_old,
                    h: self.t - t_old,
                    y_old: self.y_old.clone(),
                    f: fm,
                }
            }
            Method::LSODA => unreachable!(),
        }
    }
}

pub enum DenseOutput {
    Constant {
        value: Vec<f64>,
    },
    Rk {
        t_old: f64,
        h: f64,
        y_old: Vec<f64>,
        q: Vec<Vec<f64>>,
    },
    Dop853 {
        t_old: f64,
        h: f64,
        y_old: Vec<f64>,
        f: Vec<Vec<f64>>,
    },
}

impl DenseOutput {
    /// Selected components of `eval(t)` (bit-identical to the full
    /// evaluation; every component is computed independently).
    pub fn eval_rows(&self, t: f64, rows: &[usize], out: &mut [f64]) {
        match self {
            DenseOutput::Constant { value } => {
                for (o, &i) in out.iter_mut().zip(rows) {
                    *o = value[i];
                }
            }
            DenseOutput::Rk { t_old, h, y_old, q } => {
                let x = (t - t_old) / h;
                let mut p = vec![0.0; q[0].len()];
                let mut acc = 1.0;
                for (k, pk) in p.iter_mut().enumerate() {
                    acc = if k == 0 { x } else { acc * x };
                    *pk = acc;
                }
                for (o, &i) in out.iter_mut().zip(rows) {
                    *o = h * gemv_t_row(q, &p, i) + y_old[i];
                }
            }
            DenseOutput::Dop853 { t_old, h, y_old, f } => {
                let x = (t - t_old) / h;
                for (o, &i) in out.iter_mut().zip(rows) {
                    let mut y = 0.0;
                    for (idx, row) in f.iter().rev().enumerate() {
                        y += row[i];
                        if idx % 2 == 0 {
                            y *= x;
                        } else {
                            y *= 1.0 - x;
                        }
                    }
                    *o = y + y_old[i];
                }
            }
        }
    }

    pub fn eval(&self, t: f64) -> Vec<f64> {
        match self {
            DenseOutput::Constant { value } => value.clone(),
            DenseOutput::Rk { t_old, h, y_old, q } => {
                let x = (t - t_old) / h;
                let order1 = q[0].len();
                let mut p = vec![0.0; order1];
                let mut acc = 1.0;
                for (k, pk) in p.iter_mut().enumerate() {
                    acc = if k == 0 { x } else { acc * x };
                    *pk = acc;
                }
                // y = h * np.dot(Q, p) + y_old; Q is C-ordered (n x order),
                // so np.dot is OpenBLAS dgemv_t (pairwise sums in its last
                // rows, see gemv_t)
                gemv_t(q, &p)
                    .iter()
                    .zip(y_old)
                    .map(|(s, y0)| h * s + y0)
                    .collect()
            }
            DenseOutput::Dop853 { t_old, h, y_old, f } => {
                let x = (t - t_old) / h;
                let n = y_old.len();
                let mut y = vec![0.0; n];
                for (idx, row) in f.iter().rev().enumerate() {
                    for i in 0..n {
                        y[i] += row[i];
                        if idx % 2 == 0 {
                            y[i] *= x;
                        } else {
                            y[i] *= 1.0 - x;
                        }
                    }
                }
                for i in 0..n {
                    y[i] += y_old[i];
                }
                y
            }
        }
    }
}

/// Integrate until `t_bound`, returning all accepted step times and states
/// (like `solve_ivp` without `t_eval`). An optional terminal event
/// `event(t, y)` (direction -1) stops the integration at its root, located
/// with Brent's method on the dense output like SciPy.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the `scipy.integrate.solve_ivp(...)` signature argument for argument; a parameter struct would obscure the 1:1 mapping"
)]
pub fn solve_ivp(
    fun: &mut OdeFn,
    method: Method,
    t0: f64,
    y0: &[f64],
    t_bound: f64,
    rtol: f64,
    atol: &[f64],
    event: Option<&EventFn>,
) -> Trajectory {
    let mut solver = RkSolver::new(fun, method, t0, y0, t_bound, f64::INFINITY, rtol, atol);
    let mut ts = vec![t0];
    let mut ys = vec![y0.to_vec()];
    let mut g_old = event.map(|e| e(t0, y0));
    while solver.status == Status::Running {
        solver.step(fun);
        if solver.status == Status::Failed {
            break;
        }
        if let (Some(ev), Some(g0)) = (event, g_old) {
            let g1 = ev(solver.t, &solver.y);
            // direction = -1: from positive to non-positive
            if g0 > 0.0 && g1 <= 0.0 {
                let sol = solver.dense_output(fun);
                let t_lo = solver.t_old.unwrap();
                let t_hi = solver.t;
                let root = brentq(&|t| ev(t, &sol.eval(t)), t_lo, t_hi, 4.0 * EPS);
                let y_root = sol.eval(root);
                ts.push(root);
                ys.push(y_root);
                return (ts, ys);
            }
            g_old = Some(g1);
        }
        ts.push(solver.t);
        ys.push(solver.y.clone());
    }
    (ts, ys)
}

/// Brent's root finder (as scipy.optimize.brentq, xtol = 4*eps, rtol = 4*eps).
pub fn brentq(f: &dyn Fn(f64) -> f64, xa: f64, xb: f64, xtol: f64) -> f64 {
    let rtol = 4.0 * EPS;
    let (mut xpre, mut xcur) = (xa, xb);
    let (mut fpre, mut fcur) = (f(xpre), f(xcur));
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0, 0.0, 0.0, 0.0);
    if fpre == 0.0 {
        return xpre;
    }
    if fcur == 0.0 {
        return xcur;
    }
    for _ in 0..200 {
        if fpre != 0.0 && fcur != 0.0 && (fpre.signum() != fcur.signum()) {
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (xtol + rtol * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return xcur;
        }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0.0 { delta } else { -delta };
        }
        fcur = f(xcur);
    }
    xcur
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(method: Method) -> f64 {
        // y' = -2 t y, y(0) = 1 -> y = exp(-t^2)
        let mut f = |t: f64, y: &[f64]| vec![-2.0 * t * y[0]];
        let (ts, ys) = solve_ivp(&mut f, method, 0.0, &[1.0], 2.0, 1e-10, &[1e-12], None);
        let t_end = *ts.last().unwrap();
        assert_eq!(t_end, 2.0);
        (ys.last().unwrap()[0] - (-4.0f64).exp()).abs()
    }

    #[test]
    fn solvers_converge() {
        assert!(run(Method::RK45) < 1e-9);
        assert!(run(Method::DOP853) < 1e-9);
        assert!(run(Method::RK23) < 1e-8);
    }

    #[test]
    fn dense_output_is_accurate() {
        let mut f = |_t: f64, y: &[f64]| vec![y[1], -y[0]];
        for m in [Method::RK45, Method::DOP853, Method::RK23] {
            let mut s = RkSolver::new(
                &mut f,
                m,
                0.0,
                &[0.0, 1.0],
                10.0,
                f64::INFINITY,
                1e-10,
                &[1e-12],
            );
            s.step(&mut f);
            let d = s.dense_output(&mut f);
            let tm = 0.5 * (s.t + s.t_old.unwrap());
            assert!((d.eval(tm)[0] - tm.sin()).abs() < 1e-8, "{m:?}");
        }
    }
}
