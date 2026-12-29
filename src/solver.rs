//! Common interface over the SciPy-equivalent ODE solvers used by `Flight`.

use crate::lsoda::{LsodaDense, LsodaSolver};
use crate::ode::{DenseOutput, Method, OdeFn, RkSolver, Status};

#[expect(
    clippy::large_enum_variant,
    reason = "one instance per flight phase; boxing LsodaSolver would add an indirection to every step for no meaningful memory saving"
)]
pub enum Solver {
    Rk(RkSolver),
    Lsoda(LsodaSolver),
}

pub enum Dense {
    Rk(DenseOutput),
    Lsoda(LsodaDense),
}

impl Dense {
    /// Selected state components at `t` (same bits as `eval(t)[i]`).
    pub fn eval_rows(&self, t: f64, rows: &[usize], out: &mut [f64]) {
        match self {
            Dense::Rk(d) => d.eval_rows(t, rows, out),
            Dense::Lsoda(d) => d.eval_rows(t, rows, out),
        }
    }

    pub fn eval(&self, t: f64) -> Vec<f64> {
        match self {
            Dense::Rk(d) => d.eval(t),
            Dense::Lsoda(d) => d.eval(t),
        }
    }
}

impl Solver {
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the SciPy `OdeSolver` constructor signature argument for argument; a parameter struct would obscure the 1:1 mapping"
    )]
    pub fn new(
        fun: &mut OdeFn,
        method: Method,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        max_step: f64,
        min_step: f64,
        rtol: f64,
        atol: &[f64],
    ) -> Solver {
        match method {
            Method::LSODA => Solver::Lsoda(LsodaSolver::new(
                t0, y0, t_bound, max_step, min_step, rtol, atol, false,
            )),
            m => Solver::Rk(RkSolver::new(fun, m, t0, y0, t_bound, max_step, rtol, atol)),
        }
    }

    pub fn step(&mut self, fun: &mut OdeFn) {
        match self {
            Solver::Rk(s) => s.step(fun),
            Solver::Lsoda(s) => s.step(fun, None),
        }
    }

    pub fn t(&self) -> f64 {
        match self {
            Solver::Rk(s) => s.t,
            Solver::Lsoda(s) => s.t,
        }
    }

    pub fn y(&self) -> &[f64] {
        match self {
            Solver::Rk(s) => &s.y,
            Solver::Lsoda(s) => &s.y,
        }
    }

    pub fn status(&self) -> Status {
        match self {
            Solver::Rk(s) => s.status,
            Solver::Lsoda(s) => s.status,
        }
    }

    pub fn set_status(&mut self, st: Status) {
        match self {
            Solver::Rk(s) => s.status = st,
            Solver::Lsoda(s) => s.status = st,
        }
    }

    pub fn set_t_bound(&mut self, t_bound: f64) {
        match self {
            Solver::Rk(s) => s.t_bound = t_bound,
            Solver::Lsoda(s) => s.set_t_bound(t_bound),
        }
    }

    pub fn step_size(&self) -> Option<f64> {
        match self {
            Solver::Rk(s) => s.step_size(),
            Solver::Lsoda(s) => s.step_size(),
        }
    }

    pub fn nfev(&self) -> usize {
        match self {
            Solver::Rk(s) => s.nfev,
            Solver::Lsoda(s) => s.nfev(),
        }
    }

    pub fn dense_output(&mut self, fun: &mut OdeFn) -> Dense {
        match self {
            Solver::Rk(s) => Dense::Rk(s.dense_output(fun)),
            Solver::Lsoda(s) => Dense::Lsoda(s.dense_output()),
        }
    }
}
