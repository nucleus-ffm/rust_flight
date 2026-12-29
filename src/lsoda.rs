//! Port of SciPy's LSODA (`scipy/integrate/src/lsoda.c`, SciPy 1.18.1) and of
//! the `scipy.integrate.LSODA` OdeSolver wrapper used by RocketPy (its default
//! `ode_solver`, also used by `SolidMotor` for the grain-burn ODE).
//!
//! The translation keeps the original work-array layout (`rwork`, `iwork`)
//! and operation order. Only the paths reachable from SciPy's wrapper are
//! implemented: `itask` 1/2/5, `jt` 1 (user full Jacobian) and 2 (internal
//! finite-difference full Jacobian).

#![expect(
    clippy::needless_range_loop,
    reason = "line-by-line port of scipy/integrate/src/lsoda.c: index loops over parallel arrays and work-array offsets keep a 1:1 correspondence with the reference source, which is how bit-exactness is audited; iterator rewrites compute the same values but break that mapping"
)]

use crate::lapack::{dgetrf, dgetrs};
use crate::pymath::PyPow;

pub type RhsFn<'a> = dyn FnMut(f64, &[f64]) -> Vec<f64> + 'a;
/// Full Jacobian, column-major `n*n` (`pd[i + j*n] = df_i/dy_j`).
pub type JacFn<'a> = dyn FnMut(f64, &[f64]) -> Vec<f64> + 'a;

#[derive(Default, Clone)]
struct Common {
    conit: f64,
    crate_: f64,
    el: [f64; 13],
    elco: Vec<f64>,
    hold: f64,
    rmax: f64,
    tesco: Vec<f64>,
    ccmax: f64,
    el0: f64,
    h: f64,
    hmin: f64,
    hmxi: f64,
    hu: f64,
    rc: f64,
    tn: f64,
    uround: f64,
    tsw: f64,
    pdest: f64,
    pdlast: f64,
    ratio: f64,
    cm1: [f64; 12],
    cm2: [f64; 5],
    pdnorm: f64,
    illin: i32,
    init: i32,
    lyh: usize,
    lewt: usize,
    lacor: usize,
    lsavf: usize,
    lwm: usize,
    liwm: usize,
    mxstep: i32,
    mxhnil: i32,
    nhnil: i32,
    ntrep: i32,
    nslast: i32,
    nyh: usize,
    ialth: i32,
    ipup: i32,
    lmax: i32,
    nqnyh: usize,
    nslp: i32,
    icf: i32,
    ierpj: i32,
    iersl: i32,
    jcur: i32,
    jstart: i32,
    kflag: i32,
    l: i32,
    meth: i32,
    miter: i32,
    maxord: i32,
    maxcor: i32,
    msbp: i32,
    mxncf: i32,
    n: usize,
    nq: i32,
    nst: i32,
    nfe: i32,
    nje: i32,
    nqu: i32,
    insufr: i32,
    insufi: i32,
    ixpr: i32,
    icount: i32,
    irflag: i32,
    jtyp: i32,
    mused: i32,
    mxordn: i32,
    mxords: i32,
}

fn vmnorm(n: usize, v: &[f64], w: &[f64]) -> f64 {
    let mut vm = 0.0f64;
    for i in 0..n {
        vm = vm.max(v[i].abs() * w[i]);
    }
    vm
}

fn fnorm(n: usize, a: &[f64], w: &[f64]) -> f64 {
    let mut an = 0.0f64;
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..n {
            sum += a[i + j * n].abs() / w[j];
        }
        an = an.max(sum * w[i]);
    }
    an
}

fn cfode(meth: i32, elco: &mut [f64], tesco: &mut [f64]) {
    let mut pc = [0.0f64; 12];
    if meth == 1 {
        elco[0] = 1.0;
        elco[1] = 1.0;
        tesco[0] = 0.0;
        tesco[1] = 2.0;
        tesco[3] = 1.0;
        tesco[35] = 0.0;
        pc[0] = 1.0;
        let mut rqfac = 1.0;
        for nq in 1..12usize {
            let rq1fac = rqfac;
            rqfac /= (nq + 1) as f64;
            pc[nq] = 0.0;
            for ib in 0..nq {
                pc[nq - ib] = pc[nq - ib - 1] + nq as f64 * pc[nq - ib];
            }
            pc[0] *= nq as f64;
            let mut pint = pc[0];
            let mut xpin = pc[0] * 0.5;
            let mut tsign = 1.0;
            for i in 1..=nq {
                tsign = -tsign;
                pint += tsign * pc[i] / (i + 1) as f64;
                xpin += tsign * pc[i] / (i + 2) as f64;
            }
            elco[nq * 13] = pint * rq1fac;
            elco[1 + nq * 13] = 1.0;
            for i in 1..=nq {
                elco[(i + 1) + nq * 13] = rq1fac * pc[i] / (i + 1) as f64;
            }
            let agamq = rqfac * xpin;
            let ragq = 1.0 / agamq;
            tesco[1 + 3 * nq] = ragq;
            if nq < 11 {
                tesco[3 * (nq + 1)] = ragq * rqfac / (nq + 2) as f64;
            }
            tesco[2 + 3 * (nq - 1)] = ragq;
        }
        return;
    }
    pc[0] = 1.0;
    let mut rq1fac = 1.0;
    for nq in 0..5usize {
        pc[nq + 1] = 0.0;
        for ib in 0..=nq {
            pc[nq - ib + 1] = pc[nq - ib] + (nq + 1) as f64 * pc[nq - ib + 1];
        }
        pc[0] *= (nq + 1) as f64;
        for i in 0..=nq + 1 {
            elco[i + nq * 13] = pc[i] / pc[1];
        }
        elco[1 + nq * 13] = 1.0;
        tesco[3 * nq] = rq1fac;
        tesco[1 + 3 * nq] = (nq + 2) as f64 / elco[nq * 13];
        tesco[2 + 3 * nq] = (nq + 3) as f64 / elco[nq * 13];
        rq1fac /= (nq + 1) as f64;
    }
}

#[derive(PartialEq, Eq)]
enum Corrector {
    Converged,
    NoConvergence,
    Retry,
}

const SM1: [f64; 12] = [
    0.5, 0.575, 0.55, 0.45, 0.35, 0.25, 0.20, 0.15, 0.10, 0.075, 0.050, 0.025,
];

/// The integrator state (`lsoda_common_struct_t` + work arrays).
pub struct Lsoda {
    s: Common,
    pub rwork: Vec<f64>,
    pub iwork: Vec<i64>,
    ipiv: Vec<i64>,
    pub y: Vec<f64>,
    rtol: Vec<f64>,
    atol: Vec<f64>,
    itol: i32,
    jt: i32,
    pub nfev: usize,
}

impl Lsoda {
    /// Equivalent of `scipy.integrate.ode(...).set_integrator('lsoda', ...)`
    /// with `rwork[0] = t_bound` (critical time).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the scipy `ode.set_integrator('lsoda', ...)` + `rwork[0]` (tcrit) signature argument for argument; a parameter struct would obscure the 1:1 mapping"
    )]
    pub fn new(
        n: usize,
        y0: &[f64],
        rtol: &[f64],
        atol: &[f64],
        max_step: f64,
        min_step: f64,
        first_step: f64,
        has_jac: bool,
        tcrit: f64,
    ) -> Lsoda {
        let (max_order_ns, max_order_s) = (12usize, 5usize);
        let jt = if has_jac { 1 } else { 2 };
        let lrn = 20 + (max_order_ns + 4) * n;
        let lrs = 22 + (max_order_s + 4) * n + n * n;
        let lrw = lrn.max(lrs);
        let liw = 20 + n;
        let mut rwork = vec![0.0; lrw];
        rwork[4] = first_step;
        rwork[5] = max_step;
        rwork[6] = min_step;
        rwork[0] = tcrit;
        let mut iwork = vec![0i64; liw];
        iwork[4] = 0; // ixpr
        iwork[5] = 500; // nsteps
        iwork[6] = 0; // max_hnil
        iwork[7] = max_order_ns as i64;
        iwork[8] = max_order_s as i64;
        let itol = match (rtol.len() == 1, atol.len() == 1) {
            (true, true) => 1,
            (true, false) => 2,
            (false, true) => 3,
            (false, false) => 4,
        };
        let s = Common {
            elco: vec![0.0; 156],
            tesco: vec![0.0; 36],
            ..Default::default()
        };
        Lsoda {
            s,
            rwork,
            iwork,
            ipiv: vec![0; n],
            y: y0.to_vec(),
            rtol: rtol.to_vec(),
            atol: atol.to_vec(),
            itol,
            jt,
            nfev: 0,
        }
    }

    fn ewset(&mut self) {
        let (n, lyh, lewt) = (self.s.n, self.s.lyh, self.s.lewt);
        for i in 0..n {
            let rt = if self.itol >= 3 {
                self.rtol[i]
            } else {
                self.rtol[0]
            };
            let at = if self.itol == 2 || self.itol == 4 {
                self.atol[i]
            } else {
                self.atol[0]
            };
            self.rwork[lewt + i] = rt * self.rwork[lyh + i].abs() + at;
        }
    }

    fn call_f(&mut self, f: &mut RhsFn, t: f64, y: &[f64]) -> Vec<f64> {
        self.nfev += 1;
        f(t, y)
    }

    /// One call of `lsoda(...)` with `itask` (1, 2 or 5) and `istate`
    /// (1 first call, 2 continuation). Returns (t, istate).
    pub fn call(
        &mut self,
        f: &mut RhsFn,
        jac: Option<&mut JacFn>,
        t_in: f64,
        tout: f64,
        itask: i32,
        istate: i32,
    ) -> (f64, i32) {
        let mut jac = jac;
        let mut t = t_in;
        let mut istate = istate;
        let mord = [12, 5];
        let mut ihit;
        let mut tcrit = 0.0;
        let mut initial_jump = true;
        if istate == 1 {
            let n = self.y.len();
            self.s.init = 0;
            if tout == t {
                self.s.ntrep += 1;
                return (t, if self.s.ntrep < 5 { istate } else { -8 });
            }
            self.s.ntrep = 0;
            self.s.n = n;
            self.s.jtyp = self.jt;
            // iopt = 1
            self.s.ixpr = self.iwork[4] as i32;
            self.s.mxstep = self.iwork[5] as i32;
            if self.s.mxstep == 0 {
                self.s.mxstep = 500;
            }
            self.s.mxhnil = self.iwork[6] as i32;
            if self.s.mxhnil == 0 {
                self.s.mxhnil = 10;
            }
            let mut h0 = self.rwork[4];
            self.s.mxordn = self.iwork[7] as i32;
            if self.s.mxordn == 0 {
                self.s.mxordn = 100;
            }
            self.s.mxordn = self.s.mxordn.min(mord[0]);
            self.s.mxords = self.iwork[8] as i32;
            if self.s.mxords == 0 {
                self.s.mxords = 100;
            }
            self.s.mxords = self.s.mxords.min(mord[1]);
            let hmax = self.rwork[5];
            self.s.hmxi = 0.0;
            if hmax > 0.0 {
                self.s.hmxi = 1.0 / hmax;
            }
            self.s.hmin = self.rwork[6];
            self.s.meth = 1;
            self.s.nyh = n;
            self.s.lyh = 20;
            let len1n = 20 + (self.s.mxordn as usize + 1) * n;
            let mut len1s = 20 + (self.s.mxords as usize + 1) * n;
            self.s.lwm = len1s;
            let lenwm = n * n + 2;
            len1s += lenwm;
            let len1c = len1n;
            let len1 = len1n.max(len1s);
            let len2 = 3 * n;
            let lenrw = len1 + len2;
            let lenrwc = len1c + len2;
            self.iwork[16] = lenrw as i64;
            self.s.liwm = 0;
            self.iwork[17] = (20 + n) as i64;
            let lrw = self.rwork.len();
            assert!(lrw >= lenrwc, "LSODA rwork too small");
            self.s.lewt = len1;
            self.s.insufr = 0;
            if lrw < lenrw {
                self.s.insufr = 2;
                self.s.lewt = len1c;
            }
            self.s.lsavf = self.s.lewt + n;
            self.s.lacor = self.s.lsavf + n;
            self.s.insufi = 0;
            // block c
            self.s.uround = f64::EPSILON;
            self.s.tn = t;
            self.s.tsw = t;
            self.s.maxord = self.s.mxordn;
            if itask == 4 || itask == 5 {
                tcrit = self.rwork[0];
                if h0 != 0.0 && (t + h0 - tcrit) * h0 > 0.0 {
                    h0 = tcrit - t;
                }
            }
            self.s.jstart = 0;
            self.s.nhnil = 0;
            self.s.nst = 0;
            self.s.nje = 0;
            self.s.nslast = 0;
            self.s.hu = 0.0;
            self.s.nqu = 0;
            self.s.mused = 0;
            self.s.miter = 0;
            self.s.ccmax = 0.3;
            self.s.maxcor = 3;
            self.s.msbp = 20;
            self.s.mxncf = 10;
            let lf0 = self.s.lyh + self.s.nyh;
            let y = self.y.clone();
            let f0 = self.call_f(f, t, &y);
            self.rwork[lf0..lf0 + n].copy_from_slice(&f0);
            self.s.nfe = 1;
            for i in 0..n {
                self.rwork[i + self.s.lyh] = self.y[i];
            }
            self.s.nq = 1;
            self.s.h = 1.0;
            self.ewset();
            for i in 0..n {
                let lewt = self.s.lewt;
                assert!(self.rwork[lewt + i] > 0.0, "LSODA: ewt <= 0");
                self.rwork[lewt + i] = 1.0 / self.rwork[lewt + i];
            }
            if h0 == 0.0 {
                let tdist = (tout - t).abs();
                let w0 = t.abs().max(tout.abs());
                assert!(
                    tdist >= 2.0 * self.s.uround * w0,
                    "LSODA: tout too close to t"
                );
                let mut tol = self.rtol[0];
                if self.itol > 2 {
                    for i in 0..n {
                        tol = tol.max(self.rtol[i]);
                    }
                }
                if tol <= 0.0 {
                    let mut atoli = self.atol[0];
                    for i in 0..n {
                        if self.itol == 2 || self.itol == 4 {
                            atoli = self.atol[i];
                        }
                        if self.y[i].abs() != 0.0 {
                            tol = tol.max(atoli / self.y[i].abs());
                        }
                    }
                }
                tol = tol.max(100.0 * self.s.uround);
                tol = tol.min(0.001);
                let mut sum = vmnorm(
                    n,
                    &self.rwork[lf0..lf0 + n],
                    &self.rwork[self.s.lewt..self.s.lewt + n],
                );
                sum = 1.0 / (tol * w0 * w0) + (tol * sum * sum);
                h0 = 1.0 / sum.sqrt();
                h0 = h0.min(tdist);
                h0 = h0.copysign(tout - t);
            }
            let rh = h0.abs() * self.s.hmxi;
            if rh > 1.0 {
                h0 /= rh;
            }
            self.s.h = h0;
            for i in 0..n {
                self.rwork[i + lf0] *= h0;
            }
            initial_jump = false;
        } else {
            assert!(
                self.s.init != 0,
                "LSODA continuation call before initialization"
            );
            // block d (istate = 2)
            self.s.nslast = self.s.nst;
            match itask {
                1 => {
                    if (self.s.tn - tout) * self.s.h >= 0.0 {
                        let ok = self.intdy(tout);
                        assert!(ok, "LSODA intdy failed");
                        return self.exit(tout, 2);
                    }
                }
                2 => {}
                5 => {
                    tcrit = self.rwork[0];
                    assert!(
                        (self.s.tn - tcrit) * self.s.h <= 0.0,
                        "LSODA: tcrit behind tn"
                    );
                    let hmx = self.s.tn.abs() + self.s.h.abs();
                    ihit = (self.s.tn - tcrit).abs() <= 100.0 * self.s.uround * hmx;
                    if ihit {
                        let lyh = self.s.lyh;
                        for i in 0..self.s.n {
                            self.y[i] = self.rwork[i + lyh];
                        }
                        return self.exit(tcrit, 2);
                    }
                    let tnext = self.s.tn + self.s.h * (1.0 + 4.0 * self.s.uround);
                    if (tnext - tcrit) * self.s.h > 0.0 {
                        self.s.h = (tcrit - self.s.tn) * (1.0 - 4.0 * self.s.uround);
                        if istate == 2 && self.s.jstart >= 0 {
                            self.s.jstart = -2;
                        }
                    }
                }
                _ => panic!("unsupported itask {itask}"),
            }
        }

        // block e
        loop {
            let n = self.s.n;
            if initial_jump {
                if self.s.meth != self.s.mused && (self.s.insufr == 1 || self.s.insufi == 1) {
                    panic!("LSODA: insufficient workspace");
                }
                if self.s.nst - self.s.nslast >= self.s.mxstep {
                    istate = -1;
                    let lyh = self.s.lyh;
                    for i in 0..n {
                        self.y[i] = self.rwork[i + lyh];
                    }
                    t = self.s.tn;
                    return self.exit(t, istate);
                }
                self.ewset();
                for i in 0..n {
                    let lewt = self.s.lewt;
                    if self.rwork[i + lewt] <= 0.0 {
                        panic!("LSODA: error weight became zero");
                    }
                    self.rwork[i + lewt] = 1.0 / self.rwork[i + lewt];
                }
            }
            initial_jump = true;
            let (lyh, lewt) = (self.s.lyh, self.s.lewt);
            let tolsf =
                self.s.uround * vmnorm(n, &self.rwork[lyh..lyh + n], &self.rwork[lewt..lewt + n]);
            if tolsf > 0.01 {
                panic!("LSODA: too much accuracy requested");
            }
            let atn = self.s.tn.abs();
            if self.s.h.abs() <= atn.next_up_toward(2.0 * atn) - atn {
                self.s.nhnil += 1;
            }
            self.stoda(f, &mut jac);

            if self.s.kflag == -1 || self.s.kflag == -2 {
                istate = if self.s.kflag == -1 { -4 } else { -5 };
                let lyh = self.s.lyh;
                for j in 0..n {
                    self.y[j] = self.rwork[j + lyh];
                }
                t = self.s.tn;
                return self.exit(t, istate);
            }
            self.s.init = 1;
            if self.s.meth != self.s.mused {
                self.s.tsw = self.s.tn;
                self.s.maxord = if self.s.meth == 2 {
                    self.s.mxords
                } else {
                    self.s.mxordn
                };
                if self.s.meth == 2 {
                    let lwm = self.s.lwm;
                    self.rwork[lwm] = self.s.uround.sqrt();
                }
                self.s.insufr = self.s.insufr.min(1);
                self.s.insufi = self.s.insufi.min(1);
                self.s.jstart = -1;
            }
            match itask {
                1 => {
                    if (self.s.tn - tout) * self.s.h < 0.0 {
                        continue;
                    }
                    let ok = self.intdy(tout);
                    assert!(ok, "LSODA intdy failed");
                    return self.exit(tout, 2);
                }
                2 => {
                    let lyh = self.s.lyh;
                    for i in 0..n {
                        self.y[i] = self.rwork[i + lyh];
                    }
                    return self.exit(self.s.tn, 2);
                }
                5 => {
                    let hmx = self.s.tn.abs() + self.s.h.abs();
                    ihit = (self.s.tn - tcrit).abs() <= 100.0 * self.s.uround * hmx;
                    let lyh = self.s.lyh;
                    for i in 0..n {
                        self.y[i] = self.rwork[i + lyh];
                    }
                    t = self.s.tn;
                    if ihit {
                        t = tcrit;
                    }
                    return self.exit(t, 2);
                }
                _ => unreachable!(),
            }
        }
    }

    fn exit(&mut self, t: f64, istate: i32) -> (f64, i32) {
        self.s.illin = 0;
        self.rwork[10] = self.s.hu;
        self.rwork[11] = self.s.h;
        self.rwork[12] = self.s.tn;
        self.rwork[14] = self.s.tsw;
        self.iwork[10] = self.s.nst as i64;
        self.iwork[11] = self.s.nfe as i64;
        self.iwork[12] = self.s.nje as i64;
        self.iwork[13] = self.s.nqu as i64;
        self.iwork[14] = self.s.nq as i64;
        self.iwork[18] = self.s.mused as i64;
        self.iwork[19] = self.s.meth as i64;
        (t, istate)
    }

    /// `intdy(t, 0, ...)` into `self.y`.
    fn intdy(&mut self, t: f64) -> bool {
        let s = &self.s;
        let hu = s.hu;
        let tp = s.tn - hu - 100.0 * s.uround * (s.tn + hu);
        if (t - tp) * (t - s.tn) > 0.0 {
            return false;
        }
        let sv = (t - s.tn) / s.h;
        let (n, nyh, lyh, l, nq) = (s.n, s.nyh, s.lyh, s.l as usize, s.nq as usize);
        for i in 0..n {
            self.y[i] = 1.0 * self.rwork[lyh + i + (l - 1) * nyh];
        }
        for jb in 1..=nq {
            for i in 0..n {
                self.y[i] = 1.0 * self.rwork[lyh + i + (nq - jb) * nyh] + sv * self.y[i];
            }
        }
        true
    }

    // ------------------------------------------------------------------ stoda
    fn first_call_init(&mut self) {
        let s = &mut self.s;
        s.lmax = s.maxord + 1;
        s.nq = 1;
        s.l = 2;
        s.ialth = 2;
        s.rmax = 10000.0;
        s.rc = 0.0;
        s.el0 = 1.0;
        s.crate_ = 0.7;
        s.hold = s.h;
        s.nslp = 0;
        s.ipup = s.miter;
        s.icount = 20;
        s.irflag = 0;
        s.pdest = 0.0;
        s.pdlast = 0.0;
        s.ratio = 5.0;
        cfode(2, &mut s.elco, &mut s.tesco);
        for i in 0..5 {
            s.cm2[i] = s.tesco[1 + i * 3] * s.elco[i + 1 + i * 13];
        }
        cfode(1, &mut s.elco, &mut s.tesco);
        for i in 0..12 {
            s.cm1[i] = s.tesco[1 + i * 3] * s.elco[i + 1 + i * 13];
        }
    }

    fn reset_el(&mut self) {
        let s = &mut self.s;
        for i in 0..s.l as usize {
            s.el[i] = s.elco[i + (s.nq as usize - 1) * 13];
        }
        s.nqnyh = s.nq as usize * s.nyh;
        s.rc = s.rc * s.el[0] / s.el0;
        s.el0 = s.el[0];
        s.conit = 0.5 / (s.nq + 2) as f64;
    }

    fn adjust_step_size(&mut self, rh: &mut f64) {
        let lyh = self.s.lyh;
        let s = &mut self.s;
        *rh = rh.min(s.rmax);
        *rh = *rh / (1.0f64).max(s.h.abs() * s.hmxi * (*rh));
        if s.meth != 2 {
            s.irflag = 0;
            let pdh = (s.h.abs() * s.pdlast).max(0.000001);
            if (*rh) * pdh * 1.00001 >= SM1[s.nq as usize - 1] {
                *rh = SM1[s.nq as usize - 1] / pdh;
                s.irflag = 1;
            }
        }
        let mut r = 1.0;
        for j in 1..s.l as usize {
            r *= *rh;
            for i in 0..s.n {
                self.rwork[lyh + i + j * s.nyh] *= r;
            }
        }
        s.h *= *rh;
        s.rc *= *rh;
        s.ialth = s.l;
    }

    fn predict(&mut self) {
        let lyh = self.s.lyh;
        let s = &mut self.s;
        if (s.rc - 1.0).abs() > s.ccmax {
            s.ipup = s.miter;
        }
        if s.nst >= s.nslp + s.msbp {
            s.ipup = s.miter;
        }
        s.tn += s.h;
        let mut i1 = s.nqnyh;
        for _ in 0..s.nq {
            i1 -= s.nyh;
            for i in i1..s.nqnyh {
                self.rwork[lyh + i] += self.rwork[lyh + i + s.nyh];
            }
        }
    }

    fn retract(&mut self) {
        let lyh = self.s.lyh;
        let s = &self.s;
        let mut i1 = s.nqnyh;
        for _ in 0..s.nq {
            i1 -= s.nyh;
            for i in i1..s.nqnyh {
                self.rwork[lyh + i] -= self.rwork[lyh + i + s.nyh];
            }
        }
    }

    fn yh_vmnorm(&self, col: usize) -> f64 {
        let s = &self.s;
        let off = s.lyh + col * s.nyh;
        vmnorm(
            s.n,
            &self.rwork[off..off + s.n],
            &self.rwork[s.lewt..s.lewt + s.n],
        )
    }

    fn prja(&mut self, f: &mut RhsFn, jac: &mut Option<&mut JacFn>, y: &mut [f64]) {
        let n = self.s.n;
        self.s.nje += 1;
        self.s.ierpj = 0;
        self.s.jcur = 1;
        let hl0 = self.s.h * self.s.el0;
        let lwm = self.s.lwm;
        let (lewt, lsavf) = (self.s.lewt, self.s.lsavf);
        if self.s.miter == 1 {
            let pd = (jac.as_mut().expect("Jacobian required"))(self.s.tn, y);
            let con = -hl0;
            for i in 0..n * n {
                self.rwork[lwm + 2 + i] = pd[i] * con;
            }
        } else {
            let fac0 = vmnorm(
                n,
                &self.rwork[lsavf..lsavf + n],
                &self.rwork[lewt..lewt + n],
            );
            let mut r0 = 1000.0 * self.s.h.abs() * self.s.uround * n as f64 * fac0;
            if r0 == 0.0 {
                r0 = 1.0;
            }
            self.rwork[lwm] = self.s.uround.sqrt();
            let srur = self.rwork[lwm];
            let mut j1 = 2;
            for j in 0..n {
                let yj = y[j];
                let r = (srur * yj.abs()).max(r0 / self.rwork[lewt + j]);
                y[j] += r;
                let fac = -hl0 / r;
                let tn = self.s.tn;
                let ftem = self.call_f(f, tn, y);
                for i in 0..n {
                    self.rwork[lwm + i + j1] = (ftem[i] - self.rwork[lsavf + i]) * fac;
                }
                y[j] = yj;
                j1 += n;
            }
            self.s.nfe += n as i32;
        }
        self.s.pdnorm = fnorm(
            n,
            &self.rwork[lwm + 2..lwm + 2 + n * n],
            &self.rwork[lewt..lewt + n],
        ) / hl0.abs();
        let mut j = 2;
        for _ in 0..n {
            self.rwork[lwm + j] += 1.0;
            j += n + 1;
        }
        let info = dgetrf(n, &mut self.rwork[lwm + 2..lwm + 2 + n * n], &mut self.ipiv);
        if info != 0 {
            self.s.ierpj = 1;
        }
    }

    fn solsy(&mut self, x: &mut [f64]) {
        self.s.iersl = 0;
        let n = self.s.n;
        let lwm = self.s.lwm;
        assert!(self.s.miter == 1 || self.s.miter == 2);
        dgetrs(n, &self.rwork[lwm + 2..lwm + 2 + n * n], &self.ipiv, x);
    }

    fn corrector_loop(
        &mut self,
        f: &mut RhsFn,
        jac: &mut Option<&mut JacFn>,
        pnorm: f64,
    ) -> (Corrector, i32, f64) {
        let n = self.s.n;
        let (lyh, nyh, lewt, lsavf, lacor) = (
            self.s.lyh,
            self.s.nyh,
            self.s.lewt,
            self.s.lsavf,
            self.s.lacor,
        );
        let mut m = 0;
        let mut rate = 0.0f64;
        let mut del;
        let mut delp = 0.0;
        let mut y: Vec<f64> = self.rwork[lyh..lyh + n].to_vec();
        let tn = self.s.tn;
        let sv = self.call_f(f, tn, &y);
        self.rwork[lsavf..lsavf + n].copy_from_slice(&sv);
        self.s.nfe += 1;
        if self.s.ipup > 0 {
            self.prja(f, jac, &mut y);
            self.s.ipup = 0;
            self.s.rc = 1.0;
            self.s.nslp = self.s.nst;
            self.s.crate_ = 0.7;
            if self.s.ierpj != 0 {
                self.y.copy_from_slice(&y);
                return (Corrector::NoConvergence, m, 0.0);
            }
        }
        for i in 0..n {
            self.rwork[lacor + i] = 0.0;
        }
        loop {
            if self.s.miter == 0 {
                for i in 0..n {
                    self.rwork[lsavf + i] =
                        self.s.h * self.rwork[lsavf + i] - self.rwork[lyh + i + nyh];
                    y[i] = self.rwork[lsavf + i] - self.rwork[lacor + i];
                }
                del = vmnorm(n, &y, &self.rwork[lewt..lewt + n]);
                for i in 0..n {
                    y[i] = self.rwork[lyh + i] + self.s.el[0] * self.rwork[lsavf + i];
                    self.rwork[lacor + i] = self.rwork[lsavf + i];
                }
            } else {
                for i in 0..n {
                    y[i] = self.s.h * self.rwork[lsavf + i]
                        - (self.rwork[lyh + i + nyh] + self.rwork[lacor + i]);
                }
                self.solsy(&mut y);
                del = vmnorm(n, &y, &self.rwork[lewt..lewt + n]);
                for i in 0..n {
                    self.rwork[lacor + i] += y[i];
                    y[i] = self.rwork[lyh + i] + self.s.el[0] * self.rwork[lacor + i];
                }
            }
            if del <= 100.0 * pnorm * self.s.uround {
                break;
            }
            if m != 0 || self.s.meth != 1 {
                if m != 0 {
                    let mut rm = 1024.0;
                    if del <= 1024.0 * delp {
                        rm = del / delp;
                    }
                    rate = rate.max(rm);
                    self.s.crate_ = (0.2 * self.s.crate_).max(rm);
                }
                let dcon = del * (1.0f64).min(1.5 * self.s.crate_)
                    / (self.s.tesco[1 + (self.s.nq as usize - 1) * 3] * self.s.conit);
                if dcon <= 1.0 {
                    self.s.pdest = self.s.pdest.max(rate / (self.s.h * self.s.el[0]).abs());
                    if self.s.pdest != 0.0 {
                        self.s.pdlast = self.s.pdest;
                    }
                    break;
                }
            }
            m += 1;
            if m == self.s.maxcor || (m >= 2 && del > 2.0 * delp) {
                self.y.copy_from_slice(&y);
                if self.s.miter != 0 && self.s.jcur != 1 {
                    self.s.icf = 1;
                    self.s.ipup = self.s.miter;
                    return (Corrector::Retry, m, del);
                }
                return (Corrector::NoConvergence, m, del);
            }
            delp = del;
            let tn = self.s.tn;
            let sv = self.call_f(f, tn, &y);
            self.rwork[lsavf..lsavf + n].copy_from_slice(&sv);
            self.s.nfe += 1;
        }
        self.y.copy_from_slice(&y);
        self.s.jcur = 0;
        (Corrector::Converged, m, del)
    }

    fn handle_corrector_failure(&mut self, ncf: &mut i32, told: f64) -> bool {
        self.s.icf = 2;
        *ncf += 1;
        self.s.rmax = 2.0;
        self.s.tn = told;
        self.retract();
        if self.s.ierpj < 0 || self.s.iersl < 0 {
            self.s.kflag = -3;
            return false;
        }
        if self.s.h.abs() <= self.s.hmin * 1.00001 || *ncf == self.s.mxncf {
            self.s.kflag = -2;
            return false;
        }
        let mut rh = 0.25f64;
        self.s.ipup = self.s.miter;
        rh = rh.max(self.s.hmin / self.s.h.abs());
        self.adjust_step_size(&mut rh);
        true
    }

    // Initial values mirror lsoda.c even where they are always overwritten.
    #[allow(unused_assignments)]
    fn stoda(&mut self, f: &mut RhsFn, jac: &mut Option<&mut JacFn>) {
        let n = self.s.n;
        let (lyh, nyh, lewt, lsavf, lacor) = (
            self.s.lyh,
            self.s.nyh,
            self.s.lewt,
            self.s.lsavf,
            self.s.lacor,
        );
        let mut rh = 0.0f64;
        let mut dsm = 0.0;
        let told = self.s.tn;
        let mut pdh = 0.0;
        let mut ncf = 0;
        let mut should_reset_rmax = false;
        let mut rhup;
        self.s.kflag = 0;
        self.s.ierpj = 0;
        self.s.iersl = 0;
        self.s.jcur = 0;
        self.s.icf = 0;
        match self.s.jstart {
            0 => {
                self.first_call_init();
                self.reset_el();
            }
            -1 => {
                self.s.ipup = self.s.miter;
                self.s.lmax = self.s.maxord + 1;
                if self.s.ialth == 1 {
                    self.s.ialth = 2;
                }
                if self.s.meth != self.s.mused {
                    cfode(self.s.meth, &mut self.s.elco, &mut self.s.tesco);
                    self.s.ialth = self.s.l;
                    self.reset_el();
                }
                if self.s.h != self.s.hold {
                    rh = self.s.h / self.s.hold;
                    self.s.h = self.s.hold;
                    rh = rh.max(self.s.hmin / self.s.h.abs());
                    self.adjust_step_size(&mut rh);
                }
            }
            -2 if self.s.h != self.s.hold => {
                rh = self.s.h / self.s.hold;
                self.s.h = self.s.hold;
                self.adjust_step_size(&mut rh);
            }
            _ => {}
        }
        self.predict();
        let mut pnorm = self.yh_vmnorm(0);

        'outer: loop {
            let (status, m_corr, del_corr) = self.corrector_loop(f, jac, pnorm);
            match status {
                Corrector::Converged => {}
                Corrector::Retry => continue,
                Corrector::NoConvergence => {
                    if !self.handle_corrector_failure(&mut ncf, told) {
                        self.s.hold = self.s.h;
                        self.s.jstart = 1;
                        return;
                    }
                    self.predict();
                    pnorm = self.yh_vmnorm(0);
                    continue;
                }
            }
            self.s.jcur = 0;
            let nqi = self.s.nq as usize;
            if m_corr == 0 {
                dsm = del_corr / self.s.tesco[1 + (nqi - 1) * 3];
            } else if m_corr > 0 {
                dsm = vmnorm(
                    n,
                    &self.rwork[lacor..lacor + n],
                    &self.rwork[lewt..lewt + n],
                ) / self.s.tesco[1 + (nqi - 1) * 3];
            }
            if dsm > 1.0 {
                self.s.kflag -= 1;
                self.s.tn = told;
                self.retract();
                self.s.rmax = 2.0;
                if self.s.h.abs() <= self.s.hmin * 1.00001 {
                    self.s.kflag = -1;
                    self.s.hold = self.s.h;
                    self.s.jstart = 1;
                    return;
                }
                if self.s.kflag <= -3 {
                    if self.s.kflag == -10 {
                        self.s.kflag = -1;
                        self.s.hold = self.s.h;
                        self.s.jstart = 1;
                        return;
                    }
                    rh = 0.1;
                    rh = (self.s.hmin / self.s.h.abs()).max(rh);
                    self.s.h *= rh;
                    let y: Vec<f64> = self.rwork[lyh..lyh + n].to_vec();
                    self.y.copy_from_slice(&y);
                    let tn = self.s.tn;
                    let sv = self.call_f(f, tn, &y);
                    self.rwork[lsavf..lsavf + n].copy_from_slice(&sv);
                    self.s.nfe += 1;
                    for i in 0..n {
                        self.rwork[lyh + i + nyh] = self.s.h * self.rwork[lsavf + i];
                    }
                    self.s.ipup = self.s.miter;
                    self.s.ialth = 5;
                    if self.s.nq == 1 {
                        self.predict();
                        pnorm = self.yh_vmnorm(0);
                        continue;
                    }
                    self.s.nq = 1;
                    self.s.l = 2;
                    self.reset_el();
                    self.predict();
                    pnorm = self.yh_vmnorm(0);
                    continue;
                }
                rhup = 0.0;
            } else {
                self.s.kflag = 0;
                should_reset_rmax = true;
                self.s.nst += 1;
                self.s.hu = self.s.h;
                self.s.nqu = self.s.nq;
                self.s.mused = self.s.meth;
                for j in 0..self.s.l as usize {
                    for i in 0..n {
                        self.rwork[lyh + i + j * nyh] += self.s.el[j] * self.rwork[lacor + i];
                    }
                }
                self.s.icount -= 1;
                if self.s.icount >= 0 {
                    // no method change
                } else if self.s.meth == 1 {
                    let cond_b = dsm > 100.0 * pnorm * self.s.uround && self.s.pdest != 0.0;
                    if !(self.s.nq > 5 || (!cond_b && self.s.irflag == 0)) {
                        let mut else_branch = false;
                        let (mut rh1, rh2, nqm2);
                        rh1 = 0.0;
                        if !cond_b {
                            rh2 = 2.0;
                            nqm2 = self.s.nq.min(self.s.mxords);
                        } else {
                            else_branch = true;
                            let exsm = 1.0 / self.s.l as f64;
                            rh1 = 1.0 / (1.2 * dsm.pw(exsm) + 0.0000012);
                            let mut rh1it = 2.0 * rh1;
                            pdh = self.s.pdlast * self.s.h.abs();
                            if pdh * rh1 > 0.00001 {
                                rh1it = SM1[self.s.nq as usize - 1] / pdh;
                            }
                            rh1 = rh1.min(rh1it);
                            if self.s.nq > self.s.mxords {
                                nqm2 = self.s.mxords;
                                let lm2 = self.s.mxords + 1;
                                let exm2 = 1.0 / lm2 as f64;
                                let dm2 = self.yh_vmnorm(lm2 as usize)
                                    / self.s.cm2[self.s.mxords as usize - 1];
                                rh2 = 1.0 / (1.2 * dm2.pw(exm2) + 0.0000012);
                            } else {
                                let dm2 = dsm
                                    * (self.s.cm1[self.s.nq as usize - 1]
                                        / self.s.cm2[self.s.nq as usize - 1]);
                                rh2 = 1.0 / (1.2 * dm2.pw(exsm) + 0.0000012);
                                nqm2 = self.s.nq;
                            }
                        }
                        if (else_branch && rh2 >= self.s.ratio * rh1) || !else_branch {
                            rh = rh2;
                            self.s.icount = 20;
                            self.s.meth = 2;
                            self.s.miter = self.s.jtyp;
                            self.s.pdlast = 0.0;
                            self.s.nq = nqm2;
                            self.s.l = self.s.nq + 1;
                            rh = rh.max(self.s.hmin / self.s.h.abs());
                            self.adjust_step_size(&mut rh);
                            should_reset_rmax = true;
                            break 'outer;
                        }
                    }
                } else {
                    let exsm = 1.0 / self.s.l as f64;
                    let (mut dm1, mut rh1, nqm1, exm1);
                    if self.s.mxordn >= self.s.nq {
                        dm1 = dsm
                            * (self.s.cm2[self.s.nq as usize - 1]
                                / self.s.cm1[self.s.nq as usize - 1]);
                        rh1 = 1.0 / (1.2 * dm1.pw(exsm) + 0.0000012);
                        nqm1 = self.s.nq;
                        exm1 = exsm;
                    } else {
                        nqm1 = self.s.mxordn;
                        let lm1 = self.s.mxordn + 1;
                        exm1 = 1.0 / lm1 as f64;
                        dm1 = self.yh_vmnorm(lm1 as usize) / self.s.cm1[self.s.mxordn as usize - 1];
                        rh1 = 1.0 / (1.2 * dm1.pw(exm1) + 0.0000012);
                    }
                    let mut rh1it = 2.0 * rh1;
                    pdh = self.s.pdnorm * self.s.h.abs();
                    if pdh * rh1 > 0.00001 {
                        rh1it = SM1[nqm1 as usize - 1] / pdh;
                    }
                    rh1 = rh1.min(rh1it);
                    let rh2 = 1.0 / (1.2 * dsm.pw(exsm) + 0.0000012);
                    if rh1 * self.s.ratio >= 5.0 * rh2 {
                        dm1 *= (0.001f64).max(rh1).pw(exm1);
                        if dm1 > 1000.0 * self.s.uround * pnorm {
                            rh = rh1;
                            self.s.icount = 20;
                            self.s.meth = 1;
                            self.s.miter = 0;
                            self.s.pdlast = 0.0;
                            self.s.nq = nqm1;
                            self.s.l = self.s.nq + 1;
                            rh = rh.max(self.s.hmin / self.s.h.abs());
                            self.adjust_step_size(&mut rh);
                            should_reset_rmax = true;
                            break 'outer;
                        }
                    }
                }
                // 488
                self.s.ialth -= 1;
                if self.s.ialth == 0 {
                    rhup = 0.0;
                    if self.s.l != self.s.lmax {
                        let lm = (self.s.lmax - 1) as usize;
                        for i in 0..n {
                            self.rwork[lsavf + i] =
                                self.rwork[lacor + i] - self.rwork[lyh + i + lm * nyh];
                        }
                        let dup = vmnorm(
                            n,
                            &self.rwork[lsavf..lsavf + n],
                            &self.rwork[lewt..lewt + n],
                        ) / self.s.tesco[2 + (self.s.nq as usize - 1) * 3];
                        let exup = 1.0 / (self.s.l as f64 + 1.0);
                        rhup = 1.0 / (1.4 * dup.pw(exup) + 0.0000014);
                    }
                } else {
                    if !(self.s.ialth > 1 || self.s.l == self.s.lmax) {
                        let lm = (self.s.lmax - 1) as usize;
                        for i in 0..n {
                            self.rwork[lyh + i + lm * nyh] = self.rwork[lacor + i];
                        }
                    }
                    let r = 1.0 / self.s.tesco[1 + (self.s.nqu as usize - 1) * 3];
                    for i in 0..n {
                        self.rwork[lacor + i] *= r;
                    }
                    self.s.hold = self.s.h;
                    self.s.jstart = 1;
                    return;
                }
            }
            // 540
            let exsm = 1.0 / self.s.l as f64;
            let mut rhsm = 1.0 / (1.2 * dsm.pw(exsm) + 0.0000012);
            let mut rhdn = 0.0;
            if self.s.nq != 1 {
                let ddn = self.yh_vmnorm((self.s.l - 1) as usize)
                    / self.s.tesco[(self.s.nq as usize - 1) * 3];
                let exdn = 1.0 / self.s.nq as f64;
                rhdn = 1.0 / (1.3 * ddn.pw(exdn) + 0.0000013);
            }
            if self.s.meth == 1 {
                pdh = (self.s.h.abs() * self.s.pdlast).max(0.000001);
                if self.s.l < self.s.lmax {
                    rhup = rhup.min(SM1[self.s.l as usize - 1] / pdh);
                }
                rhsm = rhsm.min(SM1[self.s.nq as usize - 1] / pdh);
                if self.s.nq > 1 {
                    rhdn = rhdn.min(SM1[self.s.nq as usize - 2] / pdh);
                }
                self.s.pdest = 0.0;
            }
            let newq;
            if rhsm >= rhup {
                if rhsm >= rhdn {
                    newq = self.s.nq;
                    rh = rhsm;
                } else {
                    newq = self.s.nq - 1;
                    rh = rhdn;
                    if self.s.kflag < 0 && rh > 1.0 {
                        rh = 1.0;
                    }
                }
            } else if rhup > rhdn {
                newq = self.s.l;
                rh = rhup;
                if rh < 1.1 {
                    self.s.ialth = 3;
                    should_reset_rmax = false;
                    break 'outer;
                }
                let r = self.s.el[self.s.l as usize - 1] / self.s.l as f64;
                for i in 0..n {
                    self.rwork[lyh + i + newq as usize * nyh] = self.rwork[lacor + i] * r;
                }
                self.s.nq = newq;
                self.s.l = self.s.nq + 1;
                self.reset_el();
                rh = rh.max(self.s.hmin / self.s.h.abs());
                self.adjust_step_size(&mut rh);
                should_reset_rmax = true;
                break 'outer;
            } else {
                newq = self.s.nq - 1;
                rh = rhdn;
                if self.s.kflag < 0 && rh > 1.0 {
                    rh = 1.0;
                }
            }
            let bypass = self.s.meth == 1 && rh * pdh * 1.00001 >= SM1[newq as usize - 1];
            if !bypass && self.s.kflag == 0 && rh < 1.1 {
                self.s.ialth = 3;
                should_reset_rmax = false;
                break 'outer;
            }
            if self.s.kflag <= -2 {
                rh = rh.min(0.2);
            }
            if newq != self.s.nq {
                self.s.nq = newq;
                self.s.l = self.s.nq + 1;
                self.reset_el();
            }
            rh = rh.max(self.s.hmin / self.s.h.abs());
            self.adjust_step_size(&mut rh);
            if self.s.kflag == 0 {
                should_reset_rmax = true;
                break 'outer;
            }
            self.predict();
            pnorm = self.yh_vmnorm(0);
        }
        if should_reset_rmax {
            self.s.rmax = 10.0;
        }
        let r = 1.0 / self.s.tesco[1 + (self.s.nqu as usize - 1) * 3];
        for i in 0..n {
            self.rwork[lacor + i] *= r;
        }
        self.s.hold = self.s.h;
        self.s.jstart = 1;
    }
}

trait NextUpToward {
    fn next_up_toward(self, target: f64) -> f64;
}

impl NextUpToward for f64 {
    /// C `nextafter(self, target)`.
    fn next_up_toward(self, target: f64) -> f64 {
        if self < target {
            self.next_up()
        } else if self > target {
            self.next_down()
        } else {
            target
        }
    }
}

/// `scipy.integrate.LSODA` OdeSolver (one LSODA step per `step()`).
pub struct LsodaSolver {
    pub inner: Lsoda,
    pub t: f64,
    pub y: Vec<f64>,
    pub t_old: Option<f64>,
    pub t_bound: f64,
    pub direction: f64,
    pub status: crate::ode::Status,
    istate: i32,
    pub n: usize,
}

impl LsodaSolver {
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the `scipy.integrate.LSODA(...)` signature argument for argument; a parameter struct would obscure the 1:1 mapping"
    )]
    pub fn new(
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        max_step: f64,
        min_step: f64,
        rtol: f64,
        atol: &[f64],
        has_jac: bool,
    ) -> LsodaSolver {
        let n = y0.len();
        let direction = if t_bound != t0 {
            (t_bound - t0).signum()
        } else {
            1.0
        };
        let max_step = if max_step == f64::INFINITY {
            0.0
        } else {
            max_step
        };
        let rtol = if rtol < 100.0 * f64::EPSILON {
            100.0 * f64::EPSILON
        } else {
            rtol
        };
        let inner = Lsoda::new(
            n,
            y0,
            &[rtol],
            atol,
            max_step,
            min_step,
            0.0 * direction,
            has_jac,
            t_bound,
        );
        LsodaSolver {
            inner,
            t: t0,
            y: y0.to_vec(),
            t_old: None,
            t_bound,
            direction,
            status: crate::ode::Status::Running,
            istate: 1,
            n,
        }
    }

    pub fn step_size(&self) -> Option<f64> {
        self.t_old.map(|to| (self.t - to).abs())
    }

    /// RocketPy updates the LSODA critical time when the node bound changes.
    pub fn set_t_bound(&mut self, t_bound: f64) {
        self.t_bound = t_bound;
        self.inner.rwork[0] = t_bound;
    }

    pub fn nfev(&self) -> usize {
        self.inner.nfev
    }

    pub fn step(&mut self, f: &mut RhsFn, jac: Option<&mut JacFn>) {
        use crate::ode::Status;
        assert_eq!(self.status, Status::Running);
        if self.n == 0 || self.t == self.t_bound {
            self.t_old = Some(self.t);
            self.t = self.t_bound;
            self.status = Status::Finished;
            return;
        }
        let t = self.t;
        let (t_new, istate) = self
            .inner
            .call(f, jac, self.t, self.t_bound, 5, self.istate);
        if istate < 0 {
            self.status = Status::Failed;
            return;
        }
        self.istate = 2;
        self.t = t_new;
        self.y = self.inner.y.clone();
        self.t_old = Some(t);
        if self.direction * (self.t - self.t_bound) >= 0.0 {
            self.status = Status::Finished;
        }
    }

    /// `LSODA._dense_output_impl`.
    pub fn dense_output(&self) -> LsodaDense {
        let order = self.inner.iwork[13] as usize;
        let h = self.inner.rwork[11];
        let n = self.n;
        let mut yh = vec![vec![0.0; order + 1]; n];
        for i in 0..n {
            for k in 0..=order {
                yh[i][k] = self.inner.rwork[20 + i + k * n];
            }
        }
        if (self.inner.iwork[14] as usize) < order {
            let fac = (h / self.inner.rwork[10]).pw(order as f64);
            for row in yh.iter_mut() {
                row[order] *= fac;
            }
        }
        LsodaDense { t: self.t, h, yh }
    }
}

pub struct LsodaDense {
    pub t: f64,
    pub h: f64,
    pub yh: Vec<Vec<f64>>,
}

impl LsodaDense {
    pub fn eval(&self, t: f64) -> Vec<f64> {
        let x0 = (t - self.t) / self.h;
        let k = self.yh[0].len();
        // x0 ** arange(k) (libm pow per element; pow(x, 0) == 1 and
        // pow(x, 1) == x exactly, so those two calls are skipped)
        let x: Vec<f64> = (0..k)
            .map(|p| match p {
                0 => 1.0,
                1 => x0,
                _ => x0.pw(p as f64),
            })
            .collect();
        crate::ode::gemv_t(&self.yh, &x)
    }

    /// Selected components of `eval(t)` (bit-identical, see `gemv_t_row`).
    pub fn eval_rows(&self, t: f64, rows: &[usize], out: &mut [f64]) {
        let x0 = (t - self.t) / self.h;
        let k = self.yh[0].len();
        let x: Vec<f64> = (0..k)
            .map(|p| match p {
                0 => 1.0,
                1 => x0,
                _ => x0.pw(p as f64),
            })
            .collect();
        for (o, &i) in out.iter_mut().zip(rows) {
            *o = crate::ode::gemv_t_row(&self.yh, &x, i);
        }
    }
}
