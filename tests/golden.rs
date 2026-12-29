//! Bit-exact golden tests against NumPy / SciPy / RocketPy outputs.
//!
//! Expected values come from `verify/make_golden.py`, run with
//! `OPENBLAS_CORETYPE=Prescott`. Every comparison is exact (`==` on f64):
//! these routines reproduce the reference operation order, so any refactor
//! that changes rounding shows up here before it shows up in a flight.

use rust_flight::aero::{AeroSurface, SurfaceConfig};
use rust_flight::function::{Extrap, Function, Interp};
use rust_flight::lapack::dgetrf;
use rust_flight::lsoda::LsodaSolver;
use rust_flight::minpack::fsolve;
use rust_flight::ode::{Status, blas_ddot, gemv_t};
use rust_flight::pymath::PyPow;
use serde_json::Value;

fn golden() -> Value {
    serde_json::from_str(include_str!("data/golden.json")).unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Same input formula as `gen` in verify/make_golden.py.
fn input(rows: usize, cols: usize, seed: usize) -> Vec<Vec<f64>> {
    (0..rows)
        .map(|i| {
            (0..cols)
                .map(|j| {
                    let e = ((i * 3 + j * 5 + seed) % 7) as i32 - 3;
                    (seed as f64 * 1.37 + i as f64 * 0.731 + j as f64 * 0.419).sin()
                        * 10f64.pw(e as f64)
                })
                .collect()
        })
        .collect()
}

fn assert_bits(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits(),
            "{what}[{k}]: got {g:e}, want {w:e}"
        );
    }
}

/// Compare values that pass through libm (`hypot`, `acos`, ...). Those
/// functions are not guaranteed to round identically on every platform, so a
/// few ULP of slack is appropriate here; the pure-Rust arithmetic checks above
/// stay bit-exact.
fn assert_close_ulps(what: &str, got: &[f64], want: &[f64], ulps: u64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        let tol = ulps as f64 * f64::EPSILON * g.abs().max(w.abs()).max(f64::MIN_POSITIVE);
        assert!(
            (g - w).abs() <= tol,
            "{what}[{k}]: got {g:e}, want {w:e} (diff {:e}, tol {tol:e})",
            (g - w).abs()
        );
    }
}

#[test]
fn gemv_t_matches_numpy_dot() {
    for case in golden()["gemv_t"].as_array().unwrap() {
        let (n, m) = (
            case["n"].as_u64().unwrap() as usize,
            case["m"].as_u64().unwrap() as usize,
        );
        let a = input(n, m, n * 17 + m);
        let x = input(1, m, n + 3 * m).remove(0);
        assert_bits(
            &format!("gemv_t n={n} m={m}"),
            &gemv_t(&a, &x),
            &floats(&case["y"]),
        );
    }
}

#[test]
fn ddot_matches_numpy() {
    for case in golden()["ddot"].as_array().unwrap() {
        let n = case["n"].as_u64().unwrap() as usize;
        let x = input(1, n, n).remove(0);
        let y = input(1, n, n + 100).remove(0);
        assert_bits(
            &format!("ddot n={n}"),
            &[blas_ddot(&x, &y)],
            &[case["dot"].as_f64().unwrap()],
        );
        assert_bits(
            &format!("norm n={n}"),
            &[blas_ddot(&x, &x).sqrt()],
            &[case["norm"].as_f64().unwrap()],
        );
    }
}

#[test]
fn dgetrf_matches_openblas() {
    for case in golden()["dgetrf"].as_array().unwrap() {
        let n = case["n"].as_u64().unwrap() as usize;
        let rows = input(n, n, 1000 + n);
        let mut a: Vec<f64> = (0..n * n).map(|k| rows[k % n][k / n]).collect(); // column-major
        let mut ipiv = vec![0i64; n];
        let info = dgetrf(n, &mut a, &mut ipiv);
        assert_eq!(info as i64, case["info"].as_i64().unwrap());
        let want_piv: Vec<i64> = case["ipiv"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(ipiv, want_piv, "dgetrf n={n}: pivots");
        assert_bits(&format!("dgetrf n={n}"), &a, &floats(&case["lu_colmajor"]));
    }
}

#[test]
fn function_matches_rocketpy() {
    let g = golden();
    let xs = floats(&g["function_x"]);
    let qs = floats(&g["function_q"]);
    let ys: Vec<f64> = xs.iter().map(|x| (1.3 * x).sin() + 0.1 * x * x).collect();
    for case in g["function"].as_array().unwrap() {
        let (interp, extrap) = (
            case["interp"].as_str().unwrap(),
            case["extrap"].as_str().unwrap(),
        );
        let ex = match extrap {
            "constant" => Extrap::Constant,
            "natural" => Extrap::Natural,
            _ => Extrap::Zero,
        };
        let f = Function::from_sorted(
            xs.clone(),
            ys.clone(),
            Some(Interp::parse(interp)),
            Some(ex),
        );
        let tag = format!("{interp}/{extrap}");
        let got: Vec<f64> = qs.iter().map(|&q| f.get(q)).collect();
        assert_bits(&format!("{tag} get"), &got, &floats(&case["get"]));
        let got: Vec<f64> = qs[3..12]
            .iter()
            .map(|&q| f.differentiate(q, 1e-6, 1))
            .collect();
        assert_bits(
            &format!("{tag} differentiate"),
            &got,
            &floats(&case["diff"]),
        );
        let got: Vec<f64> = [(0.0, 7.0), (0.5, 3.3), (1.0, 6.5)]
            .iter()
            .map(|&(a, b)| f.integral(a, b))
            .collect();
        assert_bits(&format!("{tag} integral"), &got, &floats(&case["integral"]));
    }
}

#[test]
fn lsoda_robertson_matches_scipy() {
    let g = &golden()["lsoda_robertson"];
    let mut f = |_t: f64, y: &[f64]| {
        vec![
            -0.04 * y[0] + 1.0e4 * y[1] * y[2],
            0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1],
            3.0e7 * y[1] * y[1],
        ]
    };
    let mut s = LsodaSolver::new(
        0.0,
        &[1.0, 0.0, 0.0],
        1.0e3,
        f64::INFINITY,
        0.0,
        1e-6,
        &[1e-8, 1e-12, 1e-8],
        false,
    );
    let (mut ts, mut ys) = (vec![0.0], vec![vec![1.0, 0.0, 0.0]]);
    while s.status == Status::Running {
        s.step(&mut f, None);
        ts.push(s.t);
        ys.push(s.y.clone());
    }
    assert_bits("robertson t", &ts, &floats(&g["t"]));
    let want_y = g["y"].as_array().unwrap();
    for (k, y) in ys.iter().enumerate() {
        assert_bits(&format!("robertson y step {k}"), y, &floats(&want_y[k]));
    }
    let dense = s.dense_output();
    assert_bits(
        "robertson dense",
        &dense.eval(g["dense_t"].as_f64().unwrap()),
        &floats(&g["dense_y"]),
    );
}

#[test]
fn nose_bluffness_matches_rocketpy() {
    for case in golden()["nose_bluffness"].as_array().unwrap() {
        let kind = case["kind"].as_str().unwrap();
        let b = case["bluffness"].as_f64().unwrap();
        let cfg = SurfaceConfig::NoseCone {
            length: 0.55829,
            kind: kind.into(),
            position: 0.0,
            base_radius: Some(0.0635),
            bluffness: Some(b),
            power: None,
            name: "Nose Cone".into(),
        };
        let nose = AeroSurface::from_config(&cfg, 0.0635);
        assert_bits(
            &format!("{kind} bluffness {b} cpz"),
            &[nose.cpz],
            &[case["cpz"].as_f64().unwrap()],
        );
    }
}

#[test]
fn free_form_fins_match_rocketpy() {
    let g = golden();
    let machs = floats(&g["fin_machs"]);
    for case in g["free_form_fins"].as_array().unwrap() {
        let pts: Vec<(f64, f64)> = case["points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
            .collect();
        let n = case["n"].as_u64().unwrap() as usize;
        let radius = case["radius"].as_f64().unwrap();
        let cfg = SurfaceConfig::FreeFormFins {
            n,
            shape_points: pts,
            position: 0.0,
            cant_angle: case["cant"].as_f64().unwrap(),
            radius: Some(radius),
            airfoil: None,
            name: "Fins".into(),
        };
        let fins = AeroSurface::from_config(&cfg, radius);
        let tag = format!("{} n={n}", case["shape"].as_str().unwrap());
        assert_bits(
            &format!("{tag} cpz"),
            &[fins.cpz],
            &[case["cpz"].as_f64().unwrap()],
        );
        let roll = fins.roll.as_ref().unwrap();
        let sample = |f: &Function| machs.iter().map(|&m| f.get(m)).collect::<Vec<_>>();
        // `free_form_geometry` uses libm `hypot`/`acos`; allow a few ULP so
        // this test also passes on CI runners with a different glibc/cpu.
        assert_close_ulps(
            &format!("{tag} clalpha"),
            &sample(&fins.clalpha),
            &floats(&case["clalpha"]),
            8,
        );
        assert_close_ulps(
            &format!("{tag} clf_delta"),
            &sample(&roll.clf_delta),
            &floats(&case["clf_delta"]),
            8,
        );
        assert_close_ulps(
            &format!("{tag} cld_omega"),
            &sample(&roll.cld_omega),
            &floats(&case["cld_omega"]),
            8,
        );
    }
}

#[test]
fn fsolve_matches_scipy() {
    type Problem = Box<dyn FnMut(&[f64]) -> Vec<f64>>;
    let g = golden();
    let problems: Vec<(&str, Problem, Vec<f64>)> = vec![
        (
            "cosx",
            Box::new(|x: &[f64]| vec![x[0].cos() - x[0]]),
            vec![1.0],
        ),
        (
            "cubic",
            Box::new(|x: &[f64]| vec![x[0].pw(3.0) - 2.0]),
            vec![1.0],
        ),
        (
            "sys2",
            Box::new(|x: &[f64]| {
                vec![
                    x[0] + 0.5 * (x[0] - x[1]).pw(3.0) - 1.0,
                    0.5 * (x[1] - x[0]).pw(3.0) + x[1],
                ]
            }),
            vec![0.0, 0.0],
        ),
        (
            "sys3",
            Box::new(|x: &[f64]| {
                vec![
                    x[0].pw(2.0) + x[1].pw(2.0) + x[2].pw(2.0) - 3.0,
                    x[0] * x[1] - x[2],
                    x[0].sin() + x[2] - 1.0,
                ]
            }),
            vec![0.5, 1.5, 0.3],
        ),
    ];
    for (name, mut fun, x0) in problems {
        let want = &g["fsolve"][name];
        let r = fsolve(fun.as_mut(), &x0);
        assert_eq!(r.info as i64, want["ier"].as_i64().unwrap(), "{name}: info");
        assert_bits(&format!("fsolve {name}"), &r.x, &floats(&want["x"]));
    }
}
