# Status / handover (2026-11-18, LSODA bit-exact done)

## Done (phases 0–7 of PLAN.md + most of phase 8)
Rust crate `rocketpy_rs` (src/) ports the RocketPy 1.13.0 physics core: Function algebra,
Environment (ISA + custom), GenericMotor, SolidMotor, Rocket, nose/trapezoidal/elliptical fins/tail,
parachutes, Flight (all phases/events), SciPy RK23/RK45/DOP853 **and LSODA** (`src/lsoda.rs`).

## Verification (run: `.venv/bin/python verify/summary.py`)
- `reference/nofma/` = RocketPy run with `OPENBLAS_CORETYPE=Prescott` (OpenBLAS without FMA).
  Against these, **every scenario × solver (LSODA, RK45, DOP853, RK23) is bit-identical**:
  all components, every integration step, every output.
- `reference/native/` = RocketPy with this CPU's default OpenBLAS (FMA) kernel: agreement ≤3e-5
  relative (≤3 cm apogee). Same size as RocketPy's own Haswell-vs-Prescott difference, i.e.
  RocketPy itself is not reproducible across CPUs beyond this level (r_CM_ddot is a finite
  difference with dx=1e-6 that amplifies ulp differences ~1e12).
- Rust run time ≈0.03 s per flight vs ≈1.5–2.3 s in Python.

## Key findings needed to keep bit-exactness (see code comments)
- Python/NumPy scalar `x**p` = libm `pow` → use `.pw()` (src/pymath.rs), never `powf` literal folding.
- NumPy arrays (≥10 points, `_LIST_VECTORIZE_THRESHOLD`) use `t*t` for `**2` → `eval_vec`/`integral_vec`.
- Complex-step values from array Functions are NumPy complex128 (division multiplies by reciprocal) → `C.np` flag.
- `np.linalg.norm` = OpenBLAS SSE2 `ddot` order → `ode::blas_ddot`.
- `solve_banded` tridiagonal = LAPACK `dgtsv` → `function::dgtsv`.
- LSODA dense output `np.dot(yh, x)` (C-ordered, n≥2 rows) = OpenBLAS `dgemv_t_4.c` → `ode::gemv_t`.
- LSODA's `dgetrf` (n=13) = OpenBLAS left-looking `getf2_k.c` (strided ddot + dgemv_n buffer
  path) → `lsoda::dgetrf`. `dgetrs` (trsv = axpy for n < DTB_ENTRIES) already matched.
- Python models of these kernels, checked against the real library with
  `OPENBLAS_CORETYPE=Prescott`: `verify/blas_models/`.

## Next steps / not yet done (PLAN.md out-of-scope / stretch)
FreeFormFins, nose bluffness, air brakes/controllers/sensors, liquid/hybrid motors, 3-DOF, weather
data files, custom trigger callables, `VERIFICATION.md` write-up, README/usage example, unit-test
expansion, cleanup of debug binaries (`src/bin/debug_*.rs`) and debug hooks
(`RPRS_GRAIN_NODES`, `RPRS_DERIV_LOG`, `RPRS_TERMS`).

## How to reproduce
```
.venv/bin/python verify/run_rocketpy.py scenarios/X.json SOLVER out.json   # reference
cargo build --release && ./target/release/verify_rs scenarios/X.json SOLVER out.json
.venv/bin/python verify/compare.py ref.json out.json --detail
```
