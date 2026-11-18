# Verification of rocketpy_rs against RocketPy 1.13.0

**Result:** for all 8 scenarios × 4 ODE solvers (32 flights), the Rust port reproduces
RocketPy **bit for bit**: the same integration steps, every state component at every step,
all sampled component functions and all derived flight outputs, with 0 difference. This
holds when RocketPy runs with OpenBLAS's no-FMA kernel. With the machine's default kernel,
the remaining differences equal RocketPy's own variation between BLAS kernels.
The Rust port is 40–93× faster per flight (median 64×).

Software: RocketPy 1.13.0, NumPy/SciPy 1.18.1 with scipy-openblas 0.3.34, Python 3.14.10,
Rust 2024 edition (release build). Hardware: Intel Core i7-10510U (laptop, 4 cores / 8 threads), Fedora Linux.

## Method

1. **Shared scenarios.** `scenarios/*.json` describe environment, motor, rocket and flight.
   `verify/run_rocketpy.py` builds each with real RocketPy; `src/bin/verify_rs.rs` builds
   the same scenario with the Rust port. Both write the same JSON fields.
2. **Component checks.** Before any flight is compared, these are sampled on dense grids
   and compared: atmosphere (pressure, temperature, density, speed of sound, viscosity,
   wind), gravity, thrust, motor/rocket mass, CoM and inertia, drag curves, static margin,
   CP position and each aerodynamic surface's lift/roll coefficients.
3. **Flight checks.** The complete solution array (time + 13 states at every accepted
   step), number of steps and the derived outputs: rail exit time/velocity, apogee
   (time, x, y), impact point/velocity, final time, parachute event times, max speed,
   Mach, acceleration, dynamic pressure, stability margins, max angle of attack.
4. **Two reference sets**, produced by the same RocketPy installation:
   - `reference/nofma/`: `OPENBLAS_CORETYPE=Prescott`, OpenBLAS's SSE2/SSE3 kernels
     without fused multiply-add. Their summation order is documented in source and
     reproducible, so the Rust port targets it exactly.
   - `reference/native/`: the kernel OpenBLAS auto-selects on this CPU (Haswell, AVX2+FMA),
     i.e. what a RocketPy user normally gets.
5. **Golden unit tests** (`tests/golden.rs`, data from `verify/make_golden.py`) pin
   bit-exact results of the numerical building blocks against NumPy/SciPy/RocketPy:
   `np.dot` (dgemv), `np.linalg.norm` (ddot), LAPACK `dgetrf`, RocketPy `Function`
   (5 interpolations × 3 extrapolations: values, derivatives, integrals), SciPy's
   LSODA on the stiff Robertson problem, `scipy.optimize.fsolve`, nose-cone bluffness
   (7 kinds × 6 ratios) and FreeFormFins (4 outlines × 3 fin counts: CP, lift and roll
   coefficients).

Reproduce: `cargo build --release && cargo test --release && .venv/bin/python verify/summary.py`.

## Scenarios

| scenario | what it exercises |
|---|---|
| `calisto_generic_isa` | GenericMotor, ISA atmosphere, no wind, equator |
| `calisto_generic_wind` | GenericMotor, custom atmosphere with altitude-dependent wind u/v, WGS84, elevation 600 m, fin cant (roll) |
| `calisto_generic_max_dt` | as above with `max_time_step = 0.25 s` |
| `calisto_solid` | SolidMotor (grain-burn ODE via LSODA), von Kármán nose, Spaceport America location |
| `calisto_solid_apogee` | as above with `terminate_on_apogee = True` |
| `elliptical_nose_to_tail` | elliptical fins, `nose_to_tail` rocket and `combustion_chamber_to_nozzle` motor coordinate systems, CM eccentricity |
| `freeform_bluff_triggers` | FreeFormFins (6-point swept outline, cant), LV-Haack nose with bluffness 0.3, custom triggers: drogue on vertical acceleration (`u_dot`), main on descent rate + height |
| `conical_bluff_pressure_nodes` | SolidMotor, conical nose with bluffness 0.2, main on a custom pressure trigger (4-argument `sensors` form), `time_overshoot = False` (triggers checked at 20 Hz time nodes, 3 300–11 500 steps) |

All use a drogue + main parachute pair with lag (apogee/height triggers unless noted), rail
buttons and the Cesaroni M1670 thrust curve with power-off/on drag curves.

## Results

"max rel. diff" is the largest relative difference over all component samples and flight
outputs. "identical steps" counts solution rows that match RocketPy within 1e-9 relative.
For no-FMA, every value is in fact exactly equal.

| scenario | solver | steps | identical steps (no-FMA) | max rel. diff (no-FMA) | max rel. diff (default BLAS) | Δ apogee (default BLAS) |
|---|---|---|---|---|---|---|
| calisto_generic_isa | LSODA | 967 | 967 of 967 | 0 (bit-identical) | 2.4e-05 | 1.47 cm |
| calisto_generic_isa | RK45 | 552 | 552 of 552 | 0 (bit-identical) | 5.3e-07 | 0.0822 cm |
| calisto_generic_isa | DOP853 | 210 | 210 of 210 | 0 (bit-identical) | 5.8e-04 | 39.8 cm |
| calisto_generic_isa | RK23 | 142 | 142 of 142 | 0 (bit-identical) | 1.1e-07 | 6.8e-04 cm |
| calisto_generic_max_dt | LSODA | 2052 | 2052 of 2052 | 0 (bit-identical) | 1.0e-05 | 1.4 cm |
| calisto_generic_max_dt | RK45 | 1506 | 1506 of 1506 | 0 (bit-identical) | 9.7e-06 | 1.37 cm |
| calisto_generic_max_dt | DOP853 | 1263 | 1263 of 1263 | 0 (bit-identical) | 1.3e-04 | 4.03 cm |
| calisto_generic_max_dt | RK23 | 161 | 161 of 161 | 0 (bit-identical) | 3.5e-08 | 3.4e-04 cm |
| calisto_generic_wind | LSODA | 1111 | 1111 of 1111 | 0 (bit-identical) | 6.8e-07 | 6.2e-04 cm |
| calisto_generic_wind | RK45 | 559 | 559 of 559 | 0 (bit-identical) | 9.7e-06 | 1.37 cm |
| calisto_generic_wind | DOP853 | 216 | 216 of 216 | 0 (bit-identical) | 3.1e-05 | 3.04 cm |
| calisto_generic_wind | RK23 | 142 | 142 of 142 | 0 (bit-identical) | 3.5e-08 | 3.4e-04 cm |
| calisto_solid | LSODA | 1023 | 1023 of 1023 | 0 (bit-identical) | 2.8e-04 | 0.0615 cm |
| calisto_solid | RK45 | 555 | 555 of 555 | 0 (bit-identical) | 2.5e-09 | 4.8e-08 cm |
| calisto_solid | DOP853 | 216 | 216 of 216 | 0 (bit-identical) | 2.7e-08 | 5.1e-04 cm |
| calisto_solid | RK23 | 139 | 139 of 139 | 0 (bit-identical) | 2.9e-12 | 2.3e-11 cm |
| calisto_solid_apogee | LSODA | 863 | 863 of 863 | 0 (bit-identical) | 1.8e-06 | 0.0615 cm |
| calisto_solid_apogee | RK45 | 387 | 387 of 387 | 0 (bit-identical) | 1.2e-13 | 4.8e-08 cm |
| calisto_solid_apogee | DOP853 | 128 | 128 of 128 | 0 (bit-identical) | 1.1e-09 | 5.1e-04 cm |
| calisto_solid_apogee | RK23 | 117 | 117 of 117 | 0 (bit-identical) | 7.6e-14 | 2.3e-11 cm |
| conical_bluff_pressure_nodes | LSODA | 11493 | 11493 of 11493 | 0 (bit-identical) | 1.9e-05 | 3.08 cm |
| conical_bluff_pressure_nodes | RK45 | 3471 | 3471 of 3471 | 0 (bit-identical) | 5.7e-10 | 8.1e-08 cm |
| conical_bluff_pressure_nodes | DOP853 | 3291 | 3291 of 3291 | 0 (bit-identical) | 7.3e-09 | 3.1e-07 cm |
| conical_bluff_pressure_nodes | RK23 | 5371 | 5371 of 5371 | 0 (bit-identical) | 2.4e-11 | 1.3e-08 cm |
| elliptical_nose_to_tail | LSODA | 912 | 912 of 912 | 0 (bit-identical) | 2.4e-06 | 0.232 cm |
| elliptical_nose_to_tail | RK45 | 500 | 500 of 500 | 0 (bit-identical) | 8.1e-07 | 0.0888 cm |
| elliptical_nose_to_tail | DOP853 | 183 | 183 of 183 | 0 (bit-identical) | 1.5e-06 | 0.127 cm |
| elliptical_nose_to_tail | RK23 | 2347 | 2347 of 2347 | 0 (bit-identical) | 5.2e-08 | 0.0059 cm |
| freeform_bluff_triggers | LSODA | 1054 | 1054 of 1054 | 0 (bit-identical) | 1.4e-05 | 0.521 cm |
| freeform_bluff_triggers | RK45 | 469 | 469 of 469 | 0 (bit-identical) | 7.0e-05 | 6.57 cm |
| freeform_bluff_triggers | DOP853 | 210 | 210 of 210 | 0 (bit-identical) | 9.3e-04 | 32 cm |
| freeform_bluff_triggers | RK23 | 147 | 147 of 147 | 0 (bit-identical) | 7.1e-08 | 6.4e-04 cm |

### Why the default-BLAS reference differs, and why that is RocketPy's limit

RocketPy's results depend on which OpenBLAS kernel runs. Comparing RocketPy with itself
(`reference/native` vs `reference/nofma`) gives **exactly the numbers in the last two
columns above**, because the Rust port equals the no-FMA run bit for bit. The spread
reaches 9.3e-4 relative (max dynamic pressure, `freeform_bluff_triggers` with DOP853) and
40 cm of apogee (1.3e-4, `calisto_generic_isa` with DOP853).

The main amplifier is `Flight.u_dot_generalized`, which takes the second derivative of the
CoM position with a finite difference (`differentiate(t, order=2)`, dx = 1e-6). This
multiplies 1-ulp rounding differences by about 1e12 (see `KNOWN_ROCKETPY_BUGS.md` #2).
FMA vs non-FMA `ddot`/`dgemv` in `np.linalg.norm`, `np.dot` and LAPACK produce exactly
such 1-ulp differences. They then change step-size decisions, so the default-kernel runs
take different step sequences (e.g. 1254 vs 1023 LSODA steps for `calisto_solid`) and can shift parachute events by a
sampling interval.
The port therefore cannot match a default-kernel RocketPy run more closely than RocketPy
matches itself on another CPU.

### Exactness rules

Reproducing RocketPy bit for bit required copying not just the formulas but the exact
operation order of everything underneath. The main points (details in code comments):

- Python `x**p` is libm `pow` (`pymath::PyPow::pw`), never `powi` or constant folding.
- NumPy array arithmetic (≥10 points) squares by `t*t`; complex-step values from array
  Functions follow NumPy complex128 division.
- `np.linalg.norm` = OpenBLAS SSE2 `ddot` (`ode::blas_ddot`); `np.dot(A, x)` = OpenBLAS
  `dgemv_t` (`ode::gemv_t`); `np.vander` builds powers by cumulative product.
- LAPACK through OpenBLAS: `dgtsv` (spline coefficients), `dgetrf`/`dgetrs`/`dgesv`
  (`lapack`; LSODA Newton iteration, polynomial interpolation). For small n, OpenBLAS's
  `dgetrf` is the left-looking `getf2` with strided `ddot` and `dgemv_n`.
- SciPy's RK23/RK45/DOP853, the C translation of LSODA (`scipy/integrate/src/lsoda.c`)
  and MINPACK `hybrd` (`fsolve`) are ported statement by statement.
- Nose-cone bluffness evaluates complex-step slopes on NumPy `complex128` values:
  lexicographic `min`/`max`, NumPy's integer powers, and glibc `cacos`/`csin`/`csqrt`/`cpow`
  (called through FFI, which is what NumPy uses).

Python models of the OpenBLAS kernels, checked against the real library, are in
`verify/blas_models/`.

## Performance

`verify/benchmark.py` times both implementations in one process each, median of 5 runs.
**Flight** is the `Flight(...)` construction: the complete integration from rail to
impact (or apogee) including all event handling. **Setup** is building Environment,
Motor (including the SolidMotor grain-burn ODE) and Rocket. RocketPy runs with the default
OpenBLAS kernel, as users run it. The Rust port is single-threaded.

| scenario | solver | steps | RocketPy flight [s] | Rust flight [ms] | speed-up | RocketPy setup [s] | Rust setup [ms] |
|---|---|---|---|---|---|---|---|
| calisto_generic_isa | LSODA | 967 | 1.334 | 33.8 | 40x | 0.069 | 1.22 |
| calisto_generic_isa | RK45 | 552 | 2.086 | 29.9 | 70x | 0.057 | 1.12 |
| calisto_generic_isa | DOP853 | 210 | 1.600 | 27.9 | 57x | 0.187 | 1.05 |
| calisto_generic_isa | RK23 | 142 | 0.134 | 1.8 | 76x | 0.056 | 1.05 |
| calisto_generic_max_dt | LSODA | 2052 | 1.398 | 31.9 | 44x | 0.055 | 1.06 |
| calisto_generic_max_dt | RK45 | 1506 | 2.216 | 33.7 | 66x | 0.061 | 1.18 |
| calisto_generic_max_dt | DOP853 | 1263 | 2.416 | 39.5 | 61x | 0.057 | 1.26 |
| calisto_generic_max_dt | RK23 | 161 | 0.145 | 1.9 | 77x | 0.056 | 1.19 |
| calisto_generic_wind | LSODA | 1111 | 1.302 | 29.7 | 44x | 0.055 | 1.20 |
| calisto_generic_wind | RK45 | 559 | 1.921 | 30.2 | 64x | 0.055 | 1.13 |
| calisto_generic_wind | DOP853 | 216 | 1.657 | 28.2 | 59x | 0.072 | 1.17 |
| calisto_generic_wind | RK23 | 142 | 0.139 | 1.8 | 76x | 0.055 | 1.06 |
| calisto_solid | LSODA | 1023 | 1.287 | 27.6 | 47x | 0.067 | 1.09 |
| calisto_solid | RK45 | 555 | 1.801 | 26.5 | 68x | 0.067 | 1.14 |
| calisto_solid | DOP853 | 216 | 1.590 | 25.9 | 61x | 0.066 | 1.37 |
| calisto_solid | RK23 | 139 | 0.114 | 1.2 | 93x | 0.069 | 1.20 |
| calisto_solid_apogee | LSODA | 863 | 0.854 | 11.3 | 75x | 0.070 | 1.19 |
| calisto_solid_apogee | RK45 | 387 | 1.112 | 12.0 | 92x | 0.069 | 1.13 |
| calisto_solid_apogee | DOP853 | 128 | 0.935 | 11.2 | 84x | 0.068 | 1.21 |
| calisto_solid_apogee | RK23 | 117 | 0.108 | 1.2 | 90x | 0.067 | 1.37 |
| conical_bluff_pressure_nodes | LSODA | 11493 | 5.439 | 92.5 | 59x | 0.080 | 1.20 |
| conical_bluff_pressure_nodes | RK45 | 3471 | 2.854 | 63.0 | 45x | 0.074 | 1.17 |
| conical_bluff_pressure_nodes | DOP853 | 3291 | 4.528 | 90.0 | 50x | 0.085 | 1.32 |
| conical_bluff_pressure_nodes | RK23 | 5371 | 4.228 | 77.8 | 54x | 0.085 | 1.73 |
| elliptical_nose_to_tail | LSODA | 912 | 1.042 | 23.2 | 45x | 0.056 | 0.90 |
| elliptical_nose_to_tail | RK45 | 500 | 1.639 | 23.4 | 70x | 0.056 | 0.92 |
| elliptical_nose_to_tail | DOP853 | 183 | 1.365 | 21.4 | 64x | 0.054 | 0.96 |
| elliptical_nose_to_tail | RK23 | 2347 | 3.714 | 43.3 | 86x | 0.053 | 0.90 |
| freeform_bluff_triggers | LSODA | 1054 | 2.527 | 43.1 | 59x | 0.055 | 1.25 |
| freeform_bluff_triggers | RK45 | 469 | 2.954 | 40.5 | 73x | 0.061 | 1.10 |
| freeform_bluff_triggers | DOP853 | 210 | 2.821 | 41.9 | 67x | 0.056 | 1.17 |
| freeform_bluff_triggers | RK23 | 147 | 0.137 | 2.1 | 64x | 0.057 | 1.26 |

- **Total for all 32 flights: RocketPy 57.4 s, Rust 0.97 s (59×).** Per flight 40–93×,
  median 64×. Typical Calisto flight: about 1.3–2.5 s in RocketPy, 25–45 ms in Rust.
- Setup is about 40–180× faster (RocketPy 55–190 ms, Rust about 1–1.4 ms, including the
  SolidMotor grain ODE and the bluffness fsolve).
- On top of that, RocketPy pays a one-time `import rocketpy` cost of about 2–2.7 s per process.
  The Rust binary starts in about a millisecond.
- The speed-up is largest for short flights (`terminate_on_apogee`, about 85–90×). It is
  smallest for LSODA flights (about 40–60×) and for `conical_bluff_pressure_nodes`, whose
  `time_overshoot = False` setting makes both implementations step to every 20 Hz trigger
  node (3 300–11 500 steps).
- Laptop numbers with turbo boost. Expect ±10–20 % run-to-run variation (the 24 older flights
  ran 10–30 % faster in Python this time than in the previous benchmark). The ratios are
  more stable than the absolute times.

Rerun: `cargo build --release && .venv/bin/python verify/benchmark.py --markdown`.
