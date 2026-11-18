# Verification of rocketpy_rs against RocketPy 1.13.0

**Result:** for all 6 scenarios × 4 ODE solvers (24 flights), the Rust port reproduces
RocketPy **bit for bit**: the same integration steps, every state component at every step,
all sampled component functions and all derived flight outputs, with 0 difference. This
holds when RocketPy runs with OpenBLAS's no-FMA kernel. With the machine's default kernel,
the remaining differences equal RocketPy's own variation between BLAS kernels.
The Rust port is 39–105× faster per flight (median 70×).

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
   (5 interpolations × 3 extrapolations: values, derivatives, integrals) and SciPy's
   LSODA on the stiff Robertson problem.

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

All use drogue (apogee trigger) + main (height trigger) parachutes with lag, rail buttons
and the Cesaroni M1670 thrust curve with power-off/on drag curves.

## Results

"max rel. diff" is the largest relative difference over all component samples and flight
outputs. "identical steps" counts solution rows that match RocketPy within 1e-9 relative.
For no-FMA, every value is in fact exactly equal.

| scenario | solver | steps | identical steps (no-FMA) | max rel. diff (no-FMA) | max rel. diff (default BLAS) | Δ apogee (default BLAS) |
|---|---|---|---|---|---|---|
| calisto_generic_isa | LSODA | 967 | 967 of 967 | 0 (bit-identical) | 2.4e-05 | 1.47 cm |
| calisto_generic_isa | RK45 | 552 | 552 of 552 | 0 (bit-identical) | 5.3e-07 | 0.0822 cm |
| calisto_generic_isa | DOP853 | 210 | 210 of 210 | 0 (bit-identical) | 5.8e-04 | 39.8 cm |
| calisto_generic_isa | RK23 | 142 | 142 of 142 | 0 (bit-identical) | 1.1e-07 | 0.00068 cm |
| calisto_generic_max_dt | LSODA | 2052 | 2052 of 2052 | 0 (bit-identical) | 1.0e-05 | 1.4 cm |
| calisto_generic_max_dt | RK45 | 1506 | 1506 of 1506 | 0 (bit-identical) | 9.7e-06 | 1.37 cm |
| calisto_generic_max_dt | DOP853 | 1263 | 1263 of 1263 | 0 (bit-identical) | 1.3e-04 | 4.03 cm |
| calisto_generic_max_dt | RK23 | 161 | 161 of 161 | 0 (bit-identical) | 3.5e-08 | 0.000343 cm |
| calisto_generic_wind | LSODA | 1111 | 1111 of 1111 | 0 (bit-identical) | 6.8e-07 | 0.000622 cm |
| calisto_generic_wind | RK45 | 559 | 559 of 559 | 0 (bit-identical) | 9.7e-06 | 1.37 cm |
| calisto_generic_wind | DOP853 | 216 | 216 of 216 | 0 (bit-identical) | 3.1e-05 | 3.04 cm |
| calisto_generic_wind | RK23 | 142 | 142 of 142 | 0 (bit-identical) | 3.5e-08 | 0.000343 cm |
| calisto_solid | LSODA | 1023 | 1023 of 1023 | 0 (bit-identical) | 2.8e-04 | 0.0615 cm |
| calisto_solid | RK45 | 555 | 555 of 555 | 0 (bit-identical) | 2.5e-09 | 4.83e-08 cm |
| calisto_solid | DOP853 | 216 | 216 of 216 | 0 (bit-identical) | 2.7e-08 | 0.00051 cm |
| calisto_solid | RK23 | 139 | 139 of 139 | 0 (bit-identical) | 2.9e-12 | 2.27e-11 cm |
| calisto_solid_apogee | LSODA | 863 | 863 of 863 | 0 (bit-identical) | 1.8e-06 | 0.0615 cm |
| calisto_solid_apogee | RK45 | 387 | 387 of 387 | 0 (bit-identical) | 1.2e-13 | 4.83e-08 cm |
| calisto_solid_apogee | DOP853 | 128 | 128 of 128 | 0 (bit-identical) | 1.1e-09 | 0.00051 cm |
| calisto_solid_apogee | RK23 | 117 | 117 of 117 | 0 (bit-identical) | 7.6e-14 | 2.27e-11 cm |
| elliptical_nose_to_tail | LSODA | 912 | 912 of 912 | 0 (bit-identical) | 2.4e-06 | 0.232 cm |
| elliptical_nose_to_tail | RK45 | 500 | 500 of 500 | 0 (bit-identical) | 8.1e-07 | 0.0888 cm |
| elliptical_nose_to_tail | DOP853 | 183 | 183 of 183 | 0 (bit-identical) | 1.5e-06 | 0.127 cm |
| elliptical_nose_to_tail | RK23 | 2347 | 2347 of 2347 | 0 (bit-identical) | 5.2e-08 | 0.0059 cm |

### Why the default-BLAS reference differs, and why that is RocketPy's limit

RocketPy's results depend on which OpenBLAS kernel runs. Comparing RocketPy with itself
(`reference/native` vs `reference/nofma`) gives **exactly the numbers in the last two
columns above**, because the Rust port equals the no-FMA run bit for bit. The spread
reaches 5.8e-4 relative (max dynamic pressure) and 40 cm of apogee (1.3e-4) for
`calisto_generic_isa` with DOP853.

The main amplifier is `Flight.u_dot_generalized`, which takes the second derivative of the
CoM position with a finite difference (`differentiate(t, order=2)`, dx = 1e-6). This
multiplies 1-ulp rounding differences by about 1e12 (see `KNOWN_ROCKETPY_BUGS.md` #2).
FMA vs non-FMA `ddot`/`dgemv` in `np.linalg.norm`, `np.dot` and LAPACK produce exactly
such 1-ulp differences. They then change step-size decisions, so the default-kernel runs
take different step sequences (e.g. 1254 vs 1023 LSODA steps for `calisto_solid`).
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
- SciPy's RK23/RK45/DOP853 and the C translation of LSODA (`scipy/integrate/src/lsoda.c`)
  are ported statement by statement, including step-size control and dense output.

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
| calisto_generic_isa | LSODA | 967 | 1.882 | 47.7 | 39x | 0.103 | 1.70 |
| calisto_generic_isa | RK45 | 552 | 2.707 | 38.5 | 70x | 0.084 | 1.23 |
| calisto_generic_isa | DOP853 | 210 | 2.046 | 31.6 | 65x | 0.214 | 1.19 |
| calisto_generic_isa | RK23 | 142 | 0.179 | 1.9 | 93x | 0.075 | 1.11 |
| calisto_generic_max_dt | LSODA | 2052 | 2.032 | 40.9 | 50x | 0.069 | 1.46 |
| calisto_generic_max_dt | RK45 | 1506 | 3.428 | 45.8 | 75x | 0.093 | 1.37 |
| calisto_generic_max_dt | DOP853 | 1263 | 3.701 | 44.9 | 82x | 0.087 | 1.23 |
| calisto_generic_max_dt | RK23 | 161 | 0.165 | 2.0 | 82x | 0.062 | 1.15 |
| calisto_generic_wind | LSODA | 1111 | 1.536 | 33.4 | 46x | 0.063 | 1.38 |
| calisto_generic_wind | RK45 | 559 | 2.210 | 33.9 | 65x | 0.062 | 1.25 |
| calisto_generic_wind | DOP853 | 216 | 1.968 | 30.7 | 64x | 0.061 | 1.09 |
| calisto_generic_wind | RK23 | 142 | 0.155 | 2.2 | 70x | 0.061 | 1.14 |
| calisto_solid | LSODA | 1023 | 1.456 | 32.7 | 45x | 0.078 | 1.33 |
| calisto_solid | RK45 | 555 | 2.140 | 52.3 | 41x | 0.074 | 1.80 |
| calisto_solid | DOP853 | 216 | 1.913 | 28.7 | 67x | 0.085 | 1.21 |
| calisto_solid | RK23 | 139 | 0.122 | 1.3 | 94x | 0.075 | 1.12 |
| calisto_solid_apogee | LSODA | 863 | 0.950 | 12.4 | 77x | 0.076 | 1.65 |
| calisto_solid_apogee | RK45 | 387 | 1.352 | 12.9 | 105x | 0.074 | 1.30 |
| calisto_solid_apogee | DOP853 | 128 | 1.210 | 12.1 | 100x | 0.073 | 1.15 |
| calisto_solid_apogee | RK23 | 117 | 0.130 | 1.2 | 105x | 0.083 | 1.42 |
| elliptical_nose_to_tail | LSODA | 912 | 1.308 | 26.4 | 50x | 0.066 | 1.14 |
| elliptical_nose_to_tail | RK45 | 500 | 1.883 | 25.1 | 75x | 0.060 | 0.96 |
| elliptical_nose_to_tail | DOP853 | 183 | 1.649 | 24.2 | 68x | 0.064 | 1.25 |
| elliptical_nose_to_tail | RK23 | 2347 | 4.253 | 49.6 | 86x | 0.061 | 1.25 |


- **Total for all 24 flights: RocketPy 40.4 s, Rust 0.63 s (64×).** Per flight 39–105×,
  median 70×. Typical Calisto flight: about 2 s in RocketPy, about 30 ms in Rust.
- Setup is about 35–180× faster (RocketPy 60–210 ms, Rust 1–2 ms).
- On top of that, RocketPy pays a one-time `import rocketpy` cost of about 2.7 s per process.
  The Rust binary starts in about a millisecond.
- The speed-up is largest for short flights (`terminate_on_apogee`, about 100×) and smallest
  for LSODA (about 40–50×), where SciPy's LSODA runs as compiled C and Python overhead is a smaller share.
- Laptop numbers with turbo boost. Expect ±10–20 % run-to-run variation. The ratios are
  more stable than the absolute times.

Rerun: `cargo build --release && .venv/bin/python verify/benchmark.py --markdown`.
