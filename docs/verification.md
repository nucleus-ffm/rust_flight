# Verification of Rust flight against RocketPy 1.13.0

**Result:** for all 16 scenarios × 4 ODE solvers (64 flights), the Rust port reproduces
RocketPy **bit for bit**: the same integration steps, every state component at every step,
all sampled component functions and all derived flight outputs, with 0 difference. This
includes air brakes driven by discrete and continuous controllers (the controller call
times and observed values are compared too) and generic/linear generic aerodynamic
surfaces. The same
holds for five real-world competition scripts (one solid, four hybrid motors) converted
with `tools/rocketpy_to_toml.py`, and for randomly sampled Monte Carlo runs. All this when
RocketPy runs with OpenBLAS's no-FMA kernel; with the machine's default kernel, the
remaining differences equal RocketPy's own variation between BLAS kernels.
The Rust port is 75–215× faster per flight (median 145×); Monte Carlo is about 350× faster.

Software: RocketPy 1.13.0, NumPy/SciPy 1.18.1 with scipy-openblas 0.3.34, Python 3.14.10,
Rust 2024 edition (release build). Hardware: Intel Core i7-10510U (laptop, 4 cores / 8 threads), Fedora Linux.

## Method

1. **Shared scenarios.** `scenarios/*.json` describe environment, motor, rocket and flight.
   `verify/run_rocketpy.py` builds each with real RocketPy; `src/bin/rust_flight.rs` builds
   the same scenario with the Rust port. Both write the same JSON fields.
2. **Component checks.** Before any flight is compared, these are sampled on dense grids
   and compared: atmosphere (pressure, temperature, density, speed of sound, viscosity,
   wind), gravity, thrust, motor/rocket mass, CoM and inertia, drag curves, static margin,
   CP position, each aerodynamic surface's lift/roll coefficients (generic surfaces: their
   six coefficient functions) and the air-brake drag curves.
3. **Flight checks.** The complete solution array (time + 13 states at every accepted
   step), number of steps and the derived outputs: rail exit time/velocity, apogee
   (time, x, y), impact point/velocity, final time, parachute event times, max speed,
   Mach, acceleration, dynamic pressure, stability margins, max angle of attack. With
   controllers, every controller call (time, deployment level) is compared as well.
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

6. **Tank and motor internals** (`tests/tanks.rs`, data from
   `verify/make_tank_golden.py`): all four tank types on cylindrical (with and without
   spherical caps) and spherical geometries, 18 Functions each (masses, volumes, heights,
   centres of mass, inertias, geometry) compared as complete arrays including their
   interpolation and extrapolation settings, plus a liquid and a hybrid motor (propellant
   mass, mass flow, CoM, inertias, grain burn-out).
7. **Real-world scripts and Monte Carlo samples:** see the sections below.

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
| `hybrid_airfoil` | HybridMotor (spline thrust curve, one grain) with an N₂O tank (mass-flow-rate based, irregular ramped outflow) and a pressurant tank with spherical caps; `nose_to_tail` rocket; trapezoidal fins with an airfoil lift curve (CSV, degrees); parabrakes at apogee + main |
| `liquid_three_tanks` | LiquidMotor with a mass-based spherical fuel tank, a level-based LOX tank with caps and a mass-flow-rate based pressurant tank; elliptical fins with an airfoil lift curve (points, radians); constant temperature custom atmosphere |
| `calisto_airbrakes_sampled` | AirBrakes with a linear deployment/Mach drag curve, discrete altitude controller at 50 Hz, initial observed variables |
| `calisto_airbrakes_continuous` | AirBrakes with `override_rocket_drag = True`, continuous velocity controller (`sampling_rate = None`) |
| `calisto_airbrakes_two` | two AirBrakes systems with two discrete controllers at the same rate (merged controller/parachute time nodes, controller order) |
| `calisto_airbrakes_nodes` | as `calisto_airbrakes_sampled` with `time_overshoot = False` (controllers checked at regular time nodes) |
| `calisto_airbrakes_solid_propulsion` | air brakes in the legacy `solid_propulsion` equations of motion |
| `generic_surfaces` | `GenericSurface` and `LinearGenericSurface` (forcing and damping derivatives), skipped in the Barrowman CP |

All use a drogue + main parachute pair with lag (apogee/height triggers unless noted) and
rail buttons. Every scenario except `hybrid_airfoil` and `liquid_three_tanks` uses the
Cesaroni M1670 thrust curve; those two use synthetic thrust/airfoil data from `data/`.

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
| hybrid_airfoil | LSODA | 571 | 571 of 571 | 0 (bit-identical) | 3.0e-06 | 0.224 cm |
| hybrid_airfoil | RK45 | 188 | 188 of 188 | 0 (bit-identical) | 3.2e-07 | 0.0268 cm |
| hybrid_airfoil | DOP853 | 116 | 116 of 116 | 0 (bit-identical) | 1.2e-04 | 3.03 cm |
| hybrid_airfoil | RK23 | 355 | 355 of 355 | 0 (bit-identical) | 3.6e-06 | 0.333 cm |
| liquid_three_tanks | LSODA | 524 | 524 of 524 | 0 (bit-identical) | 8.1e-07 | 0.00783 cm |
| liquid_three_tanks | RK45 | 163 | 163 of 163 | 0 (bit-identical) | 4.4e-12 | 1.6e-07 cm |
| liquid_three_tanks | DOP853 | 80 | 80 of 80 | 0 (bit-identical) | 1.3e-07 | 0.0177 cm |
| liquid_three_tanks | RK23 | 221 | 221 of 221 | 0 (bit-identical) | 8.3e-12 | 1.4e-07 cm |

### Air brakes, controllers and generic surfaces

All six scenarios × four solvers (24 flights) are bit-identical to the no-FMA reference,
including the trajectory, the post-processed accelerations and the controller call
schedules. Steps per solver:

| scenario | LSODA | RK45 | DOP853 | RK23 |
|---|---|---|---|---|
| `calisto_airbrakes_sampled` | 813 | 456 | 179 | 142 |
| `calisto_airbrakes_continuous` | 988 | 580 | 222 | 141 |
| `calisto_airbrakes_two` | 820 | 474 | 186 | 142 |
| `calisto_airbrakes_nodes` | 12882 | 3922 | 3814 | 5252 |
| `calisto_airbrakes_solid_propulsion` | 375 | 202 | 157 | 102 |
| `generic_surfaces` | 870 | 515 | 199 | 142 |

`calisto_airbrakes_nodes` forces a time node every 0.1 s (controller) / 0.05 s (parachutes)
with `time_overshoot = False`, so the solver has to stop at every node (hence the larger
count). The RK23 runs of the air-brake scenarios also reproduce RocketPy's known
parachutes-on-rail behaviour (`known-rocketpy-bugs.md` #14), down to the 116 m apogee.

### Why the default-BLAS reference differs, and why that is RocketPy's limit

RocketPy's results depend on which OpenBLAS kernel runs. Comparing RocketPy with itself
(`reference/native` vs `reference/nofma`) gives **exactly the numbers in the last two
columns above**, because the Rust port equals the no-FMA run bit for bit. The spread
reaches 9.3e-4 relative (max dynamic pressure, `freeform_bluff_triggers` with DOP853) and
40 cm of apogee (1.3e-4, `calisto_generic_isa` with DOP853).

The main amplifier is `Flight.u_dot_generalized`, which takes the second derivative of the
CoM position with a finite difference (`differentiate(t, order=2)`, dx = 1e-6). This
multiplies 1-ulp rounding differences by about 1e12 (see `known-rocketpy-bugs.md` #2).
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
- `np.sum` is NumPy's pairwise sum over the whole array; the RK dense output
  `h * np.dot(Q, p)` is OpenBLAS `dgemv_t` too (its last row uses the 4x1 kernel's
  pairwise lane sums).
- Tanks: in every Function operation the left operand decides the interpolation of the
  result, and RocketPy's `funcify_method` resets (extrapolation `'zero'`, interpolation
  `'linear'`, ...) are applied exactly where RocketPy applies them; the in-place `y_array`
  edits for nearly empty tanks are reproduced.
- Hybrid motors: `add_tank` re-solves the grain ODE with `total - liquid` mass flow, and
  `propellant_initial_mass` is cached while the first tank is added (known-rocketpy-bugs.md
  #13); the converter records how many tanks were attached at that moment.
- Performance shortcuts never change a bit: e.g. `x**2`, `x**3`, `x**0.5` and small integer
  powers use a certified fast path that returns the exact libm `pow` result (checked against
  libm on 10^8 inputs), and parachute nodes evaluate only the dense-output rows they need
  (OpenBLAS computes each `dgemv_t` row independently).

Python models of the OpenBLAS kernels, checked against the real library, are in
`verify/blas_models/`.

## Real-world scripts

Five RocketPy scripts of the TU Darmstadt space technology team
([tudsat-rocket/sim_scripts](https://github.com/tudsat-rocket/sim_scripts), EuRoC 2024–2026;
not included here, the repository has no license) were converted with
`tools/rocketpy_to_toml.py` and flown by the Rust port. The reference is the script's own
RocketPy `Flight` (LSODA, `OPENBLAS_CORETYPE=Prescott`). Reproduce with
`OPENBLAS_CORETYPE=Prescott .venv/bin/python verify/run_real_world.py PATH/TO/sim_scripts`.

| script | motor | identical steps | result | apogee AGL |
|---|---|---|---|---|
| FrodoM/rocketpy-sim.py | SolidMotor (Cesaroni M1545), custom atmosphere | 568 of 568 | bit-identical | 3036.4 m |
| Zephyr/rocketpy/initial_sim.py | HybridMotor, 2 tanks, thrust given as a Python function | 525 of 525 | bit-identical | 3038.9 m |
| Zephyr/rocketpy/Team21_RocketPy_v2.py | HybridMotor, 2 tanks, thrust given as a Python function | 465 of 465 | bit-identical | 3012.9 m |
| Hyacinth/rocketpy/preliminary_sim.py | HybridMotor, oxidizer outflow as a Python lambda, NACA airfoil fins | 482 of 482 | bit-identical | 3278.2 m |
| Hyacinth/rocketpy/final_sim.py | HybridMotor (spline thrust CSV), lambda outflow, NACA airfoil fins | 494 of 494 | bit-identical | 2974.0 m |

The Hyacinth scripts need one change to run with RocketPy 1.13 at all: their drag curves
are `pathlib.Path` objects, which RocketPy rejects (known-rocketpy-bugs.md #15); the runner
wraps them in `str()`. All four hybrid scripts are affected by RocketPy bug #13 (the
pressurant mass is missing from the initial propellant mass): with
`corrections = "all"` their apogees change by +6 m to +31 m.

## Monte Carlo

`montecarlo` samples each run's inputs with its own seeded generator and flies the sampled
scenario with the deterministic, RocketPy-exact simulation. Checks:

- **Exactness per run:** 11 runs of `examples/montecarlo_calisto.toml` (21 varied inputs,
  incl. scaled drag curves and wind profiles) were exported with `--dump` and flown by
  RocketPy: every one bit-identical (all components, 1195–1440 LSODA steps each), and equal
  to the values in the Monte Carlo CSV. This check found a summation-order bug in the grain
  inertia (`np.sum` of the grain offsets) that the fixed scenarios could not reveal, because
  their offsets are exact binary fractions.
- **Determinism:** results do not depend on the number of threads (`tests/montecarlo.rs`).
- **Statistics:** RocketPy's own `MonteCarlo` with the same dispersions (Stochastic*
  classes) gives the same apogee spread within sampling error (see the table below).

Run time, Calisto with 21 dispersed inputs (`verify/bench_montecarlo.py`; RocketPy's
`MonteCarlo` includes its result export, which is part of what a user waits for):

| implementation | threads / workers | runs | wall time | per run | apogee mean | apogee std |
|---|---|---|---|---|---|---|
| RocketPy `MonteCarlo` | 1 | 40 | 239.2 s | 5979 ms | 4620.2 m | 99.3 m |
| RocketPy `MonteCarlo` (`parallel=True`) | 8 | 40 | 70.3 s | 1757 ms | 4601.6 m | 103.8 m |
| rust_flight `montecarlo` | 1 | 1000 | 20.9 s | 20.9 ms | 4615.8 m | 104.5 m |
| rust_flight `montecarlo` | 8 | 1000 | 5.0 s | 5.0 ms | 4615.8 m | 104.5 m |

About 290× faster single-threaded and 350× faster in parallel; 1000 flights take 5 s.

## Corrections

`verify/corrections_effect.py` flies every scenario with each correction alone and with all
corrections. Most fixes move the results by millimetres to centimetres; the ones that
matter are #13 (hybrid initial mass: +2 m on `hybrid_airfoil`, +6 to +31 m on the
real-world hybrids) and #14 (parachutes on the rail: a 66 m "flight" becomes a 3100 m
flight). With corrections off, all results stay bit-identical to RocketPy.

Scenario results (LSODA unless the scenario sets a solver; only flags that change something are listed):

| scenario | correction | effect |
|---|---|---|
| calisto_generic_isa | **all** | Δapogee -0.0394 m, Δt_apogee -0.000135 s, Δrail_v +2.77e-10 m/s, Δimpact 0.000833 m |
| | `smooth_r_cm_ddot` | Δapogee -0.0392 m, Δt_apogee -0.000132 s, Δrail_v -3.55e-15 m/s, Δimpact 0.000757 m |
| | `rail_exit_offset` | Δapogee -0.0212 m, Δt_apogee -6.07e-05 s, Δrail_v +2.76e-10 m/s, Δimpact 0.00169 m |
| | `isa_site_radius` | Δapogee -0.0263 m, Δt_apogee -8.49e-05 s, Δrail_v +3.45e-13 m/s, Δimpact 0.000567 m |
| | `apogee_root` | Δapogee +5.48e-10 m, Δt_apogee -1.07e-05 s, Δrail_v +0 m/s, Δimpact 0 m |
| calisto_generic_max_dt | **all** | Δapogee -0.022 m, Δt_apogee -8.79e-05 s, Δrail_v +5.7e-10 m/s, Δimpact 0.0459 m |
| | `smooth_r_cm_ddot` | Δapogee -0.0212 m, Δt_apogee -7.46e-05 s, Δrail_v +0 m/s, Δimpact 0.0439 m |
| | `rail_exit_offset` | Δapogee +0.0076 m, Δt_apogee +2.78e-05 s, Δrail_v +1.06e-09 m/s, Δimpact 0.00529 m |
| | `isa_site_radius` | Δapogee -0.00373 m, Δt_apogee -9.71e-06 s, Δrail_v -4.94e-10 m/s, Δimpact 0.0194 m |
| | `apogee_root` | Δapogee +4.84e-10 m, Δt_apogee -1e-05 s, Δrail_v +0 m/s, Δimpact 0 m |
| calisto_generic_wind | **all** | Δapogee +0.00665 m, Δt_apogee +9.31e-06 s, Δrail_v +7.05e-10 m/s, Δimpact 0.0109 m |
| | `smooth_r_cm_ddot` | Δapogee +0.00665 m, Δt_apogee +1.6e-05 s, Δrail_v +3.55e-15 m/s, Δimpact 0.0122 m |
| | `rail_exit_offset` | Δapogee +0.0258 m, Δt_apogee +6.89e-05 s, Δrail_v +1.53e-09 m/s, Δimpact 0.058 m |
| | `isa_site_radius` | Δapogee -0.000164 m, Δt_apogee -3.73e-06 s, Δrail_v -8.25e-10 m/s, Δimpact 0.000397 m |
| | `apogee_root` | Δapogee +5.89e-10 m, Δt_apogee -1.11e-05 s, Δrail_v +0 m/s, Δimpact 0 m |
| calisto_solid_apogee | **all** | Δapogee -0.00339 m, Δt_apogee -2.75e-05 s, Δrail_v +1.5e-10 m/s, Δimpact 0 m |
| | `rail_exit_offset` | Δapogee -0.00336 m, Δt_apogee -1.24e-05 s, Δrail_v +1.93e-11 m/s, Δimpact 0 m |
| | `isa_site_radius` | Δapogee -0.00714 m, Δt_apogee -2.76e-05 s, Δrail_v +1.3e-10 m/s, Δimpact 0 m |
| | `apogee_root` | Δapogee +1.04e-09 m, Δt_apogee -1.47e-05 s, Δrail_v +0 m/s, Δimpact 0 m |
| calisto_solid | **all** | Δapogee -0.00339 m, Δt_apogee -2.75e-05 s, Δrail_v +1.5e-10 m/s, Δimpact 0.000676 m |
| | `rail_exit_offset` | Δapogee -0.00336 m, Δt_apogee -1.24e-05 s, Δrail_v +1.93e-11 m/s, Δimpact 0.000498 m |
| | `isa_site_radius` | Δapogee -0.00714 m, Δt_apogee -2.76e-05 s, Δrail_v +1.3e-10 m/s, Δimpact 0.00247 m |
| | `apogee_root` | Δapogee +1.04e-09 m, Δt_apogee -1.47e-05 s, Δrail_v +0 m/s, Δimpact 0 m |
| conical_bluff_pressure_nodes | **all** | Δapogee +0.0143 m, Δt_apogee +5.26e-05 s, Δrail_v +1.3e-10 m/s, Δimpact 0.00272 m |
| | `rail_exit_offset` | Δapogee +0.0227 m, Δt_apogee +8.6e-05 s, Δrail_v +1.59e-12 m/s, Δimpact 0.00341 m |
| | `isa_site_radius` | Δapogee -0.0156 m, Δt_apogee -5.06e-05 s, Δrail_v +1.29e-10 m/s, Δimpact 0.000848 m |
| | `apogee_root` | Δapogee +9.09e-13 m, Δt_apogee -2.26e-07 s, Δrail_v +0 m/s, Δimpact 0 m |
| elliptical_nose_to_tail | **all** | Δapogee +0.0753 m, Δt_apogee +0.000345 s, Δrail_v +1.05e-10 m/s, Δimpact 0.0664 m, events [(21.19, 'Drogue'), (136.77, 'Main')] -> [(21.19, 'Drogue'), (136.78, 'Main')] |
| | `smooth_r_cm_ddot` | Δapogee +0.0677 m, Δt_apogee +0.000313 s, Δrail_v +0 m/s, Δimpact 0.0273 m, events [(21.19, 'Drogue'), (136.77, 'Main')] -> [(21.19, 'Drogue'), (136.78, 'Main')] |
| | `rail_exit_offset` | Δapogee +0.068 m, Δt_apogee +0.000314 s, Δrail_v +1.05e-10 m/s, Δimpact 0.027 m, events [(21.19, 'Drogue'), (136.77, 'Main')] -> [(21.19, 'Drogue'), (136.78, 'Main')] |
| | `cm_eccentricity_cp` | Δapogee +0.101 m, Δt_apogee +0.000464 s, Δrail_v +0 m/s, Δimpact 0.0617 m, events [(21.19, 'Drogue'), (136.77, 'Main')] -> [(21.19, 'Drogue'), (136.78, 'Main')] |
| | `apogee_root` | Δapogee +9.09e-13 m, Δt_apogee -3.14e-07 s, Δrail_v +0 m/s, Δimpact 0 m |
| freeform_bluff_triggers | **all** | Δapogee -0.0025 m, Δt_apogee -2.63e-05 s, Δrail_v +7.05e-10 m/s, Δimpact 0.00183 m |
| | `smooth_r_cm_ddot` | Δapogee -0.00224 m, Δt_apogee -3.43e-06 s, Δrail_v +3.55e-15 m/s, Δimpact 0.00475 m |
| | `rail_exit_offset` | Δapogee -0.00202 m, Δt_apogee -2.2e-06 s, Δrail_v +1.53e-09 m/s, Δimpact 0.00417 m |
| | `isa_site_radius` | Δapogee -0.00306 m, Δt_apogee +2.75e-07 s, Δrail_v -8.25e-10 m/s, Δimpact 0.0045 m |
| | `apogee_root` | Δapogee +1.43e-09 m, Δt_apogee -1.68e-05 s, Δrail_v +0 m/s, Δimpact 0 m |
| hybrid_airfoil | **all** | Δapogee +2.29 m, Δt_apogee +0.00649 s, Δrail_v +0.0155 m/s, Δimpact 1.02 m, events [(26.76, 'parabrakes'), (103.83, 'main')] -> [(26.76, 'parabrakes'), (103.89, 'main')] |
| | `smooth_r_cm_ddot` | Δapogee -0.00968 m, Δt_apogee -3.23e-05 s, Δrail_v -7.11e-15 m/s, Δimpact 0.0194 m |
| | `rail_exit_offset` | Δapogee +0.0182 m, Δt_apogee +8.01e-05 s, Δrail_v +1.42e-10 m/s, Δimpact 0.0197 m |
| | `isa_site_radius` | Δapogee -0.011 m, Δt_apogee -6.1e-05 s, Δrail_v +1.71e-10 m/s, Δimpact 0.0504 m |
| | `apogee_root` | Δapogee +2.63e-09 m, Δt_apogee -2.18e-05 s, Δrail_v +0 m/s, Δimpact 0 m |
| | `tank_initial_mass` | Δapogee +2.35 m, Δt_apogee +0.00676 s, Δrail_v +0.0155 m/s, Δimpact 0.888 m, events [(26.76, 'parabrakes'), (103.83, 'main')] -> [(26.76, 'parabrakes'), (103.9, 'main')] |
| liquid_three_tanks | **all** | Δapogee +0.000169 m, Δt_apogee +8.41e-06 s, Δrail_v +3.76e-11 m/s, Δimpact 0.000172 m |
| | `rail_exit_offset` | Δapogee +0.000344 m, Δt_apogee +9.36e-06 s, Δrail_v +6.79e-11 m/s, Δimpact 0.000141 m |
| | `isa_site_radius` | Δapogee +0.000426 m, Δt_apogee +9.94e-06 s, Δrail_v -3.03e-11 m/s, Δimpact 4.69e-05 m |
| | `apogee_root` | Δapogee +6.82e-11 m, Δt_apogee +2.97e-06 s, Δrail_v +0 m/s, Δimpact 0 m |

## Performance

`verify/benchmark.py` times both implementations in one process each, median of 5 runs.
**Flight** is the `Flight(...)` construction: the complete integration from rail to
impact (or apogee) including all event handling. **Setup** is building Environment,
Motor (including the SolidMotor grain-burn ODE) and Rocket. RocketPy runs with the default
OpenBLAS kernel, as users run it. The Rust port is single-threaded.

| scenario | solver | steps | RocketPy flight [s] | Rust flight [ms] | speed-up | RocketPy setup [s] | Rust setup [ms] |
|---|---|---|---|---|---|---|---|
| calisto_generic_isa | LSODA | 967 | 1.302 | 10.7 | 121x | 0.080 | 1.27 |
| calisto_generic_isa | RK45 | 552 | 1.983 | 10.6 | 187x | 0.068 | 1.38 |
| calisto_generic_isa | DOP853 | 210 | 1.727 | 9.0 | 193x | 0.186 | 0.89 |
| calisto_generic_isa | RK23 | 142 | 0.148 | 1.0 | 143x | 0.061 | 0.80 |
| calisto_generic_max_dt | LSODA | 2052 | 1.499 | 14.0 | 107x | 0.055 | 0.95 |
| calisto_generic_max_dt | RK45 | 1506 | 2.367 | 14.9 | 159x | 0.064 | 1.03 |
| calisto_generic_max_dt | DOP853 | 1263 | 2.651 | 18.2 | 146x | 0.073 | 4.75 |
| calisto_generic_max_dt | RK23 | 161 | 0.156 | 1.7 | 93x | 0.067 | 1.19 |
| calisto_generic_wind | LSODA | 1111 | 1.409 | 11.6 | 121x | 0.054 | 0.83 |
| calisto_generic_wind | RK45 | 559 | 2.063 | 11.5 | 179x | 0.055 | 0.87 |
| calisto_generic_wind | DOP853 | 216 | 1.795 | 9.9 | 181x | 0.056 | 0.85 |
| calisto_generic_wind | RK23 | 142 | 0.149 | 1.0 | 143x | 0.063 | 1.01 |
| calisto_solid | LSODA | 1023 | 1.516 | 20.2 | 75x | 0.076 | 1.19 |
| calisto_solid | RK45 | 555 | 1.947 | 9.1 | 215x | 0.148 | 4.75 |
| calisto_solid | DOP853 | 216 | 1.698 | 8.3 | 205x | 0.070 | 1.16 |
| calisto_solid | RK23 | 139 | 0.123 | 0.7 | 180x | 0.074 | 1.16 |
| calisto_solid_apogee | LSODA | 863 | 0.912 | 5.8 | 157x | 0.080 | 1.16 |
| calisto_solid_apogee | RK45 | 387 | 1.162 | 6.2 | 188x | 0.072 | 1.16 |
| calisto_solid_apogee | DOP853 | 128 | 0.982 | 5.0 | 196x | 0.078 | 1.27 |
| calisto_solid_apogee | RK23 | 117 | 0.131 | 1.1 | 122x | 0.068 | 1.86 |
| conical_bluff_pressure_nodes | LSODA | 11493 | 5.313 | 36.5 | 145x | 0.077 | 1.34 |
| conical_bluff_pressure_nodes | RK45 | 3471 | 2.790 | 18.5 | 151x | 0.074 | 1.16 |
| conical_bluff_pressure_nodes | DOP853 | 3291 | 3.950 | 31.2 | 127x | 0.065 | 1.22 |
| conical_bluff_pressure_nodes | RK23 | 5371 | 3.708 | 25.7 | 144x | 0.065 | 1.34 |
| elliptical_nose_to_tail | LSODA | 912 | 1.049 | 9.3 | 113x | 0.055 | 0.66 |
| elliptical_nose_to_tail | RK45 | 500 | 1.622 | 9.1 | 178x | 0.054 | 0.65 |
| elliptical_nose_to_tail | DOP853 | 183 | 1.329 | 7.3 | 182x | 0.064 | 0.75 |
| elliptical_nose_to_tail | RK23 | 2347 | 3.679 | 22.3 | 165x | 0.054 | 0.68 |
| freeform_bluff_triggers | LSODA | 1054 | 2.550 | 24.0 | 106x | 0.056 | 0.96 |
| freeform_bluff_triggers | RK45 | 469 | 2.951 | 21.1 | 140x | 0.057 | 0.88 |
| freeform_bluff_triggers | DOP853 | 210 | 2.835 | 20.2 | 141x | 0.056 | 1.03 |
| freeform_bluff_triggers | RK23 | 147 | 0.138 | 1.2 | 117x | 0.056 | 0.87 |
| hybrid_airfoil | LSODA | 571 | 1.038 | 10.8 | 96x | 0.164 | 3.13 |
| hybrid_airfoil | RK45 | 188 | 1.069 | 8.3 | 129x | 0.158 | 2.91 |
| hybrid_airfoil | DOP853 | 116 | 1.373 | 11.2 | 123x | 0.162 | 2.99 |
| hybrid_airfoil | RK23 | 355 | 1.106 | 8.4 | 132x | 0.164 | 2.96 |
| liquid_three_tanks | LSODA | 524 | 0.562 | 4.9 | 115x | 0.088 | 2.29 |
| liquid_three_tanks | RK45 | 163 | 0.708 | 3.5 | 200x | 0.245 | 2.33 |
| liquid_three_tanks | DOP853 | 80 | 0.448 | 2.4 | 187x | 0.095 | 2.44 |
| liquid_three_tanks | RK23 | 221 | 0.332 | 1.6 | 203x | 0.087 | 2.26 |

- **Total for all 40 flights: RocketPy 64.3 s, Rust 0.45 s (143×).** Per flight 75–215×,
  median 145×. Typical Calisto flight: 1.3–2.5 s in RocketPy, 6–20 ms in Rust.
- Profiling (`cargo run --release --example profile_flight`, pprof) and bit-exact
  optimisations took a Calisto LSODA flight from 33.4 ms to 10.7 ms: time-node merging
  without per-node string formatting, a certified fast path for `pow` (exact libm results),
  evaluating only the dense-output rows parachute triggers need, an interval hint for
  spline lookups and allocation-free node lists. All 40 flights stayed bit-identical.
- Setup is 25–200× faster; RocketPy also pays about 2 s for `import rocketpy` per process.
- Laptop numbers with turbo boost; expect ±10–20 % run-to-run variation.

Rerun: `cargo build --release && .venv/bin/python verify/benchmark.py --markdown`.
