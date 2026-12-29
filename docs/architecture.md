# Architecture

Rust flight is organised as a direct Rust counterpart of RocketPy's physics
core. The guiding rule is that the **operation order** matters as much as the
formula: the default configuration must reproduce RocketPy 1.13.0 bit for bit
when RocketPy runs with OpenBLAS's no-FMA kernel.

## Data flow

```
scenario.json / scenario.toml
        │  scenario::parse / scenario::load
        ▼
 Environment ──┐
 Motor ────────┼──► Rocket ──► Flight ──► results (JSON, CSV, statistics)
 Tanks ────────┘                 │
                                 └── ODE solver: LSODA / RK45 / DOP853 / RK23
                                     events: rail exit, apogee, impact,
                                     parachute triggers, controllers
```

The same scenario files are consumed by `verify/run_rocketpy.py` (real
RocketPy) and by the Rust binaries, so both sides build the same objects. The
Python harness is the reference implementation for the port.

## Modules

| Module | Responsibility | RocketPy / SciPy counterpart |
|---|---|---|
| `function` | Piecewise functions: linear, spline, Akima, PCHIP, polynomial; extrapolation; arithmetic, composition, derivatives, integrals | `rocketpy.mathutils.function.Function` |
| `vector_matrix` | 3-vectors, matrices and rotation helpers with a fixed operation order | `rocketpy.mathutils.vector_matrix` |
| `pymath` | Python/NumPy-compatible scalar maths (`pow`, complex step) | Python built-ins, NumPy |
| `tools` | Small numerical helpers shared by the port | — |
| `environment` | ISA and custom atmospheres, wind, gravity, Earth geometry, datums | `rocketpy.Environment` |
| `motor` | Generic, solid, liquid and hybrid motors; thrust curves; grain burn | `rocketpy.GenericMotor`, `SolidMotor`, `LiquidMotor`, `HybridMotor` |
| `tank` | Mass-flow, mass, level and ullage tanks; cylinder/sphere geometry | `rocketpy` tank classes |
| `aero` | Nose cones, fins, tails, generic surfaces, Barrowman and coefficient models | `rocketpy.rocket.aero_surface` |
| `rocket` | Assembly, mass/CoM/inertia, drag, rail buttons, parachutes, eccentricities | `rocketpy.Rocket`, `Parachute` |
| `control` | Air brakes, discrete/continuous controllers, coefficient models | `rocketpy.AirBrakes`, `_Controller` |
| `corrections` | Opt-in fixes for documented RocketPy behaviour | — (extension) |
| `ode` | SciPy `RK23`, `RK45`, `DOP853` ports plus BLAS-compatible dot products | `scipy.integrate` |
| `rk_coefficients` | Butcher tableaux for the explicit Runge–Kutta methods | SciPy tables |
| `lsoda` | Statement-by-statement port of SciPy's LSODA C code | `scipy.integrate.LSODA` |
| `lapack` | The LAPACK routines LSODA and interpolation rely on | LAPACK via OpenBLAS |
| `minpack` | MINPACK `hybrd`/`fsolve` for nose-cone bluffness | `scipy.optimize.fsolve` |
| `solver` | Common solver interface and dense output | SciPy solver classes |
| `flight` | Phases, equations of motion, events, controller/parachute nodes, outputs | `rocketpy.Flight` |
| `montecarlo` | Seeded sampling, parallel runs, statistics and impact ellipse | `rocketpy.MonteCarlo` (extended) |
| `scenario` | TOML/JSON → `Environment`, `Motor`, `Rocket`, `FlightConfig` | — (extension) |

Binaries live in `src/bin/`:

- `rust_flight`: fly a scenario and dump the same fields as the Python harness.
- `montecarlo`: dispersion analysis.
- `bench_rs`: timing helper for `verify/benchmark.py`.

## Numerical invariants

These are the rules that keep the port bit-identical. They are not style
preferences; changing them changes results.

1. **Python `x ** p` is libm `pow`.** `pymath::PyPow::pw` calls the platform
   `pow`; never replace it with `powf`, `powi` or compile-time folding.
2. **Array arithmetic follows NumPy.** For arrays above NumPy's vectorisation
   threshold, `x**2` is evaluated as `x*x`; complex-step values follow NumPy
   `complex128` division and power rules. `function.rs` contains the relevant
   branches.
3. **Dot products follow OpenBLAS.** `np.linalg.norm` and `np.dot` use OpenBLAS
   kernels whose summation order depends on size and CPU. `ode::blas_ddot` and
   `ode::gemv_t` reproduce the no-FMA (Prescott) order.
4. **LAPACK calls follow OpenBLAS.** Spline coefficients (`dgtsv`) and LSODA's
   Newton step (`dgetrf`/`dgetrs`) are ported in `function.rs` and `lapack.rs`.
5. **SciPy solvers are ported statement by statement.** Step-size control,
   error norms, dense output and stiffness switching must match the SciPy
   source, including its use of `np.sum` pairwise summation.
6. **Tanks and hybrid motors reproduce RocketPy's caching behaviour.** In
   particular, `propellant_initial_mass` is cached while tanks are added
   (`initial_mass_tank_count`); this is a documented RocketPy quirk.
7. **RocketPy bugs stay by default.** Behaviour that looks wrong is kept
   unless a `Corrections` flag is enabled. See
   [known-rocketpy-bugs.md](known-rocketpy-bugs.md).

The no-FMA reference is reproducible because Prescott kernels use simple,
documented summation orders. The native (FMA) kernel is faster but its
rounding differs; RocketPy itself produces different results between the two,
so the Rust port can only match one of them exactly.

## Performance shortcuts

The port is roughly two orders of magnitude faster than RocketPy. Optimisations
are allowed only when they are bit-exact:

- merging controller and parachute time nodes without per-node string work;
- a certified fast path for `pow` that returns the same bits as libm for the
  tested inputs;
- evaluating only the dense-output rows a parachute trigger needs;
- an interval hint for spline lookups;
- allocation-free node lists and `SmallVec` in hot paths.

The golden tests and the full scenario comparison are the safety net for these
changes. The profiler example is `examples/profile_flight.rs`.

## Where to make changes

| Task | Start here |
|---|---|
| Add a scenario key | `src/scenario.rs`, then `docs/scenarios.md` |
| Change a physical model | The corresponding module, plus a scenario and a RocketPy reference |
| Add a solver | `src/ode.rs` / `src/solver.rs`, `src/bin/rust_flight.rs`, scenario `ode_solver`, verification |
| Add a correction | `src/corrections.rs`, `docs/known-rocketpy-bugs.md`, `verify/corrections_effect.py` |
| Change Monte Carlo outputs | `src/montecarlo.rs`, `src/bin/montecarlo.rs`, docs |
| Change CLI behaviour | `src/bin/`, `README.md`, `docs/user-guide.md` |
| Change verification | `verify/`, `docs/verification.md` |

When in doubt, mirror RocketPy's structure and keep a comment explaining any
apparently odd operation order. The code is intentionally closer to a
line-by-line port than to idiomatic Rust in the numerical core.
