# RocketPy → Rust port: plan

> **Historical document.** This was the original plan for the port. It is kept
> for context and is not a current specification; see [status.md](../status.md)
> for the present state and [architecture.md](../architecture.md) for the
> implemented design.

Target: a Rust library (`rust_flight`) that reproduces **RocketPy 1.13.0** 6-DOF
trajectory simulations, with results verified against the real RocketPy.

## Scope

**In scope (the physics core):**
- `Function`: constant / array / callable sources; linear, spline (natural cubic),
  akima, pchip, polynomial interpolation; constant / natural / zero extrapolation;
  the same arithmetic semantics as RocketPy (array op array on same grid → array;
  different grids → lazy callable; scalar ops keep the grid), derivatives
  (analytic for arrays, complex-step equivalent for callables), integrals,
  `integral_function`, `set_discrete`, `set_discrete_based_on_model`, `inverse_function`.
- `Vector` / `Matrix` with identical operation order (for bitwise-faithful results).
- `Environment`: ISA standard atmosphere, custom atmosphere (pressure, temperature,
  wind u/v as constants/arrays/callables), Somigliana or custom gravity, Earth
  rotation (Coriolis), datum/earth radius, elevation.
- Motors: `GenericMotor`, `SolidMotor` (grain-burn ODE), `EmptyMotor`, `.eng` import,
  reference-pressure thrust correction, thrust reshaping/clipping.
- `Rocket`: mass/CoM/inertia functions, drag curves (constant, mach curve, CSV),
  `NoseCone` (all kinds), `TrapezoidalFins`, `EllipticalFins`, `FreeFormFins`, `Tail`,
  rail buttons, parachutes (apogee / height / custom triggers, lag), CM/CP/thrust
  eccentricities, CP position, static & stability margin.
- ODE solvers: exact ports of SciPy `RK23`, `RK45`, `DOP853` incl. step control and
  dense output.
- `Flight`: phase/time-node machinery, rail phase, standard 6-DOF EOM
  (`u_dot_generalized`), legacy `solid_propulsion` EOM, parachute 3-DOF EOM, events
  (rail exit, apogee, impact) with the same root-finding, overshootable parachute
  triggers, `terminate_on_apogee`, `initial_solution`, `max_time`, `max_time_step`,
  derived outputs (speed, Mach, accelerations, forces/moments, static/stability margin,
  max values, impact data).

**Out of scope (initially):** plots/prints, weather downloads (GFS/ERA5/netCDF,
Wyoming soundings, Windy), Monte Carlo/stochastic/sensitivity, KML export,
sensors/controllers/air brakes, liquid & hybrid motors, 3-DOF point-mass mode.
Stretch goals are listed at the end.

## Verification strategy ("make sure the results are correct")

1. **Shared scenario files** (`scenarios/*.json`) describe environment, motor, rocket
   and flight settings. A Python harness (`verify/run_rocketpy.py`) builds the
   scenario with real RocketPy and dumps reference results to JSON; a Rust binary
   (`rust_flight`) builds the identical scenario and dumps the same fields.
   `verify/compare.py` diffs them with explicit tolerances.
2. **Component-level checks**: sampled Functions (atmosphere, gravity, thrust, masses,
   CoM, inertias, CP, static margin, lift-coefficient derivatives) are compared on
   dense grids, so bugs are caught before they reach the integrator.
3. **Same-solver comparison** (RocketPy run with `ode_solver="RK45"` / `"DOP853"`
   vs the Rust port of that solver): expect the same step sequence and agreement
   to ~1e-9 relative on the trajectory (GenericMotor), or ~1e-6 where
   RocketPy uses LSODA internally (SolidMotor grain burn).
4. **Default-solver comparison** (RocketPy default `LSODA`): the Rust results must
   agree within integration tolerance (target < 0.1 % on apogee, apogee time, max
   speed, rail-exit velocity, impact point).
5. Rust unit tests (`cargo test`) for interpolation, solvers, tools; the comparison
   suite is run as an integration step.

## Phases

| # | Phase | Deliverable |
|---|-------|-------------|
| 0 | Reference harness | venv with RocketPy, scenario JSON format, Python dumper, test data (thrust curve, drag curves) |
| 1 | Math core | `function.rs`, `vector_matrix.rs`, `tools.rs` + unit tests |
| 2 | Environment | `environment.rs`, compared on grids vs RocketPy |
| 3 | Motors | `motor.rs` (Generic, Solid, Empty, .eng) compared vs RocketPy |
| 4 | Rocket | `rocket.rs`, `aero_surfaces.rs`, `parachute.rs` compared vs RocketPy |
| 5 | ODE solvers | `ode.rs` (RK23/RK45/DOP853 + dense output), tested on known ODEs and vs SciPy |
| 6 | Flight | `flight.rs` with all phases/events + derived outputs |
| 7 | Verification | full comparison suite over several scenarios, report in `docs/verification.md` |
| 8 | Stretch | LSODA port (match RocketPy default exactly), air brakes/controllers, liquid/hybrid motors, 3-DOF |

## Test scenarios (initial set)

- `calisto_generic`: Calisto-like rocket, GenericMotor, ISA, no wind, rail 5.2 m, drogue+main parachutes.
- `calisto_solid`: same rocket with SolidMotor (Cesaroni M1670 curve), custom wind profile, Somigliana gravity at a real latitude.
- `elliptical_tail_wind`: elliptical fins + tail + cant angle (roll), constant wind, elevation > 0.
- `nose_to_tail_csys`: rocket defined in `nose_to_tail` coordinates, motor `combustion_chamber_to_nozzle`, eccentricities.
- `terminate_on_apogee` / `max_time_step` variants.
