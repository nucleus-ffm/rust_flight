# Feature overview: RocketPy 1.13 vs Rust flight

Everything marked ✅ is verified bit-identical against RocketPy 1.13.0 (with
`OPENBLAS_CORETYPE=Prescott`, see [verification.md](verification.md)).

## Covered (✅)

| Area | Covered |
|---|---|
| **Environment** | ✅ Standard atmosphere, the default model.<br>✅ Custom atmosphere: pressure, temperature and wind as constants or tables.<br>✅ Gravity: the latitude-dependent default model, a constant, or a table.<br>✅ Earth rotation.<br>✅ Geodetic datums: SIRGAS2000, SAD69, NAD83, WGS84. |
| **Motors** | ✅ `GenericMotor`.<br>✅ `SolidMotor`, including the grain-burn calculation.<br>✅ `LiquidMotor`.<br>✅ `HybridMotor`.<br>✅ Thrust from `.eng`/`.csv` files, arrays or a constant.<br>✅ Interpolation and burn-time clipping.<br>✅ Nozzle and engine orientation. |
| **Tanks** | ✅ Tanks specified by mass flow rate, mass, liquid level or ullage.<br>✅ Cylindrical (with or without spherical caps) and spherical geometry.<br>✅ `Fluid` with constant density. |
| **Rocket** | ✅ Mass and inertia.<br>✅ Power-on/off drag curves (constant, CSV or table).<br>✅ Centre-of-mass, centre-of-pressure and thrust eccentricities.<br>✅ Rail buttons.<br>✅ Stability and static margin. |
| **Aerodynamic surfaces** | ✅ `NoseCone`, all shapes, including blunt (bluffness) noses.<br>✅ `TrapezoidalFins`, `EllipticalFins` and `FreeFormFins`, with airfoil lift curves (radians or degrees).<br>✅ `Tail`. |
| **Parachutes** | ✅ Triggers at apogee or at a height.<br>✅ Custom trigger functions (pressure, height, state, `u_dot`).<br>✅ Sampling rate and lag.<br>✅ Parachute geometry: radius, height, porosity and added mass. |
| **Control** | ✅ `AirBrakes`: deployment-level/Mach drag curve, clamping, `override_rocket_drag`.<br>✅ `Controller`: discrete sampling rate or continuous (every solver step), observed variables, access to the air brakes at call time.<br>✅ `GenericSurface` and `LinearGenericSurface` (forcing and damping derivatives), including their effect on the trajectory. |
| **Flight** | ✅ Rail phase, powered and coasting 6-DOF flight, parachute phases.<br>✅ Apogee and impact events.<br>✅ `terminate_on_apogee`, `time_overshoot`, `max_time`, step limits, `rtol`/`atol`.<br>✅ A custom `initial_solution` given as a state vector.<br>✅ Both equations-of-motion variants (`standard`, `solid_propulsion`).<br>✅ Derived outputs: speeds, accelerations, angles, forces and moments, dynamic pressure, Mach number, rail-button forces, energies, etc. |
| **Solvers** | ✅ SciPy's `LSODA`, `RK45`, `DOP853` and `RK23`, including step control and dense output. |
| **Function** | ✅ Linear, spline, Akima, PCHIP and polynomial interpolation.<br>✅ Constant, natural and zero extrapolation.<br>✅ Arithmetic, `compose`, derivatives, integrals, `PiecewiseFunction`. |
| **Monte Carlo** | ✅ Randomly varied inputs, parallel runs, statistics and the impact ellipse. Each run is bit-identical to RocketPy for the same sampled inputs. |

## Not covered yet

| Area | Missing |
|---|---|
| **Weather data** | Soundings (Wyoming), forecasts (GFS, NAM, RAP, HIRESW and other NOAA models), reanalysis (ERA5), ensembles (GEFS), Windy, local NetCDF/GRIB files. |
| **Environment, other** | Terrain elevation from files or an online service, gravity as a Python function, date-dependent settings. |
| **Control inputs** | Air-brake drag curves and generic-surface coefficients given as scattered 3-column/CSV tables (RocketPy's Shepard interpolation). Constants, linear forms and Rust callables are supported. |
| **Sensors** | Accelerometer, gyroscope, barometer, GNSS receiver (with their noise models), and parachute triggers that read sensors. |
| **Parachutes** | Parachute noise (random drag variation). |
| **Tanks and fluids** | Fluid density depending on temperature and pressure, tanks specified by temperature or pressure, custom tank geometries. |
| **Motors** | `EmptyMotor`, point-mass motor and rocket (3-DOF). |
| **Flight** | 3-DOF mode, continuing from a previous `Flight` (`initial_solution=flight`), drag as a 7-D table or Python function. |
| **Monte Carlo** | RocketPy's Stochastic class interface (e.g. position given as a (value, spread) pair), convergence-based stopping, extra output columns such as maximum acceleration and maximum dynamic pressure. |
| **Output and tooling** | Plots, `.all_info()` print-outs, KML/CSV export, JSON save and load of RocketPy objects, rocket drawing, importing measured flight data, sensitivity analysis. |

For real competition scripts, the biggest remaining gaps are weather data and
sensors (controllers can drive air brakes, but cannot read sensor measurements).

## Extensions (not in RocketPy)

| Extension | What it gives |
|---|---|
| **Speed** | About 145× faster per flight (75–215×). Monte Carlo is about 350× faster: 1000 flights in about 5 s. See [verification.md](verification.md#performance). |
| **Reproducible Monte Carlo** | Seeded random numbers per run, so results do not depend on the number of threads. `--dump RUN` exports one sampled scenario to re-fly in RocketPy. |
| **Bug fix switch** | 12 optional fixes for the documented RocketPy issues ([known-rocketpy-bugs.md](known-rocketpy-bugs.md)), chosen one by one or all at once (`corrections = "all"`). Off by default, so the default is exact RocketPy behaviour. |
| **Scenario files** | A rocket is described as plain data (TOML or JSON), with no Python code. |
| **Converter** | `tools/rocketpy_to_toml.py` turns an existing RocketPy script into a scenario file, including thrust curves and tank inputs written as Python lambdas. |
| **No Python at run time** | Pure Rust: no Python, NumPy or BLAS needed. |
| **Verification harness** | Comparison step by step against RocketPy, reference results from both OpenBLAS kernels, and checks on real-world scripts. This harness also showed that RocketPy's results vary by up to 9.3e-4 between BLAS kernels. |
| **Rust API** | Custom parachute triggers as plain Rust closures, typed configuration structs, and a built-in profiler example. |
