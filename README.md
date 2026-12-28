# rocketpy_rs

A Rust port of the physics core of [RocketPy](https://github.com/RocketPy-Team/RocketPy)
1.13.0, the 6-DOF rocket trajectory simulator.

- **Bit-identical to RocketPy.** All 16 test scenarios × 4 ODE solvers reproduce RocketPy
  exactly: every integration step, every state component and every derived output, when
  RocketPy runs with OpenBLAS's no-FMA kernel (`OPENBLAS_CORETYPE=Prescott`). So do five
  real-world competition scripts (solid and hybrid motors) converted from RocketPy, and
  randomly sampled Monte Carlo runs. Against RocketPy's default kernel on this machine, the
  differences equal RocketPy's own variation between BLAS kernels. See
  [VERIFICATION.md](VERIFICATION.md).
- **Fast:** about 145× faster than RocketPy per flight (75–215×). Monte Carlo: 1000 dispersed flights in 5 s on a laptop, about
  350× faster than RocketPy's `MonteCarlo`.
  Details in [Performance](VERIFICATION.md#performance).
- **Converter:** `tools/rocketpy_to_toml.py` turns an existing RocketPy script into a
  scenario file for the Rust port.
- **Optional fixes** for 12 RocketPy bugs found during the port
  ([KNOWN_ROCKETPY_BUGS.md](KNOWN_ROCKETPY_BUGS.md)); off by default.
- Pure Rust, no Python or BLAS needed at run time.

## What is ported

| RocketPy | Rust module |
|---|---|
| `Function` (linear, spline, akima, pchip, polynomial; constant/natural/zero extrapolation; arithmetic, composition, derivatives, integrals) | `function` |
| `Environment` (ISA standard atmosphere, custom pressure/temperature/wind profiles, Somigliana gravity, Earth rotation, datums) | `environment` |
| `GenericMotor`, `SolidMotor` (grain-burn ODE), `LiquidMotor`, `HybridMotor`, `.eng`/`.csv` thrust curves | `motor` |
| `MassFlowRateBasedTank`, `MassBasedTank`, `LevelBasedTank`, `UllageBasedTank`, `CylindricalTank` (with/without spherical caps), `SphericalTank`, `Fluid` (constant density) | `tank` |
| `Rocket`, `NoseCone` (all kinds, incl. bluffness), `TrapezoidalFins`, `EllipticalFins`, `FreeFormFins` (with airfoil lift curves), `Tail`, rail buttons, eccentricities, `Parachute` (apogee, height and custom trigger functions) | `rocket`, `aero` |
| `AirBrakes`, `Controller` (discrete or continuous), `GenericSurface`, `LinearGenericSurface` | `control`, `aero`, `rocket` |
| SciPy `RK23`, `RK45`, `DOP853`, `LSODA` incl. step control and dense output; `fsolve` (MINPACK `hybrd`) | `ode`, `lsoda`, `solver`, `minpack` |
| `Flight` (rail, powered and coasting 6-DOF, parachute phases, apogee/impact events, derived outputs) | `flight` |
| `MonteCarlo` (dispersion analysis, parallel) | `montecarlo` |

Not ported (yet): sensors, temperature/pressure-dependent fluid densities and custom tank
geometries, parachute noise, 3-DOF mode, weather data downloads/files, plots. See
[FEATURES.md](FEATURES.md) for the full comparison and [STATUS.md](STATUS.md).

## Usage

### From an existing RocketPy script

```sh
.venv/bin/python tools/rocketpy_to_toml.py my_rocket.py -o my_rocket.toml
./target/release/verify_rs my_rocket.toml auto out.json      # fly it, write all results
./target/release/montecarlo my_rocket.toml --runs 1000       # after adding a [montecarlo] section
```

The converter runs the script unchanged (plots disabled), records every RocketPy object it
creates and writes the (last) `Flight` with its rocket, motor and environment. Thrust
curves, tank inputs (including Python lambdas), drag and airfoil tables are written as the
data RocketPy actually used, so the TOML file is self-contained and flies bit-identically.
Things that cannot be expressed as data (parachute triggers written in Python, weather
files, ...) are rejected with a message.

### From Rust

```sh
cargo run --release --example quickstart
```

[`examples/quickstart.rs`](examples/quickstart.rs) builds a Calisto-like rocket with a
solid motor in code and flies it:

```rust
let env = Environment::new(&EnvironmentConfig { latitude: 32.99, longitude: -106.97,
                                                elevation: 1400.0, ..Default::default() });
let motor = Motor::new(&MotorConfig { /* thrust curve, grains, ... */ });
let mut rocket = Rocket::new(&RocketConfig { /* radius, mass, drag curves, ... */ }, motor, -1.255);
rocket.add_surface(&SurfaceConfig::NoseCone { /* ... */ });
rocket.add_parachute(Parachute::new("Drogue", 1.0, Trigger::Apogee, 105.0, 1.5, None, None, 0.0432, 1.4));

let flight = Flight::new(&rocket, &env, FlightConfig {
    rail_length: 5.2, inclination: 85.0, heading: 0.0,
    ode_solver: Method::LSODA, ..Default::default()
});
println!("apogee {:.2} m at t = {:.3} s", flight.apogee, flight.apogee_time);
```

Custom parachute triggers are closures that receive what RocketPy passes to a trigger
function: pressure, height above ground and state, plus the state derivative if requested
(RocketPy's `def trigger(p, h, y, u_dot)`):

```rust
// deploy when descending faster than 15 m/s below 900 m AGL
let main = Trigger::custom(false, |i| i.state[5] < -15.0 && i.height < 900.0);
// deploy when vertical acceleration exceeds -9 m/s² while descending (needs u_dot)
let drogue = Trigger::custom(true, |i| i.state[5] < 0.0 && i.u_dot.unwrap()[5] > -9.0);
```

The configuration structs use RocketPy's parameter names and units.

### Air brakes and controllers

An air-brake system is a drag curve `f(deployment_level, mach)` plus a controller that
changes the deployment level during the flight. Controllers with `Some(rate)` run at
fixed time nodes; `None` runs them after every solver step. They can return values that
are kept in `observed_variables`:

```rust
use rocketpy_rs::control::{AirBrakes, Coeff2, Controller};

let brakes = AirBrakes::new(
    "Air brakes",
    Coeff2::Callable(std::rc::Rc::new(|level: f64, mach: f64| 0.6 * level + 0.05 * mach)),
    Some(0.02),   // reference area; None = the rocket cross-section
    true,         // clamp the deployment level to [0, 1]
    false,        // don't override the rocket drag
    0.0,          // initial deployment level
);
let controller = Controller::new("Altitude controller", Some(50.0), None, |ctx| {
    let level = ((ctx.state[2] - 800.0) / 800.0).clamp(0.0, 1.0);
    ctx.air_brakes[0].set_deployment_level(level);
    Some(vec![ctx.time, level])
});
rocket.add_air_brakes(brakes, controller);
```

`Controller::new(name, sampling_rate, initial_observed_variables, closure)`; the closure
gets `ControllerContext { time, sampling_rate, state, state_history,
observed_variables, air_brakes, environment }`. A `Rocket` may also be given a controller
without air brakes via `rocket.add_controller(...)`.

Scenario files describe the same thing as data (the drag curve as a number or a linear
form, the controller by a named type; see `scenarios/calisto_airbrakes_sampled.json`):

```json
"air_brakes": [{
  "drag_coefficient_curve": {"linear": [0.0, 0.6, 0.05]},
  "reference_area": 0.02,
  "controller": {"type": "altitude", "sampling_rate": 50, "start": 800, "end": 1600}
}]
```

`GenericSurface` / `LinearGenericSurface` use the same surface mechanism: build them in
Rust with `SurfaceConfig::GenericSurface { ... }` / `SurfaceConfig::LinearGenericSurface
{ ... }`, or describe them in a scenario (`scenarios/generic_surfaces.json`).

### Scenario files (TOML or JSON)

The same description the converter writes can be written by hand; `scenario::load` reads
`.toml` and `.json`. See `scenarios/*.json` (e.g. `liquid_three_tanks.json` for a liquid
motor with three tanks, `hybrid_airfoil.json` for a hybrid) and
[`examples/montecarlo_calisto.toml`](examples/montecarlo_calisto.toml).

### Monte Carlo

Add a `[montecarlo]` section listing the inputs to vary (any number in the scenario, by
dotted path), then run the `montecarlo` binary:

```toml
[montecarlo]
runs = 1000
seed = 42

[[montecarlo.vary]]
path = "rocket.mass"
std = 0.5                                # normal(nominal, 0.5)

[[montecarlo.vary]]
path = "rocket.parachutes[0].cd_s"
rel_std = 0.1                            # normal(nominal, 10 %)

[[montecarlo.vary]]
path = "environment.atmosphere.wind_u"
scale_std = 0.3                          # whole wind profile x normal(1, 0.3)
```

```sh
cargo run --release --bin montecarlo -- examples/montecarlo_calisto.toml --csv out/mc.csv
```

It prints statistics (mean, std, percentiles) of apogee, impact point, speeds, stability and
the 1-σ impact ellipse, and writes one CSV row per run. All cores are used; results do not
depend on the number of threads. `--dump RUN file.json` writes the sampled scenario of one
run, which can be re-flown with RocketPy (`verify/run_rocketpy.py`).

### Correcting RocketPy bugs

By default the port reproduces RocketPy exactly, bugs included. `corrections = "all"` in a
scenario file (or `--corrections=all` for `verify_rs` / `montecarlo`) switches on fixes for
the issues listed in [KNOWN_ROCKETPY_BUGS.md](KNOWN_ROCKETPY_BUGS.md); individual fixes can
be selected by name (`[corrections]` table or `--corrections=flag1,flag2`). From Rust:
`FlightConfig { corrections: Corrections::all(), .. }`, `Motor::with_corrections`,
`Environment::with_corrections`, `rocket.corrections`.

## Verifying against RocketPy

Needs a Python venv with `rocketpy==1.13.0` (plus `pyyaml`, `multiprocess` for some
scripts) in `.venv/`:

```sh
cargo build --release
cargo test --release                      # unit, golden and tank/motor tests
.venv/bin/python verify/summary.py        # all scenarios × solvers vs stored references
.venv/bin/python verify/benchmark.py      # run-time comparison
.venv/bin/python verify/bench_montecarlo.py           # Monte Carlo run time
.venv/bin/python verify/corrections_effect.py         # effect of each correction
OPENBLAS_CORETYPE=Prescott .venv/bin/python verify/run_real_world.py PATH/TO/sim_scripts
```

Regenerate a reference:
`OPENBLAS_CORETYPE=Prescott .venv/bin/python verify/run_rocketpy.py scenarios/X.json SOLVER reference/nofma/X__SOLVER.json`.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | the library; binaries `verify_rs` (fly a scenario), `montecarlo`, `bench_rs` |
| `tools/rocketpy_to_toml.py` | RocketPy script → scenario converter |
| `examples/` | usage example, Monte Carlo example, profiler |
| `tests/` | unit, golden (NumPy/SciPy/RocketPy), tank/motor, correction and Monte Carlo tests |
| `scenarios/` | shared scenario definitions |
| `reference/nofma/`, `reference/native/` | RocketPy results with OpenBLAS no-FMA / default kernel |
| `verify/` | Python harness, comparison, benchmarks, BLAS kernel models, golden-data generators |
| `third_party/` | the OpenBLAS / SciPy sources whose operation order is reproduced |
| `KNOWN_ROCKETPY_BUGS.md` | RocketPy issues found during the port and the optional fixes |
