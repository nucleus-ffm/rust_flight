# rocketpy_rs

A Rust port of the physics core of [RocketPy](https://github.com/RocketPy-Team/RocketPy)
1.13.0, the 6-DOF rocket trajectory simulator.

- **Bit-identical to RocketPy.** All 8 test scenarios × 4 ODE solvers reproduce RocketPy
  exactly: every integration step, every state component and every derived output, when
  RocketPy runs with OpenBLAS's no-FMA kernel (`OPENBLAS_CORETYPE=Prescott`). Against
  RocketPy's default kernel on this machine, the differences equal RocketPy's own variation
  between BLAS kernels. See [VERIFICATION.md](VERIFICATION.md).
- **About 64× faster** per flight (40–93× across the test set);
  details in [Performance](VERIFICATION.md#performance).
- Pure Rust, no Python or BLAS needed at run time. Dependencies: `serde`, `serde_json`.

## What is ported

| RocketPy | Rust module |
|---|---|
| `Function` (linear, spline, akima, pchip, polynomial; constant/natural/zero extrapolation; arithmetic, derivatives, integrals) | `function` |
| `Environment` (ISA standard atmosphere, custom pressure/temperature/wind profiles, Somigliana gravity, Earth rotation, datums) | `environment` |
| `GenericMotor`, `SolidMotor` (grain-burn ODE), `.eng` files | `motor` |
| `Rocket`, `NoseCone` (all kinds, incl. bluffness), `TrapezoidalFins`, `EllipticalFins`, `FreeFormFins`, `Tail`, rail buttons, eccentricities, `Parachute` (apogee, height and custom trigger functions) | `rocket`, `aero` |
| SciPy `RK23`, `RK45`, `DOP853`, `LSODA` incl. step control and dense output; `fsolve` (MINPACK `hybrd`) | `ode`, `lsoda`, `solver`, `minpack` |
| `Flight` (rail, powered and coasting 6-DOF, parachute phases, apogee/impact events, derived outputs) | `flight` |

Not ported (yet): air brakes/controllers/sensors, airfoil lift curves for fins, liquid and
hybrid motors, 3-DOF mode, weather data downloads, Monte Carlo, plots. See [STATUS.md](STATUS.md).

## Usage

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

The configuration structs use RocketPy's parameter names and units. Rockets can also be
described in JSON (`scenarios/*.json`) and loaded with `scenario::load`. That is the
format the verification harness feeds to both RocketPy and the Rust port:

```sh
./target/release/verify_rs scenarios/calisto_solid.json LSODA out.json
```

## Verifying against RocketPy

Needs a Python venv with `rocketpy==1.13.0` in `.venv/`:

```sh
cargo build --release
cargo test --release                      # unit + bit-exact golden tests
.venv/bin/python verify/summary.py        # all scenarios × solvers vs stored references
.venv/bin/python verify/benchmark.py      # run-time comparison
```

Regenerate a reference:
`OPENBLAS_CORETYPE=Prescott .venv/bin/python verify/run_rocketpy.py scenarios/X.json SOLVER reference/nofma/X__SOLVER.json`.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | the library; `src/bin/verify_rs.rs`, `src/bin/bench_rs.rs` harness binaries |
| `examples/` | usage example |
| `tests/golden.rs`, `tests/data/` | bit-exact tests against NumPy/SciPy/RocketPy (`verify/make_golden.py`) |
| `scenarios/` | shared scenario definitions |
| `reference/nofma/`, `reference/native/` | RocketPy results with OpenBLAS no-FMA / default kernel |
| `verify/` | Python harness, comparison, benchmark, BLAS kernel models |
| `third_party/` | the OpenBLAS / SciPy sources whose operation order is reproduced |
| `KNOWN_ROCKETPY_BUGS.md` | RocketPy issues found during the port (reproduced on purpose) |
