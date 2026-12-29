# Rust flight user guide

This guide takes you from a fresh checkout to a flown scenario, explains how to
read the results, and shows how to bring an existing RocketPy simulation into
Rust flight.

> Rust flight is a research and engineering tool, not a flight-certification
> tool. See the disclaimer in the [README](../README.md); always check
> important results yourself.

## 1. Requirements

- **Rust 1.85 or newer** (the crate uses the 2024 edition).
- **Python 3** only if you want to use the RocketPy converter or the
  verification harness. Flying scenarios with Rust does not need Python.
- No BLAS, NumPy or SciPy installation is needed at run time.

Check your toolchain:

```sh
rustc --version
cargo --version
```

## 2. Get the code and build

```sh
git clone <repository-url> rust_flight
cd rust_flight
cargo build --release
```

The build produces three binaries in `target/release/`:

| Binary | Purpose |
|---|---|
| `rust_flight` | Fly one scenario and print/write the results |
| `montecarlo` | Run a dispersion analysis |
| `bench_rs` | Timing helper used by the benchmark scripts |

## 3. Fly your first scenario

The repository ships a Calisto-like rocket with a solid motor:

```sh
./target/release/rust_flight scenarios/calisto_solid.json auto out/calisto_solid.json
```

You should see a one-line summary such as:

```
calisto_solid [LSODA] steps=1023 apogee=... t_ap=... rail_v=... impact=(...) t_final=... wall=...s
```

The arguments are:

```
rust_flight SCENARIO(.json|.toml) SOLVER|auto [OUT.json] [--corrections=all|FLAG,...]
```

- `auto` uses the scenario's `flight.ode_solver`, defaulting to `LSODA`.
- Explicit solvers are `LSODA`, `RK45`, `DOP853` and `RK23`.
- If `OUT.json` is omitted, only the summary is printed.
- Run from the repository root, or use absolute paths: relative data paths in
  a scenario are resolved from the current working directory, not from the
  scenario file.

You can also let Cargo run it:

```sh
cargo run --release --bin rust_flight -- scenarios/calisto_solid.json auto out/calisto_solid.json
```

### What the output contains

The JSON file has these top-level sections:

| Section | Contents |
|---|---|
| `scenario`, `solver`, `wall_time_s` | Identification and run time |
| `env` | Atmosphere, wind, gravity and Earth geometry sampled on dense grids |
| `motor` | Thrust, masses, mass flow, centre of mass and inertia over time |
| `rocket` | Masses, centre of mass, inertia, drag curves, stability, surfaces and air brakes |
| `flight` | Complete solution, events and derived outputs |

Useful `flight` fields:

- `solution`: rows of
  `[t, x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3]`. `z` is altitude above
  sea level; `x`/`y` are local launch-pad coordinates (east/north).
- `apogee`, `apogee_time`, `apogee_x`, `apogee_y`: apogee state (apogee is
  above sea level; subtract `env.elevation` for height above ground).
- `out_of_rail_time`, `out_of_rail_velocity`: rail-exit event.
- `x_impact`, `y_impact`, `impact_velocity`, `t_final`: impact data.
- `parachute_events`: `[time, name]` pairs.
- `max_speed`, `max_mach_number`, `max_acceleration`, `max_dynamic_pressure`,
  `angle_of_attack_max`, stability margins.
- `controllers`: observed variables recorded by controllers, when present.

Monte Carlo results additionally report `apogee_agl` (height above ground).

## 4. Write a scenario by hand

A scenario is plain TOML or JSON. A minimal solid-motor rocket looks like this
(abridged; see `scenarios/calisto_solid.json` for the full file):

```toml
name = "my_rocket"

[environment]
latitude = 32.990254
longitude = -106.974998
elevation = 1400

[motor]
type = "solid"
thrust_source = "data/Cesaroni_M1670.eng"
# ... motor geometry, masses and grain data ...

[rocket]
radius = 0.0635
mass = 14.426
inertia = [6.321, 6.321, 0.034]
power_off_drag = "data/powerOffDragCurve.csv"
power_on_drag = "data/powerOnDragCurve.csv"
center_of_mass_without_motor = 0
motor_position = -1.255

[[rocket.surfaces]]
type = "nose"
length = 0.55829
kind = "vonKarman"
position = 1.278

[[rocket.parachutes]]
name = "Main"
cd_s = 10.0
trigger = 800
sampling_rate = 105
lag = 1.5

[flight]
rail_length = 5.2
inclination = 85
heading = 0
ode_solver = "LSODA"
```

The complete schema — environment, all four motor types, tanks, every
aerodynamic surface, parachutes, air brakes, controllers, flight options,
correction flags and Monte Carlo blocks — is in
[scenarios.md](scenarios.md).

## 5. Convert an existing RocketPy script

The converter executes the RocketPy script (with plots disabled), records the
objects it creates, and writes the last `Flight` as a self-contained TOML
scenario.

```sh
python -m venv .venv
.venv/bin/pip install -r verify/requirements.txt

.venv/bin/python tools/rocketpy_to_toml.py path/to/my_rocket.py -o my_rocket.toml
./target/release/rust_flight my_rocket.toml auto out/my_rocket.json
```

Options:

```sh
python tools/rocketpy_to_toml.py SCRIPT.py [-o OUT.toml] [--flight N] [--reference REF.json]
```

- `--flight N` selects which `Flight` to convert (default: the last one).
- `--reference REF.json` also dumps RocketPy's own results in the format used
  by `verify/compare.py`.
- The script is **executed**, so only run trusted scripts. The converter pins
  nothing; use RocketPy 1.13.0 for results that match this port.
- Python callables are recorded as the data RocketPy actually computed for
  thrust, tank flows and tabulated curves. Python parachute triggers, sensors,
  controllers and weather-file inputs cannot be represented as data and are
  rejected with an explanation.

A warning about the data files: paths inside the generated TOML are the ones
RocketPy used. If the script loaded files from its own directory, keep those
files available or edit the paths.

## 6. Monte Carlo dispersion analysis

Add a `montecarlo` section to the scenario:

```toml
[montecarlo]
runs = 1000
seed = 42

[[montecarlo.vary]]
path = "rocket.mass"          # dotted path; list items as [index]
std = 0.5                     # normal(nominal, 0.5)

[[montecarlo.vary]]
path = "rocket.parachutes[0].cd_s"
rel_std = 0.1                 # normal(nominal, 10 % of |nominal|)

[[montecarlo.vary]]
path = "motor.grain_density"
uniform = [1750.0, 1850.0]    # or half_width = 50.0

[[montecarlo.vary]]
path = "environment.atmosphere.wind_u"
scale_std = 0.3               # scale a profile/curve by normal(1, 0.3)
```

Available distributions per varied input: `std`, `rel_std`, `uniform`,
`half_width`, `scale_std`, `scale_uniform`. Scaling applies to a number, to the
second column of a `[[x, y], ...]` table, or to the `points` of a table.

Run it:

```sh
cargo run --release --bin montecarlo -- examples/montecarlo_calisto.toml --runs 1000 --csv out/mc.csv
```

Useful options:

| Option | Meaning |
|---|---|
| `--runs N` | Override the number of runs |
| `--seed S` | Override the seed |
| `--threads T` | Worker threads (`0` = all available) |
| `--solver NAME` | Override the scenario's solver |
| `--corrections all\|FLAG,...` | Enable correction flags |
| `--csv OUT.csv` | One row per run, including sampled inputs and errors |
| `--dump RUN OUT.json` | Write one sampled scenario for re-flight in RocketPy |

Results are deterministic for a given seed regardless of the thread count.
The summary reports mean, standard deviation, min, percentiles and max for the
main outputs, plus the 1-σ impact ellipse.

## 7. Optional RocketPy bug fixes

By default Rust flight reproduces RocketPy 1.13.0 exactly, including its
documented quirks. To enable fixes:

```sh
./target/release/rust_flight scenarios/calisto_solid.json auto out/fixed.json --corrections=all
./target/release/rust_flight scenarios/calisto_solid.json auto out/fixed.json --corrections=rail_exit_offset,tank_initial_mass
```

Or in a scenario:

```toml
corrections = "all"

# or one at a time:
[corrections]
rail_exit_offset = true
tank_initial_mass = true
```

The flags and their effects are described in
[known-rocketpy-bugs.md](known-rocketpy-bugs.md). Turning corrections on means
the results are no longer bit-identical to RocketPy's default behaviour.

## 8. Use Rust flight as a library

Add the crate as a path or git dependency in your own `Cargo.toml`, then use
the modules directly. The fastest introduction is the
[quickstart example](../examples/quickstart.rs):

```sh
cargo run --release --example quickstart
```

For a scenario-driven API:

```rust
use rust_flight::{flight::Flight, ode::Method, scenario};

let sc = scenario::load("scenarios/calisto_solid.json");
let flight = Flight::new(
    &sc.rocket,
    &sc.env,
    scenario::flight_config(&sc.flight_spec, Method::LSODA),
);
println!("apogee: {:.1} m ASL", flight.apogee);
```

The [architecture document](architecture.md) describes the modules and the
numerical invariants they preserve.

## 9. Verify the build (optional)

If you have the Python verification environment:

```sh
cargo test --release
.venv/bin/python verify/summary.py
.venv/bin/python verify/benchmark.py
```

`verify/summary.py` compares every scenario and solver against the stored
RocketPy references in `reference/`. The no-FMA references require
`OPENBLAS_CORETYPE=Prescott` when they are regenerated. See
[verification.md](verification.md) for the method and current results.

## 10. Troubleshooting

**`cannot read data/...` or `invalid scenario`**
Run the command from the repository root, or make the data paths in the
scenario absolute. Data paths are relative to the current working directory.

**`scenario has no 'montecarlo' section`**
Add a `[montecarlo]` block before using the `montecarlo` binary.

**The converter fails with `cannot convert ...`**
The message names the unsupported construct. Common causes are Python
parachute trigger functions, sensors, controllers/air brakes in the original
script, weather files, or custom motors/tanks. Build the scenario by hand if
the missing part can be expressed as data.

**`unsupported solver ...`**
Use `LSODA`, `RK45`, `DOP853`, `RK23` or `auto`.

**Results differ slightly from a colleague's RocketPy run**
That is expected at the level of RocketPy's own BLAS-kernel variation. For
bit-exact comparisons, run RocketPy with `OPENBLAS_CORETYPE=Prescott` and
compare against `reference/nofma/`. See
[verification.md](verification.md#why-the-default-blas-reference-differs-and-why-that-is-rocketpys-limit).

**A parachute deploys on the rail**
This is RocketPy behaviour for some thrust curves and solvers. Use
`--corrections=no_parachutes_on_rail` if you want the fix.

## 11. Current limitations

- No weather downloads or weather data files; supply pressure, temperature and
  wind profiles as scenario tables.
- No sensors (accelerometer, gyro, barometer, GNSS) and no sensor-driven
  triggers.
- No 3-DOF point-mass mode.
- No parachute noise, no temperature/pressure-dependent fluid density and no
  custom tank geometries.
- No plotting, KML/CSV export beyond the JSON/CSV outputs described here.
- Scattered-table air-brake and generic-surface coefficients are not supported;
  constants, linear forms and Rust callables are.

The full comparison with RocketPy is in [features.md](features.md); planned
work is in [status.md](status.md).
