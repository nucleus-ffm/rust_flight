# Scenario file reference

A scenario describes one rocket flight as data. Rust flight reads JSON
(`.json`) and TOML (`.toml`); both use the same structure. This page lists the
keys understood by `src/scenario.rs`. Parameter names and units follow
RocketPy, so a RocketPy user can transfer values directly.

All physical values are SI (m, kg, s, N, Pa, rad or deg where stated). Relative
paths such as `data/Cesaroni_M1670.eng` are resolved from the process working
directory, not from the scenario file.

## Top level

```toml
name = "my_flight"

[environment]
# ...
[motor]
# ...
[rocket]
# ...
[flight]
# ...

# optional
corrections = "all"

[montecarlo]
# ...
```

| Key | Required | Meaning |
|---|---|---|
| `name` | no | Label used in output (`scenario`); defaults to `"scenario"` |
| `environment` | yes | Atmosphere, gravity and launch site |
| `motor` | yes | Motor and propellant |
| `rocket` | yes | Rocket geometry, mass, surfaces, parachutes |
| `flight` | yes | Launch rail, solver and integration settings |
| `corrections` | no | Opt-in RocketPy bug fixes |
| `montecarlo` | no | Dispersion analysis configuration |

## Environment

```toml
[environment]
latitude = 32.990254        # deg, default 0
longitude = -106.974998     # deg, default 0
elevation = 1400            # m above sea level, default 0
datum = "WGS84"             # default "SIRGAS2000"; also SAD69, NAD83
max_expected_height = 80000 # m, default 80000

# Gravity: omit for Somigliana, a number for constant, or a table of points.
gravity = 9.81
# gravity = [[0, 9.80665], [10000, 9.776]]

[environment.atmosphere]
type = "standard_atmosphere"   # default

# or:
# type = "custom_atmosphere"
# pressure = 101325            # number or [[altitude_m, Pa], ...]
# temperature = 288.15         # number or [[altitude_m, K], ...]
# wind_u = 0                   # number or [[altitude_m, m/s], ...]
# wind_v = 0
```

`wind_u` and `wind_v` default to 0. For `custom_atmosphere`, omitted pressure
or temperature profiles fall back to the ISA model.

## Motor

### Common motor keys

| Key | Required | Meaning |
|---|---|---|
| `type` | yes | `generic`, `solid`, `liquid` or `hybrid` |
| `thrust_source` | yes | `.eng` path, `.csv` path, number, `[[t, N], ...]`, or `{points = [...], final = true}` |
| `dry_mass` | generic: yes; others: no | Motor dry mass |
| `dry_inertia` | no | `[I11, I22, I33]`, default zeros |
| `nozzle_radius` | yes | Nozzle exit radius |
| `center_of_dry_mass_position` | no | Dry CoM position |
| `nozzle_position` | no | Default 0 |
| `burn_time` | no | Number, `[start, end]`, or `[end]` |
| `interpolation_method` | no | `linear` (default), `spline`, `akima`, `pchip`, `polynomial` |
| `coordinate_system_orientation` | no | `nozzle_to_combustion_chamber` (default) or `combustion_chamber_to_nozzle` |
| `reference_pressure` | no | Thrust reference pressure for nozzle correction |

### Generic motor

```toml
[motor]
type = "generic"
chamber_radius = 0.033
chamber_height = 0.6
chamber_position = 0.3
propellant_initial_mass = 2.956
# ... common keys ...
```

### Solid motor

```toml
[motor]
type = "solid"
grain_number = 5
grain_density = 1815
grain_outer_radius = 0.033
grain_initial_inner_radius = 0.015
grain_initial_height = 0.12
grain_separation = 0.005
grains_center_of_mass_position = 0.397
throat_radius = 0.011          # default 0.01
only_radial_burn = false
# ... common keys ...
```

### Liquid and hybrid motors

Both use a `tanks` array. A hybrid also needs the solid grain keys above
(`only_radial_burn` defaults to `true` for hybrids).

```toml
[motor]
type = "hybrid"
# ... common + grain keys ...

[[motor.tanks]]
position = 1.5

[motor.tanks.tank]
type = "mass_flow_rate"
name = "oxidizer"
flux_time = 6.0
liquid_density = 750
gas_density = 1200
initial_liquid_mass = 8.0
initial_gas_mass = 0.0
liquid_mass_flow_rate_in = 0
liquid_mass_flow_rate_out = [[0, 0], [0.9, 1.0], [6.0, 1.4]]
gas_mass_flow_rate_in = 0.05
gas_mass_flow_rate_out = 0
discretize = 100

[motor.tanks.tank.geometry]
type = "cylindrical"
radius = 0.07
height = 1.0
spherical_caps = false
```

`initial_mass_tank_count` is only needed to reproduce RocketPy's cached hybrid
propellant mass bit-for-bit; the converter writes it when required. Normally
omit it.

### Tank keys

| Key | Required | Meaning |
|---|---|---|
| `type` | no | `mass_flow_rate` (default), `mass`, `level`, `ullage` |
| `name` | no | Default `"Tank"` |
| `geometry.type` | no | `cylindrical` (default) or `spherical` |
| `geometry.radius` | yes | Tank radius |
| `geometry.height` | cylindrical: yes | Cylinder height |
| `geometry.spherical_caps` | no | Default `false` |
| `flux_time` | yes | Number or `[start, end]` |
| `liquid_density`, `gas_density` | yes | Constant densities |
| `discretize` | no | Default 100; `0` disables discretisation |
| `inputs_discretized` | no | Default `false` |

Type-specific keys:

| Type | Keys |
|---|---|
| `mass_flow_rate` | `initial_liquid_mass`, `initial_gas_mass`, and `liquid_mass_flow_rate_in/out`, `gas_mass_flow_rate_in/out` (number or `[[t, kg/s], ...]`) |
| `mass` | `liquid_mass`, `gas_mass` (number or `[[t, kg], ...]`) |
| `level` | `liquid_height` (number or `[[t, m], ...]`) |
| `ullage` | `ullage` (number or `[[t, m], ...]`) |

## Rocket

```toml
[rocket]
radius = 0.0635
mass = 14.426                       # without motor
inertia = [6.321, 6.321, 0.034]     # without motor
power_off_drag = "data/powerOffDragCurve.csv"
power_on_drag = "data/powerOnDragCurve.csv"
center_of_mass_without_motor = 0
coordinate_system_orientation = "tail_to_nose"   # or "nose_to_tail"
motor_position = -1.255

[rocket.rail_buttons]
upper_button_position = 0.0818
lower_button_position = -0.618
angular_position = 45

# optional eccentricities, [x, y] in metres
cm_eccentricity = [0, 0]
cp_eccentricity = [0, 0]
thrust_eccentricity = [0, 0]
```

`power_off_drag` and `power_on_drag` accept a number, a CSV path, an array of
`[mach, cd]` pairs, or `{points = [...], interpolation = "...", extrapolation = "..."}`.

## Aerodynamic surfaces

`rocket.surfaces` is an array of tables. Each surface needs a `type`, a
`position` along the rocket axis and, optionally, a `name`.

### Nose cone

```toml
[[rocket.surfaces]]
type = "nose"
length = 0.55829
kind = "vonKarman"      # cone, ogive, vonKarman, parabolic, elliptical, ...
position = 1.278
base_radius = 0.0635    # optional
bluffness = 0.0         # optional, 0..1
power = 0.5             # optional, for the "power" shape
```

### Trapezoidal fins

```toml
[[rocket.surfaces]]
type = "trapezoidal_fins"
n = 4
root_chord = 0.12
tip_chord = 0.06
span = 0.11
position = -1.04956
cant_angle = 0.5
sweep_length = 0.0      # optional (or sweep_angle)
radius = 0.0635         # optional
airfoil = ["data/airfoil.csv", "degrees"]   # optional
```

### Elliptical fins

```toml
[[rocket.surfaces]]
type = "elliptical_fins"
n = 4
root_chord = 0.12
span = 0.11
position = -1.04956
cant_angle = 0.0
radius = 0.0635         # optional
airfoil = ["data/airfoil.csv", "radians"]   # optional
```

### Free-form fins

`shape_points` are `[chordwise x, spanwise y]` pairs, root at `y = 0`.

```toml
[[rocket.surfaces]]
type = "free_form_fins"
n = 3
shape_points = [[0, 0], [0.1, 0], [0.08, 0.05], [0.05, 0.1], [0, 0.1]]
position = -1.0
cant_angle = 0.0
```

### Tail

```toml
[[rocket.surfaces]]
type = "tail"
top_radius = 0.0635
bottom_radius = 0.0435
length = 0.06
position = -1.194656
```

### Generic and linear generic surfaces

`GenericSurface` coefficients may be a number or `{linear = [a0, ..., a7]}`.
The linear form is
`a0 + a1*alpha + a2*beta + a3*mach + a4*reynolds + a5*pitch_rate + a6*yaw_rate + a7*roll_rate`.
Available coefficient names are `cL`, `cQ`, `cD`, `cm`, `cn`, `cl`.

```toml
[[rocket.surfaces]]
type = "generic_surface"
name = "Generic"
reference_area = 0.012668
reference_length = 0.127
center_of_pressure = [0, 0, 0.3]
position = 0.6

[rocket.surfaces.coefficients]
cL = {linear = [0, 2.0, 0.1, 0, 0, 0, 0, 0]}
cD = {linear = [0.05, 0.2, 0, 0, 0, 0, 0, 0]}
cm = {linear = [-0.2, -2.0, 0, 0, 0, 0, 0, 0]}
cQ = 0
cn = 0
cl = 0
```

`linear_generic_surface` uses one coefficient per input:
`cL_0`, `cL_alpha`, `cL_beta`, `cL_p`, `cL_q`, `cL_r`, and likewise for `cQ`,
`cD`, `cm`, `cn` and `cl`. Each value is a number or a linear object as above.

```toml
[[rocket.surfaces]]
type = "linear_generic_surface"
reference_area = 0.012668
reference_length = 0.127
center_of_pressure = [0, 0, -0.2]
position = -0.7

[rocket.surfaces.coefficients]
cL_alpha = 2.0
cL_q = 1.0
cD_0 = 0.05
cD_alpha = 0.1
cm_alpha = -1.5
cm_q = -2.0
```

Airfoils are `[source, unit]` or `[points, unit]`, where the unit is
`"radians"` (default) or `"degrees"`.

## Parachutes

`rocket.parachutes` is an array of tables.

```toml
[[rocket.parachutes]]
name = "Drogue"
cd_s = 1.0
trigger = "apogee"       # or a height in m AGL, or a custom trigger table
sampling_rate = 105      # Hz, default 100
lag = 1.5                # s, default 0
radius = 1.0             # optional
height = 1.2             # optional
porosity = 0.0432        # default 0.0432
drag_coefficient = 1.4   # default 1.4
```

Custom triggers (the data equivalent of a Python trigger function):

```toml
trigger = {type = "descent_rate", vz = -15.0, height = 900.0}
# trigger = {type = "pressure", pressure = 85000.0}
# trigger = {type = "acceleration", az = -9.0}
```

| Type | Fires when |
|---|---|
| `descent_rate` | vertical speed < `vz` and height < `height` |
| `pressure` | descending and pressure > `pressure` |
| `acceleration` | descending and vertical acceleration > `az` |

## Air brakes and controllers

`rocket.air_brakes` is an array of tables. The drag curve can be a number or a
linear form `a0 + a1*deployment_level + a2*mach`.

```toml
[[rocket.air_brakes]]
name = "AirBrakes"
drag_coefficient_curve = {linear = [0.0, 0.6, 0.05]}
reference_area = 0.02       # optional; default rocket cross-section
clamp = true                # default true
override_rocket_drag = false
deployment_level = 0.0

[rocket.air_brakes.controller]
type = "altitude"           # or "velocity"
name = "Altitude controller"
sampling_rate = 50          # Hz; omit or null for continuous control
start = 800                 # altitude controller
end = 1600
# vmin = -100               # velocity controller
# vmax = -20
index = 0                   # air-brake system addressed by the closure
initial_observed_variables = [0.0, 0.0]
```

`sampling_rate = null` (JSON) or omitting it runs the controller after every
solver step. Controller call times and observed values are stored in the output.

## Flight

```toml
[flight]
rail_length = 5.2              # m
inclination = 85               # deg from horizontal
heading = 0                    # deg
ode_solver = "LSODA"           # LSODA, RK45, DOP853, RK23; CLI default LSODA
terminate_on_apogee = false
max_time = 600                 # s
max_time_step = 0.25           # s; omit for unlimited
min_time_step = 0.0
rtol = 1e-6
atol = [1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9]  # optional, 13 values
time_overshoot = true
equations_of_motion = "standard"   # or "solid_propulsion"
initial_solution = [0, 0, 0, 1400, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]  # optional
```

`initial_solution` is `[t, x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3]`.

## Corrections

```toml
corrections = "all"    # or "rocketpy" / "none"

# or individually:
[corrections]
rail_exit_offset = true
tank_initial_mass = true
```

Available flags: `solid_propulsion_omega`, `smooth_r_cm_ddot`,
`rail_exit_offset`, `isa_site_radius`, `cm_eccentricity_cp`, `clip_burn_time`,
`explicit_zero`, `apogee_root`, `rail_power_off_drag`, `bluffness_kind_case`,
`tank_initial_mass`, `no_parachutes_on_rail`.

## Monte Carlo

```toml
[montecarlo]
runs = 1000
seed = 42

[[montecarlo.vary]]
path = "rocket.mass"          # dotted path, [index] for list items
std = 0.5

[[montecarlo.vary]]
path = "rocket.parachutes[0].cd_s"
rel_std = 0.1

[[montecarlo.vary]]
path = "motor.grain_density"
uniform = [1750.0, 1850.0]
# or: half_width = 50.0

[[montecarlo.vary]]
path = "environment.atmosphere.wind_u"
scale_std = 0.3
# or: scale_uniform = [0.8, 1.2]
```

| Distribution | Draw |
|---|---|
| `std` | normal(nominal, std) |
| `rel_std` | normal(nominal, rel_std × \|nominal\|) |
| `uniform` | uniform(low, high) |
| `half_width` | uniform(nominal − w, nominal + w) |
| `scale_std` | value × normal(1, std) |
| `scale_uniform` | value × uniform(low, high) |

Scaling works on a scalar, the second column of a `[[x, y], ...]` table, or
the `points` of a table. A `path` may address any number or table in the
scenario, including values written by the converter.

## Data tables

Where a table with interpolation is accepted, the form is:

```json
{
  "points": [[0, 0], [0.5, 1.0], [1.0, 0.8]],
  "interpolation": "spline",
  "extrapolation": "constant"
}
```

Defaults depend on the field (thrust is linear/zero, drag is spline/constant).
The `data/*.csv` files use two columns (`x,y`) with an optional header.
