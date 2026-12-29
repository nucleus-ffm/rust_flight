//! Builds environment, motor, rocket and flight from the shared scenario
//! JSON format (the same files are consumed by `verify/run_rocketpy.py`).

use crate::aero::{Airfoil, GenericCoefficients, LinearGenericCoefficients, SurfaceConfig};
use crate::control::{AirBrakes, Coeff2, Coeff7, Controller};
use crate::corrections::Corrections;
use crate::environment::{
    Atmosphere, Datum, Environment, EnvironmentConfig, Gravity, ProfileSource,
};
use crate::flight::{EquationsOfMotion, FlightConfig};
use crate::function::{Extrap, Interp};
use crate::motor::{Grains, Motor, MotorConfig, MotorKind, PositionedTank, ThrustSource};
use crate::ode::Method;
use crate::rocket::{DragSource, Parachute, Rocket, RocketConfig, Trigger};
use crate::tank::{GeometryConfig, TankConfig, TankInput, TankKind};
use serde_json::Value;

fn f(v: &Value, key: &str) -> f64 {
    v.get(key)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("missing number '{key}'"))
}

fn f_or(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(default)
}

fn opt_f(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(Value::as_f64)
}

fn s_or<'a>(v: &'a Value, key: &str, default: &'a str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or(default)
}

fn points(v: &Value) -> Vec<(f64, f64)> {
    v.as_array()
        .expect("expected list of points")
        .iter()
        .map(|p| {
            let a = p.as_array().expect("point must be a list");
            (a[0].as_f64().unwrap(), a[1].as_f64().unwrap())
        })
        .collect()
}

fn profile(v: Option<&Value>) -> Option<ProfileSource> {
    match v {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => Some(ProfileSource::Constant(n.as_f64().unwrap())),
        Some(arr @ Value::Array(_)) => Some(ProfileSource::Points(points(arr))),
        Some(other) => panic!("unsupported profile source: {other}"),
    }
}

pub fn environment_config(spec: &Value) -> EnvironmentConfig {
    let gravity = match spec.get("gravity") {
        None | Some(Value::Null) => Gravity::Somigliana,
        Some(Value::Number(n)) => Gravity::Constant(n.as_f64().unwrap()),
        Some(arr @ Value::Array(_)) => Gravity::Points(points(arr)),
        Some(other) => panic!("unsupported gravity: {other}"),
    };
    let atm = spec.get("atmosphere");
    let atmosphere = match atm
        .and_then(|a| a.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("standard_atmosphere")
    {
        "standard_atmosphere" => Atmosphere::Standard,
        "custom_atmosphere" => {
            let a = atm.unwrap();
            Atmosphere::Custom {
                pressure: profile(a.get("pressure")),
                temperature: profile(a.get("temperature")),
                wind_u: profile(a.get("wind_u")).unwrap_or(ProfileSource::Constant(0.0)),
                wind_v: profile(a.get("wind_v")).unwrap_or(ProfileSource::Constant(0.0)),
            }
        }
        other => panic!("unsupported atmosphere type {other}"),
    };
    EnvironmentConfig {
        gravity,
        latitude: f_or(spec, "latitude", 0.0),
        longitude: f_or(spec, "longitude", 0.0),
        elevation: f_or(spec, "elevation", 0.0),
        datum: Datum::parse(s_or(spec, "datum", "SIRGAS2000")),
        max_expected_height: f_or(spec, "max_expected_height", 80000.0),
        atmosphere,
    }
}

fn burn_time(v: Option<&Value>) -> Option<(f64, f64)> {
    match v {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => Some((0.0, n.as_f64().unwrap())),
        Some(Value::Array(a)) if a.len() == 2 => {
            Some((a[0].as_f64().unwrap(), a[1].as_f64().unwrap()))
        }
        Some(Value::Array(a)) if a.len() == 1 => Some((0.0, a[0].as_f64().unwrap())),
        Some(other) => panic!("unsupported burn_time {other}"),
    }
}

fn tank_input(v: &Value) -> TankInput {
    match v {
        Value::Number(n) => TankInput::Constant(n.as_f64().unwrap()),
        arr @ Value::Array(_) => TankInput::Points(points(arr)),
        other => panic!("unsupported tank input {other}"),
    }
}

/// Tank description (see `tests/data/tank_cases.json` for the format).
pub fn tank_config(spec: &Value) -> TankConfig {
    let g = &spec["geometry"];
    let geometry = match s_or(g, "type", "cylindrical") {
        "cylindrical" => GeometryConfig::Cylindrical {
            radius: f(g, "radius"),
            height: f(g, "height"),
            spherical_caps: g
                .get("spherical_caps")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        },
        "spherical" => GeometryConfig::Spherical {
            radius: f(g, "radius"),
        },
        other => panic!("unsupported tank geometry {other}"),
    };
    let flux_time = match &spec["flux_time"] {
        Value::Number(n) => (0.0, n.as_f64().unwrap()),
        Value::Array(a) => (a[0].as_f64().unwrap(), a[1].as_f64().unwrap()),
        other => panic!("unsupported flux_time {other}"),
    };
    let kind = match s_or(spec, "type", "mass_flow_rate") {
        "mass_flow_rate" => TankKind::MassFlowRate {
            initial_liquid_mass: f(spec, "initial_liquid_mass"),
            initial_gas_mass: f(spec, "initial_gas_mass"),
            liquid_mass_flow_rate_in: tank_input(&spec["liquid_mass_flow_rate_in"]),
            gas_mass_flow_rate_in: tank_input(&spec["gas_mass_flow_rate_in"]),
            liquid_mass_flow_rate_out: tank_input(&spec["liquid_mass_flow_rate_out"]),
            gas_mass_flow_rate_out: tank_input(&spec["gas_mass_flow_rate_out"]),
        },
        "mass" => TankKind::Mass {
            liquid_mass: tank_input(&spec["liquid_mass"]),
            gas_mass: tank_input(&spec["gas_mass"]),
        },
        "level" => TankKind::Level {
            liquid_height: tank_input(&spec["liquid_height"]),
        },
        "ullage" => TankKind::Ullage {
            ullage: tank_input(&spec["ullage"]),
        },
        other => panic!("unsupported tank type {other}"),
    };
    let discretize = match spec.get("discretize") {
        None => Some(100),
        Some(Value::Null) => None,
        Some(v) => match v.as_u64().expect("discretize must be an integer or null") {
            0 => None, // TOML has no null
            n => Some(n as usize),
        },
    };
    TankConfig {
        name: s_or(spec, "name", "Tank").to_string(),
        geometry,
        flux_time,
        liquid_density: f(spec, "liquid_density"),
        gas_density: f(spec, "gas_density"),
        discretize,
        inputs_discretized: spec
            .get("inputs_discretized")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        kind,
    }
}

pub fn motor_config(spec: &Value) -> MotorConfig {
    let thrust_source = match spec.get("thrust_source").expect("thrust_source") {
        Value::String(s) if s.to_lowercase().ends_with(".csv") => ThrustSource::CsvFile(s.clone()),
        Value::String(s) => ThrustSource::EngFile(s.clone()),
        Value::Number(n) => ThrustSource::Constant(n.as_f64().unwrap()),
        arr @ Value::Array(_) => ThrustSource::Points(points(arr)),
        // RocketPy's final (already discretized and clipped) thrust curve
        t @ Value::Object(_) if t.get("final").and_then(Value::as_bool).unwrap_or(false) => {
            let (interp, _) = table_methods(t, Interp::Linear, Extrap::Zero);
            ThrustSource::Final {
                points: points(&t["points"]),
                interp,
            }
        }
        t @ Value::Object(_) => ThrustSource::Points(points(&t["points"])),
        other => panic!("unsupported thrust_source {other}"),
    };
    let grains = |radial_default: bool| Grains {
        grain_number: f(spec, "grain_number") as usize,
        grain_density: f(spec, "grain_density"),
        grain_outer_radius: f(spec, "grain_outer_radius"),
        grain_initial_inner_radius: f(spec, "grain_initial_inner_radius"),
        grain_initial_height: f(spec, "grain_initial_height"),
        grain_separation: f(spec, "grain_separation"),
        grains_center_of_mass_position: f(spec, "grains_center_of_mass_position"),
        throat_radius: f_or(spec, "throat_radius", 0.01),
        only_radial_burn: spec
            .get("only_radial_burn")
            .and_then(Value::as_bool)
            .unwrap_or(radial_default),
    };
    let tanks = || -> Vec<PositionedTank> {
        spec.get("tanks")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|t| PositionedTank {
                        tank: tank_config(&t["tank"]),
                        position: f(t, "position"),
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let initial_mass_tank_count = spec
        .get("initial_mass_tank_count")
        .and_then(Value::as_u64)
        .map(|v| v as usize);
    let csys = match s_or(
        spec,
        "coordinate_system_orientation",
        "nozzle_to_combustion_chamber",
    ) {
        "nozzle_to_combustion_chamber" => 1.0,
        "combustion_chamber_to_nozzle" => -1.0,
        other => panic!("invalid motor orientation {other}"),
    };
    let dry_inertia: Vec<f64> = spec
        .get("dry_inertia")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(|v| v.as_f64().unwrap()).collect())
        .unwrap_or_else(|| vec![0.0, 0.0, 0.0]);
    let kind = match spec
        .get("type")
        .and_then(Value::as_str)
        .expect("motor type")
    {
        "generic" => MotorKind::Generic {
            chamber_radius: f(spec, "chamber_radius"),
            chamber_height: f(spec, "chamber_height"),
            chamber_position: f(spec, "chamber_position"),
            propellant_initial_mass: f(spec, "propellant_initial_mass"),
        },
        "solid" => MotorKind::Solid {
            grain_number: f(spec, "grain_number") as usize,
            grain_density: f(spec, "grain_density"),
            grain_outer_radius: f(spec, "grain_outer_radius"),
            grain_initial_inner_radius: f(spec, "grain_initial_inner_radius"),
            grain_initial_height: f(spec, "grain_initial_height"),
            grain_separation: f(spec, "grain_separation"),
            grains_center_of_mass_position: f(spec, "grains_center_of_mass_position"),
            throat_radius: f_or(spec, "throat_radius", 0.01),
            only_radial_burn: spec
                .get("only_radial_burn")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        },
        "liquid" => MotorKind::Liquid {
            tanks: tanks(),
            initial_mass_tank_count,
        },
        "hybrid" => MotorKind::Hybrid {
            grains: grains(true),
            tanks: tanks(),
            initial_mass_tank_count,
        },
        other => panic!("unsupported motor type {other}"),
    };
    let is_generic = matches!(kind, MotorKind::Generic { .. });
    MotorConfig {
        thrust_source,
        dry_mass: if is_generic {
            Some(f_or(spec, "dry_mass", 0.0))
        } else {
            opt_f(spec, "dry_mass")
        },
        dry_inertia,
        nozzle_radius: f(spec, "nozzle_radius"),
        center_of_dry_mass_position: opt_f(spec, "center_of_dry_mass_position"),
        nozzle_position: f_or(spec, "nozzle_position", 0.0),
        burn_time: burn_time(spec.get("burn_time")),
        interpolation: Interp::parse(s_or(spec, "interpolation_method", "linear")),
        csys,
        reference_pressure: opt_f(spec, "reference_pressure"),
        kind,
    }
}

fn drag(v: &Value) -> DragSource {
    match v {
        Value::Number(n) => DragSource::Constant(n.as_f64().unwrap()),
        Value::String(s) if s.to_lowercase().ends_with(".csv") => DragSource::CsvFile(s.clone()),
        arr @ Value::Array(_) => DragSource::Points(points(arr)),
        t @ Value::Object(_) => {
            let (interp, extrap) = table_methods(t, Interp::Spline, Extrap::Constant);
            DragSource::Table {
                points: points(&t["points"]),
                interp,
                extrap,
            }
        }
        other => panic!("unsupported drag input {other}"),
    }
}

/// `f(deployment_level, mach)`: a number, or `{"linear": [a0, a1, a2]}`.
fn coeff2(v: &Value) -> Coeff2 {
    match v {
        Value::Number(n) => Coeff2::Constant(n.as_f64().unwrap()),
        t @ Value::Object(_) => {
            let a = t["linear"]
                .as_array()
                .unwrap_or_else(|| panic!("air-brake curve: expected {{linear: [a0, a1, a2]}}"));
            assert_eq!(a.len(), 3, "air-brake linear curve needs 3 coefficients");
            Coeff2::Linear([
                a[0].as_f64().unwrap(),
                a[1].as_f64().unwrap(),
                a[2].as_f64().unwrap(),
            ])
        }
        other => panic!("unsupported air-brake drag coefficient curve {other}"),
    }
}

/// `f(alpha, beta, mach, reynolds, pitch_rate, yaw_rate, roll_rate)`: a number,
/// or `{"linear": [a0, ..., a7]}`.
fn coeff7(v: &Value) -> Coeff7 {
    match v {
        Value::Number(n) => Coeff7::Constant(n.as_f64().unwrap()),
        t @ Value::Object(_) => {
            let a = t["linear"]
                .as_array()
                .unwrap_or_else(|| panic!("coefficient: expected {{linear: [a0, ..., a7]}}"));
            assert_eq!(a.len(), 8, "linear coefficient needs 8 values");
            let mut c = [0.0; 8];
            for (i, x) in a.iter().enumerate() {
                c[i] = x.as_f64().unwrap();
            }
            Coeff7::Linear(c)
        }
        other => panic!("unsupported coefficient {other}"),
    }
}

fn generic_coefficients(v: &Value) -> GenericCoefficients {
    let get = |k: &str| v.get(k).map(coeff7).unwrap_or(Coeff7::Constant(0.0));
    GenericCoefficients {
        c_l: get("cL"),
        c_q: get("cQ"),
        c_d: get("cD"),
        c_m: get("cm"),
        c_n: get("cn"),
        c_l_roll: get("cl"),
    }
}

fn linear_generic_coefficients(v: &Value) -> LinearGenericCoefficients {
    let default = || std::array::from_fn(|_| Coeff7::Constant(0.0));
    let set = |name: &str| {
        let mut c = default();
        for (i, suffix) in ["0", "alpha", "beta", "p", "q", "r"].iter().enumerate() {
            let key = format!("{name}_{suffix}");
            if let Some(x) = v.get(&key) {
                c[i] = coeff7(x);
            }
        }
        c
    };
    LinearGenericCoefficients {
        c_l: set("cL"),
        c_q: set("cQ"),
        c_d: set("cD"),
        c_m: set("cm"),
        c_n: set("cn"),
        c_l_roll: set("cl"),
    }
}

/// Controller functions of the verification harness; each type has a twin in
/// `verify/run_rocketpy.py` with the same Python signature and arithmetic.
fn controller(v: &Value) -> Controller {
    let name = s_or(v, "name", "Controller").to_string();
    let sampling_rate = opt_f(v, "sampling_rate");
    let initial = v
        .get("initial_observed_variables")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(|x| x.as_f64().unwrap()).collect());
    let index = f_or(v, "index", 0.0) as usize;
    match s_or(v, "type", "none") {
        // level = clamp((z - start) / (end - start), 0, 1)
        "altitude" => {
            let (start, end) = (f(v, "start"), f(v, "end"));
            Controller::new(name, sampling_rate, initial, move |ctx| {
                let level = ((ctx.state[2] - start) / (end - start)).clamp(0.0, 1.0);
                ctx.air_brakes[index].set_deployment_level(level);
                Some(vec![ctx.time, level])
            })
        }
        // level = clamp((vz - vmin) / (vmax - vmin), 0, 1)
        "velocity" => {
            let (vmin, vmax) = (f(v, "vmin"), f(v, "vmax"));
            Controller::new(name, sampling_rate, initial, move |ctx| {
                let level = ((ctx.state[5] - vmin) / (vmax - vmin)).clamp(0.0, 1.0);
                ctx.air_brakes[index].set_deployment_level(level);
                Some(vec![ctx.time, level])
            })
        }
        other => panic!("unsupported controller type {other}"),
    }
}

fn surface(v: &Value) -> SurfaceConfig {
    let name = |d: &str| s_or(v, "name", d).to_string();
    // airfoil = [source, "degrees" | "radians"]; source: CSV path or points
    let airfoil = v.get("airfoil").filter(|a| !a.is_null()).map(|a| {
        let pts = match &a[0] {
            Value::String(path) => crate::function::load_csv_points(path),
            pts @ Value::Array(_) => points(pts),
            other => panic!("unsupported airfoil source {other}"),
        };
        let unit = a.get(1).and_then(Value::as_str).unwrap_or("radians");
        Airfoil {
            points: pts,
            degrees: unit == "degrees",
        }
    });
    match v.get("type").and_then(Value::as_str).expect("surface type") {
        "nose" => {
            SurfaceConfig::NoseCone {
                length: f(v, "length"),
                kind: s_or(v, "kind", "ogive").to_string(),
                position: f(v, "position"),
                base_radius: opt_f(v, "base_radius"),
                // Rocket.add_nose passes bluffness=0 by default
                bluffness: Some(f_or(v, "bluffness", 0.0)),
                power: opt_f(v, "power"),
                name: name("Nose Cone"),
            }
        }
        "trapezoidal_fins" => SurfaceConfig::TrapezoidalFins {
            n: f(v, "n") as usize,
            root_chord: f(v, "root_chord"),
            tip_chord: f(v, "tip_chord"),
            span: f(v, "span"),
            position: f(v, "position"),
            cant_angle: f_or(v, "cant_angle", 0.0),
            sweep_length: opt_f(v, "sweep_length"),
            sweep_angle: opt_f(v, "sweep_angle"),
            radius: opt_f(v, "radius"),
            airfoil: airfoil.clone(),
            name: name("Fins"),
        },
        "elliptical_fins" => SurfaceConfig::EllipticalFins {
            n: f(v, "n") as usize,
            root_chord: f(v, "root_chord"),
            span: f(v, "span"),
            position: f(v, "position"),
            cant_angle: f_or(v, "cant_angle", 0.0),
            radius: opt_f(v, "radius"),
            airfoil: airfoil.clone(),
            name: name("Fins"),
        },
        "free_form_fins" => SurfaceConfig::FreeFormFins {
            n: f(v, "n") as usize,
            shape_points: points(&v["shape_points"]),
            position: f(v, "position"),
            cant_angle: f_or(v, "cant_angle", 0.0),
            radius: opt_f(v, "radius"),
            airfoil: airfoil.clone(),
            name: name("Fins"),
        },
        "tail" => SurfaceConfig::Tail {
            top_radius: f(v, "top_radius"),
            bottom_radius: f(v, "bottom_radius"),
            length: f(v, "length"),
            position: f(v, "position"),
            radius: opt_f(v, "radius"),
            name: name("Tail"),
        },
        "generic_surface" => SurfaceConfig::GenericSurface {
            reference_area: f(v, "reference_area"),
            reference_length: f(v, "reference_length"),
            coefficients: generic_coefficients(&v["coefficients"]),
            center_of_pressure: center_of_pressure(v),
            position: f(v, "position"),
            name: name("Generic Surface"),
        },
        "linear_generic_surface" => SurfaceConfig::LinearGenericSurface {
            reference_area: f(v, "reference_area"),
            reference_length: f(v, "reference_length"),
            coefficients: linear_generic_coefficients(&v["coefficients"]),
            center_of_pressure: center_of_pressure(v),
            position: f(v, "position"),
            name: name("Generic Linear Surface"),
        },
        other => panic!("unsupported surface type {other}"),
    }
}

/// Build the rocket in the same order as `verify/run_rocketpy.py`.
pub fn build_rocket(spec: &Value, motor: Motor) -> Rocket {
    build_rocket_with(spec, motor, Corrections::rocketpy())
}

pub fn build_rocket_with(spec: &Value, motor: Motor, corr: Corrections) -> Rocket {
    let csys = match s_or(spec, "coordinate_system_orientation", "tail_to_nose") {
        "tail_to_nose" => 1.0,
        "nose_to_tail" => -1.0,
        other => panic!("invalid rocket orientation {other}"),
    };
    let cfg = RocketConfig {
        radius: f(spec, "radius"),
        mass: f(spec, "mass"),
        inertia: spec["inertia"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect(),
        power_off_drag: drag(&spec["power_off_drag"]),
        power_on_drag: drag(&spec["power_on_drag"]),
        center_of_mass_without_motor: f(spec, "center_of_mass_without_motor"),
        csys,
    };
    let mut rocket = Rocket::new(&cfg, motor, f(spec, "motor_position"));
    rocket.corrections = corr;
    if let Some(rb) = spec.get("rail_buttons") {
        rocket.set_rail_buttons(
            f(rb, "upper_button_position"),
            f(rb, "lower_button_position"),
            f_or(rb, "angular_position", 45.0),
        );
    }
    if let Some(surfs) = spec.get("surfaces").and_then(Value::as_array) {
        for s in surfs {
            rocket.add_surface(&surface(s));
        }
    }
    if let Some(chutes) = spec.get("parachutes").and_then(Value::as_array) {
        for p in chutes {
            let trigger = match &p["trigger"] {
                Value::String(s) if s.to_lowercase() == "apogee" => Trigger::Apogee,
                Value::Number(n) => Trigger::Height(n.as_f64().unwrap()),
                spec @ Value::Object(_) => custom_trigger(spec),
                other => panic!("unsupported trigger {other}"),
            };
            rocket.add_parachute(Parachute::new(
                p["name"].as_str().unwrap(),
                f(p, "cd_s"),
                trigger,
                f_or(p, "sampling_rate", 100.0),
                f_or(p, "lag", 0.0),
                opt_f(p, "radius"),
                opt_f(p, "height"),
                f_or(p, "porosity", 0.0432),
                f_or(p, "drag_coefficient", 1.4),
            ));
        }
    }
    if let Some(brakes) = spec.get("air_brakes").and_then(Value::as_array) {
        for b in brakes {
            let air_brakes = AirBrakes::new(
                s_or(b, "name", "AirBrakes"),
                coeff2(&b["drag_coefficient_curve"]),
                opt_f(b, "reference_area"),
                b.get("clamp").and_then(Value::as_bool).unwrap_or(true),
                b.get("override_rocket_drag")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                f_or(b, "deployment_level", 0.0),
            );
            rocket.add_air_brakes(air_brakes, controller(&b["controller"]));
        }
    }
    let pair = |key: &str| {
        spec.get(key)
            .and_then(Value::as_array)
            .map(|a| (a[0].as_f64().unwrap(), a[1].as_f64().unwrap()))
    };
    if let Some((x, y)) = pair("cm_eccentricity") {
        rocket.add_cm_eccentricity(x, y);
    }
    if let Some((x, y)) = pair("cp_eccentricity") {
        rocket.add_cp_eccentricity(x, y);
    }
    if let Some((x, y)) = pair("thrust_eccentricity") {
        rocket.add_thrust_eccentricity(x, y);
    }
    rocket
}

fn center_of_pressure(v: &Value) -> [f64; 3] {
    match v.get("center_of_pressure") {
        None | Some(Value::Null) => [0.0, 0.0, 0.0],
        Some(a) => {
            let a = a.as_array().expect("center_of_pressure must be [x, y, z]");
            [
                a[0].as_f64().unwrap(),
                a[1].as_f64().unwrap(),
                a[2].as_f64().unwrap(),
            ]
        }
    }
}

/// Custom (callable) parachute triggers of the verification harness. Each
/// type has a twin in `verify/run_rocketpy.py::custom_trigger` with the same
/// Python signature, so the RocketPy wrapper passes the same arguments.
fn custom_trigger(spec: &Value) -> Trigger {
    match spec
        .get("type")
        .and_then(Value::as_str)
        .expect("custom trigger type")
    {
        // def trigger(p, h, y): return y[5] < vz and h < height
        "descent_rate" => {
            let (vz, height) = (f(spec, "vz"), f(spec, "height"));
            Trigger::custom(false, move |i| i.state[5] < vz && i.height < height)
        }
        // def trigger(p, h, y, sensors): return y[5] < 0 and p > pressure
        "pressure" => {
            let pressure = f(spec, "pressure");
            Trigger::custom(false, move |i| i.state[5] < 0.0 && i.pressure > pressure)
        }
        // def trigger(p, h, y, u_dot): return y[5] < 0 and u_dot[5] > az
        "acceleration" => {
            let az = f(spec, "az");
            Trigger::custom(true, move |i| {
                i.state[5] < 0.0 && i.u_dot.expect("u_dot")[5] > az
            })
        }
        other => panic!("unsupported custom trigger type {other}"),
    }
}

pub fn flight_config(spec: &Value, solver: Method) -> FlightConfig {
    let d = FlightConfig::default();
    FlightConfig {
        rail_length: f(spec, "rail_length"),
        inclination: f_or(spec, "inclination", d.inclination),
        heading: f_or(spec, "heading", d.heading),
        initial_solution: spec
            .get("initial_solution")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_f64().unwrap()).collect()),
        terminate_on_apogee: spec
            .get("terminate_on_apogee")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        max_time: f_or(spec, "max_time", d.max_time),
        max_time_step: f_or(spec, "max_time_step", f64::INFINITY),
        min_time_step: f_or(spec, "min_time_step", 0.0),
        rtol: f_or(spec, "rtol", d.rtol),
        atol: spec
            .get("atol")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_f64().unwrap()).collect()),
        time_overshoot: spec
            .get("time_overshoot")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        equations_of_motion: match s_or(spec, "equations_of_motion", "standard") {
            "solid_propulsion" => EquationsOfMotion::SolidPropulsion,
            _ => EquationsOfMotion::Standard,
        },
        ode_solver: solver,
        corrections: Corrections::from_value(spec.get("corrections")),
    }
}

pub struct Scenario {
    pub name: String,
    pub env: Environment,
    pub rocket: Rocket,
    pub flight_spec: Value,
}

/// Parse a scenario file: JSON, or TOML (`.toml`, e.g. written by
/// `tools/rocketpy_to_toml.py`) with the same structure.
pub fn parse(path: &str) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    if path.to_lowercase().ends_with(".toml") {
        let t: toml::Value =
            toml::from_str(&text).unwrap_or_else(|e| panic!("invalid scenario TOML {path}: {e}"));
        serde_json::to_value(t).expect("TOML to JSON")
    } else {
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("invalid scenario JSON {path}: {e}"))
    }
}

/// `(interpolation, extrapolation)` of a data table (`{points = [...],
/// interpolation = "linear", extrapolation = "constant"}`).
fn table_methods(v: &Value, interp: Interp, extrap: Extrap) -> (Interp, Extrap) {
    let i = v
        .get("interpolation")
        .and_then(Value::as_str)
        .map(Interp::parse)
        .unwrap_or(interp);
    let e = v
        .get("extrapolation")
        .and_then(Value::as_str)
        .map(Extrap::parse)
        .unwrap_or(extrap);
    (i, e)
}

pub fn load(path: &str) -> Scenario {
    from_value(parse(path))
}

/// Build a scenario from its parsed description. A top-level `corrections`
/// entry (see [`Corrections::from_value`]) applies to every part.
pub fn from_value(v: Value) -> Scenario {
    let corr = Corrections::from_value(v.get("corrections"));
    let env = Environment::with_corrections(&environment_config(&v["environment"]), corr);
    let motor = Motor::with_corrections(&motor_config(&v["motor"]), corr);
    let rocket = build_rocket_with(&v["rocket"], motor, corr);
    let mut flight_spec = v["flight"].clone();
    if let Some(c) = v.get("corrections") {
        flight_spec["corrections"] = c.clone();
    }
    Scenario {
        name: v["name"].as_str().unwrap_or("scenario").to_string(),
        env,
        rocket,
        flight_spec,
    }
}
