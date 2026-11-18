//! Builds environment, motor, rocket and flight from the shared scenario
//! JSON format (the same files are consumed by `verify/run_rocketpy.py`).

use crate::aero::SurfaceConfig;
use crate::environment::{Atmosphere, Datum, Environment, EnvironmentConfig, Gravity, ProfileSource};
use crate::flight::{EquationsOfMotion, FlightConfig};
use crate::function::Interp;
use crate::motor::{Motor, MotorConfig, MotorKind, ThrustSource};
use crate::ode::Method;
use crate::rocket::{DragSource, Parachute, Rocket, RocketConfig, Trigger};
use serde_json::Value;

fn f(v: &Value, key: &str) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or_else(|| panic!("missing number '{key}'"))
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
    let atmosphere = match atm.and_then(|a| a.get("type")).and_then(Value::as_str).unwrap_or("standard_atmosphere") {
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
        Some(Value::Array(a)) if a.len() == 2 => Some((a[0].as_f64().unwrap(), a[1].as_f64().unwrap())),
        Some(Value::Array(a)) if a.len() == 1 => Some((0.0, a[0].as_f64().unwrap())),
        Some(other) => panic!("unsupported burn_time {other}"),
    }
}

pub fn motor_config(spec: &Value) -> MotorConfig {
    let thrust_source = match spec.get("thrust_source").expect("thrust_source") {
        Value::String(s) => ThrustSource::EngFile(s.clone()),
        Value::Number(n) => ThrustSource::Constant(n.as_f64().unwrap()),
        arr @ Value::Array(_) => ThrustSource::Points(points(arr)),
        other => panic!("unsupported thrust_source {other}"),
    };
    let csys = match s_or(spec, "coordinate_system_orientation", "nozzle_to_combustion_chamber") {
        "nozzle_to_combustion_chamber" => 1.0,
        "combustion_chamber_to_nozzle" => -1.0,
        other => panic!("invalid motor orientation {other}"),
    };
    let dry_inertia: Vec<f64> = spec
        .get("dry_inertia")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(|v| v.as_f64().unwrap()).collect())
        .unwrap_or_else(|| vec![0.0, 0.0, 0.0]);
    let kind = match spec.get("type").and_then(Value::as_str).expect("motor type") {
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
            only_radial_burn: spec.get("only_radial_burn").and_then(Value::as_bool).unwrap_or(false),
        },
        other => panic!("unsupported motor type {other}"),
    };
    let is_generic = matches!(kind, MotorKind::Generic { .. });
    MotorConfig {
        thrust_source,
        dry_mass: if is_generic { Some(f_or(spec, "dry_mass", 0.0)) } else { opt_f(spec, "dry_mass") },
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
        other => panic!("unsupported drag input {other}"),
    }
}

fn surface(v: &Value) -> SurfaceConfig {
    let name = |d: &str| s_or(v, "name", d).to_string();
    if v.get("airfoil").is_some_and(|a| !a.is_null()) {
        panic!("fin airfoil lift curves are not supported");
    }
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
            name: name("Fins"),
        },
        "elliptical_fins" => SurfaceConfig::EllipticalFins {
            n: f(v, "n") as usize,
            root_chord: f(v, "root_chord"),
            span: f(v, "span"),
            position: f(v, "position"),
            cant_angle: f_or(v, "cant_angle", 0.0),
            radius: opt_f(v, "radius"),
            name: name("Fins"),
        },
        "free_form_fins" => SurfaceConfig::FreeFormFins {
            n: f(v, "n") as usize,
            shape_points: points(&v["shape_points"]),
            position: f(v, "position"),
            cant_angle: f_or(v, "cant_angle", 0.0),
            radius: opt_f(v, "radius"),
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
        other => panic!("unsupported surface type {other}"),
    }
}

/// Build the rocket in the same order as `verify/run_rocketpy.py`.
pub fn build_rocket(spec: &Value, motor: Motor) -> Rocket {
    let csys = match s_or(spec, "coordinate_system_orientation", "tail_to_nose") {
        "tail_to_nose" => 1.0,
        "nose_to_tail" => -1.0,
        other => panic!("invalid rocket orientation {other}"),
    };
    let cfg = RocketConfig {
        radius: f(spec, "radius"),
        mass: f(spec, "mass"),
        inertia: spec["inertia"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect(),
        power_off_drag: drag(&spec["power_off_drag"]),
        power_on_drag: drag(&spec["power_on_drag"]),
        center_of_mass_without_motor: f(spec, "center_of_mass_without_motor"),
        csys,
    };
    let mut rocket = Rocket::new(&cfg, motor, f(spec, "motor_position"));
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
    let pair = |key: &str| spec.get(key).and_then(Value::as_array).map(|a| (a[0].as_f64().unwrap(), a[1].as_f64().unwrap()));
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

/// Custom (callable) parachute triggers of the verification harness. Each
/// type has a twin in `verify/run_rocketpy.py::custom_trigger` with the same
/// Python signature, so the RocketPy wrapper passes the same arguments.
fn custom_trigger(spec: &Value) -> Trigger {
    match spec.get("type").and_then(Value::as_str).expect("custom trigger type") {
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
            Trigger::custom(true, move |i| i.state[5] < 0.0 && i.u_dot.expect("u_dot")[5] > az)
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
        terminate_on_apogee: spec.get("terminate_on_apogee").and_then(Value::as_bool).unwrap_or(false),
        max_time: f_or(spec, "max_time", d.max_time),
        max_time_step: f_or(spec, "max_time_step", f64::INFINITY),
        min_time_step: f_or(spec, "min_time_step", 0.0),
        rtol: f_or(spec, "rtol", d.rtol),
        atol: spec.get("atol").and_then(Value::as_array).map(|a| a.iter().map(|v| v.as_f64().unwrap()).collect()),
        time_overshoot: spec.get("time_overshoot").and_then(Value::as_bool).unwrap_or(true),
        equations_of_motion: match s_or(spec, "equations_of_motion", "standard") {
            "solid_propulsion" => EquationsOfMotion::SolidPropulsion,
            _ => EquationsOfMotion::Standard,
        },
        ode_solver: solver,
    }
}

pub struct Scenario {
    pub name: String,
    pub env: Environment,
    pub rocket: Rocket,
    pub flight_spec: Value,
}

pub fn load(path: &str) -> Scenario {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let v: Value = serde_json::from_str(&text).expect("invalid scenario JSON");
    let env = Environment::new(&environment_config(&v["environment"]));
    let motor = Motor::new(&motor_config(&v["motor"]));
    let rocket = build_rocket(&v["rocket"], motor);
    Scenario { name: v["name"].as_str().unwrap_or("scenario").to_string(), env, rocket, flight_spec: v["flight"].clone() }
}
