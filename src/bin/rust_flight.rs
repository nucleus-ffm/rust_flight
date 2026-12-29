//! Runs a scenario with the Rust port and dumps the same fields as
//! `verify/run_rocketpy.py`.
//!
//! Usage: rust_flight SCENARIO SOLVER [out.json]
//! SCENARIO: .json or .toml; SOLVER: LSODA | RK45 | DOP853 | RK23 | auto
//! (`auto` = the scenario's `flight.ode_solver`, default LSODA).
//! Option `--corrections=all|FLAG,FLAG,...`: opt-in fixes (rust_flight::corrections).

use rust_flight::flight::Flight;
use rust_flight::function::{Function, linspace};
use rust_flight::ode::Method;
use rust_flight::scenario;
use serde_json::{Value, json};
use std::time::Instant;

fn sample(f: &Function, xs: &[f64]) -> Vec<f64> {
    xs.iter().map(|&x| f.get(x)).collect()
}

fn main() {
    // `--corrections=all` (or a comma-separated list of flags) switches on
    // fixes for RocketPy quirks, see rust_flight::corrections
    let mut corrections = None;
    let args: Vec<String> = std::env::args()
        .filter(|a| match a.strip_prefix("--corrections=") {
            Some(v) => {
                corrections = Some(v.to_string());
                false
            }
            None => true,
        })
        .collect();
    if args.len() < 3 {
        eprintln!("usage: rust_flight SCENARIO(.json|.toml) SOLVER|auto [out.json]");
        std::process::exit(2);
    }
    let mut spec = scenario::parse(&args[1]);
    if let Some(c) = &corrections {
        spec["corrections"] = if c == "all" || c == "rocketpy" {
            serde_json::Value::String(c.clone())
        } else {
            serde_json::Value::Object(
                c.split(',')
                    .map(|f| (f.to_string(), serde_json::Value::Bool(true)))
                    .collect(),
            )
        };
    }
    let sc = scenario::from_value(spec);
    let solver_name = if args[2] == "auto" {
        sc.flight_spec
            .get("ode_solver")
            .and_then(|v| v.as_str())
            .unwrap_or("LSODA")
            .to_string()
    } else {
        args[2].clone()
    };
    let solver =
        Method::parse(&solver_name).unwrap_or_else(|| panic!("unsupported solver {solver_name}"));
    let (env, rocket) = (&sc.env, &sc.rocket);
    let motor = &rocket.motor;

    let t0 = Instant::now();
    let flight = Flight::new(
        rocket,
        env,
        scenario::flight_config(&sc.flight_spec, solver),
    );
    let wall = t0.elapsed().as_secs_f64();

    let mut hs = linspace(-500.0, 82000.0, 331);
    hs.extend([0.5, 7.3, 123.4].iter().map(|k| env.elevation + k));
    let ps = linspace(500.0, 110000.0, 220);
    let bt = motor.burn_out_time;
    let mut ts = linspace(-0.5, bt + 1.0, 241);
    ts.extend([0.0, bt, bt / 3.0, bt / 7.0]);
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts.dedup();
    let machs = linspace(0.0, 3.0, 61);

    let levels = [0.0, 0.25, 0.5, 0.75, 1.0];
    let air_brakes: Vec<Value> = rocket
        .air_brakes
        .iter()
        .map(|ab| {
            json!({
                "name": ab.name,
                "reference_area": ab.reference_area_or(rocket.area),
                "deployment_levels": levels,
                "drag_coefficient": levels.iter().map(|&level| {
                    machs.iter().map(|&m| ab.drag_coefficient.eval(level, m)).collect::<Vec<_>>()
                }).collect::<Vec<_>>(),
            })
        })
        .collect();
    let controllers: Vec<Value> = rocket
        .controllers
        .borrow()
        .iter()
        .map(|c| {
            json!({
                "name": c.name,
                "sampling_rate": c.sampling_rate,
                "observed_variables": c.observed_variables(),
            })
        })
        .collect();

    let surfaces: Vec<Value> = rocket
        .aerodynamic_surfaces
        .iter()
        .enumerate()
        .map(|(i, (s, pos))| {
            let cp = rocket.surfaces_cp_to_cdm[i];
            let mut d = json!({
                "name": s.name,
                "cpz": s.cpz,
                "position": [pos.x, pos.y, pos.z],
                "cp_to_cdm": [cp.x, cp.y, cp.z],
            });
            let probes = [
                [-0.1, 0.03, 0.7, 1e6, 0.1, -0.2, 0.3],
                [0.15, -0.05, 1.4, 2e6, -0.3, 0.4, -0.2],
            ];
            if let Some(c) = s.coefficient_probe(&probes[0]) {
                d["generic"] = json!(true);
                d["coefficients"] = json!(
                    (0..6)
                        .map(|k| vec![c[k], s.coefficient_probe(&probes[1]).unwrap()[k]])
                        .collect::<Vec<_>>()
                );
            } else {
                d["clalpha"] = json!(sample(&s.clalpha, &machs));
            }
            if let Some(r) = &s.roll {
                d["clf_delta"] = json!(sample(&r.clf_delta, &machs));
                d["cld_omega"] = json!(sample(&r.cld_omega, &machs));
            }
            d
        })
        .collect();

    let (max_speed, max_speed_time) = flight.max_speed();
    let sm = flight.stability_margin();
    let out = json!({
        "scenario": sc.name,
        "solver": solver_name,
        "wall_time_s": wall,
        "env": {
            "heights": hs,
            "pressure": sample(&env.pressure, &hs),
            "temperature": sample(&env.temperature, &hs),
            "density": sample(&env.density, &hs),
            "speed_of_sound": sample(&env.speed_of_sound, &hs),
            "dynamic_viscosity": sample(&env.dynamic_viscosity, &hs),
            "wind_velocity_x": sample(&env.wind_velocity_x, &hs),
            "wind_velocity_y": sample(&env.wind_velocity_y, &hs),
            "gravity": sample(&env.gravity, &hs),
            "pressures": ps,
            "barometric_height": sample(&env.barometric_height, &ps),
            "earth_radius": env.earth_radius,
            "earth_rotation_vector": env.earth_rotation_vector,
        },
        "motor": {
            "times": ts,
            "thrust": sample(&motor.thrust, &ts),
            "total_mass": sample(&motor.total_mass, &ts),
            "propellant_mass": sample(&motor.propellant_mass, &ts),
            "total_mass_flow_rate": sample(&motor.total_mass_flow_rate, &ts),
            "center_of_mass": sample(&motor.center_of_mass, &ts),
            "I_11": sample(&motor.inertia[0], &ts),
            "I_33": sample(&motor.inertia[2], &ts),
            "total_impulse": motor.total_impulse,
            "burn_start_time": motor.burn_start_time,
            "burn_out_time": motor.burn_out_time,
            "propellant_initial_mass": motor.propellant_initial_mass,
        },
        "rocket": {
            "dry_mass": rocket.dry_mass,
            "center_of_dry_mass_position": rocket.center_of_dry_mass_position,
            "dry_I_11": rocket.dry_i[0],
            "dry_I_33": rocket.dry_i[2],
            "nozzle_to_cdm": rocket.nozzle_to_cdm,
            "nozzle_position": rocket.nozzle_position,
            "total_mass": sample(&rocket.total_mass, &ts),
            "center_of_mass": sample(&rocket.center_of_mass, &ts),
            "I_11": sample(&rocket.i[0], &ts),
            "I_33": sample(&rocket.i[2], &ts),
            "com_to_cdm": sample(&rocket.com_to_cdm_function, &ts),
            "static_margin": sample(&rocket.static_margin, &ts),
            "machs": machs,
            "cp_position": sample(&rocket.cp_position, &machs),
            "total_lift_coeff_der": sample(&rocket.total_lift_coeff_der, &machs),
            "power_off_drag": sample(&rocket.power_off_drag, &machs),
            "power_on_drag": sample(&rocket.power_on_drag, &machs),
            "surfaces": surfaces,
            "air_brakes": air_brakes,
        },
        "flight": {
            "solution": flight.solution,
            "out_of_rail_time": flight.out_of_rail_time,
            "out_of_rail_velocity": flight.out_of_rail_velocity(),
            "apogee": flight.apogee,
            "apogee_time": flight.apogee_time,
            "apogee_x": flight.apogee_x,
            "apogee_y": flight.apogee_y,
            "x_impact": flight.x_impact,
            "y_impact": flight.y_impact,
            "impact_velocity": flight.impact_velocity,
            "t_final": flight.t_final,
            "parachute_events": flight.parachute_events.iter().map(|(t, p)| json!([t, rocket.parachutes[*p].name])).collect::<Vec<_>>(),
            "max_speed": max_speed,
            "max_speed_time": max_speed_time,
            "max_mach_number": flight.max_mach_number(),
            "max_acceleration": flight.max_acceleration(),
            "initial_stability_margin": sm.get(flight.time()[0]),
            "out_of_rail_stability_margin": sm.get(flight.out_of_rail_time),
            "max_dynamic_pressure": flight.max_dynamic_pressure(),
            "angle_of_attack_max": flight.max_angle_of_attack(),
            "controllers": controllers,
        },
    });

    let fl = &out["flight"];
    println!(
        "{} [{}] steps={} apogee={:.6} t_ap={:.6} rail_v={:.6} impact=({:.4},{:.4}) t_final={:.6} wall={:.3}s",
        sc.name,
        solver_name,
        flight.solution.len(),
        fl["apogee"].as_f64().unwrap(),
        fl["apogee_time"].as_f64().unwrap(),
        fl["out_of_rail_velocity"].as_f64().unwrap(),
        fl["x_impact"].as_f64().unwrap(),
        fl["y_impact"].as_f64().unwrap(),
        fl["t_final"].as_f64().unwrap(),
        wall
    );
    if let Some(path) = args.get(3) {
        std::fs::write(path, serde_json::to_string(&out).unwrap()).expect("cannot write output");
    }
}
