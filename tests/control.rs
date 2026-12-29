//! Air brakes, controllers and generic surfaces (bit-exact against RocketPy).
//!
//! Reference values: `verify/run_rocketpy.py` with
//! `OPENBLAS_CORETYPE=Prescott`.

use rust_flight::aero::{AeroSurface, GenericCoefficients, SurfaceConfig};
use rust_flight::control::{AirBrakes, Coeff2, Coeff7, Controller};
use rust_flight::flight::Flight;
use rust_flight::ode::Method;
use rust_flight::scenario;
use serde_json::Value;
use std::rc::Rc;

fn reference(name: &str) -> Value {
    let path = format!("reference/nofma/{name}__LSODA.json");
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}")))
        .unwrap()
}

#[test]
fn airbrakes_sampled_controller_matches_rocketpy() {
    let spec = scenario::from_value(scenario::parse("scenarios/calisto_airbrakes_sampled.json"));
    let flight = Flight::new(
        &spec.rocket,
        &spec.env,
        scenario::flight_config(&spec.flight_spec, Method::LSODA),
    );
    let ref_doc = reference("calisto_airbrakes_sampled");
    let fr = &ref_doc["flight"];
    assert_eq!(
        flight.solution.len(),
        fr["solution"].as_array().unwrap().len(),
        "steps"
    );
    for key in [
        "apogee",
        "apogee_time",
        "x_impact",
        "y_impact",
        "t_final",
        "max_acceleration",
    ] {
        let got = match key {
            "apogee" => flight.apogee,
            "apogee_time" => flight.apogee_time,
            "x_impact" => flight.x_impact,
            "y_impact" => flight.y_impact,
            "t_final" => flight.t_final,
            "max_acceleration" => flight.max_acceleration(),
            _ => unreachable!(),
        };
        let want = fr[key].as_f64().unwrap();
        assert_eq!(got.to_bits(), want.to_bits(), "{key}: {got} vs {want}");
    }
    // Every controller call (time, deployment level), bit for bit.
    let controllers = spec.rocket.controllers.borrow();
    let observed = controllers[0].observed_variables();
    let want = fr["controllers"][0]["observed_variables"]
        .as_array()
        .unwrap();
    assert_eq!(observed.len(), want.len(), "controller calls");
    for (i, (row, w)) in observed.iter().zip(want).enumerate() {
        for (j, x) in row.iter().enumerate() {
            let e = w[j].as_f64().unwrap();
            assert_eq!(x.to_bits(), e.to_bits(), "controller[{i}][{j}]: {x} vs {e}");
        }
    }
    // The deployment level actually changed the trajectory.
    let base = reference("calisto_generic_isa");
    assert!(flight.apogee < base["flight"]["apogee"].as_f64().unwrap() - 100.0);
}

#[test]
fn generic_surfaces_match_rocketpy() {
    let spec = scenario::from_value(scenario::parse("scenarios/generic_surfaces.json"));
    let flight = Flight::new(
        &spec.rocket,
        &spec.env,
        scenario::flight_config(&spec.flight_spec, Method::LSODA),
    );
    let ref_doc = reference("generic_surfaces");
    let fr = &ref_doc["flight"];
    assert_eq!(
        flight.solution.len(),
        fr["solution"].as_array().unwrap().len(),
        "steps"
    );
    for key in ["apogee", "apogee_time", "x_impact", "y_impact", "t_final"] {
        let got = match key {
            "apogee" => flight.apogee,
            "apogee_time" => flight.apogee_time,
            "x_impact" => flight.x_impact,
            "y_impact" => flight.y_impact,
            "t_final" => flight.t_final,
            _ => unreachable!(),
        };
        let want = fr[key].as_f64().unwrap();
        assert_eq!(got.to_bits(), want.to_bits(), "{key}: {got} vs {want}");
    }
    // Generic surfaces are skipped in the Barrowman center of pressure, so the
    // rocket CP is unchanged from the base Calisto.
    let base = reference("calisto_generic_isa");
    assert_eq!(
        spec.rocket.cp_position.get(0.7).to_bits(),
        base["rocket"]["cp_position"][14]
            .as_f64()
            .unwrap()
            .to_bits()
    );
}

#[test]
fn other_airbrake_scenarios_match_rocketpy() {
    for name in [
        "calisto_airbrakes_solid_propulsion",
        "calisto_airbrakes_two",
        "calisto_airbrakes_nodes",
    ] {
        let spec = scenario::from_value(scenario::parse(&format!("scenarios/{name}.json")));
        let flight = Flight::new(
            &spec.rocket,
            &spec.env,
            scenario::flight_config(&spec.flight_spec, Method::LSODA),
        );
        let ref_doc = reference(name);
        let fr = &ref_doc["flight"];
        assert_eq!(
            flight.solution.len(),
            fr["solution"].as_array().unwrap().len(),
            "{name}: steps"
        );
        assert_eq!(
            flight.apogee.to_bits(),
            fr["apogee"].as_f64().unwrap().to_bits(),
            "{name}: apogee"
        );
        let controllers = spec.rocket.controllers.borrow();
        assert_eq!(
            controllers.len(),
            fr["controllers"].as_array().unwrap().len(),
            "{name}: controllers"
        );
        for (c, want) in controllers
            .iter()
            .zip(fr["controllers"].as_array().unwrap())
        {
            let obs = c.observed_variables();
            let w = want["observed_variables"].as_array().unwrap();
            assert_eq!(obs.len(), w.len(), "{name}: controller '{}' calls", c.name);
            for (i, (row, wrow)) in obs.iter().zip(w).enumerate() {
                for (j, x) in row.iter().enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        wrow[j].as_f64().unwrap().to_bits(),
                        "{name}: call[{i}][{j}]"
                    );
                }
            }
        }
    }
}

#[test]
fn generic_surface_rust_callable_coefficients() {
    let coefficients = GenericCoefficients {
        c_l: Coeff7::Callable(Rc::new(|x: [f64; 7]| 2.0 * x[0] + x[2])),
        c_d: Coeff7::Callable(Rc::new(|x: [f64; 7]| 0.1 + x[1] * x[1])),
        ..Default::default()
    };
    let cfg = SurfaceConfig::GenericSurface {
        reference_area: 0.01,
        reference_length: 0.1,
        coefficients,
        center_of_pressure: [0.0, 0.0, 0.2],
        position: 0.5,
        name: "generic".into(),
    };
    let surface = AeroSurface::from_config(&cfg, 0.05);
    let x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];
    let p = surface.coefficient_probe(&x).unwrap();
    assert_eq!(p[0], 2.0 * 0.1 + 0.3);
    assert_eq!(p[1], 0.0); // cQ
    assert_eq!(p[2], 0.1 + 0.2 * 0.2);
    assert_eq!((surface.cpx, surface.cpy, surface.cpz), (0.0, 0.0, 0.2));
}

#[test]
fn airbrakes_without_area_fall_back_to_rocket_area() {
    let mut sc = scenario::from_value(scenario::parse("scenarios/calisto_generic_isa.json"));
    let base_apogee = {
        let f = Flight::new(
            &sc.rocket,
            &sc.env,
            scenario::flight_config(&sc.flight_spec, Method::RK45),
        );
        f.apogee
    };
    // Public field: pushing an AirBrakes with no area must not panic; the
    // rocket cross-section is used, as in RocketPy.
    let brakes = AirBrakes::new("AB", Coeff2::Constant(0.5), None, true, false, 0.5);
    assert_eq!(brakes.reference_area(), None);
    assert_eq!(brakes.reference_area_or(sc.rocket.area), sc.rocket.area);
    sc.rocket.air_brakes.push(brakes);
    let flight = Flight::new(
        &sc.rocket,
        &sc.env,
        scenario::flight_config(&sc.flight_spec, Method::RK45),
    );
    assert!(
        flight.apogee < base_apogee,
        "deployed brakes must change the flight"
    );
}

#[test]
fn airbrakes_api_clamps_and_resets() {
    let brakes = AirBrakes::new("AB", Coeff2::Constant(0.5), Some(0.01), true, false, 0.25);
    assert_eq!(brakes.deployment_level(), 0.25);
    brakes.set_deployment_level(1.7);
    assert_eq!(brakes.deployment_level(), 1.0);
    brakes.set_deployment_level(-0.3);
    assert_eq!(brakes.deployment_level(), 0.0);
    brakes.reset();
    assert_eq!(brakes.deployment_level(), 0.25);

    let unclamped = AirBrakes::new("AB", Coeff2::Constant(0.5), Some(0.01), false, false, 0.0);
    unclamped.set_deployment_level(1.7);
    assert_eq!(unclamped.deployment_level(), 1.7);
}

#[test]
fn rust_controller_closure_changes_the_flight() {
    let mut sc = scenario::from_value(scenario::parse("scenarios/calisto_generic_isa.json"));
    let base_apogee = {
        let f = Flight::new(
            &sc.rocket,
            &sc.env,
            scenario::flight_config(&sc.flight_spec, Method::RK45),
        );
        f.apogee
    };
    let brakes = AirBrakes::new(
        "API brakes",
        Coeff2::Callable(Rc::new(|level: f64, mach: f64| 0.6 * level + 0.05 * mach)),
        None,
        true,
        false,
        0.0,
    );
    let controller = Controller::new("API controller", Some(100.0), None, |ctx| {
        let level = ((ctx.state[2] - 800.0) / 800.0).clamp(0.0, 1.0);
        ctx.air_brakes[0].set_deployment_level(level);
        Some(vec![ctx.time, level])
    });
    sc.rocket.add_air_brakes(brakes, controller);
    let flight = Flight::new(
        &sc.rocket,
        &sc.env,
        scenario::flight_config(&sc.flight_spec, Method::RK45),
    );
    assert_eq!(
        sc.rocket.air_brakes[0].reference_area(),
        Some(sc.rocket.area)
    );
    assert!(
        flight.apogee < base_apogee - 100.0,
        "apogee {} vs base {base_apogee}",
        flight.apogee
    );
    let calls = sc.rocket.controllers.borrow()[0].observed_variables();
    assert!(calls.len() > 100, "{} controller calls", calls.len());
    // observed_variables is full of [time, level] rows
    assert!(calls.iter().all(|r| r.len() == 2));
    assert!(calls.iter().any(|r| r[1] > 0.9));
}
