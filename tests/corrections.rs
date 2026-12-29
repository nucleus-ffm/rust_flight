//! Opt-in RocketPy corrections.

use rust_flight::corrections::Corrections;
use rust_flight::flight::Flight;
use rust_flight::ode::Method;
use rust_flight::scenario;
use serde_json::{Value, json};

fn scenario_value(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn presets_and_flags() {
    assert_eq!(Corrections::default(), Corrections::rocketpy());
    assert_eq!(Corrections::from_value(None), Corrections::rocketpy());
    assert_eq!(
        Corrections::from_value(Some(&json!("all"))),
        Corrections::all()
    );
    let c = Corrections::from_value(Some(
        &json!({"rail_exit_offset": true, "apogee_root": true}),
    ));
    assert!(c.rail_exit_offset && c.apogee_root && !c.tank_initial_mass);
}

#[test]
#[should_panic(expected = "unknown correction")]
fn unknown_flag_is_rejected() {
    Corrections::from_value(Some(&json!({"no_such_fix": true})));
}

/// docs/known-rocketpy-bugs.md #14: with a thrust curve starting at zero, RK45's
/// dense output dips below vz = 0 on the rail and RocketPy deploys both
/// parachutes there; `no_parachutes_on_rail` prevents that.
#[test]
fn no_parachutes_on_rail() {
    let mut v = scenario_value("scenarios/hybrid_airfoil.json");
    v["motor"]["thrust_source"] = json!("tests/data/hybrid_thrust.csv"); // starts at 0 N
    let fly = |v: Value| {
        let sc = scenario::from_value(v);
        let f = Flight::new(
            &sc.rocket,
            &sc.env,
            scenario::flight_config(&sc.flight_spec, Method::RK45),
        );
        (
            f.out_of_rail_time,
            f.parachute_events.iter().map(|e| e.0).collect::<Vec<_>>(),
            f.apogee,
        )
    };
    let (rail, events, _) = fly(v.clone());
    assert!(
        events.iter().all(|&t| t < rail),
        "RocketPy behaviour: deployments on the rail, got {events:?}"
    );
    v["corrections"] = json!({"no_parachutes_on_rail": true});
    let (rail, events, apogee) = fly(v);
    assert!(
        events.iter().all(|&t| t > rail),
        "corrected: no deployment before rail exit, got {events:?}"
    );
    assert!(apogee > 3000.0);
}

/// Default configuration = exact RocketPy; the corrected run must differ.
#[test]
fn corrections_change_results_only_when_enabled() {
    let v = scenario_value("scenarios/calisto_generic_isa.json");
    let fly = |v: Value| {
        let sc = scenario::from_value(v);
        Flight::new(
            &sc.rocket,
            &sc.env,
            scenario::flight_config(&sc.flight_spec, Method::RK45),
        )
        .apogee
    };
    let base = fly(v.clone());
    let mut explicit = v.clone();
    explicit["corrections"] = json!("rocketpy");
    assert_eq!(base.to_bits(), fly(explicit).to_bits());
    let mut all = v;
    all["corrections"] = json!("all");
    assert_ne!(base.to_bits(), fly(all).to_bits());
}
