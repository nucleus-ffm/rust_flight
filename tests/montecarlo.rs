//! Monte Carlo: deterministic sampling, thread-count independence.

use rust_flight::montecarlo::{McConfig, run, sample_scenario, stats};
use rust_flight::ode::Method;
use rust_flight::scenario;

#[test]
fn sampling_is_deterministic_and_thread_independent() {
    let base = scenario::parse("examples/montecarlo_calisto.toml");
    let mut cfg = McConfig::from_value(&base["montecarlo"]);
    cfg.runs = 6;
    let (a, da) = sample_scenario(&base, &cfg, 3);
    let (b, db) = sample_scenario(&base, &cfg, 3);
    assert_eq!(a, b);
    assert_eq!(da, db);
    assert_ne!(da, sample_scenario(&base, &cfg, 4).1);
    // RK23 keeps the test fast
    let one = run(&base, &cfg, 1, Some(Method::RK23), None);
    let three = run(&base, &cfg, 3, Some(Method::RK23), None);
    for (x, y) in one.iter().zip(&three) {
        assert_eq!(x.run, y.run);
        assert_eq!(x.inputs, y.inputs);
        let (ox, oy) = (x.outputs.as_ref().unwrap(), y.outputs.as_ref().unwrap());
        assert!(ox.iter().zip(oy).all(|(p, q)| p.to_bits() == q.to_bits()));
    }
    // a sampled run is exactly the flight of its sampled scenario
    let (spec, _) = sample_scenario(&base, &cfg, 2);
    let sc = scenario::from_value(spec);
    let f = rust_flight::flight::Flight::new(
        &sc.rocket,
        &sc.env,
        scenario::flight_config(&sc.flight_spec, Method::RK23),
    );
    assert_eq!(
        f.apogee.to_bits(),
        one[2].outputs.as_ref().unwrap()[0].to_bits()
    );
}

#[test]
fn statistics() {
    let s = stats(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(s[0], 3.0);
    assert!((s[1] - 2.5f64.sqrt()).abs() < 1e-15);
    assert_eq!((s[2], s[4], s[6]), (1.0, 3.0, 5.0));
}
