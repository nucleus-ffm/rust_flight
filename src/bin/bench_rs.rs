//! Timing harness for `verify/benchmark.py`.
//!
//! Usage: bench_rs scenarios/x.json SOLVER REPEATS
//! Prints JSON: setup time (environment + motor + rocket) and per-run
//! flight times (`Flight::new`, the same span RocketPy's `Flight()` covers).

use rust_flight::flight::Flight;
use rust_flight::ode::Method;
use rust_flight::scenario;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() == 4,
        "usage: bench_rs scenario.json SOLVER REPEATS"
    );
    let solver =
        Method::parse(&args[2]).unwrap_or_else(|| panic!("unsupported solver {}", args[2]));
    let repeats: usize = args[3].parse().expect("REPEATS must be an integer");

    let t0 = Instant::now();
    let sc = scenario::load(&args[1]);
    let setup = t0.elapsed().as_secs_f64();

    let mut runs = Vec::with_capacity(repeats);
    let mut steps = 0;
    for _ in 0..repeats {
        let t0 = Instant::now();
        let flight = Flight::new(
            &sc.rocket,
            &sc.env,
            scenario::flight_config(&sc.flight_spec, solver),
        );
        runs.push(t0.elapsed().as_secs_f64());
        steps = flight.solution.len();
    }
    println!(
        "{}",
        serde_json::json!({"setup_s": setup, "flight_s": runs, "steps": steps})
    );
}
