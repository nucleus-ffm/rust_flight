//! Sampling profile of repeated flights (no external profiler needed).
//!
//! Run: cargo run --release --example profile_flight -- SCENARIO [SOLVER] [REPEATS]
//! Writes out/flamegraph.svg and prints the hottest frames.

use rust_flight::flight::Flight;
use rust_flight::ode::Method;
use rust_flight::scenario;
use std::collections::HashMap;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("scenarios/calisto_solid.json");
    let solver = Method::parse(args.get(2).map(String::as_str).unwrap_or("LSODA")).expect("solver");
    let repeats: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(50);
    let sc = scenario::load(path);
    let guard = pprof::ProfilerGuardBuilder::default()
        .frequency(4000)
        .build()
        .unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..repeats {
        let f = Flight::new(
            &sc.rocket,
            &sc.env,
            scenario::flight_config(&sc.flight_spec, solver),
        );
        std::hint::black_box(f.apogee);
    }
    let per = t0.elapsed().as_secs_f64() / repeats as f64;
    let report = guard.report().build().unwrap();
    std::fs::create_dir_all("out").unwrap();
    report
        .flamegraph(std::fs::File::create("out/flamegraph.svg").unwrap())
        .unwrap();
    // self time and inclusive time per function name
    let (mut selft, mut incl, mut total) = (HashMap::new(), HashMap::new(), 0isize);
    for (frames, count) in report.data.iter() {
        total += count;
        let names: Vec<String> = frames
            .frames
            .iter()
            .map(|f| f.first().map(|s| s.name()).unwrap_or_default())
            .collect();
        if let Some(n) = names.first() {
            *selft.entry(n.clone()).or_insert(0isize) += count;
        }
        let mut seen = std::collections::HashSet::new();
        for n in names {
            if seen.insert(n.clone()) {
                *incl.entry(n).or_insert(0isize) += count;
            }
        }
    }
    // callers of libm pow and of the allocator
    let mut callers: HashMap<String, isize> = HashMap::new();
    for (frames, count) in report.data.iter() {
        let names: Vec<String> = frames
            .frames
            .iter()
            .map(|f| f.first().map(|s| s.name()).unwrap_or_default())
            .collect();
        let hot = names.first().map(|n| n.contains("pow")).unwrap_or(false);
        if let Some(c) = names
            .iter()
            .find(|n| !n.contains("pow") && !n.contains("PyPow"))
            .filter(|_| hot)
        {
            *callers.entry(c.clone()).or_insert(0) += count;
        }
    }
    let short = |n: &str| {
        n.replace("rust_flight::", "")
            .chars()
            .take(95)
            .collect::<String>()
    };
    println!(
        "{path} {solver:?}: {:.2} ms per flight, {total} samples",
        per * 1e3
    );
    let mut v: Vec<_> = selft.into_iter().collect();
    v.sort_by_key(|x| -x.1);
    println!("-- self time");
    for (n, c) in v.iter().take(18) {
        println!("{:5.1}%  {}", 100.0 * *c as f64 / total as f64, short(n));
    }
    let mut cv: Vec<_> = callers.into_iter().collect();
    cv.sort_by_key(|x| -x.1);
    println!("-- pow callers");
    for (n, c) in cv.iter().take(12) {
        println!("{:5.1}%  {}", 100.0 * *c as f64 / total as f64, short(n));
    }
    let mut v: Vec<_> = incl.into_iter().collect();
    v.sort_by_key(|x| -x.1);
    println!("-- inclusive");
    for (n, c) in v.iter().take(45) {
        println!("{:5.1}%  {}", 100.0 * *c as f64 / total as f64, short(n));
    }
}
