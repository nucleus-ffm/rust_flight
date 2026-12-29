//! Monte Carlo dispersion analysis of a scenario (see rust_flight::montecarlo).
//!
//! Usage: montecarlo SCENARIO [--runs N] [--seed S] [--threads T] [--solver NAME]
//!                    [--corrections all|FLAG,...] [--csv OUT.csv] [--dump RUN OUT.json]
//!
//! SCENARIO (.json or .toml) needs a `montecarlo` section (varied inputs).
//! Prints statistics of the main results; `--csv` writes one row per run;
//! `--dump RUN OUT.json` writes the sampled scenario of one run (to re-run it
//! with RocketPy: verify/run_rocketpy.py OUT.json SOLVER).

use rust_flight::montecarlo::{McConfig, OUTPUTS, ellipse, run, sample_scenario, stats};
use rust_flight::ode::Method;
use rust_flight::scenario;
use serde_json::Value;
use std::io::Write;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: montecarlo SCENARIO [--runs N] [--seed S] [--threads T] [--solver NAME] [--corrections all|FLAG,...] [--csv OUT.csv] [--dump RUN OUT.json]"
        );
        std::process::exit(2);
    }
    let opt = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let base = scenario::parse(&args[1]);
    let mut cfg = McConfig::from_value(
        base.get("montecarlo")
            .expect("scenario has no `montecarlo` section"),
    );
    if let Some(n) = opt("--runs") {
        cfg.runs = n.parse().expect("--runs");
    }
    if let Some(s) = opt("--seed") {
        cfg.seed = s.parse().expect("--seed");
    }
    if let Some(i) = args.iter().position(|a| a == "--dump") {
        let run_idx: usize = args[i + 1].parse().expect("--dump RUN");
        let (spec, _) = sample_scenario(&base, &cfg, run_idx);
        std::fs::write(&args[i + 2], serde_json::to_string_pretty(&spec).unwrap()).unwrap();
        println!("wrote run {run_idx} to {}", args[i + 2]);
        return;
    }
    let threads: usize = opt("--threads")
        .map(|t| t.parse().expect("--threads"))
        .unwrap_or(0);
    let solver =
        opt("--solver").map(|s| Method::parse(&s).unwrap_or_else(|| panic!("unknown solver {s}")));
    let corrections = opt("--corrections").map(|c| {
        if c == "all" || c == "rocketpy" {
            Value::from(c)
        } else {
            Value::Object(
                c.split(',')
                    .map(|f| (f.to_string(), Value::Bool(true)))
                    .collect(),
            )
        }
    });
    // check the configuration (paths, scalable values) before starting
    let _ = sample_scenario(&base, &cfg, 0);
    // failed runs are reported in the summary, not as panic messages
    std::panic::set_hook(Box::new(|_| {}));

    let t0 = Instant::now();
    let results = run(&base, &cfg, threads, solver, corrections.as_ref());
    let wall = t0.elapsed().as_secs_f64();
    let ok: Vec<_> = results
        .iter()
        .filter_map(|r| r.outputs.as_ref().ok().map(|o| (r, o)))
        .collect();
    let failed: Vec<_> = results.iter().filter(|r| r.outputs.is_err()).collect();
    let used_threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    };
    println!(
        "{}: {} runs in {:.2} s ({:.1} ms per run, {} threads), {} failed",
        base["name"].as_str().unwrap_or("scenario"),
        cfg.runs,
        wall,
        wall * 1e3 / cfg.runs as f64 * used_threads.min(cfg.runs) as f64,
        used_threads.min(cfg.runs),
        failed.len()
    );
    for r in failed.iter().take(5) {
        println!(
            "  run {} failed: {}",
            r.run,
            r.outputs.as_ref().unwrap_err()
        );
    }
    if ok.is_empty() {
        return;
    }
    println!(
        "{:<30} {:>12} {:>11} {:>12} {:>12} {:>12} {:>12} {:>12}",
        "output", "mean", "std", "min", "p5", "median", "p95", "max"
    );
    for (k, name) in OUTPUTS.iter().enumerate() {
        let vals: Vec<f64> = ok.iter().map(|(_, o)| o[k]).collect();
        let s = stats(&vals);
        println!(
            "{:<30} {:>12.4} {:>11.4} {:>12.4} {:>12.4} {:>12.4} {:>12.4} {:>12.4}",
            name, s[0], s[1], s[2], s[3], s[4], s[5], s[6]
        );
    }
    let xs: Vec<f64> = ok.iter().map(|(_, o)| o[5]).collect();
    let ys: Vec<f64> = ok.iter().map(|(_, o)| o[6]).collect();
    let (mx, my, a, b, ang) = ellipse(&xs, &ys);
    println!(
        "impact point: mean ({mx:.1}, {my:.1}) m, 1-sigma ellipse {a:.1} x {b:.1} m, major axis at {ang:.1} deg from +x (east)"
    );

    if let Some(path) = opt("--csv") {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let mut header = vec!["run".to_string()];
        header.extend(cfg.vary.iter().map(|v| v.path.clone()));
        header.extend(OUTPUTS.iter().map(|s| s.to_string()));
        header.push("parachute_events".into());
        header.push("error".into());
        writeln!(f, "{}", header.join(",")).unwrap();
        for r in &results {
            let mut row = vec![r.run.to_string()];
            row.extend(r.inputs.iter().map(|v| format!("{v:?}")));
            match &r.outputs {
                Ok(o) => {
                    row.extend(o.iter().map(|v| format!("{v:?}")));
                    row.push(
                        r.events
                            .iter()
                            .map(|(t, n)| format!("{n}@{t:?}"))
                            .collect::<Vec<_>>()
                            .join(";"),
                    );
                    row.push(String::new());
                }
                Err(e) => {
                    row.extend(OUTPUTS.iter().map(|_| String::new()));
                    row.push(String::new());
                    row.push(format!("\"{}\"", e.replace('"', "'")));
                }
            }
            writeln!(f, "{}", row.join(",")).unwrap();
        }
        println!("wrote {path}");
    }
}
