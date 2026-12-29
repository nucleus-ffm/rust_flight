//! Monte Carlo dispersion analysis: many flights of one scenario with
//! randomly varied inputs, in parallel.
//!
//! The varied inputs are described in the scenario's `montecarlo` section
//! (TOML shown; JSON works the same way):
//!
//! ```toml
//! [montecarlo]
//! runs = 1000
//! seed = 42
//!
//! [[montecarlo.vary]]
//! path = "rocket.mass"                      # dotted path, [i] for list items
//! std = 0.5                                 # normal(nominal, std)
//!
//! [[montecarlo.vary]]
//! path = "rocket.parachutes[0].cd_s"
//! rel_std = 0.1                             # normal(nominal, 0.1 * |nominal|)
//!
//! [[montecarlo.vary]]
//! path = "motor.grain_density"
//! uniform = [1750.0, 1850.0]                # or: half_width = 50.0
//!
//! [[montecarlo.vary]]
//! path = "environment.atmosphere.wind_u"
//! scale_std = 0.2                           # all values (curve y column) x N(1, 0.2)
//! ```
//!
//! `scale_std` / `scale_uniform` multiply a number, the second column of a
//! `[[x, y], ...]` list, or the `points` of a table (`{points = ...}`, e.g.
//! the thrust curves written by the converter).
//!
//! Every run draws its numbers from its own generator seeded by
//! `(seed, run index)`, so results do not depend on the number of threads.
//! Each flight itself is the deterministic, RocketPy-exact simulation; a
//! sampled run can be exported (`sample_scenario`) and re-run with RocketPy.

use crate::flight::Flight;
use crate::ode::Method;
use crate::scenario;
use serde_json::Value;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Distribution of one varied input.
#[derive(Clone, Debug)]
pub enum Dist {
    /// normal(nominal, std)
    Normal { std: f64 },
    /// normal(nominal, rel * |nominal|)
    RelNormal { rel: f64 },
    /// uniform(low, high)
    Uniform { low: f64, high: f64 },
    /// uniform(nominal - w, nominal + w)
    HalfWidth { w: f64 },
    /// value (or curve values) x normal(1, std)
    ScaleNormal { std: f64 },
    /// value (or curve values) x uniform(low, high)
    ScaleUniform { low: f64, high: f64 },
}

#[derive(Clone, Debug)]
pub struct Vary {
    pub path: String,
    pub dist: Dist,
}

#[derive(Clone, Debug)]
pub struct McConfig {
    pub runs: usize,
    pub seed: u64,
    pub vary: Vec<Vary>,
}

impl McConfig {
    /// From a scenario's `montecarlo` section.
    pub fn from_value(v: &Value) -> McConfig {
        let num = |x: &Value, k: &str| x.get(k).and_then(Value::as_f64);
        let pair = |x: &Value, k: &str| {
            x.get(k)
                .and_then(Value::as_array)
                .map(|a| (a[0].as_f64().unwrap(), a[1].as_f64().unwrap()))
        };
        let vary = v
            .get("vary")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|e| {
                        let path = e["path"].as_str().expect("vary.path").to_string();
                        let dist = if let Some(s) = num(e, "std") {
                            Dist::Normal { std: s }
                        } else if let Some(r) = num(e, "rel_std") {
                            Dist::RelNormal { rel: r }
                        } else if let Some((low, high)) = pair(e, "uniform") {
                            Dist::Uniform { low, high }
                        } else if let Some(w) = num(e, "half_width") {
                            Dist::HalfWidth { w }
                        } else if let Some(s) = num(e, "scale_std") {
                            Dist::ScaleNormal { std: s }
                        } else if let Some((low, high)) = pair(e, "scale_uniform") {
                            Dist::ScaleUniform { low, high }
                        } else {
                            panic!("vary {path}: give std, rel_std, uniform, half_width, scale_std or scale_uniform")
                        };
                        Vary { path, dist }
                    })
                    .collect()
            })
            .unwrap_or_default();
        McConfig {
            runs: v.get("runs").and_then(Value::as_u64).unwrap_or(100) as usize,
            seed: v.get("seed").and_then(Value::as_u64).unwrap_or(1),
            vary,
        }
    }
}

// ------------------------------------------------------------------ RNG
/// xoshiro256** seeded with SplitMix64 (deterministic, no dependencies).
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64, stream: u64) -> Rng {
        let mut x = seed ^ stream.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Rng {
            s: [next(), next(), next(), next()],
        }
    }

    fn next_u64(&mut self) -> u64 {
        let r = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }

    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ------------------------------------------------------------ sampling
fn path_mut<'a>(root: &'a mut Value, path: &str) -> &'a mut Value {
    let mut cur = root;
    for seg in path.split('.') {
        let (key, idx) = match seg.find('[') {
            Some(b) => (
                &seg[..b],
                Some(
                    seg[b + 1..seg.len() - 1]
                        .parse::<usize>()
                        .expect("bad [index] in path"),
                ),
            ),
            None => (seg, None),
        };
        if !key.is_empty() {
            cur = cur
                .get_mut(key)
                .unwrap_or_else(|| panic!("montecarlo: path {path}: no '{key}'"));
        }
        if let Some(i) = idx {
            cur = cur
                .get_mut(i)
                .unwrap_or_else(|| panic!("montecarlo: path {path}: no item {i}"));
        }
    }
    cur
}

fn scale_value(v: &mut Value, k: f64, path: &str) {
    match v {
        Value::Number(n) => *v = Value::from(n.as_f64().unwrap() * k),
        Value::Array(rows) => {
            for r in rows {
                let y = r[1]
                    .as_f64()
                    .unwrap_or_else(|| panic!("montecarlo: {path}: expected [[x, y], ...]"));
                r[1] = Value::from(y * k);
            }
        }
        Value::Object(m) if m.contains_key("points") => {
            scale_value(m.get_mut("points").unwrap(), k, path)
        }
        // a data file: load it into an equivalent table first (CSV drag
        // curves: linear / constant, like the file input; CSV/.eng thrust
        // curves: points with the motor's interpolation)
        Value::String(file)
            if file.to_lowercase().ends_with(".csv") || file.to_lowercase().ends_with(".eng") =>
        {
            let pts = if file.to_lowercase().ends_with(".csv") {
                crate::function::load_csv_points(file)
            } else {
                crate::motor::import_eng(file).1
            };
            let mut table = serde_json::json!({
                "points": pts.iter().map(|(x, y)| vec![*x, *y]).collect::<Vec<_>>(),
                "interpolation": "linear",
                "extrapolation": "constant",
            });
            scale_value(&mut table, k, path);
            *v = table;
        }
        other => panic!("montecarlo: {path}: cannot scale {other}"),
    }
}

/// Scenario of run `run`: the base scenario with every `vary` entry
/// sampled. Returns the scenario and the sampled values (the drawn value,
/// or the scale factor for `scale_*`).
pub fn sample_scenario(base: &Value, cfg: &McConfig, run: usize) -> (Value, Vec<f64>) {
    let mut v = base.clone();
    if let Some(o) = v.as_object_mut() {
        o.remove("montecarlo");
    }
    let mut rng = Rng::new(cfg.seed, run as u64);
    let mut drawn = Vec::with_capacity(cfg.vary.len());
    for var in &cfg.vary {
        let target = path_mut(&mut v, &var.path);
        let nominal = || target_number(target, &var.path);
        let value = match var.dist {
            Dist::Normal { std } => nominal() + std * rng.normal(),
            Dist::RelNormal { rel } => {
                let n = nominal();
                n + rel * n.abs() * rng.normal()
            }
            Dist::Uniform { low, high } => low + (high - low) * rng.uniform(),
            Dist::HalfWidth { w } => nominal() + w * (2.0 * rng.uniform() - 1.0),
            Dist::ScaleNormal { std } => 1.0 + std * rng.normal(),
            Dist::ScaleUniform { low, high } => low + (high - low) * rng.uniform(),
        };
        match var.dist {
            Dist::ScaleNormal { .. } | Dist::ScaleUniform { .. } => {
                scale_value(target, value, &var.path)
            }
            _ => *target = Value::from(value),
        }
        drawn.push(value);
    }
    v["name"] = Value::from(format!(
        "{}_mc{run}",
        base["name"].as_str().unwrap_or("scenario")
    ));
    (v, drawn)
}

fn target_number(v: &Value, path: &str) -> f64 {
    v.as_f64()
        .unwrap_or_else(|| panic!("montecarlo: {path} is not a number ({v})"))
}

// ---------------------------------------------------------------- runs
/// Results of one run.
#[derive(Clone, Debug)]
pub struct RunResult {
    pub run: usize,
    pub inputs: Vec<f64>,
    /// `Err(message)` when the scenario could not be built or flown.
    pub outputs: Result<Vec<f64>, String>,
    /// (time, parachute name) deployments.
    pub events: Vec<(f64, String)>,
}

/// Output columns of [`RunResult::outputs`].
pub const OUTPUTS: [&str; 14] = [
    "apogee",
    "apogee_agl",
    "apogee_time",
    "apogee_x",
    "apogee_y",
    "x_impact",
    "y_impact",
    "impact_velocity",
    "t_final",
    "out_of_rail_time",
    "out_of_rail_velocity",
    "max_speed",
    "max_mach_number",
    "out_of_rail_stability_margin",
];

fn fly(
    spec: Value,
    solver: Option<Method>,
    corrections: Option<&Value>,
) -> (Vec<f64>, Vec<(f64, String)>) {
    let mut spec = spec;
    if let Some(c) = corrections {
        spec["corrections"] = c.clone();
    }
    let sc = scenario::from_value(spec);
    let solver = solver.unwrap_or_else(|| {
        Method::parse(
            sc.flight_spec
                .get("ode_solver")
                .and_then(Value::as_str)
                .unwrap_or("LSODA"),
        )
        .unwrap()
    });
    let flight = Flight::new(
        &sc.rocket,
        &sc.env,
        scenario::flight_config(&sc.flight_spec, solver),
    );
    let sm = flight.stability_margin();
    let out = vec![
        flight.apogee,
        flight.apogee - sc.env.elevation,
        flight.apogee_time,
        flight.apogee_x,
        flight.apogee_y,
        flight.x_impact,
        flight.y_impact,
        flight.impact_velocity,
        flight.t_final,
        flight.out_of_rail_time,
        flight.out_of_rail_velocity(),
        flight.max_speed().0,
        flight.max_mach_number(),
        sm.get(flight.out_of_rail_time),
    ];
    let events = flight
        .parachute_events
        .iter()
        .map(|(t, p)| (*t, sc.rocket.parachutes[*p].name.clone()))
        .collect();
    (out, events)
}

/// Run the Monte Carlo analysis on `threads` threads (0 = all cores).
/// `solver`: override the scenario's `flight.ode_solver`; `corrections`:
/// override its `corrections` entry (see [`crate::corrections`]).
pub fn run(
    base: &Value,
    cfg: &McConfig,
    threads: usize,
    solver: Option<Method>,
    corrections: Option<&Value>,
) -> Vec<RunResult> {
    let threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    }
    .min(cfg.runs.max(1));
    // configuration errors (bad paths, unscalable values) surface here
    let _ = sample_scenario(base, cfg, 0);
    let next = AtomicUsize::new(0);
    let mut results: Vec<Option<RunResult>> = (0..cfg.runs).map(|_| None).collect();
    let chunks: Vec<Vec<RunResult>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = vec![];
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= cfg.runs {
                            break;
                        }
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let (spec, inputs) = sample_scenario(base, cfg, i);
                            let (o, e) = fly(spec, solver, corrections);
                            (inputs, o, e)
                        }));
                        let (inputs, outputs, events) = match res {
                            Ok((inp, o, e)) => (inp, Ok(o), e),
                            Err(p) => {
                                let msg = p
                                    .downcast_ref::<String>()
                                    .cloned()
                                    .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                                    .unwrap_or_else(|| "panic".into());
                                (sample_scenario(base, cfg, i).1, Err(msg), vec![])
                            }
                        };
                        mine.push(RunResult {
                            run: i,
                            inputs,
                            outputs,
                            events,
                        });
                    }
                    mine
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for r in chunks.into_iter().flatten() {
        let i = r.run;
        results[i] = Some(r);
    }
    results.into_iter().map(Option::unwrap).collect()
}

// ------------------------------------------------------------ statistics
/// mean, standard deviation, min, 5th / 50th / 95th percentile, max.
pub fn stats(values: &[f64]) -> [f64; 7] {
    let n = values.len();
    if n == 0 {
        return [f64::NAN; 7];
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let var = if n > 1 {
        values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64
    } else {
        0.0
    };
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| {
        let pos = p * (n - 1) as f64;
        let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
        s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
    };
    [mean, var.sqrt(), s[0], q(0.05), q(0.5), q(0.95), s[n - 1]]
}

/// 1-sigma dispersion ellipse of points: (mean x, mean y, semi-major,
/// semi-minor, angle of the major axis from +x in degrees).
pub fn ellipse(xs: &[f64], ys: &[f64]) -> (f64, f64, f64, f64, f64) {
    let n = xs.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for (x, y) in xs.iter().zip(ys) {
        sxx += (x - mx) * (x - mx);
        syy += (y - my) * (y - my);
        sxy += (x - mx) * (y - my);
    }
    let d = (n - 1.0).max(1.0);
    let (sxx, syy, sxy) = (sxx / d, syy / d, sxy / d);
    let tr = sxx + syy;
    let disc = ((sxx - syy).powi(2) / 4.0 + sxy * sxy).sqrt();
    let (l1, l2) = (tr / 2.0 + disc, (tr / 2.0 - disc).max(0.0));
    let angle = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    (mx, my, l1.sqrt(), l2.sqrt(), angle.to_degrees())
}
