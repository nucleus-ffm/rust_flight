//! Port of `rocketpy.motors` (Motor base, GenericMotor, SolidMotor).

use crate::pymath::PyPow;
use crate::function::{linspace, Extrap, Function, Interp};
use crate::ode::Method;
use crate::tools::parallel_axis_theorem_from_com;
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub enum ThrustSource {
    /// Path to a RASP `.eng` file.
    EngFile(String),
    /// (time, thrust) samples.
    Points(Vec<(f64, f64)>),
    Constant(f64),
}

#[derive(Clone, Debug)]
pub struct MotorConfig {
    pub thrust_source: ThrustSource,
    pub dry_mass: Option<f64>,
    pub dry_inertia: Vec<f64>,
    pub nozzle_radius: f64,
    pub center_of_dry_mass_position: Option<f64>,
    pub nozzle_position: f64,
    pub burn_time: Option<(f64, f64)>,
    pub interpolation: Interp,
    /// +1: nozzle_to_combustion_chamber, -1: combustion_chamber_to_nozzle
    pub csys: f64,
    pub reference_pressure: Option<f64>,
    pub kind: MotorKind,
}

#[derive(Clone, Debug)]
pub enum MotorKind {
    Generic {
        chamber_radius: f64,
        chamber_height: f64,
        chamber_position: f64,
        propellant_initial_mass: f64,
    },
    Solid {
        grain_number: usize,
        grain_density: f64,
        grain_outer_radius: f64,
        grain_initial_inner_radius: f64,
        grain_initial_height: f64,
        grain_separation: f64,
        grains_center_of_mass_position: f64,
        throat_radius: f64,
        only_radial_burn: bool,
    },
}

/// All motor quantities used by `Rocket` and `Flight`.
pub struct Motor {
    pub csys: f64,
    pub thrust: Function,
    pub burn_start_time: f64,
    pub burn_out_time: f64,
    pub total_impulse: f64,
    pub dry_mass: f64,
    pub dry_inertia: [f64; 6],
    pub nozzle_radius: f64,
    pub nozzle_position: f64,
    pub center_of_dry_mass_position: f64,
    pub reference_pressure: Option<f64>,
    pub nozzle_area: f64,
    pub propellant_initial_mass: f64,
    pub total_mass_flow_rate: Function,
    /// Used by the legacy `solid_propulsion` equations of motion.
    pub mass_flow_rate: Function,
    pub propellant_mass: Function,
    pub total_mass: Function,
    pub center_of_propellant_mass: Function,
    pub center_of_mass: Function,
    pub propellant_i: [Function; 6],
    /// I_11, I_22, I_33, I_12, I_13, I_23 relative to the motor CoM.
    pub inertia: [Function; 6],
    pub grain_burn_out: Option<f64>,
}

/// `Motor.import_eng`: returns (description tokens, points with a leading (0, 0)).
pub fn import_eng(path: &str) -> (Vec<String>, Vec<(f64, f64)>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut description: Vec<String> = vec![];
    let mut points = vec![(0.0, 0.0)];
    for raw in text.lines() {
        let line = match raw.find(';') {
            Some(i) => &raw[..i],
            None => raw,
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if description.is_empty() {
            description = line.split(' ').map(|s| s.to_string()).collect();
        } else {
            let nums = extract_numbers(line);
            assert!(nums.len() == 2, "unexpected .eng data line: {line}");
            points.push((nums[0], nums[1]));
        }
    }
    (description, points)
}

/// Equivalent of `re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", line)`.
fn extract_numbers(s: &str) -> Vec<f64> {
    let b = s.as_bytes();
    let mut out = vec![];
    let mut i = 0;
    while i < b.len() {
        let start = i;
        let mut j = i;
        if j < b.len() && (b[j] == b'-' || b[j] == b'+') {
            j += 1;
        }
        let int_start = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        let has_int = j > int_start;
        if j < b.len() && b[j] == b'.' && j + 1 < b.len() && b[j + 1].is_ascii_digit() {
            j += 1;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            out.push(s[start..j].parse().unwrap());
            i = j;
        } else if has_int {
            out.push(s[start..j].parse().unwrap());
            i = j;
        } else {
            i = start + 1;
        }
    }
    out
}

/// numpy `np.sum` for a 1-D float array (`a[0] + pairwise(a[1:])`).
fn np_sum(a: &[f64]) -> f64 {
    fn pairwise(a: &[f64]) -> f64 {
        let n = a.len();
        if n < 8 {
            let mut res = 0.0;
            for v in a {
                res += v;
            }
            res
        } else if n <= 128 {
            let mut r = [0.0; 8];
            r.copy_from_slice(&a[..8]);
            let mut i = 8;
            while i < n - (n % 8) {
                for j in 0..8 {
                    r[j] += a[i + j];
                }
                i += 8;
            }
            let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            while i < n {
                res += a[i];
                i += 1;
            }
            res
        } else {
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            pairwise(&a[..n2]) + pairwise(&a[n2..])
        }
    }
    if a.is_empty() {
        return 0.0;
    }
    a[0] + pairwise(&a[1..])
}

impl Motor {
    pub fn new(cfg: &MotorConfig) -> Motor {
        let interp = cfg.interpolation;
        // ---- thrust source -------------------------------------------------
        let (description, raw_thrust) = match &cfg.thrust_source {
            ThrustSource::EngFile(path) => {
                let (d, pts) = import_eng(path);
                (Some(d), Function::from_points(&pts, Some(interp), Some(Extrap::Zero)))
            }
            ThrustSource::Points(pts) => (None, Function::from_points(pts, Some(interp), Some(Extrap::Zero))),
            ThrustSource::Constant(v) => (None, Function::constant(*v)),
        };
        let dry_mass = match (cfg.dry_mass, &description) {
            (Some(m), _) => m,
            (None, Some(d)) => d[d.len() - 2].parse::<f64>().unwrap() - d[d.len() - 3].parse::<f64>().unwrap(),
            (None, None) => panic!("Dry mass must be specified."),
        };
        let burn_time = match cfg.burn_time {
            Some(bt) => bt,
            None => {
                let x = raw_thrust.x_array();
                (x[0], x[x.len() - 1])
            }
        };
        let mut thrust = raw_thrust;
        if !thrust.is_array() {
            thrust = thrust.set_discrete(burn_time.0, burn_time.1, 50, interp, Extrap::Zero);
        }
        let thrust = clip_thrust(&thrust, burn_time);
        let burn_start_time = burn_time.0;
        let burn_out_time = burn_time.1;
        let total_impulse = thrust.integral(burn_time.0, burn_time.1);

        let inertia6: [f64; 6] = if cfg.dry_inertia.len() == 3 {
            [cfg.dry_inertia[0], cfg.dry_inertia[1], cfg.dry_inertia[2], 0.0, 0.0, 0.0]
        } else {
            [
                cfg.dry_inertia[0],
                cfg.dry_inertia[1],
                cfg.dry_inertia[2],
                cfg.dry_inertia[3],
                cfg.dry_inertia[4],
                cfg.dry_inertia[5],
            ]
        };

        match &cfg.kind {
            MotorKind::Generic { chamber_radius, chamber_height, chamber_position, propellant_initial_mass } => {
                let m0 = *propellant_initial_mass;
                let cdm = match cfg.center_of_dry_mass_position {
                    Some(v) if v != 0.0 => v,
                    _ => *chamber_position,
                };
                let average_exhaust_velocity = total_impulse / m0;
                let total_mass_flow_rate = thrust.divs(-average_exhaust_velocity).with_extrap(Extrap::Zero);
                let propellant_mass = total_mass_flow_rate.integral_function(100).adds(m0);
                let total_mass = propellant_mass.adds(dry_mass);
                let exhaust_velocity = Function::constant(total_impulse / m0).set_discrete_based_on_model(&thrust);
                let mass_flow_rate = thrust.rmuls(-1.0).div(&exhaust_velocity);
                let center_of_propellant_mass =
                    Function::constant(*chamber_position).set_discrete_based_on_model(&thrust);
                let r2 = chamber_radius.pw(2.0);
                let h2 = chamber_height.pw(2.0);
                let p11 = propellant_mass
                    .muls(3.0 * r2 + h2)
                    .divs(12.0)
                    .recast(None, None)
                    .set_discrete_based_on_model(&thrust);
                let p33 = propellant_mass.muls(r2).divs(2.0).recast(None, None).set_discrete_based_on_model(&thrust);
                let zero = Function::constant(0.0).set_discrete_based_on_model(&thrust);
                let propellant_i = [p11.clone(), p11, p33, zero.clone(), zero.clone(), zero];
                Motor::finish(
                    cfg,
                    thrust,
                    burn_start_time,
                    burn_out_time,
                    total_impulse,
                    dry_mass,
                    inertia6,
                    cdm,
                    m0,
                    total_mass_flow_rate,
                    mass_flow_rate,
                    propellant_mass,
                    total_mass,
                    center_of_propellant_mass,
                    propellant_i,
                    None,
                )
            }
            MotorKind::Solid {
                grain_number,
                grain_density,
                grain_outer_radius,
                grain_initial_inner_radius,
                grain_initial_height,
                grain_separation,
                grains_center_of_mass_position,
                throat_radius: _,
                only_radial_burn,
            } => {
                let n_grain = *grain_number as f64;
                let rho = *grain_density;
                let r_out = *grain_outer_radius;
                let grain_initial_volume =
                    grain_initial_height * PI * (grain_outer_radius.pw(2.0) - grain_initial_inner_radius.pw(2.0));
                let grain_initial_mass = rho * grain_initial_volume;
                let m0 = n_grain * grain_initial_mass;
                let average_exhaust_velocity = total_impulse / m0;
                let total_mass_flow_rate = thrust.divs(-average_exhaust_velocity).with_extrap(Extrap::Zero);
                let mass_flow_rate = total_mass_flow_rate.clone();

                // ---- grain geometry ODE (evaluate_geometry) ----
                let t_nodes = thrust.x_array();
                let t_span = (t_nodes[0], t_nodes[t_nodes.len() - 1]);
                let mfr = mass_flow_rate.clone();
                let radial = *only_radial_burn;
                let mut geometry_dot = move |t: f64, y: &[f64]| -> Vec<f64> {
                    let volume_diff = mfr.get(t) / (n_grain * rho);
                    let (ri, h) = (y[0], y[1]);
                    if radial {
                        let burn_area = 2.0 * PI * (ri * h);
                        vec![-volume_diff / burn_area, 0.0]
                    } else {
                        let burn_area = 2.0 * PI * (r_out.pw(2.0) - ri.pw(2.0) + ri * h);
                        let dri = -volume_diff / burn_area;
                        vec![dri, -2.0 * dri]
                    }
                };
                let mfr_j = mass_flow_rate.clone();
                // geometry_jacobian (column-major for LSODA)
                let mut geometry_jacobian = move |t: f64, y: &[f64]| -> Vec<f64> {
                    let volume_diff = mfr_j.get(t) / (n_grain * rho);
                    let (ri, h) = (y[0], y[1]);
                    let (drr, drh, dhr, dhh) = if radial {
                        let factor = volume_diff / (2.0 * PI * (ri * h).pw(2.0));
                        (factor * h, factor * ri, 0.0, 0.0)
                    } else {
                        let factor = volume_diff / (2.0 * PI * (r_out.pw(2.0) - ri.pw(2.0) + ri * h).pw(2.0));
                        let drr = factor * (h - 2.0 * ri);
                        let drh = factor * ri;
                        (drr, drh, -2.0 * drr, -2.0 * drh)
                    };
                    vec![drr, dhr, drh, dhh]
                };
                let terminate = move |_t: f64, y: &[f64]| (r_out - y[0]) * y[1];
                let (ts, ys) = match std::env::var("RPRS_GRAIN_NODES") {
                    // Debug hook: use externally computed (t, r_in, h) nodes,
                    // e.g. RocketPy's LSODA solution, to isolate other differences.
                    Ok(path) => {
                        let rows: Vec<Vec<f64>> =
                            serde_json::from_str(&std::fs::read_to_string(path).expect("grain nodes file")).unwrap();
                        (rows.iter().map(|r| r[0]).collect(), rows.iter().map(|r| vec![r[1], r[2]]).collect())
                    }
                    Err(_) => solve_grain_geometry(
                        &mut geometry_dot,
                        &mut geometry_jacobian,
                        t_span,
                        &[*grain_initial_inner_radius, *grain_initial_height],
                        &terminate,
                    ),
                };
                let grain_burn_out = *ts.last().unwrap();
                let grain_inner_radius = Function::from_sorted(
                    ts.clone(),
                    ys.iter().map(|y| y[0]).collect(),
                    Some(interp),
                    Some(Extrap::Constant),
                );
                let grain_height = Function::from_sorted(
                    ts.clone(),
                    ys.iter().map(|y| y[1]).collect(),
                    Some(interp),
                    Some(Extrap::Constant),
                );
                // grain_volume = pi * (R^2 - r^2) * h
                let cross = grain_inner_radius.pows(2.0).rsubs(r_out.pw(2.0)).rmuls(PI);
                let grain_volume = cross.mul(&grain_height);
                let propellant_mass = grain_volume.muls(rho).muls(n_grain);
                let total_mass = propellant_mass.adds(dry_mass);
                let center_of_propellant_mass = Function::from_sorted(
                    ts.clone(),
                    vec![*grains_center_of_mass_position; ts.len()],
                    Some(Interp::Linear),
                    None,
                );
                // propellant inertias
                let grain_mass = propellant_mass.divs(n_grain);
                let a = grain_inner_radius.pows(2.0).radds(r_out.pw(2.0)).rmuls(1.0 / 4.0);
                let b = grain_height.pows(2.0).rmuls(1.0 / 12.0);
                let grain_inertia11 = grain_mass.mul(&a.add(&b));
                let initial_value = (n_grain - 1.0) / 2.0;
                let d: Vec<f64> = linspace(-initial_value, initial_value, *grain_number)
                    .iter()
                    .map(|v| v * (grain_initial_height + grain_separation))
                    .collect();
                let d2: Vec<f64> = d.iter().map(|v| v * v).collect();
                let sum_d2 = np_sum(&d2);
                let p11 = grain_inertia11.rmuls(n_grain).add(&grain_mass.muls(sum_d2));
                let p33 = propellant_mass.rmuls(1.0 / 2.0).mul(&grain_inner_radius.pows(2.0).radds(r_out.pw(2.0)));
                let zero = Function::constant(0.0);
                let propellant_i = [p11.clone(), p11, p33, zero.clone(), zero.clone(), zero];
                let cdm = cfg.center_of_dry_mass_position.expect("center_of_dry_mass_position required");
                Motor::finish(
                    cfg,
                    thrust,
                    burn_start_time,
                    burn_out_time,
                    total_impulse,
                    dry_mass,
                    inertia6,
                    cdm,
                    m0,
                    total_mass_flow_rate,
                    mass_flow_rate,
                    propellant_mass,
                    total_mass,
                    center_of_propellant_mass,
                    propellant_i,
                    Some(grain_burn_out),
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        cfg: &MotorConfig,
        thrust: Function,
        burn_start_time: f64,
        burn_out_time: f64,
        total_impulse: f64,
        dry_mass: f64,
        dry_inertia: [f64; 6],
        center_of_dry_mass_position: f64,
        propellant_initial_mass: f64,
        total_mass_flow_rate: Function,
        mass_flow_rate: Function,
        propellant_mass: Function,
        total_mass: Function,
        center_of_propellant_mass: Function,
        propellant_i: [Function; 6],
        grain_burn_out: Option<f64>,
    ) -> Motor {
        // center_of_mass = (cpm * pm + dry * cdm) / total_mass
        let center_of_mass = center_of_propellant_mass
            .mul(&propellant_mass)
            .adds(dry_mass * center_of_dry_mass_position)
            .div(&total_mass);
        // I_11 via parallel axis theorem
        let prop_to_cm = center_of_propellant_mass.sub(&center_of_mass);
        let dry_to_cm = center_of_mass.rsubs(center_of_dry_mass_position);
        let prop_i11 = propellant_i[0].add(&propellant_mass.mul(&prop_to_cm.pows(2.0)));
        let dry_i11 = dry_to_cm.pows(2.0).rmuls(dry_mass).radds(dry_inertia[0]);
        let i11 = prop_i11.add(&dry_i11);
        let i22 = i11.clone();
        let i33 = propellant_i[2].adds(dry_inertia[2]);
        let i12 = propellant_i[3].adds(dry_inertia[3]);
        let i13 = propellant_i[4].adds(dry_inertia[4]);
        let i23 = propellant_i[5].adds(dry_inertia[5]);
        let _ = parallel_axis_theorem_from_com;
        Motor {
            csys: cfg.csys,
            thrust,
            burn_start_time,
            burn_out_time,
            total_impulse,
            dry_mass,
            dry_inertia,
            nozzle_radius: cfg.nozzle_radius,
            nozzle_position: cfg.nozzle_position,
            center_of_dry_mass_position,
            reference_pressure: cfg.reference_pressure,
            nozzle_area: PI * cfg.nozzle_radius.pw(2.0),
            propellant_initial_mass,
            total_mass_flow_rate,
            mass_flow_rate,
            propellant_mass,
            total_mass,
            center_of_propellant_mass,
            center_of_mass,
            propellant_i,
            inertia: [i11, i22, i33, i12, i13, i23],
            grain_burn_out,
        }
    }

    /// `Motor.pressure_thrust(pressure)`.
    #[inline]
    pub fn pressure_thrust(&self, pressure: f64) -> f64 {
        match self.reference_pressure {
            None => 0.0,
            Some(p_ref) => (p_ref - pressure) * self.nozzle_area,
        }
    }
}

/// `Motor.clip_thrust`.
fn clip_thrust(thrust: &Function, burn_time: (f64, f64)) -> Function {
    let a = thrust.array().expect("array thrust expected");
    let mut bt = burn_time;
    if bt.1 > a.x_max() {
        bt.1 = a.x_max();
    }
    if bt.0 < a.x_min() {
        bt.0 = a.x_min();
    }
    let mut pts = vec![(bt.0, thrust.get(bt.0))];
    for (x, y) in a.x.iter().zip(a.y.iter()) {
        if *x > bt.0 && *x < bt.1 {
            pts.push((*x, *y));
        }
    }
    pts.push((bt.1, thrust.get(bt.1)));
    Function::from_points(&pts, Some(a.interp), Some(Extrap::Zero))
}

/// Grain geometry integration, as RocketPy does it:
/// `solve_ivp(geometry_dot, t_span, y0, jac=geometry_jacobian,
/// events=terminate_burn, atol=1e-12, rtol=1e-11, method="LSODA")`.
/// Every LSODA step becomes a node of the (linearly interpolated) grain
/// geometry Functions; the terminal event `(r_out - r_in) * h = 0`
/// (direction -1) is located with `brentq` on the LSODA dense output.
fn solve_grain_geometry(
    fun: &mut dyn FnMut(f64, &[f64]) -> Vec<f64>,
    jac: &mut dyn FnMut(f64, &[f64]) -> Vec<f64>,
    t_span: (f64, f64),
    y0: &[f64],
    event: &dyn Fn(f64, &[f64]) -> f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    use crate::lsoda::LsodaSolver;
    use crate::ode::{brentq, Status};
    let mut solver = LsodaSolver::new(t_span.0, y0, t_span.1, f64::INFINITY, 0.0, 1e-11, &[1e-12], true);
    let mut ts = vec![t_span.0];
    let mut ys = vec![y0.to_vec()];
    let mut g = event(t_span.0, y0);
    while solver.status == Status::Running {
        solver.step(fun, Some(jac));
        if solver.status == Status::Failed {
            panic!("grain geometry integration failed");
        }
        let (mut t, mut y) = (solver.t, solver.y.clone());
        let g_new = event(t, &y);
        if g >= 0.0 && g_new <= 0.0 {
            let sol = solver.dense_output();
            let root = brentq(&|tt| event(tt, &sol.eval(tt)), solver.t_old.unwrap(), t, 4.0 * f64::EPSILON);
            t = root;
            y = sol.eval(root);
            ts.push(t);
            ys.push(y);
            break;
        }
        g = g_new;
        ts.push(t);
        ys.push(y);
    }
    (ts, ys)
}
