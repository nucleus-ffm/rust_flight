//! Port of `rocketpy.rocket.aero_surface` (nose cones, fin sets, tails).

use crate::complex::C;
use crate::control::Coeff7;
use crate::corrections::Corrections;
use crate::function::{Function, Interp};
use crate::pymath::PyPow;
use crate::vector_matrix::{Matrix, Vector};
use std::f64::consts::PI;

#[derive(Clone, Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "configuration is built once and kept behind a reference; boxing would only add indirection"
)]
pub enum SurfaceConfig {
    NoseCone {
        length: f64,
        kind: String,
        position: f64,
        base_radius: Option<f64>,
        /// Ratio between the tip-sphere radius and the base radius (0..1).
        bluffness: Option<f64>,
        power: Option<f64>,
        name: String,
    },
    TrapezoidalFins {
        n: usize,
        root_chord: f64,
        tip_chord: f64,
        span: f64,
        position: f64,
        cant_angle: f64,
        sweep_length: Option<f64>,
        sweep_angle: Option<f64>,
        radius: Option<f64>,
        airfoil: Option<Airfoil>,
        name: String,
    },
    EllipticalFins {
        n: usize,
        root_chord: f64,
        span: f64,
        position: f64,
        cant_angle: f64,
        radius: Option<f64>,
        airfoil: Option<Airfoil>,
        name: String,
    },
    /// Fins outlined by `(chordwise x, spanwise y)` points, root at y = 0.
    FreeFormFins {
        n: usize,
        shape_points: Vec<(f64, f64)>,
        position: f64,
        cant_angle: f64,
        radius: Option<f64>,
        airfoil: Option<Airfoil>,
        name: String,
    },
    Tail {
        top_radius: f64,
        bottom_radius: f64,
        length: f64,
        position: f64,
        radius: Option<f64>,
        name: String,
    },
    /// `rocketpy.GenericSurface`: six coefficients as functions of
    /// `(alpha, beta, mach, reynolds, pitch_rate, yaw_rate, roll_rate)`.
    GenericSurface {
        reference_area: f64,
        reference_length: f64,
        coefficients: GenericCoefficients,
        center_of_pressure: [f64; 3],
        position: f64,
        name: String,
    },
    /// `rocketpy.LinearGenericSurface`: aerodynamic coefficients built from
    /// derivatives with respect to the seven inputs.
    LinearGenericSurface {
        reference_area: f64,
        reference_length: f64,
        coefficients: LinearGenericCoefficients,
        center_of_pressure: [f64; 3],
        position: f64,
        name: String,
    },
}

/// The six coefficients of a `GenericSurface` (`cL`, `cQ`, `cD`, `cm`, `cn`,
/// `cl`), in RocketPy's order.
#[derive(Clone, Debug, Default)]
pub struct GenericCoefficients {
    pub c_l: Coeff7,
    pub c_q: Coeff7,
    pub c_d: Coeff7,
    pub c_m: Coeff7,
    pub c_n: Coeff7,
    pub c_l_roll: Coeff7,
}

impl Default for Coeff7 {
    fn default() -> Self {
        Coeff7::Constant(0.0)
    }
}

/// The 36 derivative coefficients of a `LinearGenericSurface`: for each force
/// or moment coefficient the constant term and derivatives with respect to
/// `alpha`, `beta` (forcing) and `p`, `q`, `r` (damping).
#[derive(Clone, Debug, Default)]
pub struct LinearGenericCoefficients {
    pub c_l: [Coeff7; 6],
    pub c_q: [Coeff7; 6],
    pub c_d: [Coeff7; 6],
    pub c_m: [Coeff7; 6],
    pub c_n: [Coeff7; 6],
    pub c_l_roll: [Coeff7; 6],
}

/// RocketPy surface families that do not use the Barrowman lift model.
#[derive(Clone, Debug)]
pub enum GenericModel {
    Nonlinear(Box<GenericCoefficients>),
    Linear(Box<LinearGenericCoefficients>),
}

impl GenericModel {
    /// Probe the six combined coefficient functions at one input point (used
    /// by the verification harness; `x = [alpha, beta, mach, reynolds,
    /// pitch_rate, yaw_rate, roll_rate]`).
    pub fn coefficient_probe(&self, x: &[f64; 7]) -> [f64; 6] {
        match self {
            GenericModel::Nonlinear(c) => [
                c.c_l.eval(x),
                c.c_q.eval(x),
                c.c_d.eval(x),
                c.c_m.eval(x),
                c.c_n.eval(x),
                c.c_l_roll.eval(x),
            ],
            GenericModel::Linear(c) => {
                let forcing = |c: &[Coeff7; 6]| -> f64 {
                    c[0].eval(x) + c[1].eval(x) * x[0] + c[2].eval(x) * x[1]
                };
                let damping = |c: &[Coeff7; 6]| -> f64 {
                    c[3].eval(x) * x[6] + c[4].eval(x) * x[4] + c[5].eval(x) * x[5]
                };
                [
                    forcing(&c.c_l) + damping(&c.c_l),
                    forcing(&c.c_q) + damping(&c.c_q),
                    forcing(&c.c_d) + damping(&c.c_d),
                    forcing(&c.c_m) + damping(&c.c_m),
                    forcing(&c.c_n) + damping(&c.c_n),
                    forcing(&c.c_l_roll) + damping(&c.c_l_roll),
                ]
            }
        }
    }

    /// `GenericSurface.compute_forces_and_moments` /
    /// `LinearGenericSurface.compute_forces_and_moments`
    /// (`_compute_from_coefficients`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors GenericSurface.compute_forces_and_moments argument for argument"
    )]
    fn compute(
        &self,
        reference_area: f64,
        reference_length: f64,
        stream_velocity: Vector,
        stream_speed: f64,
        stream_mach: f64,
        rho: f64,
        cp: Vector,
        omega: Vector,
        reynolds: f64,
    ) -> [f64; 6] {
        // RocketPy negates the (air-relative) stream velocity before computing
        // the aerodynamic angles.
        let v = -stream_velocity;
        let alpha = v.y.atan2(v.z);
        let beta = v.x.atan2(v.z);
        // RocketPy passes omega[0], omega[1], omega[2] as pitch, yaw and roll
        // rate, in that order.
        let x = [
            alpha,
            beta,
            stream_mach,
            reynolds,
            omega.x,
            omega.y,
            omega.z,
        ];

        let (lift, side, drag, pitch, yaw, roll) = match self {
            GenericModel::Nonlinear(c) => {
                let dyn_area = 0.5 * rho * stream_speed.pw(2.0) * reference_area;
                let dyn_area_length = dyn_area * reference_length;
                (
                    dyn_area * c.c_l.eval(&x),
                    dyn_area * c.c_q.eval(&x),
                    dyn_area * c.c_d.eval(&x),
                    dyn_area_length * c.c_m.eval(&x),
                    dyn_area_length * c.c_n.eval(&x),
                    dyn_area_length * c.c_l_roll.eval(&x),
                )
            }
            GenericModel::Linear(c) => {
                let dyn_area = 0.5 * rho * stream_speed.pw(2.0) * reference_area;
                let dyn_area_damping =
                    0.5 * rho * stream_speed * reference_area * reference_length / 2.0;
                let dyn_area_length = dyn_area * reference_length;
                let dyn_area_length_damping =
                    0.5 * rho * stream_speed * reference_area * reference_length.pw(2.0) / 2.0;
                let forcing = |c: &[Coeff7; 6]| -> f64 {
                    c[0].eval(&x) + c[1].eval(&x) * alpha + c[2].eval(&x) * beta
                };
                let damping = |c: &[Coeff7; 6]| -> f64 {
                    c[3].eval(&x) * omega.z + c[4].eval(&x) * omega.x + c[5].eval(&x) * omega.y
                };
                (
                    dyn_area * forcing(&c.c_l) + dyn_area_damping * damping(&c.c_l),
                    dyn_area * forcing(&c.c_q) + dyn_area_damping * damping(&c.c_q),
                    dyn_area * forcing(&c.c_d) + dyn_area_damping * damping(&c.c_d),
                    dyn_area_length * forcing(&c.c_m) + dyn_area_length_damping * damping(&c.c_m),
                    dyn_area_length * forcing(&c.c_n) + dyn_area_length_damping * damping(&c.c_n),
                    dyn_area_length * forcing(&c.c_l_roll)
                        + dyn_area_length_damping * damping(&c.c_l_roll),
                )
            }
        };

        // Conversion from the aerodynamic frame to the body frame.
        let rotation = Matrix::new([
            [1.0, 0.0, 0.0],
            [0.0, alpha.cos(), -alpha.sin()],
            [0.0, alpha.sin(), alpha.cos()],
        ])
        .mul_mat(&Matrix::new([
            [beta.cos(), 0.0, -beta.sin()],
            [0.0, 1.0, 0.0],
            [beta.sin(), 0.0, beta.cos()],
        ]));
        let force = rotation.mul_vec(&Vector::new(side, -lift, -drag));
        // Dislocation of the aerodynamic application point to the CDM.
        let moment = Vector::new(pitch, yaw, roll) + (cp ^ force);
        [force.x, force.y, force.z, moment.x, moment.y, moment.z]
    }
}

/// Fin airfoil lift curve: `airfoil=(source, "degrees" | "radians")`.
#[derive(Clone, Debug)]
pub struct Airfoil {
    /// (angle of attack, lift coefficient) points.
    pub points: Vec<(f64, f64)>,
    /// Angles in degrees (else radians).
    pub degrees: bool,
}

impl Airfoil {
    /// `clalpha2D_incompressible` of `_BaseFin.evaluate_single_fin_lift_coefficient`:
    /// the lift-curve slope at 0.001 (linear interpolation), per radian.
    fn clalpha2d_incompressible(&self) -> f64 {
        let cl = Function::from_points(&self.points, Some(Interp::Linear), None);
        let mut c = cl.differentiate(0.001, 0.001, 1);
        if self.degrees {
            c *= 180.0 / PI;
        }
        c
    }
}

impl SurfaceConfig {
    pub fn position(&self) -> f64 {
        match self {
            SurfaceConfig::NoseCone { position, .. }
            | SurfaceConfig::TrapezoidalFins { position, .. }
            | SurfaceConfig::EllipticalFins { position, .. }
            | SurfaceConfig::FreeFormFins { position, .. }
            | SurfaceConfig::Tail { position, .. }
            | SurfaceConfig::GenericSurface { position, .. }
            | SurfaceConfig::LinearGenericSurface { position, .. } => *position,
        }
    }
}

/// Roll moment parameters of a fin set: (clf_delta, cld_omega, cant_angle_rad).
#[derive(Clone)]
pub struct RollParameters {
    pub clf_delta: Function,
    pub cld_omega: Function,
    pub cant_angle_rad: f64,
}

#[derive(Clone)]
pub struct AeroSurface {
    pub name: String,
    pub reference_area: f64,
    pub reference_length: f64,
    /// `reference_length ** 2` (precomputed, same value as computing it per call).
    pub reference_length_sq: f64,
    pub rocket_radius: f64,
    pub cpx: f64,
    pub cpy: f64,
    pub cpz: f64,
    /// Lift coefficient derivative as a function of Mach.
    pub clalpha: Function,
    pub roll: Option<RollParameters>,
    pub rotation_surface_to_body: Matrix,
    /// `Some` for `GenericSurface` / `LinearGenericSurface`, which use their
    /// own coefficient model instead of the Barrowman lift model.
    pub generic: Option<GenericModel>,
}

/// `AeroSurface._beta(mach)` (Prandtl-Glauert factor).
pub fn beta(mach: f64) -> f64 {
    if mach < 0.8 {
        (1.0 - mach.pw(2.0)).sqrt()
    } else if mach < 1.1 {
        (1.0 - 0.8f64.pw(2.0)).sqrt()
    } else {
        (mach.pw(2.0) - 1.0).sqrt()
    }
}

fn roll_forcing_interference_factor(tau: f64) -> f64 {
    let asin_term = ((tau.pw(2.0) - 1.0) / (tau.pw(2.0) + 1.0)).asin();
    (1.0 / PI.pw(2.0))
        * ((PI.pw(2.0) / 4.0) * ((tau + 1.0).pw(2.0) / tau.pw(2.0))
            + (PI * (tau.pw(2.0) + 1.0).pw(2.0) / (tau.pw(2.0) * (tau - 1.0).pw(2.0))) * asin_term
            - (2.0 * PI * (tau + 1.0)) / (tau * (tau - 1.0))
            + ((tau.pw(2.0) + 1.0).pw(2.0) / (tau.pw(2.0) * (tau - 1.0).pw(2.0)))
                * asin_term.pw(2.0)
            - (4.0 * (tau + 1.0)) / (tau * (tau - 1.0)) * asin_term
            + (8.0 / (tau - 1.0).pw(2.0)) * ((tau.pw(2.0) + 1.0) / (2.0 * tau)).ln())
}

/// Geometry common to fin sets (output of the `_FinGeometry` classes).
struct FinGeometry {
    af: f64,
    ar: f64,
    gamma_c: f64,
    yma: f64,
    roll_geometrical_constant: f64,
    lift_interference_factor: f64,
    roll_damping_interference_factor: f64,
    roll_forcing_interference_factor: f64,
}

fn trapezoidal_geometry(
    root_chord: f64,
    tip_chord: f64,
    span: f64,
    rocket_radius: f64,
    sweep_length: f64,
) -> FinGeometry {
    let yr = root_chord + tip_chord;
    let af = yr * span / 2.0;
    let ar = 2.0 * span.pw(2.0) / af;
    let gamma_c = ((sweep_length + 0.5 * tip_chord - 0.5 * root_chord) / span).atan();
    let yma = (span / 3.0) * (root_chord + 2.0 * tip_chord) / yr;
    let tau = (span + rocket_radius) / rocket_radius;
    let lift_interference_factor = 1.0 + 1.0 / tau;
    let lambda = tip_chord / root_chord;
    let roll_geometrical_constant = ((root_chord + 3.0 * tip_chord) * span.pw(3.0)
        + 4.0 * (root_chord + 2.0 * tip_chord) * rocket_radius * span.pw(2.0)
        + 6.0 * (root_chord + tip_chord) * span * rocket_radius.pw(2.0))
        / 12.0;
    let roll_damping_interference_factor = 1.0
        + (((tau - lambda) / tau) - ((1.0 - lambda) / (tau - 1.0)) * tau.ln())
            / (((tau + 1.0) * (tau - lambda)) / 2.0
                - ((1.0 - lambda) * (tau.pw(3.0) - 1.0)) / (3.0 * (tau - 1.0)));
    FinGeometry {
        af,
        ar,
        gamma_c,
        yma,
        roll_geometrical_constant,
        lift_interference_factor,
        roll_damping_interference_factor,
        roll_forcing_interference_factor: roll_forcing_interference_factor(tau),
    }
}

fn elliptical_geometry(root_chord: f64, span: f64, r: f64) -> FinGeometry {
    let af = (PI * root_chord / 2.0 * span) / 2.0;
    let gamma_c = 0.0;
    let ar = 2.0 * span.pw(2.0) / af;
    let yma = span / (3.0 * PI) * (9.0 * PI.pw(2.0) - 64.0).sqrt();
    let roll_geometrical_constant =
        root_chord * span * (3.0 * PI * span.pw(2.0) + 32.0 * r * span + 12.0 * PI * r.pw(2.0))
            / 48.0;
    let tau = (span + r) / r;
    let lift_interference_factor = 1.0 + 1.0 / tau;
    let roll_damping_interference_factor = if span > r {
        1.0 + (r.pw(2.0)
            * (2.0
                * r.pw(2.0)
                * (span.pw(2.0) - r.pw(2.0)).sqrt()
                * ((2.0 * span * (span.pw(2.0) - r.pw(2.0)).sqrt() + 2.0 * span.pw(2.0)) / r).ln()
                - 2.0 * r.pw(2.0) * (span.pw(2.0) - r.pw(2.0)).sqrt() * (2.0 * span).ln()
                + 2.0 * span.pw(3.0)
                - PI * r * span.pw(2.0)
                - 2.0 * r.pw(2.0) * span
                + PI * r.pw(3.0)))
            / (2.0 * span.pw(2.0) * (span / 3.0 + PI * r / 4.0) * (span.pw(2.0) - r.pw(2.0)))
    } else if span < r {
        1.0 - (r.pw(2.0)
            * (2.0 * span.pw(3.0) - PI * span.pw(2.0) * r - 2.0 * span * r.pw(2.0)
                + PI * r.pw(3.0)
                + 2.0
                    * r.pw(2.0)
                    * (-(span.pw(2.0)) + r.pw(2.0)).sqrt()
                    * (span / (-(span.pw(2.0)) + r.pw(2.0)).sqrt()).atan()
                - PI * r.pw(2.0) * (-(span.pw(2.0)) + r.pw(2.0)).sqrt()))
            / (2.0
                * span
                * (-(span.pw(2.0)) + r.pw(2.0))
                * (span.pw(2.0) / 3.0 + PI * span * r / 4.0))
    } else {
        (28.0 - 3.0 * PI) / (4.0 + 3.0 * PI)
    };
    FinGeometry {
        af,
        ar,
        gamma_c,
        yma,
        roll_geometrical_constant,
        lift_interference_factor,
        roll_damping_interference_factor,
        roll_forcing_interference_factor: roll_forcing_interference_factor(tau),
    }
}

/// `_FreeFormGeometry.infer_dimensions`: (root_chord, span).
fn free_form_dimensions(pts: &[(f64, f64)]) -> (f64, f64) {
    let root_chord = (pts[0].0 - pts[pts.len() - 1].0).abs();
    let ymax = pts
        .iter()
        .map(|p| p.1)
        .fold(f64::NEG_INFINITY, |m, y| if y > m { y } else { m });
    let ymin = pts
        .iter()
        .map(|p| p.1)
        .fold(f64::INFINITY, |m, y| if y < m { y } else { m });
    (root_chord, ymax - ymin)
}

/// `_FreeFormGeometry.evaluate_geometrical_parameters`: the fin outline is
/// swept by 40 spanwise stations. Returns the geometry and the CP
/// (`mac_lead + 0.25 * mac_length`).
fn free_form_geometry(pts: &[(f64, f64)], span: f64, radius: f64) -> (FinGeometry, f64) {
    let mut af = 0.0;
    for w in pts.windows(2) {
        let ((x1, y1), (x2, y2)) = (w[0], w[1]);
        af += (y1 + y2) * (x1 - x2);
    }
    let af = af.abs() / 2.0;
    assert!(af >= 1e-6, "Fin area is too small. Check the shape_points.");
    let ar = 2.0 * span.pw(2.0) / af;
    let tau = (span + radius) / radius;
    let lift_interference_factor = 1.0 + 1.0 / tau;

    const PPL: usize = 40; // points_per_line
    let mut lead = [f64::INFINITY; PPL];
    let mut trail = [f64::NEG_INFINITY; PPL];
    let mut length = [0.0f64; PPL];
    let clip_idx = |v: f64| ((v as i64).clamp(0, PPL as i64 - 1)) as usize; // int() then np.clip
    for w in pts.windows(2) {
        let ((x1, y1), (x2, y2)) = (w[0], w[1]);
        let mut prev = clip_idx(y1 / span * (PPL - 1) as f64);
        let mut curr = clip_idx(y2 / span * (PPL - 1) as f64);
        if prev > curr {
            std::mem::swap(&mut prev, &mut curr);
        }
        for i in prev..=curr {
            let y = i as f64 * span / (PPL - 1) as f64;
            let x = if y1 != y2 {
                let v = (y - y2) / (y1 - y2) * x1 + (y1 - y) / (y1 - y2) * x2;
                v.max(x1.min(x2)).min(x1.max(x2)) // np.clip
            } else {
                x1
            };
            if x < lead[i] {
                lead[i] = x; // Python min(lead, x)
            }
            if x > trail[i] {
                trail[i] = x; // Python max(trail, x)
            }
            if y1 < y2 {
                length[i] -= x;
            } else {
                length[i] += x;
            }
        }
    }
    for i in 0..PPL {
        if !lead[i].is_finite() || !trail[i].is_finite() {
            lead[i] = 0.0;
            trail[i] = 0.0;
        }
        if length[i] < 0.0 || length[i].is_nan() {
            length[i] = 0.0;
        }
        let max_chord = trail[i] - lead[i];
        length[i] = length[i].min(max_chord); // np.minimum (no NaNs left)
    }

    let (mut total_area, mut mac_length, mut mac_lead, mut mac_span) = (0.0, 0.0, 0.0, 0.0);
    let (mut cos_gamma_sum, mut rgc, mut rd_num, mut rd_den) = (0.0, 0.0, 0.0, 0.0);
    let dy = span / (PPL - 1) as f64;
    for i in 0..PPL {
        let chord = trail[i] - lead[i];
        let y = i as f64 * dy;
        mac_length += chord * chord;
        mac_span += y * chord;
        mac_lead += lead[i] * chord;
        total_area += chord;
        rgc += length[i] * (radius + y).pw(2.0);
        rd_num += radius.pw(3.0) * chord / (radius + y).pw(2.0);
        rd_den += (radius + y) * chord;
        if i > 0 {
            let dx = (trail[i] + lead[i]) / 2.0 - (trail[i - 1] + lead[i - 1]) / 2.0;
            cos_gamma_sum += dy / dx.hypot(dy);
        }
    }
    mac_length *= dy;
    mac_span *= dy;
    mac_lead *= dy;
    total_area *= dy;
    rgc *= dy;
    rd_num *= dy;
    rd_den *= dy;
    mac_length /= total_area;
    mac_span /= total_area;
    mac_lead /= total_area;
    let cos_gamma = cos_gamma_sum / (PPL - 1) as f64;
    let g = FinGeometry {
        af,
        ar,
        gamma_c: cos_gamma.acos(),
        yma: mac_span,
        roll_geometrical_constant: rgc,
        lift_interference_factor,
        roll_damping_interference_factor: 1.0 + rd_num / rd_den,
        roll_forcing_interference_factor: roll_forcing_interference_factor(tau),
    };
    (g, mac_lead + 0.25 * mac_length)
}

/// `NoseCone.y_nosecone` (radius as a function of distance from the tip),
/// written on [`C`] so its complex-step derivative matches NumPy.
fn nose_shape(kind: &str, br: f64, len: f64, power: Option<f64>) -> Function {
    let one = C::real(1.0);
    let zero = C::real(0.0);
    // theta(x) = arccos(1 - 2 * max(min(x / L, 1), 0))
    let theta = move |x: C| (one - (x / len).py_min(one).py_max(zero) * 2.0).acos();
    match kind {
        "conical" => Function::from_fn(move |x: C| x * br / len),
        "lvhaack" => Function::from_fn(move |x: C| {
            let t = theta(x);
            C::real(br) * (t - (t * 2.0).sin() / 2.0 + t.sin().pw(3.0) / 3.0).pw(0.5) / PI.pw(0.5)
        }),
        "tangent" | "tangentogive" | "ogive" => {
            let rho = (br.pw(2.0) + len.pw(2.0)) / (2.0 * br);
            Function::from_fn(move |x: C| {
                (C::real(rho.pw(2.0)) - (x - len).py_min(zero).pw(2.0)).sqrt() + (br - rho)
            })
        }
        "elliptical" => {
            Function::from_fn(move |x: C| C::real(br) * (one - ((x - len) / len).pw(2.0)).sqrt())
        }
        "vonkarman" => Function::from_fn(move |x: C| {
            let t = theta(x);
            C::real(br) * (t - (t * 2.0).sin() / 2.0).pw(0.5) / PI.pw(0.5)
        }),
        "parabolic" => {
            Function::from_fn(move |x: C| C::real(br) * ((x * 2.0 / len - (x / len).pw(2.0)) / 1.0))
        }
        "powerseries" => {
            let p = power.expect("power required for powerseries nose cone");
            Function::from_fn(move |x: C| C::real(br) * (x / len).pw(p))
        }
        other => panic!("Nose Cone kind '{other}' not found"),
    }
}

/// `NoseCone.evaluate_nose_shape`: with bluffness the tip is replaced by a
/// sphere of radius `bluffness * base_radius`, tangent to the nose curve; the
/// tangent point is found with `fsolve`. Returns the effective nose length
/// (RocketPy only replaces the length if it changes by at least 1 mm).
fn bluff_nose_length(
    kind_raw: &str,
    shape: &Function,
    br: f64,
    len: f64,
    bluffness: Option<f64>,
) -> f64 {
    let Some(b) = bluffness.filter(|&b| b != 0.0) else {
        return len;
    };
    let r_circle = b * br;
    // x + y(x) * y'(x) (complex step on a NumPy float64)
    let find_x_intercept = |x: f64| x + shape.get(x) * shape.differentiate_complex_step_np(x);
    let find_radius = |x: f64| (shape.get(x).pw(2.0) + (x - find_x_intercept(x)).pw(2.0)).pw(0.5);
    if kind_raw == "elliptical" {
        let test_circle = (r_circle.pw(2.0) - (1e-03 - r_circle).pw(2.0)).sqrt();
        if test_circle <= shape.get(1e-03) {
            return len; // RocketPy warns: bluffness too small, effective bluffness 0
        }
    }
    let x_init = crate::minpack::fsolve(
        &mut |x: &[f64]| vec![find_radius(x[0]) - r_circle],
        &[r_circle],
    )
    .x[0];
    let circle_center = find_x_intercept(x_init);
    // nosecone_x[-1] = (L - (center - r)) * linspace(0, 1, 127)[-1] ** 3
    let new_len = (len - (circle_center - r_circle)) * 1.0;
    if (new_len - len).abs() >= 0.001 {
        new_len
    } else {
        len
    }
}

fn fin_num_correction(n: usize) -> f64 {
    let corrector = [2.37, 2.74, 2.99, 3.24];
    if (5..=8).contains(&n) {
        corrector[n - 5]
    } else {
        n as f64 / 2.0
    }
}

/// Build clalpha (multiple fins) and roll parameters exactly like
/// `_BaseFin.evaluate_single_fin_lift_coefficient` and `Fins`.
fn fin_set(
    name: String,
    n: usize,
    rocket_radius: f64,
    cant_angle: f64,
    cpz: f64,
    g: FinGeometry,
    airfoil: Option<&Airfoil>,
) -> AeroSurface {
    let reference_area = PI * rocket_radius.pw(2.0);
    let reference_length = 2.0 * rocket_radius;
    let clalpha2d_incompressible = airfoil.map_or(2.0 * PI, Airfoil::clalpha2d_incompressible);
    // clalpha2D = Function(lambda mach: cl2d_inc / beta(mach))
    let clalpha2d = Function::from_real_fn(move |m| clalpha2d_incompressible / beta(m));
    // planform_correlation_parameter = 2*pi*AR / (clalpha2D * cos(gamma_c))
    let pcp = clalpha2d.muls(g.gamma_c.cos()).rdivs(2.0 * PI * g.ar);
    let (af, gamma_c) = (g.af, g.gamma_c);
    let c2 = clalpha2d.clone();
    let p2 = pcp;
    let clalpha_single_fin = Function::from_real_fn(move |mach| {
        let pc = p2.get(mach);
        (c2.get(mach) * pc * (af / reference_area) * gamma_c.cos())
            / (2.0 + p2.get(mach) * (1.0 + (2.0 / p2.get(mach)).pw(2.0)).sqrt())
    });
    let clalpha = clalpha_single_fin.rmuls(fin_num_correction(n) * g.lift_interference_factor);
    let cant_angle_rad = cant_angle.to_radians();
    let clf_delta = clalpha_single_fin
        .rmuls(g.roll_forcing_interference_factor * n as f64 * (g.yma + rocket_radius))
        .divs(reference_length);
    let cld_omega = clalpha_single_fin
        .rmuls(2.0 * g.roll_damping_interference_factor * n as f64)
        .muls(cant_angle_rad.cos())
        .muls(g.roll_geometrical_constant)
        .divs(reference_area * reference_length.pw(2.0));
    AeroSurface {
        name,
        reference_area,
        reference_length,
        reference_length_sq: reference_length.pw(2.0),
        rocket_radius,
        cpx: 0.0,
        cpy: 0.0,
        cpz,
        clalpha,
        roll: Some(RollParameters {
            clf_delta,
            cld_omega,
            cant_angle_rad,
        }),
        rotation_surface_to_body: Matrix::new([
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
        ]),
        generic: None,
    }
}

impl AeroSurface {
    pub fn from_config(cfg: &SurfaceConfig, rocket_radius_default: f64) -> AeroSurface {
        AeroSurface::from_config_with(cfg, rocket_radius_default, Corrections::rocketpy())
    }

    /// As [`AeroSurface::from_config`], with optional corrections (#11).
    pub fn from_config_with(
        cfg: &SurfaceConfig,
        rocket_radius_default: f64,
        corr: Corrections,
    ) -> AeroSurface {
        let rot = Matrix::new([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]);
        match cfg {
            SurfaceConfig::NoseCone {
                length,
                kind,
                base_radius,
                bluffness,
                power,
                name,
                ..
            } => {
                let base_radius = base_radius.unwrap_or(rocket_radius_default);
                let rocket_radius = base_radius;
                let length = *length;
                let kind_norm = kind.replace(' ', "").to_lowercase();
                if kind_norm == "powerseries" && bluffness.is_some_and(|b| b != 0.0) {
                    panic!(
                        "Parameter 'bluffness' must be None or 0 when using a nose cone kind 'powerseries'."
                    );
                }
                if let Some(b) = bluffness {
                    assert!(
                        (0.0..=1.0).contains(b),
                        "Bluffness ratio of {b} is out of range. It must be between 0 and 1."
                    );
                }
                let k = match kind_norm.as_str() {
                    "conical" => 2.0 / 3.0,
                    "lvhaack" => 0.563,
                    "tangent" | "tangentogive" | "ogive" => {
                        let rho = (base_radius.pw(2.0) + length.pw(2.0)) / (2.0 * base_radius);
                        let volume = PI
                            * (length * rho.pw(2.0)
                                - (length.pw(3.0)) / 3.0
                                - (rho - base_radius) * rho.pw(2.0) * (length / rho).asin());
                        let area = PI * base_radius.pw(2.0);
                        1.0 - volume / (area * length)
                    }
                    "elliptical" => 1.0 / 3.0,
                    "vonkarman" => 0.5,
                    "parabolic" => 0.5,
                    "powerseries" => {
                        let p = power.expect("power required for powerseries nose cone");
                        (2.0 * p) / ((2.0 * p) + 1.0)
                    }
                    other => panic!("Nose Cone kind '{other}' not found"),
                };
                let shape = nose_shape(&kind_norm, base_radius, length, *power);
                // k uses the nominal length; the CP uses the (bluffness-reduced) length.
                let kind_check = if corr.bluffness_kind_case {
                    kind_norm.as_str()
                } else {
                    kind.as_str()
                };
                let length = bluff_nose_length(kind_check, &shape, base_radius, length, *bluffness);
                let radius_ratio = base_radius / rocket_radius;
                let cla = 2.0 * radius_ratio.pw(2.0);
                AeroSurface {
                    name: name.clone(),
                    reference_area: PI * rocket_radius.pw(2.0),
                    reference_length: 2.0 * rocket_radius,
                    reference_length_sq: (2.0 * rocket_radius).pw(2.0),
                    rocket_radius,
                    cpx: 0.0,
                    cpy: 0.0,
                    cpz: k * length,
                    clalpha: Function::from_fn(move |_m: C| C::real(cla)),
                    roll: None,
                    rotation_surface_to_body: rot,
                    generic: None,
                }
            }
            SurfaceConfig::TrapezoidalFins {
                n,
                root_chord,
                tip_chord,
                span,
                cant_angle,
                sweep_length,
                sweep_angle,
                radius,
                airfoil,
                name,
                ..
            } => {
                let r = radius.unwrap_or(rocket_radius_default);
                let sweep_length = match (sweep_length, sweep_angle) {
                    (Some(_), Some(_)) => {
                        panic!("Cannot use sweep_length and sweep_angle together")
                    }
                    (_, Some(a)) => a.to_radians().tan() * span,
                    (Some(l), None) => *l,
                    (None, None) => root_chord - tip_chord,
                };
                let g = trapezoidal_geometry(*root_chord, *tip_chord, *span, r, sweep_length);
                let (cr, ct) = (*root_chord, *tip_chord);
                let cpz = (sweep_length / 3.0) * ((cr + 2.0 * ct) / (cr + ct))
                    + (1.0 / 6.0) * (cr + ct - cr * ct / (cr + ct));
                fin_set(name.clone(), *n, r, *cant_angle, cpz, g, airfoil.as_ref())
            }
            SurfaceConfig::EllipticalFins {
                n,
                root_chord,
                span,
                cant_angle,
                radius,
                airfoil,
                name,
                ..
            } => {
                let r = radius.unwrap_or(rocket_radius_default);
                let g = elliptical_geometry(*root_chord, *span, r);
                fin_set(
                    name.clone(),
                    *n,
                    r,
                    *cant_angle,
                    0.288 * root_chord,
                    g,
                    airfoil.as_ref(),
                )
            }
            SurfaceConfig::FreeFormFins {
                n,
                shape_points,
                cant_angle,
                radius,
                airfoil,
                name,
                ..
            } => {
                let r = radius.unwrap_or(rocket_radius_default);
                let (_root_chord, span) = free_form_dimensions(shape_points);
                let (g, cpz) = free_form_geometry(shape_points, span, r);
                fin_set(name.clone(), *n, r, *cant_angle, cpz, g, airfoil.as_ref())
            }
            SurfaceConfig::Tail {
                top_radius,
                bottom_radius,
                length,
                radius,
                name,
                ..
            } => {
                let rr = radius.unwrap_or(rocket_radius_default);
                let (tr, br) = (*top_radius, *bottom_radius);
                let cla = 2.0 * ((br / rr).pw(2.0) - (tr / rr).pw(2.0));
                let r = tr / br;
                let cpz = (length / 3.0) * (1.0 + (1.0 - r) / (1.0 - r.pw(2.0)));
                AeroSurface {
                    name: name.clone(),
                    reference_area: PI * rr.pw(2.0),
                    reference_length: 2.0 * rr,
                    reference_length_sq: (2.0 * rr).pw(2.0),
                    rocket_radius: rr,
                    cpx: 0.0,
                    cpy: 0.0,
                    cpz,
                    clalpha: Function::from_fn(move |_m: C| C::real(cla)),
                    roll: None,
                    rotation_surface_to_body: rot,
                    generic: None,
                }
            }
            SurfaceConfig::GenericSurface {
                reference_area,
                reference_length,
                coefficients,
                center_of_pressure,
                name,
                ..
            } => AeroSurface {
                name: name.clone(),
                reference_area: *reference_area,
                reference_length: *reference_length,
                reference_length_sq: reference_length.pw(2.0),
                rocket_radius: rocket_radius_default,
                cpx: center_of_pressure[0],
                cpy: center_of_pressure[1],
                cpz: center_of_pressure[2],
                clalpha: Function::constant(0.0),
                roll: None,
                rotation_surface_to_body: Matrix::identity(),
                generic: Some(GenericModel::Nonlinear(Box::new(coefficients.clone()))),
            },
            SurfaceConfig::LinearGenericSurface {
                reference_area,
                reference_length,
                coefficients,
                center_of_pressure,
                name,
                ..
            } => AeroSurface {
                name: name.clone(),
                reference_area: *reference_area,
                reference_length: *reference_length,
                reference_length_sq: reference_length.pw(2.0),
                rocket_radius: rocket_radius_default,
                cpx: center_of_pressure[0],
                cpy: center_of_pressure[1],
                cpz: center_of_pressure[2],
                clalpha: Function::constant(0.0),
                roll: None,
                rotation_surface_to_body: Matrix::identity(),
                generic: Some(GenericModel::Linear(Box::new(coefficients.clone()))),
            },
        }
    }

    /// Combined generic-surface coefficients at one input point, if this is a
    /// generic surface.
    pub fn coefficient_probe(&self, x: &[f64; 7]) -> Option<[f64; 6]> {
        self.generic.as_ref().map(|g| g.coefficient_probe(x))
    }

    /// `compute_forces_and_moments` -> (R1, R2, R3, M1, M2, M3) in body frame.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors AeroSurface.compute_forces_and_moments argument for argument"
    )]
    pub fn compute_forces_and_moments(
        &self,
        stream_velocity: Vector,
        stream_speed: f64,
        stream_mach: f64,
        rho: f64,
        cp: Vector,
        omega: Vector,
        reynolds: f64,
    ) -> [f64; 6] {
        if let Some(generic) = &self.generic {
            return generic.compute(
                self.reference_area,
                self.reference_length,
                stream_velocity,
                stream_speed,
                stream_mach,
                rho,
                cp,
                omega,
                reynolds,
            );
        }
        let (mut r1, mut r2, r3) = (0.0, 0.0, 0.0);
        let (mut m1, mut m2) = (0.0, 0.0);
        let cpz = cp.z;
        let (vx, vy, vz) = (stream_velocity.x, stream_velocity.y, stream_velocity.z);
        // (each power below is computed once; RocketPy evaluates the same
        // expressions twice, with identical results)
        let vxy2 = vx.pw(2.0) + vy.pw(2.0);
        let speed2 = stream_speed.pw(2.0);
        if vxy2 != 0.0 {
            let vzn = vz / stream_speed;
            if -vzn < 1.0 {
                let attack_angle = (-vzn).acos();
                let c_lift = self.clalpha.get(stream_mach) * attack_angle;
                let lift = 0.5 * rho * speed2 * self.reference_area * c_lift;
                let lift_dir_norm = vxy2.pw(0.5);
                let lift_xb = lift * (vx / lift_dir_norm);
                let lift_yb = lift * (vy / lift_dir_norm);
                r1 = lift_xb;
                r2 = lift_yb;
                m1 = -cpz * lift_yb;
                m2 = cpz * lift_xb;
            }
        }
        let mut m3 = 0.0;
        if let Some(roll) = &self.roll {
            let m3_forcing = (1.0 / 2.0 * rho * speed2)
                * self.reference_area
                * self.reference_length
                * roll.clf_delta.get(stream_mach)
                * roll.cant_angle_rad;
            let m3_damping = (1.0 / 2.0 * rho * stream_speed)
                * self.reference_area
                * self.reference_length_sq
                * roll.cld_omega.get(stream_mach)
                * omega.z
                / 2.0;
            m3 = m3_forcing - m3_damping;
        }
        [r1, r2, r3, m1, m2, m3]
    }
}
