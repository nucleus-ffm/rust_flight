//! Port of `rocketpy.rocket.aero_surface` (nose cones, fin sets, tails).

use crate::pymath::PyPow;
use crate::complex::C;
use crate::function::Function;
use crate::vector_matrix::{Matrix, Vector};
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub enum SurfaceConfig {
    NoseCone {
        length: f64,
        kind: String,
        position: f64,
        base_radius: Option<f64>,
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
        name: String,
    },
    EllipticalFins {
        n: usize,
        root_chord: f64,
        span: f64,
        position: f64,
        cant_angle: f64,
        radius: Option<f64>,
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
}

impl SurfaceConfig {
    pub fn position(&self) -> f64 {
        match self {
            SurfaceConfig::NoseCone { position, .. }
            | SurfaceConfig::TrapezoidalFins { position, .. }
            | SurfaceConfig::EllipticalFins { position, .. }
            | SurfaceConfig::Tail { position, .. } => *position,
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
    pub rocket_radius: f64,
    pub cpx: f64,
    pub cpy: f64,
    pub cpz: f64,
    /// Lift coefficient derivative as a function of Mach.
    pub clalpha: Function,
    pub roll: Option<RollParameters>,
    pub rotation_surface_to_body: Matrix,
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
            + ((tau.pw(2.0) + 1.0).pw(2.0) / (tau.pw(2.0) * (tau - 1.0).pw(2.0))) * asin_term.pw(2.0)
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

fn trapezoidal_geometry(root_chord: f64, tip_chord: f64, span: f64, rocket_radius: f64, sweep_length: f64) -> FinGeometry {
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
            / (((tau + 1.0) * (tau - lambda)) / 2.0 - ((1.0 - lambda) * (tau.pw(3.0) - 1.0)) / (3.0 * (tau - 1.0)));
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
        root_chord * span * (3.0 * PI * span.pw(2.0) + 32.0 * r * span + 12.0 * PI * r.pw(2.0)) / 48.0;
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
                + 2.0 * r.pw(2.0) * (-(span.pw(2.0)) + r.pw(2.0)).sqrt()
                    * (span / (-(span.pw(2.0)) + r.pw(2.0)).sqrt()).atan()
                - PI * r.pw(2.0) * (-(span.pw(2.0)) + r.pw(2.0)).sqrt()))
            / (2.0 * span * (-(span.pw(2.0)) + r.pw(2.0)) * (span.pw(2.0) / 3.0 + PI * span * r / 4.0))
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

fn fin_num_correction(n: usize) -> f64 {
    let corrector = [2.37, 2.74, 2.99, 3.24];
    if (5..=8).contains(&n) { corrector[n - 5] } else { n as f64 / 2.0 }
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
) -> AeroSurface {
    let reference_area = PI * rocket_radius.pw(2.0);
    let reference_length = 2.0 * rocket_radius;
    let clalpha2d_incompressible = 2.0 * PI;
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
        rocket_radius,
        cpx: 0.0,
        cpy: 0.0,
        cpz,
        clalpha,
        roll: Some(RollParameters { clf_delta, cld_omega, cant_angle_rad }),
        rotation_surface_to_body: Matrix::new([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
    }
}

impl AeroSurface {
    pub fn from_config(cfg: &SurfaceConfig, rocket_radius_default: f64) -> AeroSurface {
        let rot = Matrix::new([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]);
        match cfg {
            SurfaceConfig::NoseCone { length, kind, base_radius, power, name, .. } => {
                let base_radius = base_radius.unwrap_or(rocket_radius_default);
                let rocket_radius = base_radius;
                let length = *length;
                let k = match kind.replace(' ', "").to_lowercase().as_str() {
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
                let radius_ratio = base_radius / rocket_radius;
                let cla = 2.0 * radius_ratio.pw(2.0);
                AeroSurface {
                    name: name.clone(),
                    reference_area: PI * rocket_radius.pw(2.0),
                    reference_length: 2.0 * rocket_radius,
                    rocket_radius,
                    cpx: 0.0,
                    cpy: 0.0,
                    cpz: k * length,
                    clalpha: Function::from_fn(move |_m: C| C::real(cla)),
                    roll: None,
                    rotation_surface_to_body: rot,
                }
            }
            SurfaceConfig::TrapezoidalFins {
                n, root_chord, tip_chord, span, cant_angle, sweep_length, sweep_angle, radius, name, ..
            } => {
                let r = radius.unwrap_or(rocket_radius_default);
                let sweep_length = match (sweep_length, sweep_angle) {
                    (Some(_), Some(_)) => panic!("Cannot use sweep_length and sweep_angle together"),
                    (_, Some(a)) => a.to_radians().tan() * span,
                    (Some(l), None) => *l,
                    (None, None) => root_chord - tip_chord,
                };
                let g = trapezoidal_geometry(*root_chord, *tip_chord, *span, r, sweep_length);
                let (cr, ct) = (*root_chord, *tip_chord);
                let cpz = (sweep_length / 3.0) * ((cr + 2.0 * ct) / (cr + ct)) + (1.0 / 6.0) * (cr + ct - cr * ct / (cr + ct));
                fin_set(name.clone(), *n, r, *cant_angle, cpz, g)
            }
            SurfaceConfig::EllipticalFins { n, root_chord, span, cant_angle, radius, name, .. } => {
                let r = radius.unwrap_or(rocket_radius_default);
                let g = elliptical_geometry(*root_chord, *span, r);
                fin_set(name.clone(), *n, r, *cant_angle, 0.288 * root_chord, g)
            }
            SurfaceConfig::Tail { top_radius, bottom_radius, length, radius, name, .. } => {
                let rr = radius.unwrap_or(rocket_radius_default);
                let (tr, br) = (*top_radius, *bottom_radius);
                let cla = 2.0 * ((br / rr).pw(2.0) - (tr / rr).pw(2.0));
                let r = tr / br;
                let cpz = (length / 3.0) * (1.0 + (1.0 - r) / (1.0 - r.pw(2.0)));
                AeroSurface {
                    name: name.clone(),
                    reference_area: PI * rr.pw(2.0),
                    reference_length: 2.0 * rr,
                    rocket_radius: rr,
                    cpx: 0.0,
                    cpy: 0.0,
                    cpz,
                    clalpha: Function::from_fn(move |_m: C| C::real(cla)),
                    roll: None,
                    rotation_surface_to_body: rot,
                }
            }
        }
    }

    /// `compute_forces_and_moments` -> (R1, R2, R3, M1, M2, M3) in body frame.
    #[inline]
    pub fn compute_forces_and_moments(
        &self,
        stream_velocity: Vector,
        stream_speed: f64,
        stream_mach: f64,
        rho: f64,
        cp: Vector,
        omega: Vector,
    ) -> [f64; 6] {
        let (mut r1, mut r2, r3) = (0.0, 0.0, 0.0);
        let (mut m1, mut m2) = (0.0, 0.0);
        let cpz = cp.z;
        let (vx, vy, vz) = (stream_velocity.x, stream_velocity.y, stream_velocity.z);
        if vx.pw(2.0) + vy.pw(2.0) != 0.0 {
            let vzn = vz / stream_speed;
            if -1.0 * vzn < 1.0 {
                let attack_angle = (-vzn).acos();
                let c_lift = self.clalpha.get(stream_mach) * attack_angle;
                let lift = 0.5 * rho * (stream_speed.pw(2.0)) * self.reference_area * c_lift;
                let lift_dir_norm = (vx.pw(2.0) + vy.pw(2.0)).pw(0.5);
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
            let m3_forcing = (1.0 / 2.0 * rho * stream_speed.pw(2.0))
                * self.reference_area
                * self.reference_length
                * roll.clf_delta.get(stream_mach)
                * roll.cant_angle_rad;
            let m3_damping = (1.0 / 2.0 * rho * stream_speed)
                * self.reference_area
                * (self.reference_length).pw(2.0)
                * roll.cld_omega.get(stream_mach)
                * omega.z
                / 2.0;
            m3 = m3_forcing - m3_damping;
        }
        [r1, r2, r3, m1, m2, m3]
    }
}
