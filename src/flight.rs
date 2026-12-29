//! Port of `rocketpy.Flight`: flight phases, time nodes, equations of motion,
//! event detection (rail exit, apogee, impact, parachute triggers) and the
//! post-processed outputs.

use crate::corrections::Corrections;
use crate::environment::Environment;
use crate::function::{Extrap, Function, Interp};
use crate::ode::{Method, Status};
use crate::pymath::PyPow;
use crate::rocket::{Rocket, Trigger, TriggerInput};
use crate::solver::{Dense, Solver};
use crate::tools::{
    calculate_cubic_hermite_coefficients, euler313_to_quaternions, find_root_linear_interpolation,
    find_roots_cubic_function,
};
use crate::vector_matrix::{Matrix, Vector};
use smallvec::{SmallVec, smallvec};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EquationsOfMotion {
    Standard,
    SolidPropulsion,
}

#[derive(Clone, Debug)]
pub struct FlightConfig {
    pub rail_length: f64,
    pub inclination: f64,
    pub heading: f64,
    /// `[t, x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3]`
    pub initial_solution: Option<Vec<f64>>,
    pub terminate_on_apogee: bool,
    pub max_time: f64,
    pub max_time_step: f64,
    pub min_time_step: f64,
    pub rtol: f64,
    pub atol: Option<Vec<f64>>,
    pub time_overshoot: bool,
    pub equations_of_motion: EquationsOfMotion,
    pub ode_solver: Method,
    /// Opt-in fixes for RocketPy quirks (#1, #2, #3, #8, #10, #14); the
    /// default reproduces RocketPy exactly.
    pub corrections: Corrections,
}

impl Default for FlightConfig {
    fn default() -> Self {
        FlightConfig {
            rail_length: 1.0,
            inclination: 80.0,
            heading: 90.0,
            initial_solution: None,
            terminate_on_apogee: false,
            max_time: 600.0,
            max_time_step: f64::INFINITY,
            min_time_step: 0.0,
            rtol: 1e-6,
            atol: None,
            time_overshoot: true,
            equations_of_motion: EquationsOfMotion::Standard,
            ode_solver: Method::RK45,
            corrections: Corrections::rocketpy(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Derivative {
    Rail1,
    Generalized,
    SolidPropulsion,
    Parachute,
}

/// Parameters set by the parachute-phase callbacks.
#[derive(Clone, Copy, Debug, Default)]
pub struct ParachuteState {
    pub cd_s: f64,
    pub radius: f64,
    pub height: f64,
    pub porosity: f64,
    pub added_mass_coefficient: f64,
}

#[derive(Clone, Debug)]
struct Phase {
    t: f64,
    derivative: Option<Derivative>,
    callback: Option<ParachuteState>,
    clear: bool,
}

#[derive(Clone, Debug)]
struct TimeNode {
    t: f64,
    /// Parachute indices in RocketPy's (merge) order; inline for <= 4.
    parachutes: SmallVec<[usize; 4]>,
    /// Discrete controller indices in RocketPy's (merge) order.
    controllers: SmallVec<[usize; 4]>,
}

/// The physics: equations of motion with access to rocket and environment.
pub struct Dynamics<'a> {
    pub rocket: &'a Rocket,
    pub env: &'a Environment,
    pub chute: ParachuteState,
    pub corrections: Corrections,
}

/// Post-processed quantities `[t, ax, ay, az, alpha1, alpha2, alpha3, R1, R2, R3, M1, M2, M3, net_thrust]`.
pub type PostRow = [f64; 14];

impl<'a> Dynamics<'a> {
    pub fn eval(
        &self,
        d: Derivative,
        t: f64,
        u: &[f64],
        post: Option<&mut Vec<PostRow>>,
    ) -> Vec<f64> {
        self.eval_inner(d, t, u, post)
    }

    fn eval_inner(
        &self,
        d: Derivative,
        t: f64,
        u: &[f64],
        post: Option<&mut Vec<PostRow>>,
    ) -> Vec<f64> {
        match d {
            Derivative::Rail1 => self.udot_rail1(t, u, post),
            Derivative::Generalized => self.u_dot_generalized(t, u, post),
            Derivative::SolidPropulsion => self.u_dot(t, u, post),
            Derivative::Parachute => self.u_dot_parachute(t, u, post),
        }
    }

    fn net_thrust(&self, t: f64, z: f64) -> f64 {
        let motor = &self.rocket.motor;
        let pressure = self.env.pressure.get(z);
        (motor.thrust.get(t) + motor.pressure_thrust(pressure)).max(0.0)
    }

    pub fn udot_rail1(&self, t: f64, u: &[f64], post: Option<&mut Vec<PostRow>>) -> Vec<f64> {
        let (z, vx, vy, vz) = (u[2], u[3], u[4], u[5]);
        let (e0, e1, e2, e3) = (u[6], u[7], u[8], u[9]);
        let env = self.env;
        let total_mass_at_t = self.rocket.total_mass.get(t);
        let fsv = Vector::new(
            env.wind_velocity_x.get(z) - vx,
            env.wind_velocity_y.get(z) - vy,
            -vz,
        );
        let free_stream_speed = fsv.norm();
        let free_stream_mach = free_stream_speed / env.speed_of_sound.get(z);
        let rho = env.density.get(z);
        let motor_burning =
            self.rocket.motor.burn_start_time < t && t < self.rocket.motor.burn_out_time;
        let drag_coeff = if self.corrections.rail_power_off_drag && !motor_burning {
            self.rocket.power_off_drag.get(free_stream_mach) // docs/known-rocketpy-bugs.md #10
        } else {
            self.rocket.power_on_drag.get(free_stream_mach)
        };
        let pressure = env.pressure.get(z);
        let motor = &self.rocket.motor;
        let net_thrust = (motor.thrust.get(t) + motor.pressure_thrust(pressure)).max(0.0);
        let r3 = -0.5 * rho * (free_stream_speed.pw(2.0)) * self.rocket.area * drag_coeff;
        let a3 = (r3 + net_thrust) / total_mass_at_t
            - (e0.pw(2.0) - e1.pw(2.0) - e2.pw(2.0) + e3.pw(2.0)) * env.gravity.get(z);
        let (ax, ay, az) = if a3 > 0.0 {
            (
                2.0 * (e1 * e3 + e0 * e2) * a3,
                2.0 * (e2 * e3 - e0 * e1) * a3,
                (1.0 - 2.0 * (e1.pw(2.0) + e2.pw(2.0))) * a3,
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        if let Some(post) = post {
            self.u_dot_generalized(t, u, Some(post));
            let last = post.last_mut().unwrap();
            last[1] = ax;
            last[2] = ay;
            last[3] = az;
            last[4] = 0.0;
            last[5] = 0.0;
            last[6] = 0.0;
        }
        vec![vx, vy, vz, ax, ay, az, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    pub fn u_dot_generalized(
        &self,
        t: f64,
        u: &[f64],
        post: Option<&mut Vec<PostRow>>,
    ) -> Vec<f64> {
        let rocket = self.rocket;
        let env = self.env;
        let motor = &rocket.motor;
        let z = u[2];
        let (vx, vy, vz) = (u[3], u[4], u[5]);
        let (e0, e1, e2, e3) = (u[6], u[7], u[8], u[9]);
        let (omega1, omega2, omega3) = (u[10], u[11], u[12]);
        let v = Vector::new(vx, vy, vz);
        let w = Vector::new(omega1, omega2, omega3);

        let total_mass = rocket.total_mass.get(t);
        let total_mass_dot = rocket.total_mass_flow_rate.get(t);
        let total_mass_ddot = rocket.total_mass_flow_rate.differentiate_complex_step(t);
        let r_cm_z = &rocket.com_to_cdm_function;
        let r_cm = Vector::new(0.0, 0.0, r_cm_z.get(t));
        let r_cm_dot = Vector::new(0.0, 0.0, r_cm_z.differentiate_complex_step(t));
        // docs/known-rocketpy-bugs.md #2: dx = 1e-6 amplifies round-off by ~1e12
        let dx = if self.corrections.smooth_r_cm_ddot {
            1e-3
        } else {
            1e-6
        };
        let r_cm_ddot = Vector::new(0.0, 0.0, r_cm_z.differentiate(t, dx, 2));
        let r_noz = Vector::new(0.0, 0.0, rocket.nozzle_to_cdm);
        let s_nozzle = rocket.nozzle_gyration_tensor;
        let inertia_tensor = rocket.inertia_tensor_at(t);
        let i_dot = rocket.inertia_tensor_derivative_at(t);

        let h = r_cm
            .cross_matrix()
            .mul_mat(&r_cm.cross_matrix().neg())
            .scale(total_mass);
        let i_cm = inertia_tensor.sub(&h);

        let k = Matrix::transformation([e0, e1, e2, e3]);
        let kt = k.transpose();

        let (mut r1, mut r2, mut r3, mut m1, mut m2, mut m3) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

        let rho = env.density.get(z);
        let wind_velocity_x = env.wind_velocity_x.get(z);
        let wind_velocity_y = env.wind_velocity_y.get(z);
        let wind_velocity = Vector::new(wind_velocity_x, wind_velocity_y, 0.0);
        let free_stream_velocity = wind_velocity - v;
        let free_stream_speed = free_stream_velocity.norm();
        let speed_of_sound = env.speed_of_sound.get(z);
        let free_stream_mach = free_stream_speed / speed_of_sound;

        let (net_thrust, drag_coeff) = if motor.burn_start_time < t && t < motor.burn_out_time {
            (
                self.net_thrust(t, z),
                rocket.power_on_drag.get(free_stream_mach),
            )
        } else {
            (0.0, rocket.power_off_drag.get(free_stream_mach))
        };
        r3 += -0.5 * rho * (free_stream_speed.pw(2.0)) * rocket.area * drag_coeff;
        for brakes in &rocket.air_brakes {
            if brakes.deployment_level() > 0.0 {
                let brakes_cd = brakes.drag_cd(free_stream_mach);
                let brakes_force = -0.5
                    * rho
                    * (free_stream_speed.pw(2.0))
                    * brakes.reference_area_or(rocket.area)
                    * brakes_cd;
                if brakes.override_rocket_drag {
                    r3 = brakes_force; // substitutes the rocket drag
                } else {
                    r3 += brakes_force;
                }
            }
        }

        let velocity_in_body_frame = kt.mul_vec(&v);
        for (idx, (surface, _)) in rocket.aerodynamic_surfaces.iter().enumerate() {
            let comp_cp = rocket.surfaces_cp_to_cdm[idx];
            let comp_vb = velocity_in_body_frame + (w ^ comp_cp);
            let comp_z = z + k.mul_vec(&comp_cp).z;
            let comp_wind_vx = env.wind_velocity_x.get(comp_z);
            let comp_wind_vy = env.wind_velocity_y.get(comp_z);
            let comp_wind_vb = kt.mul_vec(&Vector::new(comp_wind_vx, comp_wind_vy, 0.0));
            let comp_stream_velocity = comp_wind_vb - comp_vb;
            let comp_stream_speed = comp_stream_velocity.norm();
            let comp_stream_mach = comp_stream_speed / speed_of_sound;
            let comp_density = env.density.get(comp_z);
            let comp_dynamic_viscosity = env.dynamic_viscosity.get(comp_z);
            let comp_reynolds = comp_density * comp_stream_speed * surface.reference_length
                / comp_dynamic_viscosity;
            let f = surface.compute_forces_and_moments(
                comp_stream_velocity,
                comp_stream_speed,
                comp_stream_mach,
                rho,
                comp_cp,
                w,
                comp_reynolds,
            );
            r1 += f[0];
            r2 += f[1];
            r3 += f[2];
            m1 += f[3];
            m2 += f[4];
            m3 += f[5];
        }

        m1 += rocket.cp_eccentricity_y * r3 + rocket.thrust_eccentricity_y * net_thrust;
        m2 -= rocket.cp_eccentricity_x * r3 + rocket.thrust_eccentricity_x * net_thrust;
        m3 += rocket.cp_eccentricity_x * r2 - rocket.cp_eccentricity_y * r1;

        let weight_in_body_frame =
            kt.mul_vec(&Vector::new(0.0, 0.0, -total_mass * env.gravity.get(z)));

        let t00 = total_mass * r_cm;
        let t03 = (2.0 * total_mass_dot) * (r_noz - r_cm) - (2.0 * total_mass) * r_cm_dot;
        let t04 = Vector::new(0.0, 0.0, net_thrust)
            - total_mass * r_cm_ddot
            - (2.0 * total_mass_dot) * r_cm_dot
            + total_mass_ddot * (r_noz - r_cm);
        let t05 = s_nozzle.scale(total_mass_dot).sub(&i_dot);

        let t20 =
            ((w ^ t00) ^ w) + (w ^ t03) + t04 + weight_in_body_frame + Vector::new(r1, r2, r3);
        let t21 = (inertia_tensor.mul_vec(&w) ^ w) + t05.mul_vec(&w)
            - (weight_in_body_frame ^ r_cm)
            + Vector::new(m1, m2, m3);

        let w_dot = i_cm.inverse().mul_vec(&(t21 + (t20 ^ r_cm)));

        let e_dot = [
            0.5 * (-omega1 * e1 - omega2 * e2 - omega3 * e3),
            0.5 * (omega1 * e0 + omega3 * e2 - omega2 * e3),
            0.5 * (omega2 * e0 - omega3 * e1 + omega1 * e3),
            0.5 * (omega3 * e0 + omega2 * e1 - omega1 * e2),
        ];

        let ev = env.earth_rotation_vector;
        let w_earth = Vector::new(ev[0], ev[1], ev[2]);
        let v_dot = k.mul_vec(&(t20 / total_mass - (r_cm ^ w_dot))) - 2.0 * (w_earth ^ v);

        if let Some(post) = post {
            post.push([
                t, v_dot.x, v_dot.y, v_dot.z, w_dot.x, w_dot.y, w_dot.z, r1, r2, r3, m1, m2, m3,
                net_thrust,
            ]);
        }
        vec![
            vx, vy, vz, v_dot.x, v_dot.y, v_dot.z, e_dot[0], e_dot[1], e_dot[2], e_dot[3], w_dot.x,
            w_dot.y, w_dot.z,
        ]
    }

    /// Legacy `solid_propulsion` equations of motion (`Flight.u_dot`).
    pub fn u_dot(&self, t: f64, u: &[f64], post: Option<&mut Vec<PostRow>>) -> Vec<f64> {
        let rocket = self.rocket;
        let env = self.env;
        let motor = &rocket.motor;
        let z = u[2];
        let (vx, vy, vz) = (u[3], u[4], u[5]);
        let (e0, e1, e2, e3) = (u[6], u[7], u[8], u[9]);
        // RocketPy resets the angular velocities to zero here.
        // RocketPy zeroes the angular velocity here (docs/known-rocketpy-bugs.md #1)
        let (omega1, omega2, omega3) = if self.corrections.solid_propulsion_omega {
            (u[10], u[11], u[12])
        } else {
            (0.0, 0.0, 0.0)
        };
        let (mut r1, mut r2, mut m1, mut m2, mut m3) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let pressure = env.pressure.get(z);
        let (
            motor_i33,
            motor_i11,
            motor_i33_dot,
            motor_i11_dot,
            mass_flow_rate,
            propellant_mass,
            net_thrust,
        );
        if motor.burn_start_time < t && t < motor.burn_out_time {
            motor_i33 = motor.inertia[2].get(t);
            motor_i11 = motor.inertia[0].get(t);
            motor_i33_dot = motor.inertia[2].differentiate(t, 1e-6, 1);
            motor_i11_dot = motor.inertia[0].differentiate(t, 1e-6, 1);
            mass_flow_rate = motor.mass_flow_rate.get(t);
            propellant_mass = motor.propellant_mass.get(t);
            net_thrust = (motor.thrust.get(t) + motor.pressure_thrust(pressure)).max(0.0);
            m1 += rocket.thrust_eccentricity_y * net_thrust;
            m2 -= rocket.thrust_eccentricity_x * net_thrust;
        } else {
            motor_i33 = 0.0;
            motor_i11 = 0.0;
            motor_i33_dot = 0.0;
            motor_i11_dot = 0.0;
            mass_flow_rate = 0.0;
            propellant_mass = 0.0;
            net_thrust = 0.0;
        }
        let rocket_dry_i33 = rocket.dry_i[2];
        let rocket_dry_i11 = rocket.dry_i[0];
        let rocket_dry_mass = rocket.dry_mass;
        let total_mass_at_t = propellant_mass + rocket_dry_mass;
        let mu = (propellant_mass * rocket_dry_mass) / (propellant_mass + rocket_dry_mass);
        let b = -(rocket.center_of_propellant_position.get(0.0)
            - rocket.center_of_dry_mass_position)
            * rocket.csys;
        let c = rocket.nozzle_to_cdm;
        let nozzle_radius = motor.nozzle_radius;
        let a11 = 1.0 - 2.0 * (e2.pw(2.0) + e3.pw(2.0));
        let a12 = 2.0 * (e1 * e2 - e0 * e3);
        let a13 = 2.0 * (e1 * e3 + e0 * e2);
        let a21 = 2.0 * (e1 * e2 + e0 * e3);
        let a22 = 1.0 - 2.0 * (e1.pw(2.0) + e3.pw(2.0));
        let a23 = 2.0 * (e2 * e3 - e0 * e1);
        let a31 = 2.0 * (e1 * e3 - e0 * e2);
        let a32 = 2.0 * (e2 * e3 + e0 * e1);
        let a33 = 1.0 - 2.0 * (e1.pw(2.0) + e2.pw(2.0));
        let k = Matrix::new([[a11, a12, a13], [a21, a22, a23], [a31, a32, a33]]);
        let kt = k.transpose();
        let wind_velocity_x = env.wind_velocity_x.get(z);
        let wind_velocity_y = env.wind_velocity_y.get(z);
        let speed_of_sound = env.speed_of_sound.get(z);
        let fsv = Vector::new(wind_velocity_x - vx, wind_velocity_y - vy, -vz);
        let free_stream_speed = fsv.norm();
        let free_stream_mach = free_stream_speed / speed_of_sound;
        let rho = env.density.get(z);
        let drag_coeff = if t < motor.burn_out_time {
            rocket.power_on_drag.get(free_stream_mach)
        } else {
            rocket.power_off_drag.get(free_stream_mach)
        };
        let mut r3 = -0.5 * rho * (free_stream_speed.pw(2.0)) * rocket.area * drag_coeff;
        for brakes in &rocket.air_brakes {
            if brakes.deployment_level() > 0.0 {
                let brakes_cd = brakes.drag_cd(free_stream_mach);
                let brakes_force = -0.5
                    * rho
                    * (free_stream_speed.pw(2.0))
                    * brakes.reference_area_or(rocket.area)
                    * brakes_cd;
                if brakes.override_rocket_drag {
                    r3 = brakes_force;
                } else {
                    r3 += brakes_force;
                }
            }
        }
        m1 += rocket.cp_eccentricity_y * r3;
        m2 -= rocket.cp_eccentricity_x * r3;
        let vx_b = a11 * vx + a21 * vy + a31 * vz;
        let vy_b = a12 * vx + a22 * vy + a32 * vz;
        let vz_b = a13 * vx + a23 * vy + a33 * vz;
        let velocity_in_body_frame = Vector::new(vx_b, vy_b, vz_b);
        let w = Vector::new(omega1, omega2, omega3);
        for (idx, (surface, _)) in rocket.aerodynamic_surfaces.iter().enumerate() {
            let comp_cp = rocket.surfaces_cp_to_cdm[idx];
            let comp_vb = velocity_in_body_frame + (w ^ comp_cp);
            let comp_z = z + k.mul_vec(&comp_cp).z;
            let comp_wind_vb = kt.mul_vec(&Vector::new(
                env.wind_velocity_x.get(comp_z),
                env.wind_velocity_y.get(comp_z),
                0.0,
            ));
            let comp_stream_velocity = comp_wind_vb - comp_vb;
            let comp_stream_speed = comp_stream_velocity.norm();
            let comp_stream_mach = comp_stream_speed / speed_of_sound;
            let comp_density = env.density.get(comp_z);
            let comp_dynamic_viscosity = env.dynamic_viscosity.get(comp_z);
            let comp_reynolds = comp_density * comp_stream_speed * surface.reference_length
                / comp_dynamic_viscosity;
            let f = surface.compute_forces_and_moments(
                comp_stream_velocity,
                comp_stream_speed,
                comp_stream_mach,
                rho,
                comp_cp,
                w,
                comp_reynolds,
            );
            r1 += f[0];
            r2 += f[1];
            r3 += f[2];
            m1 += f[3];
            m2 += f[4];
            m3 += f[5];
        }
        m3 += rocket.cp_eccentricity_x * r2 - rocket.cp_eccentricity_y * r1;

        let common = motor_i11_dot
            + mass_flow_rate * (rocket_dry_mass - 1.0) * (b / total_mass_at_t).pw(2.0);
        let nozzle_term = mass_flow_rate
            * ((nozzle_radius / 2.0).pw(2.0) + (c - b * mu / rocket_dry_mass).pw(2.0));
        let alpha1 = (m1
            - (omega2
                * omega3
                * (rocket_dry_i33 + motor_i33 - rocket_dry_i11 - motor_i11 - mu * b.pw(2.0))
                + omega1 * (common - nozzle_term)))
            / (rocket_dry_i11 + motor_i11 + mu * b.pw(2.0));
        let alpha2 = (m2
            - (omega1
                * omega3
                * (rocket_dry_i11 + motor_i11 + mu * b.pw(2.0) - rocket_dry_i33 - motor_i33)
                + omega2 * (common - nozzle_term)))
            / (rocket_dry_i11 + motor_i11 + mu * b.pw(2.0));
        let alpha3 = (m3
            - omega3 * (motor_i33_dot - mass_flow_rate * (nozzle_radius.pw(2.0)) / 2.0))
            / (rocket_dry_i33 + motor_i33);
        let e0dot = 0.5 * (-omega1 * e1 - omega2 * e2 - omega3 * e3);
        let e1dot = 0.5 * (omega1 * e0 + omega3 * e2 - omega2 * e3);
        let e2dot = 0.5 * (omega2 * e0 - omega3 * e1 + omega1 * e3);
        let e3dot = 0.5 * (omega3 * e0 + omega2 * e1 - omega1 * e2);
        let l = Vector::new(
            (r1 - b * propellant_mass * (omega2.pw(2.0) + omega3.pw(2.0))
                - 2.0 * c * mass_flow_rate * omega2)
                / total_mass_at_t,
            (r2 + b * propellant_mass * (alpha3 + omega1 * omega2)
                + 2.0 * c * mass_flow_rate * omega1)
                / total_mass_at_t,
            (r3 - b * propellant_mass * (alpha2 - omega1 * omega3) + net_thrust) / total_mass_at_t,
        );
        let acc = k.mul_vec(&l);
        let (mut ax, mut ay, mut az) = (acc.x, acc.y, acc.z);
        az -= env.gravity.get(z);
        let ev = env.earth_rotation_vector;
        ax -= 2.0 * (vz * ev[1] - vy * ev[2]);
        ay -= 2.0 * (vx * ev[2]);
        az -= 2.0 * (-vx * ev[1]);
        if let Some(post) = post {
            post.push([
                t, ax, ay, az, alpha1, alpha2, alpha3, r1, r2, r3, m1, m2, m3, net_thrust,
            ]);
        }
        vec![
            vx, vy, vz, ax, ay, az, e0dot, e1dot, e2dot, e3dot, alpha1, alpha2, alpha3,
        ]
    }

    pub fn u_dot_parachute(&self, t: f64, u: &[f64], post: Option<&mut Vec<PostRow>>) -> Vec<f64> {
        let env = self.env;
        let (z, vx, vy, vz) = (u[2], u[3], u[4], u[5]);
        let rho = env.density.get(z);
        let wind_velocity_x = env.wind_velocity_x.get(z);
        let wind_velocity_y = env.wind_velocity_y.get(z);
        let mp = self.rocket.dry_mass;
        let c = &self.chute;
        let ma = c.added_mass_coefficient * rho * (2.0 / 3.0) * PI * c.radius.pw(2.0) * c.height;
        let freestream_x = vx - wind_velocity_x;
        let freestream_y = vy - wind_velocity_y;
        let freestream_z = vz;
        let free_stream_speed =
            (freestream_x.pw(2.0) + freestream_y.pw(2.0) + freestream_z.pw(2.0)).pw(0.5);
        let pseudo_drag = -0.5 * rho * c.cd_s * free_stream_speed;
        let dx = pseudo_drag * freestream_x;
        let dy = pseudo_drag * freestream_y;
        let dz = pseudo_drag * freestream_z;
        let mut ax = dx / (mp + ma);
        let mut ay = dy / (mp + ma);
        let mut az = (dz - mp * env.gravity.get(z)) / (mp + ma);
        let ev = env.earth_rotation_vector;
        ax -= 2.0 * (vz * ev[1] - vy * ev[2]);
        ay -= 2.0 * (vx * ev[2]);
        az -= 2.0 * (-vx * ev[1]);
        if let Some(post) = post {
            post.push([t, ax, ay, az, 0.0, 0.0, 0.0, dx, dy, dz, 0.0, 0.0, 0.0, 0.0]);
        }
        vec![vx, vy, vz, ax, ay, az, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }
}

pub struct Flight<'a> {
    pub rocket: &'a Rocket,
    pub env: &'a Environment,
    pub cfg: FlightConfig,
    pub atol: Vec<f64>,
    pub solution: Vec<Vec<f64>>,
    pub t: f64,
    pub t_initial: f64,
    pub t_final: f64,
    pub y_sol: Vec<f64>,
    pub out_of_rail_time: f64,
    pub out_of_rail_time_index: usize,
    pub out_of_rail_state: Option<Vec<f64>>,
    pub apogee_state: Option<Vec<f64>>,
    pub apogee: f64,
    pub apogee_time: f64,
    pub apogee_x: f64,
    pub apogee_y: f64,
    pub x_impact: f64,
    pub y_impact: f64,
    pub z_impact: f64,
    pub impact_velocity: f64,
    pub impact_state: Option<Vec<f64>>,
    /// (time, index into `rocket.parachutes`)
    pub parachute_events: Vec<(f64, usize)>,
    pub function_evaluations: Vec<usize>,
    pub effective_1rl: f64,
    pub effective_2rl: f64,
    /// Post-process rows accumulated during the simulation when controllers
    /// exist (RocketPy caches them because the air-brake deployment changes
    /// over time and cannot be reconstructed afterwards).
    post_processed: Vec<PostRow>,
    /// Snapshot of `Rocket._controllers` at construction (RocketPy copies the
    /// list in `__init_controllers`).
    controllers_active: bool,
    phases: Vec<Phase>,
    remaining_parachutes: Vec<usize>,
    chute: ParachuteState,
}

/// Python's `round(x, 7)` used as a dictionary key when merging time nodes.
fn round7_key(x: f64) -> String {
    format!("{:.7}", x)
}

/// `TimeNodes.merge` on a list sorted by time (as in RocketPy, which sorts
/// before merging): nodes whose times agree after `round(t, 7)` are merged
/// into the first one. Rounding is monotonic, so equal keys are adjacent;
/// identical times need no rounding, and the exact decimal comparison is
/// only needed for times less than ~1e-7 apart.
fn merge_nodes(nodes: Vec<TimeNode>) -> Vec<TimeNode> {
    let mut out: Vec<TimeNode> = Vec::with_capacity(nodes.len());
    for node in nodes {
        if let Some(last) = out.last_mut() {
            debug_assert!(last.t <= node.t, "merge_nodes expects sorted nodes");
            let same = last.t == node.t
                || ((node.t - last.t) <= 2e-7 * last.t.abs().max(1.0)
                    && round7_key(last.t) == round7_key(node.t));
            if same {
                last.parachutes.extend(node.parachutes);
                last.controllers.extend(node.controllers);
                continue;
            }
        }
        out.push(node);
    }
    out
}

fn parachute_nodes(
    rocket: &Rocket,
    parachutes: &[usize],
    t_init: f64,
    t_end: f64,
) -> Vec<TimeNode> {
    let mut nodes = vec![];
    for &p in parachutes {
        let interval = 1.0 / rocket.parachutes[p].sampling_rate;
        let i0 = (t_init / interval).ceil() as i64;
        let i1 = (t_end / interval).floor() as i64;
        for i in i0..=i1 {
            nodes.push(TimeNode {
                t: i as f64 * interval,
                parachutes: smallvec![p],
                controllers: smallvec![],
            });
        }
    }
    nodes
}

/// `TimeNodes.add_controllers`: sampling nodes of the discrete controllers
/// (continuous controllers are called after every solver step instead).
fn controller_nodes(rocket: &Rocket, t_init: f64, t_end: f64) -> Vec<TimeNode> {
    let mut nodes = vec![];
    for (i, controller) in rocket.controllers.borrow().iter().enumerate() {
        if controller.is_continuous() {
            continue;
        }
        let interval = 1.0 / controller.sampling_rate.unwrap();
        let i0 = (t_init / interval).ceil() as i64;
        let i1 = (t_end / interval).floor() as i64;
        for k in i0..=i1 {
            nodes.push(TimeNode {
                t: k as f64 * interval,
                parachutes: smallvec![],
                controllers: smallvec![i],
            });
        }
    }
    nodes
}

impl<'a> Flight<'a> {
    pub fn new(rocket: &'a Rocket, env: &'a Environment, cfg: FlightConfig) -> Flight<'a> {
        assert!(
            cfg.rail_length > 0.0,
            "Rail length must be a positive value."
        );
        let atol = cfg.atol.clone().unwrap_or_else(|| {
            let mut a = vec![1e-3; 6];
            a.extend([1e-6; 4]);
            a.extend([1e-3; 3]);
            a
        });
        let nozzle = rocket.nozzle_position;
        let (upper, lower) = match &rocket.rail_buttons {
            Some(rb) => (
                rb.buttons_distance * rocket.csys + rb.position.z,
                rb.position.z,
            ),
            None => (nozzle, nozzle),
        };
        let effective_1rl = cfg.rail_length - (nozzle - upper).abs();
        let effective_2rl = cfg.rail_length - (nozzle - lower).abs();

        let mut f = Flight {
            rocket,
            env,
            atol,
            solution: vec![],
            t: 0.0,
            t_initial: 0.0,
            t_final: 0.0,
            y_sol: vec![],
            out_of_rail_time: 0.0,
            out_of_rail_time_index: 0,
            out_of_rail_state: None,
            apogee_state: None,
            apogee: 0.0,
            apogee_time: 0.0,
            apogee_x: 0.0,
            apogee_y: 0.0,
            x_impact: 0.0,
            y_impact: 0.0,
            z_impact: 0.0,
            impact_velocity: 0.0,
            impact_state: None,
            parachute_events: vec![],
            function_evaluations: vec![],
            effective_1rl,
            effective_2rl,
            post_processed: vec![],
            controllers_active: !rocket.controllers.borrow().is_empty(),
            phases: vec![],
            remaining_parachutes: (0..rocket.parachutes.len()).collect(),
            chute: ParachuteState::default(),
            cfg,
        };
        // __init_controllers: reset controllable objects (air brakes) to their
        // initial state before the simulation starts.
        for brakes in &rocket.air_brakes {
            brakes.reset();
        }
        let generalized = match f.cfg.equations_of_motion {
            EquationsOfMotion::Standard => Derivative::Generalized,
            EquationsOfMotion::SolidPropulsion => Derivative::SolidPropulsion,
        };
        // __init_flight_state
        let (initial_solution, initial_derivative) = match &f.cfg.initial_solution {
            None => {
                let psi = (-f.cfg.heading).to_radians();
                let theta = (f.cfg.inclination - 90.0).to_radians();
                let mut phi = 0.0;
                if let Some(rb) = &rocket.rail_buttons {
                    phi += if rocket.csys == 1.0 {
                        rb.angular_position_rad()
                    } else {
                        2.0 * PI - rb.angular_position_rad()
                    };
                }
                let e = euler313_to_quaternions(phi, theta, psi);
                (
                    vec![
                        0.0,
                        0.0,
                        0.0,
                        env.elevation,
                        0.0,
                        0.0,
                        0.0,
                        e[0],
                        e[1],
                        e[2],
                        e[3],
                        0.0,
                        0.0,
                        0.0,
                    ],
                    Derivative::Rail1,
                )
            }
            Some(sol) => {
                f.out_of_rail_state = Some(sol[1..].to_vec());
                f.out_of_rail_time = sol[0];
                f.out_of_rail_time_index = 0;
                (sol.clone(), generalized)
            }
        };
        f.t_initial = initial_solution[0];
        f.solution.push(initial_solution.clone());
        f.t = f.t_initial;
        f.y_sol = initial_solution[1..].to_vec();
        if f.controllers_active {
            // RocketPy evaluates the initial derivative with post-processing
            // when controllers exist (`__init_flight_state`).
            let dynamics = Dynamics {
                rocket,
                env,
                chute: f.chute,
                corrections: f.cfg.corrections,
            };
            dynamics.eval(
                initial_derivative,
                f.t_initial,
                &f.y_sol,
                Some(&mut f.post_processed),
            );
        }
        f.phases = vec![
            Phase {
                t: f.t_initial,
                derivative: Some(initial_derivative),
                callback: None,
                clear: false,
            },
            Phase {
                t: f.cfg.max_time,
                derivative: None,
                callback: None,
                clear: true,
            },
        ];
        f.simulate(generalized);
        f
    }

    fn dynamics(&self) -> Dynamics<'a> {
        Dynamics {
            rocket: self.rocket,
            env: self.env,
            chute: self.chute,
            corrections: self.cfg.corrections,
        }
    }

    // ------------------------------------------------------------ phases
    /// `FlightPhases.add` (insertion with the same tie-breaking rules).
    fn add_phase(&mut self, mut phase: Phase, index: Option<i64>) {
        if self.phases.is_empty() {
            self.phases.push(phase);
            return;
        }
        let len = self.phases.len() as i64;
        match index {
            None => {
                let prev_t = self.phases.last().unwrap().t;
                if phase.t > prev_t {
                    self.phases.push(phase);
                    return;
                }
                if phase.t == prev_t {
                    phase.t += 1e-7;
                }
                let idx = if phase.t < prev_t { Some(-2) } else { None };
                self.add_phase(phase, idx);
            }
            Some(index) => {
                let norm = |i: i64| -> usize {
                    if i < 0 {
                        (len + i) as usize
                    } else {
                        i as usize
                    }
                };
                let next_t = self.phases[norm(index)].t;
                let prev_t = self.phases[norm(index - 1)].t;
                if prev_t < phase.t && phase.t < next_t {
                    self.phases.insert(norm(index), phase);
                    return;
                }
                let adjust = if phase.t == prev_t || phase.t == next_t {
                    1e-7
                } else {
                    0.0
                };
                let new_index = if phase.t < prev_t {
                    index - 1
                } else if phase.t > next_t {
                    index + 1
                } else {
                    index
                };
                phase.t += adjust;
                self.add_phase(phase, Some(new_index));
            }
        }
    }

    fn make_solver(&self, derivative: Derivative, t0: f64, t_bound: f64) -> Solver {
        let dynamics = self.dynamics();
        let mut fun = |t: f64, y: &[f64]| dynamics.eval(derivative, t, y, None);
        Solver::new(
            &mut fun,
            self.cfg.ode_solver,
            t0,
            &self.y_sol,
            t_bound,
            self.cfg.max_time_step,
            self.cfg.min_time_step,
            self.cfg.rtol,
            &self.atol,
        )
    }

    fn simulate(&mut self, generalized: Derivative) {
        let mut pi = 0usize;
        while pi + 1 < self.phases.len() {
            let time_bound = self.phases[pi + 1].t;
            if let Some(cb) = self.phases[pi].callback {
                self.chute = cb;
            }
            self.function_evaluations.push(0);
            let derivative = self.phases[pi]
                .derivative
                .expect("phase without derivative");
            let phase_t = self.phases[pi].t;
            let phase_clear = self.phases[pi].clear;
            let mut solver = self.make_solver(derivative, phase_t, time_bound);

            // time nodes
            let mut nodes = vec![TimeNode {
                t: phase_t,
                parachutes: SmallVec::new(),
                controllers: SmallVec::new(),
            }];
            if !self.cfg.time_overshoot {
                nodes.extend(parachute_nodes(
                    self.rocket,
                    &self.remaining_parachutes,
                    phase_t,
                    time_bound,
                ));
                // Discrete controllers get regular nodes; continuous ones
                // are called after every solver step.
                nodes.extend(controller_nodes(self.rocket, phase_t, time_bound));
            }
            nodes.push(TimeNode {
                t: time_bound,
                parachutes: SmallVec::new(),
                controllers: SmallVec::new(),
            });
            nodes.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap());
            let mut nodes = merge_nodes(nodes);
            if phase_clear {
                nodes[0].parachutes.clear();
            }

            let mut ni = 0usize;
            while ni + 1 < nodes.len() {
                solver.set_t_bound(nodes[ni + 1].t);
                solver.set_status(Status::Running);

                // Discrete controllers at regular nodes (time_overshoot =
                // False); RocketPy calls them before the parachute triggers.
                for ci in nodes[ni].controllers.clone() {
                    self.rocket.controllers.borrow()[ci].call(
                        self.t,
                        &self.y_sol,
                        &self.solution,
                        &self.rocket.air_brakes,
                        self.env,
                    );
                }

                // Parachute triggers at regular nodes (time_overshoot = False).
                // RocketPy's inline loop in `__simulate` deploys every
                // parachute that triggers at this node (u_dot at `self.t`);
                // its second pass, `__check_and_handle_parachute_triggers`,
                // re-evaluates the same pure triggers and then skips the
                // already deployed ones, so it never changes the outcome.
                let node_t = nodes[ni].t;
                let node_paras = nodes[ni].parachutes.clone();
                let mut triggered_here = false;
                for p in node_paras {
                    let y = self.y_sol.clone();
                    let on_rail = self.cfg.corrections.no_parachutes_on_rail
                        && derivative == Derivative::Rail1;
                    if !on_rail
                        && self.remaining_parachutes.contains(&p)
                        && self.evaluate_trigger(p, &y, self.t, derivative)
                    {
                        self.deploy_parachute(p, node_t, pi, derivative);
                        nodes.truncate(ni + 1);
                        nodes.push(TimeNode {
                            t: self.t,
                            parachutes: SmallVec::new(),
                            controllers: SmallVec::new(),
                        });
                        solver.set_status(Status::Finished);
                        self.parachute_events.push((self.t, p));
                        triggered_here = true;
                    }
                }
                if triggered_here {
                    ni += 1;
                    continue;
                }

                while solver.status() == Status::Running {
                    {
                        let dynamics = self.dynamics();
                        let mut fun = |t: f64, y: &[f64]| dynamics.eval(derivative, t, y, None);
                        solver.step(&mut fun);
                    }
                    if solver.status() == Status::Failed {
                        panic!("ODE solver failed at t = {}", solver.t());
                    }
                    let mut row = Vec::with_capacity(14);
                    row.push(solver.t());
                    row.extend_from_slice(solver.y());
                    self.solution.push(row);
                    self.function_evaluations.push(solver.nfev());
                    self.t = solver.t();
                    self.y_sol = solver.y().to_vec();

                    // Continuous controllers run after every solver step.
                    self.call_continuous_controllers();

                    if self.check_simulation_events(
                        &mut solver,
                        derivative,
                        generalized,
                        pi,
                        &mut nodes,
                        ni,
                    ) {
                        break;
                    }
                    if self.cfg.time_overshoot
                        && self.process_overshootable_nodes(
                            &mut solver,
                            derivative,
                            pi,
                            phase_t,
                            phase_clear,
                            &mut nodes,
                            ni,
                        )
                    {
                        break;
                    }

                    // With controllers RocketPy post-processes every step at
                    // simulation time, before the air-brake deployment can
                    // change again.
                    if self.controllers_active {
                        self.push_post_process(derivative);
                    }
                }
                ni += 1;
            }
            pi += 1;
        }
        self.t_final = self.t;
    }

    fn call_continuous_controllers(&self) {
        for controller in self.rocket.controllers.borrow().iter() {
            if controller.is_continuous() {
                controller.call(
                    self.t,
                    &self.y_sol,
                    &self.solution,
                    &self.rocket.air_brakes,
                    self.env,
                );
            }
        }
    }

    fn push_post_process(&mut self, derivative: Derivative) {
        let dynamics = Dynamics {
            rocket: self.rocket,
            env: self.env,
            chute: self.chute,
            corrections: self.cfg.corrections,
        };
        dynamics.eval(
            derivative,
            self.t,
            &self.y_sol,
            Some(&mut self.post_processed),
        );
    }

    fn dense(&self, solver: &mut Solver, derivative: Derivative) -> Dense {
        let dynamics = self.dynamics();
        let mut fun = |t: f64, y: &[f64]| dynamics.eval(derivative, t, y, None);
        solver.dense_output(&mut fun)
    }

    fn finish_phase(solver: &mut Solver, nodes: &mut Vec<TimeNode>, ni: usize, t: f64) {
        nodes.truncate(ni + 1);
        nodes.push(TimeNode {
            t,
            parachutes: SmallVec::new(),
            controllers: SmallVec::new(),
        });
        solver.set_status(Status::Finished);
    }

    fn check_simulation_events(
        &mut self,
        solver: &mut Solver,
        derivative: Derivative,
        generalized: Derivative,
        pi: usize,
        nodes: &mut Vec<TimeNode>,
        ni: usize,
    ) -> bool {
        let elev = self.env.elevation;
        let y = &self.y_sol;
        if self.out_of_rail_state.is_none()
            && y[0].pw(2.0) + y[1].pw(2.0) + (y[2] - elev).pw(2.0) >= self.effective_1rl.pw(2.0)
        {
            return self.handle_out_of_rail(solver, derivative, generalized, pi, nodes, ni);
        }
        if self.apogee_state.is_none() && y[5] < 0.0 {
            return self.handle_apogee(solver, derivative, pi, nodes, ni);
        }
        if y[2] < elev {
            return self.handle_impact(solver, derivative, pi, nodes, ni);
        }
        false
    }

    fn handle_out_of_rail(
        &mut self,
        solver: &mut Solver,
        derivative: Derivative,
        generalized: Derivative,
        pi: usize,
        nodes: &mut Vec<TimeNode>,
        ni: usize,
    ) -> bool {
        let elev = self.env.elevation;
        let n = self.solution.len();
        self.solution[n - 2][3] -= elev;
        self.solution[n - 1][3] -= elev;
        let e2 = self.effective_1rl.pw(2.0);
        let (s0, s1) = (&self.solution[n - 2], &self.solution[n - 1]);
        let sumsq = |s: &Vec<f64>| 0.0 + s[1].pw(2.0) + s[2].pw(2.0) + s[3].pw(2.0);
        let sumdot = |s: &Vec<f64>| 2.0 * (0.0 + s[1] * s[4] + s[2] * s[5] + s[3] * s[6]);
        let y0 = sumsq(s0) - e2;
        let yp0 = sumdot(s0);
        let t1 = s1[0] - s0[0];
        let y1 = sumsq(s1) - e2;
        let yp1 = sumdot(s1);
        self.solution[n - 2][3] += elev;
        self.solution[n - 1][3] += elev;
        let (mut a, b, c, d) = calculate_cubic_hermite_coefficients(
            0.0,
            solver.step_size().unwrap(),
            y0,
            yp0,
            y1,
            yp1,
        );
        if !self.cfg.corrections.rail_exit_offset {
            a += 1e-5; // RocketPy: "TODO: why??" (docs/known-rocketpy-bugs.md #3)
        }
        let roots = find_roots_cubic_function(a, b, c, d);
        let valid: Vec<f64> = roots
            .iter()
            .filter(|r| 0.0 < r.re && r.re < t1 && r.im.abs() < 0.001)
            .map(|r| r.re)
            .collect();
        if valid.len() != 1 {
            panic!(
                "Expected one valid root for rail exit time, found {}",
                valid.len()
            );
        }
        self.t = valid[0] + self.solution[n - 2][0];
        let dense = self.dense(solver, derivative);
        self.y_sol = dense.eval(self.t);
        let mut row = vec![self.t];
        row.extend_from_slice(&self.y_sol);
        self.solution[n - 1] = row;
        self.out_of_rail_time = self.t;
        self.out_of_rail_time_index = self.solution.len() - 1;
        self.out_of_rail_state = Some(self.y_sol.clone());
        let t = self.t;
        self.add_phase(
            Phase {
                t,
                derivative: Some(generalized),
                callback: None,
                clear: true,
            },
            Some(pi as i64 + 1),
        );
        Self::finish_phase(solver, nodes, ni, t);
        true
    }

    fn handle_apogee(
        &mut self,
        solver: &mut Solver,
        derivative: Derivative,
        pi: usize,
        nodes: &mut Vec<TimeNode>,
        ni: usize,
    ) -> bool {
        let n = self.solution.len();
        let (t0, vz0) = (self.solution[n - 2][0], self.solution[n - 2][6]);
        let (t1, vz1) = (self.solution[n - 1][0], self.solution[n - 1][6]);
        let dense = self.dense(solver, derivative);
        let t_root = if self.cfg.corrections.apogee_root && vz0 > 0.0 && vz1 <= 0.0 {
            // docs/known-rocketpy-bugs.md #8: root of vz on the dense output
            crate::ode::brentq(&|t| dense.eval(t)[5], t0, t1, 4.0 * f64::EPSILON)
        } else {
            find_root_linear_interpolation(t0, t1, vz0, vz1, 0.0)
        };
        let state = dense.eval(t_root);
        self.apogee_time = t_root;
        self.apogee_x = state[0];
        self.apogee_y = state[1];
        self.apogee = state[2];
        self.apogee_state = Some(state.clone());
        if self.cfg.terminate_on_apogee {
            self.t = t_root;
            self.t_final = t_root;
            let mut row = vec![t_root];
            row.extend_from_slice(&state);
            self.solution[n - 1] = row;
            self.phases.truncate(pi + 1);
            self.add_phase(
                Phase {
                    t: t_root,
                    derivative: None,
                    callback: None,
                    clear: true,
                },
                None,
            );
            Self::finish_phase(solver, nodes, ni, t_root);
            return true;
        } else if self.solution.len() > 2 {
            let mut row = vec![t_root];
            row.extend_from_slice(&state);
            self.solution.insert(n - 1, row);
        }
        false
    }

    fn handle_impact(
        &mut self,
        solver: &mut Solver,
        derivative: Derivative,
        pi: usize,
        nodes: &mut Vec<TimeNode>,
        ni: usize,
    ) -> bool {
        let elev = self.env.elevation;
        let n = self.solution.len();
        let (s0, s1) = (&self.solution[n - 2], &self.solution[n - 1]);
        let (a, b, c, d) = calculate_cubic_hermite_coefficients(
            0.0,
            solver.step_size().unwrap(),
            s0[3] - elev,
            s0[6],
            s1[3] - elev,
            s1[6],
        );
        let roots = find_roots_cubic_function(a, b, c, d);
        let t1 = s1[0] - s0[0];
        let valid: Vec<f64> = roots
            .iter()
            .filter(|r| r.im.abs() < 0.001 && 0.0 < r.re && r.re < t1)
            .map(|r| r.re)
            .collect();
        if valid.len() > 1 {
            panic!("Multiple roots found when solving for impact time.");
        }
        let root = *valid.first().expect("no valid impact root");
        self.t = root + self.solution[n - 2][0];
        self.t_final = self.t;
        let dense = self.dense(solver, derivative);
        self.y_sol = dense.eval(self.t);
        self.impact_state = Some(self.y_sol.clone());
        let mut row = vec![self.t];
        row.extend_from_slice(&self.y_sol);
        self.solution[n - 1] = row;
        self.x_impact = self.y_sol[0];
        self.y_impact = self.y_sol[1];
        self.z_impact = self.y_sol[2];
        self.impact_velocity = self.y_sol[5];
        let t = self.t;
        self.phases.truncate(pi + 1);
        self.add_phase(
            Phase {
                t,
                derivative: None,
                callback: None,
                clear: true,
            },
            None,
        );
        Self::finish_phase(solver, nodes, ni, t);
        true
    }

    /// `Flight._evaluate_parachute_trigger` with the (noise-free) pressure
    /// signal of `__calculate_and_save_pressure_signals`. `u_dot` is
    /// `derivative(t, y)`, computed only for triggers that ask for it.
    fn evaluate_trigger(&self, p: usize, y: &[f64], t: f64, derivative: Derivative) -> bool {
        let chute = &self.rocket.parachutes[p];
        let pressure = self.env.pressure.get(y[2]);
        let height = if chute.trigger_needs_height() {
            self.env.barometric_height.get(pressure) - self.env.elevation
        } else {
            0.0
        };
        let u_dot = chute
            .trigger_needs_u_dot()
            .then(|| self.dynamics().eval(derivative, t, y, None));
        chute.triggered(&TriggerInput {
            pressure,
            height,
            state: y,
            u_dot: u_dot.as_deref(),
        })
    }

    /// Remove parachute `p` and create the lag / inflated phases.
    fn deploy_parachute(&mut self, p: usize, node_t: f64, pi: usize, derivative: Derivative) {
        self.remaining_parachutes.retain(|&q| q != p);
        let chute = self.rocket.parachutes[p].clone();
        let mut i = 1i64;
        if chute.lag != 0.0 {
            self.add_phase(
                Phase {
                    t: node_t,
                    derivative: Some(derivative),
                    callback: None,
                    clear: true,
                },
                Some(pi as i64 + i),
            );
            i += 1;
        }
        let cb = ParachuteState {
            cd_s: chute.cd_s,
            radius: chute.radius,
            height: chute.height,
            porosity: chute.porosity,
            added_mass_coefficient: chute.added_mass_coefficient,
        };
        self.add_phase(
            Phase {
                t: node_t + chute.lag,
                derivative: Some(Derivative::Parachute),
                callback: Some(cb),
                clear: false,
            },
            Some(pi as i64 + i),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the argument list of `Flight.__process_overshootable_nodes` in RocketPy"
    )]
    fn process_overshootable_nodes(
        &mut self,
        solver: &mut Solver,
        derivative: Derivative,
        pi: usize,
        phase_t: f64,
        phase_clear: bool,
        nodes: &mut Vec<TimeNode>,
        ni: usize,
    ) -> bool {
        let n = self.solution.len();
        let t_prev = self.solution[n - 2][0];
        let mut over = parachute_nodes(self.rocket, &self.remaining_parachutes, t_prev, self.t);
        over.extend(controller_nodes(self.rocket, t_prev, self.t));
        over.push(TimeNode {
            t: self.t,
            parachutes: SmallVec::new(),
            controllers: SmallVec::new(),
        });
        over.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap());
        let mut over = merge_nodes(over);
        if over[0].t == phase_t && phase_clear {
            over[0].parachutes.clear();
        }
        if over.len() < 2 {
            return false;
        }
        let dense = self.dense(solver, derivative);
        let mut k = 0usize;
        while k + 1 < over.len() {
            let node_t = over[k].t;
            let paras = over[k].parachutes.clone();
            let node_controllers = over[k].controllers.clone();
            // RocketPy evaluates the full dense output at every node; the
            // built-in triggers only read z and vz, so only those two rows are
            // computed (identical bits); the full state is computed for
            // custom triggers, controllers and when a parachute deploys.
            let mut zv = [0.0; 2];
            dense.eval_rows(node_t, &[2, 5], &mut zv);
            let mut partial = [0.0; 13];
            (partial[2], partial[5]) = (zv[0], zv[1]);
            let mut full: Option<Vec<f64>> = if node_controllers.is_empty() {
                None
            } else {
                Some(dense.eval(node_t))
            };
            for p in paras {
                if self.cfg.corrections.no_parachutes_on_rail && derivative == Derivative::Rail1 {
                    continue; // docs/known-rocketpy-bugs.md #14
                }
                let is_ascending = partial[5] >= 0.0;
                if self.rocket.parachutes[p].trigger_falling_only() && is_ascending {
                    continue;
                }
                let triggered =
                    if matches!(self.rocket.parachutes[p].trigger, Trigger::Custom { .. }) {
                        let y = full.get_or_insert_with(|| dense.eval(node_t));
                        self.evaluate_trigger(p, y, node_t, derivative)
                    } else {
                        self.evaluate_trigger(p, &partial, node_t, derivative)
                    };
                if !triggered {
                    continue;
                }
                let y = full.take().unwrap_or_else(|| dense.eval(node_t));
                self.deploy_parachute(p, node_t, pi, derivative);
                self.t = node_t;
                self.y_sol = y.clone();
                let mut row = vec![node_t];
                row.extend_from_slice(&y);
                *self.solution.last_mut().unwrap() = row;
                over.truncate(k + 1);
                Self::finish_phase(solver, nodes, ni, self.t);
                self.parachute_events.push((self.t, p));
                return true;
            }
            // Discrete controllers at overshootable nodes run after the
            // parachute triggers, with the dense-output state (RocketPy).
            if !node_controllers.is_empty() {
                let y = full.as_ref().expect("controller node state");
                for ci in node_controllers {
                    self.rocket.controllers.borrow()[ci].call(
                        node_t,
                        y,
                        &self.solution,
                        &self.rocket.air_brakes,
                        self.env,
                    );
                }
            }
            k += 1;
        }
        false
    }

    // ================================================================ outputs

    fn column(&self, c: usize) -> Function {
        let x: Vec<f64> = self.solution.iter().map(|r| r[0]).collect();
        let y: Vec<f64> = self.solution.iter().map(|r| r[c]).collect();
        let pts: Vec<(f64, f64)> = x.into_iter().zip(y).collect();
        Function::from_points(&pts, Some(Interp::Spline), Some(Extrap::Constant))
    }

    pub fn time(&self) -> Vec<f64> {
        self.solution.iter().map(|r| r[0]).collect()
    }

    /// Re-evaluates the derivatives at every solution point
    /// (`Flight.__evaluate_post_process`).
    pub fn post_process(&self) -> Vec<PostRow> {
        // With controllers the rows were recorded during the simulation with
        // the deployment level of each moment (RocketPy caches them the same
        // way). Without controllers the deployment is constant, so replaying
        // the derivatives at the end is equivalent.
        if self.controllers_active {
            return self.post_processed.clone();
        }
        let mut rows: Vec<PostRow> = vec![];
        let mut chute = ParachuteState::default();
        for pi in 0..self.phases.len().saturating_sub(1) {
            let phase = &self.phases[pi];
            let init_time = phase.t;
            let final_time = self.phases[pi + 1].t;
            if let Some(cb) = phase.callback {
                chute = cb;
            }
            let Some(derivative) = phase.derivative else {
                continue;
            };
            let dynamics = Dynamics {
                rocket: self.rocket,
                env: self.env,
                chute,
                corrections: self.cfg.corrections,
            };
            for step in &self.solution {
                if (init_time < step[0] && step[0] <= final_time)
                    || (init_time == self.t_initial && step[0] == self.t_initial)
                {
                    dynamics.eval(derivative, step[0], &step[1..], Some(&mut rows));
                }
            }
        }
        rows
    }

    pub fn speed(&self) -> Function {
        let vx = self.column(4);
        let vy = self.column(5);
        let vz = self.column(6);
        vx.pows(2.0).add(&vy.pows(2.0)).add(&vz.pows(2.0)).pows(0.5)
    }

    pub fn out_of_rail_velocity(&self) -> f64 {
        self.speed().get(self.out_of_rail_time)
    }

    fn argmax(y: &[f64]) -> usize {
        let mut best = 0;
        for (i, v) in y.iter().enumerate() {
            if *v > y[best] {
                best = i;
            }
        }
        best
    }

    pub fn max_speed(&self) -> (f64, f64) {
        let s = self.speed();
        let i = Self::argmax(s.y_array());
        let t = s.x_array()[i];
        (s.get(t), t)
    }

    fn profile_from_z(&self, f: &Function) -> Function {
        let z = self.column(3);
        let a = z.array().unwrap();
        let pts: Vec<(f64, f64)> =
            a.x.iter()
                .zip(a.y.iter())
                .map(|(&t, &zz)| (t, f.get(zz)))
                .collect();
        Function::from_points(&pts, Some(Interp::Spline), Some(Extrap::Constant))
    }

    pub fn free_stream_speed(&self) -> Function {
        let wx = self.profile_from_z(&self.env.wind_velocity_x);
        let wy = self.profile_from_z(&self.env.wind_velocity_y);
        let vx = self.column(4);
        let vy = self.column(5);
        let vz = self.column(6);
        let t = self.time();
        let mk = |y: Vec<f64>| -> Function {
            let pts: Vec<(f64, f64)> = t.iter().cloned().zip(y).collect();
            Function::from_points(&pts, Some(Interp::Spline), Some(Extrap::Constant))
        };
        let svx = mk(wx
            .y_array()
            .iter()
            .zip(vx.y_array())
            .map(|(a, b)| a - b)
            .collect());
        let svy = mk(wy
            .y_array()
            .iter()
            .zip(vy.y_array())
            .map(|(a, b)| a - b)
            .collect());
        let svz = mk(vz.y_array().iter().map(|v| 0.0 - v).collect());
        let fss = svx
            .pows(2.0)
            .add(&svy.pows(2.0))
            .add(&svz.pows(2.0))
            .pows(0.5);
        fss.recast(Some(Interp::Spline), Some(Extrap::Constant))
    }

    pub fn mach_number(&self) -> Function {
        let sos = self.profile_from_z(&self.env.speed_of_sound);
        self.free_stream_speed().div(&sos).with_extrap(Extrap::Zero)
    }

    pub fn max_mach_number(&self) -> f64 {
        let m = self.mach_number();
        let i = Self::argmax(m.y_array());
        m.get(m.x_array()[i])
    }

    pub fn stability_margin(&self) -> Function {
        let m = self.mach_number();
        let a = m.array().unwrap();
        let pts: Vec<(f64, f64)> =
            a.x.iter()
                .zip(a.y.iter())
                .map(|(&t, &mach)| (t, self.rocket.stability_margin(mach, t)))
                .collect();
        Function::from_points(&pts, Some(Interp::Linear), Some(Extrap::Zero))
    }

    pub fn max_dynamic_pressure(&self) -> f64 {
        let density = self.profile_from_z(&self.env.density);
        let q = density
            .rmuls(0.5)
            .mul(&self.free_stream_speed().pows(2.0))
            .with_extrap(Extrap::Zero);
        let i = Self::argmax(q.y_array());
        q.get(q.x_array()[i])
    }

    pub fn max_acceleration(&self) -> f64 {
        let rows = self.post_process();
        let mk = |c: usize| -> Function {
            let pts: Vec<(f64, f64)> = rows.iter().map(|r| (r[0], r[c])).collect();
            Function::from_points(&pts, Some(Interp::Spline), Some(Extrap::Zero))
        };
        let acc = mk(1)
            .pows(2.0)
            .add(&mk(2).pows(2.0))
            .add(&mk(3).pows(2.0))
            .pows(0.5);
        let y = acc.y_array();
        y[Self::argmax(y)]
    }

    pub fn max_angle_of_attack(&self) -> f64 {
        let e: Vec<Function> = (7..11).map(|c| self.column(c)).collect();
        let (e0, e1, e2, e3) = (&e[0], &e[1], &e[2], &e[3]);
        let avx = e1.mul(e3).add(&e0.mul(e2)).rmuls(2.0);
        let avy = e2.mul(e3).sub(&e0.mul(e1)).rmuls(2.0);
        let avz = e1.pows(2.0).add(&e2.pows(2.0)).rmuls(2.0).rsubs(1.0);
        let wx = self.profile_from_z(&self.env.wind_velocity_x);
        let wy = self.profile_from_z(&self.env.wind_velocity_y);
        let (vx, vy, vz) = (self.column(4), self.column(5), self.column(6));
        let fss = self.free_stream_speed();
        let fs = fss.y_array();
        let mut best = f64::NEG_INFINITY;
        for (i, &fs_i) in fs.iter().enumerate() {
            let svx = wx.y_array()[i] - vx.y_array()[i];
            let svy = wy.y_array()[i] - vy.y_array()[i];
            let svz = 0.0 - vz.y_array()[i];
            let svb = -avx.y_array()[i] * svx - avy.y_array()[i] * svy - avz.y_array()[i] * svz;
            let mut nz = if fs_i > 1e-6 { svb / fs_i } else { 0.0 };
            nz = nz.clamp(-1.0, 1.0);
            let mut aoa = nz.acos().to_degrees();
            if aoa.is_nan() {
                aoa = 0.0;
            }
            best = best.max(aoa);
        }
        best
    }
}
