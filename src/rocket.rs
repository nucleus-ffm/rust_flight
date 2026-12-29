//! Port of `rocketpy.Rocket` and `rocketpy.Parachute`.

use crate::aero::{AeroSurface, SurfaceConfig};
use crate::complex::C;
use crate::control::{AirBrakes, Controller};
use crate::corrections::Corrections;
use crate::function::{Extrap, Function, Interp};
use crate::motor::Motor;
use crate::pymath::PyPow;
use crate::tools::parallel_axis_theorem_from_com;
use crate::vector_matrix::{Matrix, Vector};
use std::cell::RefCell;
use std::f64::consts::PI;
use std::rc::Rc;

#[derive(Clone, Debug)]
pub enum DragSource {
    Constant(f64),
    /// (mach, cd) pairs; RocketPy wraps `Function(list)` (spline interpolation).
    Points(Vec<(f64, f64)>),
    /// Two-column CSV (mach, cd), optional header line, linear interpolation.
    CsvFile(String),
    /// (mach, cd) table with explicit interpolation / extrapolation.
    Table {
        points: Vec<(f64, f64)>,
        interp: Interp,
        extrap: Extrap,
    },
}

impl DragSource {
    /// Drag coefficient as a function of Mach number (the 7-D drag Functions
    /// RocketPy builds for these inputs only depend on Mach).
    pub fn to_function(&self) -> Function {
        match self {
            DragSource::Constant(v) => Function::constant(*v),
            DragSource::Points(p) => Function::from_points(p, None, None),
            DragSource::Table {
                points,
                interp,
                extrap,
            } => Function::from_points(points, Some(*interp), Some(*extrap)),
            DragSource::CsvFile(path) => Function::from_points(
                &crate::function::load_csv_points(path),
                Some(Interp::Linear),
                Some(Extrap::Constant),
            ),
        }
    }
}

/// Arguments RocketPy passes to a parachute trigger callable.
pub struct TriggerInput<'a> {
    /// Static pressure at the rocket's altitude (Pa; RocketPy adds parachute
    /// noise, which is zero by default and not modelled here).
    pub pressure: f64,
    /// Barometric height above ground level from that pressure (m).
    pub height: f64,
    /// `[x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3]`.
    pub state: &'a [f64],
    /// State derivative `u_dot` (13 components); `Some` only for triggers
    /// created with `needs_u_dot = true`.
    pub u_dot: Option<&'a [f64]>,
}

/// User trigger function, see [`Trigger::custom`].
pub type TriggerFn = dyn Fn(&TriggerInput) -> bool;

#[derive(Clone)]
pub enum Trigger {
    Apogee,
    /// Deploy when descending below this height above ground level.
    Height(f64),
    /// A callable trigger (`trigger=func` in RocketPy). Like RocketPy it is
    /// evaluated on ascent too and always gets the height.
    Custom {
        func: Rc<TriggerFn>,
        needs_u_dot: bool,
    },
}

impl Trigger {
    /// Equivalent of passing a Python function as `trigger`. Set
    /// `needs_u_dot` when the RocketPy function takes a `u_dot` (or `udot`,
    /// `acc`, `acceleration`) parameter; RocketPy then evaluates the
    /// derivative at the trigger time, otherwise `u_dot` is `None`.
    pub fn custom(needs_u_dot: bool, func: impl Fn(&TriggerInput) -> bool + 'static) -> Trigger {
        Trigger::Custom {
            func: Rc::new(func),
            needs_u_dot,
        }
    }
}

impl std::fmt::Debug for Trigger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Trigger::Apogee => write!(f, "Apogee"),
            Trigger::Height(h) => write!(f, "Height({h})"),
            Trigger::Custom { needs_u_dot, .. } => {
                write!(f, "Custom {{ needs_u_dot: {needs_u_dot} }}")
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Parachute {
    pub name: String,
    pub cd_s: f64,
    pub trigger: Trigger,
    pub sampling_rate: f64,
    pub lag: f64,
    pub radius: f64,
    pub height: f64,
    pub porosity: f64,
    pub added_mass_coefficient: f64,
}

impl Parachute {
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the `rocketpy.Parachute(...)` signature argument for argument; a parameter struct would obscure the 1:1 mapping"
    )]
    pub fn new(
        name: &str,
        cd_s: f64,
        trigger: Trigger,
        sampling_rate: f64,
        lag: f64,
        radius: Option<f64>,
        height: Option<f64>,
        porosity: f64,
        drag_coefficient: f64,
    ) -> Parachute {
        let radius = radius.unwrap_or_else(|| (cd_s / (drag_coefficient * PI)).sqrt());
        let height = match height {
            Some(h) if h != 0.0 => h,
            _ => radius,
        };
        let added_mass_coefficient = 1.068
            * (1.0 - 1.465 * porosity - 0.25975 * porosity.pw(2.0) + 1.2626 * porosity.pw(3.0));
        Parachute {
            name: name.to_string(),
            cd_s,
            trigger,
            sampling_rate,
            lag,
            radius,
            height,
            porosity,
            added_mass_coefficient,
        }
    }

    /// `Parachute._trigger_falling_only`.
    pub fn trigger_falling_only(&self) -> bool {
        !matches!(self.trigger, Trigger::Custom { .. })
    }
    /// `Parachute._trigger_needs_height`.
    pub fn trigger_needs_height(&self) -> bool {
        !matches!(self.trigger, Trigger::Apogee)
    }
    /// Whether the trigger needs the state derivative (`_expects_udot`).
    pub fn trigger_needs_u_dot(&self) -> bool {
        matches!(
            self.trigger,
            Trigger::Custom {
                needs_u_dot: true,
                ..
            }
        )
    }

    /// Evaluate the trigger (`Parachute.triggerfunc`).
    pub fn triggered(&self, input: &TriggerInput) -> bool {
        let y = input.state;
        match &self.trigger {
            Trigger::Apogee => y[5] < 0.0,
            Trigger::Height(trig) => y[5] < 0.0 && input.height < *trig,
            Trigger::Custom { func, .. } => func(input),
        }
    }
}

#[derive(Clone, Debug)]
pub struct RailButtons {
    pub buttons_distance: f64,
    pub angular_position: f64,
    pub position: Vector,
}

impl RailButtons {
    pub fn angular_position_rad(&self) -> f64 {
        self.angular_position.to_radians()
    }
}

pub struct Rocket {
    pub csys: f64,
    pub radius: f64,
    pub area: f64,
    pub mass: f64,
    pub inertia_without_motor: [f64; 6],
    pub center_of_mass_without_motor: f64,
    pub power_off_drag: Function,
    pub power_on_drag: Function,
    pub motor: Motor,
    pub motor_position: f64,
    pub center_of_propellant_position: Function,
    pub motor_center_of_mass_position: Function,
    pub motor_center_of_dry_mass_position: f64,
    pub nozzle_position: f64,
    pub total_mass_flow_rate: Function,
    pub dry_mass: f64,
    pub total_mass: Function,
    pub center_of_dry_mass_position: f64,
    pub nozzle_to_cdm: f64,
    pub center_of_mass: Function,
    /// dry inertias about the CDM: I_11, I_22, I_33, I_12, I_13, I_23
    pub dry_i: [f64; 6],
    pub i: [Function; 6],
    pub com_to_cdm_function: Function,
    pub nozzle_gyration_tensor: Matrix,
    pub aerodynamic_surfaces: Vec<(AeroSurface, Vector)>,
    pub surfaces_cp_to_cdm: Vec<Vector>,
    pub rail_buttons: Option<RailButtons>,
    pub parachutes: Vec<Parachute>,
    /// `Rocket.air_brakes` (added by [`Rocket::add_air_brakes`]).
    pub air_brakes: Vec<AirBrakes>,
    /// `Rocket._controllers`; interior mutability because a controller changes
    /// its observed variables and the air brakes during the flight.
    pub controllers: RefCell<Vec<Controller>>,
    pub cp_position: Function,
    pub total_lift_coeff_der: Function,
    pub static_margin: Function,
    pub cm_eccentricity_x: f64,
    pub cm_eccentricity_y: f64,
    pub cp_eccentricity_x: f64,
    pub cp_eccentricity_y: f64,
    pub thrust_eccentricity_x: f64,
    pub thrust_eccentricity_y: f64,
    /// Opt-in fixes used by `add_surface` (#11) and `add_cm_eccentricity`
    /// (#5); default: exact RocketPy behaviour.
    pub corrections: Corrections,
}

pub struct RocketConfig {
    pub radius: f64,
    pub mass: f64,
    pub inertia: Vec<f64>,
    pub power_off_drag: DragSource,
    pub power_on_drag: DragSource,
    pub center_of_mass_without_motor: f64,
    /// +1: tail_to_nose, -1: nose_to_tail
    pub csys: f64,
}

impl Rocket {
    /// `Rocket(...)` followed by `add_motor(motor, position)`.
    pub fn new(cfg: &RocketConfig, motor: Motor, motor_position: f64) -> Rocket {
        let inertia = if cfg.inertia.len() == 3 {
            [
                cfg.inertia[0],
                cfg.inertia[1],
                cfg.inertia[2],
                0.0,
                0.0,
                0.0,
            ]
        } else {
            [
                cfg.inertia[0],
                cfg.inertia[1],
                cfg.inertia[2],
                cfg.inertia[3],
                cfg.inertia[4],
                cfg.inertia[5],
            ]
        };
        let zero = Function::constant(0.0);
        let mut r = Rocket {
            csys: cfg.csys,
            radius: cfg.radius,
            area: PI * cfg.radius.pw(2.0),
            mass: cfg.mass,
            inertia_without_motor: inertia,
            center_of_mass_without_motor: cfg.center_of_mass_without_motor,
            power_off_drag: cfg.power_off_drag.to_function(),
            power_on_drag: cfg.power_on_drag.to_function(),
            motor,
            motor_position,
            center_of_propellant_position: zero.clone(),
            motor_center_of_mass_position: zero.clone(),
            motor_center_of_dry_mass_position: 0.0,
            nozzle_position: 0.0,
            total_mass_flow_rate: zero.clone(),
            dry_mass: 0.0,
            total_mass: zero.clone(),
            center_of_dry_mass_position: 0.0,
            nozzle_to_cdm: 0.0,
            center_of_mass: zero.clone(),
            dry_i: [0.0; 6],
            i: [
                zero.clone(),
                zero.clone(),
                zero.clone(),
                zero.clone(),
                zero.clone(),
                zero.clone(),
            ],
            com_to_cdm_function: zero.clone(),
            nozzle_gyration_tensor: Matrix::identity(),
            aerodynamic_surfaces: vec![],
            surfaces_cp_to_cdm: vec![],
            corrections: Corrections::rocketpy(),
            rail_buttons: None,
            parachutes: vec![],
            air_brakes: vec![],
            controllers: RefCell::new(vec![]),
            cp_position: zero.clone(),
            total_lift_coeff_der: zero.clone(),
            static_margin: zero,
            cm_eccentricity_x: 0.0,
            cm_eccentricity_y: 0.0,
            cp_eccentricity_x: 0.0,
            cp_eccentricity_y: 0.0,
            thrust_eccentricity_x: 0.0,
            thrust_eccentricity_y: 0.0,
        };
        r.add_motor_evaluations();
        r
    }

    fn add_motor_evaluations(&mut self) {
        let k = self.csys * self.motor.csys;
        let pos = self.motor_position;
        self.center_of_propellant_position = self.motor.center_of_propellant_mass.muls(k).adds(pos);
        self.motor_center_of_mass_position = self.motor.center_of_mass.muls(k).adds(pos);
        self.motor_center_of_dry_mass_position = self.motor.center_of_dry_mass_position * k + pos;
        self.nozzle_position = self.motor.nozzle_position * k + pos;
        self.total_mass_flow_rate = self.motor.total_mass_flow_rate.clone();
        // evaluate_dry_mass / total_mass
        self.dry_mass = self.mass + self.motor.dry_mass;
        self.total_mass = self.motor.total_mass.radds(self.mass);
        // evaluate_center_of_dry_mass
        self.center_of_dry_mass_position = (self.center_of_mass_without_motor * self.mass
            + self.motor_center_of_dry_mass_position * self.motor.dry_mass)
            / self.dry_mass;
        // evaluate_nozzle_to_cdm
        self.nozzle_to_cdm = -(self.nozzle_position - self.center_of_dry_mass_position) * self.csys;
        // evaluate_center_of_mass
        self.center_of_mass = self
            .motor_center_of_mass_position
            .mul(&self.motor.total_mass)
            .radds(self.center_of_mass_without_motor * self.mass)
            .div(&self.total_mass);
        self.evaluate_dry_inertias();
        self.evaluate_inertias();
        self.evaluate_center_of_pressure();
        self.evaluate_surfaces_cp_to_cdm();
        self.evaluate_static_margin();
        // evaluate_com_to_cdm_function
        self.com_to_cdm_function = self
            .center_of_propellant_position
            .subs(self.center_of_dry_mass_position)
            .muls(self.csys)
            .rmuls(-1.0)
            .mul(&self.motor.propellant_mass)
            .div(&self.total_mass);
        // evaluate_nozzle_gyration_tensor
        let s33 = 0.5 * self.motor.nozzle_radius.pw(2.0);
        let s11 = 0.5 * s33 + 0.25 * self.nozzle_to_cdm.pw(2.0);
        self.nozzle_gyration_tensor =
            Matrix::new([[s11, 0.0, 0.0], [0.0, s11, 0.0], [0.0, 0.0, s33]]);
    }

    fn evaluate_dry_inertias(&mut self) {
        let md = self.motor.dry_mass;
        let m = self.mass;
        let a = self.center_of_mass_without_motor - self.center_of_dry_mass_position;
        let b = self.motor_center_of_dry_mass_position - self.center_of_dry_mass_position;
        let iw = self.inertia_without_motor;
        let di = self.motor.dry_inertia;
        self.dry_i = [
            parallel_axis_theorem_from_com(iw[0], m, a)
                + parallel_axis_theorem_from_com(di[0], md, b),
            parallel_axis_theorem_from_com(iw[1], m, a)
                + parallel_axis_theorem_from_com(di[1], md, b),
            iw[2] + di[2],
            iw[3] + di[3],
            iw[4] + di[4],
            iw[5] + di[5],
        ];
    }

    fn evaluate_inertias(&mut self) {
        let prop_mass = &self.motor.propellant_mass;
        let cdm_to_cpm = self
            .center_of_propellant_position
            .rsubs(self.center_of_dry_mass_position);
        let pa = |pi: &Function| pi.add(&prop_mass.mul(&cdm_to_cpm.pows(2.0)));
        let p = &self.motor.propellant_i;
        self.i = [
            pa(&p[0]).radds(self.dry_i[0]),
            pa(&p[1]).radds(self.dry_i[1]),
            p[2].radds(self.dry_i[2]),
            p[3].radds(self.dry_i[3]),
            p[4].radds(self.dry_i[4]),
            p[5].radds(self.dry_i[5]),
        ];
    }

    fn evaluate_center_of_pressure(&mut self) {
        let mut tlcd = Function::from_fn(|_m: C| C::real(0.0));
        let mut cp = Function::from_fn(|_m: C| C::real(0.0));
        for (surf, position) in &self.aerodynamic_surfaces {
            // GenericSurface contributes no Barrowman lift term (RocketPy
            // skips it here; its forces act through compute_forces_and_moments)
            if surf.generic.is_some() {
                continue;
            }
            let ref_factor = (surf.rocket_radius / self.radius).pw(2.0);
            let term = surf.clalpha.rmuls(ref_factor);
            tlcd = tlcd.add(&term);
            cp = cp.add(&term.muls(position.z - self.csys * surf.cpz));
        }
        if !self.aerodynamic_surfaces.is_empty() && tlcd.get(0.0) != 0.0 {
            cp = cp.div(&tlcd);
        }
        self.total_lift_coeff_der = tlcd;
        self.cp_position = cp;
    }

    fn surface_cp_to_cdm(&self, surf: &AeroSurface, position: &Vector) -> Vector {
        let pos_origin = Vector::new(
            (position.x - self.cm_eccentricity_x) * self.csys,
            position.y - self.cm_eccentricity_y,
            (position.z - self.center_of_dry_mass_position) * self.csys,
        );
        surf.rotation_surface_to_body
            .mul_vec(&Vector::new(surf.cpx, surf.cpy, surf.cpz))
            + pos_origin
    }

    fn evaluate_surfaces_cp_to_cdm(&mut self) {
        self.surfaces_cp_to_cdm = self
            .aerodynamic_surfaces
            .iter()
            .map(|(s, p)| self.surface_cp_to_cdm(s, p))
            .collect();
    }

    fn evaluate_static_margin(&mut self) {
        let com = self.center_of_mass.clone();
        let cp0 = self.cp_position.get(0.0);
        let diameter = 2.0 * self.radius;
        let sm = Function::from_real_fn(move |t| (com.get(t) - cp0) / diameter).muls(self.csys);
        self.static_margin = sm.set_discrete(
            0.0,
            self.motor.burn_out_time,
            200,
            Interp::Spline,
            Extrap::Constant,
        );
    }

    /// `stability_margin(mach, time)`.
    pub fn stability_margin(&self, mach: f64, time: f64) -> f64 {
        ((self.center_of_mass.get(time) - self.cp_position.get(mach)) / (2.0 * self.radius))
            * self.csys
    }

    /// `add_surfaces(surface, position)` for nose cones, fin sets and tails.
    pub fn add_surface(&mut self, cfg: &SurfaceConfig) -> usize {
        let surf = AeroSurface::from_config_with(cfg, self.radius, self.corrections);
        let position = Vector::new(0.0, 0.0, cfg.position());
        let cp = self.surface_cp_to_cdm(&surf, &position);
        self.aerodynamic_surfaces.push((surf, position));
        self.surfaces_cp_to_cdm.push(cp);
        self.evaluate_center_of_pressure();
        self.evaluate_static_margin();
        self.aerodynamic_surfaces.len() - 1
    }

    pub fn set_rail_buttons(&mut self, upper: f64, lower: f64, angular_position: f64) {
        let radius = self.radius;
        let ang = angular_position.to_radians();
        self.rail_buttons = Some(RailButtons {
            buttons_distance: (upper - lower).abs(),
            angular_position,
            position: Vector::new(radius * -ang.sin(), radius * ang.cos(), lower),
        });
    }

    pub fn add_parachute(&mut self, p: Parachute) {
        self.parachutes.push(p);
    }

    /// `Rocket.add_air_brakes(...)`: adds the air brakes and their controller.
    /// `None` reference area becomes the rocket's cross-section, as in
    /// RocketPy.
    pub fn add_air_brakes(&mut self, mut brakes: AirBrakes, controller: Controller) {
        if brakes.reference_area.is_none() {
            brakes.reference_area = Some(self.area);
        }
        self.air_brakes.push(brakes);
        self.controllers.borrow_mut().push(controller);
    }

    /// Adds a controller that does not belong to an air-brake system.
    pub fn add_controller(&mut self, controller: Controller) {
        self.controllers.borrow_mut().push(controller);
    }

    pub fn controller_count(&self) -> usize {
        self.controllers.borrow().len()
    }

    pub fn add_cm_eccentricity(&mut self, x: f64, y: f64) {
        self.cm_eccentricity_x = x;
        self.cm_eccentricity_y = y;
        self.add_cp_eccentricity(-x, -y);
        self.add_thrust_eccentricity(-x, -y);
        if self.corrections.cm_eccentricity_cp {
            // docs/known-rocketpy-bugs.md #5: RocketPy only refreshes these when
            // surfaces or the motor are added
            self.evaluate_surfaces_cp_to_cdm();
        }
    }

    pub fn add_cp_eccentricity(&mut self, x: f64, y: f64) {
        self.cp_eccentricity_x = x;
        self.cp_eccentricity_y = y;
    }

    pub fn add_thrust_eccentricity(&mut self, x: f64, y: f64) {
        self.thrust_eccentricity_x = x;
        self.thrust_eccentricity_y = y;
    }

    pub fn inertia_tensor_at(&self, t: f64) -> Matrix {
        let i = &self.i;
        let (i11, i12, i13, i22, i23, i33) = (
            i[0].get(t),
            i[3].get(t),
            i[4].get(t),
            i[1].get(t),
            i[5].get(t),
            i[2].get(t),
        );
        Matrix::new([[i11, i12, i13], [i12, i22, i23], [i13, i23, i33]])
    }

    pub fn inertia_tensor_derivative_at(&self, t: f64) -> Matrix {
        let i = &self.i;
        let d = |f: &Function| f.differentiate_complex_step(t);
        let (i11, i12, i13, i22, i23, i33) =
            (d(&i[0]), d(&i[3]), d(&i[4]), d(&i[1]), d(&i[5]), d(&i[2]));
        Matrix::new([[i11, i12, i13], [i12, i22, i23], [i13, i23, i33]])
    }
}
