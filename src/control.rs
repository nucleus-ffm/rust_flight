//! Port of `rocketpy.control.controller._Controller`,
//! `rocketpy.rocket.aero_surface.air_brakes.AirBrakes` and the
//! `GenericSurface` / `LinearGenericSurface` coefficient models.
//!
//! Controllers run during the flight and can change the deployment level of
//! air brakes. Like RocketPy, a controller is called either at every solver
//! step (`sampling_rate = None`, "continuous") or at fixed time nodes
//! (`sampling_rate = 1 / interval`).
//!
//! The deployment level lives in a [`Cell`] so a controller can change it
//! while the flight loop only holds a shared reference to the rocket.

use crate::environment::Environment;
use std::cell::{Cell, RefCell};
use std::fmt;

/// A two-input coefficient `f(deployment_level, mach)`.
///
/// `Linear([a0, a1, a2])` is `a0 + a1 * deployment_level + a2 * mach`, with the
/// additions evaluated left to right (the same order as the Python twin used
/// by the verification harness).
#[derive(Clone)]
pub enum Coeff2 {
    Constant(f64),
    Linear([f64; 3]),
    Callable(std::rc::Rc<dyn Fn(f64, f64) -> f64>),
}

impl Coeff2 {
    #[inline]
    pub fn eval(&self, deployment_level: f64, mach: f64) -> f64 {
        match self {
            Coeff2::Constant(c) => *c,
            Coeff2::Linear(a) => a[0] + a[1] * deployment_level + a[2] * mach,
            Coeff2::Callable(f) => f(deployment_level, mach),
        }
    }
}

impl fmt::Debug for Coeff2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Coeff2::Constant(c) => write!(f, "Constant({c})"),
            Coeff2::Linear(a) => write!(f, "Linear({a:?})"),
            Coeff2::Callable(_) => write!(f, "Callable"),
        }
    }
}

/// A seven-input coefficient
/// `f(alpha, beta, mach, reynolds, pitch_rate, yaw_rate, roll_rate)`.
///
/// `Linear([a0, a1, ..., a7])` is
/// `a0 + a1*alpha + a2*beta + a3*mach + a4*reynolds + a5*pitch_rate +
/// a6*yaw_rate + a7*roll_rate`, added left to right.
#[derive(Clone)]
pub enum Coeff7 {
    Constant(f64),
    Linear([f64; 8]),
    Callable(std::rc::Rc<dyn Fn([f64; 7]) -> f64>),
}

impl Coeff7 {
    #[inline]
    pub fn eval(&self, x: &[f64; 7]) -> f64 {
        match self {
            Coeff7::Constant(c) => *c,
            Coeff7::Linear(a) => {
                a[0] + a[1] * x[0]
                    + a[2] * x[1]
                    + a[3] * x[2]
                    + a[4] * x[3]
                    + a[5] * x[4]
                    + a[6] * x[5]
                    + a[7] * x[6]
            }
            Coeff7::Callable(f) => f(*x),
        }
    }
}

impl fmt::Debug for Coeff7 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Coeff7::Constant(c) => write!(f, "Constant({c})"),
            Coeff7::Linear(a) => write!(f, "Linear({a:?})"),
            Coeff7::Callable(_) => write!(f, "Callable"),
        }
    }
}

/// `rocketpy.AirBrakes`: a drag coefficient curve as a function of deployment
/// level (0 = retracted, 1 = fully deployed) and Mach number.
pub struct AirBrakes {
    pub name: String,
    pub drag_coefficient: Coeff2,
    /// Reference area used for the drag force (m²). `None` means "the
    /// rocket's cross-section", as in RocketPy; [`crate::rocket::Rocket::add_air_brakes`]
    /// fills it in.
    pub reference_area: Option<f64>,
    /// Clamp deployment levels outside `[0, 1]` (RocketPy `clamp=True`).
    pub clamp: bool,
    /// Use the air brakes' drag instead of the rocket drag when deployed.
    pub override_rocket_drag: bool,
    pub initial_deployment_level: f64,
    deployment_level: Cell<f64>,
}

impl AirBrakes {
    pub fn new(
        name: impl Into<String>,
        drag_coefficient: Coeff2,
        reference_area: Option<f64>,
        clamp: bool,
        override_rocket_drag: bool,
        initial_deployment_level: f64,
    ) -> AirBrakes {
        let brakes = AirBrakes {
            name: name.into(),
            drag_coefficient,
            reference_area,
            clamp,
            override_rocket_drag,
            initial_deployment_level,
            deployment_level: Cell::new(initial_deployment_level),
        };
        brakes.reset();
        brakes
    }

    #[inline]
    pub fn deployment_level(&self) -> f64 {
        self.deployment_level.get()
    }

    /// `AirBrakes.deployment_level` setter.
    #[inline]
    pub fn set_deployment_level(&self, value: f64) {
        let value = if (value < 0.0 || value > 1.0) && self.clamp {
            value.clamp(0.0, 1.0)
        } else {
            value
        };
        self.deployment_level.set(value);
    }

    /// `AirBrakes._reset` (run at the start of every flight).
    #[inline]
    pub fn reset(&self) {
        self.set_deployment_level(self.initial_deployment_level);
    }

    /// Drag coefficient at the current deployment level.
    #[inline]
    pub fn drag_cd(&self, mach: f64) -> f64 {
        self.drag_coefficient.eval(self.deployment_level(), mach)
    }

    /// The reference area, if one was given (or filled in by
    /// [`crate::rocket::Rocket::add_air_brakes`]).
    #[inline]
    pub fn reference_area(&self) -> Option<f64> {
        self.reference_area
    }

    /// The reference area, falling back to `default` when none was given
    /// (RocketPy uses the rocket's cross-section).
    #[inline]
    pub fn reference_area_or(&self, default: f64) -> f64 {
        self.reference_area.unwrap_or(default)
    }
}

impl fmt::Debug for AirBrakes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AirBrakes")
            .field("name", &self.name)
            .field("drag_coefficient", &self.drag_coefficient)
            .field("reference_area", &self.reference_area)
            .field("clamp", &self.clamp)
            .field("override_rocket_drag", &self.override_rocket_drag)
            .field("deployment_level", &self.deployment_level())
            .finish()
    }
}

/// Arguments handed to a [`Controller`], equivalent to the positional
/// arguments of a RocketPy controller function (without sensors, which are
/// not ported).
pub struct ControllerContext<'a> {
    /// Simulation time in seconds.
    pub time: f64,
    /// The controller's sampling rate in Hz (`None` for a continuous
    /// controller).
    pub sampling_rate: Option<f64>,
    /// `[x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3]`.
    pub state: &'a [f64],
    /// Time-prefixed rows `[t, x, y, z, ...]`, oldest to newest.
    pub state_history: &'a [Vec<f64>],
    /// Values returned by earlier calls (initialized with
    /// `initial_observed_variables`, if given).
    pub observed_variables: &'a [Vec<f64>],
    /// The rocket's air brakes; use [`AirBrakes::set_deployment_level`] to
    /// change the deployment.
    pub air_brakes: &'a [AirBrakes],
    /// The environment (atmosphere, gravity, ...).
    pub environment: &'a Environment,
}

type ControllerFn = dyn for<'a> FnMut(&ControllerContext<'a>) -> Option<Vec<f64>>;

/// `rocketpy._Controller`. A controller function may change
/// `context.air_brakes[i]` and may return values that are collected in
/// [`Controller::observed_variables`].
pub struct Controller {
    pub name: String,
    pub sampling_rate: Option<f64>,
    pub initial_observed_variables: Option<Vec<f64>>,
    func: RefCell<Box<ControllerFn>>,
    observed_variables: RefCell<Vec<Vec<f64>>>,
}

impl Controller {
    pub fn new(
        name: impl Into<String>,
        sampling_rate: Option<f64>,
        initial_observed_variables: Option<Vec<f64>>,
        func: impl for<'a> FnMut(&ControllerContext<'a>) -> Option<Vec<f64>> + 'static,
    ) -> Controller {
        assert!(
            sampling_rate.is_none_or(|r| r > 0.0),
            "Controller sampling_rate must be positive (None means continuous)"
        );
        let observed_variables = match &initial_observed_variables {
            Some(v) => vec![v.clone()],
            None => vec![],
        };
        Controller {
            name: name.into(),
            sampling_rate,
            initial_observed_variables,
            func: RefCell::new(Box::new(func)),
            observed_variables: RefCell::new(observed_variables),
        }
    }

    #[inline]
    pub fn is_continuous(&self) -> bool {
        self.sampling_rate.is_none()
    }

    /// `_Controller.__call__`.
    pub fn call(
        &self,
        time: f64,
        state: &[f64],
        state_history: &[Vec<f64>],
        air_brakes: &[AirBrakes],
        env: &Environment,
    ) {
        let observed = self.observed_variables.borrow();
        let mut func = self.func.borrow_mut();
        let context = ControllerContext {
            time,
            sampling_rate: self.sampling_rate,
            state,
            state_history,
            observed_variables: &observed,
            air_brakes,
            environment: env,
        };
        let result = func(&context);
        drop(func);
        drop(observed);
        if let Some(values) = result {
            self.observed_variables.borrow_mut().push(values);
        }
    }

    pub fn observed_variables(&self) -> Vec<Vec<f64>> {
        self.observed_variables.borrow().clone()
    }
}

impl fmt::Debug for Controller {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Controller")
            .field("name", &self.name)
            .field("sampling_rate", &self.sampling_rate)
            .field(
                "observed_variables",
                &self.observed_variables.borrow().len(),
            )
            .finish()
    }
}
