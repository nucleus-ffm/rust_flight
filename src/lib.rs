//! A Rust port of the RocketPy 6-DOF trajectory simulator (RocketPy 1.13.0).
//!
//! Module map (RocketPy equivalent in parentheses):
//! * [`function`] (`rocketpy.mathutils.function.Function`)
//! * [`vector_matrix`] (`rocketpy.mathutils.vector_matrix`)
//! * [`environment`] (`rocketpy.Environment`)
//! * [`motor`] (`rocketpy.GenericMotor`, `rocketpy.SolidMotor`)
//! * [`aero`] (`rocketpy.rocket.aero_surface`)
//! * [`control`] (`rocketpy.AirBrakes`, `rocketpy._Controller`)
//! * [`rocket`] (`rocketpy.Rocket`, `rocketpy.Parachute`)
//! * [`ode`] (`scipy.integrate` RK23 / RK45 / DOP853)
//! * [`flight`] (`rocketpy.Flight`)
//! * [`scenario`] (JSON scenario loader shared with the Python verification harness)

pub mod aero;
pub mod complex;
pub mod control;
pub mod corrections;
pub mod environment;
pub mod flight;
pub mod function;
pub mod lapack;
pub mod lsoda;
pub mod minpack;
pub mod montecarlo;
pub mod motor;
pub mod ode;
pub mod pymath;
pub mod rk_coefficients;
pub mod rocket;
pub mod scenario;
pub mod solver;
pub mod tank;
pub mod tools;
pub mod vector_matrix;
