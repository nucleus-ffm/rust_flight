//! Opt-in fixes for RocketPy behaviour the port otherwise reproduces on
//! purpose (see docs/known-rocketpy-bugs.md; the numbers below refer to it).
//!
//! The default, [`Corrections::rocketpy`], keeps every flag off: results are
//! bit-identical to RocketPy 1.13.0. [`Corrections::all`] switches every fix
//! on. In scenario files: `corrections = "all"`, or a table of flags, e.g.
//! `[corrections]` / `rail_exit_offset = true`.

use serde_json::Value;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Corrections {
    /// #1: the legacy `solid_propulsion` equations use the actual angular
    /// velocity instead of zero.
    pub solid_propulsion_omega: bool,
    /// #2: second derivative of the CoM offset (`r_CM_ddot`) with a step of
    /// 1e-3 s instead of 1e-6 s (no 1e12 round-off amplification).
    pub smooth_r_cm_ddot: bool,
    /// #3: no arbitrary `+1e-5` in the rail-exit root finding.
    pub rail_exit_offset: bool,
    /// #4: ISA atmosphere computed with the site's Earth radius.
    pub isa_site_radius: bool,
    /// #5: `add_cm_eccentricity` also moves the aerodynamic surfaces' CPs.
    pub cm_eccentricity_cp: bool,
    /// #6: `burn_out_time` follows the clipped thrust curve.
    pub clip_burn_time: bool,
    /// #7: `GenericMotor(center_of_dry_mass_position=0)` is taken literally.
    pub explicit_zero: bool,
    /// #8: apogee located by root finding on the dense output instead of
    /// linear interpolation of `vz`.
    pub apogee_root: bool,
    /// #10: the rail phase uses power-off drag after burnout.
    pub rail_power_off_drag: bool,
    /// #11: bluffness check uses the normalized nose kind ("Elliptical").
    pub bluffness_kind_case: bool,
    /// #13: liquid/hybrid `propellant_initial_mass` counts every tank.
    pub tank_initial_mass: bool,
    /// #14: parachute triggers are not evaluated while on the launch rail.
    pub no_parachutes_on_rail: bool,
}

/// Flag names as used in scenario files.
pub const FLAGS: [&str; 12] = [
    "solid_propulsion_omega",
    "smooth_r_cm_ddot",
    "rail_exit_offset",
    "isa_site_radius",
    "cm_eccentricity_cp",
    "clip_burn_time",
    "explicit_zero",
    "apogee_root",
    "rail_power_off_drag",
    "bluffness_kind_case",
    "tank_initial_mass",
    "no_parachutes_on_rail",
];

impl Corrections {
    /// Exact RocketPy 1.13.0 behaviour (no corrections).
    pub const fn rocketpy() -> Corrections {
        Corrections {
            solid_propulsion_omega: false,
            smooth_r_cm_ddot: false,
            rail_exit_offset: false,
            isa_site_radius: false,
            cm_eccentricity_cp: false,
            clip_burn_time: false,
            explicit_zero: false,
            apogee_root: false,
            rail_power_off_drag: false,
            bluffness_kind_case: false,
            tank_initial_mass: false,
            no_parachutes_on_rail: false,
        }
    }

    /// Every correction on.
    pub const fn all() -> Corrections {
        Corrections {
            solid_propulsion_omega: true,
            smooth_r_cm_ddot: true,
            rail_exit_offset: true,
            isa_site_radius: true,
            cm_eccentricity_cp: true,
            clip_burn_time: true,
            explicit_zero: true,
            apogee_root: true,
            rail_power_off_drag: true,
            bluffness_kind_case: true,
            tank_initial_mass: true,
            no_parachutes_on_rail: true,
        }
    }

    fn flag_mut(&mut self, name: &str) -> Option<&mut bool> {
        Some(match name {
            "solid_propulsion_omega" => &mut self.solid_propulsion_omega,
            "smooth_r_cm_ddot" => &mut self.smooth_r_cm_ddot,
            "rail_exit_offset" => &mut self.rail_exit_offset,
            "isa_site_radius" => &mut self.isa_site_radius,
            "cm_eccentricity_cp" => &mut self.cm_eccentricity_cp,
            "clip_burn_time" => &mut self.clip_burn_time,
            "explicit_zero" => &mut self.explicit_zero,
            "apogee_root" => &mut self.apogee_root,
            "rail_power_off_drag" => &mut self.rail_power_off_drag,
            "bluffness_kind_case" => &mut self.bluffness_kind_case,
            "tank_initial_mass" => &mut self.tank_initial_mass,
            "no_parachutes_on_rail" => &mut self.no_parachutes_on_rail,
            _ => return None,
        })
    }

    /// From a scenario value: absent / `"none"` / `"rocketpy"` / `"all"`, or
    /// a table of flags.
    pub fn from_value(v: Option<&Value>) -> Corrections {
        match v {
            None | Some(Value::Null) => Corrections::rocketpy(),
            Some(Value::String(s)) => match s.as_str() {
                "all" => Corrections::all(),
                "none" | "rocketpy" => Corrections::rocketpy(),
                other => {
                    panic!("unknown corrections preset {other:?} (use \"all\" or \"rocketpy\")")
                }
            },
            Some(Value::Object(m)) => {
                let mut c = Corrections::rocketpy();
                for (k, v) in m {
                    let flag = c
                        .flag_mut(k)
                        .unwrap_or_else(|| panic!("unknown correction {k:?}; known: {FLAGS:?}"));
                    *flag = v
                        .as_bool()
                        .unwrap_or_else(|| panic!("correction {k:?} must be true or false"));
                }
                c
            }
            Some(other) => panic!("unsupported corrections value {other}"),
        }
    }
}
