//! Port of `rocketpy.motors.tank_geometry`, `rocketpy.motors.fluid` and
//! `rocketpy.motors.tank` (the four tank kinds used by liquid and hybrid
//! motors).
//!
//! Every quantity is built with the same Function operations, in the same
//! order and with the same operand order as RocketPy, because the left
//! operand of an array operation decides the interpolation of the result.
//! Fluid densities are constants (RocketPy also accepts density functions of
//! temperature and pressure; those are not supported here).

use crate::function::{Extrap, Function, Interp, linspace};
use crate::pymath::PyPow;
use std::f64::consts::PI;

/// Shape of a tank, in its own frame (height measured from its centre).
#[derive(Clone, Debug)]
pub enum GeometryConfig {
    /// `CylindricalTank(radius, height, spherical_caps)`.
    Cylindrical {
        radius: f64,
        height: f64,
        spherical_caps: bool,
    },
    /// `SphericalTank(radius)`.
    Spherical { radius: f64 },
}

/// A time-dependent tank input: constant or `(time, value)` points
/// (linearly interpolated, as RocketPy does for tank inputs).
#[derive(Clone, Debug)]
pub enum TankInput {
    Constant(f64),
    Points(Vec<(f64, f64)>),
}

#[derive(Clone, Debug)]
pub enum TankKind {
    /// `MassFlowRateBasedTank`.
    MassFlowRate {
        initial_liquid_mass: f64,
        initial_gas_mass: f64,
        liquid_mass_flow_rate_in: TankInput,
        gas_mass_flow_rate_in: TankInput,
        liquid_mass_flow_rate_out: TankInput,
        gas_mass_flow_rate_out: TankInput,
    },
    /// `MassBasedTank`.
    Mass {
        liquid_mass: TankInput,
        gas_mass: TankInput,
    },
    /// `LevelBasedTank` (liquid height over time).
    Level { liquid_height: TankInput },
    /// `UllageBasedTank` (gas volume over time).
    Ullage { ullage: TankInput },
}

#[derive(Clone, Debug)]
pub struct TankConfig {
    pub name: String,
    pub geometry: GeometryConfig,
    /// `flux_time` as (start, end); RocketPy's scalar `t` means (0, t).
    pub flux_time: (f64, f64),
    pub liquid_density: f64,
    pub gas_density: f64,
    /// `discretize` (RocketPy default 100; `None` disables discretization).
    pub discretize: Option<usize>,
    /// The `TankInput::Points` are already RocketPy's discretized inputs
    /// (written by the converter): use them as they are instead of
    /// resampling them.
    pub inputs_discretized: bool,
    pub kind: TankKind,
}

/// `TankGeometry` quantities.
#[derive(Clone)]
pub struct TankGeometry {
    pub radius: Function,
    pub area: Function,
    pub volume: Function,
    pub inverse_volume: Function,
    pub bottom: f64,
    pub top: f64,
    pub total_volume: f64,
    pub average_radius: f64,
}

impl TankGeometry {
    pub fn new(cfg: &GeometryConfig) -> TankGeometry {
        // (domain, radius(h)) sections, sorted by domain like PiecewiseFunction
        type Section = ((f64, f64), Box<dyn Fn(f64) -> f64>);
        let mut sections: Vec<Section> = match *cfg {
            GeometryConfig::Cylindrical {
                radius,
                height,
                spherical_caps: false,
            } => {
                vec![((-height / 2.0, height / 2.0), Box::new(move |_| radius))]
            }
            GeometryConfig::Cylindrical {
                radius,
                height,
                spherical_caps: true,
            } => vec![
                (
                    (-height / 2.0 + radius, height / 2.0 - radius),
                    Box::new(move |_| radius),
                ),
                (
                    (-height / 2.0, -height / 2.0 + radius),
                    Box::new(move |h: f64| {
                        (radius.pw(2.0) - (h + (height / 2.0 - radius)).pw(2.0))
                            .abs()
                            .pw(0.5)
                    }),
                ),
                (
                    (height / 2.0 - radius, height / 2.0),
                    Box::new(move |h: f64| {
                        (radius.pw(2.0) - (h - (height / 2.0 - radius)).pw(2.0))
                            .abs()
                            .pw(0.5)
                    }),
                ),
            ],
            GeometryConfig::Spherical { radius } => {
                vec![(
                    (-radius, radius),
                    Box::new(move |h: f64| (radius.pw(2.0) - h.pw(2.0)).pw(0.5)),
                )]
            }
        };
        sections.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        // PiecewiseFunction(source, datapoints=100), interpolation spline
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        for ((lower, upper), f) in &sections {
            let mut grid = linspace(*lower, *upper, 100);
            if !xs.is_empty() && *lower == *xs.last().unwrap() {
                grid.remove(0);
            }
            for &h in &grid {
                ys.push(f(h));
            }
            xs.extend(grid);
        }
        let bottom = sections.iter().map(|s| s.0.0).fold(f64::INFINITY, f64::min);
        let top = sections
            .iter()
            .map(|s| s.0.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let radius = Function::from_sorted(xs, ys, Some(Interp::Spline), None);
        let average_radius = radius.average(bottom, top);
        // area = pi * radius ** 2   (funcify: extrapolation='zero')
        let area = radius.pows(2.0).rmuls(PI).with_extrap(Extrap::Zero);
        // volume = area.integral_function(bottom)   (extrapolation='zero')
        let volume = area
            .integral_function_between(bottom, area.array().unwrap().x_max(), 100)
            .with_extrap(Extrap::Zero);
        let total_volume = volume.get(top);
        // inverse_volume: flipped array, then extrapolation='natural'
        let inverse_volume = volume.inverse_function().with_extrap(Extrap::Natural);
        TankGeometry {
            radius,
            area,
            volume,
            inverse_volume,
            bottom,
            top,
            total_volume,
            average_radius,
        }
    }

    fn adjust_upper(lower: f64, upper: f64) -> f64 {
        if upper - lower < 1e-08 {
            upper + 1e-12
        } else {
            upper
        }
    }

    /// `volume_moment(lower, upper)`.
    pub fn volume_moment(&self, lower: f64, upper: f64) -> Function {
        let height = self.area.identity_function();
        let upper = Self::adjust_upper(lower, upper);
        height
            .mul(&self.area)
            .integral_function_between(lower, upper, 100)
    }

    /// `Ix_volume(lower, upper)`.
    pub fn ix_volume(&self, lower: f64, upper: f64) -> Function {
        let height2 = self.radius.identity_function().pows(2.0);
        let upper = Self::adjust_upper(lower, upper);
        self.area
            .mul(&height2.add(&self.radius.pows(2.0).divs(4.0)))
            .integral_function_between(lower, upper, 100)
    }
}

/// All `Tank` outputs used by the motors (plus the intermediate ones, for
/// verification).
#[derive(Clone)]
pub struct Tank {
    pub name: String,
    pub geometry: TankGeometry,
    pub fluid_mass: Function,
    pub net_mass_flow_rate: Function,
    pub liquid_volume: Function,
    pub gas_volume: Function,
    pub liquid_height: Function,
    pub gas_height: Function,
    pub liquid_mass: Function,
    pub gas_mass: Function,
    pub liquid_center_of_mass: Function,
    pub gas_center_of_mass: Function,
    pub center_of_mass: Function,
    pub liquid_inertia: Function,
    pub gas_inertia: Function,
    pub inertia: Function,
}

fn input_function(input: &TankInput, extrap: Option<Extrap>) -> Function {
    match input {
        TankInput::Constant(v) => Function::constant(*v),
        TankInput::Points(pts) => Function::from_points(pts, Some(Interp::Linear), extrap),
    }
}

/// `_check_height_bounds`-style errors when a fluid level leaves the tank.
fn check_compose_height(name: &str, what: &str, h: &Function, g: &TankGeometry) {
    if h.y_array().iter().any(|&v| v - g.bottom < 0.0) {
        panic!("The tank '{name}' is underfilled. The {what} is below the tank bottom.");
    }
    if h.y_array().iter().any(|&v| v - g.top > 0.0) {
        panic!("The tank '{name}' is overfilled. The {what} is above the tank top.");
    }
}

impl Tank {
    pub fn new(cfg: &TankConfig) -> Tank {
        let g = TankGeometry::new(&cfg.geometry);
        let (t0, t1) = cfg.flux_time;
        let name = cfg.name.as_str();
        // Densities: Fluid.get_time_variable_density on the discretized
        // temperature/pressure grid (constant densities).
        let density_on = |rho: f64, model: Option<&Function>| -> Function {
            match (cfg.discretize, model) {
                (Some(n), _) if n > 0 => Function::from_sorted(
                    linspace(t0, t1, n),
                    vec![rho; n],
                    Some(Interp::Linear),
                    Some(Extrap::Constant),
                ),
                (_, Some(m)) => Function::constant(rho).set_discrete_based_on_model(m),
                _ => Function::constant(rho),
            }
        };
        // `_discretize_fluid_inputs`: set_discrete(*flux_time, n, 'linear')
        let discretize = |f: Function| -> Function {
            match cfg.discretize {
                // already RocketPy's discretized samples: only the settings
                // set_discrete would have applied
                Some(n) if n > 0 && cfg.inputs_discretized && f.is_array() => {
                    f.recast(Some(Interp::Linear), Some(Extrap::Constant))
                }
                Some(n) if n > 0 => f.set_discrete(t0, t1, n, Interp::Linear, Extrap::Constant),
                _ => f,
            }
        };

        let (
            liquid_mass,
            gas_mass,
            liquid_volume,
            gas_volume,
            liquid_height,
            gas_height,
            fluid_mass,
            net,
            ld,
            gd,
        );
        match &cfg.kind {
            TankKind::MassFlowRate {
                initial_liquid_mass,
                initial_gas_mass,
                liquid_mass_flow_rate_in,
                gas_mass_flow_rate_in,
                liquid_mass_flow_rate_out,
                gas_mass_flow_rate_out,
            } => {
                let lin = discretize(input_function(liquid_mass_flow_rate_in, Some(Extrap::Zero)));
                let gin = discretize(input_function(gas_mass_flow_rate_in, Some(Extrap::Zero)));
                let lout = discretize(input_function(
                    liquid_mass_flow_rate_out,
                    Some(Extrap::Zero),
                ));
                let gout = discretize(input_function(gas_mass_flow_rate_out, Some(Extrap::Zero)));
                ld = density_on(cfg.liquid_density, Some(&lin));
                gd = density_on(cfg.gas_density, Some(&gin));
                let n = cfg.discretize.unwrap_or(100);
                let net_liquid = lin.sub(&lout).with_extrap(Extrap::Zero);
                let net_gas = gin.sub(&gout).with_extrap(Extrap::Zero);
                liquid_mass = net_liquid.integral_function(n).radds(*initial_liquid_mass);
                if liquid_mass.y_array().iter().any(|&m| m < 0.0) {
                    panic!(
                        "The tank {name} is underfilled. The liquid mass is negative given the mass flow rates."
                    );
                }
                gas_mass = net_gas.integral_function(n).radds(*initial_gas_mass);
                if gas_mass.y_array().iter().any(|&m| m < -1e-06) {
                    panic!(
                        "The tank {name} is underfilled. The gas mass is negative given the mass flow rates."
                    );
                }
                fluid_mass = liquid_mass.add(&gas_mass);
                net = net_liquid.add(&net_gas).with_extrap(Extrap::Zero);
                liquid_volume = liquid_mass.div(&ld);
                gas_volume = gas_mass.div(&gd);
                liquid_height = g.inverse_volume.compose(&liquid_volume);
                check_compose_height(name, "liquid height", &liquid_height, &g);
                gas_height = g.inverse_volume.compose(&gas_volume.add(&liquid_volume));
                if gas_height.y_array().iter().any(|&v| v - g.top > 0.0) {
                    panic!(
                        "The tank '{name}' is overfilled. The gas height is above the tank top."
                    );
                }
            }
            TankKind::Mass {
                liquid_mass: lm,
                gas_mass: gm,
            } => {
                liquid_mass = discretize(input_function(lm, None));
                gas_mass = discretize(input_function(gm, None));
                ld = density_on(cfg.liquid_density, Some(&liquid_mass));
                gd = density_on(cfg.gas_density, Some(&gas_mass));
                fluid_mass = liquid_mass.add(&gas_mass);
                net = fluid_mass.derivative_function();
                gas_volume = gas_mass.div(&gd);
                liquid_volume = liquid_mass.div(&ld);
                liquid_height = g.inverse_volume.compose(&liquid_volume);
                check_compose_height(name, "liquid height", &liquid_height, &g);
                gas_height = g.inverse_volume.compose(&gas_volume.add(&liquid_volume));
                if gas_height.y_array().iter().any(|&v| v - g.top > 0.0) {
                    panic!("The tank {name} is overfilled. The gas height is above the tank top.");
                }
            }
            TankKind::Level { liquid_height: lh } => {
                let level = discretize(input_function(lh, None));
                ld = density_on(cfg.liquid_density, Some(&level));
                gd = density_on(cfg.gas_density, Some(&level));
                liquid_height = level.clone();
                liquid_volume = g.volume.compose(&liquid_height);
                gas_volume = Function::constant(g.total_volume)
                    .set_discrete_based_on_model(&liquid_volume)
                    .sub(&liquid_volume);
                liquid_mass = liquid_volume.mul(&ld);
                gas_mass = gas_volume.mul(&gd);
                fluid_mass = liquid_mass
                    .add(&gas_mass)
                    .set_discrete_based_on_model(&level);
                net = fluid_mass.derivative_function();
                gas_height = Function::constant(g.top)
                    .set_discrete_based_on_model(&level)
                    .with_interp(Interp::Linear);
            }
            TankKind::Ullage { ullage } => {
                let ull = discretize(input_function(ullage, None));
                ld = density_on(cfg.liquid_density, Some(&ull));
                gd = density_on(cfg.gas_density, Some(&ull));
                gas_volume = ull.clone();
                liquid_volume = ull.subs(g.total_volume).neg();
                gas_mass = gas_volume.mul(&gd);
                liquid_mass = liquid_volume.mul(&ld);
                fluid_mass = liquid_mass.add(&gas_mass);
                net = fluid_mass.derivative_function();
                liquid_height = g.inverse_volume.compose(&liquid_volume);
                gas_height = Function::constant(g.top)
                    .set_discrete_based_on_model(&gas_volume)
                    .with_interp(Interp::Linear);
            }
        }
        check_volume_bounds(name, &g, &gas_volume, &liquid_volume);

        // ---- centers of mass (Tank base class) ----
        let liquid_center_of_mass = {
            let moment = g.volume_moment(g.bottom, liquid_height.y_max());
            let liquid_moment = moment.compose(&liquid_height);
            let centroid = liquid_moment.div(&liquid_volume);
            let limit = 0.0001 * g.total_volume;
            let bound: Vec<bool> = liquid_volume.y_array().iter().map(|&v| v < limit).collect();
            if bound.iter().any(|&b| b) {
                let y = centroid
                    .y_array()
                    .iter()
                    .zip(&bound)
                    .map(|(&c, &b)| if b { g.bottom } else { c })
                    .collect();
                centroid.with_y(y, Interp::Spline, Extrap::Constant)
            } else {
                centroid
            }
        };
        let gas_center_of_mass = {
            let moment = g.volume_moment(g.bottom, gas_height.y_max());
            let upper_moment = moment.compose(&gas_height);
            let lower_moment = moment.compose(&liquid_height);
            let centroid = upper_moment.sub(&lower_moment).div(&gas_volume);
            let limit = 0.0001 * g.total_volume;
            let bound: Vec<bool> = gas_volume.y_array().iter().map(|&v| v < limit).collect();
            if bound.iter().any(|&b| b) {
                let y = centroid
                    .y_array()
                    .iter()
                    .zip(&bound)
                    .zip(liquid_height.y_array())
                    .map(|((&c, &b), &lh)| if b { lh } else { c })
                    .collect();
                centroid.with_y(y, Interp::Spline, Extrap::Constant)
            } else {
                centroid
            }
        };
        let center_of_mass = {
            let com = liquid_center_of_mass
                .mul(&liquid_mass)
                .add(&gas_center_of_mass.mul(&gas_mass))
                .div(&fluid_mass);
            let limit = gd.rmuls(0.001 * g.total_volume);
            let bound: Vec<bool> = match &limit {
                Function::Array(_) => fluid_mass
                    .y_array()
                    .iter()
                    .zip(limit.y_array())
                    .map(|(&m, &l)| m < l)
                    .collect(),
                _ => fluid_mass
                    .y_array()
                    .iter()
                    .map(|&m| m < limit.get(0.0))
                    .collect(),
            };
            if bound.iter().any(|&b| b) {
                let y = com
                    .y_array()
                    .iter()
                    .zip(&bound)
                    .map(|(&c, &b)| if b { g.bottom } else { c })
                    .collect();
                com.with_y(y, Interp::Spline, Extrap::Constant)
            } else {
                com
            }
        };
        // ---- inertias ----
        let liquid_inertia = {
            let mut ixv = g
                .ix_volume(g.bottom, liquid_height.y_max())
                .compose(&liquid_height);
            ixv = ixv.sub(&liquid_volume.mul(&liquid_center_of_mass.pows(2.0)));
            ixv =
                ixv.add(&liquid_volume.mul(&liquid_center_of_mass.sub(&center_of_mass).pows(2.0)));
            ld.mul(&ixv)
        };
        let gas_inertia = {
            let ix = g.ix_volume(g.bottom, gas_height.y_max());
            let lower = ix.compose(&liquid_height);
            let upper = ix.compose(&gas_height);
            let mut iv = upper.sub(&lower);
            iv = iv.sub(&gas_volume.mul(&gas_center_of_mass.pows(2.0)));
            iv = iv.add(&gas_volume.mul(&gas_center_of_mass.sub(&center_of_mass).pows(2.0)));
            gd.mul(&iv)
        };
        let inertia = liquid_inertia.add(&gas_inertia);
        Tank {
            name: cfg.name.clone(),
            geometry: g,
            fluid_mass,
            net_mass_flow_rate: net,
            liquid_volume,
            gas_volume,
            liquid_height,
            gas_height,
            liquid_mass,
            gas_mass,
            liquid_center_of_mass,
            gas_center_of_mass,
            center_of_mass,
            liquid_inertia,
            gas_inertia,
            inertia,
        }
    }
}

/// `Tank._check_volume_bounds`.
fn check_volume_bounds(
    name: &str,
    g: &TankGeometry,
    gas_volume: &Function,
    liquid_volume: &Function,
) {
    for (what, v) in [("gas volume", gas_volume), ("liquid volume", liquid_volume)] {
        let ys: Vec<f64> = match v {
            Function::Scalar(c) => vec![*c],
            _ => v.y_array().to_vec(),
        };
        if ys.iter().any(|&y| y > g.total_volume + 1e-06) {
            panic!(
                "The tank '{name}' is overfilled. The {what} is greater than the total volume of the tank."
            );
        } else if ys.iter().any(|&y| y < -1e-06) {
            panic!("The tank '{name}' is underfilled. The {what} is negative.");
        }
    }
}
