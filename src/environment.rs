//! Port of `rocketpy.Environment` (standard and custom atmospheres).

use crate::corrections::Corrections;
use crate::function::{Extrap, Function, Interp, linspace};
use crate::pymath::PyPow;
use std::f64::consts::PI;

const GEOPOTENTIAL_HEIGHT: [f64; 9] = [-2e3, 0.0, 11e3, 20e3, 32e3, 47e3, 51e3, 71e3, 80e3];
const TEMPERATURE: [f64; 9] = [
    301.15, 288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 196.65,
];
const BETA: [f64; 9] = [
    -6.5e-3, -6.5e-3, 0.0, 1e-3, 2.8e-3, 0.0, -2.8e-3, -2e-3, 0.0,
];
const PRESSURE: [f64; 9] = [
    1.27774e5, 1.01325e5, 2.26320e4, 5.47487e3, 8.680164e2, 1.10906e2, 6.69384e1, 3.95639e0,
    8.86272e-2,
];

/// Source for a profile given as a function of height.
#[derive(Clone, Debug)]
pub enum ProfileSource {
    Constant(f64),
    Points(Vec<(f64, f64)>),
}

impl ProfileSource {
    fn to_function(&self, interp: Interp) -> Function {
        match self {
            ProfileSource::Constant(v) => Function::constant(*v),
            ProfileSource::Points(p) => Function::from_points(p, Some(interp), None),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Gravity {
    /// Somigliana normal gravity with height correction (RocketPy default).
    Somigliana,
    Constant(f64),
    Points(Vec<(f64, f64)>),
}

#[derive(Clone, Debug)]
pub enum Atmosphere {
    Standard,
    Custom {
        pressure: Option<ProfileSource>,
        temperature: Option<ProfileSource>,
        wind_u: ProfileSource,
        wind_v: ProfileSource,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Datum {
    Sirgas2000,
    Sad69,
    Nad83,
    Wgs84,
}

impl Datum {
    pub fn parse(s: &str) -> Datum {
        match s {
            "SAD69" => Datum::Sad69,
            "NAD83" => Datum::Nad83,
            "WGS84" => Datum::Wgs84,
            _ => Datum::Sirgas2000,
        }
    }
    fn ellipsoid(self) -> (f64, f64) {
        match self {
            Datum::Sirgas2000 | Datum::Wgs84 => (6378137.0, 1.0 / 298.257223563),
            Datum::Sad69 => (6378160.0, 1.0 / 298.25),
            Datum::Nad83 => (6378137.0, 1.0 / 298.257024899),
        }
    }
}

#[derive(Clone, Debug)]
pub struct EnvironmentConfig {
    pub gravity: Gravity,
    pub latitude: f64,
    pub longitude: f64,
    pub elevation: f64,
    pub datum: Datum,
    pub max_expected_height: f64,
    pub atmosphere: Atmosphere,
}

impl Default for EnvironmentConfig {
    fn default() -> Self {
        EnvironmentConfig {
            gravity: Gravity::Somigliana,
            latitude: 0.0,
            longitude: 0.0,
            elevation: 0.0,
            datum: Datum::Sirgas2000,
            max_expected_height: 80000.0,
            atmosphere: Atmosphere::Standard,
        }
    }
}

pub struct Environment {
    pub latitude: f64,
    pub longitude: f64,
    pub elevation: f64,
    pub earth_radius: f64,
    pub air_gas_constant: f64,
    pub standard_g: f64,
    pub max_expected_height: f64,
    pub earth_rotation_vector: [f64; 3],
    pub gravity: Function,
    pub pressure: Function,
    pub barometric_height: Function,
    pub temperature: Function,
    pub density: Function,
    pub speed_of_sound: Function,
    pub dynamic_viscosity: Function,
    pub wind_velocity_x: Function,
    pub wind_velocity_y: Function,
    // ISA functions are cached on first use (with the radius valid at that time).
    pressure_isa: Function,
    temperature_isa: Function,
}

pub fn geopotential_height_to_geometric_height(h: f64, radius: f64) -> f64 {
    radius * h / (radius - h)
}

pub fn calculate_earth_radius(lat: f64, semi_major_axis: f64, flattening: f64) -> f64 {
    let semi_minor_axis = semi_major_axis * (1.0 - flattening);
    let lat = lat * PI / 180.0;
    (((lat.cos() * semi_major_axis.pw(2.0)).pw(2.0)
        + (lat.sin() * semi_minor_axis.pw(2.0)).pw(2.0))
        / ((lat.cos() * semi_major_axis).pw(2.0) + (lat.sin() * semi_minor_axis).pw(2.0)))
    .sqrt()
}

fn isa_pressure_function(h: f64, earth_radius: f64, g: f64, r: f64) -> f64 {
    let hh = earth_radius * h / (earth_radius + h);
    if hh < -2000.0 {
        return PRESSURE[0];
    } else if hh > 80000.0 {
        return PRESSURE[8];
    }
    // bisect.bisect (right) - 1
    let layer = GEOPOTENTIAL_HEIGHT.partition_point(|&v| v <= hh) - 1;
    let base_h = GEOPOTENTIAL_HEIGHT[layer];
    let base_t = TEMPERATURE[layer];
    let base_p = PRESSURE[layer];
    let b = BETA[layer];
    if b != 0.0 {
        base_p * (1.0 + (b / base_t) * (hh - base_h)).pw(-g / (b * r))
    } else {
        let t = base_t + b * (hh - base_h);
        base_p * (-(hh - base_h) * (g / (r * t))).exp()
    }
}

impl Environment {
    pub fn new(cfg: &EnvironmentConfig) -> Environment {
        Environment::with_corrections(cfg, Corrections::rocketpy())
    }

    /// `Environment(...)` with optional corrections (#4: ISA functions use
    /// the site's Earth radius instead of RocketPy's placeholder).
    pub fn with_corrections(cfg: &EnvironmentConfig, corr: Corrections) -> Environment {
        // __initialize_constants (earth radius is a placeholder until the
        // datum is applied, and the ISA functions are cached with it)
        let placeholder_radius = if corr.isa_site_radius {
            let (a, f) = cfg.datum.ellipsoid();
            calculate_earth_radius(cfg.latitude, a, f)
        } else {
            6.3781 * 10f64.powi(6)
        };
        let air_gas_constant = 287.05287;
        let standard_g = 9.80665;

        // pressure_ISA / temperature_ISA (cached at first use)
        let altitudes = linspace(0.0, 80000.0, 100);
        let pressures: Vec<f64> = altitudes
            .iter()
            .map(|&h| isa_pressure_function(h, placeholder_radius, standard_g, air_gas_constant))
            .collect();
        let pressure_isa = Function::from_sorted(
            altitudes,
            pressures,
            Some(Interp::Spline),
            Some(Extrap::Natural),
        );
        let t_points: Vec<(f64, f64)> = GEOPOTENTIAL_HEIGHT
            .iter()
            .zip(TEMPERATURE.iter())
            .map(|(&h, &t)| {
                (
                    geopotential_height_to_geometric_height(h, placeholder_radius),
                    t,
                )
            })
            .collect();
        let temperature_isa = Function::from_points(&t_points, Some(Interp::Linear), None);
        let barometric_isa = pressure_isa.inverse_function();

        let mut env = Environment {
            latitude: cfg.latitude,
            longitude: cfg.longitude,
            elevation: cfg.elevation,
            earth_radius: placeholder_radius,
            air_gas_constant,
            standard_g,
            max_expected_height: cfg.max_expected_height,
            earth_rotation_vector: [0.0; 3],
            gravity: Function::constant(0.0),
            pressure: pressure_isa.clone(),
            barometric_height: barometric_isa,
            temperature: temperature_isa.clone(),
            density: Function::constant(0.0),
            speed_of_sound: Function::constant(0.0),
            dynamic_viscosity: Function::constant(0.0),
            wind_velocity_x: Function::constant(0.0),
            wind_velocity_y: Function::constant(0.0),
            pressure_isa,
            temperature_isa,
        };
        // set_atmospheric_model("standard_atmosphere") in __init__
        env.set_standard_atmosphere();

        // Earth geometry and rotation
        let (a, f) = cfg.datum.ellipsoid();
        env.earth_radius = calculate_earth_radius(env.latitude, a, f);
        let w_earth = 2.0 * PI / 86164.1;
        let lat = env.latitude.to_radians();
        env.earth_rotation_vector = [0.0, w_earth * lat.cos(), w_earth * lat.sin()];

        // Gravity model (uses max_expected_height at this point = 80 km)
        env.gravity = match &cfg.gravity {
            Gravity::Somigliana => {
                let latitude = env.latitude;
                Function::from_real_fn(move |h| somigliana(latitude, h))
            }
            Gravity::Constant(g) => Function::constant(*g),
            Gravity::Points(p) => Function::from_points(p, None, None),
        }
        .set_discrete(
            0.0,
            env.max_expected_height,
            100,
            Interp::Spline,
            Extrap::Constant,
        );

        if let Atmosphere::Custom { .. } = cfg.atmosphere {
            env.set_atmosphere(&cfg.atmosphere);
        }
        env
    }

    fn set_standard_atmosphere(&mut self) {
        self.pressure = self.pressure_isa.clone();
        self.barometric_height = self.pressure_isa.inverse_function();
        self.temperature = self.temperature_isa.clone();
        self.wind_velocity_x = Function::constant(0.0);
        self.wind_velocity_y = Function::constant(0.0);
        self.max_expected_height = 80000.0;
        self.calculate_derived_profiles();
    }

    pub fn set_atmosphere(&mut self, atm: &Atmosphere) {
        match atm {
            Atmosphere::Standard => self.set_standard_atmosphere(),
            Atmosphere::Custom {
                pressure,
                temperature,
                wind_u,
                wind_v,
            } => {
                let mut max_h = if self.max_expected_height != 0.0 {
                    self.max_expected_height
                } else {
                    1000.0
                };
                match pressure {
                    None => {
                        self.pressure = self.pressure_isa.clone();
                        self.barometric_height = self.pressure_isa.inverse_function();
                    }
                    Some(src) => {
                        self.pressure = src.to_function(Interp::Linear);
                        self.barometric_height = match &self.pressure {
                            Function::Array(_) => self.pressure.inverse_function(),
                            _ => panic!("custom pressure must be an array profile"),
                        };
                        if let Function::Array(a) = &self.pressure {
                            max_h = max_h.max(a.x_max());
                        }
                    }
                }
                match temperature {
                    None => self.temperature = self.temperature_isa.clone(),
                    Some(src) => {
                        self.temperature = src.to_function(Interp::Linear);
                        if let Function::Array(a) = &self.temperature {
                            max_h = max_h.max(a.x_max());
                        }
                    }
                }
                self.wind_velocity_x = wind_u.to_function(Interp::Linear);
                self.wind_velocity_y = wind_v.to_function(Interp::Linear);
                if let Function::Array(a) = &self.wind_velocity_x {
                    max_h = max_h.max(a.x_max());
                }
                self.max_expected_height = max_h;
                self.calculate_derived_profiles();
            }
        }
    }

    fn calculate_derived_profiles(&mut self) {
        let r = self.air_gas_constant;
        // D = P / (R * T)
        self.density = self.pressure.div(&self.temperature.rmuls(r));
        // a = (G * R * T) ** 0.5
        self.speed_of_sound = self.temperature.rmuls(1.4 * r).pows(0.5);
        // mu = (B * T ** 1.5) / (T + S)
        let b = 1.458e-6;
        let s = 110.4;
        self.dynamic_viscosity = self
            .temperature
            .pows(1.5)
            .rmuls(b)
            .div(&self.temperature.adds(s));
    }
}

/// `Environment.somigliana_gravity(height)`.
pub fn somigliana(latitude: f64, height: f64) -> f64 {
    let a = 6378137.0;
    let f = 1.0 / 298.257223563;
    let m_rot = 3.449786506841e-3;
    let g_e = 9.7803253359;
    let k_somgl = 1.931852652458e-3;
    let first_ecc_sqrd = 6.694379990141e-3;
    let sin_lat_sqrd = (latitude * PI / 180.0).sin().pw(2.0);
    let gravity_somgl =
        g_e * ((1.0 + k_somgl * sin_lat_sqrd) / (1.0 - first_ecc_sqrd * sin_lat_sqrd).sqrt());
    let height_correction = 1.0 - height * 2.0 / a * (1.0 + f + m_rot - 2.0 * f * sin_lat_sqrd)
        + 3.0 * height.pw(2.0) / a.pw(2.0);
    height_correction * gravity_somgl
}
