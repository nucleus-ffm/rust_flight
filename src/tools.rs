//! Port of the numerical helpers in `rocketpy.tools` used by the simulation.

use crate::complex::C;
use crate::pymath::PyPow;

pub fn normalize_quaternions(q: [f64; 4]) -> (f64, f64, f64, f64) {
    let [q_w, q_x, q_y, q_z] = q;
    let q_norm = (q_w.pw(2.0) + q_x.pw(2.0) + q_y.pw(2.0) + q_z.pw(2.0)).pw(0.5);
    if q_norm == 0.0 {
        return (1.0, 0.0, 0.0, 0.0);
    }
    (q_w / q_norm, q_x / q_norm, q_y / q_norm, q_z / q_norm)
}

/// 3-1-3 Euler angles to Euler parameters.
pub fn euler313_to_quaternions(phi: f64, theta: f64, psi: f64) -> [f64; 4] {
    let cphi = (phi / 2.0).cos();
    let sphi = (phi / 2.0).sin();
    let ctheta = (theta / 2.0).cos();
    let stheta = (theta / 2.0).sin();
    let cpsi = (psi / 2.0).cos();
    let spsi = (psi / 2.0).sin();
    let e0 = cphi * ctheta * cpsi - sphi * ctheta * spsi;
    let e1 = cphi * cpsi * stheta + sphi * stheta * spsi;
    let e2 = cphi * stheta * spsi - sphi * cpsi * stheta;
    let e3 = cphi * ctheta * spsi + ctheta * cpsi * sphi;
    [e0, e1, e2, e3]
}

/// Coefficients (a, b, c, d) of `a x^3 + b x^2 + c x + d`.
pub fn calculate_cubic_hermite_coefficients(
    x0: f64,
    x1: f64,
    y0: f64,
    yp0: f64,
    y1: f64,
    yp1: f64,
) -> (f64, f64, f64, f64) {
    let dx = x1 - x0;
    let d = y0;
    let c = yp0;
    let b = (3.0 * y1 - yp1 * dx - 2.0 * c * dx - 3.0 * d) / dx.pw(2.0);
    let a = -(2.0 * y1 - yp1 * dx - c * dx - 2.0 * d) / dx.pw(3.0);
    (a, b, c, d)
}

/// Python float/complex `**` for the cubic-root formula: real bases with a
/// non-integer exponent become complex when negative.
fn py_pow_any(z: C, p: f64) -> C {
    if z.im == 0.0 && (z.re >= 0.0 || p == p.floor()) {
        return C::real(z.re.pw(p));
    }
    // Python promotes to complex and uses _Py_c_pow (polar form).
    let vabs = z.re.hypot(z.im);
    let len = vabs.pw(p);
    let at = z.im.atan2(z.re);
    let phase = at * p;
    C::new(len * phase.cos(), len * phase.sin())
}

/// Cardano's formula exactly as written in `find_roots_cubic_function`.
pub fn find_roots_cubic_function(a: f64, b: f64, c: f64, d: f64) -> [C; 3] {
    let delta_0 = b.pw(2.0) - 3.0 * a * c;
    let delta_1 = 2.0 * b.pw(3.0) - 9.0 * a * b * c + 27.0 * d * a.pw(2.0);
    let disc = delta_1.pw(2.0) - 4.0 * delta_0.pw(3.0);
    let sq = py_pow_any(C::real(disc), 0.5);
    let inner = (C::real(delta_1) + sq) / 2.0;
    let c1 = py_pow_any(inner, 1.0 / 3.0);

    let k = -(1.0 / (3.0 * a));
    let x_of = |c2: C| -> C {
        let s = C::real(b) + c2 + C::real(delta_0) / c2;
        s * k
    };
    // (-1/2 + 1j*sqrt(3)/2) ** 1 and ** 2 (complex integer powers)
    let w = C::new(-1.0 / 2.0, 3f64.pw(0.5) / 2.0);
    let w1 = w.pw(1.0);
    let w2 = w.pw(2.0);
    let x1 = x_of(c1);
    let x2 = x_of(c1 * w1);
    let x3 = x_of(c1 * w2);
    [x1, x2, x3]
}

pub fn find_root_linear_interpolation(x0: f64, x1: f64, y0: f64, y1: f64, y: f64) -> f64 {
    let m = (y1 - y0) / (x1 - x0);
    let c = y0 - m * x0;
    (y - c) / m
}

/// Index of the element of a sorted slice closest to `value`.
pub fn find_closest(seq: &[f64], value: f64) -> usize {
    let pivot = seq.partition_point(|&v| v < value);
    if pivot == 0 {
        return 0;
    }
    if pivot == seq.len() {
        return pivot - 1;
    }
    let smaller = seq[pivot - 1];
    let greater = seq[pivot];
    if value - smaller <= greater - value {
        pivot - 1
    } else {
        pivot
    }
}

pub fn parallel_axis_theorem_from_com(com_inertia: f64, mass: f64, distance: f64) -> f64 {
    com_inertia + mass * distance.pw(2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_roots() {
        // (x-1)(x-2)(x-3) = x^3 - 6x^2 + 11x - 6
        let r = find_roots_cubic_function(1.0, -6.0, 11.0, -6.0);
        let mut re: Vec<f64> = r.iter().map(|z| z.re).collect();
        re.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (got, want) in re.iter().zip([1.0, 2.0, 3.0]) {
            assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        }
    }
}
