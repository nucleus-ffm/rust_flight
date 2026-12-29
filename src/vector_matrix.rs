//! Port of `rocketpy.mathutils.vector_matrix` (same operation order).

use crate::pymath::PyPow;
use std::ops::{Add, BitXor, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vector {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vector {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Vector {
        Vector { x, y, z }
    }
    pub const fn zeros() -> Vector {
        Vector::new(0.0, 0.0, 0.0)
    }
    /// `abs(v)` = `(x**2 + y**2 + z**2) ** 0.5`
    #[inline]
    pub fn norm(&self) -> f64 {
        (self.x.pw(2.0) + self.y.pw(2.0) + self.z.pw(2.0)).pw(0.5)
    }
    #[inline]
    pub fn dot(&self, o: &Vector) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    /// `v ^ w`
    #[inline]
    pub fn cross(&self, o: &Vector) -> Vector {
        Vector::new(
            self.y * o.z - self.z * o.y,
            -self.x * o.z + self.z * o.x,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn cross_matrix(&self) -> Matrix {
        Matrix::new([
            [0.0, -self.z, self.y],
            [self.z, 0.0, -self.x],
            [-self.y, self.x, 0.0],
        ])
    }
    pub fn to_array(&self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
}

impl Add for Vector {
    type Output = Vector;
    #[inline]
    fn add(self, o: Vector) -> Vector {
        Vector::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for Vector {
    type Output = Vector;
    #[inline]
    fn sub(self, o: Vector) -> Vector {
        Vector::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Neg for Vector {
    type Output = Vector;
    #[inline]
    fn neg(self) -> Vector {
        Vector::new(-self.x, -self.y, -self.z)
    }
}
/// `k * v` (RocketPy computes `other * component`).
impl Mul<Vector> for f64 {
    type Output = Vector;
    #[inline]
    fn mul(self, v: Vector) -> Vector {
        Vector::new(self * v.x, self * v.y, self * v.z)
    }
}
impl Mul<f64> for Vector {
    type Output = Vector;
    #[inline]
    fn mul(self, k: f64) -> Vector {
        Vector::new(k * self.x, k * self.y, k * self.z)
    }
}
impl Div<f64> for Vector {
    type Output = Vector;
    #[inline]
    fn div(self, k: f64) -> Vector {
        Vector::new(self.x / k, self.y / k, self.z / k)
    }
}
impl BitXor for Vector {
    type Output = Vector;
    #[inline]
    fn bitxor(self, o: Vector) -> Vector {
        self.cross(&o)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix {
    pub m: [[f64; 3]; 3],
}

impl Matrix {
    #[inline]
    pub const fn new(m: [[f64; 3]; 3]) -> Matrix {
        Matrix { m }
    }
    pub const fn identity() -> Matrix {
        Matrix::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    }
    #[inline]
    pub fn transpose(&self) -> Matrix {
        let m = &self.m;
        Matrix::new([
            [m[0][0], m[1][0], m[2][0]],
            [m[0][1], m[1][1], m[2][1]],
            [m[0][2], m[1][2], m[2][2]],
        ])
    }
    #[inline]
    pub fn mul_vec(&self, v: &Vector) -> Vector {
        let m = &self.m;
        Vector::new(
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
        )
    }
    pub fn mul_mat(&self, o: &Matrix) -> Matrix {
        let a = &self.m;
        let b = &o.m;
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        Matrix::new(r)
    }
    pub fn scale(&self, k: f64) -> Matrix {
        let mut r = self.m;
        for row in r.iter_mut() {
            for v in row.iter_mut() {
                *v *= k;
            }
        }
        Matrix::new(r)
    }
    pub fn neg(&self) -> Matrix {
        self.map(|v| -v)
    }
    pub fn map(&self, f: impl Fn(f64) -> f64) -> Matrix {
        let mut r = self.m;
        for row in r.iter_mut() {
            for v in row.iter_mut() {
                *v = f(*v);
            }
        }
        Matrix::new(r)
    }
    pub fn sub(&self, o: &Matrix) -> Matrix {
        let mut r = self.m;
        for (row, orow) in r.iter_mut().zip(&o.m) {
            for (v, w) in row.iter_mut().zip(orow) {
                *v -= w;
            }
        }
        Matrix::new(r)
    }
    pub fn add(&self, o: &Matrix) -> Matrix {
        let mut r = self.m;
        for (row, orow) in r.iter_mut().zip(&o.m) {
            for (v, w) in row.iter_mut().zip(orow) {
                *v += w;
            }
        }
        Matrix::new(r)
    }
    pub fn inverse(&self) -> Matrix {
        let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = self.m;
        let ixx = yy * zz - zy * yz;
        let iyx = zx * yz - yx * zz;
        let izx = yx * zy - zx * yy;
        let ixy = zy * xz - xy * zz;
        let iyy = xx * zz - zx * xz;
        let izy = zx * xy - xx * zy;
        let ixz = xy * yz - yy * xz;
        let iyz = yx * xz - yz * xx;
        let izz = xx * yy - yx * xy;
        let det = xx * ixx + xy * iyx + xz * izx;
        Matrix::new([
            [ixx / det, ixy / det, ixz / det],
            [iyx / det, iyy / det, iyz / det],
            [izx / det, izy / det, izz / det],
        ])
    }

    /// `Matrix.transformation(quaternion)` (body → inertial).
    pub fn transformation(q: [f64; 4]) -> Matrix {
        let (q_w, q_x, q_y, q_z) = crate::tools::normalize_quaternions(q);
        let q_x2 = q_x.pw(2.0);
        let q_y2 = q_y.pw(2.0);
        let q_z2 = q_z.pw(2.0);
        let q_wx = q_w * q_x;
        let q_wy = q_w * q_y;
        let q_wz = q_w * q_z;
        let q_xy = q_x * q_y;
        let q_xz = q_x * q_z;
        let q_yz = q_y * q_z;
        Matrix::new([
            [
                1.0 - 2.0 * (q_y2 + q_z2),
                2.0 * (q_xy - q_wz),
                2.0 * (q_xz + q_wy),
            ],
            [
                2.0 * (q_xy + q_wz),
                1.0 - 2.0 * (q_x2 + q_z2),
                2.0 * (q_yz - q_wx),
            ],
            [
                2.0 * (q_xz - q_wy),
                2.0 * (q_yz + q_wx),
                1.0 - 2.0 * (q_x2 + q_y2),
            ],
        ])
    }
}
