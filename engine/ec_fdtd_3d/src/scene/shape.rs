//! Shapes and their signed distance functions, in metres.

use cgmath::{InnerSpace, Quaternion, Rotation, Vector3};
use gpu_common::primitives::{Axis3D, HasAxis3D};

use crate::error::{FdtdError, FdtdResult};

/// Axis-aligned bounding box in physical coordinates (meters).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vector3<f64>,
    pub max: Vector3<f64>,
}

impl Aabb {
    pub fn new(min: Vector3<f64>, max: Vector3<f64>) -> Self {
        Self { min, max }
    }

    /// The box from corner `min` to corner `max` (metres). Any axis may have zero size: one zero
    /// axis makes a sheet, two a line, three a point.
    pub fn cuboid(min: [f64; 3], max: [f64; 3]) -> Self {
        Self::new(min.into(), max.into())
    }

    pub fn validate(&self) -> FdtdResult<()> {
        for axis in Axis3D::ALL {
            let lo = *self.min.get_axis(axis);
            let hi = *self.max.get_axis(axis);
            if !lo.is_finite() || !hi.is_finite() {
                return Err(FdtdError::InvalidScene(format!(
                    "AABB has non-finite bounds on axis {}",
                    axis.label()
                )));
            }
            if lo > hi {
                return Err(FdtdError::InvalidScene(format!(
                    "AABB min ({lo}) > max ({hi}) on axis {}",
                    axis.label()
                )));
            }
        }
        Ok(())
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            min: Vector3::new(
                self.min.x.min(other.min.x),
                self.min.y.min(other.min.y),
                self.min.z.min(other.min.z),
            ),
            max: Vector3::new(
                self.max.x.max(other.max.x),
                self.max.y.max(other.max.y),
                self.max.z.max(other.max.z),
            ),
        }
    }

    pub fn size(&self) -> Vector3<f64> {
        self.max - self.min
    }

    pub fn center(&self) -> Vector3<f64> {
        (self.min + self.max) * 0.5
    }

    pub fn axis_range(&self, axis: Axis3D) -> (f64, f64) {
        (*self.min.get_axis(axis), *self.max.get_axis(axis))
    }

    pub fn corners(&self) -> [Vector3<f64>; 8] {
        [
            Vector3::new(self.min.x, self.min.y, self.min.z),
            Vector3::new(self.max.x, self.min.y, self.min.z),
            Vector3::new(self.min.x, self.max.y, self.min.z),
            Vector3::new(self.max.x, self.max.y, self.min.z),
            Vector3::new(self.min.x, self.min.y, self.max.z),
            Vector3::new(self.max.x, self.min.y, self.max.z),
            Vector3::new(self.min.x, self.max.y, self.max.z),
            Vector3::new(self.max.x, self.max.y, self.max.z),
        ]
    }
}

/// Returns the `(u, v)` tangential axes matching `ec_fdtd_3d::PecSheet` conventions:
/// - `Axis3D::X` -> `(Y, Z)`
/// - `Axis3D::Y` -> `(X, Z)`
/// - `Axis3D::Z` -> `(X, Y)`
pub const fn sheet_tangential_axes(normal: Axis3D) -> (Axis3D, Axis3D) {
    match normal {
        Axis3D::X => (Axis3D::Y, Axis3D::Z),
        Axis3D::Y => (Axis3D::X, Axis3D::Z),
        Axis3D::Z => (Axis3D::X, Axis3D::Y),
    }
}

/// Composes a 3D point from `(normal_coord, u_coord, v_coord)` for a given `normal` axis.
pub fn sheet_point_to_3d(normal: Axis3D, coord: f64, u: f64, v: f64) -> Vector3<f64> {
    match normal {
        Axis3D::X => Vector3::new(coord, u, v),
        Axis3D::Y => Vector3::new(u, coord, v),
        Axis3D::Z => Vector3::new(u, v, coord),
    }
}

/// Closed 2D profile in tangential `(u, v)` coordinates (metres), used by [`Shape::Extruded2d`]
/// and [`Shape::Sheet2d`].
#[derive(Clone, Debug, PartialEq)]
pub enum Profile2d {
    /// Simple closed polygon defined by its ordered `(u, v)` vertices (implicitly closed).
    Polygon { vertices: Vec<[f64; 2]> },
    /// Capsule (rounded-cap trace segment) from `a` to `b` with half-width `radius`.
    Capsule {
        a: [f64; 2],
        b: [f64; 2],
        radius: f64,
    },
    /// Axis-aligned rounded rectangle centred at `center` with half-extents `(half_u, half_v)`
    /// and corner radius `corner_radius` (`0.0` = sharp rectangle).
    RoundedRect {
        center: [f64; 2],
        half_u: f64,
        half_v: f64,
        corner_radius: f64,
    },
}

impl Profile2d {
    pub fn validate(&self) -> FdtdResult<()> {
        match self {
            Self::Polygon { vertices } => {
                if vertices.len() < 3 {
                    return Err(FdtdError::InvalidScene(format!(
                        "Profile2d::Polygon requires at least 3 vertices (got {})",
                        vertices.len()
                    )));
                }
                if vertices.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
                    return Err(FdtdError::InvalidScene(
                        "Profile2d::Polygon has non-finite vertex coordinates".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::Capsule { a, b, radius } => {
                if !a[0].is_finite()
                    || !a[1].is_finite()
                    || !b[0].is_finite()
                    || !b[1].is_finite()
                    || !radius.is_finite()
                    || *radius <= 0.0
                {
                    return Err(FdtdError::InvalidScene(format!(
                        "Profile2d::Capsule requires finite endpoints and positive radius (r={radius})"
                    )));
                }
                Ok(())
            }
            Self::RoundedRect {
                center,
                half_u,
                half_v,
                corner_radius,
            } => {
                if !center[0].is_finite()
                    || !center[1].is_finite()
                    || !half_u.is_finite()
                    || !half_v.is_finite()
                    || !corner_radius.is_finite()
                    || *half_u <= 0.0
                    || *half_v <= 0.0
                    || *corner_radius < 0.0
                {
                    return Err(FdtdError::InvalidScene(format!(
                        "Profile2d::RoundedRect requires finite positive half-extents and non-negative corner_radius (hu={half_u}, hv={half_v}, r={corner_radius})"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Tight 2D axis-aligned bounding box `([u_min, v_min], [u_max, v_max])`.
    pub fn aabb_2d(&self) -> ([f64; 2], [f64; 2]) {
        match self {
            Self::Polygon { vertices } => {
                let mut lo = [f64::INFINITY; 2];
                let mut hi = [f64::NEG_INFINITY; 2];
                for p in vertices {
                    lo[0] = lo[0].min(p[0]);
                    lo[1] = lo[1].min(p[1]);
                    hi[0] = hi[0].max(p[0]);
                    hi[1] = hi[1].max(p[1]);
                }
                (lo, hi)
            }
            Self::Capsule { a, b, radius } => (
                [a[0].min(b[0]) - *radius, a[1].min(b[1]) - *radius],
                [a[0].max(b[0]) + *radius, a[1].max(b[1]) + *radius],
            ),
            Self::RoundedRect {
                center,
                half_u,
                half_v,
                ..
            } => (
                [center[0] - *half_u, center[1] - *half_v],
                [center[0] + *half_u, center[1] + *half_v],
            ),
        }
    }

    /// Exact 2D area in m².
    pub fn area(&self) -> f64 {
        use std::f64::consts::PI;
        match self {
            Self::Polygon { vertices } => {
                let n = vertices.len();
                if n < 3 {
                    return 0.0;
                }
                let mut sum = 0.0;
                for i in 0..n {
                    let a = vertices[i];
                    let b = vertices[(i + 1) % n];
                    sum += a[0] * b[1] - b[0] * a[1];
                }
                0.5 * sum.abs()
            }
            Self::Capsule { a, b, radius } => {
                let len = (b[0] - a[0]).hypot(b[1] - a[1]);
                PI * radius * radius + 2.0 * radius * len
            }
            Self::RoundedRect {
                half_u,
                half_v,
                corner_radius,
                ..
            } => {
                let r = corner_radius.min(*half_u).min(*half_v);
                4.0 * half_u * half_v - (4.0 - PI) * r * r
            }
        }
    }

    /// Exact 2D signed distance (`<= 0` inside).
    pub fn sdf_2d(&self, u: f64, v: f64) -> f64 {
        match self {
            Self::Capsule { a, b, radius } => {
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len2 = dx * dx + dy * dy;
                let t = if len2 <= 1e-30 {
                    0.0
                } else {
                    (((u - a[0]) * dx + (v - a[1]) * dy) / len2).clamp(0.0, 1.0)
                };
                let cx = a[0] + t * dx;
                let cy = a[1] + t * dy;
                (u - cx).hypot(v - cy) - *radius
            }
            Self::RoundedRect {
                center,
                half_u,
                half_v,
                corner_radius,
            } => {
                let r = corner_radius.min(*half_u).min(*half_v);
                let qx = (u - center[0]).abs() - (*half_u - r);
                let qy = (v - center[1]).abs() - (*half_v - r);
                qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r
            }
            Self::Polygon { vertices } => {
                let n = vertices.len();
                if n < 3 {
                    return f64::INFINITY;
                }
                let mut min_d2 = f64::INFINITY;
                let mut inside = false;
                for i in 0..n {
                    let a = vertices[i];
                    let b = vertices[(i + 1) % n];
                    let ex = b[0] - a[0];
                    let ey = b[1] - a[1];
                    let len2 = ex * ex + ey * ey;
                    let t = if len2 <= 1e-30 {
                        0.0
                    } else {
                        (((u - a[0]) * ex + (v - a[1]) * ey) / len2).clamp(0.0, 1.0)
                    };
                    let dx = u - (a[0] + t * ex);
                    let dy = v - (a[1] + t * ey);
                    min_d2 = min_d2.min(dx * dx + dy * dy);
                    // Even-odd ray crossing along +u.
                    if (a[1] > v) != (b[1] > v) {
                        let x_int = a[0] + (v - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                        if u < x_int {
                            inside = !inside;
                        }
                    }
                }
                let dist = min_d2.sqrt();
                if inside { -dist } else { dist }
            }
        }
    }
}

/// Geometric primitives supported by the CSG painter's stack and Yee-grid mesher.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    /// Axis-aligned cuboid `[min, max]`. All 8 corners and 12 edges snap to Yee grid corners/edges.
    Box {
        min: Vector3<f64>,
        max: Vector3<f64>,
    },
    /// Zero-thickness 2D rectangle lying on a Cartesian plane (`normal` at `coord`).
    /// Tangential `(u, v)` mapping matches `ec_fdtd_3d::PecSheet`.
    Sheet {
        normal: Axis3D,
        coord: f64,
        u_range: (f64, f64),
        v_range: (f64, f64),
    },
    /// Axis-aligned right circular cylinder centered at `center`.
    Cylinder {
        axis: Axis3D,
        center: Vector3<f64>,
        radius: f64,
        height: f64,
    },
    /// Sphere centered at `center`.
    Sphere { center: Vector3<f64>, radius: f64 },
    /// Axis-aligned conical frustum (capped cone) centered at `center`.
    /// `r_bottom` is at `center[axis] - height/2`, `r_top` is at `center[axis] + height/2`.
    Frustum {
        axis: Axis3D,
        center: Vector3<f64>,
        r_bottom: f64,
        r_top: f64,
        height: f64,
    },
    /// 2D profile in `(u, v)` extruded along `axis` across `range = (lo, hi)` (metres).
    /// Tangential `(u, v)` mapping matches [`sheet_tangential_axes`].
    Extruded2d {
        axis: Axis3D,
        range: (f64, f64),
        profile: Profile2d,
    },
    /// Zero-thickness 2D profile lying on a Cartesian plane (`normal` at `coord`).
    /// Rasterised onto the nearest Yee grid plane as PEC sheets (matching [`Shape::Sheet`]).
    Sheet2d {
        normal: Axis3D,
        coord: f64,
        profile: Profile2d,
    },
    /// Rigid-transformed primitive (rotation applied first around origin, then translation).
    Transformed {
        inner: Box<Shape>,
        translation: Vector3<f64>,
        rotation: Quaternion<f64>,
    },
}

impl Shape {
    pub fn cuboid(min: [f64; 3], max: [f64; 3]) -> Self {
        Self::Box {
            min: Vector3::new(min[0], min[1], min[2]),
            max: Vector3::new(max[0], max[1], max[2]),
        }
    }

    pub fn sheet_xy(z: f64, x_range: (f64, f64), y_range: (f64, f64)) -> Self {
        Self::Sheet {
            normal: Axis3D::Z,
            coord: z,
            u_range: x_range,
            v_range: y_range,
        }
    }

    pub fn sheet_xz(y: f64, x_range: (f64, f64), z_range: (f64, f64)) -> Self {
        Self::Sheet {
            normal: Axis3D::Y,
            coord: y,
            u_range: x_range,
            v_range: z_range,
        }
    }

    pub fn sheet_yz(x: f64, y_range: (f64, f64), z_range: (f64, f64)) -> Self {
        Self::Sheet {
            normal: Axis3D::X,
            coord: x,
            u_range: y_range,
            v_range: z_range,
        }
    }

    pub fn cylinder(axis: Axis3D, center: [f64; 3], radius: f64, height: f64) -> Self {
        Self::Cylinder {
            axis,
            center: Vector3::new(center[0], center[1], center[2]),
            radius,
            height,
        }
    }

    pub fn sphere(center: [f64; 3], radius: f64) -> Self {
        Self::Sphere {
            center: Vector3::new(center[0], center[1], center[2]),
            radius,
        }
    }

    pub fn frustum(axis: Axis3D, center: [f64; 3], r_bottom: f64, r_top: f64, height: f64) -> Self {
        Self::Frustum {
            axis,
            center: Vector3::new(center[0], center[1], center[2]),
            r_bottom,
            r_top,
            height,
        }
    }

    pub fn extruded_xy(z_range: (f64, f64), profile: Profile2d) -> Self {
        Self::Extruded2d {
            axis: Axis3D::Z,
            range: z_range,
            profile,
        }
    }

    pub fn sheet2d_xy(z: f64, profile: Profile2d) -> Self {
        Self::Sheet2d {
            normal: Axis3D::Z,
            coord: z,
            profile,
        }
    }

    pub fn transformed(self, translation: [f64; 3], rotation: Quaternion<f64>) -> Self {
        Self::Transformed {
            inner: Box::new(self),
            translation: Vector3::new(translation[0], translation[1], translation[2]),
            rotation: rotation.normalize(),
        }
    }

    pub fn is_sheet(&self) -> bool {
        matches!(self, Self::Sheet { .. } | Self::Sheet2d { .. })
    }

    /// Returns `(normal, coord)` if this shape is a zero-thickness planar sheet (`Sheet` or `Sheet2d`).
    pub fn sheet_plane(&self) -> Option<(Axis3D, f64)> {
        match self {
            Self::Sheet { normal, coord, .. } | Self::Sheet2d { normal, coord, .. } => {
                Some((*normal, *coord))
            }
            _ => None,
        }
    }

    pub fn validate(&self) -> FdtdResult<()> {
        match self {
            Self::Box { min, max } => {
                for axis in Axis3D::ALL {
                    let lo = *min.get_axis(axis);
                    let hi = *max.get_axis(axis);
                    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                        return Err(FdtdError::InvalidScene(format!(
                            "Box requires finite min < max on axis {} (got {lo}..{hi})",
                            axis.label()
                        )));
                    }
                }
                Ok(())
            }
            Self::Sheet {
                coord,
                u_range,
                v_range,
                ..
            } => {
                if !coord.is_finite()
                    || !u_range.0.is_finite()
                    || !u_range.1.is_finite()
                    || !v_range.0.is_finite()
                    || !v_range.1.is_finite()
                    || u_range.0 >= u_range.1
                    || v_range.0 >= v_range.1
                {
                    return Err(FdtdError::InvalidScene(format!(
                        "Sheet requires finite coord and u0 < u1, v0 < v1 (got coord={coord}, u={u_range:?}, v={v_range:?})"
                    )));
                }
                Ok(())
            }
            Self::Cylinder {
                center,
                radius,
                height,
                ..
            } => {
                if !center.x.is_finite()
                    || !center.y.is_finite()
                    || !center.z.is_finite()
                    || !radius.is_finite()
                    || *radius <= 0.0
                    || !height.is_finite()
                    || *height <= 0.0
                {
                    return Err(FdtdError::InvalidScene(format!(
                        "Cylinder requires finite center and positive radius/height (r={radius}, h={height})"
                    )));
                }
                Ok(())
            }
            Self::Sphere { center, radius } => {
                if !center.x.is_finite()
                    || !center.y.is_finite()
                    || !center.z.is_finite()
                    || !radius.is_finite()
                    || *radius <= 0.0
                {
                    return Err(FdtdError::InvalidScene(format!(
                        "Sphere requires finite center and positive radius (r={radius})"
                    )));
                }
                Ok(())
            }
            Self::Frustum {
                center,
                r_bottom,
                r_top,
                height,
                ..
            } => {
                if !center.x.is_finite()
                    || !center.y.is_finite()
                    || !center.z.is_finite()
                    || !r_bottom.is_finite()
                    || !r_top.is_finite()
                    || *r_bottom < 0.0
                    || *r_top < 0.0
                    || (*r_bottom == 0.0 && *r_top == 0.0)
                    || !height.is_finite()
                    || *height <= 0.0
                {
                    return Err(FdtdError::InvalidScene(format!(
                        "Frustum requires finite center, non-negative radii (at least one > 0), and positive height (r_bottom={r_bottom}, r_top={r_top}, h={height})"
                    )));
                }
                Ok(())
            }
            Self::Extruded2d { range, profile, .. } => {
                if !range.0.is_finite() || !range.1.is_finite() || range.0 >= range.1 {
                    return Err(FdtdError::InvalidScene(format!(
                        "Extruded2d requires finite range.0 < range.1 (got {range:?})"
                    )));
                }
                profile.validate()
            }
            Self::Sheet2d { coord, profile, .. } => {
                if !coord.is_finite() {
                    return Err(FdtdError::InvalidScene(format!(
                        "Sheet2d requires finite coord (got {coord})"
                    )));
                }
                profile.validate()
            }
            Self::Transformed {
                inner,
                translation,
                rotation,
            } => {
                if inner.is_sheet() {
                    return Err(FdtdError::InvalidScene(
                        "Transformed Sheet primitives are not supported; use axis-aligned Sheet for zero-thickness Yee PEC sheets".to_owned(),
                    ));
                }
                inner.validate()?;
                if !translation.x.is_finite()
                    || !translation.y.is_finite()
                    || !translation.z.is_finite()
                {
                    return Err(FdtdError::InvalidScene(
                        "Transformed primitive has non-finite translation".to_owned(),
                    ));
                }
                let norm = rotation.magnitude();
                if !norm.is_finite() || norm <= 1e-12 {
                    return Err(FdtdError::InvalidScene(
                        "Transformed primitive has zero or non-finite rotation quaternion"
                            .to_owned(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Tight axis-aligned bounding box in world coordinates.
    pub fn aabb(&self) -> Aabb {
        match self {
            Self::Box { min, max } => Aabb::new(*min, *max),
            Self::Sheet {
                normal,
                coord,
                u_range,
                v_range,
            } => {
                let min = sheet_point_to_3d(*normal, *coord, u_range.0, v_range.0);
                let max = sheet_point_to_3d(*normal, *coord, u_range.1, v_range.1);
                Aabb::new(min, max)
            }
            Self::Cylinder {
                axis,
                center,
                radius,
                height,
            } => {
                let mut half = Vector3::new(*radius, *radius, *radius);
                *half.get_axis_mut(*axis) = *height * 0.5;
                Aabb::new(*center - half, *center + half)
            }
            Self::Sphere { center, radius } => {
                let half = Vector3::new(*radius, *radius, *radius);
                Aabb::new(*center - half, *center + half)
            }
            Self::Frustum {
                axis,
                center,
                r_bottom,
                r_top,
                height,
            } => {
                let r = r_bottom.max(*r_top);
                let mut half = Vector3::new(r, r, r);
                *half.get_axis_mut(*axis) = *height * 0.5;
                Aabb::new(*center - half, *center + half)
            }
            Self::Extruded2d {
                axis,
                range,
                profile,
            } => {
                let (lo, hi) = profile.aabb_2d();
                let min = sheet_point_to_3d(*axis, range.0, lo[0], lo[1]);
                let max = sheet_point_to_3d(*axis, range.1, hi[0], hi[1]);
                Aabb::new(min, max)
            }
            Self::Sheet2d {
                normal,
                coord,
                profile,
            } => {
                let (lo, hi) = profile.aabb_2d();
                let min = sheet_point_to_3d(*normal, *coord, lo[0], lo[1]);
                let max = sheet_point_to_3d(*normal, *coord, hi[0], hi[1]);
                Aabb::new(min, max)
            }
            Self::Transformed {
                inner,
                translation,
                rotation,
            } => {
                let q = rotation.normalize();
                let inner_aabb = inner.aabb();
                let mut min = Vector3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
                let mut max = Vector3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
                for corner in inner_aabb.corners() {
                    let p = q.rotate_vector(corner) + *translation;
                    min.x = min.x.min(p.x);
                    min.y = min.y.min(p.y);
                    min.z = min.z.min(p.z);
                    max.x = max.x.max(p.x);
                    max.y = max.y.max(p.y);
                    max.z = max.z.max(p.z);
                }
                Aabb::new(min, max)
            }
        }
    }

    /// Declared size: volume (m³) for solids, area (m²) for sheets.
    pub fn measure(&self) -> f64 {
        use std::f64::consts::PI;
        match self {
            Self::Box { min, max } => {
                let d = *max - *min;
                d.x * d.y * d.z
            }
            Self::Sheet {
                u_range, v_range, ..
            } => (u_range.1 - u_range.0) * (v_range.1 - v_range.0),
            Self::Cylinder { radius, height, .. } => PI * radius * radius * height,
            Self::Sphere { radius, .. } => 4.0 / 3.0 * PI * radius.powi(3),
            Self::Frustum {
                r_bottom,
                r_top,
                height,
                ..
            } => PI * height / 3.0 * (r_bottom * r_bottom + r_bottom * r_top + r_top * r_top),
            Self::Extruded2d { range, profile, .. } => profile.area() * (range.1 - range.0),
            Self::Sheet2d { profile, .. } => profile.area(),
            Self::Transformed { inner, .. } => inner.measure(),
        }
    }

    /// Exact signed distance to the primitive surface (`<= 0` inside for volumetric shapes).
    pub fn sdf(&self, p: Vector3<f64>) -> f64 {
        match self {
            Self::Box { min, max } => {
                let center = (*min + *max) * 0.5;
                let half = (*max - *min) * 0.5;
                let q = Vector3::new(
                    (p.x - center.x).abs() - half.x,
                    (p.y - center.y).abs() - half.y,
                    (p.z - center.z).abs() - half.z,
                );
                let outside = Vector3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0)).magnitude();
                let inside = q.x.max(q.y.max(q.z)).min(0.0);
                outside + inside
            }
            Self::Sheet {
                normal,
                coord,
                u_range,
                v_range,
            } => {
                let (u_ax, v_ax) = sheet_tangential_axes(*normal);
                let dn = (*p.get_axis(*normal) - *coord).abs();
                let u = *p.get_axis(u_ax);
                let v = *p.get_axis(v_ax);
                let du = (u_range.0 - u).max(0.0).max(u - u_range.1);
                let dv = (v_range.0 - v).max(0.0).max(v - v_range.1);
                (dn * dn + du * du + dv * dv).sqrt()
            }
            Self::Cylinder {
                axis,
                center,
                radius,
                height,
            } => {
                let d = p - *center;
                let (u_ax, v_ax) = sheet_tangential_axes(*axis);
                let r = (*d.get_axis(u_ax)).hypot(*d.get_axis(v_ax));
                let h = (*d.get_axis(*axis)).abs();
                let dr = r - *radius;
                let dh = h - *height * 0.5;
                dr.max(0.0).hypot(dh.max(0.0)) + dr.max(dh).min(0.0)
            }
            Self::Sphere { center, radius } => (p - *center).magnitude() - *radius,
            Self::Frustum {
                axis,
                center,
                r_bottom,
                r_top,
                height,
            } => {
                let d = p - *center;
                let (u_ax, v_ax) = sheet_tangential_axes(*axis);
                let qx = (*d.get_axis(u_ax)).hypot(*d.get_axis(v_ax));
                let qy = *d.get_axis(*axis);
                let h = *height * 0.5;
                let r1 = *r_bottom;
                let r2 = *r_top;
                let k1x = r2;
                let k1y = h;
                let k2x = r2 - r1;
                let k2y = 2.0 * h;
                let cap_r = if qy < 0.0 { r1 } else { r2 };
                let cax = qx - qx.min(cap_r);
                let cay = qy.abs() - h;
                let k2_dot = k2x * k2x + k2y * k2y;
                let t = (((k1x - qx) * k2x + (k1y - qy) * k2y) / k2_dot).clamp(0.0, 1.0);
                let cbx = qx - k1x + k2x * t;
                let cby = qy - k1y + k2y * t;
                let sign = if cbx < 0.0 && cay < 0.0 { -1.0 } else { 1.0 };
                let ca2 = cax * cax + cay * cay;
                let cb2 = cbx * cbx + cby * cby;
                sign * ca2.min(cb2).sqrt()
            }
            Self::Extruded2d {
                axis,
                range,
                profile,
            } => {
                let (u_ax, v_ax) = sheet_tangential_axes(*axis);
                let w = *p.get_axis(*axis);
                let d2 = profile.sdf_2d(*p.get_axis(u_ax), *p.get_axis(v_ax));
                let mid = 0.5 * (range.0 + range.1);
                let half = 0.5 * (range.1 - range.0);
                let dw = (w - mid).abs() - half;
                d2.max(0.0).hypot(dw.max(0.0)) + d2.max(dw).min(0.0)
            }
            Self::Sheet2d {
                normal,
                coord,
                profile,
            } => {
                let (u_ax, v_ax) = sheet_tangential_axes(*normal);
                let dn = (*p.get_axis(*normal) - *coord).abs();
                let d2 = profile.sdf_2d(*p.get_axis(u_ax), *p.get_axis(v_ax)).max(0.0);
                dn.hypot(d2)
            }
            Self::Transformed {
                inner,
                translation,
                rotation,
            } => {
                let inv_q = rotation.normalize().conjugate();
                let p_local = inv_q.rotate_vector(p - *translation);
                inner.sdf(p_local)
            }
        }
    }

    /// Volumetric containment test (`false` for zero-thickness `Sheet`).
    pub fn contains_volume(&self, p: Vector3<f64>) -> bool {
        if self.is_sheet() {
            return false;
        }
        self.sdf(p) <= 0.0
    }

    /// Planar containment test for a zero-thickness `Sheet` on `plane_coord` along `normal`.
    pub fn contains_sheet_point(
        &self,
        normal: Axis3D,
        plane_coord: f64,
        u: f64,
        v: f64,
        tol: f64,
    ) -> bool {
        match self {
            Self::Sheet {
                normal: s_norm,
                coord,
                u_range,
                v_range,
            } => {
                *s_norm == normal
                    && (*coord - plane_coord).abs() <= tol
                    && u >= u_range.0
                    && u <= u_range.1
                    && v >= v_range.0
                    && v <= v_range.1
            }
            Self::Sheet2d {
                normal: s_norm,
                coord,
                profile,
            } => {
                *s_norm == normal
                    && (*coord - plane_coord).abs() <= tol
                    && profile.sdf_2d(u, v) <= 0.0
            }
            _ => false,
        }
    }

    /// Whether the shape is a sheet that holds `(u, v)` on the plane at `coord` along `normal`, or a solid that holds
    /// it by more than `tolerance`. A solid with a face on the plane doesn't.
    pub(crate) fn reaches_sheet(&self, (normal, coord): (Axis3D, f64), [u, v]: [f64; 2], tolerance: f64) -> bool {
        if self.is_sheet() {
            self.contains_sheet_point(normal, coord, u, v, tolerance)
        } else {
            self.sdf(sheet_point_to_3d(normal, coord, u, v)) < -tolerance
        }
    }

    /// Collects exact geometric anchor coordinates along `axis` so that every corner lies on a
    /// Yee grid corner and every Cartesian-aligned edge/plane lies on a Yee grid edge/plane.
    pub fn collect_anchors(&self, axis: Axis3D, out: &mut Vec<f64>) {
        match self {
            Self::Box { min, max } => {
                out.push(*min.get_axis(axis));
                out.push(*max.get_axis(axis));
            }
            Self::Sheet {
                normal,
                coord,
                u_range,
                v_range,
            } => {
                let (u_ax, v_ax) = sheet_tangential_axes(*normal);
                if axis == *normal {
                    out.push(*coord);
                } else if axis == u_ax {
                    out.push(u_range.0);
                    out.push(u_range.1);
                } else if axis == v_ax {
                    out.push(v_range.0);
                    out.push(v_range.1);
                }
            }
            Self::Cylinder { .. }
            | Self::Sphere { .. }
            | Self::Frustum { .. }
            | Self::Extruded2d { .. } => {
                let (lo, hi) = self.aabb().axis_range(axis);
                out.push(lo);
                out.push(hi);
            }
            Self::Sheet2d { normal, coord, .. } => {
                if axis == *normal {
                    out.push(*coord);
                } else {
                    let (lo, hi) = self.aabb().axis_range(axis);
                    out.push(lo);
                    out.push(hi);
                }
            }
            Self::Transformed {
                inner,
                translation,
                rotation,
            } => {
                // For transformed boxes, include all 8 transformed corner coordinates so every
                // corner lies on a Yee grid corner. For other primitives, include the AABB bounds.
                let q = rotation.normalize();
                if let Self::Box { .. } = inner.as_ref() {
                    for corner in inner.aabb().corners() {
                        let p = q.rotate_vector(corner) + *translation;
                        out.push(*p.get_axis(axis));
                    }
                } else {
                    let (lo, hi) = self.aabb().axis_range(axis);
                    out.push(lo);
                    out.push(hi);
                }
            }
        }
    }
}
