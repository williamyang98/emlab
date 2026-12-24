use crate::{Axis2d, ElectrostaticError};

/// Axis-aligned 2D bounding box in physical coordinates (metres).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb2d {
    pub min: [f64; 2],
    pub max: [f64; 2],
}

impl Aabb2d {
    pub const fn new(min: [f64; 2], max: [f64; 2]) -> Self {
        Self { min, max }
    }

    pub fn validate(&self) -> Result<(), ElectrostaticError> {
        for axis in Axis2d::ALL {
            let idx = axis.index();
            let lo = self.min[idx];
            let hi = self.max[idx];
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(ElectrostaticError::InvalidScene(format!(
                    "Aabb2d invalid on axis {} (got {lo}..{hi})",
                    axis.label()
                )));
            }
        }
        Ok(())
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
            ],
        }
    }

    #[inline]
    pub fn axis_range(&self, axis: Axis2d) -> (f64, f64) {
        let idx = axis.index();
        (self.min[idx], self.max[idx])
    }

    #[inline]
    pub fn size(&self) -> [f64; 2] {
        [self.max[0] - self.min[0], self.max[1] - self.min[1]]
    }

    #[inline]
    pub fn center(&self) -> [f64; 2] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
        ]
    }
}

/// 2D geometric primitives supported by [`ContinuousScene2d`](super::ContinuousScene2d) and
/// [`Mesher2d`](crate::Mesher2d).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Shape2d {
    /// Axis-aligned rectangle `[min, max]`.
    Rect { min: [f64; 2], max: [f64; 2] },
    /// Disk / circle centred at `center` with positive `radius`.
    Circle { center: [f64; 2], radius: f64 },
    /// Simple closed polygon defined by ordered vertices (`len >= 3`).
    ///
    /// Covers triangles, etched trapezoidal traces, chamfers, and arbitrary 2D cross-sections.
    Polygon { vertices: Vec<[f64; 2]> },
    /// Zero-thickness line segment between `a` and `b` (for ideal zero-thickness planes/traces).
    Segment { a: [f64; 2], b: [f64; 2] },
}

impl Shape2d {
    /// Axis-aligned rectangle `[min, max]`.
    pub fn rect(min: [f64; 2], max: [f64; 2]) -> Self {
        Self::Rect { min, max }
    }

    /// Disk / circle centred at `center` with `radius`.
    pub fn circle(center: [f64; 2], radius: f64) -> Self {
        Self::Circle { center, radius }
    }

    /// Simple closed polygon from vertices.
    pub fn polygon(vertices: Vec<[f64; 2]>) -> Self {
        Self::Polygon { vertices }
    }

    /// Triangle with vertices `a`, `b`, `c`.
    pub fn triangle(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Self {
        Self::Polygon {
            vertices: vec![a, b, c],
        }
    }

    /// Symmetric horizontal trapezoid (e.g., an etched copper PCB trace) centred at `x_center`,
    /// spanning `y_bottom..y_top` with bottom width `w_bottom` and top width `w_top`.
    pub fn trapezoid(
        x_center: f64,
        y_bottom: f64,
        y_top: f64,
        w_bottom: f64,
        w_top: f64,
    ) -> Self {
        let hb = 0.5 * w_bottom;
        let ht = 0.5 * w_top;
        Self::Polygon {
            vertices: vec![
                [x_center - hb, y_bottom],
                [x_center + hb, y_bottom],
                [x_center + ht, y_top],
                [x_center - ht, y_top],
            ],
        }
    }

    /// Zero-thickness line segment from `a` to `b`.
    pub fn segment(a: [f64; 2], b: [f64; 2]) -> Self {
        Self::Segment { a, b }
    }

    #[inline]
    pub fn is_segment(&self) -> bool {
        matches!(self, Self::Segment { .. })
    }

    pub fn validate(&self) -> Result<(), ElectrostaticError> {
        match self {
            Self::Rect { min, max } => {
                for axis in Axis2d::ALL {
                    let i = axis.index();
                    if !min[i].is_finite() || !max[i].is_finite() || min[i] >= max[i] {
                        return Err(ElectrostaticError::InvalidScene(format!(
                            "Rect requires finite min < max on {} (got {}..{})",
                            axis.label(),
                            min[i],
                            max[i]
                        )));
                    }
                }
                Ok(())
            }
            Self::Circle { center, radius } => {
                if !center[0].is_finite()
                    || !center[1].is_finite()
                    || !radius.is_finite()
                    || *radius <= 0.0
                {
                    return Err(ElectrostaticError::InvalidScene(format!(
                        "Circle requires finite center and radius > 0 (got r={radius})"
                    )));
                }
                Ok(())
            }
            Self::Polygon { vertices } => {
                if vertices.len() < 3 {
                    return Err(ElectrostaticError::InvalidScene(format!(
                        "Polygon requires at least 3 vertices (got {})",
                        vertices.len()
                    )));
                }
                for (k, v) in vertices.iter().enumerate() {
                    if !v[0].is_finite() || !v[1].is_finite() {
                        return Err(ElectrostaticError::InvalidScene(format!(
                            "Polygon vertex {k} is non-finite: {v:?}"
                        )));
                    }
                }
                // Check non-zero signed area (shoelace formula)
                let mut area2 = 0.0;
                for k in 0..vertices.len() {
                    let p0 = vertices[k];
                    let p1 = vertices[(k + 1) % vertices.len()];
                    area2 += p0[0] * p1[1] - p1[0] * p0[1];
                }
                if area2.abs() <= 1e-24 {
                    return Err(ElectrostaticError::InvalidScene(
                        "Polygon has zero area".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::Segment { a, b } => {
                if !a[0].is_finite()
                    || !a[1].is_finite()
                    || !b[0].is_finite()
                    || !b[1].is_finite()
                {
                    return Err(ElectrostaticError::InvalidScene(
                        "Segment endpoints must be finite".to_owned(),
                    ));
                }
                if (b[0] - a[0]).hypot(b[1] - a[1]) <= 0.0 {
                    return Err(ElectrostaticError::InvalidScene(
                        "Segment must have non-zero length".to_owned(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Tight axis-aligned bounding box in world coordinates.
    pub fn aabb(&self) -> Aabb2d {
        match self {
            Self::Rect { min, max } => Aabb2d::new(*min, *max),
            Self::Circle { center, radius } => Aabb2d::new(
                [center[0] - radius, center[1] - radius],
                [center[0] + radius, center[1] + radius],
            ),
            Self::Polygon { vertices } => {
                let mut min = [f64::INFINITY, f64::INFINITY];
                let mut max = [f64::NEG_INFINITY, f64::NEG_INFINITY];
                for v in vertices {
                    min[0] = min[0].min(v[0]);
                    min[1] = min[1].min(v[1]);
                    max[0] = max[0].max(v[0]);
                    max[1] = max[1].max(v[1]);
                }
                Aabb2d::new(min, max)
            }
            Self::Segment { a, b } => Aabb2d::new(
                [a[0].min(b[0]), a[1].min(b[1])],
                [a[0].max(b[0]), a[1].max(b[1])],
            ),
        }
    }

    /// Exact signed distance to the shape boundary (`<= 0` inside for area shapes; unsigned
    /// distance `>= 0` for zero-thickness [`Shape2d::Segment`]).
    pub fn sdf(&self, p: [f64; 2]) -> f64 {
        match self {
            Self::Rect { min, max } => {
                let cx = 0.5 * (min[0] + max[0]);
                let cy = 0.5 * (min[1] + max[1]);
                let hx = 0.5 * (max[0] - min[0]);
                let hy = 0.5 * (max[1] - min[1]);
                let qx = (p[0] - cx).abs() - hx;
                let qy = (p[1] - cy).abs() - hy;
                qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0)
            }
            Self::Circle { center, radius } => {
                (p[0] - center[0]).hypot(p[1] - center[1]) - *radius
            }
            Self::Polygon { vertices } => polygon_sdf(vertices, p),
            Self::Segment { a, b } => point_segment_distance(p, *a, *b),
        }
    }

    /// Area containment test (`false` for zero-thickness [`Shape2d::Segment`]).
    pub fn contains_area(&self, p: [f64; 2], tol: f64) -> bool {
        if self.is_segment() {
            return false;
        }
        self.sdf(p) <= tol
    }

    /// Segment hit test (true if `self` is a `Segment` and `p` is within `tol`).
    pub fn contains_segment(&self, p: [f64; 2], tol: f64) -> bool {
        match self {
            Self::Segment { a, b } => point_segment_distance(p, *a, *b) <= tol,
            _ => false,
        }
    }

    /// Collects geometric anchor coordinates along `axis` so corners/edges land on grid lines.
    pub fn collect_anchors(&self, axis: Axis2d, out: &mut Vec<f64>) {
        let idx = axis.index();
        match self {
            Self::Rect { min, max } => {
                out.push(min[idx]);
                out.push(max[idx]);
            }
            Self::Circle { center, radius } => {
                out.push(center[idx] - radius);
                out.push(center[idx] + radius);
            }
            Self::Polygon { vertices } => {
                for v in vertices {
                    out.push(v[idx]);
                }
            }
            Self::Segment { a, b } => {
                out.push(a[idx]);
                out.push(b[idx]);
            }
        }
    }

    /// Collects the corners of the shape, or the ends of a [`Shape2d::Segment`].
    pub fn collect_corners(&self, out: &mut Vec<[f64; 2]>) {
        match self {
            Self::Rect { min, max } => {
                out.extend([*min, [max[0], min[1]], *max, [min[0], max[1]]]);
            }
            Self::Circle { .. } => {}
            Self::Polygon { vertices } => out.extend(vertices),
            Self::Segment { a, b } => out.extend([*a, *b]),
        }
    }
}

fn point_segment_distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let pax = p[0] - a[0];
    let pay = p[1] - a[1];
    let bax = b[0] - a[0];
    let bay = b[1] - a[1];
    let denom = bax * bax + bay * bay;
    let h = if denom > 0.0 {
        ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (pax - bax * h).hypot(pay - bay * h)
}

/// Exact signed distance to a simple closed polygon (Inigo Quilez formulation).
fn polygon_sdf(verts: &[[f64; 2]], p: [f64; 2]) -> f64 {
    let n = verts.len();
    let mut d2 = f64::INFINITY;
    let mut inside = false;

    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];

        let dist = point_segment_distance(p, a, b);
        d2 = d2.min(dist * dist);

        // Ray-casting parity check along +x
        let cond_y = (a[1] > p[1]) != (b[1] > p[1]);
        if cond_y {
            let x_intersect = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x_intersect {
                inside = !inside;
            }
        }
    }

    let d = d2.sqrt();
    if inside { -d } else { d }
}
