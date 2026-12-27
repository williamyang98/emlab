//! Which shapes cut cells, and where: see [`super::cut`].

use cgmath::{InnerSpace, Rotation, Vector3};
use gpu_common::primitives::{Axis3D, HasAxis3D};

use super::{Mesher, grid::MeshGrid};
use crate::scene::{Profile2d, Shape, sheet_tangential_axes};

type Point = [f64; 2];

/// A side that leans less than this from one end to the other follows its axis (m).
const FLAT_M: f64 = 1.0e-9;

/// A shape whose surface may go through cells.
pub(super) struct Cutting {
    /// The shape, with the flat sides that are close to a grid line on it.
    pub shape: Shape,
    /// The axis that it doesn't change along. Cells are either in or out along it, as with boxes.
    pub straight: Option<Axis3D>,
    /// What the outline across `straight` is made of, without what is on grid lines. `None` to ask the distance to the
    /// shape instead.
    pub sides: Option<Vec<Side>>,
    rows: Option<Rows>,
}

/// A piece of an outline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Side {
    Line { a: Point, b: Point },
    /// The part of a circle towards both `towards`, or all of it where they are 0.
    Arc { centre: Point, radius: f64, towards: [Point; 2] },
}

impl Side {
    /// The lowest and the highest corner of the box around it.
    pub fn bounds(&self) -> [Point; 2] {
        match *self {
            Self::Line { a, b } => [[a[0].min(b[0]), a[1].min(b[1])], [a[0].max(b[0]), a[1].max(b[1])]],
            Self::Arc { centre, radius, .. } => [-radius, radius].map(|r| centre.map(|c| c + r)),
        }
    }

    /// Whether some of it is closer to `p` than `reach`. An arc may be a bit further.
    pub fn is_near(&self, p: Point, reach: f64) -> bool {
        match *self {
            Self::Line { a, b } => {
                let (along, from) = (minus(b, a), minus(p, a));
                let t = (dot(from, along) / dot(along, along)).clamp(0.0, 1.0);
                (from[0] - t * along[0]).hypot(from[1] - t * along[1]) <= reach
            }
            Self::Arc { centre, radius, towards } => {
                let from = minus(p, centre);
                (from[0].hypot(from[1]) - radius).abs() <= reach && towards.iter().all(|&t| dot(from, t) >= -reach)
            }
        }
    }
}

fn minus(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// The sides of a polygon, sorted by where they are along v. A pour can have thousands.
struct Rows {
    start: f64,
    per_m: f64,
    rows: Vec<Vec<[Point; 2]>>,
}

impl Rows {
    fn new(vertices: &[Point]) -> Self {
        let (lo, hi) =
            vertices.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p[1]), hi.max(p[1])));
        let count = vertices.len().clamp(1, 1024);
        let mut out = Self { start: lo, per_m: count as f64 / (hi - lo).max(FLAT_M), rows: vec![Vec::new(); count] };
        for (&a, &b) in vertices.iter().zip(vertices.iter().cycle().skip(1)) {
            let [first, last] = [a[1].min(b[1]), a[1].max(b[1])].map(|v| out.row(v));
            for row in &mut out.rows[first..=last] {
                row.push([a, b]);
            }
        }
        out
    }

    fn row(&self, v: f64) -> usize {
        (((v - self.start) * self.per_m).max(0.0) as usize).min(self.rows.len() - 1)
    }

    /// Whether the polygon holds `p`: an odd number of its sides is to one side of it.
    fn holds(&self, [u, v]: Point) -> bool {
        let crossed = self.rows[self.row(v)].iter().filter(|[a, b]| {
            (a[1] > v) != (b[1] > v) && u < a[0] + (v - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        });
        crossed.count() % 2 == 1
    }
}

/// Moves what is close to a grid line onto it.
struct Lines<'a> {
    grid: &'a MeshGrid,
    axes: [Axis3D; 2],
    /// Along each of the axes.
    tolerances: [f64; 2],
}

impl Lines<'_> {
    fn snap(&self, along: usize, at: f64) -> f64 {
        let (_, error) = self.grid.nearest_line(self.axes[along], at);
        if error.abs() <= self.tolerances[along] { at + error } else { at }
    }

    /// Whether `at` is on a line, where cells end anyway.
    fn is_on(&self, along: usize, at: f64) -> bool {
        self.grid.nearest_line(self.axes[along], at).1.abs() <= 1.0e-3 * FLAT_M
    }

    /// The lines of `corners`, one after the other, that don't follow the grid.
    fn sides(&self, corners: &[Point]) -> Vec<Side> {
        let ends = corners.iter().zip(corners.iter().cycle().skip(1));
        let lines = ends.map(|(&a, &b)| Side::Line { a, b });
        lines.filter(|side| !self.follows_grid(side)).collect()
    }

    fn follows_grid(&self, side: &Side) -> bool {
        let Side::Line { a, b } = *side else { return false };
        a == b || (0..2).any(|i| a[i] == b[i] && self.is_on(i, a[i]))
    }

    /// `profile` with its flat sides moved, and its outline.
    fn fit(&self, profile: &Profile2d) -> (Profile2d, Vec<Side>) {
        match profile {
            Profile2d::Polygon { vertices } => {
                let mut moved = vertices.clone();
                for (n, a) in vertices.iter().enumerate() {
                    let next = (n + 1) % vertices.len();
                    let b = vertices[next];
                    for i in 0..2 {
                        if (a[i] - b[i]).abs() <= FLAT_M && (a[1 - i] - b[1 - i]).abs() > FLAT_M {
                            let at = self.snap(i, a[i]);
                            (moved[n][i], moved[next][i]) = (at, at);
                        }
                    }
                }
                let sides = self.sides(&moved);
                (Profile2d::Polygon { vertices: moved }, sides)
            }
            &Profile2d::Capsule { a, b, radius } => {
                let along = minus(b, a);
                let length = along[0].hypot(along[1]);
                if length <= FLAT_M {
                    let all = Side::Arc { centre: a, radius, towards: [[0.0; 2]; 2] };
                    return (profile.clone(), vec![all]);
                }
                let (mut a, mut b, mut radius) = (a, b, radius);
                if let Some(across) = (0..2).find(|&i| along[i].abs() <= FLAT_M) {
                    let [lo, hi] = [-radius, radius].map(|r| self.snap(across, a[across] + r));
                    (a[across], b[across], radius) = (0.5 * (lo + hi), 0.5 * (lo + hi), 0.5 * (hi - lo));
                }
                let ahead = along.map(|d| d / length);
                let aside = [-radius * ahead[1], radius * ahead[0]];
                let mut sides = Vec::with_capacity(4);
                for sign in [-1.0, 1.0] {
                    let mut line = [a, b].map(|p| [p[0] + sign * aside[0], p[1] + sign * aside[1]]);
                    for i in (0..2).filter(|&i| a[i] == b[i]) {
                        // The rounding may have moved it off its line
                        let at = self.grid_line_at(i, line[0][i]);
                        (line[0][i], line[1][i]) = (at, at);
                    }
                    let [a, b] = line;
                    sides.push(Side::Line { a, b });
                }
                sides.retain(|side| !self.follows_grid(side));
                sides.push(Side::Arc { centre: a, radius, towards: [ahead.map(|d| -d), [0.0; 2]] });
                sides.push(Side::Arc { centre: b, radius, towards: [ahead, [0.0; 2]] });
                (Profile2d::Capsule { a, b, radius }, sides)
            }
            &Profile2d::RoundedRect { center, half_u, half_v, corner_radius } => {
                let half = [half_u, half_v];
                let corner_radius = corner_radius.min(half_u).min(half_v);
                let [mut lo, mut hi] = [-1.0, 1.0].map(|s| [center[0] + s * half_u, center[1] + s * half_v]);
                for i in 0..2 {
                    // Without a flat part, the side is only where a circle ends
                    if half[1 - i] - corner_radius > FLAT_M {
                        (lo[i], hi[i]) = (self.snap(i, lo[i]), self.snap(i, hi[i]));
                    }
                }
                let half = [0, 1].map(|i| 0.5 * (hi[i] - lo[i]));
                let radius = corner_radius.min(half[0]).min(half[1]);
                let profile = Profile2d::RoundedRect {
                    center: [0, 1].map(|i| 0.5 * (hi[i] + lo[i])),
                    half_u: half[0],
                    half_v: half[1],
                    corner_radius: radius,
                };
                let mut sides = Vec::with_capacity(8);
                for i in 0..2 {
                    let j = 1 - i;
                    for at in [lo[i], hi[i]] {
                        let end = |along: f64| if i == 0 { [at, along] } else { [along, at] };
                        sides.push(Side::Line { a: end(lo[j] + radius), b: end(hi[j] - radius) });
                    }
                }
                sides.retain(|side| !self.follows_grid(side));
                if radius > FLAT_M {
                    for (u, right) in [(lo[0] + radius, -1.0), (hi[0] - radius, 1.0)] {
                        for (v, up) in [(lo[1] + radius, -1.0), (hi[1] - radius, 1.0)] {
                            sides.push(Side::Arc { centre: [u, v], radius, towards: [[right, 0.0], [0.0, up]] });
                        }
                    }
                }
                (profile, sides)
            }
        }
    }

    fn grid_line_at(&self, along: usize, at: f64) -> f64 {
        let (_, error) = self.grid.nearest_line(self.axes[along], at);
        if error.abs() <= 1.0e-3 * FLAT_M { at + error } else { at }
    }
}

impl Cutting {
    /// `None` for a shape that ends on grid lines, or is next to them on purpose: boxes, sheets, and what else has no
    /// side that leaves the grid.
    pub fn new(shape: &Shape, grid: &MeshGrid, mesher: &Mesher) -> Option<Self> {
        let by_distance = |straight| Some(Self { shape: shape.clone(), straight, sides: None, rows: None });
        let of_profile = |axis: Axis3D, profile: &Profile2d, shape: &dyn Fn(Profile2d) -> Shape| {
            let (u, v) = sheet_tangential_axes(axis);
            let lines = Lines { grid, axes: [u, v], tolerances: [mesher.snap_on(u), mesher.snap_on(v)] };
            let (profile, sides) = lines.fit(profile);
            let rows = match &profile {
                Profile2d::Polygon { vertices } => Some(Rows::new(vertices)),
                _ => None,
            };
            let cutting = Self { shape: shape(profile), straight: Some(axis), rows, sides: Some(sides) };
            cutting.sides.as_ref().is_some_and(|sides| !sides.is_empty()).then_some(cutting)
        };
        match shape {
            Shape::Box { .. } | Shape::Sheet { .. } => None,
            Shape::Cylinder { axis, .. } => by_distance(Some(*axis)),
            Shape::Sphere { .. } | Shape::Frustum { .. } => by_distance(None),
            &Shape::Extruded2d { axis, range, ref profile } => {
                of_profile(axis, profile, &|profile| Shape::Extruded2d { axis, range, profile })
            }
            &Shape::Sheet2d { normal, coord, ref profile } => {
                of_profile(normal, profile, &|profile| Shape::Sheet2d { normal, coord, profile })
            }
            Shape::Transformed { inner, .. } if inner.is_sheet() => None,
            Shape::Transformed { inner, translation, rotation } => {
                let turn = rotation.normalize();
                // The axis that it is turned around, if that is one of the grid's
                let about = |a: Axis3D| Axis3D::ALL.iter().all(|&b| a == b || turn.v.get_axis(b).abs() < 1.0e-9);
                let axis = Axis3D::ALL.into_iter().find(|&a| about(a));
                let Some(axis) = axis else { return by_distance(None) };
                let (u, v) = sheet_tangential_axes(axis);
                let place = |p: Vector3<f64>| turn.rotate_vector(p) + *translation;
                if let Shape::Box { min, max } = inner.as_ref() {
                    // Of its lower side
                    let corners = [(min, min), (max, min), (max, max), (min, max)].map(|(of_u, of_v)| {
                        let mut corner = *min;
                        *corner.get_axis_mut(u) = *of_u.get_axis(u);
                        *corner.get_axis_mut(v) = *of_v.get_axis(v);
                        let p = place(corner);
                        [*p.get_axis(u), *p.get_axis(v)]
                    });
                    let range = [min, max].map(|end| *place(*end).get_axis(axis));
                    let profile = Profile2d::Polygon { vertices: corners.to_vec() };
                    let range = (range[0], range[1]);
                    return of_profile(axis, &profile, &|profile| Shape::Extruded2d { axis, range, profile });
                }
                let same_axis = match inner.as_ref() {
                    Shape::Cylinder { axis: a, .. } | Shape::Extruded2d { axis: a, .. } => *a == axis,
                    _ => false,
                };
                by_distance(same_axis.then_some(axis))
            }
        }
    }

    /// Whether it holds a point with the place `exact`, in a cell with the middle `middle`.
    pub fn holds(&self, exact: Vector3<f64>, middle: Vector3<f64>) -> bool {
        let p = self.place(exact, middle);
        match (&self.rows, &self.shape) {
            (Some(rows), Shape::Extruded2d { axis, range, .. }) => {
                let (u, v) = sheet_tangential_axes(*axis);
                let w = *p.get_axis(*axis);
                (range.0..=range.1).contains(&w) && rows.holds([*p.get_axis(u), *p.get_axis(v)])
            }
            _ => self.shape.contains_volume(p),
        }
    }

    /// Whether it adds or cuts away the sheet at `coord` along `normal`. A solid has to go through the sheet for that,
    /// by more than `tolerance`.
    pub fn reaches_sheet(
        &self,
        (normal, coord): (Axis3D, f64),
        exact: Vector3<f64>,
        middle: Vector3<f64>,
        tolerance: f64,
    ) -> bool {
        let p = self.place(exact, middle);
        let (u, v) = sheet_tangential_axes(normal);
        let at = [*p.get_axis(u), *p.get_axis(v)];
        match (&self.rows, &self.shape) {
            (Some(rows), Shape::Extruded2d { axis, range, .. }) if *axis == normal => {
                coord > range.0 + tolerance && coord < range.1 - tolerance && rows.holds(at)
            }
            (Some(rows), Shape::Sheet2d { normal: n, coord: c, .. }) => {
                *n == normal && (c - coord).abs() <= tolerance && rows.holds(at)
            }
            _ => self.shape.reaches_sheet((normal, coord), at, tolerance),
        }
    }

    fn place(&self, exact: Vector3<f64>, middle: Vector3<f64>) -> Vector3<f64> {
        let mut p = exact;
        if let Some(axis) = self.straight {
            *p.get_axis_mut(axis) = *middle.get_axis(axis);
        }
        p
    }

    /// Whether its surface may go through a cell with the middle `p` and half the size `half`, for one without
    /// [`Self::sides`].
    pub fn is_near(&self, p: Vector3<f64>, half: Vector3<f64>) -> bool {
        let Some(axis) = self.straight else {
            return self.shape.sdf(p).abs() <= (half.x * half.x + half.y * half.y + half.z * half.z).sqrt();
        };
        let (u, v) = axis.curl_axes();
        // Halfway along it, where its ends are far
        let mut p = p;
        let bounds = self.shape.aabb();
        *p.get_axis_mut(axis) = *bounds.center().get_axis(axis);
        if let Shape::Cylinder { center, radius, .. } = &self.shape {
            let from_axis = (p.get_axis(u) - center.get_axis(u)).hypot(p.get_axis(v) - center.get_axis(v));
            return (from_axis - radius).abs() <= half.get_axis(u).hypot(*half.get_axis(v));
        }
        self.shape.sdf(p).abs() <= half.get_axis(u).hypot(*half.get_axis(v))
    }
}
