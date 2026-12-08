//! Physical position → grid index mapping.
//!
//! [`GridMap`] is the one place that turns metres into node, cell, edge, and face indices on a
//! [`GradedGrid3D`], so solver adapters and scenario code never hand-roll `+ 1` offsets.
//!
//! # Index conventions
//!
//! A grid of `size` cells has `size + 1` nodes (grid lines) per axis. A region of the grid is a
//! [`NodeBox`]: an inclusive box of node indices `lo..=hi`. From it:
//!
//! | Element | Along its own axis | Across the other axes |
//! |---|---|---|
//! | cells | `lo..hi` | `lo..hi` |
//! | nodes | `lo..=hi` | `lo..=hi` |
//! | edges directed along `d` | cells `lo..hi` | nodes `lo..=hi` |
//! | faces normal to `n` | nodes `lo..=hi` | cells `lo..hi` |
//!
//! So a `Z`-directed source spanning a trace `W` cells wide and a substrate `H` cells tall covers
//! `W + 1` edges across `y` and `H` edges along `z`. These shapes match the Yee edge and face
//! arrays (`Axis3D::edge_shape` / `Axis3D::face_shape`).

use std::ops::Range;

use cgmath::Vector3;
use gpu_common::primitives::{Axis3D, HasAxis3D};

use crate::{
    error::{GeomError, GeomResult},
    feature::{FarFieldSurface, Feature, Locus, Observe},
    id::{EntityId, OpHandle},
    mesher::{AnchorSource, FaceSpec, GradedGrid3D, GridAnchor},
    primitive::Aabb,
    scene::GeometryScene,
};

/// How a single coordinate is rounded to a grid line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    /// The coordinate must lie on a grid line (within the map's tolerance).
    Exact,
    /// The closest grid line.
    Nearest,
    /// The last grid line at or below the coordinate.
    Down,
    /// The first grid line at or above the coordinate.
    Up,
}

/// How both ends of a physical box are snapped to grid lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Snap {
    /// Every face must lie on a grid line. Op faces always do, since the mesher anchors them.
    Exact,
    /// Each face moves to its closest grid line. The box may collapse to a plane.
    Nearest,
    /// The largest node box inside the physical box. Fails if no cell fits on an axis where the
    /// physical box has thickness.
    Inward,
    /// The smallest node box containing the physical box.
    Outward,
}

impl Snap {
    const fn rounding(self) -> (Round, Round) {
        match self {
            Self::Exact => (Round::Exact, Round::Exact),
            Self::Nearest => (Round::Nearest, Round::Nearest),
            Self::Inward => (Round::Up, Round::Down),
            Self::Outward => (Round::Down, Round::Up),
        }
    }
}

/// Which face of a box along one axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    Neg,
    Pos,
}

/// A contiguous block of array elements: `offset..offset + size` per axis. This is the shape
/// solvers take for edge/face/cell ranges (e.g. a lumped element's `offset` and `size`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndexBlock {
    pub offset: Vector3<usize>,
    pub size: Vector3<usize>,
}

impl IndexBlock {
    /// `true` if the block has no elements on some axis.
    pub fn is_empty(&self) -> bool {
        self.size.x == 0 || self.size.y == 0 || self.size.z == 0
    }

    /// One past the last index on each axis.
    pub fn end(&self) -> Vector3<usize> {
        self.offset + self.size
    }

    /// The half-open index range on `axis`.
    pub fn range(&self, axis: Axis3D) -> Range<usize> {
        let o = *self.offset.get_axis(axis);
        o..o + *self.size.get_axis(axis)
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.size.x * self.size.y * self.size.z
    }
}

/// An inclusive box of grid node indices, `lo..=hi` on each axis (`lo <= hi`). It may be flat
/// (`lo == hi`) on any axis, e.g. a sheet or a line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeBox {
    pub lo: Vector3<usize>,
    pub hi: Vector3<usize>,
}

impl NodeBox {
    /// The box spanned by two corner nodes, in any order.
    pub fn new(a: Vector3<usize>, b: Vector3<usize>) -> Self {
        Self {
            lo: Vector3::new(a.x.min(b.x), a.y.min(b.y), a.z.min(b.z)),
            hi: Vector3::new(a.x.max(b.x), a.y.max(b.y), a.z.max(b.z)),
        }
    }

    /// A single node.
    pub fn point(node: Vector3<usize>) -> Self {
        Self { lo: node, hi: node }
    }

    /// Number of cells spanned on `axis` (`hi - lo`).
    pub fn extent(&self, axis: Axis3D) -> usize {
        self.hi.get_axis(axis) - self.lo.get_axis(axis)
    }

    /// `true` if the box has zero thickness on `axis`.
    pub fn is_flat(&self, axis: Axis3D) -> bool {
        self.extent(axis) == 0
    }

    /// Cell indices spanned on `axis` (`lo..hi`).
    pub fn cell_range(&self, axis: Axis3D) -> Range<usize> {
        *self.lo.get_axis(axis)..*self.hi.get_axis(axis)
    }

    /// Node indices spanned on `axis` (`lo..=hi`, as a half-open range).
    pub fn node_range(&self, axis: Axis3D) -> Range<usize> {
        *self.lo.get_axis(axis)..*self.hi.get_axis(axis) + 1
    }

    /// The cells inside the box. Empty on any flat axis.
    pub fn cells(&self) -> IndexBlock {
        IndexBlock {
            offset: self.lo,
            size: self.hi - self.lo,
        }
    }

    /// The nodes in the box.
    pub fn nodes(&self) -> IndexBlock {
        IndexBlock {
            offset: self.lo,
            size: self.hi - self.lo + Vector3::new(1, 1, 1),
        }
    }

    /// The edges directed along `direction`: cells along `direction`, nodes across it. Empty if
    /// the box is flat along `direction`.
    pub fn edges(&self, direction: Axis3D) -> IndexBlock {
        let mut size = self.hi - self.lo + Vector3::new(1, 1, 1);
        *size.get_axis_mut(direction) -= 1;
        IndexBlock {
            offset: self.lo,
            size,
        }
    }

    /// The faces normal to `normal`: nodes along `normal`, cells across it. Empty if the box is
    /// flat across `normal`.
    pub fn faces(&self, normal: Axis3D) -> IndexBlock {
        let mut size = self.hi - self.lo;
        *size.get_axis_mut(normal) += 1;
        IndexBlock {
            offset: self.lo,
            size,
        }
    }

    /// The flat box on the `side` face of this box, normal to `axis`.
    pub fn face(&self, axis: Axis3D, side: Side) -> Self {
        let mut out = *self;
        match side {
            Side::Neg => *out.hi.get_axis_mut(axis) = *self.lo.get_axis(axis),
            Side::Pos => *out.lo.get_axis_mut(axis) = *self.hi.get_axis(axis),
        }
        out
    }

    /// `true` if `other` lies entirely inside this box.
    pub fn contains(&self, other: &Self) -> bool {
        Axis3D::ALL.into_iter().all(|a| {
            other.lo.get_axis(a) >= self.lo.get_axis(a)
                && other.hi.get_axis(a) <= self.hi.get_axis(a)
        })
    }
}

/// Maps physical coordinates on a [`GradedGrid3D`] to node, cell, edge, and face indices.
///
/// Coordinates within `tolerance` of a grid line count as lying on it.
#[derive(Clone, Copy, Debug)]
pub struct GridMap<'g> {
    grid: &'g GradedGrid3D,
    tolerance: f64,
}

impl<'g> GridMap<'g> {
    /// A map with the default tolerance: `1e-6` of the smallest cell width.
    pub fn new(grid: &'g GradedGrid3D) -> Self {
        let min_cell = Axis3D::ALL
            .into_iter()
            .flat_map(|a| grid.spacing.get_axis(a).iter().copied())
            .fold(f64::INFINITY, f64::min);
        Self {
            grid,
            tolerance: 1e-6 * min_cell,
        }
    }

    /// Overrides the on-line tolerance (metres).
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance.max(0.0);
        self
    }

    pub fn grid(&self) -> &'g GradedGrid3D {
        self.grid
    }

    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// Coordinate of node `node` on `axis`.
    pub fn coord(&self, axis: Axis3D, node: usize) -> f64 {
        self.grid.lines.get_axis(axis)[node]
    }

    /// Physical position of a node.
    pub fn position(&self, node: Vector3<usize>) -> Vector3<f64> {
        Vector3::new(
            self.coord(Axis3D::X, node.x),
            self.coord(Axis3D::Y, node.y),
            self.coord(Axis3D::Z, node.z),
        )
    }

    /// Physical extent of a node box.
    pub fn aabb(&self, b: &NodeBox) -> Aabb {
        Aabb::new(self.position(b.lo), self.position(b.hi))
    }

    /// The whole grid as a node box (boundary cells included).
    pub fn all(&self) -> NodeBox {
        NodeBox {
            lo: Vector3::new(0, 0, 0),
            hi: self.grid.size,
        }
    }

    /// The grid without its extruded boundary cells (e.g. the PML).
    pub fn interior(&self) -> NodeBox {
        let bc = &self.grid.boundary_cells;
        NodeBox {
            lo: bc.neg,
            hi: self.grid.size - bc.pos,
        }
    }

    /// Rounds `coord` on `axis` to a node index.
    pub fn node(&self, axis: Axis3D, coord: f64, round: Round) -> GeomResult<usize> {
        let lines = self.grid.lines.get_axis(axis);
        let tol = self.tolerance;
        let (first, last) = (lines[0], lines[lines.len() - 1]);
        if !coord.is_finite() || coord < first - tol || coord > last + tol {
            return Err(GeomError::Index(format!(
                "{} = {coord} lies outside the grid [{first}, {last}]",
                axis.label()
            )));
        }
        // First line strictly above `coord + tol`; everything before it is "at or below".
        let above = lines.partition_point(|&v| v <= coord + tol);
        let down = above.saturating_sub(1);
        // First line at or above `coord - tol`.
        let up = lines
            .partition_point(|&v| v < coord - tol)
            .min(lines.len() - 1);
        Ok(match round {
            Round::Down => down,
            Round::Up => up,
            Round::Nearest => {
                if (lines[up] - coord).abs() < (coord - lines[down]).abs() {
                    up
                } else {
                    down
                }
            }
            Round::Exact => {
                if (lines[down] - coord).abs() <= tol {
                    down
                } else if (lines[up] - coord).abs() <= tol {
                    up
                } else {
                    return Err(GeomError::Index(format!(
                        "{} = {coord} is not on a grid line (nearest lines {} and {}); use a \
                         rounding snap or add an anchor there",
                        axis.label(),
                        lines[down],
                        lines[up]
                    )));
                }
            }
        })
    }

    /// Rounds a physical point to a node.
    pub fn node_at(&self, point: Vector3<f64>, round: Round) -> GeomResult<Vector3<usize>> {
        Ok(Vector3::new(
            self.node(Axis3D::X, point.x, round)?,
            self.node(Axis3D::Y, point.y, round)?,
            self.node(Axis3D::Z, point.z, round)?,
        ))
    }

    /// The cell containing `point`. A point on a grid line belongs to the cell above it, except
    /// on the last line, which belongs to the last cell.
    pub fn cell_at(&self, point: Vector3<f64>) -> GeomResult<Vector3<usize>> {
        let mut out = Vector3::new(0, 0, 0);
        for axis in Axis3D::ALL {
            let n = self.node(axis, *point.get_axis(axis), Round::Down)?;
            *out.get_axis_mut(axis) = n.min(self.grid.size.get_axis(axis) - 1);
        }
        Ok(out)
    }

    /// Snaps a physical box to a node box.
    pub fn node_box(&self, aabb: Aabb, snap: Snap) -> GeomResult<NodeBox> {
        let (r_lo, r_hi) = snap.rounding();
        let mut lo = Vector3::new(0, 0, 0);
        let mut hi = Vector3::new(0, 0, 0);
        for axis in Axis3D::ALL {
            let (a, b) = aabb.axis_range(axis);
            let (a, b) = (a.min(b), a.max(b));
            let (round_lo, round_hi) = if b - a <= self.tolerance {
                // A flat physical box stays flat: both ends round to the same line.
                let r = if snap == Snap::Exact {
                    Round::Exact
                } else {
                    Round::Nearest
                };
                (r, r)
            } else {
                (r_lo, r_hi)
            };
            let l = self.node(axis, a, round_lo)?;
            let h = self.node(axis, b, round_hi)?;
            if h < l {
                return Err(GeomError::Index(format!(
                    "{}: [{a}, {b}] contains no whole cell, so an inward snap is empty",
                    axis.label()
                )));
            }
            *lo.get_axis_mut(axis) = l;
            *hi.get_axis_mut(axis) = h;
        }
        Ok(NodeBox { lo, hi })
    }

    /// The node box of an op's primitive bounding box. For axis-aligned primitives this is the
    /// primitive itself; rotated or curved primitives give their AABB.
    pub fn op_box(&self, scene: &GeometryScene, op: OpHandle, snap: Snap) -> GeomResult<NodeBox> {
        let Some(csg) = scene.op(op) else {
            return Err(GeomError::Index(format!(
                "{} is not in this scene",
                scene.describe(op)
            )));
        };
        self.node_box(csg.primitive().aabb(), snap)
            .map_err(|e| match e {
                GeomError::Index(msg) => GeomError::Index(format!("{}: {msg}", scene.describe(op))),
                other => other,
            })
    }

    /// One face of an op's node box, e.g. `(Axis3D::Z, Side::Pos)` for the top face.
    pub fn op_face(
        &self,
        scene: &GeometryScene,
        op: OpHandle,
        axis: Axis3D,
        side: Side,
        snap: Snap,
    ) -> GeomResult<NodeBox> {
        Ok(self.op_box(scene, op, snap)?.face(axis, side))
    }

    /// Snaps a [`Locus`] in `scene` to a node box.
    pub fn locus_box(
        &self,
        scene: &GeometryScene,
        locus: &Locus,
        snap: Snap,
    ) -> GeomResult<NodeBox> {
        self.node_box(locus.resolve(scene)?, snap)
    }

    /// The node box a feature occupies, checked for the shape the feature needs once snapped:
    /// two-terminal features and voltage paths need at least one edge along their direction,
    /// current surfaces stay flat on their normal, and far-field boxes stay closed. An inset
    /// far-field surface is [`interior`](Self::interior) shrunk by its cell count.
    pub fn feature_box(
        &self,
        scene: &GeometryScene,
        feature: impl Into<EntityId>,
        snap: Snap,
    ) -> GeomResult<NodeBox> {
        let id = feature.into();
        let who = || scene.describe(id);
        let Some(f) = scene.feature(id) else {
            return Err(GeomError::Index(format!(
                "{} is not a feature in this scene",
                who()
            )));
        };
        let fail = |msg: String| GeomError::Index(format!("{}: {msg}", who()));
        let b = match (f, f.locus()) {
            (_, Some(locus)) => self
                .locus_box(scene, locus, snap)
                .map_err(|e| fail(e.to_string()))?,
            (Feature::Observable(o), None) => {
                let Observe::FarField {
                    surface: FarFieldSurface::InsetFromBoundary { cells },
                    ..
                } = &o.observe
                else {
                    unreachable!("only inset far-field surfaces have no locus");
                };
                let inner = self.interior();
                let c = Vector3::new(*cells, *cells, *cells);
                let fits = Axis3D::ALL.into_iter().all(|a| inner.extent(a) > 2 * cells);
                if !fits {
                    return Err(fail(format!(
                        "an inset of {cells} cells leaves no interior inside {:?}..{:?}",
                        inner.lo, inner.hi
                    )));
                }
                NodeBox {
                    lo: inner.lo + c,
                    hi: inner.hi - c,
                }
            }
            (_, None) => unreachable!("only observables can lack a locus"),
        };
        let need_length = |axis: Axis3D| {
            if b.is_flat(axis) {
                Err(fail(format!(
                    "snapped to zero length along {}; use a finer grid or another snap",
                    axis.label()
                )))
            } else {
                Ok(())
            }
        };
        if let Some(dir) = f.direction() {
            need_length(dir)?;
        }
        if let Feature::Observable(o) = f {
            match &o.observe {
                Observe::Voltage { direction, .. } => need_length(*direction)?,
                Observe::Current { normal, .. } if !b.is_flat(*normal) => {
                    return Err(fail(format!(
                        "current surface is not flat on {}",
                        normal.label()
                    )));
                }
                Observe::FarField { .. } => {
                    for axis in Axis3D::ALL {
                        need_length(axis)?;
                    }
                }
                _ => {}
            }
        }
        Ok(b)
    }

    /// Grid lines on `axis` that `op` forced the mesher to place.
    pub fn op_anchors(&self, op: OpHandle, axis: Axis3D) -> impl Iterator<Item = &'g GridAnchor> {
        self.grid.anchors_from(axis, AnchorSource::Op(op.id()))
    }
}

impl GradedGrid3D {
    /// A [`GridMap`] over this grid with the default tolerance.
    pub fn map(&self) -> GridMap<'_> {
        GridMap::new(self)
    }

    /// A uniform grid of `size` cells of width `cell`, whose node `0` sits at `origin`.
    ///
    /// `boundary_cells` (e.g. the PML) are part of `size`, as for generated grids. The only
    /// anchors are the two interior domain ends on each axis. Use this to describe hand-indexed
    /// setups, so physical positions map to exactly the indices they used.
    pub fn uniform(
        origin: Vector3<f64>,
        cell: Vector3<f64>,
        size: Vector3<usize>,
        boundary_cells: FaceSpec<usize>,
    ) -> GeomResult<Self> {
        let mut spacing = Vector3::new(Vec::new(), Vec::new(), Vec::new());
        let mut lines = Vector3::new(Vec::new(), Vec::new(), Vec::new());
        let mut anchors = Vector3::new(Vec::new(), Vec::new(), Vec::new());
        for axis in Axis3D::ALL {
            let n = *size.get_axis(axis);
            let dx = *cell.get_axis(axis);
            let o = *origin.get_axis(axis);
            let (neg, pos) = boundary_cells.axis(axis);
            if n == 0 || !dx.is_finite() || dx <= 0.0 || !o.is_finite() {
                return Err(GeomError::InvalidMeshConfig(format!(
                    "uniform grid on {}: need size >= 1, finite cell > 0 and finite origin (got \
                     size {n}, cell {dx}, origin {o})",
                    axis.label()
                )));
            }
            if neg + pos >= n {
                return Err(GeomError::InvalidMeshConfig(format!(
                    "uniform grid on {}: boundary cells {neg} + {pos} leave no interior in {n} \
                     cells",
                    axis.label()
                )));
            }
            *spacing.get_axis_mut(axis) = vec![dx; n];
            let axis_lines: Vec<f64> = (0..=n).map(|i| o + i as f64 * dx).collect();
            *anchors.get_axis_mut(axis) = [neg, n - pos]
                .into_iter()
                .map(|line_index| GridAnchor {
                    coord: axis_lines[line_index],
                    line_index,
                    sources: vec![AnchorSource::DomainBoundary],
                })
                .collect();
            *lines.get_axis_mut(axis) = axis_lines;
        }
        Ok(Self {
            size,
            spacing,
            lines,
            boundary_cells,
            anchors,
        })
    }
}
