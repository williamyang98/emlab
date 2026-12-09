//! The graded rectilinear grid a [`Mesher`](super::Mesher) generates, in metres, and the index
//! boxes that map physical regions onto it.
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

use std::ops::Range;

use cgmath::Vector3;
use gpu_common::primitives::{Axis3D, HasAxis3D};

use crate::{
    error::{FdtdError, FdtdResult},
    features::SceneId,
    scene::Aabb,
};

/// A value per domain face (`-X/+X`, `-Y/+Y`, `-Z/+Z`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceSpec<T> {
    pub neg: Vector3<T>,
    pub pos: Vector3<T>,
}

impl<T: Copy> FaceSpec<T> {
    pub const fn uniform(v: T) -> Self {
        Self {
            neg: Vector3::new(v, v, v),
            pos: Vector3::new(v, v, v),
        }
    }

    pub const fn new(neg: Vector3<T>, pos: Vector3<T>) -> Self {
        Self { neg, pos }
    }

    pub fn axis(&self, axis: Axis3D) -> (T, T) {
        (*self.neg.get_axis(axis), *self.pos.get_axis(axis))
    }
}

/// A contiguous block of array elements, `offset..offset + size` per axis: the shape of an edge,
/// face or cell range (for example a lumped element's `offset` and `size`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndexBlock {
    pub offset: Vector3<usize>,
    pub size: Vector3<usize>,
}

impl IndexBlock {
    /// The half-open index range on `axis`.
    pub fn range(&self, axis: Axis3D) -> Range<usize> {
        let o = *self.offset.get_axis(axis);
        o..o + *self.size.get_axis(axis)
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.size.x * self.size.y * self.size.z
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn offset_u32(&self) -> Vector3<u32> {
        self.offset.map(|v| v as u32)
    }

    pub(crate) fn size_u32(&self) -> Vector3<u32> {
        self.size.map(|v| v as u32)
    }
}

/// An inclusive box of grid node indices, `lo..=hi` per axis. It may be flat (`lo == hi`) on any
/// axis, for example a sheet or a line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeBox {
    pub lo: Vector3<usize>,
    pub hi: Vector3<usize>,
}

impl NodeBox {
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

    /// The edges directed along `direction`: cells along it, nodes across it.
    pub fn edges(&self, direction: Axis3D) -> IndexBlock {
        let mut b = self.nodes();
        *b.size.get_axis_mut(direction) -= 1;
        b
    }

    /// The faces normal to `normal`: nodes along it, cells across it.
    pub fn faces(&self, normal: Axis3D) -> IndexBlock {
        let mut b = self.cells();
        *b.size.get_axis_mut(normal) += 1;
        b
    }
}

/// What made the mesher place a grid line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AnchorSource {
    /// An end of the padded domain.
    Domain,
    /// A face of a shape (or a thirds-rule line of a PEC sheet), or a face of a feature region.
    Declared(SceneId),
    /// An end of `Mesher::refinements[index]`.
    Refinement(usize),
}

/// One grid line the mesher was required to place, with every source that asked for it.
/// Sources within the snap tolerance of each other share one anchor.
#[derive(Clone, Debug, PartialEq)]
pub struct GridAnchor {
    pub coord: f64,
    /// Index into `MeshGrid::lines[axis]` (boundary cells included).
    pub line: usize,
    /// Sorted, deduplicated.
    pub sources: Vec<AnchorSource>,
}

/// A graded rectilinear grid in metres, PML cells included.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshGrid {
    pub size: Vector3<usize>,
    /// Cell widths per axis (`len == size[axis]`).
    pub spacing: Vector3<Vec<f64>>,
    /// Grid line coordinates per axis (`len == size[axis] + 1`).
    pub lines: Vector3<Vec<f64>>,
    /// PML cells on each face. Index `0` lies inside the `-` PML.
    pub boundary_cells: FaceSpec<usize>,
    /// Anchor lines per axis in increasing order. Lines between anchors are grading fill.
    pub anchors: Vector3<Vec<GridAnchor>>,
}

impl MeshGrid {
    /// A uniform grid of `size` cells of `cell` from `origin`, with `boundary_cells` PML cells on
    /// each face (inside `size`). Line `i` is exactly `origin + i * cell`; the two PML edges are
    /// the only anchors. Mesh onto it with [`Mesher::mesh_onto`](crate::Mesher::mesh_onto).
    pub fn uniform(
        origin: Vector3<f64>,
        cell: Vector3<f64>,
        size: Vector3<usize>,
        boundary_cells: FaceSpec<usize>,
    ) -> FdtdResult<Self> {
        let mut spacing = Vector3::new(Vec::new(), Vec::new(), Vec::new());
        let mut lines = Vector3::new(Vec::new(), Vec::new(), Vec::new());
        let mut anchors = Vector3::new(Vec::new(), Vec::new(), Vec::new());
        for axis in Axis3D::ALL {
            let (n, dx, o) = (
                *size.get_axis(axis),
                *cell.get_axis(axis),
                *origin.get_axis(axis),
            );
            let (neg, pos) = boundary_cells.axis(axis);
            if n == 0 || !dx.is_finite() || dx <= 0.0 || !o.is_finite() {
                return Err(FdtdError::Meshing(format!(
                    "uniform grid on {}: need size >= 1, finite cell > 0 and finite origin \
                     (got size {n}, cell {dx}, origin {o})",
                    axis.label()
                )));
            }
            if neg + pos >= n {
                return Err(FdtdError::Meshing(format!(
                    "uniform grid on {}: boundary cells {neg} + {pos} leave no interior in {n} cells",
                    axis.label()
                )));
            }
            let axis_lines: Vec<f64> = (0..=n).map(|i| o + i as f64 * dx).collect();
            *anchors.get_axis_mut(axis) = [neg, n - pos]
                .into_iter()
                .map(|line| GridAnchor {
                    coord: axis_lines[line],
                    line,
                    sources: vec![AnchorSource::Domain],
                })
                .collect();
            *spacing.get_axis_mut(axis) = vec![dx; n];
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

    /// Coordinates within this distance of a grid line count as on it: `1e-6` of the smallest
    /// cell.
    pub fn tolerance(&self) -> f64 {
        let min_cell = Axis3D::ALL
            .into_iter()
            .flat_map(|a| self.spacing.get_axis(a).iter().copied())
            .fold(f64::INFINITY, f64::min);
        1e-6 * min_cell
    }

    /// The anchor at line `line` on `axis`, if that line is an anchor rather than grading fill.
    pub fn anchor_at_line(&self, axis: Axis3D, line: usize) -> Option<&GridAnchor> {
        let anchors = self.anchors.get_axis(axis);
        anchors
            .binary_search_by_key(&line, |a| a.line)
            .ok()
            .map(|i| &anchors[i])
    }

    /// The physical box spanned by the grid.
    pub fn bounds(&self) -> Aabb {
        let first = |a: Axis3D| self.lines.get_axis(a)[0];
        let last = |a: Axis3D| *self.lines.get_axis(a).last().expect("non-empty lines");
        Aabb::new(Vector3::from_axes(first), Vector3::from_axes(last))
    }

    /// Centre of cell `idx` along `axis`.
    pub fn cell_center(&self, axis: Axis3D, idx: usize) -> f64 {
        let l = self.lines.get_axis(axis);
        0.5 * (l[idx] + l[idx + 1])
    }

    /// Volume of cell `[i, j, k]`.
    pub fn cell_volume(&self, cell: Vector3<usize>) -> f64 {
        self.spacing.x[cell.x] * self.spacing.y[cell.y] * self.spacing.z[cell.z]
    }

    /// The grid line closest to `coord` on `axis`, and the signed error `line - coord`.
    pub fn nearest_line(&self, axis: Axis3D, coord: f64) -> (usize, f64) {
        let l = self.lines.get_axis(axis);
        let pos = l.partition_point(|&v| v < coord);
        let i = if pos == 0 {
            0
        } else if pos >= l.len() {
            l.len() - 1
        } else if (l[pos - 1] - coord).abs() <= (l[pos] - coord).abs() {
            pos - 1
        } else {
            pos
        };
        (i, l[i] - coord)
    }

    /// Largest ratio between adjacent cell widths on `axis`.
    pub fn max_ratio_on_axis(&self, axis: Axis3D) -> f64 {
        self.spacing
            .get_axis(axis)
            .windows(2)
            .map(|w| w[0].max(w[1]) / w[0].min(w[1]))
            .fold(1.0, f64::max)
    }

    fn check_inside(&self, axis: Axis3D, coord: f64) -> FdtdResult<()> {
        let l = self.lines.get_axis(axis);
        let tol = self.tolerance();
        if !coord.is_finite() || coord < l[0] - tol || coord > l[l.len() - 1] + tol {
            return Err(FdtdError::Meshing(format!(
                "{} = {coord} lies outside the grid [{}, {}]",
                axis.label(),
                l[0],
                l[l.len() - 1]
            )));
        }
        Ok(())
    }

    /// The cell containing `point`. A point on a grid line belongs to the cell above it, except
    /// on the last line.
    pub fn cell_at(&self, point: Vector3<f64>) -> FdtdResult<Vector3<usize>> {
        let mut out = Vector3::new(0, 0, 0);
        for axis in Axis3D::ALL {
            let c = *point.get_axis(axis);
            self.check_inside(axis, c)?;
            let l = self.lines.get_axis(axis);
            let above = l.partition_point(|&v| v <= c + self.tolerance());
            *out.get_axis_mut(axis) = above.saturating_sub(1).min(l.len() - 2);
        }
        Ok(out)
    }

    /// The node box whose faces are the grid lines nearest to the faces of `aabb`.
    pub fn snap_box(&self, aabb: Aabb) -> FdtdResult<NodeBox> {
        let mut lo = Vector3::new(0, 0, 0);
        let mut hi = Vector3::new(0, 0, 0);
        for axis in Axis3D::ALL {
            let (a, b) = aabb.axis_range(axis);
            self.check_inside(axis, a)?;
            self.check_inside(axis, b)?;
            *lo.get_axis_mut(axis) = self.nearest_line(axis, a).0;
            *hi.get_axis_mut(axis) = self.nearest_line(axis, b).0;
        }
        Ok(NodeBox { lo, hi })
    }

    /// The smallest node box containing `aabb`, clipped to the grid.
    pub fn cover_box(&self, aabb: Aabb) -> NodeBox {
        let tol = self.tolerance();
        let mut lo = Vector3::new(0, 0, 0);
        let mut hi = Vector3::new(0, 0, 0);
        for axis in Axis3D::ALL {
            let (a, b) = aabb.axis_range(axis);
            let l = self.lines.get_axis(axis);
            let down = l.partition_point(|&v| v <= a + tol).saturating_sub(1);
            let up = l.partition_point(|&v| v < b - tol).min(l.len() - 1);
            *lo.get_axis_mut(axis) = down;
            *hi.get_axis_mut(axis) = up.max(down);
        }
        NodeBox { lo, hi }
    }

    /// The physical box of a node box.
    pub fn aabb(&self, b: &NodeBox) -> Aabb {
        let at = |n: Vector3<usize>| Vector3::from_axes(|a| self.lines.get_axis(a)[*n.get_axis(a)]);
        Aabb::new(at(b.lo), at(b.hi))
    }

    /// The grid without its PML cells.
    pub fn interior(&self) -> NodeBox {
        NodeBox {
            lo: self.boundary_cells.neg,
            hi: self.size - self.boundary_cells.pos,
        }
    }
}
