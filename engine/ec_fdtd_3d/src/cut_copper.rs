//! Edges and faces of the grid that are partly inside copper.
//!
//! Round and slanted copper cuts through cells. Instead of making each cell either copper or not, an edge of which a part `free` is
//! outside of the copper has the capacitance `C / free`, and a face of which a part `free` is outside has the
//! inductance `L * free` (the conformal method of Dey and Mittra, as a circuit). The update of the fields stays the
//! same.

use cgmath::Vector3;
use gpu_common::primitives::{Axis3D, HasAxis3D};
use ndarray::Array1;

use crate::ntff::C0_SI;

pub use crate::shaders::kernel_apply_cut_faces::CutFace;

/// The least part of an edge that can be free. Less of it is as good as copper, but would need larger numbers.
pub const MIN_FREE_EDGE: f32 = 1.0e-3;

/// An edge near copper that cuts cells. It replaces what sheets and solid copper make of the edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutEdge {
    /// Into the voltages along the edge's axis.
    pub edge_idx: u32,
    /// The part of its length outside of the copper. 0 is all copper.
    pub free: f32,
}

/// The cut edges and faces of a scene, per axis (of the edge, and normal to the face) and in the order of their index.
#[derive(Clone, Debug, PartialEq)]
pub struct CutCopper {
    pub edges: Vector3<Vec<CutEdge>>,
    pub faces: Vector3<Vec<CutFace>>,
}

impl Default for CutCopper {
    fn default() -> Self {
        Self { edges: Vector3::from_axes(|_| Vec::new()), faces: Vector3::from_axes(|_| Vec::new()) }
    }
}

impl CutCopper {
    pub fn is_empty(&self) -> bool {
        Axis3D::ALL.iter().all(|&a| self.edges.get_axis(a).is_empty() && self.faces.get_axis(a).is_empty())
    }

    /// The free part of the edge `edge_idx` along `axis`, if it is near copper that cuts cells.
    pub fn free_edge(&self, axis: Axis3D, edge_idx: u32) -> Option<f32> {
        let edges = self.edges.get_axis(axis);
        edges.binary_search_by_key(&edge_idx, |edge| edge.edge_idx).ok().map(|i| edges[i].free)
    }

    /// Itself, with small faces made larger where `dt` would be too long for them.
    ///
    /// A face with a small inductance rings faster than the rest of the grid. What it adds is compared with what the
    /// timestep has left next to the waves along its normal. The rule is an estimate: with twice what it says is
    /// missing, 400 random round shapes had room to spare, and 400 slanted ones were stable too.
    pub(crate) fn stable_with(&self, dt: f64, spacing: &Vector3<Array1<f32>>) -> Self {
        /// How much of what is missing to add, and at most how much of the whole.
        const MARGIN: f64 = 2.0;
        const MOST: f64 = 1.5;
        let size = Vector3::from_axes(|a| spacing.get_axis(a).len());
        let width = |a: Axis3D, i: usize| spacing.get_axis(a).get(i).map_or(0.0, |&d| f64::from(d));
        // Between the middles of the cells on either side of a grid line. There is none outside of the grid.
        let between = |a: Axis3D, line: usize| {
            0.5 * (width(a, line) + line.checked_sub(1).map_or(0.0, |before| width(a, before)))
        };
        let narrowest =
            Vector3::from_axes(|a| spacing.get_axis(a).iter().map(|&d| f64::from(d)).fold(f64::MAX, f64::min));
        let per_dt = (dt * C0_SI).powi(-2);

        let mut out = self.clone();
        for normal in Axis3D::ALL {
            let (u, v) = normal.curl_axes();
            let shape = normal.face_shape(size);
            for face in out.faces.get_axis_mut(normal) {
                let at = unflatten(shape, face.face_idx);
                let line = *at.get_axis(normal);
                let room = per_dt - between(normal, line).max(*narrowest.get_axis(normal)).powi(-2);
                // Of the two edges along `along`, which are apart along `across`
                let stiffness = |along: Axis3D, across: Axis3D| {
                    let apart = *at.get_axis(across);
                    let both: f64 = [apart, apart + 1]
                        .into_iter()
                        .map(|side| {
                            let mut edge = at;
                            *edge.get_axis_mut(across) = side;
                            let free = self.free_edge(along, flatten(along.edge_shape(size), edge)).unwrap_or(1.0);
                            f64::from(free) / between(across, side)
                        })
                        .sum();
                    0.5 * both / width(across, apart)
                };
                let free = f64::from(face.free);
                let needed = if room > 0.0 { (stiffness(u, v) + stiffness(v, u)) / room } else { 1.0 };
                if needed > free {
                    face.free = (free + MARGIN * (needed - free)).min(MOST * needed) as f32;
                }
            }
        }
        out
    }

    /// Forgets the edges along `axis` that are in the box, as something else was put there.
    pub(crate) fn forget_edges(&mut self, axis: Axis3D, size: Vector3<usize>, holds: impl Fn(Vector3<usize>) -> bool) {
        let shape = axis.edge_shape(size);
        self.edges.get_axis_mut(axis).retain(|edge| !holds(unflatten(shape, edge.edge_idx)));
    }
}

/// The index of `at` in an array of `shape`, with x the fastest. The size of a grid is checked before its bake.
pub(crate) fn flatten(shape: Vector3<usize>, at: Vector3<usize>) -> u32 {
    ((at.z * shape.y + at.y) * shape.x + at.x) as u32
}

pub(crate) fn unflatten(shape: Vector3<usize>, index: u32) -> Vector3<usize> {
    let index = index as usize;
    Vector3::new(index % shape.x, index / shape.x % shape.y, index / (shape.x * shape.y))
}
