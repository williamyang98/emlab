//! Steady flow in stacked thin sheets that are joined in places: of current, driven by voltage, or of heat, driven by
//! temperature. Both follow the same equation, so this calls what flows the *flow*, and what drives it the *potential*.
//!
//! ```text
//! Network ──► Mesh ──► Solver ──► the potential of each unknown
//! ```
//!
//! It knows no materials and no scenes. The matrix of a small mesh is factorised, and that of a large one is solved by
//! [`multigrid`], which needs far less memory.
//!
//! @design(solver/electrothermal_25d#the-equations)

mod mesh;
mod solve;

use planar_shapes::PlanarShape;
use serde::{Deserialize, Serialize};

pub(crate) use mesh::{LinkPlace, Mesh, Sets};
pub(crate) use solve::{Order, SolveError, Solver, count_unknowns};

/// Nodes in a uniform grid, which all sheets share. Each stands for the square of one cell around it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Grid {
    /// Where the first node is (metres).
    pub origin: [f64; 2],
    /// From each node to the next (metres).
    pub cell_m: f64,
    pub nx: usize,
    pub ny: usize,
}

impl Grid {
    /// The smallest one whose cells cover the rectangle from `min` to `max`.
    pub fn over(min: [f64; 2], max: [f64; 2], cell_m: f64) -> Self {
        let count = |k: usize| (((max[k] - min[k]) / cell_m - 1e-6).ceil() as usize).max(1);
        let (nx, ny) = (count(0), count(1));
        let start = |k: usize, n: usize| 0.5 * (min[k] + max[k] - (n - 1) as f64 * cell_m);
        Self { origin: [start(0, nx), start(1, ny)], cell_m, nx, ny }
    }

    pub fn nodes(&self) -> usize {
        self.nx * self.ny
    }

    /// Row by row.
    pub fn index(&self, i: usize, j: usize) -> usize {
        j * self.nx + i
    }

    pub fn x(&self, i: usize) -> f64 {
        self.origin[0] + i as f64 * self.cell_m
    }

    pub fn y(&self, j: usize) -> f64 {
        self.origin[1] + j as f64 * self.cell_m
    }

    /// Where the node with this [`Self::index`] is (metres).
    pub fn position(&self, node: usize) -> [f64; 2] {
        [self.x(node % self.nx), self.y(node / self.nx)]
    }

    /// The node that is closest to `p`.
    pub fn nearest(&self, p: [f64; 2]) -> usize {
        let along = |k: usize, n: usize| (((p[k] - self.origin[k]) / self.cell_m).round().max(0.0) as usize).min(n - 1);
        self.index(along(0, self.nx), along(1, self.ny))
    }

    /// The nodes in the rectangle from `min` to `max`.
    pub(crate) fn within(&self, min: [f64; 2], max: [f64; 2]) -> impl Iterator<Item = usize> + use<> {
        let range = |k: usize, n: usize| {
            let at = |p: f64| (p - self.origin[k]) / self.cell_m;
            at(min[k]).ceil().max(0.0) as usize..((at(max[k]).floor() + 1.0).max(0.0) as usize).min(n)
        };
        let (columns, rows, nx) = (range(0, self.nx), range(1, self.ny), self.nx);
        rows.flat_map(move |j| columns.clone().map(move |i| j * nx + i))
    }
}

/// The conductance from each node to the next in x and in y, by [`Grid::index`]. The last of a row or column is unused.
///
/// For a sheet with conductance $G$ per square, it is $G$ times how much of the line between the two cells is open.
/// Measured exactly, a uniform flow along a strip is exact too, at any angle and for any width. A gap in a sheet has to be
/// wider than 1.42 cells, or it may be bridged.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Sheet {
    pub to_next_x: Vec<f64>,
    pub to_next_y: Vec<f64>,
}

/// Where a post touches a sheet.
#[derive(Clone, Debug)]
pub(crate) enum Footprint {
    /// A round one, which may be smaller than a cell: what flows into it spreads out from its rim.
    Disc { center: [f64; 2], radius_m: f64 },
    Area(PlanarShape),
}

#[derive(Clone, Debug)]
pub(crate) struct Contact {
    pub sheet: usize,
    pub footprint: Footprint,
}

/// Something with one potential, which touches sheets in places. Two that touch the same node are the same.
#[derive(Clone, Debug, Default)]
pub(crate) struct Post {
    pub contacts: Vec<Contact>,
}

/// From one post to another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PostLink {
    pub posts: [usize; 2],
    pub conductance: f64,
}

/// From each node of a sheet to the one above it on another, such as heat through a dielectric.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Between {
    pub sheets: [usize; 2],
    pub conductance: Vec<f64>,
}

/// How much of one of the two faces of the whole stack each node of a sheet has (m²). Through it, heat gets to the air,
/// whose potential is 0.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Exposed {
    pub sheet: usize,
    pub face: usize,
    pub area_m2: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct Network {
    pub grid: Grid,
    pub sheets: Vec<Sheet>,
    pub posts: Vec<Post>,
    pub links: Vec<PostLink>,
    /// Posts that are joined outside of all sheets, such as by the chip that they are the pins of.
    pub joins: Vec<[usize; 2]>,
    /// For that many posts from the first, [`Mesh::around`] is made.
    pub watched: usize,
    pub between: Vec<Between>,
    pub exposed: Vec<Exposed>,
}
