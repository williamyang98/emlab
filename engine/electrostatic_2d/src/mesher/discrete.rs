use serde::{Deserialize, Serialize};

use crate::{
    CoordSystem2d, EdgeSpec, ElectrostaticError, Grid2d, OuterBoundary, Problem2d,
    scene::{MaterialId, NetId},
};

/// A rasterised 2D electrostatic scene ready for factorising and solving.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscreteScene2d {
    pub(crate) grid: Grid2d,
    pub(crate) coord_system: CoordSystem2d,
    pub(crate) outer_boundaries: EdgeSpec<OuterBoundary>,
    /// Per-cell relative permittivity in row-major cell order (`nx * ny`).
    pub(crate) eps_r: Vec<f64>,
    /// Relative permittivity times loss tangent of each cell, like [`Self::eps_r`]. Empty if nothing has loss.
    pub(crate) eps_loss: Vec<f64>,
    /// Per-cell dominant dielectric [`MaterialId`] in row-major cell order (`nx * ny`).
    pub(crate) cell_material: Vec<MaterialId>,
    /// Net names indexed by [`NetId`].
    pub(crate) net_names: Vec<String>,
    /// Per-node conductor net ownership in row-major node order (`(nx + 1) * (ny + 1)`).
    pub(crate) node_net: Vec<Option<NetId>>,
    /// Pre-indexed `(i, j)` node lists per [`NetId`].
    pub(crate) net_nodes: Vec<Vec<(usize, usize)>>,
    /// Fraction of each horizontal edge `(i, j)`–`(i + 1, j)` outside metal, per node.
    pub(crate) open_x: Vec<f64>,
    /// Fraction of each vertical edge `(i, j)`–`(i, j + 1)` outside metal, per node.
    pub(crate) open_y: Vec<f64>,
}

impl DiscreteScene2d {
    #[inline]
    pub fn grid(&self) -> &Grid2d {
        &self.grid
    }

    #[inline]
    pub fn coord_system(&self) -> CoordSystem2d {
        self.coord_system
    }

    #[inline]
    pub fn outer_boundaries(&self) -> EdgeSpec<OuterBoundary> {
        self.outer_boundaries
    }

    #[inline]
    pub fn eps_r(&self) -> &[f64] {
        &self.eps_r
    }

    /// Whether a material here has a loss tangent.
    #[inline]
    pub fn has_loss(&self) -> bool {
        !self.eps_loss.is_empty()
    }

    #[inline]
    pub fn cell_eps_r(&self, i: usize, j: usize) -> f64 {
        self.eps_r[self.grid.cell_index(i, j)]
    }

    #[inline]
    pub fn cell_materials(&self) -> &[MaterialId] {
        &self.cell_material
    }

    #[inline]
    pub fn cell_material(&self, i: usize, j: usize) -> MaterialId {
        self.cell_material[self.grid.cell_index(i, j)]
    }

    #[inline]
    pub fn net_names(&self) -> &[String] {
        &self.net_names
    }

    #[inline]
    pub fn num_nets(&self) -> usize {
        self.net_names.len()
    }

    #[inline]
    pub fn node_net(&self, i: usize, j: usize) -> Option<NetId> {
        self.node_net[self.grid.node_index(i, j)]
    }

    #[inline]
    pub fn net_nodes(&self, net: NetId) -> &[(usize, usize)] {
        &self.net_nodes[net.index()]
    }

    /// Fraction of the edge `(i, j)`–`(i + 1, j)` that is outside metal. Below 1 where the surface of
    /// a conductor crosses it.
    #[inline]
    pub fn open_fraction_x(&self, i: usize, j: usize) -> f64 {
        self.open_x[self.grid.node_index(i, j)]
    }

    /// Like [`Self::open_fraction_x`], for the edge `(i, j)`–`(i, j + 1)`.
    #[inline]
    pub fn open_fraction_y(&self, i: usize, j: usize) -> f64 {
        self.open_y[self.grid.node_index(i, j)]
    }

    /// Returns a vacuum ($\varepsilon_r = 1$) clone of this discrete scene for quasi-TEM
    /// free-space capacitance ($C_0$) extraction.
    pub fn with_vacuum_dielectric(&self) -> Self {
        let mut copy = self.clone();
        copy.eps_r.fill(1.0);
        copy.eps_loss.clear();
        copy.cell_material.fill(MaterialId::AIR);
        copy
    }

    /// The relative permittivity, if it is the same everywhere.
    pub(crate) fn uniform_eps_r(&self) -> Option<f64> {
        let first = *self.eps_r.first()?;
        // The mean over the shapes in a cell is off by rounding
        self.eps_r.iter().all(|eps_r| (eps_r / first - 1.0).abs() < 1.0e-12).then_some(first)
    }

    /// Builds a [`Problem2d`] assigning the given voltages to each [`NetId`].
    /// Any declared net not listed in `net_voltages` defaults to `0.0` V (grounded).
    pub fn to_problem(&self, net_voltages: &[(NetId, f64)]) -> Result<Problem2d, ElectrostaticError> {
        let mut voltages = vec![0.0; self.net_names.len()];
        for &(net, v) in net_voltages {
            if net.index() >= voltages.len() {
                return Err(ElectrostaticError::InvalidScene(format!(
                    "unknown net #{}",
                    net.0
                )));
            }
            if !v.is_finite() {
                return Err(ElectrostaticError::InvalidForcingPotential { i: 0, j: 0, value: v });
            }
            voltages[net.index()] = v;
        }

        let mut problem = Problem2d::with_coord_system(self.grid.clone(), self.coord_system);
        problem.set_outer_boundaries(self.outer_boundaries);

        let nx = self.grid.nx();
        let ny = self.grid.ny();
        for j in 0..ny {
            for i in 0..nx {
                problem.set_cell_eps_r(i, j, self.cell_eps_r(i, j));
            }
        }
        for (net_idx, nodes) in self.net_nodes.iter().enumerate() {
            let v = voltages[net_idx];
            for &(i, j) in nodes {
                problem.set_forcing(i, j, v);
            }
        }
        for j in 0..self.grid.my() {
            for i in 0..self.grid.mx() {
                problem.set_open_fraction_x(i, j, self.open_fraction_x(i, j));
                problem.set_open_fraction_y(i, j, self.open_fraction_y(i, j));
            }
        }
        Ok(problem)
    }
}
