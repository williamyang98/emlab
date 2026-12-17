//! The grid, the mesher and what it makes of a scene.

use electrostatic_2d::{
    DiscreteScene2d, EdgeSpec, Grid2d, MeshReport2d, Meshed2d, Mesher2d, OuterBoundary, Region2d,
};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1};
use pyo3::{
    Borrowed,
    exceptions::PyTypeError,
    prelude::*,
    types::{PyAny, PyDict},
};

use super::{
    array2, coord_system_name, find_net, parse_axis,
    scene::{PyContinuousScene2d, PyShapeId, parse_aabb},
    to_py,
};
use crate::value_err;

/// Outer boundary conditions: one for all four edges, or `(neg_x, pos_x, neg_y, pos_y)`.
pub(super) struct Boundaries(pub(super) EdgeSpec<OuterBoundary>);

impl Boundaries {
    pub(super) const NEUMANN: Self = Self(EdgeSpec::uniform(OuterBoundary::Neumann));
}

fn parse_boundary(obj: &Bound<'_, PyAny>) -> PyResult<OuterBoundary> {
    if let Ok(volts) = obj.extract::<f64>() {
        return Ok(OuterBoundary::Dirichlet(volts));
    }
    let name: String = obj.extract().map_err(|_| {
        PyTypeError::new_err("an outer boundary is 'neumann', 'ghost_zero' or a voltage")
    })?;
    match name.to_ascii_lowercase().as_str() {
        "neumann" => Ok(OuterBoundary::Neumann),
        "ghost_zero" => Ok(OuterBoundary::GhostZero),
        _ => Err(value_err(format!(
            "Invalid outer boundary '{name}': expected 'neumann', 'ghost_zero' or a voltage"
        ))),
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Boundaries {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        type Edges<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);
        if let Ok((neg_x, pos_x, neg_y, pos_y)) = obj.extract::<Edges<'py>>() {
            return Ok(Self(EdgeSpec::new(
                parse_boundary(&neg_x)?,
                parse_boundary(&pos_x)?,
                parse_boundary(&neg_y)?,
                parse_boundary(&pos_y)?,
            )));
        }
        Ok(Self(EdgeSpec::uniform(parse_boundary(&obj)?)))
    }
}

/// A rectilinear grid of `nx` by `ny` cells, with potentials on its `(nx + 1)` by `(ny + 1)`
/// nodes. Arrays over it are indexed `[y, x]`.
#[pyclass(name = "Grid2d", module = "em_lab.electrostatic_2d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyGrid2d {
    pub(super) inner: Grid2d,
}

#[pymethods]
impl PyGrid2d {
    /// A grid from the width of every column and the height of every row, in metres.
    #[new]
    #[pyo3(signature = (dx, dy, origin = (0.0, 0.0)))]
    fn new(
        dx: PyArrayLike1<'_, f64, AllowTypeChange>,
        dy: PyArrayLike1<'_, f64, AllowTypeChange>,
        origin: (f64, f64),
    ) -> PyResult<Self> {
        Grid2d::graded_at(origin.into(), dx.as_array().to_vec(), dy.as_array().to_vec())
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    #[getter]
    fn nx(&self) -> usize {
        self.inner.nx()
    }

    #[getter]
    fn ny(&self) -> usize {
        self.inner.ny()
    }

    /// Width of each column of cells.
    #[getter]
    fn dx<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.dx().to_vec().into_pyarray(py)
    }

    /// Height of each row of cells.
    #[getter]
    fn dy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.dy().to_vec().into_pyarray(py)
    }

    /// The `nx + 1` node positions along x.
    #[getter]
    fn x_lines<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.x_lines().to_vec().into_pyarray(py)
    }

    /// The `ny + 1` node positions along y.
    #[getter]
    fn y_lines<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.y_lines().to_vec().into_pyarray(py)
    }

    fn __repr__(&self) -> String {
        let g = &self.inner;
        format!("Grid2d({} x {} cells, {:?} x {:?} m)", g.nx(), g.ny(), g.width(), g.height())
    }
}

/// A shape's `ShapeId` (its bounds in the scene being meshed) or a box.
fn parse_region(obj: &Bound<'_, PyAny>) -> PyResult<Region2d> {
    if let Ok(id) = obj.cast::<PyShapeId>() {
        return Ok(id.get().inner.into());
    }
    parse_aabb(obj).map(Into::into)
}

/// Grid generator for a `ContinuousScene2d`: graded cells that line up with the edge of every
/// shape. Builder methods return a new mesher, so they chain.
#[pyclass(name = "Mesher2d", module = "em_lab.electrostatic_2d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyMesher2d {
    inner: Mesher2d,
}

impl PyMesher2d {
    /// Meshes a design's cross-section, or the one the caller made from it.
    pub(crate) fn mesh_design(
        &self,
        PyContinuousScene2d { inner: scene }: PyContinuousScene2d,
    ) -> Result<Meshed2d, String> {
        gpu_common::profile_scope!("electrostatic_2d::mesh");
        let (discrete, report) = self.inner.mesh(&scene).map_err(|e| e.to_string())?;
        Ok((scene, discrete, report))
    }
}

impl From<Mesher2d> for PyMesher2d {
    fn from(inner: Mesher2d) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyMesher2d {
    /// Cells of at most 1 mm, growing by at most 1.3 from one to the next, with no padding.
    #[new]
    fn new() -> Self {
        Mesher2d::new().into()
    }

    fn max_cell(&self, metres: f64) -> Self {
        self.inner.clone().max_cell(metres).into()
    }

    fn min_cell(&self, metres: f64) -> Self {
        self.inner.clone().min_cell(metres).into()
    }

    /// Largest ratio between the widths of neighbouring cells.
    fn max_ratio(&self, ratio: f64) -> Self {
        self.inner.clone().max_ratio(ratio).into()
    }

    /// Shape edges closer than this share a grid line.
    fn snap_tolerance(&self, metres: f64) -> Self {
        self.inner.clone().snap_tolerance(metres).into()
    }

    /// Nodes this close to a `Shape2d.segment` are on it.
    fn segment_tolerance(&self, metres: f64) -> Self {
        self.inner.clone().segment_tolerance(metres).into()
    }

    /// Air around the scene on all four sides.
    fn padding(&self, metres: f64) -> Self {
        self.inner.clone().padding(metres).into()
    }

    /// Air before and after the scene along `axis`.
    fn padding_axis(&self, axis: &str, neg: f64, pos: f64) -> PyResult<Self> {
        Ok(self.inner.clone().padding_axis(parse_axis(axis)?, neg, pos).into())
    }

    /// The condition on the edge of the grid: `'neumann'` (no flux, the default), `'ghost_zero'`
    /// (0 V one cell outside) or a fixed voltage. A tuple sets `(neg_x, pos_x, neg_y, pos_y)`.
    fn outer_boundary(&self, boundary: Boundaries) -> Self {
        self.inner.clone().outer_boundaries(boundary.0).into()
    }

    /// Cells of at most `max_step` along both axes across `region`.
    fn refine(&self, region: &Bound<'_, PyAny>, max_step: f64) -> PyResult<Self> {
        Ok(self.inner.clone().refine(parse_region(region)?, max_step).into())
    }

    /// Cells of at most `max_step` along `axis` across `region`.
    fn max_step(&self, region: &Bound<'_, PyAny>, axis: &str, max_step: f64) -> PyResult<Self> {
        Ok(self
            .inner
            .clone()
            .max_step(parse_region(region)?, parse_axis(axis)?, max_step)
            .into())
    }

    /// At least `n` cells along `axis` across `region`.
    fn min_cells(&self, region: &Bound<'_, PyAny>, axis: &str, n: usize) -> PyResult<Self> {
        Ok(self
            .inner
            .clone()
            .min_cells(parse_region(region)?, parse_axis(axis)?, n)
            .into())
    }

    /// Cells of at most `metres` next to the sharp outer corners of conductors, where the field peaks.
    fn corner_cell(&self, metres: f64) -> Self {
        self.inner.clone().corner_cell(metres).into()
    }

    /// Samples per cell and axis when averaging the permittivity of a cell.
    fn subcell_samples(&self, n: usize) -> Self {
        self.inner.clone().subcell_samples(n).into()
    }

    /// Generates a grid for `scene` and rasterises the scene onto it.
    fn mesh(
        &self,
        py: Python<'_>,
        scene: &PyContinuousScene2d,
    ) -> PyResult<(PyDiscreteScene2d, PyMeshReport2d)> {
        let (discrete, report) = py
            .detach(|| {
                gpu_common::profile_scope!("electrostatic_2d::mesh");
                self.inner.mesh(&scene.inner)
            })
            .map_err(to_py)?;
        Ok((discrete.into(), report.into()))
    }

    /// Rasterises `scene` onto `grid`, ignoring the settings that shape a grid.
    fn mesh_onto(
        &self,
        py: Python<'_>,
        scene: &PyContinuousScene2d,
        grid: &PyGrid2d,
    ) -> PyResult<(PyDiscreteScene2d, PyMeshReport2d)> {
        let (discrete, report) = py
            .detach(|| {
                gpu_common::profile_scope!("electrostatic_2d::mesh");
                self.inner.mesh_onto(&scene.inner, grid.inner.clone())
            })
            .map_err(to_py)?;
        Ok((discrete.into(), report.into()))
    }

    fn __repr__(&self) -> String {
        let m = &self.inner;
        format!(
            "Mesher2d(max_cell={:?}, min_cell={:?}, max_ratio={:?}, {} refinements)",
            m.max_cell,
            m.min_cell,
            m.max_ratio,
            m.refinements.len()
        )
    }
}

/// A scene on its grid, ready to solve: the permittivity of every cell and the net of every node.
#[pyclass(name = "DiscreteScene2d", module = "em_lab.electrostatic_2d", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyDiscreteScene2d {
    pub(super) inner: DiscreteScene2d,
}

impl From<DiscreteScene2d> for PyDiscreteScene2d {
    fn from(inner: DiscreteScene2d) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyDiscreteScene2d {
    #[getter]
    fn grid(&self) -> PyGrid2d {
        PyGrid2d { inner: self.inner.grid().clone() }
    }

    #[getter]
    fn coord_system(&self) -> &'static str {
        coord_system_name(self.inner.coord_system())
    }

    #[getter]
    fn nets(&self) -> Vec<String> {
        self.inner.net_names().to_vec()
    }

    /// Relative permittivity of every cell, shape `(ny, nx)`.
    #[getter]
    fn eps_r<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let grid = self.inner.grid();
        array2(py, grid.ny(), grid.nx(), self.inner.eps_r().to_vec())
    }

    /// Index in `nets` of the conductor on every node, or -1, shape `(ny + 1, nx + 1)`.
    #[getter]
    fn node_net<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i32>> {
        let grid = self.inner.grid();
        let nets = (0..grid.my())
            .flat_map(|j| (0..grid.mx()).map(move |i| (i, j)))
            .map(|(i, j)| self.inner.node_net(i, j).map_or(-1, |net| net.0 as i32))
            .collect();
        array2(py, grid.my(), grid.mx(), nets)
    }

    /// Whether each node is on `net`, shape `(ny + 1, nx + 1)`.
    fn net_mask<'py>(&self, py: Python<'py>, net: &str) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let net = find_net(self.inner.net_names(), net)?;
        let grid = self.inner.grid();
        let mut mask = vec![false; grid.num_nodes()];
        for &(i, j) in self.inner.net_nodes(net) {
            mask[grid.node_index(i, j)] = true;
        }
        Ok(array2(py, grid.my(), grid.mx(), mask))
    }

    /// The same conductors in vacuum.
    fn with_vacuum_dielectric(&self) -> Self {
        self.inner.with_vacuum_dielectric().into()
    }

    fn __repr__(&self) -> String {
        format!(
            "DiscreteScene2d({}, {} x {} cells, nets {:?})",
            self.coord_system(),
            self.inner.grid().nx(),
            self.inner.grid().ny(),
            self.inner.net_names()
        )
    }
}

/// What the mesher made: cell counts and sizes in metres, and anything suspicious.
#[pyclass(name = "MeshReport2d", module = "em_lab.electrostatic_2d", frozen)]
pub struct PyMeshReport2d {
    inner: MeshReport2d,
}

impl From<MeshReport2d> for PyMeshReport2d {
    fn from(inner: MeshReport2d) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyMeshReport2d {
    #[getter]
    fn nx(&self) -> usize {
        self.inner.nx
    }

    #[getter]
    fn ny(&self) -> usize {
        self.inner.ny
    }

    #[getter]
    fn num_cells(&self) -> usize {
        self.inner.num_cells
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes
    }

    #[getter]
    fn min_dx(&self) -> f64 {
        self.inner.min_dx
    }

    #[getter]
    fn max_dx(&self) -> f64 {
        self.inner.max_dx
    }

    #[getter]
    fn min_dy(&self) -> f64 {
        self.inner.min_dy
    }

    #[getter]
    fn max_dy(&self) -> f64 {
        self.inner.max_dy
    }

    #[getter]
    fn max_aspect_ratio(&self) -> f64 {
        self.inner.max_aspect_ratio
    }

    /// Nodes on each net.
    #[getter]
    fn net_node_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let counts = PyDict::new(py);
        for (_, net, count) in &self.inner.net_node_counts {
            counts.set_item(net, count)?;
        }
        Ok(counts)
    }

    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.warnings.clone()
    }

    fn __repr__(&self) -> String {
        let r = &self.inner;
        format!("MeshReport2d({} x {} cells, {} warnings)", r.nx, r.ny, r.warnings.len())
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGrid2d>()?;
    m.add_class::<PyMesher2d>()?;
    m.add_class::<PyDiscreteScene2d>()?;
    m.add_class::<PyMeshReport2d>()
}
