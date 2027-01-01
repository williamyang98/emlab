//! The mesher, and the two networks that it makes of a scene.

use std::sync::Arc;

use electrothermal_25d::{
    BridgedGap, DiscreteScene25d, Grid, HeatSheet, JoinedBy, Mesher25d, Resistor, SheetMap, Solution25d,
};
use numpy::{AllowTypeChange, Element, IntoPyArray, PyArray1, PyArray2, PyArrayLike2};
use pyo3::{prelude::*, sync::PyOnceLock, types::PyDict};

use super::{Point, node_at, scene::PyContinuousScene25d, side_name, to_py};
use crate::{
    electrostatic_2d::array2,
    fields::{class_repr, float_repr, set_fields},
    value_err,
};

/// Nodes in a uniform grid.
#[pyclass(name = "Grid", module = "em_lab.electrothermal_25d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyGrid {
    pub(crate) inner: Grid,
}

#[pymethods]
impl PyGrid {
    #[getter]
    fn origin(&self) -> Point {
        self.inner.origin.into()
    }

    #[getter]
    fn cell_m(&self) -> f64 {
        self.inner.cell_m
    }

    #[getter]
    fn nx(&self) -> usize {
        self.inner.nx
    }

    #[getter]
    fn ny(&self) -> usize {
        self.inner.ny
    }

    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        (0..self.inner.nx).map(|i| self.inner.x(i)).collect::<Vec<_>>().into_pyarray(py)
    }

    #[getter]
    fn y<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        (0..self.inner.ny).map(|j| self.inner.y(j)).collect::<Vec<_>>().into_pyarray(py)
    }

    fn position(&self, node: (usize, usize)) -> PyResult<Point> {
        Ok(self.inner.position(node_at(&self.inner, node)?).into())
    }

    fn nearest(&self, point: Point) -> (usize, usize) {
        let node = self.inner.nearest(point.into());
        (node / self.inner.nx, node % self.inner.nx)
    }

    fn __repr__(&self) -> String {
        format!("Grid({} x {} nodes, {:?} m apart)", self.inner.nx, self.inner.ny, self.inner.cell_m)
    }
}

/// An array over a grid that is made when it is asked for first, and kept.
struct Lazy<T>(PyOnceLock<Py<PyArray2<T>>>);

impl<T: Element> Lazy<T> {
    fn new() -> Self {
        Self(PyOnceLock::new())
    }

    fn get<'py>(&self, py: Python<'py>, grid: &Grid, values: impl FnOnce() -> Vec<T>) -> Bound<'py, PyArray2<T>> {
        self.0.get_or_init(py, || array2(py, grid.ny, grid.nx, values()).unbind()).bind(py).clone()
    }
}

/// What has [`SheetMap`]s, which are too large to copy for Python.
pub(crate) trait HasSheets: Send + Sync {
    fn sheet(&self, index: usize) -> &SheetMap;
}

impl HasSheets for Vec<SheetMap> {
    fn sheet(&self, index: usize) -> &SheetMap {
        &self[index]
    }
}

impl HasSheets for Solution25d {
    fn sheet(&self, index: usize) -> &SheetMap {
        &self.sheets[index]
    }
}

/// The first `names.len()` sheets of `of`, each with the name of its net.
pub(crate) fn sheet_maps(py: Python<'_>, of: Arc<dyn HasSheets>, names: Vec<String>) -> PyResult<Vec<Py<PySheetMap>>> {
    let map = |(index, net)| Py::new(py, PySheetMap::new(of.clone(), index, net));
    names.into_iter().enumerate().map(map).collect()
}

/// The resistors of a sheet along one axis.
#[pyclass(name = "Resistors", module = "em_lab.electrothermal_25d", frozen, get_all)]
pub struct PyResistors {
    resistance_ohm: Py<PyArray2<f32>>,
    current_a: Py<PyArray2<f32>>,
    covered: Py<PyArray2<f32>>,
}

/// One resistor of a sheet.
#[pyclass(name = "Resistor", module = "em_lab.electrothermal_25d", frozen, get_all)]
pub struct PyResistor {
    nodes: ((usize, usize), (usize, usize)),
    resistance_ohm: f64,
    current_a: f64,
    covered: f64,
    width_m: f64,
    drop_v: f64,
    power_w: f64,
}

#[pymethods]
impl PyResistor {
    fn __repr__(&self) -> String {
        let fields = [
            ("resistance_ohm", float_repr(self.resistance_ohm)),
            ("current_a", float_repr(self.current_a)),
            ("width_m", float_repr(self.width_m)),
        ];
        class_repr("Resistor", &fields)
    }
}

/// What the nodes of a pad or a barrel are joined by.
#[pyclass(name = "JoinedBy", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyJoinedBy {
    kind: &'static str,
    index: usize,
    side: Option<&'static str>,
}

impl From<JoinedBy> for PyJoinedBy {
    fn from(by: JoinedBy) -> Self {
        let (kind, index, side) = match by {
            JoinedBy::Port(id, side) => ("port", id.index(), Some(side_name(side))),
            JoinedBy::Resistor(id) => ("resistor", id.index(), None),
            JoinedBy::Barrel(id) => ("barrel", id.index(), None),
        };
        Self { kind, index, side }
    }
}

#[pymethods]
impl PyJoinedBy {
    fn __repr__(&self) -> String {
        let side = self.side.map_or_else(String::new, |side| format!(", side='{side}'"));
        format!("JoinedBy(kind='{}', index={}{side})", self.kind, self.index)
    }
}

/// One net on one sheet.
#[pyclass(name = "SheetMap", module = "em_lab.electrothermal_25d", frozen)]
pub struct PySheetMap {
    of: Arc<dyn HasSheets>,
    index: usize,
    net: String,
    voltage_v: Lazy<f32>,
    current_density_a_m2: Lazy<f32>,
    copper_share: Lazy<f32>,
    is_joined: Lazy<bool>,
    resistors: PyOnceLock<(Py<PyResistors>, Py<PyResistors>)>,
}

impl PySheetMap {
    fn new(of: Arc<dyn HasSheets>, index: usize, net: String) -> Self {
        Self {
            of,
            index,
            net,
            voltage_v: Lazy::new(),
            current_density_a_m2: Lazy::new(),
            copper_share: Lazy::new(),
            is_joined: Lazy::new(),
            resistors: PyOnceLock::new(),
        }
    }

    fn map(&self) -> &SheetMap {
        self.of.sheet(self.index)
    }
}

#[pymethods]
impl PySheetMap {
    #[getter]
    fn layer(&self) -> usize {
        self.map().layer.index()
    }

    #[getter]
    fn net(&self) -> &str {
        &self.net
    }

    #[getter]
    fn grid(&self) -> PyGrid {
        PyGrid { inner: self.map().grid }
    }

    #[getter]
    fn voltage_v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let map = self.map();
        self.voltage_v.get(py, &map.grid, || map.voltage_v.clone())
    }

    #[getter]
    fn current_density_a_m2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let map = self.map();
        self.current_density_a_m2.get(py, &map.grid, || map.current_density_a_m2.clone())
    }

    #[getter]
    fn copper_share<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let map = self.map();
        self.copper_share.get(py, &map.grid, || map.copper_share())
    }

    #[getter]
    fn is_joined<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<bool>> {
        let map = self.map();
        let values = || {
            let mut is_joined = vec![false; map.nodes()];
            map.joined.iter().for_each(|&(node, _)| is_joined[node as usize] = true);
            is_joined
        };
        self.is_joined.get(py, &map.grid, values)
    }

    #[getter]
    fn resistors(&self, py: Python<'_>) -> PyResult<(Py<PyResistors>, Py<PyResistors>)> {
        let map = self.map();
        let array = |values: Vec<f32>| array2(py, map.grid.ny, map.grid.nx, values).unbind();
        let of_axis = |axis: usize| {
            let of = &map.resistors[axis];
            let resistors = PyResistors {
                resistance_ohm: array(of.resistance_ohm.clone()),
                current_a: array(of.current_a.clone()),
                covered: array(of.covered.iter().map(|&share| f32::from(share) / 255.0).collect()),
            };
            Py::new(py, resistors)
        };
        let (x, y) = self.resistors.get_or_try_init(py, || Ok::<_, PyErr>((of_axis(0)?, of_axis(1)?)))?;
        Ok((x.clone_ref(py), y.clone_ref(py)))
    }

    fn resistor(&self, node: (usize, usize), axis: &str) -> PyResult<Option<PyResistor>> {
        let map = self.map();
        let is_y = match axis {
            "x" => false,
            "y" => true,
            _ => return Err(value_err(format!("Invalid axis '{axis}': expected 'x' or 'y'"))),
        };
        let found = map.resistor(node_at(&map.grid, node)?, is_y);
        let to_py = |resistor: Resistor| PyResistor {
            nodes: resistor.nodes.map(|node| (node / map.grid.nx, node % map.grid.nx)).into(),
            resistance_ohm: resistor.resistance_ohm,
            current_a: resistor.current_a,
            covered: resistor.covered,
            width_m: resistor.width_m,
            drop_v: resistor.drop_v(),
            power_w: resistor.power_w(),
        };
        Ok(found.map(to_py))
    }

    fn joined_by(&self, node: (usize, usize)) -> PyResult<Option<PyJoinedBy>> {
        Ok(self.map().joined_by(node_at(&self.map().grid, node)?).map(Into::into))
    }

    #[getter]
    fn network_size(&self) -> (usize, usize) {
        self.map().size().into()
    }

    #[pyo3(signature = (cells, least_w = 0.0))]
    fn narrow_w(&self, py: Python<'_>, cells: f64, least_w: f64) -> f64 {
        py.detach(|| self.map().narrow_w(cells, least_w))
    }

    fn __repr__(&self) -> String {
        let Grid { nx, ny, .. } = self.map().grid;
        format!("SheetMap(layer={}, net={:?}, {nx} x {ny} nodes)", self.layer(), self.net)
    }
}

type Three<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>);

fn three<'py>(py: Python<'py>, grid: &Grid, values: [Vec<f32>; 3]) -> Three<'py> {
    values.map(|values| array2(py, grid.ny, grid.nx, values)).into()
}

/// The network that heat flows in, on one sheet.
#[pyclass(name = "HeatSheet", module = "em_lab.electrothermal_25d", frozen)]
pub struct PyHeatSheet {
    inner: HeatSheet,
}

impl From<HeatSheet> for PyHeatSheet {
    fn from(inner: HeatSheet) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyHeatSheet {
    #[getter]
    fn layer(&self) -> usize {
        self.inner.layer.index()
    }

    #[getter]
    fn grid(&self) -> PyGrid {
        PyGrid { inner: self.inner.grid }
    }

    #[getter]
    fn is_there<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<bool>> {
        array2(py, self.inner.grid.ny, self.inner.grid.nx, self.inner.is_there.clone())
    }

    #[getter]
    fn resistance_k_w<'py>(&self, py: Python<'py>) -> Three<'py> {
        three(py, &self.inner.grid, self.inner.resistance_k_w.clone())
    }

    fn joined_by(&self, node: (usize, usize)) -> PyResult<Option<usize>> {
        Ok(self.inner.joined_by(node_at(&self.inner.grid, node)?).map(|barrel| barrel.index()))
    }

    #[pyo3(signature = (celsius, below = None))]
    fn heat_w<'py>(
        &self,
        py: Python<'py>,
        celsius: PyArrayLike2<'py, f32, AllowTypeChange>,
        below: Option<PyArrayLike2<'py, f32, AllowTypeChange>>,
    ) -> PyResult<Three<'py>> {
        let Grid { nx, ny, .. } = self.inner.grid;
        let values = |array: &PyArrayLike2<'py, f32, AllowTypeChange>| {
            let array = array.as_array();
            let is_valid = array.dim() == (ny, nx);
            // Row by row, however the array is stored
            is_valid.then(|| array.iter().copied().collect::<Vec<f32>>()).ok_or_else(|| {
                value_err(format!("the temperatures need the shape ({ny}, {nx}), not {:?}", array.dim()))
            })
        };
        let (celsius, below) = (values(&celsius)?, below.as_ref().map(values).transpose()?);
        Ok(three(py, &self.inner.grid, py.detach(|| self.inner.all_heat_w(&celsius, below.as_deref()))))
    }

    fn __repr__(&self) -> String {
        format!("HeatSheet(layer={}, {} x {} nodes)", self.layer(), self.inner.grid.nx, self.inner.grid.ny)
    }
}

/// Where the cells are too large to show a gap within a net.
#[pyclass(name = "BridgedGap", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyBridgedGap {
    pub(crate) layer: usize,
    pub(crate) net: String,
    pub(crate) position_m: Point,
    pub(crate) length_m: f64,
}

#[pymethods]
impl PyBridgedGap {
    fn __repr__(&self) -> String {
        class_repr(
            "BridgedGap",
            &[
                ("layer", self.layer.to_string()),
                ("net", format!("{:?}", self.net)),
                ("position_m", format!("{:?}", self.position_m)),
                ("length_m", float_repr(self.length_m)),
            ],
        )
    }
}

/// How large the cells are.
#[pyclass(name = "Mesher25d", module = "em_lab.electrothermal_25d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyMesher25d {
    pub(crate) inner: Mesher25d,
}

impl PyMesher25d {
    fn changed(mut inner: Mesher25d, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        set_fields(function, fields, |name, value| {
            match name {
                "current_cell_m" => inner.current_cell_m = value.extract()?,
                "heat_cell_m" => inner.heat_cell_m = value.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        Ok(Self { inner })
    }
}

#[pymethods]
impl PyMesher25d {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(Mesher25d::default(), "Mesher25d", fields)
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(self.inner, "replace", changes)
    }

    #[getter]
    fn current_cell_m(&self) -> f64 {
        self.inner.current_cell_m
    }

    #[getter]
    fn heat_cell_m(&self) -> Option<f64> {
        self.inner.heat_cell_m
    }

    fn mesh(&self, py: Python<'_>, scene: &PyContinuousScene25d) -> PyResult<PyDiscreteScene25d> {
        let mesh = py.detach(|| self.inner.mesh(&scene.inner)).map_err(to_py)?;
        Ok(PyDiscreteScene25d { inner: Arc::new(mesh) })
    }

    fn bridged_gaps(&self, py: Python<'_>, scene: &PyContinuousScene25d) -> PyResult<Vec<PyBridgedGap>> {
        let gaps = py.detach(|| self.inner.bridged_gaps(&scene.inner)).map_err(to_py)?;
        let gap = |gap: BridgedGap| PyBridgedGap {
            layer: gap.layer.index(),
            net: scene.inner.nets()[gap.net.index()].clone(),
            position_m: gap.position_m.into(),
            length_m: gap.length_m,
        };
        Ok(gaps.into_iter().map(gap).collect())
    }

    fn __repr__(&self) -> String {
        let fields = [
            ("current_cell_m", float_repr(self.inner.current_cell_m)),
            ("heat_cell_m", float_repr(self.inner.heat_cell_m)),
        ];
        class_repr("Mesher25d", &fields)
    }
}

/// A scene as two networks of resistors.
#[pyclass(name = "DiscreteScene25d", module = "em_lab.electrothermal_25d", frozen)]
pub struct PyDiscreteScene25d {
    pub(super) inner: Arc<DiscreteScene25d>,
}

#[pymethods]
impl PyDiscreteScene25d {
    #[getter]
    fn scene(&self) -> PyContinuousScene25d {
        PyContinuousScene25d { inner: self.inner.scene().clone() }
    }

    #[getter]
    fn current_network_size(&self) -> Option<(usize, usize)> {
        self.inner.electrical.as_ref().map(|mesh| mesh.size().into())
    }

    #[getter]
    fn heat_network_size(&self) -> Option<(usize, usize)> {
        self.inner.thermal.as_ref().map(|mesh| mesh.size().into())
    }

    fn sheets_at_rest(&self, py: Python<'_>) -> PyResult<Vec<Py<PySheetMap>>> {
        let sheets = py.detach(|| self.inner.sheets_at_rest());
        let nets = self.inner.scene().nets();
        let names = sheets.iter().map(|sheet| nets[sheet.net.index()].clone()).collect();
        sheet_maps(py, Arc::new(sheets), names)
    }

    fn heat_sheets(&self, py: Python<'_>) -> Vec<PyHeatSheet> {
        let sheets = py.detach(|| self.inner.thermal.as_ref().map(|mesh| mesh.sheets()));
        sheets.into_iter().flatten().map(Into::into).collect()
    }

    fn __repr__(&self) -> String {
        let size = |size: Option<(usize, usize)>| size.map_or_else(|| "None".to_owned(), |size| format!("{size:?}"));
        let fields = [
            ("current_network_size", size(self.current_network_size())),
            ("heat_network_size", size(self.heat_network_size())),
        ];
        class_repr("DiscreteScene25d", &fields)
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGrid>()?;
    m.add_class::<PyResistors>()?;
    m.add_class::<PyResistor>()?;
    m.add_class::<PyJoinedBy>()?;
    m.add_class::<PySheetMap>()?;
    m.add_class::<PyHeatSheet>()?;
    m.add_class::<PyBridgedGap>()?;
    m.add_class::<PyMesher25d>()?;
    m.add_class::<PyDiscreteScene25d>()
}
