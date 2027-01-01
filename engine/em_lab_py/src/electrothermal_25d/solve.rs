//! What is done to a scene, and what comes of it.

use std::sync::{Arc, Mutex, PoisonError};

use electrothermal_25d::{
    BarrelState, Cooling, Differences, Drive, Grid, HeatSourceId, Hottest, Method, MethodChoice, OperatingPoint, PortId,
    PortState, SceneSolver25d, SideState, Solution25d, SolvedBy, Stretch,
};
use numpy::{IntoPyArray, PyArray2};
use pyo3::{
    prelude::*,
    types::{PyAny, PyDict},
};

use super::{
    Point, checked, layer_pair,
    mesh::{PyDiscreteScene25d, PyGrid, PySheetMap, sheet_maps},
    to_py,
};
use crate::{
    arrays::Reals,
    electrostatic_2d::array2,
    fields::{class_repr, float_repr, set_fields},
    value_err,
};

fn method_name(method: Method) -> &'static str {
    match method {
        Method::Direct => "direct",
        Method::Multigrid => "multigrid",
    }
}

/// `None` is automatic.
pub(crate) fn method_from_py(name: Option<&str>) -> PyResult<Option<Method>> {
    let find = |name: &str| {
        let found = Method::ALL.into_iter().find(|&method| method_name(method) == name);
        found.ok_or_else(|| value_err(format!("method is 'direct', 'multigrid' or None, not '{name}'")))
    };
    name.map(find).transpose()
}

pub(crate) fn method_to_py(choice: MethodChoice) -> Option<&'static str> {
    choice.always.map(method_name)
}

/// As Python writes it.
pub(crate) fn method_repr(choice: MethodChoice) -> String {
    method_to_py(choice).map_or_else(|| "None".to_owned(), |name| format!("'{name}'"))
}

/// How one of the two networks was solved.
#[pyclass(name = "SolvedBy", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PySolvedBy {
    method: &'static str,
    unknowns: usize,
    multigrid_from: Option<usize>,
    /// Why it is this method.
    reason: String,
}

impl From<SolvedBy> for PySolvedBy {
    fn from(by: SolvedBy) -> Self {
        Self { method: method_name(by.method), unknowns: by.unknowns, multigrid_from: by.multigrid_from, reason: by.reason() }
    }
}

#[pymethods]
impl PySolvedBy {
    fn __repr__(&self) -> String {
        let from = self.multigrid_from.map_or_else(|| "None".to_owned(), |from| from.to_string());
        let fields = [("method", format!("'{}'", self.method)), ("unknowns", self.unknowns.to_string()), ("multigrid_from", from)];
        class_repr("SolvedBy", &fields)
    }
}

/// The largest differences between two solutions.
#[pyclass(name = "Differences", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyDifferences {
    voltage_v: f64,
    current_a: f64,
    celsius: Option<f64>,
}

impl From<Differences> for PyDifferences {
    fn from(Differences { voltage_v, current_a, celsius }: Differences) -> Self {
        Self { voltage_v, current_a, celsius }
    }
}

#[pymethods]
impl PyDifferences {
    fn __repr__(&self) -> String {
        let fields = [
            ("voltage_v", float_repr(self.voltage_v)),
            ("current_a", float_repr(self.current_a)),
            ("celsius", float_repr(self.celsius)),
        ];
        class_repr("Differences", &fields)
    }
}

/// What is known about a port.
#[pyclass(name = "Drive", module = "em_lab.electrothermal_25d", frozen, eq, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyDrive {
    pub(crate) inner: Drive,
}

#[pymethods]
impl PyDrive {
    #[staticmethod]
    fn voltage(volts: f64) -> Self {
        Self { inner: Drive::Voltage(volts) }
    }

    #[staticmethod]
    fn current(amps: f64) -> Self {
        Self { inner: Drive::Current(amps) }
    }

    #[getter]
    fn volts(&self) -> Option<f64> {
        if let Drive::Voltage(volts) = self.inner { Some(volts) } else { None }
    }

    #[getter]
    fn amps(&self) -> Option<f64> {
        if let Drive::Current(amps) = self.inner { Some(amps) } else { None }
    }

    pub(crate) fn __repr__(&self) -> String {
        match self.inner {
            Drive::Voltage(volts) => format!("Drive.voltage({volts:?})"),
            Drive::Current(amps) => format!("Drive.current({amps:?})"),
        }
    }
}

/// One number for both faces, or that of the top and of the bottom.
#[derive(FromPyObject)]
pub(crate) enum BothFaces {
    Same(f64),
    Each(f64, f64),
}

impl From<BothFaces> for [f64; 2] {
    fn from(faces: BothFaces) -> Self {
        match faces {
            BothFaces::Same(both) => [both; 2],
            BothFaces::Each(top, bottom) => [top, bottom],
        }
    }
}

/// How heat gets from the two faces to the air.
#[pyclass(name = "Cooling", module = "em_lab.electrothermal_25d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyCooling {
    inner: Cooling,
}

#[pymethods]
impl PyCooling {
    #[new]
    #[pyo3(signature = (ambient_c = 25.0, to_air_w_m2k = None))]
    fn new(ambient_c: f64, to_air_w_m2k: Option<BothFaces>) -> Self {
        let still = Cooling::still_air(ambient_c);
        Self { inner: Cooling { to_air_w_m2k: to_air_w_m2k.map_or(still.to_air_w_m2k, Into::into), ..still } }
    }

    #[getter]
    fn ambient_c(&self) -> f64 {
        self.inner.ambient_c
    }

    #[getter]
    fn to_air_w_m2k(&self) -> (f64, f64) {
        self.inner.to_air_w_m2k.into()
    }

    fn __repr__(&self) -> String {
        let fields =
            [("ambient_c", float_repr(self.inner.ambient_c)), ("to_air_w_m2k", format!("{:?}", self.to_air_w_m2k()))];
        class_repr("Cooling", &fields)
    }
}

/// The currents and voltages on a scene, the heat of its parts, and how it is cooled.
#[pyclass(name = "OperatingPoint", module = "em_lab.electrothermal_25d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyOperatingPoint {
    pub(crate) inner: OperatingPoint,
}

/// In the order of the dict.
fn items<'py, T: FromPyObjectOwned<'py>>(of: &Bound<'py, PyAny>) -> PyResult<Vec<(u32, T)>> {
    let items = of.cast::<PyDict>()?.iter().map(|(key, value)| Ok((key.extract()?, value.extract().map_err(Into::into)?)));
    items.collect()
}

impl PyOperatingPoint {
    fn changed(mut inner: OperatingPoint, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        set_fields(function, fields, |name, value| {
            match name {
                "drives" => {
                    let drives = items::<PyDrive>(value)?;
                    inner.drives = drives.into_iter().map(|(port, drive)| (PortId(port), drive.inner)).collect();
                }
                "heat_w" => {
                    let heat = items::<f64>(value)?;
                    inner.heat_w = heat.into_iter().map(|(source, watts)| (HeatSourceId(source), watts)).collect();
                }
                "cooling" => inner.cooling = value.extract::<Option<PyCooling>>()?.map(|cooling| cooling.inner),
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        Ok(Self { inner })
    }
}

#[pymethods]
impl PyOperatingPoint {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(OperatingPoint::default(), "OperatingPoint", fields)
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(self.inner.clone(), "replace", changes)
    }

    #[getter]
    fn drives<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for &(port, inner) in &self.inner.drives {
            dict.set_item(port.index(), PyDrive { inner })?;
        }
        Ok(dict)
    }

    #[getter]
    fn heat_w<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for &(source, watts) in &self.inner.heat_w {
            dict.set_item(source.index(), watts)?;
        }
        Ok(dict)
    }

    #[getter]
    fn cooling(&self) -> Option<PyCooling> {
        self.inner.cooling.map(|inner| PyCooling { inner })
    }

    fn __repr__(&self) -> String {
        let drives = self.inner.drives.iter().map(|&(port, inner)| format!("{}: {}", port.index(), PyDrive { inner }.__repr__()));
        let heat = self.inner.heat_w.iter().map(|(source, watts)| format!("{}: {watts:?}", source.index()));
        let dict = |items: Vec<String>| format!("{{{}}}", items.join(", "));
        class_repr(
            "OperatingPoint",
            &[
                ("drives", dict(drives.collect())),
                ("heat_w", dict(heat.collect())),
                ("cooling", self.cooling().map_or_else(|| "None".to_owned(), |cooling| cooling.__repr__())),
            ],
        )
    }
}

/// One side of a port.
#[pyclass(name = "SideState", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PySideState {
    voltage_v: f64,
    contacts_a: Vec<f64>,
}

impl From<&SideState> for PySideState {
    fn from(side: &SideState) -> Self {
        Self { voltage_v: side.voltage_v, contacts_a: side.contacts_a.clone() }
    }
}

#[pyclass(name = "PortState", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyPortState {
    voltage_v: f64,
    current_a: f64,
    power_w: f64,
    plus: PySideState,
    minus: PySideState,
}

impl From<&PortState> for PyPortState {
    fn from(port: &PortState) -> Self {
        let &PortState { voltage_v, current_a, ref plus, ref minus } = port;
        Self { voltage_v, current_a, power_w: port.power_w(), plus: plus.into(), minus: minus.into() }
    }
}

#[pymethods]
impl PyPortState {
    fn __repr__(&self) -> String {
        class_repr("PortState", &[("voltage_v", float_repr(self.voltage_v)), ("current_a", float_repr(self.current_a))])
    }
}

/// The part of a barrel between two sheets.
#[pyclass(name = "Stretch", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyStretch {
    pub(crate) layers: (usize, usize),
    pub(crate) resistance_ohm: f64,
    pub(crate) current_a: f64,
}

impl From<&Stretch> for PyStretch {
    fn from(stretch: &Stretch) -> Self {
        let &Stretch { layers, resistance_ohm, current_a } = stretch;
        Self { layers: layer_pair(layers), resistance_ohm, current_a }
    }
}

#[pymethods]
impl PyStretch {
    fn __repr__(&self) -> String {
        class_repr(
            "Stretch",
            &[
                ("layers", format!("{:?}", self.layers)),
                ("resistance_ohm", float_repr(self.resistance_ohm)),
                ("current_a", float_repr(self.current_a)),
            ],
        )
    }
}

#[pyclass(name = "BarrelState", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyBarrelState {
    current_a: f64,
    power_w: f64,
    celsius: Option<f64>,
    stretches: Vec<PyStretch>,
}

impl From<&BarrelState> for PyBarrelState {
    fn from(barrel: &BarrelState) -> Self {
        Self {
            current_a: barrel.current_a(),
            power_w: barrel.power_w(),
            celsius: barrel.celsius,
            stretches: barrel.stretches.iter().map(Into::into).collect(),
        }
    }
}

#[pymethods]
impl PyBarrelState {
    fn __repr__(&self) -> String {
        let fields = [
            ("current_a", float_repr(self.current_a)),
            ("power_w", float_repr(self.power_w)),
            ("celsius", float_repr(self.celsius)),
        ];
        class_repr("BarrelState", &fields)
    }
}

#[pyclass(name = "Hottest", module = "em_lab.electrothermal_25d", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyHottest {
    pub(crate) celsius: f64,
    pub(crate) position_m: Point,
    pub(crate) layer: usize,
}

impl From<Hottest> for PyHottest {
    fn from(hottest: Hottest) -> Self {
        Self { celsius: hottest.celsius, position_m: hottest.position_m.into(), layer: hottest.layer.index() }
    }
}

#[pymethods]
impl PyHottest {
    fn __repr__(&self) -> String {
        class_repr(
            "Hottest",
            &[
                ("celsius", float_repr(self.celsius)),
                ("position_m", format!("{:?}", self.position_m)),
                ("layer", self.layer.to_string()),
            ],
        )
    }
}

/// The temperature of one sheet with the dielectric next to it.
#[pyclass(name = "TemperatureMap", module = "em_lab.electrothermal_25d", frozen, get_all)]
pub struct PyTemperatureMap {
    layer: usize,
    grid: PyGrid,
    celsius: Py<PyArray2<f32>>,
    below: Option<Py<PyArray2<f32>>>,
}

impl PyTemperatureMap {
    pub(crate) fn new(py: Python<'_>, layer: usize, grid: Grid, celsius: &[f32], below: Option<&[f32]>) -> PyResult<Py<Self>> {
        let array = |map: &[f32]| array2(py, grid.ny, grid.nx, map.to_vec()).unbind();
        let (celsius, below) = (array(celsius), below.map(array));
        Py::new(py, Self { layer, grid: PyGrid { inner: grid }, celsius, below })
    }
}

#[pymethods]
impl PyTemperatureMap {
    fn __repr__(&self) -> String {
        format!("TemperatureMap(layer={}, {} x {} nodes)", self.layer, self.grid.inner.nx, self.grid.inner.ny)
    }
}

#[pyclass(name = "Temperatures", module = "em_lab.electrothermal_25d", frozen, get_all)]
pub struct PyTemperatures {
    hottest: PyHottest,
    to_air_w: (f64, f64),
    layers: Vec<Py<PyTemperatureMap>>,
    rounds: usize,
    is_settled: bool,
}

/// What a solve gives.
#[pyclass(name = "Solution25d", module = "em_lab.electrothermal_25d", frozen)]
pub struct PySolution25d {
    pub(crate) inner: Arc<Solution25d>,
    sheets: Vec<Py<PySheetMap>>,
    temperatures: Option<Py<PyTemperatures>>,
}

impl PySolution25d {
    fn new(py: Python<'_>, solution: Solution25d, nets: &[String]) -> PyResult<Self> {
        let inner = Arc::new(solution);
        let names = inner.sheets.iter().map(|sheet| nets[sheet.net.index()].clone()).collect();
        let temperatures = inner.temperatures.as_ref().map(|of| {
            let map = |((layer, celsius), below): (&(electrothermal_25d::LayerId, Vec<f32>), &Option<Vec<f32>>)| {
                PyTemperatureMap::new(py, layer.index(), of.grid, celsius, below.as_deref())
            };
            let temperatures = PyTemperatures {
                hottest: of.hottest.into(),
                to_air_w: of.to_air_w.into(),
                layers: of.celsius.iter().zip(&of.below).map(map).collect::<PyResult<_>>()?,
                rounds: of.rounds,
                is_settled: of.is_settled,
            };
            Py::new(py, temperatures)
        });
        Ok(Self { sheets: sheet_maps(py, inner.clone(), names)?, temperatures: temperatures.transpose()?, inner })
    }

    fn port_id(&self, port: usize) -> PyResult<PortId> {
        Ok(PortId(checked(port, self.inner.ports.len(), "port")? as u32))
    }
}

#[pymethods]
impl PySolution25d {
    #[getter]
    fn ports(&self) -> Vec<PyPortState> {
        self.inner.ports.iter().map(Into::into).collect()
    }

    #[getter]
    fn barrels(&self) -> Vec<Option<PyBarrelState>> {
        self.inner.barrels.iter().map(|barrel| barrel.as_ref().map(Into::into)).collect()
    }

    #[getter]
    fn resistor_current_a(&self, py: Python<'_>) -> Reals {
        self.inner.resistor_current_a.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn sheets(&self, py: Python<'_>) -> Vec<Py<PySheetMap>> {
        self.sheets.iter().map(|sheet| sheet.clone_ref(py)).collect()
    }

    #[getter]
    fn sheets_w(&self) -> f64 {
        self.inner.sheets_w
    }

    #[getter]
    fn temperatures(&self, py: Python<'_>) -> Option<Py<PyTemperatures>> {
        self.temperatures.as_ref().map(|temperatures| temperatures.clone_ref(py))
    }

    #[getter]
    fn current_solved_by(&self) -> Option<PySolvedBy> {
        self.inner.current_solved_by.map(Into::into)
    }

    #[getter]
    fn heat_solved_by(&self) -> Option<PySolvedBy> {
        self.inner.heat_solved_by.map(Into::into)
    }

    fn differences(&self, py: Python<'_>, other: &Self) -> PyResult<PyDifferences> {
        let differences = py.detach(|| self.inner.differences(&other.inner));
        differences.map(Into::into).ok_or_else(|| value_err("the solutions are of different scenes or meshes"))
    }

    fn resistance_ohm(&self, port: usize) -> PyResult<f64> {
        Ok(self.inner.resistance_ohm(self.port_id(port)?))
    }

    fn narrow_share(&self, py: Python<'_>, cells: f64) -> f64 {
        py.detach(|| self.inner.narrow_share(cells))
    }

    fn __repr__(&self) -> String {
        let hottest = self.inner.temperatures.as_ref().map(|temperatures| temperatures.hottest.celsius);
        let fields = [
            ("ports", self.inner.ports.len().to_string()),
            ("sheets", self.inner.sheets.len().to_string()),
            ("sheets_w", float_repr(self.inner.sheets_w)),
            ("hottest_c", float_repr(hottest)),
        ];
        class_repr("Solution25d", &fields)
    }
}

/// A mesh with what it takes to solve its matrices.
#[pyclass(name = "SceneSolver25d", module = "em_lab.electrothermal_25d", frozen)]
pub struct PySceneSolver25d {
    inner: Mutex<SceneSolver25d>,
    method: MethodChoice,
    mesh: Py<PyDiscreteScene25d>,
}

#[pymethods]
impl PySceneSolver25d {
    #[new]
    #[pyo3(signature = (mesh, method = None, *, multigrid_from = None))]
    fn new(py: Python<'_>, mesh: Py<PyDiscreteScene25d>, method: Option<&str>, multigrid_from: Option<usize>) -> PyResult<Self> {
        let multigrid_from = multigrid_from.unwrap_or(MethodChoice::default().multigrid_from);
        let method = MethodChoice { always: method_from_py(method)?, multigrid_from };
        let discrete = mesh.get().inner.clone();
        let inner = py.detach(|| SceneSolver25d::new((*discrete).clone()).with_method(method));
        Ok(Self { inner: Mutex::new(inner), method, mesh })
    }

    #[getter]
    fn method(&self) -> Option<&'static str> {
        method_to_py(self.method)
    }

    #[getter]
    fn multigrid_from(&self) -> usize {
        self.method.multigrid_from
    }

    #[getter]
    fn mesh(&self, py: Python<'_>) -> Py<PyDiscreteScene25d> {
        self.mesh.clone_ref(py)
    }

    fn solve(&self, py: Python<'_>, point: &PyOperatingPoint) -> PyResult<PySolution25d> {
        let solve = || self.inner.lock().unwrap_or_else(PoisonError::into_inner).solve(&point.inner);
        let solution = py.detach(solve).map_err(to_py)?;
        PySolution25d::new(py, solution, self.mesh.get().inner.scene().nets())
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDrive>()?;
    m.add_class::<PyCooling>()?;
    m.add_class::<PyOperatingPoint>()?;
    m.add_class::<PySideState>()?;
    m.add_class::<PyPortState>()?;
    m.add_class::<PyStretch>()?;
    m.add_class::<PyBarrelState>()?;
    m.add_class::<PyHottest>()?;
    m.add_class::<PyTemperatureMap>()?;
    m.add_class::<PyTemperatures>()?;
    m.add_class::<PySolvedBy>()?;
    m.add_class::<PyDifferences>()?;
    m.add_class::<PySolution25d>()?;
    m.add_class::<PySceneSolver25d>()
}
