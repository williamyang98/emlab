//! `em_lab.board_power`: what happens to a board when current flows through it.
//!
//! Rows of the stackup are `layer` in Python, as in `em_lab.pcb_import`. The maps, the meshes and the scene are those of
//! `em_lab.electrothermal_25d`.

use std::sync::Arc;

use board_power::{
    BoardScene, CopperUse, Feed, HeatConfig, HeatResults, HeatSource, Limits, PartResult, PinResult, Place, Port, PortResult,
    PowerBalance, PowerConfig, PowerError, PowerMesh, PowerResults, Problem, SeriesPart, SheetMap, SideResult, ViaResult,
};
use electrothermal_25d::{Grid, Solution25d};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyDict};

use crate::{
    electrothermal_25d::{
        HasSheets, PyBridgedGap, PyContinuousScene25d, PyDrive, PyHeatSheet, PyHottest, PyMesher25d, PyOperatingPoint,
        PySheetMap, PySolution25d, PySolvedBy, PyStretch, PyTemperatureMap, checked, method_from_py, method_repr, method_to_py,
        sheet_maps,
    },
    fields::{class_repr, float_repr, set_fields},
    pcb_import::PyPcbBoard,
    value_err,
};

type Point = (f64, f64);

fn to_py(err: PowerError) -> PyErr {
    match err {
        PowerError::Solver(electrothermal_25d::ElectrothermalError::Unsolved(_)) => PyRuntimeError::new_err(err.to_string()),
        other => value_err(other.to_string()),
    }
}

/// A place where current enters or leaves the copper.
#[pyclass(name = "Place", module = "em_lab.board_power", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPlace {
    inner: Place,
}

#[pymethods]
impl PyPlace {
    #[staticmethod]
    fn pin(name: String) -> Self {
        Self { inner: Place::Pin(name) }
    }

    #[staticmethod]
    fn part(name: String) -> Self {
        Self { inner: Place::Part(name) }
    }

    #[staticmethod]
    #[pyo3(signature = (position_m, layer, diameter_m = 0.3e-3))]
    fn spot(position_m: Point, layer: usize, diameter_m: f64) -> Self {
        Self { inner: Place::Spot { position_m: position_m.into(), row: layer, diameter_m } }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            Place::Pin(_) => "pin",
            Place::Part(_) => "part",
            Place::Spot { .. } => "spot",
        }
    }

    #[getter]
    fn label(&self) -> String {
        self.inner.label()
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            Place::Pin(name) => format!("Place.pin({name:?})"),
            Place::Part(name) => format!("Place.part({name:?})"),
            Place::Spot { position_m: [x, y], row, diameter_m } => {
                format!("Place.spot(({x:?}, {y:?}), layer={row}, diameter_m={diameter_m:?})")
            }
        }
    }
}

/// A place, or the name of a pin.
#[derive(FromPyObject)]
enum PlaceArg {
    Place(PyPlace),
    Pin(String),
}

impl From<PlaceArg> for Place {
    fn from(place: PlaceArg) -> Self {
        match place {
            PlaceArg::Place(place) => place.inner,
            PlaceArg::Pin(name) => Self::Pin(name),
        }
    }
}

/// One side of a port.
#[derive(FromPyObject)]
enum PlacesArg {
    One(PlaceArg),
    Many(Vec<PlaceArg>),
}

impl From<PlacesArg> for Vec<Place> {
    fn from(places: PlacesArg) -> Self {
        match places {
            PlacesArg::One(place) => vec![place.into()],
            PlacesArg::Many(places) => places.into_iter().map(Into::into).collect(),
        }
    }
}

fn places(side: Option<PlacesArg>) -> Vec<Place> {
    side.map_or_else(Vec::new, Into::into)
}

fn places_to_py(places: &[Place]) -> Vec<PyPlace> {
    places.iter().map(|inner| PyPlace { inner: inner.clone() }).collect()
}

/// Something that current flows through outside of the board.
#[pyclass(name = "Port", module = "em_lab.board_power", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPort {
    inner: Port,
}

#[pymethods]
impl PyPort {
    #[new]
    #[pyo3(signature = (drive, plus, minus = None, *, heats_board = false))]
    fn new(drive: PyDrive, plus: PlacesArg, minus: Option<PlacesArg>, heats_board: bool) -> Self {
        Self { inner: Port { plus: plus.into(), minus: places(minus), drive: drive.inner, heats_board } }
    }

    #[staticmethod]
    #[pyo3(signature = (volts, plus, minus = None))]
    fn supply(volts: f64, plus: PlacesArg, minus: Option<PlacesArg>) -> Self {
        Self { inner: Port::supply(volts, Vec::from(plus), places(minus)) }
    }

    #[staticmethod]
    #[pyo3(signature = (amps, plus, minus = None, *, heats_board = false))]
    fn load(amps: f64, plus: PlacesArg, minus: Option<PlacesArg>, heats_board: bool) -> Self {
        Self { inner: Port { heats_board, ..Port::load(amps, Vec::from(plus), places(minus)) } }
    }

    #[getter]
    fn drive(&self) -> PyDrive {
        PyDrive { inner: self.inner.drive }
    }

    #[getter]
    fn plus(&self) -> Vec<PyPlace> {
        places_to_py(&self.inner.plus)
    }

    #[getter]
    fn minus(&self) -> Vec<PyPlace> {
        places_to_py(&self.inner.minus)
    }

    #[getter]
    fn heats_board(&self) -> bool {
        self.inner.heats_board
    }

    #[getter]
    fn label(&self) -> String {
        self.inner.label()
    }

    fn __repr__(&self) -> String {
        let side = |places: &[Place]| format!("{:?}", places.iter().map(Place::label).collect::<Vec<_>>());
        class_repr(
            "Port",
            &[
                ("drive", self.drive().__repr__()),
                ("plus", side(&self.inner.plus)),
                ("minus", side(&self.inner.minus)),
                ("heats_board", if self.inner.heats_board { "True" } else { "False" }.to_owned()),
            ],
        )
    }
}

/// A part that the current goes through.
#[pyclass(name = "SeriesPart", module = "em_lab.board_power", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PySeriesPart {
    inner: SeriesPart,
}

#[pymethods]
impl PySeriesPart {
    #[new]
    fn new(a: PlaceArg, b: PlaceArg, resistance_ohm: f64) -> Self {
        Self { inner: SeriesPart { ends: [a.into(), b.into()], resistance_ohm } }
    }

    #[getter]
    fn ends(&self) -> (PyPlace, PyPlace) {
        self.inner.ends.clone().map(|inner| PyPlace { inner }).into()
    }

    #[getter]
    fn resistance_ohm(&self) -> f64 {
        self.inner.resistance_ohm
    }

    fn __repr__(&self) -> String {
        let [a, b] = self.inner.ends.each_ref().map(Place::label);
        format!("SeriesPart({a:?}, {b:?}, {:?})", self.inner.resistance_ohm)
    }
}

/// A part that gives off heat of its own.
#[pyclass(name = "HeatSource", module = "em_lab.board_power", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyHeatSource {
    inner: HeatSource,
}

#[pymethods]
impl PyHeatSource {
    #[new]
    fn new(place: PlaceArg, power_w: f64) -> Self {
        Self { inner: HeatSource { place: place.into(), power_w } }
    }

    #[getter]
    fn place(&self) -> PyPlace {
        PyPlace { inner: self.inner.place.clone() }
    }

    #[getter]
    fn power_w(&self) -> f64 {
        self.inner.power_w
    }

    fn __repr__(&self) -> String {
        format!("HeatSource({}, {:?})", self.place().__repr__(), self.inner.power_w)
    }
}

/// How the board gets rid of its heat.
#[pyclass(name = "HeatConfig", module = "em_lab.board_power", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyHeatConfig {
    inner: HeatConfig,
}

impl PyHeatConfig {
    fn changed(mut inner: HeatConfig, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        set_fields(function, fields, |name, value| {
            match name {
                "ambient_c" => inner.ambient_c = value.extract()?,
                "to_air_w_m2k" => {
                    inner.to_air_w_m2k = match value.extract::<f64>() {
                        Ok(both) => [both; 2],
                        Err(_) => value.extract::<(f64, f64)>()?.into(),
                    }
                }
                "copper_w_mk" => inner.copper_w_mk = value.extract()?,
                "dielectric_w_mk" => inner.dielectric_w_mk = value.extract::<(f64, f64)>()?.into(),
                "cell_m" => inner.cell_m = value.extract()?,
                "sources" => {
                    inner.sources = value.extract::<Vec<PyHeatSource>>()?.into_iter().map(|source| source.inner).collect();
                }
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        Ok(Self { inner })
    }
}

#[pymethods]
impl PyHeatConfig {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(HeatConfig::default(), "HeatConfig", fields)
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(self.inner.clone(), "replace", changes)
    }

    #[getter]
    fn ambient_c(&self) -> f64 {
        self.inner.ambient_c
    }

    #[getter]
    fn to_air_w_m2k(&self) -> (f64, f64) {
        self.inner.to_air_w_m2k.into()
    }

    #[getter]
    fn copper_w_mk(&self) -> f64 {
        self.inner.copper_w_mk
    }

    #[getter]
    fn dielectric_w_mk(&self) -> (f64, f64) {
        self.inner.dielectric_w_mk.into()
    }

    #[getter]
    fn cell_m(&self) -> f64 {
        self.inner.cell_m
    }

    #[getter]
    fn sources(&self) -> Vec<PyHeatSource> {
        self.inner.sources.iter().map(|inner| PyHeatSource { inner: inner.clone() }).collect()
    }

    fn __repr__(&self) -> String {
        let sources: Vec<_> = self.sources().iter().map(PyHeatSource::__repr__).collect();
        class_repr(
            "HeatConfig",
            &[
                ("ambient_c", float_repr(self.inner.ambient_c)),
                ("to_air_w_m2k", format!("{:?}", self.to_air_w_m2k())),
                ("copper_w_mk", float_repr(self.inner.copper_w_mk)),
                ("dielectric_w_mk", format!("{:?}", self.dielectric_w_mk())),
                ("cell_m", float_repr(self.inner.cell_m)),
                ("sources", format!("[{}]", sources.join(", "))),
            ],
        )
    }
}

/// What the board may reach before it is a problem.
#[pyclass(name = "Limits", module = "em_lab.board_power", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyLimits {
    inner: Limits,
}

impl PyLimits {
    fn changed(mut inner: Limits, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        set_fields(function, fields, |name, value| {
            match name {
                "temperature_c" => inner.temperature_c = value.extract()?,
                "via_current_a" => inner.via_current_a = value.extract()?,
                "via_rise_k" => inner.via_rise_k = value.extract()?,
                "drop_v" => inner.drop_v = value.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        Ok(Self { inner })
    }
}

#[pymethods]
impl PyLimits {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(Limits::default(), "Limits", fields)
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(self.inner.clone(), "replace", changes)
    }

    #[getter]
    fn temperature_c(&self) -> f64 {
        self.inner.temperature_c
    }

    #[getter]
    fn via_current_a(&self) -> Option<f64> {
        self.inner.via_current_a
    }

    #[getter]
    fn via_rise_k(&self) -> f64 {
        self.inner.via_rise_k
    }

    #[getter]
    fn drop_v(&self) -> Option<f64> {
        self.inner.drop_v
    }

    fn __repr__(&self) -> String {
        class_repr(
            "Limits",
            &[
                ("temperature_c", float_repr(self.inner.temperature_c)),
                ("via_current_a", float_repr(self.inner.via_current_a)),
                ("via_rise_k", float_repr(self.inner.via_rise_k)),
                ("drop_v", float_repr(self.inner.drop_v)),
            ],
        )
    }
}

/// What is put on a board, how it is cooled, and what it may reach.
#[pyclass(name = "PowerConfig", module = "em_lab.board_power", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPowerConfig {
    inner: PowerConfig,
}

fn ports(ports: Vec<PyPort>) -> Vec<Port> {
    ports.into_iter().map(|port| port.inner).collect()
}

impl PyPowerConfig {
    fn changed(mut inner: PowerConfig, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        set_fields(function, fields, |name, value| {
            match name {
                "ports" => inner.ports = self::ports(value.extract()?),
                "parts" => inner.parts = value.extract::<Vec<PySeriesPart>>()?.into_iter().map(|part| part.inner).collect(),
                "cell_m" => inner.cell_m = value.extract()?,
                "plating_m" => inner.plating_m = value.extract()?,
                "has_soldered_pins" => inner.has_soldered_pins = value.extract()?,
                "heat" => inner.heat = value.extract::<Option<PyHeatConfig>>()?.map(|heat| heat.inner),
                "limits" => inner.limits = value.extract::<PyLimits>()?.inner,
                "method" => inner.method.always = method_from_py(value.extract::<Option<String>>()?.as_deref())?,
                "multigrid_from" => inner.method.multigrid_from = value.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        inner.validate().map_err(to_py)?;
        Ok(Self { inner })
    }
}

#[pymethods]
impl PyPowerConfig {
    #[new]
    #[pyo3(signature = (ports, **fields))]
    fn new(ports: Vec<PyPort>, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(PowerConfig { ports: self::ports(ports), ..PowerConfig::default() }, "PowerConfig", fields)
    }

    #[staticmethod]
    #[pyo3(signature = (amps, start, end, **fields))]
    fn inject(amps: f64, start: PlaceArg, end: PlaceArg, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(PowerConfig::inject(amps, start.into(), end.into()), "inject", fields)
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(self.inner.clone(), "replace", changes)
    }

    #[getter]
    fn ports(&self) -> Vec<PyPort> {
        self.inner.ports.iter().map(|inner| PyPort { inner: inner.clone() }).collect()
    }

    #[getter]
    fn parts(&self) -> Vec<PySeriesPart> {
        self.inner.parts.iter().map(|inner| PySeriesPart { inner: inner.clone() }).collect()
    }

    #[getter]
    fn cell_m(&self) -> f64 {
        self.inner.cell_m
    }

    #[getter]
    fn plating_m(&self) -> f64 {
        self.inner.plating_m
    }

    #[getter]
    fn has_soldered_pins(&self) -> bool {
        self.inner.has_soldered_pins
    }

    #[getter]
    fn heat(&self) -> Option<PyHeatConfig> {
        self.inner.heat.clone().map(|inner| PyHeatConfig { inner })
    }

    #[getter]
    fn limits(&self) -> PyLimits {
        PyLimits { inner: self.inner.limits.clone() }
    }

    #[getter]
    fn method(&self) -> Option<&'static str> {
        method_to_py(self.inner.method)
    }

    #[getter]
    fn multigrid_from(&self) -> usize {
        self.inner.method.multigrid_from
    }

    fn __repr__(&self) -> String {
        let list = |items: Vec<String>| format!("[{}]", items.join(", "));
        class_repr(
            "PowerConfig",
            &[
                ("ports", list(self.ports().iter().map(PyPort::__repr__).collect())),
                ("parts", list(self.parts().iter().map(PySeriesPart::__repr__).collect())),
                ("cell_m", float_repr(self.inner.cell_m)),
                ("plating_m", float_repr(self.inner.plating_m)),
                ("has_soldered_pins", if self.inner.has_soldered_pins { "True" } else { "False" }.to_owned()),
                ("heat", self.heat().map_or_else(|| "None".to_owned(), |heat| heat.__repr__())),
                ("limits", self.limits().__repr__()),
                ("method", method_repr(self.inner.method)),
                ("multigrid_from", self.inner.method.multigrid_from.to_string()),
            ],
        )
    }
}

/// A board and what is put on it, as the solver takes them.
#[pyclass(name = "BoardScene", module = "em_lab.board_power", get_all)]
pub struct PyBoardScene {
    /// Shared with Python, so that it can be changed in place.
    #[pyo3(set)]
    scene: Py<PyContinuousScene25d>,
    #[pyo3(set)]
    point: Py<PyOperatingPoint>,
    drills: Vec<usize>,
    fed_by: Vec<Option<usize>>,
}

impl PyBoardScene {
    fn new(py: Python<'_>, BoardScene { scene, point, drills, fed_by }: BoardScene) -> PyResult<Self> {
        Ok(Self {
            scene: Py::new(py, PyContinuousScene25d { inner: scene })?,
            point: Py::new(py, PyOperatingPoint { inner: point })?,
            drills,
            fed_by,
        })
    }

    /// As it is now, if `config` can be what it was made from.
    fn of(&self, py: Python<'_>, config: &PowerConfig) -> PyResult<BoardScene> {
        let scene = self.scene.try_borrow(py)?.inner.clone();
        let (ports, parts) = (config.ports.len(), config.parts.len());
        if self.fed_by.len() != ports || scene.ports().len() < ports || scene.resistors().len() < parts {
            return Err(value_err("the scene was made from a config with other ports or parts"));
        }
        let point = self.point.get().inner.clone();
        Ok(BoardScene { scene, point, drills: self.drills.clone(), fed_by: self.fed_by.clone() })
    }
}

#[pymethods]
impl PyBoardScene {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let scene = self.scene.bind(py).repr()?;
        Ok(format!("BoardScene({scene}, {})", self.point.get().inner.drives.len()))
    }
}

/// One side of a port, or a pin of it.
#[pyclass(name = "PinResult", module = "em_lab.board_power", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyPinResult {
    label: String,
    current_a: f64,
}

impl From<&PinResult> for PyPinResult {
    fn from(pin: &PinResult) -> Self {
        Self { label: pin.label.clone(), current_a: pin.current_a }
    }
}

#[pymethods]
impl PyPinResult {
    fn __repr__(&self) -> String {
        class_repr("PinResult", &[("label", format!("{:?}", self.label)), ("current_a", float_repr(self.current_a))])
    }
}

#[pyclass(name = "SideResult", module = "em_lab.board_power", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PySideResult {
    net: String,
    voltage_v: f64,
    pins: Vec<PyPinResult>,
}

impl From<&SideResult> for PySideResult {
    fn from(side: &SideResult) -> Self {
        Self { net: side.net.clone(), voltage_v: side.voltage_v, pins: side.pins.iter().map(Into::into).collect() }
    }
}

/// What is lost between a supply and a load.
#[pyclass(name = "Feed", module = "em_lab.board_power", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyFeed {
    supply: usize,
    supply_v: f64,
    lost_out_v: f64,
    lost_back_v: f64,
    lost_v: f64,
}

impl From<&Feed> for PyFeed {
    fn from(feed: &Feed) -> Self {
        let &Feed { supply, supply_v, lost_out_v, lost_back_v } = feed;
        Self { supply, supply_v, lost_out_v, lost_back_v, lost_v: feed.lost_v() }
    }
}

#[pymethods]
impl PyFeed {
    fn __repr__(&self) -> String {
        class_repr(
            "Feed",
            &[
                ("supply", self.supply.to_string()),
                ("supply_v", float_repr(self.supply_v)),
                ("lost_out_v", float_repr(self.lost_out_v)),
                ("lost_back_v", float_repr(self.lost_back_v)),
            ],
        )
    }
}

#[pyclass(name = "PortResult", module = "em_lab.board_power", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyPortResult {
    label: String,
    voltage_v: f64,
    current_a: f64,
    plus: PySideResult,
    minus: Option<PySideResult>,
    feed: Option<PyFeed>,
    heat_w: f64,
    busiest_pin: Option<PyPinResult>,
}

impl From<&PortResult> for PyPortResult {
    fn from(port: &PortResult) -> Self {
        Self {
            label: port.label.clone(),
            voltage_v: port.voltage_v,
            current_a: port.current_a,
            plus: (&port.plus).into(),
            minus: port.minus.as_ref().map(Into::into),
            feed: port.feed.as_ref().map(Into::into),
            heat_w: port.heat_w,
            busiest_pin: port.busiest_pin().map(Into::into),
        }
    }
}

#[pymethods]
impl PyPortResult {
    fn __repr__(&self) -> String {
        class_repr(
            "PortResult",
            &[
                ("label", format!("{:?}", self.label)),
                ("voltage_v", float_repr(self.voltage_v)),
                ("current_a", float_repr(self.current_a)),
                ("feed", self.feed.as_ref().map_or_else(|| "None".to_owned(), PyFeed::__repr__)),
            ],
        )
    }
}

/// A via that was solved.
#[pyclass(name = "ViaResult", module = "em_lab.board_power", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyViaResult {
    drill: Option<usize>,
    barrel: usize,
    net: String,
    position_m: Point,
    drill_diameter_m: f64,
    wall_share: f64,
    current_a: f64,
    limit_a: f64,
    power_w: f64,
    stretches: Vec<PyStretch>,
    temperature_c: Option<f64>,
}

impl From<&ViaResult> for PyViaResult {
    fn from(via: &ViaResult) -> Self {
        let stretch = |stretch: &board_power::ViaStretch| PyStretch {
            layers: stretch.rows.into(),
            resistance_ohm: stretch.resistance_ohm,
            current_a: stretch.current_a,
        };
        Self {
            drill: via.drill,
            barrel: via.barrel.index(),
            net: via.net.clone(),
            position_m: via.position_m.into(),
            drill_diameter_m: via.drill_diameter_m,
            wall_share: via.wall_share,
            current_a: via.current_a,
            limit_a: via.limit_a,
            power_w: via.power_w,
            stretches: via.stretches.iter().map(stretch).collect(),
            temperature_c: via.temperature_c,
        }
    }
}

#[pymethods]
impl PyViaResult {
    fn __repr__(&self) -> String {
        class_repr(
            "ViaResult",
            &[
                ("net", format!("{:?}", self.net)),
                ("position_m", format!("{:?}", self.position_m)),
                ("current_a", float_repr(self.current_a)),
                ("limit_a", float_repr(self.limit_a)),
            ],
        )
    }
}

#[pyclass(name = "PartResult", module = "em_lab.board_power", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyPartResult {
    current_a: f64,
    drop_v: f64,
    power_w: f64,
}

impl From<&PartResult> for PyPartResult {
    fn from(part: &PartResult) -> Self {
        let &PartResult { current_a, drop_v, power_w } = part;
        Self { current_a, drop_v, power_w }
    }
}

#[pymethods]
impl PyPartResult {
    fn __repr__(&self) -> String {
        let fields = [
            ("current_a", float_repr(self.current_a)),
            ("drop_v", float_repr(self.drop_v)),
            ("power_w", float_repr(self.power_w)),
        ];
        class_repr("PartResult", &fields)
    }
}

#[pyclass(name = "HeatResults", module = "em_lab.board_power", frozen, get_all)]
pub struct PyHeatResults {
    hottest: PyHottest,
    to_air_w: (f64, f64),
    layers: Vec<Py<PyTemperatureMap>>,
    rounds: usize,
}

impl PyHeatResults {
    fn new(py: Python<'_>, heat: &HeatResults) -> PyResult<Py<Self>> {
        let map = |map: &board_power::TemperatureMap| {
            let grid = Grid { origin: map.origin_m, cell_m: map.cell_m, nx: map.nx, ny: map.celsius.len() / map.nx };
            PyTemperatureMap::new(py, map.row, grid, &map.celsius, map.below.as_deref())
        };
        let hottest = heat.hottest;
        let results = Self {
            hottest: PyHottest { celsius: hottest.celsius, position_m: hottest.position_m.into(), layer: hottest.row },
            to_air_w: heat.to_air_w.into(),
            layers: heat.layers.iter().map(map).collect::<PyResult<_>>()?,
            rounds: heat.rounds,
        };
        Py::new(py, results)
    }
}

/// A limit that is broken.
#[pyclass(name = "Problem", module = "em_lab.board_power", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyProblem {
    kind: &'static str,
    message: String,
    value: Option<f64>,
    limit: Option<f64>,
}

impl From<&Problem> for PyProblem {
    fn from(problem: &Problem) -> Self {
        let (kind, numbers) = match problem {
            Problem::Runaway => ("runaway", None),
            Problem::TooHot { hottest, limit_c } => ("too_hot", Some((hottest.celsius, *limit_c))),
            Problem::ViaCurrent { via } => ("via_current", Some((via.current_a, via.limit_a))),
            Problem::Drop { drop_v, limit_v, .. } => ("drop", Some((*drop_v, *limit_v))),
            Problem::LoadDrop { feed, limit_v, .. } => ("load_drop", Some((feed.lost_v(), *limit_v))),
        };
        Self { kind, message: problem.to_string(), value: numbers.map(|(value, _)| value), limit: numbers.map(|(_, limit)| limit) }
    }
}

#[pymethods]
impl PyProblem {
    fn __str__(&self) -> &str {
        &self.message
    }

    fn __repr__(&self) -> String {
        class_repr("Problem", &[("kind", format!("'{}'", self.kind)), ("message", format!("{:?}", self.message))])
    }
}

/// Where the power comes from and where it goes.
#[pyclass(name = "PowerBalance", module = "em_lab.board_power", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyPowerBalance {
    given_w: f64,
    taken_w: f64,
    lost_w: f64,
    heat_w: f64,
    to_air_w: Option<f64>,
    power_error: f64,
    heat_error: Option<f64>,
}

impl From<PowerBalance> for PyPowerBalance {
    fn from(balance: PowerBalance) -> Self {
        let PowerBalance { given_w, taken_w, lost_w, heat_w, to_air_w } = balance;
        let (power_error, heat_error) = (balance.power_error(), balance.heat_error());
        Self { given_w, taken_w, lost_w, heat_w, to_air_w, power_error, heat_error }
    }
}

#[pymethods]
impl PyPowerBalance {
    fn __repr__(&self) -> String {
        class_repr(
            "PowerBalance",
            &[
                ("given_w", float_repr(self.given_w)),
                ("taken_w", float_repr(self.taken_w)),
                ("lost_w", float_repr(self.lost_w)),
                ("heat_w", float_repr(self.heat_w)),
                ("to_air_w", float_repr(self.to_air_w)),
            ],
        )
    }
}

/// What one net does on one layer.
#[pyclass(name = "CopperUse", module = "em_lab.board_power", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyCopperUse {
    net: String,
    layer: usize,
    power_w: f64,
    voltage_v: (f64, f64),
    density_a_m2: f64,
}

impl From<CopperUse> for PyCopperUse {
    fn from(copper: CopperUse) -> Self {
        let CopperUse { net, row, power_w, voltage_v, density_a_m2 } = copper;
        Self { net, layer: row, power_w, voltage_v: voltage_v.into(), density_a_m2 }
    }
}

#[pymethods]
impl PyCopperUse {
    fn __repr__(&self) -> String {
        class_repr(
            "CopperUse",
            &[
                ("net", format!("{:?}", self.net)),
                ("layer", self.layer.to_string()),
                ("power_w", float_repr(self.power_w)),
                ("voltage_v", format!("{:?}", self.voltage_v)),
                ("density_a_m2", float_repr(self.density_a_m2)),
            ],
        )
    }
}

impl HasSheets for PowerResults {
    fn sheet(&self, index: usize) -> &SheetMap {
        &self.layers[index].sheet
    }
}

impl HasSheets for PowerMesh {
    fn sheet(&self, index: usize) -> &SheetMap {
        &self.layers[index].sheet
    }
}

fn net_names(layers: &[board_power::LayerMap]) -> Vec<String> {
    layers.iter().map(|layer| layer.net.clone()).collect()
}

/// What happens to a board.
#[pyclass(name = "PowerResults", module = "em_lab.board_power", frozen)]
pub struct PyPowerResults {
    inner: Arc<PowerResults>,
    config: PowerConfig,
    layers: Vec<Py<PySheetMap>>,
    heat: Option<Py<PyHeatResults>>,
}

impl PyPowerResults {
    fn new(py: Python<'_>, config: PowerConfig, results: PowerResults) -> PyResult<Self> {
        let inner = Arc::new(results);
        let layers = sheet_maps(py, inner.clone(), net_names(&inner.layers))?;
        let heat = inner.heat.as_ref().map(|heat| PyHeatResults::new(py, heat)).transpose()?;
        Ok(Self { inner, config, layers, heat })
    }
}

#[pymethods]
impl PyPowerResults {
    #[getter]
    fn ports(&self) -> Vec<PyPortResult> {
        self.inner.ports.iter().map(Into::into).collect()
    }

    #[getter]
    fn loads(&self) -> Vec<PyPortResult> {
        self.inner.loads().map(|(port, _)| port.into()).collect()
    }

    #[getter]
    fn vias(&self) -> Vec<PyViaResult> {
        self.inner.vias.iter().map(Into::into).collect()
    }

    #[getter]
    fn parts(&self) -> Vec<PyPartResult> {
        self.inner.parts.iter().map(Into::into).collect()
    }

    #[getter]
    fn copper_w(&self) -> f64 {
        self.inner.copper_w
    }

    #[getter]
    fn vias_w(&self) -> f64 {
        self.inner.vias_w
    }

    #[getter]
    fn total_w(&self) -> f64 {
        self.inner.total_w()
    }

    #[getter]
    fn layers(&self, py: Python<'_>) -> Vec<Py<PySheetMap>> {
        self.layers.iter().map(|layer| layer.clone_ref(py)).collect()
    }

    #[getter]
    fn heat(&self, py: Python<'_>) -> Option<Py<PyHeatResults>> {
        self.heat.as_ref().map(|heat| heat.clone_ref(py))
    }

    #[getter]
    fn problems(&self) -> Vec<PyProblem> {
        self.inner.problems.iter().map(Into::into).collect()
    }

    #[getter]
    fn headroom(&self) -> Option<f64> {
        self.inner.headroom
    }

    #[getter]
    fn current_solved_by(&self) -> Option<PySolvedBy> {
        self.inner.current_solved_by.map(Into::into)
    }

    #[getter]
    fn heat_solved_by(&self) -> Option<PySolvedBy> {
        self.inner.heat_solved_by.map(Into::into)
    }

    #[getter]
    fn network_size(&self) -> (usize, usize) {
        self.inner.network_size().into()
    }

    #[pyo3(signature = (port = 0))]
    fn resistance_ohm(&self, port: usize) -> PyResult<f64> {
        Ok(self.inner.resistance_ohm(checked(port, self.inner.ports.len(), "port")?))
    }

    fn narrow_share(&self, py: Python<'_>, cells: f64) -> f64 {
        py.detach(|| self.inner.narrow_share(cells))
    }

    fn balance(&self) -> PyPowerBalance {
        self.inner.balance(&self.config).into()
    }

    fn copper_use(&self, py: Python<'_>) -> Vec<PyCopperUse> {
        py.detach(|| self.inner.copper_use()).into_iter().map(Into::into).collect()
    }

    fn __repr__(&self) -> String {
        let hottest = self.inner.heat.as_ref().map(|heat| heat.hottest.celsius);
        class_repr(
            "PowerResults",
            &[
                ("ports", self.inner.ports.len().to_string()),
                ("vias", self.inner.vias.len().to_string()),
                ("total_w", float_repr(self.inner.total_w())),
                ("hottest_c", float_repr(hottest)),
                ("problems", self.inner.problems.len().to_string()),
                ("headroom", float_repr(self.inner.headroom)),
            ],
        )
    }
}

/// The resistors that a board would be solved as.
#[pyclass(name = "PowerMesh", module = "em_lab.board_power", frozen)]
pub struct PyPowerMesh {
    inner: Arc<PowerMesh>,
    layers: Vec<Py<PySheetMap>>,
    heat: Option<Vec<Py<PyHeatSheet>>>,
}

impl PyPowerMesh {
    fn new(py: Python<'_>, mesh: PowerMesh) -> PyResult<Self> {
        let inner = Arc::new(mesh);
        let sheets = |heat: &board_power::HeatNetwork| {
            heat.layers.iter().map(|layer| Py::new(py, PyHeatSheet::from(layer.sheet.clone()))).collect::<PyResult<_>>()
        };
        let heat = inner.heat.as_ref().map(sheets).transpose()?;
        Ok(Self { layers: sheet_maps(py, inner.clone(), net_names(&inner.layers))?, heat, inner })
    }
}

#[pymethods]
impl PyPowerMesh {
    #[getter]
    fn layers(&self, py: Python<'_>) -> Vec<Py<PySheetMap>> {
        self.layers.iter().map(|layer| layer.clone_ref(py)).collect()
    }

    #[getter]
    fn heat(&self, py: Python<'_>) -> Option<Vec<Py<PyHeatSheet>>> {
        self.heat.as_ref().map(|heat| heat.iter().map(|sheet| sheet.clone_ref(py)).collect())
    }

    #[getter]
    fn current_unknowns(&self) -> Option<usize> {
        self.inner.unknowns.current
    }

    #[getter]
    fn heat_unknowns(&self) -> Option<usize> {
        self.inner.unknowns.heat
    }

    #[getter]
    fn gaps(&self) -> Vec<PyBridgedGap> {
        let gap = |gap: &board_power::Gap| PyBridgedGap {
            layer: gap.row,
            net: gap.net.clone(),
            position_m: gap.position_m.into(),
            length_m: gap.length_m,
        };
        self.inner.gaps.iter().map(gap).collect()
    }

    #[getter]
    fn network_size(&self) -> (usize, usize) {
        self.inner.network_size().into()
    }

    #[getter]
    fn heat_network_size(&self) -> Option<(usize, usize)> {
        self.inner.heat.as_ref().map(|heat| heat.size.into())
    }

    fn __repr__(&self) -> String {
        let fields = [
            ("layers", self.layers.len().to_string()),
            ("gaps", self.inner.gaps.len().to_string()),
            ("network_size", format!("{:?}", self.network_size())),
        ];
        class_repr("PowerMesh", &fields)
    }
}

/// The scene that `mesh` and `solve` use.
#[pyfunction]
fn build(py: Python<'_>, board: &PyPcbBoard, config: &PyPowerConfig) -> PyResult<PyBoardScene> {
    let scene = py.detach(|| BoardScene::new(&board.inner, &config.inner)).map_err(to_py)?;
    PyBoardScene::new(py, scene)
}

/// The mesher that `mesh` and `solve` use.
#[pyfunction]
fn mesher(config: &PyPowerConfig) -> PyMesher25d {
    PyMesher25d { inner: config.inner.mesher() }
}

/// What the caller passed, or what the config leads to.
fn prepared(
    py: Python<'_>,
    board: &PyPcbBoard,
    config: &PyPowerConfig,
    scene: Option<&Bound<'_, PyBoardScene>>,
    mesher: Option<PyMesher25d>,
) -> PyResult<(BoardScene, electrothermal_25d::Mesher25d)> {
    let scene = match scene {
        Some(scene) => scene.try_borrow()?.of(py, &config.inner)?,
        None => py.detach(|| BoardScene::new(&board.inner, &config.inner)).map_err(to_py)?,
    };
    Ok((scene, mesher.map_or_else(|| config.inner.mesher(), |mesher| mesher.inner)))
}

/// The mesh that `solve` would use. Releases the GIL.
#[pyfunction]
#[pyo3(signature = (board, config, *, scene = None, mesher = None))]
fn mesh(
    py: Python<'_>,
    board: &PyPcbBoard,
    config: &PyPowerConfig,
    scene: Option<&Bound<'_, PyBoardScene>>,
    mesher: Option<PyMesher25d>,
) -> PyResult<PyPowerMesh> {
    let (scene, mesher) = prepared(py, board, config, scene, mesher)?;
    let mesh = py.detach(|| PowerMesh::new(&scene, &mesher, &mesher.mesh(&scene.scene)?)).map_err(to_py)?;
    PyPowerMesh::new(py, mesh)
}

/// All steps at once. Releases the GIL.
#[pyfunction]
#[pyo3(signature = (board, config, *, scene = None, mesher = None))]
fn solve(
    py: Python<'_>,
    board: &PyPcbBoard,
    config: &PyPowerConfig,
    scene: Option<&Bound<'_, PyBoardScene>>,
    mesher: Option<PyMesher25d>,
) -> PyResult<PyPowerResults> {
    let (scene, mesher) = prepared(py, board, config, scene, mesher)?;
    let solve = || {
        let solution = config.inner.solver(mesher.mesh(&scene.scene)?).solve(&scene.point)?;
        Ok::<_, PowerError>(PowerResults::new(&config.inner, &scene, solution))
    };
    PyPowerResults::new(py, config.inner.clone(), py.detach(solve).map_err(to_py)?)
}

/// What a solution of `scene` means for the board. Solves nothing.
#[pyfunction]
fn measure(
    py: Python<'_>,
    config: &PyPowerConfig,
    scene: &Bound<'_, PyBoardScene>,
    solution: &PySolution25d,
) -> PyResult<PyPowerResults> {
    let scene = scene.try_borrow()?.of(py, &config.inner)?;
    let solution: &Solution25d = &solution.inner;
    let sizes = [scene.scene.ports().len(), scene.scene.barrels().len(), scene.scene.resistors().len()];
    if sizes != [solution.ports.len(), solution.barrels.len(), solution.resistor_current_a.len()]
        || solution.sheets.iter().any(|sheet| sheet.net.index() >= scene.scene.nets().len())
    {
        return Err(value_err("the solution is of another scene"));
    }
    let results = py.detach(|| PowerResults::new(&config.inner, &scene, solution.clone()));
    PyPowerResults::new(py, config.inner.clone(), results)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPlace>()?;
    m.add_class::<PyPort>()?;
    m.add_class::<PySeriesPart>()?;
    m.add_class::<PyHeatSource>()?;
    m.add_class::<PyHeatConfig>()?;
    m.add_class::<PyLimits>()?;
    m.add_class::<PyPowerConfig>()?;
    m.add_class::<PyBoardScene>()?;
    m.add_class::<PyPinResult>()?;
    m.add_class::<PySideResult>()?;
    m.add_class::<PyFeed>()?;
    m.add_class::<PyPortResult>()?;
    m.add_class::<PyViaResult>()?;
    m.add_class::<PyPartResult>()?;
    m.add_class::<PyHeatResults>()?;
    m.add_class::<PyProblem>()?;
    m.add_class::<PyPowerBalance>()?;
    m.add_class::<PyCopperUse>()?;
    m.add_class::<PyPowerResults>()?;
    m.add_class::<PyPowerMesh>()?;
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(mesher, m)?)?;
    m.add_function(wrap_pyfunction!(mesh, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(measure, m)?)
}
