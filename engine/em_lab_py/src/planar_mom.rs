//! `em_lab.planar_mom`: what hatched planes do to a line, from the line and its board as flat sheets.

use gpu_common::profile_scope;
use numpy::{IntoPyArray, PyArray2, PyArrayMethods};
use planar_mom::{
    HatchEffect, ModeFactors, ModePictures, PlanarHatch, PlanarLayer, PlanarLine, PlanarSolve, SheetPlace, Strip,
};
use pyo3::{prelude::*, sync::PyOnceLock, types::PyDict};

use crate::{
    electrostatic_2d::array2,
    fields::{class_repr, float_repr, set_fields},
    value_err,
};

/// The bars of a hatched plane, with square openings between them.
#[pyclass(name = "PlanarHatch", module = "em_lab.planar_mom", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPlanarHatch {
    inner: PlanarHatch,
}

#[pymethods]
impl PyPlanarHatch {
    #[new]
    #[pyo3(signature = (bar_m, gap_m, angle_deg = 45.0, shift_m = 0.0, thickness_m = 0.0))]
    fn new(bar_m: f64, gap_m: f64, angle_deg: f64, shift_m: f64, thickness_m: f64) -> PyResult<Self> {
        if angle_deg != 0.0 && angle_deg != 45.0 {
            return Err(value_err(format!("angle_deg must be 0 or 45 (got {angle_deg})")));
        }
        Ok(Self { inner: PlanarHatch { bar_m, gap_m, is_diagonal: angle_deg == 45.0, shift_m, thickness_m } })
    }

    #[getter]
    fn bar_m(&self) -> f64 {
        self.inner.bar_m
    }

    #[getter]
    fn gap_m(&self) -> f64 {
        self.inner.gap_m
    }

    #[getter]
    fn angle_deg(&self) -> f64 {
        if self.inner.is_diagonal { 45.0 } else { 0.0 }
    }

    #[getter]
    fn shift_m(&self) -> f64 {
        self.inner.shift_m
    }

    /// Of its copper. Only the loss depends on it.
    #[getter]
    fn thickness_m(&self) -> f64 {
        self.inner.thickness_m
    }

    fn __repr__(&self) -> String {
        class_repr(
            "PlanarHatch",
            &[
                ("bar_m", float_repr(self.inner.bar_m)),
                ("gap_m", float_repr(self.inner.gap_m)),
                ("angle_deg", float_repr(self.angle_deg())),
                ("shift_m", float_repr(self.inner.shift_m)),
                ("thickness_m", float_repr(self.inner.thickness_m)),
            ],
        )
    }
}

/// One layer of the board, everywhere the same but for its copper.
#[pyclass(name = "PlanarLayer", module = "em_lab.planar_mom", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPlanarLayer {
    inner: PlanarLayer,
}

#[pymethods]
impl PyPlanarLayer {
    #[staticmethod]
    fn dielectric(thickness_m: f64, epsilon_r: f64) -> Self {
        Self { inner: PlanarLayer::Dielectric { thickness_m, epsilon_r } }
    }

    #[staticmethod]
    fn solid_plane() -> Self {
        Self { inner: PlanarLayer::SolidPlane }
    }

    #[staticmethod]
    fn hatched_plane(hatch: PyPlanarHatch) -> Self {
        Self { inner: PlanarLayer::HatchedPlane(hatch.inner) }
    }

    /// Where the `strips` of the line are.
    #[staticmethod]
    fn strips() -> Self {
        Self { inner: PlanarLayer::Strips }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            PlanarLayer::Dielectric { .. } => "dielectric",
            PlanarLayer::SolidPlane => "solid_plane",
            PlanarLayer::HatchedPlane(_) => "hatched_plane",
            PlanarLayer::Strips => "strips",
        }
    }

    /// Of a dielectric.
    #[getter]
    fn thickness_m(&self) -> Option<f64> {
        match self.inner {
            PlanarLayer::Dielectric { thickness_m, .. } => Some(thickness_m),
            _ => None,
        }
    }

    /// Of a dielectric.
    #[getter]
    fn epsilon_r(&self) -> Option<f64> {
        match self.inner {
            PlanarLayer::Dielectric { epsilon_r, .. } => Some(epsilon_r),
            _ => None,
        }
    }

    /// Of a hatched plane.
    #[getter]
    fn hatch(&self) -> Option<PyPlanarHatch> {
        match self.inner {
            PlanarLayer::HatchedPlane(inner) => Some(PyPlanarHatch { inner }),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        let inside = match self.inner {
            PlanarLayer::Dielectric { thickness_m, epsilon_r } => {
                format!("{}, {}", float_repr(thickness_m), float_repr(epsilon_r))
            }
            PlanarLayer::HatchedPlane(inner) => PyPlanarHatch { inner }.__repr__(),
            PlanarLayer::SolidPlane | PlanarLayer::Strips => String::new(),
        };
        format!("PlanarLayer.{}({inside})", self.kind())
    }
}

/// Straight copper on the layer of the traces. All of it but the traces is at ground.
#[pyclass(name = "Strip", module = "em_lab.planar_mom", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyStrip {
    inner: Strip,
}

#[pymethods]
impl PyStrip {
    #[new]
    #[pyo3(signature = (left_m, right_m, *, is_signal = false))]
    fn new(left_m: f64, right_m: f64, is_signal: bool) -> Self {
        Self { inner: Strip { y_m: [left_m, right_m], is_signal } }
    }

    #[getter]
    fn left_m(&self) -> f64 {
        self.inner.y_m[0]
    }

    #[getter]
    fn right_m(&self) -> f64 {
        self.inner.y_m[1]
    }

    #[getter]
    fn is_signal(&self) -> bool {
        self.inner.is_signal
    }

    fn __repr__(&self) -> String {
        let is_signal = if self.inner.is_signal { ", is_signal=True" } else { "" };
        format!("Strip({}, {}{is_signal})", float_repr(self.left_m()), float_repr(self.right_m()))
    }
}

/// By how much the capacitance and the inductance of a mode change.
#[pyclass(name = "ModeFactors", module = "em_lab.planar_mom", frozen, eq)]
#[derive(Clone, PartialEq)]
pub struct PyModeFactors {
    inner: ModeFactors,
}

#[pymethods]
impl PyModeFactors {
    #[getter]
    fn capacitance(&self) -> f64 {
        self.inner.capacitance
    }

    #[getter]
    fn inductance(&self) -> f64 {
        self.inner.inductance
    }

    #[getter]
    fn impedance(&self) -> f64 {
        self.inner.impedance()
    }

    #[getter]
    fn eps_eff(&self) -> f64 {
        self.inner.eps_eff()
    }

    fn __repr__(&self) -> String {
        let fields = [
            ("capacitance", float_repr(self.inner.capacitance)),
            ("inductance", float_repr(self.inner.inductance)),
        ];
        class_repr("ModeFactors", &fields)
    }
}

/// The line with its hatched planes, to the same line over solid ones.
#[pyclass(name = "HatchEffect", module = "em_lab.planar_mom", frozen)]
pub struct PyHatchEffect {
    pub(crate) inner: HatchEffect,
    /// Made when they are asked for.
    pictures: PyOnceLock<Py<PyHatchPictures>>,
}

impl From<HatchEffect> for PyHatchEffect {
    fn from(inner: HatchEffect) -> Self {
        Self { inner, pictures: PyOnceLock::new() }
    }
}

#[pymethods]
impl PyHatchEffect {
    /// Of a single trace, or of the odd mode of a pair.
    #[getter]
    fn signal(&self) -> PyModeFactors {
        PyModeFactors { inner: self.inner.signal }
    }

    /// Of the even mode of a pair.
    #[getter]
    fn even(&self) -> Option<PyModeFactors> {
        self.inner.even.map(|inner| PyModeFactors { inner })
    }

    /// How much more is lost in all copper by the current of `signal`. `None` if some copper has no thickness.
    #[getter]
    fn copper_loss(&self) -> Option<f64> {
        self.inner.copper_loss
    }

    /// The charge and the current that all of this comes from.
    #[getter]
    fn pictures(&self, py: Python<'_>) -> PyResult<Py<PyHatchPictures>> {
        let new = || {
            let mode = |pictures: &ModePictures| {
                let solve = |solve| Py::new(py, PyPlanarSolve::new(py, solve)?);
                Py::new(py, PyModePictures { hatched: solve(&pictures.hatched)?, solid: solve(&pictures.solid)? })
            };
            let pictures = &self.inner.pictures;
            let line = Py::new(py, PyPlanarLine { inner: pictures.line.clone() })?;
            let even = pictures.even.as_ref().map(mode).transpose()?;
            Py::new(py, PyHatchPictures { line, signal: mode(&pictures.signal)?, even })
        };
        self.pictures.get_or_try_init(py, new).map(|pictures| pictures.clone_ref(py))
    }

    fn __repr__(&self) -> String {
        let fields = [
            ("signal", self.signal().__repr__()),
            ("even", self.even().map_or_else(|| "None".to_owned(), |even| even.__repr__())),
            ("copper_loss", float_repr(self.inner.copper_loss)),
        ];
        class_repr("HatchEffect", &fields)
    }
}

/// Capacitance and inductance.
type Matrices<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);

/// A line whose copper is all flat sheets. Immutable.
#[pyclass(name = "PlanarLine", module = "em_lab.planar_mom", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPlanarLine {
    pub(crate) inner: PlanarLine,
}

impl PyPlanarLine {
    fn changed(mut inner: PlanarLine, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        set_fields(function, fields, |name, value| {
            match name {
                "layers" => {
                    let layers: Vec<PyPlanarLayer> = value.extract()?;
                    inner.layers = layers.into_iter().map(|layer| layer.inner).collect();
                }
                "strips" => {
                    let strips: Vec<PyStrip> = value.extract()?;
                    inner.strips = strips.into_iter().map(|strip| strip.inner).collect();
                }
                "plane_strips_m" => inner.plane_strips_m = value.extract()?,
                "strip_thickness_m" => inner.strip_thickness_m = value.extract()?,
                "cell_m" => inner.cell_m = value.extract()?,
                "width_m" => inner.width_m = value.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        inner.validate().map_err(value_err)?;
        Ok(Self { inner })
    }
}

#[pymethods]
impl PyPlanarLine {
    #[new]
    #[pyo3(signature = (layers, strips, **fields))]
    fn new(layers: Vec<PyPlanarLayer>, strips: Vec<PyStrip>, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let line = PlanarLine {
            layers: layers.into_iter().map(|layer| layer.inner).collect(),
            strips: strips.into_iter().map(|strip| strip.inner).collect(),
            plane_strips_m: Vec::new(),
            strip_thickness_m: 0.0,
            cell_m: None,
            width_m: None,
        };
        Self::changed(line, "PlanarLine", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(self.inner.clone(), "replace", changes)
    }

    fn with_solid_planes(&self) -> Self {
        Self { inner: self.inner.with_solid_planes() }
    }

    #[getter]
    fn layers(&self) -> Vec<PyPlanarLayer> {
        self.inner.layers.iter().map(|&inner| PyPlanarLayer { inner }).collect()
    }

    #[getter]
    fn strips(&self) -> Vec<PyStrip> {
        self.inner.strips.iter().map(|&inner| PyStrip { inner }).collect()
    }

    #[getter]
    fn plane_strips_m(&self) -> Vec<(f64, f64)> {
        self.inner.plane_strips_m.iter().map(|&[from, to]| (from, to)).collect()
    }

    #[getter]
    fn strip_thickness_m(&self) -> f64 {
        self.inner.strip_thickness_m
    }

    #[getter]
    fn cell_m(&self) -> Option<f64> {
        self.inner.cell_m
    }

    #[getter]
    fn width_m(&self) -> Option<f64> {
        self.inner.width_m
    }

    #[getter]
    fn is_hatched(&self) -> bool {
        self.inner.is_hatched()
    }

    /// What the hatched planes do to the line. Releases the GIL.
    fn hatch_effect(&self, py: Python<'_>) -> PyResult<PyHatchEffect> {
        let solve = || {
            profile_scope!("planar_mom::hatch_effect");
            self.inner.hatch_effect()
        };
        py.detach(solve).map(PyHatchEffect::from).map_err(value_err)
    }

    /// The capacitance (F/m) and inductance (H/m) of the traces over ground. Releases the GIL.
    fn matrices<'py>(&self, py: Python<'py>) -> PyResult<Matrices<'py>> {
        let matrices = py.detach(|| self.inner.matrices()).map_err(value_err)?;
        let array = |rows: Vec<Vec<f64>>| array2(py, rows.len(), rows.len(), rows.concat());
        Ok((array(matrices.capacitance), array(matrices.inductance)))
    }

    fn __repr__(&self) -> String {
        let list = |items: Vec<String>| format!("[{}]", items.join(", "));
        let fields = [
            ("layers", list(self.layers().iter().map(PyPlanarLayer::__repr__).collect())),
            ("strips", list(self.strips().iter().map(PyStrip::__repr__).collect())),
            ("plane_strips_m", format!("{:?}", self.plane_strips_m())),
            ("strip_thickness_m", float_repr(self.inner.strip_thickness_m)),
            ("cell_m", float_repr(self.inner.cell_m)),
            ("width_m", float_repr(self.inner.width_m)),
        ];
        class_repr("PlanarLine", &fields)
    }
}

/// One layer of copper from above. Cells are `[along the line, across it]`.
#[pyclass(name = "SheetPicture", module = "em_lab.planar_mom", frozen, get_all)]
pub struct PySheetPicture {
    /// `"plane_below"`, `"traces"` or `"plane_above"`.
    place: &'static str,
    copper: Py<PyArray2<f32>>,
    charge_c_per_m2: Py<PyArray2<f32>>,
    voltage_v: Py<PyArray2<f32>>,
    stream_a: Py<PyArray2<f32>>,
    current_a_per_m: Py<PyArray2<f32>>,
    flux_t: Py<PyArray2<f32>>,
}

/// The charge and the current of a line from above, in one mode.
#[pyclass(name = "PlanarSolve", module = "em_lab.planar_mom", frozen, get_all)]
pub struct PyPlanarSolve {
    period_m: f64,
    width_m: f64,
    sheets: Vec<Py<PySheetPicture>>,
    capacitance_f_per_m: f64,
    inductance_h_per_m: f64,
    charge_rounds: usize,
    current_rounds: usize,
}

impl PyPlanarSolve {
    fn new(py: Python<'_>, solve: &PlanarSolve) -> PyResult<Self> {
        let shape = [solve.nx, solve.ny];
        let picture = |values: Vec<f32>| Ok::<_, PyErr>(values.into_pyarray(py).reshape(shape)?.unbind());
        let sheets = solve.sheets.iter().map(|sheet| {
            let picture = PySheetPicture {
                place: match sheet.place {
                    SheetPlace::PlaneBelow => "plane_below",
                    SheetPlace::Traces => "traces",
                    SheetPlace::PlaneAbove => "plane_above",
                },
                copper: picture(sheet.copper.clone())?,
                charge_c_per_m2: picture(sheet.charge.clone())?,
                voltage_v: picture(sheet.voltage.clone())?,
                stream_a: picture(sheet.stream.clone())?,
                current_a_per_m: picture(solve.current(sheet))?,
                flux_t: picture(sheet.flux.clone())?,
            };
            Py::new(py, picture)
        });
        Ok(Self {
            period_m: solve.period_m,
            width_m: solve.width_m,
            sheets: sheets.collect::<PyResult<_>>()?,
            capacitance_f_per_m: solve.capacitance,
            inductance_h_per_m: solve.inductance,
            charge_rounds: solve.charge_rounds,
            current_rounds: solve.current_rounds,
        })
    }
}

/// A line with hatched planes, and the same line with solid ones.
#[pyclass(name = "ModePictures", module = "em_lab.planar_mom", frozen, get_all)]
pub struct PyModePictures {
    hatched: Py<PyPlanarSolve>,
    solid: Py<PyPlanarSolve>,
}

/// What each mode of a line with hatched planes looks like from above.
#[pyclass(name = "HatchPictures", module = "em_lab.planar_mom", frozen, get_all)]
pub struct PyHatchPictures {
    line: Py<PyPlanarLine>,
    signal: Py<PyModePictures>,
    even: Option<Py<PyModePictures>>,
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPlanarHatch>()?;
    m.add_class::<PyPlanarLayer>()?;
    m.add_class::<PyStrip>()?;
    m.add_class::<PyPlanarLine>()?;
    m.add_class::<PyModeFactors>()?;
    m.add_class::<PyHatchEffect>()?;
    m.add_class::<PySheetPicture>()?;
    m.add_class::<PyPlanarSolve>()?;
    m.add_class::<PyModePictures>()?;
    m.add_class::<PyHatchPictures>()
}
