//! `em_lab.transmission_line_2d`: PCB line cross-sections, from a config to impedances.

use gpu_common::profile_scope;
use pyo3::{exceptions::PyTypeError, prelude::*, types::PyDict};
use rf_math::LineAnalytics;
use transmission_line_2d::{
    Broadside2d, CoplanarGuard2d, LinePreset, SignalTopology2d, TraceEtch, TransmissionLine2dConfig,
};

use crate::{
    electrostatic_2d::{
        PyContinuousScene2d, PyDiscreteScene2d, PyMeshReport2d, PyMesher2d, PyTemResults2d,
    },
    fields::{class_repr, float_repr, given, set_fields},
    pcb_stackup::PyPcbStackup,
    rf_math::{
        PyCoupledMicrostripAnalytics, PyCoupledStriplineAnalytics, PyMicrostripAnalytics,
        PyStriplineAnalytics,
    },
    value_err,
};

/// Copper on the signal layer held at ground, on both sides of the trace or pair.
#[pyclass(name = "CoplanarGuard2d", module = "em_lab.transmission_line_2d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyCoplanarGuard2d {
    inner: CoplanarGuard2d,
}

#[pymethods]
impl PyCoplanarGuard2d {
    /// `gap_m` away from the signal, and `guard_width_m` wide or (`None`) to the board's edge, both
    /// at the bottom of the copper. The sides slope like the trace's.
    #[new]
    #[pyo3(signature = (gap_m, guard_width_m = None))]
    fn new(gap_m: f64, guard_width_m: Option<f64>) -> Self {
        Self {
            inner: CoplanarGuard2d { gap_m, guard_width_m },
        }
    }

    #[getter]
    fn gap_m(&self) -> f64 {
        self.inner.gap_m
    }

    #[getter]
    fn guard_width_m(&self) -> Option<f64> {
        self.inner.guard_width_m
    }

    fn __repr__(&self) -> String {
        class_repr(
            "CoplanarGuard2d",
            &[
                ("gap_m", float_repr(self.inner.gap_m)),
                ("guard_width_m", float_repr(self.inner.guard_width_m)),
            ],
        )
    }
}

/// What `analytics()` of the 2D and 3D line configs returns.
#[derive(IntoPyObject)]
pub(crate) enum Analytics {
    Microstrip(PyMicrostripAnalytics),
    CoupledMicrostrip(PyCoupledMicrostripAnalytics),
    Stripline(PyStriplineAnalytics),
    CoupledStripline(PyCoupledStriplineAnalytics),
}

impl From<LineAnalytics> for Analytics {
    fn from(analytics: LineAnalytics) -> Self {
        match analytics {
            LineAnalytics::Microstrip(a) => Self::Microstrip(a.into()),
            LineAnalytics::CoupledMicrostrip(a) => Self::CoupledMicrostrip(a.into()),
            LineAnalytics::Stripline(a) => Self::Stripline(a.into()),
            LineAnalytics::CoupledStripline(a) => Self::CoupledStripline(a.into()),
        }
    }
}

/// A trace or differential pair on one layer of a `PcbStackup`. Immutable, and always valid: an
/// impossible geometry raises `ValueError` when it is made.
#[pyclass(
    name = "TransmissionLine2dConfig",
    module = "em_lab.transmission_line_2d",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyTransmissionLine2dConfig {
    inner: TransmissionLine2dConfig,
}

impl From<TransmissionLine2dConfig> for PyTransmissionLine2dConfig {
    fn from(inner: TransmissionLine2dConfig) -> Self {
        Self { inner }
    }
}

fn changed(
    mut config: TransmissionLine2dConfig,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyTransmissionLine2dConfig> {
    if given(fields, "etch_angle_deg")? && given(fields, "top_width_m")? {
        return Err(PyTypeError::new_err(format!(
            "{function}() takes etch_angle_deg or top_width_m, not both"
        )));
    }
    let c = &mut config;
    set_fields(function, fields, |name, value| {
        match name {
            "label" => c.label = value.extract()?,
            "stackup" => c.stackup = value.extract::<PyPcbStackup>()?.inner,
            "signal_layer_index" => c.signal_layer_index = value.extract()?,
            "width_m" => match &mut c.topology {
                SignalTopology2d::SingleEnded { width_m }
                | SignalTopology2d::DifferentialPair { width_m, .. } => *width_m = value.extract()?,
            },
            "gap_m" => {
                let width_m = c.trace_bottom_width_m();
                c.topology = match value.extract()? {
                    Some(gap_m) => SignalTopology2d::DifferentialPair { width_m, gap_m },
                    None => SignalTopology2d::SingleEnded { width_m },
                };
            }
            "etch_angle_deg" => c.trace_etch = TraceEtch::AngleDeg(value.extract()?),
            "top_width_m" => c.trace_etch = TraceEtch::TopWidthM(value.extract()?),
            "coplanar_guard" => {
                c.coplanar_guard = value.extract::<Option<PyCoplanarGuard2d>>()?.map(|g| g.inner);
            }
            "broadside_offset_m" => {
                c.broadside =
                    value.extract::<Option<f64>>()?.map(|offset_m| Broadside2d { offset_m });
            }
            "resolution_m" => c.resolution_m = value.extract()?,
            "max_cell_m" => c.max_cell_m = value.extract()?,
            "max_ratio" => c.max_ratio = value.extract()?,
            "air_below_m" => c.air_below_m = value.extract()?,
            "air_above_m" => c.air_above_m = value.extract()?,
            "side_margin_m" => c.side_margin_m = value.extract()?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    if given(fields, "stackup")? && !given(fields, "signal_layer_index")? {
        let mut signal = Some(config.signal_layer_index);
        config.stackup.reconcile_active_signal(&mut signal);
        config.signal_layer_index = signal.unwrap_or_default();
    }
    if config.broadside.is_some()
        && let Ok(layers) = config.signal_layers()
    {
        config.signal_layer_index = layers[0];
        if !given(fields, "air_below_m")? && !given(fields, "air_above_m")? {
            config.open_broadside_air();
        }
    }
    config.validate().map_err(value_err)?;
    Ok(config.into())
}

#[pymethods]
impl PyTransmissionLine2dConfig {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed(TransmissionLine2dConfig::default(), "TransmissionLine2dConfig", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed(self.inner.clone(), "replace", changes)
    }

    /// A copy with broadside traces, and a second signal layer for them if `stackup` has only one.
    /// Between planes, that goes above the lower plane. Otherwise it replaces the plane below.
    #[pyo3(signature = (offset_m = 0.0))]
    fn to_broadside(&self, offset_m: f64) -> PyResult<Self> {
        let mut config = self.inner.clone();
        config.enable_broadside().map_err(value_err)?;
        config.broadside = Some(Broadside2d { offset_m });
        config.validate().map_err(value_err)?;
        Ok(config.into())
    }

    /// A copy with only the upper layer's traces of broadside ones. The lower signal layer becomes
    /// ground.
    fn without_broadside(&self) -> PyResult<Self> {
        let mut config = self.inner.clone();
        config.disable_broadside();
        config.validate().map_err(value_err)?;
        Ok(config.into())
    }

    /// The preset called `name`, as in `presets()`.
    #[staticmethod]
    fn from_preset(name: &str) -> PyResult<Self> {
        let preset = LinePreset::from_name(&name.to_ascii_lowercase()).ok_or_else(|| {
            let names = LinePreset::ALL.map(|preset| format!("'{}'", preset.name())).join(", ");
            value_err(format!("Invalid preset '{name}': expected one of {names}"))
        })?;
        Ok(TransmissionLine2dConfig::from_preset(preset).into())
    }

    /// The common structures on a typical FR-4 board by name, the same as in the app. Each is close
    /// to 50 ohm, or 100 ohm for a pair. Only broadside mirrored pairs are close to 50 ohm too,
    /// because each of their nets has two traces. All have etched sides, and the microstrips lie
    /// under solder mask.
    #[staticmethod]
    fn presets(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
        let presets = PyDict::new(py);
        for preset in LinePreset::ALL {
            let config = Self::from(TransmissionLine2dConfig::from_preset(preset));
            presets.set_item(preset.name(), config)?;
        }
        Ok(presets)
    }

    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn stackup(&self) -> PyPcbStackup {
        PyPcbStackup { inner: self.inner.stackup.clone() }
    }

    #[getter]
    fn signal_layer_index(&self) -> usize {
        self.inner.signal_layer_index
    }

    /// Width at the bottom of each trace.
    #[getter]
    fn width_m(&self) -> f64 {
        self.inner.trace_bottom_width_m()
    }

    /// Edge-to-edge gap of a differential pair, or `None` for a single trace.
    #[getter]
    fn gap_m(&self) -> Option<f64> {
        match self.inner.topology {
            SignalTopology2d::SingleEnded { .. } => None,
            SignalTopology2d::DifferentialPair { gap_m, .. } => Some(gap_m),
        }
    }

    /// Angle of the trace's sides to the board: 90 for a rectangular trace.
    #[getter]
    fn etch_angle_deg(&self) -> f64 {
        self.inner.trace_etch_angle_deg()
    }

    /// Width at the top of each trace.
    #[getter]
    fn top_width_m(&self) -> f64 {
        self.inner.trace_top_width_m()
    }

    #[getter]
    fn coplanar_guard(&self) -> Option<PyCoplanarGuard2d> {
        self.inner.coplanar_guard.map(|inner| PyCoplanarGuard2d { inner })
    }

    /// How far the lower of two broadside layers is moved sideways, or `None` without broadside
    /// traces.
    #[getter]
    fn broadside_offset_m(&self) -> Option<f64> {
        self.inner.broadside.map(|b| b.offset_m)
    }

    #[getter]
    fn resolution_m(&self) -> f64 {
        self.inner.resolution_m
    }

    #[getter]
    fn max_cell_m(&self) -> f64 {
        self.inner.max_cell_m
    }

    #[getter]
    fn max_ratio(&self) -> f64 {
        self.inner.max_ratio
    }

    #[getter]
    fn air_below_m(&self) -> f64 {
        self.inner.air_below_m
    }

    #[getter]
    fn air_above_m(&self) -> f64 {
        self.inner.air_above_m
    }

    #[getter]
    fn side_margin_m(&self) -> f64 {
        self.inner.side_margin_m
    }

    /// Whether any conductor is ground. Only broadside traces can do without, and then have no even
    /// or common mode.
    #[getter]
    fn has_ground(&self) -> bool {
        self.inner.has_ground()
    }

    /// Whether this is a differential pair, on one layer or broadside.
    #[getter]
    fn is_coupled(&self) -> bool {
        self.inner.is_coupled()
    }

    /// The textbook formula for this line, or `None` if none covers it: coplanar guards,
    /// broadside traces, a covered microstrip, or a pair that is not centred between its planes. It takes the trace as
    /// rectangular and `width_m` wide, whatever its etch.
    fn analytics(&self) -> PyResult<Option<Analytics>> {
        self.inner
            .analytics()
            .transpose()
            .map(|a| a.map(Into::into))
            .map_err(value_err)
    }

    /// The cross-section: net `gnd`, and `sig` or (for a pair) `sig_p` and `sig_n`. The top of the
    /// plane below the signal is at `y = 0`, or that of the lower signal layer without such a plane.
    fn build(&self) -> PyResult<PyContinuousScene2d> {
        self.inner
            .build()
            .map(|inner| PyContinuousScene2d { inner })
            .map_err(value_err)
    }

    /// The mesher that `mesh` and `solve` use.
    fn mesher(&self) -> PyResult<PyMesher2d> {
        self.inner.mesher().map(Into::into).map_err(value_err)
    }

    fn mesh(
        &self,
        py: Python<'_>,
    ) -> PyResult<(PyContinuousScene2d, PyDiscreteScene2d, PyMeshReport2d)> {
        let (scene, discrete, report) = py.detach(|| self.inner.mesh()).map_err(value_err)?;
        Ok((PyContinuousScene2d { inner: scene }, discrete.into(), report.into()))
    }

    fn __repr__(&self) -> String {
        let etch = match self.inner.trace_etch {
            TraceEtch::AngleDeg(deg) => ("etch_angle_deg", float_repr(deg)),
            TraceEtch::TopWidthM(width) => ("top_width_m", float_repr(width)),
        };
        let guard = self.coplanar_guard().map_or_else(|| "None".to_owned(), |g| g.__repr__());
        class_repr(
            "TransmissionLine2dConfig",
            &[
                ("label", format!("{:?}", self.inner.label)),
                ("stackup", self.stackup().__repr__()),
                ("signal_layer_index", self.inner.signal_layer_index.to_string()),
                ("width_m", float_repr(self.width_m())),
                ("gap_m", float_repr(self.gap_m())),
                etch,
                ("coplanar_guard", guard),
                ("broadside_offset_m", float_repr(self.broadside_offset_m())),
            ],
        )
    }
}

/// Meshes and solves a line's cross-section. `scene` is meshed instead of `config.build()`, with
/// `mesher` instead of `config.mesher()`. Releases the GIL.
#[pyfunction]
#[pyo3(signature = (config, *, scene = None, mesher = None))]
fn solve(
    py: Python<'_>,
    config: &PyTransmissionLine2dConfig,
    scene: Option<PyContinuousScene2d>,
    mesher: Option<PyMesher2d>,
) -> PyResult<PyTemResults2d> {
    let scene = scene.map_or_else(|| config.build(), Ok)?;
    let mesher = mesher.map_or_else(|| config.mesher(), Ok)?;
    let results = py
        .detach(|| {
            profile_scope!("transmission_line_2d::solve");
            config.inner.prepare_meshed(mesher.mesh_design(scene)?)?.run()
        })
        .map_err(value_err)?;
    PyTemResults2d::new(py, results)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCoplanarGuard2d>()?;
    m.add_class::<PyTransmissionLine2dConfig>()?;
    m.add_function(wrap_pyfunction!(solve, m)?)
}
