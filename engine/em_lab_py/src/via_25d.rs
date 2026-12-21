//! `em_lab.via_25d`: fast 2.5D hybrid electrostatic + cascaded ABCD via solver sharing
//! `em_lab.via_3d.ViaConfig`.

use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1};
use pyo3::{prelude::*, types::PyDict};
use via_25d::{Via25dConfig, Via25dOptimiseSpec, Via25dResults, ViaPreset, optimise_via_25d, run_sync};

use crate::{
    electrostatic_2d::PyTemResults2d,
    fields::{class_repr, float_repr, set_fields},
    rf_math::PyTdrProfile,
    value_err,
    via_3d::PyViaConfig,
};

/// Analytical parameters of a single via as a coaxial line.
#[pyclass(name = "CoaxAnalytics", module = "em_lab.via_25d", frozen, eq, get_all)]
#[derive(PartialEq)]
pub struct PyCoaxAnalytics {
    pub(crate) z0_ohms: f64,
    pub(crate) eps_eff: f64,
}

#[pymethods]
impl PyCoaxAnalytics {
    fn __repr__(&self) -> String {
        class_repr(
            "CoaxAnalytics",
            &[
                ("z0_ohms", float_repr(self.z0_ohms)),
                ("eps_eff", float_repr(self.eps_eff)),
            ],
        )
    }
}

/// Configuration for the fast 2.5D hybrid via solver: wraps a `ViaConfig` with 2D meshing settings.
#[pyclass(name = "Via25dConfig", module = "em_lab.via_25d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyVia25dConfig {
    pub(crate) inner: Via25dConfig,
}

impl From<Via25dConfig> for PyVia25dConfig {
    fn from(inner: Via25dConfig) -> Self {
        Self { inner }
    }
}

fn changed(
    mut config: Via25dConfig,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyVia25dConfig> {
    set_fields(function, fields, |name, value| {
        match name {
            "via" => config.via = value.extract::<PyViaConfig>()?.inner,
            "resolution_2d_m" => config.resolution_2d_m = value.extract()?,
            "max_cell_2d_m" => config.max_cell_2d_m = value.extract()?,
            "max_ratio_2d" => config.max_ratio_2d = value.extract()?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    config.validate().map_err(value_err)?;
    Ok(config.into())
}

#[pymethods]
impl PyVia25dConfig {
    #[new]
    #[pyo3(signature = (via = None, **fields))]
    fn new(via: Option<PyViaConfig>, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let base = via.map_or_else(Via25dConfig::default, |v| Via25dConfig::from_via(v.inner));
        changed(base, "Via25dConfig", fields)
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed(self.inner.clone(), "replace", changes)
    }

    #[staticmethod]
    fn from_preset(name: &str) -> PyResult<Self> {
        let preset = ViaPreset::from_name(name)
            .ok_or_else(|| value_err(format!("unknown via preset '{name}'")))?;
        Ok(Via25dConfig::from_preset(preset).into())
    }

    #[staticmethod]
    fn presets(py: Python<'_>) -> PyResult<Py<PyDict>> {
        let out = PyDict::new(py);
        for p in ViaPreset::ALL {
            let cfg: Self = Via25dConfig::from_preset(p).into();
            out.set_item(p.name(), cfg)?;
        }
        Ok(out.unbind())
    }

    #[getter]
    fn via(&self) -> PyViaConfig {
        PyViaConfig {
            inner: self.inner.via.clone(),
        }
    }

    #[getter]
    fn resolution_2d_m(&self) -> f64 {
        self.inner.resolution_2d_m
    }

    #[getter]
    fn max_cell_2d_m(&self) -> f64 {
        self.inner.max_cell_2d_m
    }

    #[getter]
    fn max_ratio_2d(&self) -> f64 {
        self.inner.max_ratio_2d
    }

    fn __repr__(&self) -> String {
        class_repr(
            "Via25dConfig",
            &[
                ("resolution_2d_m", float_repr(self.inner.resolution_2d_m)),
                ("max_cell_2d_m", float_repr(self.inner.max_cell_2d_m)),
                ("max_ratio_2d", float_repr(self.inner.max_ratio_2d)),
            ],
        )
    }
}

type Reals = Py<PyArray1<f64>>;

/// Complete results of a 2.5D via solve: synthetic TDR, S-parameters, port waveforms, core Z0,
/// and the solved Top Core 2D TEM cross-section.
#[pyclass(name = "Via25dResults", module = "em_lab.via_25d", frozen, get_all)]
pub struct PyVia25dResults {
    time_s: Reals,
    v1: Reals,
    v2: Reals,
    incident: Reals,
    reflected: Reals,
    tdr: Py<PyTdrProfile>,
    freqs_hz: Reals,
    s11: Py<PyArray1<Complex64>>,
    s21: Py<PyArray1<Complex64>>,
    z_ref_ohms: f64,
    core_z0_ohms: f64,
    total_side_capacitance_f: f64,
    top_core_tem: Py<PyTemResults2d>,
    caveats: Vec<String>,
}

impl PyVia25dResults {
    fn new(py: Python<'_>, res: Via25dResults) -> PyResult<Self> {
        let reals = |x: Vec<f64>| -> Reals { x.into_pyarray(py).unbind() };
        let scaled = |x: &[f64], scale: f64| reals(x.iter().map(|v| v * scale).collect());
        let ports = res.port_voltages;
        let tdr = Py::new(py, PyTdrProfile { inner: res.tdr.profile })?;
        let top_core_tem = Py::new(py, PyTemResults2d::new(py, res.top_core_tem)?)?;
        Ok(Self {
            time_s: scaled(&ports.time_ps, 1e-12),
            v1: reals(ports.v1),
            v2: reals(ports.v2),
            incident: reals(ports.incident),
            reflected: reals(ports.reflected),
            tdr,
            freqs_hz: scaled(&res.sparams.freqs_ghz, 1e9),
            s11: res.sparams.s11.into_pyarray(py).unbind(),
            s21: res.sparams.s21.into_pyarray(py).unbind(),
            z_ref_ohms: res.sparams.port_ohms,
            core_z0_ohms: res.network.core_z_ohms,
            total_side_capacitance_f: res.total_side_capacitance_f,
            top_core_tem,
            caveats: res.caveats,
        })
    }
}

#[pymethods]
impl PyVia25dResults {
    fn __repr__(&self) -> String {
        class_repr(
            "Via25dResults",
            &[
                ("core_z0_ohms", float_repr(self.core_z0_ohms)),
                ("total_side_capacitance_f", float_repr(self.total_side_capacitance_f)),
            ],
        )
    }
}

#[derive(FromPyObject)]
enum AnyViaConfig {
    Config25d(PyVia25dConfig),
    Config3d(PyViaConfig),
}

impl AnyViaConfig {
    fn into_25d(self) -> Via25dConfig {
        match self {
            Self::Config25d(c) => c.inner,
            Self::Config3d(c) => Via25dConfig::from_via(c.inner),
        }
    }
}

/// Solves a `Via25dConfig` (or a `via_3d.ViaConfig`) with the fast 2.5D hybrid solver.
/// Releases the GIL.
#[pyfunction]
fn solve(py: Python<'_>, config: AnyViaConfig) -> PyResult<PyVia25dResults> {
    let cfg = config.into_25d();
    let res = py.detach(|| run_sync(&cfg)).map_err(value_err)?;
    PyVia25dResults::new(py, res)
}

/// Runs the fast 2.5D Joint TDR Optimiser and returns `(best_config, best_results)`.
#[pyfunction]
#[pyo3(signature = (config, *, target_ohms = None, max_runs = 10))]
fn optimise(
    py: Python<'_>,
    config: AnyViaConfig,
    target_ohms: Option<f64>,
    max_runs: usize,
) -> PyResult<(PyVia25dConfig, PyVia25dResults)> {
    let cfg = config.into_25d();
    let mut spec = Via25dOptimiseSpec::default_for(&cfg.via);
    if let Some(t) = target_ohms {
        spec.target_ohms = t;
    }
    spec.max_runs = max_runs;
    let opt = py
        .detach(|| optimise_via_25d(&cfg, spec))
        .map_err(value_err)?;
    let best = opt
        .best()
        .cloned()
        .ok_or_else(|| value_err("optimiser produced no design"))?;
    Ok((best.config.into(), PyVia25dResults::new(py, best.results)?))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCoaxAnalytics>()?;
    m.add_class::<PyVia25dConfig>()?;
    m.add_class::<PyVia25dResults>()?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(optimise, m)?)
}
