//! `em_lab.via_25d`: fast 2.5D hybrid electrostatic + cascaded ABCD via solver sharing
//! `em_lab.via_3d.ViaConfig`.

use pyo3::{prelude::*, types::PyDict};
use via_25d::{
    FeedEnd, PartEffect, SizeEffect, TdrPlace, Via25dConfig, Via25dResults, ViaField, ViaPart, ViaPartKind, ViaPreset,
    ViaSolver, measure_effects as measure_effects_25d, optimise_via_25d, run_sync, sizes_with_effects,
};

use crate::{
    arrays::{Complexes, Reals, reals, scaled, sparam_arrays},
    electrostatic_2d::PyTemResults2d,
    fields::{class_repr, float_repr, preset_named, set_fields},
    rf_math::PyTdrProfile,
    value_err,
    via_3d::{PyViaConfig, TunedSize, optimise_spec, tunable_name},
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
            "no_return_vias" => config.no_return_vias = value.extract()?,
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
        let preset = preset_named(name, ViaPreset::from_name, &ViaPreset::ALL.map(ViaPreset::name))?;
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

    #[getter]
    fn no_return_vias(&self) -> bool {
        self.inner.no_return_vias
    }

    fn __repr__(&self) -> String {
        class_repr(
            "Via25dConfig",
            &[
                ("resolution_2d_m", float_repr(self.inner.resolution_2d_m)),
                ("max_cell_2d_m", float_repr(self.inner.max_cell_2d_m)),
                ("max_ratio_2d", float_repr(self.inner.max_ratio_2d)),
                ("no_return_vias", if self.inner.no_return_vias { "True" } else { "False" }.to_owned()),
            ],
        )
    }
}

/// One part of the circuit that a via is solved as.
#[pyclass(name = "ViaPart", module = "em_lab.via_25d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyViaPart {
    inner: ViaPart,
}

fn py_parts(parts: Vec<ViaPart>) -> Vec<PyViaPart> {
    parts.into_iter().map(|inner| PyViaPart { inner }).collect()
}

#[pymethods]
impl PyViaPart {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner.kind {
            ViaPartKind::Trace { .. } => "trace",
            ViaPartKind::Pad { .. } => "pad",
            ViaPartKind::Bend { .. } => "bend",
            ViaPartKind::Barrel { .. } => "barrel",
            ViaPartKind::Stub { .. } => "stub",
            ViaPartKind::Coupling { .. } => "coupling",
        }
    }

    #[getter]
    fn source(&self) -> &'static str {
        match self.inner.field() {
            Some(ViaField::Trace(FeedEnd::Entry)) => "entry_trace",
            Some(ViaField::Trace(FeedEnd::Exit)) => "exit_trace",
            Some(ViaField::Side) => "side",
            Some(ViaField::Core) => "core",
            None => "formula",
        }
    }

    #[getter]
    fn layer(&self) -> usize {
        self.inner.layer
    }

    #[getter]
    fn length_m(&self) -> f64 {
        self.inner.length_m
    }

    #[getter]
    fn heights_m(&self) -> Option<(f64, f64)> {
        self.inner.z_m.map(Into::into)
    }

    #[getter]
    fn z0_ohms(&self) -> Option<f64> {
        match self.inner.kind {
            ViaPartKind::Trace { z0_ohms, .. } | ViaPartKind::Barrel { z0_ohms, .. } => Some(z0_ohms),
            _ => None,
        }
    }

    #[getter]
    fn vp_m_s(&self) -> Option<f64> {
        match self.inner.kind {
            ViaPartKind::Trace { vp_m_s, .. } | ViaPartKind::Barrel { vp_m_s, .. } => Some(vp_m_s),
            _ => None,
        }
    }

    #[getter]
    fn has_leak(&self) -> bool {
        matches!(self.inner.kind, ViaPartKind::Barrel { has_leak: true, .. })
    }

    #[getter]
    fn capacitance_f(&self) -> Option<f64> {
        match self.inner.kind {
            ViaPartKind::Pad { farads, .. } | ViaPartKind::Stub { farads, .. } | ViaPartKind::Coupling { farads } => {
                Some(farads)
            }
            _ => None,
        }
    }

    #[getter]
    fn charge_f(&self) -> Option<f64> {
        match self.inner.kind {
            ViaPartKind::Pad { charge_f, .. } => Some(charge_f),
            _ => None,
        }
    }

    #[getter]
    fn plain_barrel_f(&self) -> Option<f64> {
        match self.inner.kind {
            ViaPartKind::Pad { barrel_f, .. } => Some(barrel_f),
            _ => None,
        }
    }

    #[getter]
    fn inductance_h(&self) -> Option<f64> {
        match self.inner.kind {
            ViaPartKind::Bend { henries } => Some(henries),
            _ => None,
        }
    }

    #[getter]
    fn parts(&self) -> Vec<Self> {
        match &self.inner.kind {
            ViaPartKind::Stub { parts, .. } => py_parts(parts.clone()),
            _ => Vec::new(),
        }
    }

    fn __repr__(&self) -> String {
        let mut fields = vec![("kind", format!("'{}'", self.kind())), ("layer", self.inner.layer.to_string())];
        let values = [
            ("z0_ohms", self.z0_ohms()),
            ("capacitance_f", self.capacitance_f()),
            ("inductance_h", self.inductance_h()),
        ];
        fields.extend(values.into_iter().filter_map(|(name, value)| Some((name, float_repr(value?)))));
        class_repr("ViaPart", &fields)
    }
}

fn place_name(place: TdrPlace) -> &'static str {
    match place {
        TdrPlace::EntryTrace => "entry_trace",
        TdrPlace::ViaStart => "via_start",
        TdrPlace::ViaMiddle => "via_middle",
        TdrPlace::ViaEnd => "via_end",
        TdrPlace::ExitTrace => "exit_trace",
    }
}

/// A part of the circuit that a size moves.
#[pyclass(name = "PartEffect", module = "em_lab.via_25d", frozen, eq, get_all, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPartEffect {
    index: usize,
    before: PyViaPart,
    after: PyViaPart,
    ohms: f64,
    peak_time_s: f64,
    place: &'static str,
}

impl From<PartEffect> for PyPartEffect {
    fn from(part: PartEffect) -> Self {
        Self {
            index: part.index,
            before: PyViaPart { inner: part.before },
            after: PyViaPart { inner: part.after },
            ohms: part.peak.ohms,
            peak_time_s: part.peak.time_s,
            place: place_name(part.peak.place),
        }
    }
}

#[pymethods]
impl PyPartEffect {
    fn __repr__(&self) -> String {
        class_repr(
            "PartEffect",
            &[
                ("kind", format!("'{}'", self.before.kind())),
                ("layer", self.before.layer().to_string()),
                ("ohms", float_repr(self.ohms)),
                ("place", format!("'{}'", self.place)),
            ],
        )
    }
}

/// What changes when one size of a via does.
#[pyclass(name = "SizeEffect", module = "em_lab.via_25d", frozen, get_all)]
pub struct PySizeEffect {
    size: &'static str,
    layer: Option<usize>,
    before_m: f64,
    after_m: f64,
    ohms: f64,
    peak_time_s: f64,
    place: &'static str,
    tdr_ohms: Reals,
    worst_s11_db: (f64, f64),
    parts: Vec<PyPartEffect>,
}

impl PySizeEffect {
    fn new(py: Python<'_>, effect: SizeEffect) -> Self {
        let (size, layer) = tunable_name(effect.param);
        Self {
            size,
            layer,
            before_m: effect.before_m,
            after_m: effect.after_m,
            ohms: effect.peak.ohms,
            peak_time_s: effect.peak.time_s,
            place: place_name(effect.peak.place),
            tdr_ohms: reals(py, effect.tdr_ohms),
            worst_s11_db: effect.worst_s11_db.into(),
            parts: effect.parts.into_iter().map(Into::into).collect(),
        }
    }
}

#[pymethods]
impl PySizeEffect {
    fn __repr__(&self) -> String {
        let mut fields = vec![("size", format!("'{}'", self.size))];
        fields.extend(self.layer.map(|layer| ("layer", layer.to_string())));
        fields.extend([
            ("before_m", float_repr(self.before_m)),
            ("after_m", float_repr(self.after_m)),
            ("ohms", float_repr(self.ohms)),
            ("place", format!("'{}'", self.place)),
        ]);
        class_repr("SizeEffect", &fields)
    }
}

/// What the sizes of one via do.
#[pyclass(name = "ViaEffects", module = "em_lab.via_25d", frozen, get_all)]
pub struct PyViaEffects {
    results: Py<PyVia25dResults>,
    time_s: Reals,
    z_ohms: Reals,
    sizes: Vec<Py<PySizeEffect>>,
    not_measured: Vec<String>,
    part_ohms: Vec<f64>,
    part_places: Vec<&'static str>,
}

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
    s11: Complexes,
    s21: Complexes,
    z_ref_ohms: f64,
    core_z0_ohms: f64,
    total_side_capacitance_f: f64,
    top_core_tem: Py<PyTemResults2d>,
    circuit: Vec<PyViaPart>,
    caveats: Vec<String>,
}

impl PyVia25dResults {
    fn new(py: Python<'_>, res: Via25dResults) -> PyResult<Self> {
        let reals = |x| reals(py, x);
        let z_ref_ohms = res.sparams.port_ohms;
        let circuit = py_parts(res.network.circuit(&res.config.via));
        let (freqs_hz, s11, s21) = sparam_arrays(py, res.sparams);
        let ports = res.port_voltages;
        let tdr = Py::new(py, PyTdrProfile { inner: res.tdr.profile })?;
        let top_core_tem = Py::new(py, PyTemResults2d::new(py, res.top_core_tem)?)?;
        Ok(Self {
            time_s: scaled(py, &ports.time_ps, 1e-12),
            v1: reals(ports.v1),
            v2: reals(ports.v2),
            incident: reals(ports.incident),
            reflected: reals(ports.reflected),
            tdr,
            freqs_hz,
            s11,
            s21,
            z_ref_ohms,
            core_z0_ohms: res.network.core_z_ohms,
            total_side_capacitance_f: res.total_side_capacitance_f,
            top_core_tem,
            circuit,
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
#[pyo3(signature = (config, *, target_ohms = None, tune = None, max_runs = 10))]
fn optimise(
    py: Python<'_>,
    config: AnyViaConfig,
    target_ohms: Option<f64>,
    tune: Option<Vec<TunedSize>>,
    max_runs: usize,
) -> PyResult<(PyVia25dConfig, PyVia25dResults)> {
    let cfg = config.into_25d();
    let spec = optimise_spec(ViaSolver::Cuts25d, &cfg.via, target_ohms, tune, max_runs)?;
    let opt = py
        .detach(|| optimise_via_25d(&cfg, spec))
        .map_err(value_err)?;
    let best = opt.best_index().and_then(|i| Some((opt.design(i)?.clone(), opt.points()[i].results.clone())));
    let (via, results) = best.ok_or_else(|| value_err("optimiser produced no design"))?;
    Ok((Via25dConfig { via, ..cfg }.into(), PyVia25dResults::new(py, results)?))
}

/// Solves the via once as it is, and once for each size with that one changed. Releases the GIL.
#[pyfunction]
#[pyo3(signature = (config, *, sizes = None, step = 0.1))]
fn measure_effects(
    py: Python<'_>,
    config: AnyViaConfig,
    sizes: Option<Vec<TunedSize>>,
    step: f64,
) -> PyResult<PyViaEffects> {
    let cfg = config.into_25d();
    let sizes = match sizes {
        None => sizes_with_effects(&cfg.via),
        Some(sizes) => sizes.iter().map(|size| size.param(&cfg.via)).collect::<PyResult<_>>()?,
    };
    let effects = py.detach(|| measure_effects_25d(&cfg, &sizes, step)).map_err(value_err)?;
    let label = |param: via_25d::ViaSearchParam| param.label(&cfg.via);
    let not_measured = effects.not_measured.iter().map(|(param, why)| format!("{}: {why}", label(*param)));
    Ok(PyViaEffects {
        not_measured: not_measured.collect(),
        part_ohms: effects.parts.iter().map(|shows| shows.ohms).collect(),
        part_places: effects.parts.iter().map(|shows| place_name(shows.place)).collect(),
        time_s: reals(py, effects.time_s),
        z_ohms: reals(py, effects.z_ohms),
        sizes: effects.sizes.into_iter().map(|e| Py::new(py, PySizeEffect::new(py, e))).collect::<PyResult<_>>()?,
        results: Py::new(py, PyVia25dResults::new(py, effects.results)?)?,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCoaxAnalytics>()?;
    m.add_class::<PyVia25dConfig>()?;
    m.add_class::<PyViaPart>()?;
    m.add_class::<PyPartEffect>()?;
    m.add_class::<PySizeEffect>()?;
    m.add_class::<PyViaEffects>()?;
    m.add_class::<PyVia25dResults>()?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(measure_effects, m)?)?;
    m.add_function(wrap_pyfunction!(optimise, m)?)
}
