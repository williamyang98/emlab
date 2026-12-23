//! `em_lab.pcb_import`: canonical 2D-vector PCB board IR, JSON manifest I/O, perpendicular
//! 2D cross-section slicing, and fast CPU trace + via-jump impedance profiling.

use std::{path::PathBuf, sync::Arc};

use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1};
use pcb_import::{
    BadFiles, BoardCrop3d, BoardFdtdPort, BoardFdtdScene, CrossSectionConfig, PathCoverage, PcbBoard,
    SignalNets, SliceResult, TdrDifference, Trace3dConfig, Trace3dResults, Trace3dScene,
    PlaneGapResult, StubResult, TraceAnalysis, TraceProfileResults, TraceSetup, ViaJumpResult, analyze_trace_differential,
    analyze_trace_single_ended, build_fdtd_scene as rust_build_fdtd_scene, extract_trace_path,
    load_gerber_bundle, load_gerber_dir, net_pins, solve_cross_section,
};
use pyo3::{prelude::*, types::PyDict};

use crate::{
    fdtd_3d::{PyContinuousScene, PySceneId},
    fields::{class_repr, float_repr, set_fields},
    gpu::PyGpuContext,
    pcb_stackup::PyPcbStackup,
    rf_math::PyTdrProfile,
    value_err,
};

fn bad_files(keep_readable: bool) -> BadFiles {
    if keep_readable { BadFiles::LeaveOut } else { BadFiles::Reject }
}

/// Canonical 2D-vector + stackup representation of a PCB.
#[pyclass(name = "PcbBoard", module = "em_lab.pcb_import", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPcbBoard {
    pub(crate) inner: PcbBoard,
}

#[pymethods]
impl PyPcbBoard {
    /// Parses and validates a `PcbBoard` from a JSON manifest string.
    #[staticmethod]
    fn from_json(json: &str) -> PyResult<Self> {
        let inner = PcbBoard::from_json(json).map_err(|e| value_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Loads a `PcbBoard` from a directory of Gerber, Excellon drill, and `.gbrjob` files.
    ///
    /// A file that can't be read raises `ValueError`. With `keep_readable`, the rest of the board is
    /// loaded instead, and `import_problems` says what is missing from it.
    #[staticmethod]
    #[pyo3(signature = (dir, stackup = None, *, keep_readable = false))]
    fn from_gerber_dir(
        dir: PathBuf,
        stackup: Option<&PyPcbStackup>,
        keep_readable: bool,
    ) -> PyResult<Self> {
        let st = stackup.map(|s| s.inner.clone());
        let inner = load_gerber_dir(&dir, st, bad_files(keep_readable)).map_err(|e| value_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Loads a `PcbBoard` from an in-memory mapping `{filename: text_contents}` of Gerber,
    /// Excellon drill, and optional `.gbrjob` files. `keep_readable` is as in `from_gerber_dir`.
    #[staticmethod]
    #[pyo3(signature = (files, stackup = None, *, keep_readable = false))]
    fn from_gerber_bundle(
        files: &Bound<'_, PyDict>,
        stackup: Option<&PyPcbStackup>,
        keep_readable: bool,
    ) -> PyResult<Self> {
        let mut owned: Vec<(String, String)> = Vec::with_capacity(files.len());
        for (k, v) in files.iter() {
            owned.push((k.extract::<String>()?, v.extract::<String>()?));
        }
        let refs: Vec<(&str, &str)> = owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let st = stackup.map(|s| s.inner.clone());
        let inner = load_gerber_bundle(&refs, st, bad_files(keep_readable)).map_err(|e| value_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Serialises this board / manifest to pretty-printed JSON.
    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(|e| value_err(e.to_string()))
    }

    /// Built-in 4-layer single-ended demo board with a 45-degree bend, ground-plane cutout, and
    /// PTH via jump with 2 ground return vias.
    #[staticmethod]
    fn demo_4layer_single_ended() -> Self {
        Self {
            inner: PcbBoard::demo_4layer_single_ended(),
        }
    }

    /// Built-in 4-layer differential pair demo board (`USB_DP` / `USB_DN`) with fanout and
    /// differential via jump flanked by 4 ground return vias.
    #[staticmethod]
    fn demo_4layer_differential() -> Self {
        Self {
            inner: PcbBoard::demo_4layer_differential(),
        }
    }

    /// The pins on `net`, such as `U4.29`: part and pad.
    fn net_pins(&self, net: &str) -> Vec<String> {
        net_pins(&self.inner, net)
    }

    /// The nets that count as ground unless `CrossSectionConfig.reference_nets` says otherwise: those
    /// named like ground, and those named like a supply that have a plane.
    fn reference_nets(&self) -> Vec<String> {
        self.inner.reference_nets()
    }

    /// The nets with a pour large enough to carry a return current.
    fn plane_nets(&self) -> Vec<String> {
        self.inner.plane_nets()
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn layer_names(&self) -> Vec<String> {
        self.inner.layers.iter().map(|l| l.name.clone()).collect()
    }

    #[getter]
    fn net_names(&self) -> Vec<String> {
        self.inner.net_names()
    }

    /// What is missing from this board or guessed, because a file is missing or can't be read.
    #[getter]
    fn import_problems(&self) -> Vec<String> {
        let problems = self.inner.import_problems.iter();
        problems.map(|p| format!("{p}. {}", p.effect())).collect()
    }

    #[getter]
    fn drill_count(&self) -> usize {
        self.inner.drills.len()
    }

    fn __repr__(&self) -> String {
        class_repr(
            "PcbBoard",
            &[
                ("name", format!("{:?}", self.inner.name)),
                ("layers", self.inner.layers.len().to_string()),
                ("drills", self.inner.drills.len().to_string()),
            ],
        )
    }
}

/// Settings for perpendicular 2D cross-section slicing and full-path impedance profiling.
#[pyclass(
    name = "CrossSectionConfig",
    module = "em_lab.pcb_import",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyCrossSectionConfig {
    pub(crate) inner: CrossSectionConfig,
}

fn changed_config(
    mut cfg: CrossSectionConfig,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyCrossSectionConfig> {
    set_fields(function, fields, |name, value| {
        match name {
            "half_width_m" => cfg.half_width_m = value.extract()?,
            "resolution_m" => cfg.resolution_m = value.extract()?,
            "max_cell_m" => cfg.max_cell_m = value.extract()?,
            "air_margin_m" => cfg.air_margin_m = value.extract()?,
            "sample_step_m" => cfg.sample_step_m = value.extract()?,
            "target_z0_ohms" => cfg.target_z0_ohms = value.extract()?,
            "f_max_hz" => cfg.f_max_hz = value.extract()?,
            "ends" => cfg.ends = value.extract::<Option<(String, String)>>()?.map(|(a, b)| [a, b]),
            "reference_nets" => cfg.reference_nets = value.extract()?,
            "branches" => cfg.branches = value.extract()?,
            "range_m" => cfg.range_m = value.extract::<Option<(f64, f64)>>()?.map(|(a, b)| [a, b]),
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(PyCrossSectionConfig { inner: cfg })
}

#[pymethods]
impl PyCrossSectionConfig {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_config(CrossSectionConfig::default(), "CrossSectionConfig", fields)
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_config(self.inner.clone(), "replace", changes)
    }

    #[getter]
    fn half_width_m(&self) -> f64 {
        self.inner.half_width_m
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
    fn air_margin_m(&self) -> f64 {
        self.inner.air_margin_m
    }
    #[getter]
    fn sample_step_m(&self) -> f64 {
        self.inner.sample_step_m
    }
    #[getter]
    fn target_z0_ohms(&self) -> Option<f64> {
        self.inner.target_z0_ohms
    }
    #[getter]
    fn f_max_hz(&self) -> f64 {
        self.inner.f_max_hz
    }
    #[getter]
    fn ends(&self) -> Option<(String, String)> {
        self.inner.ends.clone().map(|[start, end]| (start, end))
    }
    #[getter]
    fn reference_nets(&self) -> Option<Vec<String>> {
        self.inner.reference_nets.clone()
    }
    #[getter]
    fn range_m(&self) -> Option<(f64, f64)> {
        self.inner.range_m.map(|[start, end]| (start, end))
    }
    #[getter]
    fn branches(&self) -> bool {
        self.inner.branches
    }

    fn __repr__(&self) -> String {
        class_repr(
            "CrossSectionConfig",
            &[
                ("half_width_m", float_repr(self.inner.half_width_m)),
                ("resolution_m", float_repr(self.inner.resolution_m)),
                ("sample_step_m", float_repr(self.inner.sample_step_m)),
            ],
        )
    }
}

/// Electrical result of one perpendicular 2D cross-section slice.
#[pyclass(name = "SliceResult", module = "em_lab.pcb_import", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PySliceResult {
    pub distance_m: f64,
    pub pos: (f64, f64),
    pub cut_dir: (f64, f64),
    pub layer: usize,
    pub z0_ohms: Option<f64>,
    pub z_diff_ohms: Option<f64>,
    pub z_common_ohms: Option<f64>,
    pub primary_z_ohms: f64,
    pub eps_eff: f64,
    pub vp_m_s: f64,
    pub trace_width_m: f64,
    pub pair_gap_m: Option<f64>,
    /// Length of trace that this cut stands for, or 0 for a cut on its own.
    pub length_m: f64,
}

impl From<SliceResult> for PySliceResult {
    fn from(s: SliceResult) -> Self {
        Self {
            distance_m: s.distance_m,
            pos: (s.pos[0], s.pos[1]),
            cut_dir: (s.cut_dir[0], s.cut_dir[1]),
            layer: s.layer,
            primary_z_ohms: s.primary_z_ohms(),
            z0_ohms: s.z0_ohms,
            z_diff_ohms: s.z_diff_ohms,
            z_common_ohms: s.z_common_ohms,
            eps_eff: s.eps_eff,
            vp_m_s: s.vp_m_s,
            trace_width_m: s.trace_width_m,
            pair_gap_m: s.pair_gap_m,
            length_m: s.length_m,
        }
    }
}

#[pymethods]
impl PySliceResult {
    fn __repr__(&self) -> String {
        class_repr(
            "SliceResult",
            &[
                ("distance_m", float_repr(self.distance_m)),
                ("layer", self.layer.to_string()),
                ("primary_z_ohms", float_repr(self.primary_z_ohms)),
                ("eps_eff", float_repr(self.eps_eff)),
            ],
        )
    }
}

/// How the path of a net was chosen, and what it leaves out.
#[pyclass(name = "PathCoverage", module = "em_lab.pcb_import", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyPathCoverage {
    /// The pins at its start and end, such as `U4.29`, where the board names them.
    pub ends: (Option<String>, Option<String>),
    pub other_pins: Vec<String>,
    /// Those of `other_pins` that no copper connects to the path.
    pub unconnected_pins: Vec<String>,
    /// Length of the net's traces on branches that the path doesn't take.
    pub branch_length_m: f64,
    /// How much of the path goes across pads and pours instead of along a trace.
    pub across_copper_m: f64,
}

impl From<PathCoverage> for PyPathCoverage {
    fn from(c: PathCoverage) -> Self {
        let [start, end] = c.ends;
        Self {
            ends: (start, end),
            other_pins: c.other_pins,
            unconnected_pins: c.unconnected_pins,
            branch_length_m: c.branch_length_m,
            across_copper_m: c.across_copper_m,
        }
    }
}

#[pymethods]
impl PyPathCoverage {
    fn __repr__(&self) -> String {
        class_repr(
            "PathCoverage",
            &[
                ("ends", format!("{:?}", self.ends)),
                ("branch_length_m", float_repr(self.branch_length_m)),
            ],
        )
    }
}

/// A branch or a pad that loads the trace.
#[pyclass(name = "PlaneGapResult", module = "em_lab.pcb_import", frozen, eq, get_all)]
#[derive(Clone, Debug, PartialEq)]
pub struct PyPlaneGapResult {
    pub layer: usize,
    pub range_m: (f64, f64),
    pub at: (f64, f64),
    pub z0_ohms: f64,
    pub inductance_h: f64,
    pub ground_vias: usize,
    pub cells: Vec<(f64, f64)>,
    pub cell_m: f64,
}

impl From<PlaneGapResult> for PyPlaneGapResult {
    fn from(gap: PlaneGapResult) -> Self {
        Self {
            layer: gap.layer,
            range_m: gap.range_m.into(),
            at: gap.at.into(),
            z0_ohms: gap.z0_ohms,
            inductance_h: gap.inductance_h,
            ground_vias: gap.ground_vias.len(),
            cells: gap.cells.into_iter().map(Into::into).collect(),
            cell_m: gap.cell_m,
        }
    }
}

#[pymethods]
impl PyPlaneGapResult {
    fn __repr__(&self) -> String {
        format!(
            "PlaneGapResult(layer={}, range_m=({}, {}), z0_ohms={:.2}, inductance_h={:e}, ground_vias={})",
            self.layer, self.range_m.0, self.range_m.1, self.z0_ohms, self.inductance_h, self.ground_vias
        )
    }
}

#[pyclass(name = "StubResult", module = "em_lab.pcb_import", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyStubResult {
    pub net: String,
    pub at: (f64, f64),
    pub layer: usize,
    pub distance_m: f64,
    pub length_m: f64,
    pub capacitance_f: f64,
}

impl From<StubResult> for PyStubResult {
    fn from(s: StubResult) -> Self {
        Self {
            net: s.net,
            at: s.at.into(),
            layer: s.layer,
            distance_m: s.distance_m,
            length_m: s.length_m,
            capacitance_f: s.capacitance_f,
        }
    }
}

#[pymethods]
impl PyStubResult {
    fn __repr__(&self) -> String {
        class_repr(
            "StubResult",
            &[
                ("net", format!("{:?}", self.net)),
                ("distance_m", float_repr(self.distance_m)),
                ("length_m", float_repr(self.length_m)),
                ("capacitance_f", float_repr(self.capacitance_f)),
            ],
        )
    }
}

/// Summary of one via jump detected and solved along a trace path.
#[pyclass(name = "ViaJumpResult", module = "em_lab.pcb_import", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyViaJumpResult {
    pub distance_m: f64,
    /// Height between the two trace layers.
    pub length_m: f64,
    pub center: (f64, f64),
    pub entry_layer: usize,
    pub exit_layer: usize,
    pub drill_diameter_m: f64,
    pub pad_diameter_m: f64,
    pub antipad_radius_m: f64,
    pub return_via_count: usize,
    /// Impedance of its barrel alone.
    pub core_z_ohms: f64,
    /// Impedance of the whole via, from the inductance and capacitance of all its parts.
    pub z0_ohms: f64,
    pub via_pitch_m: Option<f64>,
    pub pair_coupling_f: (f64, f64),
}

impl From<ViaJumpResult> for PyViaJumpResult {
    fn from(v: ViaJumpResult) -> Self {
        Self {
            distance_m: v.distance_m,
            length_m: v.length_m,
            center: (v.center[0], v.center[1]),
            entry_layer: v.entry_layer,
            exit_layer: v.exit_layer,
            drill_diameter_m: v.drill_diameter_m,
            pad_diameter_m: v.pad_diameter_m,
            antipad_radius_m: v.antipad_radius_m,
            return_via_count: v.return_via_count,
            core_z_ohms: v.core_z_ohms,
            z0_ohms: v.z0_ohms,
            via_pitch_m: v.via_pitch_m,
            pair_coupling_f: v.pair_coupling_f.into(),
        }
    }
}

#[pymethods]
impl PyViaJumpResult {
    fn __repr__(&self) -> String {
        class_repr(
            "ViaJumpResult",
            &[
                ("distance_m", float_repr(self.distance_m)),
                ("entry_layer", self.entry_layer.to_string()),
                ("exit_layer", self.exit_layer.to_string()),
                ("z0_ohms", float_repr(self.z0_ohms)),
            ],
        )
    }
}

/// Complete output of profiling a single-ended or differential trace (with via jumps).
#[pyclass(name = "TraceProfileResults", module = "em_lab.pcb_import", frozen)]
pub struct PyTraceProfileResults {
    inner: TraceProfileResults,
}

#[pymethods]
impl PyTraceProfileResults {
    #[getter]
    fn net_names(&self) -> Vec<String> {
        self.inner.net_names.clone()
    }
    #[getter]
    fn is_differential(&self) -> bool {
        self.inner.is_differential
    }
    #[getter]
    fn target_z0_ohms(&self) -> f64 {
        self.inner.target_z0_ohms
    }
    #[getter]
    fn total_length_m(&self) -> f64 {
        self.inner.total_length_m
    }
    #[getter]
    fn samples(&self) -> Vec<PySliceResult> {
        self.inner
            .samples
            .iter()
            .cloned()
            .map(PySliceResult::from)
            .collect()
    }
    /// What the path of each of `net_names` covers.
    #[getter]
    fn coverage(&self) -> Vec<PyPathCoverage> {
        self.inner.coverage.iter().cloned().map(PyPathCoverage::from).collect()
    }
    #[getter]
    fn via_jumps(&self) -> Vec<PyViaJumpResult> {
        self.inner
            .via_jumps
            .iter()
            .cloned()
            .map(PyViaJumpResult::from)
            .collect()
    }
    /// The branches and pads that load the trace.
    #[getter]
    fn plane_gaps(&self) -> Vec<PyPlaneGapResult> {
        self.inner.plane_gaps.iter().cloned().map(PyPlaneGapResult::from).collect()
    }

    #[getter]
    fn stubs(&self) -> Vec<PyStubResult> {
        self.inner.stubs.iter().cloned().map(PyStubResult::from).collect()
    }
    #[getter]
    fn freqs_hz<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.freqs_hz.clone().into_pyarray(py)
    }
    #[getter]
    fn s11<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<Complex64>> {
        self.inner.s11.clone().into_pyarray(py)
    }
    #[getter]
    fn s21<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<Complex64>> {
        self.inner.s21.clone().into_pyarray(py)
    }
    #[getter]
    fn tdr(&self) -> PyTdrProfile {
        PyTdrProfile {
            inner: self.inner.tdr.clone(),
        }
    }
    #[getter]
    fn tdr_time_ps<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .tdr_by_time_ps
            .iter()
            .map(|p| p[0])
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }
    #[getter]
    fn tdr_z_ohms<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .tdr_by_time_ps
            .iter()
            .map(|p| p[1])
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }
    #[getter]
    fn tdr_distance_mm<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .tdr_by_distance_mm
            .iter()
            .map(|p| p[0])
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }
    #[getter]
    fn tdr_distance_z_ohms<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .tdr_by_distance_mm
            .iter()
            .map(|p| p[1])
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }
    #[getter]
    fn caveats(&self) -> Vec<String> {
        self.inner.caveats.clone()
    }

    fn __repr__(&self) -> String {
        class_repr(
            "TraceProfileResults",
            &[
                ("net_names", format!("{:?}", self.inner.net_names)),
                ("samples", self.inner.samples.len().to_string()),
                ("via_jumps", self.inner.via_jumps.len().to_string()),
                ("total_length_m", float_repr(self.inner.total_length_m)),
            ],
        )
    }
}

/// Solves a single perpendicular 2D cross-section cut for a single-ended net.
#[pyfunction]
#[pyo3(signature = (board, x_m, y_m, cut_dx, cut_dy, layer, net, config = None))]
#[allow(clippy::too_many_arguments)]
fn slice_single(
    py: Python<'_>,
    board: &PyPcbBoard,
    x_m: f64,
    y_m: f64,
    cut_dx: f64,
    cut_dy: f64,
    layer: usize,
    net: &str,
    config: Option<&PyCrossSectionConfig>,
) -> PyResult<PySliceResult> {
    let b = board.inner.clone();
    let cfg = config.map_or_else(CrossSectionConfig::default, |c| c.inner.clone());
    let net_owned = net.to_owned();
    let res = py
        .detach(move || {
            solve_cross_section(
                &b,
                0.0,
                [x_m, y_m],
                [cut_dx, cut_dy],
                layer,
                SignalNets::Single(&net_owned),
                &cfg,
                None,
            )
        })
        .map_err(|e| value_err(e.to_string()))?;
    Ok(res.into())
}

/// Solves a single perpendicular 2D cross-section cut for a coupled differential pair.
#[pyfunction]
#[pyo3(signature = (board, x_m, y_m, cut_dx, cut_dy, layer, net_p, net_n, config = None))]
#[allow(clippy::too_many_arguments)]
fn slice_differential(
    py: Python<'_>,
    board: &PyPcbBoard,
    x_m: f64,
    y_m: f64,
    cut_dx: f64,
    cut_dy: f64,
    layer: usize,
    net_p: &str,
    net_n: &str,
    config: Option<&PyCrossSectionConfig>,
) -> PyResult<PySliceResult> {
    let b = board.inner.clone();
    let cfg = config.map_or_else(CrossSectionConfig::default, |c| c.inner.clone());
    let np = net_p.to_owned();
    let nn = net_n.to_owned();
    let res = py
        .detach(move || {
            solve_cross_section(
                &b,
                0.0,
                [x_m, y_m],
                [cut_dx, cut_dy],
                layer,
                SignalNets::Differential { pos: &np, neg: &nn },
                &cfg,
                None,
            )
        })
        .map_err(|e| value_err(e.to_string()))?;
    Ok(res.into())
}

/// Profiles a single-ended trace (and all its via jumps) on `board`.
#[pyfunction]
#[pyo3(signature = (board, net, config = None))]
fn analyze_trace(
    py: Python<'_>,
    board: &PyPcbBoard,
    net: &str,
    config: Option<&PyCrossSectionConfig>,
) -> PyResult<PyTraceProfileResults> {
    let b = board.inner.clone();
    let cfg = config.map_or_else(CrossSectionConfig::default, |c| c.inner.clone());
    let net_owned = net.to_owned();
    let inner = py
        .detach(move || analyze_trace_single_ended(&b, &net_owned, &cfg))
        .map_err(|e| value_err(e.to_string()))?;
    Ok(PyTraceProfileResults { inner })
}

/// Profiles a differential pair `(net_p, net_n)` (and all its via jumps) on `board`.
#[pyfunction]
#[pyo3(signature = (board, net_p, net_n, config = None))]
fn analyze_differential_pair(
    py: Python<'_>,
    board: &PyPcbBoard,
    net_p: &str,
    net_n: &str,
    config: Option<&PyCrossSectionConfig>,
) -> PyResult<PyTraceProfileResults> {
    let b = board.inner.clone();
    let cfg = config.map_or_else(CrossSectionConfig::default, |c| c.inner.clone());
    let np = net_p.to_owned();
    let nn = net_n.to_owned();
    let inner = py
        .detach(move || analyze_trace_differential(&b, &np, &nn, &cfg))
        .map_err(|e| value_err(e.to_string()))?;
    Ok(PyTraceProfileResults { inner })
}

/// Optional lumped port to place inside a cropped 3D FDTD board subsection.
#[pyclass(name = "BoardFdtdPort", module = "em_lab.pcb_import", from_py_object)]
#[derive(Clone)]
pub struct PyBoardFdtdPort {
    inner: BoardFdtdPort,
}

#[pymethods]
impl PyBoardFdtdPort {
    #[new]
    #[pyo3(signature = (label, xy_m, signal_layer, reference_layer, width_m, impedance_ohms = 50.0, driven = true, direction = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        label: String,
        xy_m: (f64, f64),
        signal_layer: String,
        reference_layer: String,
        width_m: f64,
        impedance_ohms: f64,
        driven: bool,
        direction: Option<(f64, f64)>,
    ) -> Self {
        Self {
            inner: BoardFdtdPort {
                label,
                xy_m: [xy_m.0, xy_m.1],
                signal_layer,
                reference_layer,
                width_m,
                impedance_ohms,
                driven,
                direction: direction.map(|(x, y)| [x, y]),
            },
        }
    }

    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn xy_m(&self) -> (f64, f64) {
        (self.inner.xy_m[0], self.inner.xy_m[1])
    }

    #[getter]
    fn signal_layer(&self) -> &str {
        &self.inner.signal_layer
    }

    #[getter]
    fn reference_layer(&self) -> &str {
        &self.inner.reference_layer
    }

    #[getter]
    fn width_m(&self) -> f64 {
        self.inner.width_m
    }

    #[getter]
    fn impedance_ohms(&self) -> f64 {
        self.inner.impedance_ohms
    }

    #[getter]
    fn driven(&self) -> bool {
        self.inner.driven
    }

    /// Along the trace, for a port that is a flat sheet across it. Without it the port is a block.
    #[getter]
    fn direction(&self) -> Option<(f64, f64)> {
        self.inner.direction.map(|[x, y]| (x, y))
    }
}

/// Crop window and lowering options for [`build_fdtd_scene`].
#[pyclass(name = "BoardCrop3d", module = "em_lab.pcb_import", from_py_object)]
#[derive(Clone)]
pub struct PyBoardCrop3d {
    inner: BoardCrop3d,
}

#[pymethods]
impl PyBoardCrop3d {
    #[new]
    #[pyo3(signature = (x_range_m, y_range_m, *, copper_as_sheets = true, include_dielectrics = true, include_solder_mask = false, ports = None))]
    fn new(
        x_range_m: (f64, f64),
        y_range_m: (f64, f64),
        copper_as_sheets: bool,
        include_dielectrics: bool,
        include_solder_mask: bool,
        ports: Option<Vec<PyBoardFdtdPort>>,
    ) -> Self {
        Self {
            inner: BoardCrop3d {
                x_range_m,
                y_range_m,
                copper_as_sheets,
                include_dielectrics,
                include_solder_mask,
                ports: ports.unwrap_or_default().into_iter().map(|p| p.inner).collect(),
            },
        }
    }

    /// Crop covering the full bounding box of `board`.
    #[staticmethod]
    fn full_board(board: &PyPcbBoard) -> PyResult<Self> {
        let inner = BoardCrop3d::full_board(&board.inner).map_err(|e| value_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Crop tightly framing `net`'s extracted trace path plus `margin_m` on all sides in XY.
    #[staticmethod]
    #[pyo3(signature = (board, net, margin_m = 1.5e-3))]
    fn around_net(board: &PyPcbBoard, net: &str, margin_m: f64) -> PyResult<Self> {
        let path = extract_trace_path(&board.inner, net, None, None)
            .map_err(|e| value_err(e.to_string()))?;
        let inner =
            BoardCrop3d::around_path(&path, margin_m).map_err(|e| value_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn x_range_m(&self) -> (f64, f64) {
        self.inner.x_range_m
    }

    #[getter]
    fn y_range_m(&self) -> (f64, f64) {
        self.inner.y_range_m
    }

    #[getter]
    fn copper_as_sheets(&self) -> bool {
        self.inner.copper_as_sheets
    }

    #[setter]
    fn set_copper_as_sheets(&mut self, value: bool) {
        self.inner.copper_as_sheets = value;
    }

    #[getter]
    fn include_dielectrics(&self) -> bool {
        self.inner.include_dielectrics
    }

    #[setter]
    fn set_include_dielectrics(&mut self, value: bool) {
        self.inner.include_dielectrics = value;
    }

    #[getter]
    fn include_solder_mask(&self) -> bool {
        self.inner.include_solder_mask
    }

    #[setter]
    fn set_include_solder_mask(&mut self, value: bool) {
        self.inner.include_solder_mask = value;
    }

    /// Appends a lumped port to this crop configuration.
    fn add_port(&mut self, port: &PyBoardFdtdPort) {
        self.inner.ports.push(port.inner.clone());
    }
}

/// Cropped 3D FDTD scene built from a `PcbBoard` and `BoardCrop3d`.
#[pyclass(name = "BoardFdtdScene", module = "em_lab.pcb_import", frozen)]
pub struct PyBoardFdtdScene {
    inner: BoardFdtdScene,
}

#[pymethods]
impl PyBoardFdtdScene {
    /// Returns a mutable `em_lab.ec_fdtd_3d.ContinuousScene` you can add ports, probes, or
    /// sources to before meshing with `Mesher`.
    #[getter]
    fn scene(&self) -> PyContinuousScene {
        PyContinuousScene {
            inner: self.inner.scene.clone(),
        }
    }

    #[getter]
    fn origin_xy_m(&self) -> (f64, f64) {
        (self.inner.origin_xy_m[0], self.inner.origin_xy_m[1])
    }

    #[getter]
    fn size_m(&self) -> (f64, f64, f64) {
        (
            self.inner.size_m[0],
            self.inner.size_m[1],
            self.inner.size_m[2],
        )
    }

    #[getter]
    fn copper_op_count(&self) -> usize {
        self.inner.copper_op_count
    }

    #[getter]
    fn via_count(&self) -> usize {
        self.inner.via_count
    }

    #[getter]
    fn port_ids(&self) -> Vec<PySceneId> {
        self.inner
            .port_ids
            .iter()
            .map(|&p| ec_fdtd_3d::SceneId::from(p).into())
            .collect()
    }
}

/// Lowers a cropped subsection of `board` into a 3D FDTD `ContinuousScene`.
#[pyfunction]
fn build_fdtd_scene(board: &PyPcbBoard, crop: &PyBoardCrop3d) -> PyResult<PyBoardFdtdScene> {
    let inner =
        rust_build_fdtd_scene(&board.inner, &crop.inner).map_err(|e| value_err(e.to_string()))?;
    Ok(PyBoardFdtdScene { inner })
}

/// A trace or a pair to test, from port 1 to port 2. The 2.5D profile and the 3D simulation both read it.
#[pyclass(name = "TraceSetup", module = "em_lab.pcb_import", frozen)]
pub struct PyTraceSetup {
    board: Arc<PcbBoard>,
    inner: TraceSetup,
}

#[pymethods]
impl PyTraceSetup {
    #[staticmethod]
    #[pyo3(signature = (board, net, config = None))]
    fn single_ended(board: &PyPcbBoard, net: &str, config: Option<&PyCrossSectionConfig>) -> PyResult<Self> {
        let config = config.map_or_else(CrossSectionConfig::default, |c| c.inner.clone());
        let inner = TraceSetup::single_ended(&board.inner, net, &config).map_err(|e| value_err(e.to_string()))?;
        Ok(Self { board: Arc::new(board.inner.clone()), inner })
    }

    #[staticmethod]
    #[pyo3(signature = (board, net_p, net_n, config = None))]
    fn differential(
        board: &PyPcbBoard,
        net_p: &str,
        net_n: &str,
        config: Option<&PyCrossSectionConfig>,
    ) -> PyResult<Self> {
        let config = config.map_or_else(CrossSectionConfig::default, |c| c.inner.clone());
        let inner =
            TraceSetup::differential(&board.inner, net_p, net_n, &config).map_err(|e| value_err(e.to_string()))?;
        Ok(Self { board: Arc::new(board.inner.clone()), inner })
    }

    /// The same traces between the first and the last place where a port of the 3D simulation fits: on
    /// bare trace, with ground above or below it.
    fn between_ports(&self) -> PyResult<Self> {
        let inner = self.inner.clone().between_ports(&self.board).map_err(|e| value_err(e.to_string()))?;
        Ok(Self { board: self.board.clone(), inner })
    }

    #[getter]
    fn nets(&self) -> Vec<String> {
        self.inner.nets()
    }
    /// Impedance of the ports, of a pair the differential one.
    #[getter]
    fn port_ohms(&self) -> f64 {
        self.inner.port_ohms
    }
    #[getter]
    fn config(&self) -> PyCrossSectionConfig {
        PyCrossSectionConfig { inner: self.inner.config.clone() }
    }

    /// The 2.5D profile.
    fn profile(&self, py: Python<'_>) -> PyResult<PyTraceProfileResults> {
        let inner = py
            .detach(|| TraceAnalysis::new(self.board.clone(), &self.inner)?.run())
            .map_err(|e| value_err(e.to_string()))?;
        Ok(PyTraceProfileResults { inner })
    }

    /// Simulates the traces in 3D, which takes minutes, with or without their branches and pads as in the profile.
    #[pyo3(signature = (context, *, resolution_m = None, margin_m = None))]
    fn simulate(
        &self,
        py: Python<'_>,
        context: &PyGpuContext,
        resolution_m: Option<f64>,
        margin_m: Option<f64>,
    ) -> PyResult<PyTrace3dResults> {
        let defaults = Trace3dConfig::default();
        let config = Trace3dConfig {
            resolution_m: resolution_m.unwrap_or(defaults.resolution_m),
            margin_m: margin_m.unwrap_or(defaults.margin_m),
            ..defaults
        };
        let inner = py
            .detach(|| {
                let simulation = Trace3dScene::new(&self.board, &self.inner, &config)?.simulation(&context.inner)?;
                pollster::block_on(simulation.run())
            })
            .map_err(|e| value_err(e.to_string()))?;
        Ok(PyTrace3dResults { inner })
    }

    fn __repr__(&self) -> String {
        class_repr(
            "TraceSetup",
            &[
                ("nets", format!("{:?}", self.inner.nets())),
                ("port_ohms", float_repr(self.inner.port_ohms)),
            ],
        )
    }
}

/// What [`PyTraceSetup::simulate`] measured.
#[pyclass(name = "Trace3dResults", module = "em_lab.pcb_import", frozen)]
pub struct PyTrace3dResults {
    inner: Trace3dResults,
}

#[pymethods]
impl PyTrace3dResults {
    #[getter]
    fn tdr(&self) -> PyTdrProfile {
        PyTdrProfile { inner: self.inner.tdr.clone() }
    }

    /// Compares the TDR curve of the profile of the same setup with this one, except for the rise time at
    /// each end.
    fn compare(&self, profile: &PyTraceProfileResults) -> PyResult<PyTdrDifference> {
        let inner = self.inner.compare(&profile.inner).map_err(|e| value_err(e.to_string()))?;
        Ok(PyTdrDifference { inner })
    }
}

/// How far the 2.5D profile of a trace is from its 3D simulation.
#[pyclass(name = "TdrDifference", module = "em_lab.pcb_import", frozen)]
pub struct PyTdrDifference {
    inner: TdrDifference,
}

#[pymethods]
impl PyTdrDifference {
    #[getter]
    fn time_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.time_s.clone().into_pyarray(py)
    }
    #[getter]
    fn profile_ohms<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.profile_ohms.clone().into_pyarray(py)
    }
    #[getter]
    fn simulated_ohms<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.simulated_ohms.clone().into_pyarray(py)
    }
    /// The largest error of the profile, as a fraction of the simulated impedance.
    #[getter]
    fn worst(&self) -> f64 {
        self.inner.worst()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPcbBoard>()?;
    m.add_class::<PyCrossSectionConfig>()?;
    m.add_class::<PySliceResult>()?;
    m.add_class::<PyViaJumpResult>()?;
    m.add_class::<PyPlaneGapResult>()?;
    m.add_class::<PyStubResult>()?;
    m.add_class::<PyPathCoverage>()?;
    m.add_class::<PyTraceProfileResults>()?;
    m.add_class::<PyBoardFdtdPort>()?;
    m.add_class::<PyBoardCrop3d>()?;
    m.add_class::<PyBoardFdtdScene>()?;
    m.add_class::<PyTraceSetup>()?;
    m.add_class::<PyTrace3dResults>()?;
    m.add_class::<PyTdrDifference>()?;
    m.add_function(wrap_pyfunction!(slice_single, m)?)?;
    m.add_function(wrap_pyfunction!(slice_differential, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_trace, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_differential_pair, m)?)?;
    m.add_function(wrap_pyfunction!(build_fdtd_scene, m)?)?;
    Ok(())
}
