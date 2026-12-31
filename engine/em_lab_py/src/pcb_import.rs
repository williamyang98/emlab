//! `em_lab.pcb_import`: boards from their files, the traces on them, and their impedance in 2D, 2.5D and 3D.
//!
//! One module in Python for what are `pcb_import`, `pcb_features`, `pcb_impedance` and `pcb_3d` in Rust.

use std::{
    path::PathBuf,
    sync::{Arc, Mutex, PoisonError},
};

use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1};
use pcb_3d::{
    BoardCrop3d, BoardFdtdPort, BoardFdtdScene, TdrDifference, Trace3dConfig, Trace3dResults, Trace3dScene,
    build_fdtd_scene as rust_build_fdtd_scene,
};
use pcb_features::{
    CopperPart, CutCopper, CutLine, ElementId, Elements, FeatureError, Met, PathCoverage, Patterns, PortPlaces, ReferenceNets,
    Route, SignalNets, StructureKind, Structures, StubKind, TraceConfig, TraceFeatures, TraceSetup, extract_trace_path,
    ignored::{IgnoredStretch, stretches_of},
    net_pins, plane_nets, reference_nets,
};
use pcb_impedance::{
    CachedSliceImpedance, CrossSectionConfig, CrossSectionPlan, ImpedanceError, LumpedKind, LumpedPlan, PlaneGapResult,
    SliceCache, SliceResult, SolvedLumped, SolvedSegment, SolvedVia, StubResult, TraceAnalysis, TracePlan,
    TraceProfileResults, TraceSegment, ViaJumpPlan, ViaJumpResult, solve_cross_section,
};
use pcb_import::{BadFiles, PcbBoard, load_gerber_bundle, load_gerber_dir, load_kicad_pcb};
use pyo3::{prelude::*, types::PyDict};

use via_25d::Via25dConfig;

use crate::{
    fdtd_3d::{PyContinuousScene, PySceneId},
    fields::{class_repr, float_repr, set_fields},
    gpu::PyGpuContext,
    pcb_stackup::PyPcbStackup,
    rf_math::PyTdrProfile,
    value_err,
    via_25d::PyVia25dConfig,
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

    /// Loads a `PcbBoard` from a KiCad board file (`.kicad_pcb`), with its stackup and nets.
    ///
    /// Zones have the copper that they were saved with, so fill them in KiCad first. `import_problems` says
    /// if some have none. With `keep_readable`, holes without a valid diameter are listed there too, and
    /// don't raise `ValueError`.
    #[staticmethod]
    #[pyo3(signature = (path, stackup = None, *, keep_readable = false))]
    fn from_kicad_pcb(path: PathBuf, stackup: Option<&PyPcbStackup>, keep_readable: bool) -> PyResult<Self> {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| value_err(format!("{} can't be opened: {e}", path.display())))?;
        let name = path.file_name().map_or_else(|| "board".into(), |name| name.to_string_lossy());
        let stackup = stackup.map(|s| s.inner.clone());
        let inner =
            load_kicad_pcb(&name, &text, stackup, bad_files(keep_readable)).map_err(|e| value_err(e.to_string()))?;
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

    /// The nets that count as ground unless `TraceConfig.reference_nets` says otherwise: those
    /// named like ground, and those named like a supply that have a plane.
    fn reference_nets(&self) -> Vec<String> {
        reference_nets(&self.inner)
    }

    /// The nets with a pour large enough to carry a return current.
    fn plane_nets(&self) -> Vec<String> {
        plane_nets(&self.inner)
    }

    /// What each piece of copper is: trace segments, pads, vias, planes and the openings in them.
    fn elements(&self, py: Python<'_>) -> PyElements {
        py.detach(|| {
            let inner = Elements::find(&self.inner);
            PyElements { text: inner.to_text(&self.inner), inner }
        })
    }

    /// What belongs together by its shape: the traces that run as a pair, found by how close they run and by their names.
    fn patterns(&self, py: Python<'_>) -> PyPatterns {
        py.detach(|| {
            let inner = Patterns::find(&self.inner, &Elements::copper_of(&self.inner));
            PyPatterns { text: inner.to_text(&self.inner), inner }
        })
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

/// The pieces that a board is made of, found without knowing which trace is asked for.
///
/// `print` it for one line for each, in millimetres, and last what is nearly one and why not.
#[pyclass(name = "Elements", module = "em_lab.pcb_import", frozen)]
pub struct PyElements {
    inner: Elements,
    text: String,
}

#[pymethods]
impl PyElements {
    /// All of them in metres, with their outlines.
    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner).map_err(|e| value_err(e.to_string()))
    }

    fn __str__(&self) -> &str {
        &self.text
    }

    fn __repr__(&self) -> String {
        let found = &self.inner;
        class_repr(
            "Elements",
            &[
                ("traces", found.traces.len().to_string()),
                ("areas", found.areas.len().to_string()),
                ("vias", found.vias.len().to_string()),
                ("planes", found.planes.len().to_string()),
                ("openings", found.openings.len().to_string()),
            ],
        )
    }
}

/// What belongs together on a board by its shape, found without knowing which trace is asked for. It has the pairs so far.
///
/// `print` it for one line for each pair and each stretch of it, in millimetres, and last what is nearly one and why not.
#[pyclass(name = "Patterns", module = "em_lab.pcb_import", frozen)]
pub struct PyPatterns {
    inner: Patterns,
    text: String,
}

#[pymethods]
impl PyPatterns {
    /// The nets of each pair, the positive one first if their names say which it is.
    #[getter]
    fn pairs(&self) -> Vec<(String, String)> {
        self.inner.pairs.iter().map(|pair| pair.nets.clone().into()).collect()
    }

    /// The pair that `net` is one of, as in `pairs`.
    fn pair_of(&self, net: &str) -> Option<(String, String)> {
        self.inner.pair_of(net).map(|pair| pair.nets.clone().into())
    }

    /// All of them in metres, with the trace segments of `PcbBoard.elements()` that they were made from.
    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner).map_err(|e| value_err(e.to_string()))
    }

    fn __str__(&self) -> &str {
        &self.text
    }

    fn __repr__(&self) -> String {
        class_repr("Patterns", &[("pairs", self.inner.pairs.len().to_string())])
    }
}

/// From where to where, whether a port fits there, and why or why not.
type PortStretchTuple = ((f64, f64), bool, String);

/// The way of a signal from port 1 to port 2, with all that it meets in order.
///
/// `print` it for one line for each thing and each port, in millimetres and degrees.
#[pyclass(name = "Route", module = "em_lab.pcb_import", frozen)]
pub struct PyRoute {
    inner: Route,
    text: String,
}

#[pymethods]
impl PyRoute {
    /// From port 1 to port 2, with the height of the vias.
    #[getter]
    fn length_m(&self) -> f64 {
        self.inner.length_m
    }

    /// How much longer the second trace of a pair is than the first. `None` for a single trace.
    #[getter]
    fn partner_longer_m(&self) -> Option<f64> {
        self.inner.partner_longer_m()
    }

    /// What the signal meets, in its order: its kind, and from where to where from port 1.
    #[getter]
    fn stops(&self) -> Vec<(&'static str, (f64, f64))> {
        let kind = |met: Met<'_>| match met {
            Met::Via(_) => "via",
            Met::Bend(_) => "bend",
            Met::Width(_) => "width",
            Met::Stub(stub) if matches!(stub.kind, StubKind::Pad(_)) => "pad",
            Met::Stub(_) => "branch",
            Met::Opening(_) => "opening",
        };
        self.inner.stops().iter().map(|stop| (kind(stop.met), stop.range_m.into())).collect()
    }

    /// All of it in metres and radians.
    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner).map_err(|e| value_err(e.to_string()))
    }

    fn __str__(&self) -> &str {
        &self.text
    }

    fn __repr__(&self) -> String {
        let nets = format!("{:?}", self.inner.setup.nets());
        class_repr("Route", &[("nets", nets), ("length_m", float_repr(self.inner.length_m))])
    }
}

/// What a trace is solved as from port 1 to port 2, with the elements of the board that each part was made from.
///
/// `print` it for each as a tree, in millimetres, and then what no structure has.
#[pyclass(name = "Structures", module = "em_lab.pcb_import", frozen)]
pub struct PyStructures {
    inner: Structures,
    /// Of the openings that no structure has.
    openings_left: Vec<&'static str>,
    text: String,
}

#[pymethods]
impl PyStructures {
    /// Each in the order of the signal: its kind, and from where to where from port 1.
    #[getter]
    fn all(&self) -> Vec<(&'static str, (f64, f64))> {
        let kind = |kind: StructureKind| match kind {
            StructureKind::Line => "line",
            StructureKind::Transition => "transition",
            StructureKind::Pad => "pad",
            StructureKind::Branch => "branch",
            StructureKind::Gap => "gap",
        };
        self.inner.all.iter().map(|one| (kind(one.kind), one.range_m.into())).collect()
    }

    /// What no structure has, and why: openings that the trace goes over, and copper of its nets.
    #[getter]
    fn rest(&self) -> Vec<(&'static str, String)> {
        let kind = |id: ElementId| match id {
            ElementId::Trace(_) => "trace",
            ElementId::Area(_) => "area",
            ElementId::Via(_) => "via",
            ElementId::Plane(_) => "plane",
            ElementId::Opening(_) => "opening",
        };
        let openings = self.openings_left.iter().map(|reason| ("opening", (*reason).to_owned()));
        openings.chain(self.inner.rest.iter().map(|one| (kind(one.element), one.reason.to_string()))).collect()
    }

    /// All of it in metres, with the numbers of the elements in `PcbBoard.elements()`.
    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner).map_err(|e| value_err(e.to_string()))
    }

    fn __str__(&self) -> &str {
        &self.text
    }

    fn __repr__(&self) -> String {
        class_repr("Structures", &[("all", self.inner.all.len().to_string()), ("rest", self.rest().len().to_string())])
    }
}

/// Which stretch of a trace is tested, over which ground, and against what. The profile and the 3D simulation both read it.
#[pyclass(name = "TraceConfig", module = "em_lab.pcb_import", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyTraceConfig {
    pub(crate) inner: TraceConfig,
}

impl PyTraceConfig {
    fn changed(mut cfg: TraceConfig, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        set_fields(function, fields, |name, value| {
            match name {
                "ends" => cfg.ends = value.extract::<Option<(String, String)>>()?.map(|(a, b)| [a, b]),
                "range_m" => cfg.range_m = value.extract::<Option<(f64, f64)>>()?.map(|(a, b)| [a, b]),
                "reference_nets" => cfg.reference_nets = value.extract()?,
                "branches" => cfg.branches = value.extract()?,
                "target_z0_ohms" => cfg.target_z0_ohms = value.extract()?,
                "f_max_hz" => cfg.f_max_hz = value.extract()?,
                "tolerance" => cfg.tolerance = value.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        Ok(Self { inner: cfg })
    }

    fn or_default(config: Option<&Self>) -> TraceConfig {
        config.map_or_else(TraceConfig::default, |config| config.inner.clone())
    }
}

#[pymethods]
impl PyTraceConfig {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(TraceConfig::default(), "TraceConfig", fields)
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(self.inner.clone(), "replace", changes)
    }

    #[getter]
    fn ends(&self) -> Option<(String, String)> {
        self.inner.ends.clone().map(|[start, end]| (start, end))
    }
    #[getter]
    fn range_m(&self) -> Option<(f64, f64)> {
        self.inner.range_m.map(|[start, end]| (start, end))
    }
    #[getter]
    fn reference_nets(&self) -> Option<Vec<String>> {
        self.inner.reference_nets.clone()
    }
    #[getter]
    fn branches(&self) -> bool {
        self.inner.branches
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
    fn tolerance(&self) -> f64 {
        self.inner.tolerance
    }

    fn __repr__(&self) -> String {
        class_repr(
            "TraceConfig",
            &[
                ("ends", format!("{:?}", self.inner.ends)),
                ("range_m", format!("{:?}", self.inner.range_m)),
                ("branches", if self.inner.branches { "True" } else { "False" }.to_owned()),
            ],
        )
    }
}

/// How the cuts across a trace are placed, and solved in 2D.
#[pyclass(name = "CrossSectionConfig", module = "em_lab.pcb_import", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyCrossSectionConfig {
    pub(crate) inner: CrossSectionConfig,
}

impl PyCrossSectionConfig {
    fn changed(mut cfg: CrossSectionConfig, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        set_fields(function, fields, |name, value| {
            match name {
                "half_width_m" => cfg.half_width_m = value.extract()?,
                "resolution_m" => cfg.resolution_m = value.extract()?,
                "max_cell_m" => cfg.max_cell_m = value.extract()?,
                "air_margin_m" => cfg.air_margin_m = value.extract()?,
                "sample_step_m" => cfg.sample_step_m = value.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        Ok(Self { inner: cfg })
    }

    fn or_default(config: Option<&Self>) -> CrossSectionConfig {
        config.map_or_else(CrossSectionConfig::default, |config| config.inner.clone())
    }
}

#[pymethods]
impl PyCrossSectionConfig {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(CrossSectionConfig::default(), "CrossSectionConfig", fields)
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(self.inner.clone(), "replace", changes)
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
    pub half_width_m: f64,
    pub pair_gap_m: Option<f64>,
    /// The net that stands in for ground, for want of ground above or below.
    pub borrowed_ground: Option<String>,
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
            half_width_m: s.half_width_m,
            pair_gap_m: s.pair_gap_m,
            borrowed_ground: s.borrowed_ground,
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
    pub antipad_diameter_m: f64,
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
            antipad_diameter_m: v.antipad_diameter_m,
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
    /// The gaps in the planes under the trace.
    #[getter]
    fn plane_gaps(&self) -> Vec<PyPlaneGapResult> {
        self.inner.plane_gaps.iter().cloned().map(PyPlaneGapResult::from).collect()
    }
    /// The mean impedance of the trace by length, without its vias (ohms).
    #[getter]
    fn mean_ohms(&self) -> f64 {
        self.inner.mean_ohms()
    }
    /// The share of the trace's length, without its vias, whose impedance is within `tolerance` of `ohms`, or of the
    /// target without it. The share and `tolerance` are fractions. With `mean_ohms`, it says how even the impedance is.
    #[pyo3(signature = (tolerance, ohms = None))]
    fn share_within(&self, tolerance: f64, ohms: Option<f64>) -> f64 {
        self.inner.share_near(ohms.unwrap_or(self.inner.target_z0_ohms), tolerance)
    }

    /// The branches and pads that load the trace.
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

/// Solves the cut along `line` without the interpreter.
fn solve_slice(
    py: Python<'_>,
    board: &PyPcbBoard,
    line: CutLine<'_>,
    cuts: Option<&PyCrossSectionConfig>,
    reference_nets: Option<Vec<String>>,
) -> PyResult<PySliceResult> {
    let cuts = PyCrossSectionConfig::or_default(cuts);
    let solve = || {
        let references = ReferenceNets::checked(&board.inner, reference_nets.as_deref())?;
        solve_cross_section(&board.inner, &references, line, &cuts, None)
    };
    Ok(py.detach(solve).map_err(|e: ImpedanceError| value_err(e.to_string()))?.into())
}

/// Solves one cut across the trace of `net`.
#[pyfunction]
#[pyo3(signature = (board, x_m, y_m, cut_dx, cut_dy, layer, net, cuts = None, *, reference_nets = None))]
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
    cuts: Option<&PyCrossSectionConfig>,
    reference_nets: Option<Vec<String>>,
) -> PyResult<PySliceResult> {
    let line = CutLine { center: [x_m, y_m], direction: [cut_dx, cut_dy], layer, nets: SignalNets::Single(net) };
    solve_slice(py, board, line, cuts, reference_nets)
}

/// Solves one cut across the pair `(net_p, net_n)`.
#[pyfunction]
#[pyo3(signature = (board, x_m, y_m, cut_dx, cut_dy, layer, net_p, net_n, cuts = None, *, reference_nets = None))]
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
    cuts: Option<&PyCrossSectionConfig>,
    reference_nets: Option<Vec<String>>,
) -> PyResult<PySliceResult> {
    let nets = SignalNets::Differential { pos: net_p, neg: net_n };
    let line = CutLine { center: [x_m, y_m], direction: [cut_dx, cut_dy], layer, nets };
    solve_slice(py, board, line, cuts, reference_nets)
}

/// A piece of copper in a cut across a trace.
#[pyclass(name = "CutCopper", module = "em_lab.pcb_import", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyCutCopper {
    pub layer: usize,
    pub net: Option<String>,
    /// What it is on the board: `trace`, `pad`, `pour` or `copper`.
    pub role: &'static str,
    /// What it is to the trace: `signal`, `partner`, `ground`, `floating` or `other`.
    pub part: &'static str,
    pub across_m: (f64, f64),
}

#[pymethods]
impl PyCutCopper {
    fn __repr__(&self) -> String {
        class_repr(
            "CutCopper",
            &[
                ("layer", self.layer.to_string()),
                ("net", self.net.as_ref().map_or("None".into(), |net| format!("{net:?}"))),
                ("part", format!("{:?}", self.part)),
                ("across_m", format!("({}, {})", float_repr(self.across_m.0), float_repr(self.across_m.1))),
            ],
        )
    }
}

impl From<&CutCopper> for PyCutCopper {
    fn from(c: &CutCopper) -> Self {
        let part = match c.part {
            CopperPart::Signal => "signal",
            CopperPart::Partner => "partner",
            CopperPart::Ground => "ground",
            CopperPart::Floating => "floating",
            CopperPart::Other => "other",
        };
        Self { layer: c.layer, net: c.net.clone(), role: c.role.label(), part, across_m: c.across_m.into() }
    }
}

/// A cut across the trace, and the stretch of it that the cut stands for.
#[pyclass(name = "CrossSectionPlan", module = "em_lab.pcb_import", frozen, eq)]
#[derive(Clone, PartialEq)]
pub struct PyCrossSectionPlan {
    #[pyo3(get)]
    pub distance_m: f64,
    #[pyo3(get)]
    pub range_m: (f64, f64),
    #[pyo3(get)]
    pub pos: (f64, f64),
    #[pyo3(get)]
    pub cut_dir: (f64, f64),
    #[pyo3(get)]
    pub layer: usize,
    #[pyo3(get)]
    pub trace_width_m: f64,
    #[pyo3(get)]
    pub half_width_m: f64,
    #[pyo3(get)]
    pub pair_gap_m: Option<f64>,
    #[pyo3(get)]
    pub copper: Vec<PyCutCopper>,
    #[pyo3(get)]
    pub ground_above: Option<usize>,
    #[pyo3(get)]
    pub ground_below: Option<usize>,
    place: Place,
}

#[pymethods]
impl PyCrossSectionPlan {
    /// Solves this cut alone, for `TracePlan.cascade`.
    fn solve(&self, py: Python<'_>) -> PyResult<PySolvedCrossSection> {
        let inner = py.detach(|| self.place.solve_cut()).map_err(|e| value_err(e.to_string()))?;
        Ok(PySolvedCrossSection { piece: self.clone(), inner })
    }

    fn __repr__(&self) -> String {
        class_repr(
            "CrossSectionPlan",
            &[
                ("distance_m", float_repr(self.distance_m)),
                ("layer", self.layer.to_string()),
                ("trace_width_m", float_repr(self.trace_width_m)),
                ("ground_above", option_repr(self.ground_above)),
                ("ground_below", option_repr(self.ground_below)),
            ],
        )
    }
}

impl PyCrossSectionPlan {
    fn new(cut: &CrossSectionPlan, place: Place) -> Self {
        Self {
            distance_m: cut.distance_m,
            range_m: cut.range_m.into(),
            pos: cut.pos.into(),
            cut_dir: cut.cut_dir.into(),
            layer: cut.layer,
            trace_width_m: cut.trace_width_m,
            half_width_m: cut.half_width_m,
            pair_gap_m: cut.pair_gap_m,
            copper: cut.copper.iter().map(Into::into).collect(),
            ground_above: cut.ground_above,
            ground_below: cut.ground_below,
            place,
        }
    }
}

/// A copper layer at a via.
#[pyclass(name = "ViaLayerPlan", module = "em_lab.pcb_import", frozen, eq, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyViaLayerPlan {
    pub layer: usize,
    pub is_drilled: bool,
    pub has_pad: bool,
    pub pad_diameter_m: Option<f64>,
    pub is_plane: bool,
    pub ground_radius_m: Option<f64>,
    pub is_slot: bool,
}

#[pymethods]
impl PyViaLayerPlan {
    fn __repr__(&self) -> String {
        let bool_repr = |value: bool| if value { "True" } else { "False" }.to_owned();
        class_repr(
            "ViaLayerPlan",
            &[
                ("layer", self.layer.to_string()),
                ("is_drilled", bool_repr(self.is_drilled)),
                ("has_pad", bool_repr(self.has_pad)),
                ("pad_diameter_m", self.pad_diameter_m.map_or("None".into(), float_repr)),
                ("is_plane", bool_repr(self.is_plane)),
                ("ground_radius_m", self.ground_radius_m.map_or("None".into(), float_repr)),
                ("is_slot", bool_repr(self.is_slot)),
            ],
        )
    }
}

/// A via of the trace, or the two of a pair, as the 2.5D via solver gets it.
#[pyclass(name = "ViaJumpPlan", module = "em_lab.pcb_import", frozen, eq)]
#[derive(Clone, PartialEq)]
pub struct PyViaJumpPlan {
    #[pyo3(get)]
    pub distance_m: f64,
    #[pyo3(get)]
    pub range_m: (f64, f64),
    #[pyo3(get)]
    pub length_m: f64,
    #[pyo3(get)]
    pub center: (f64, f64),
    #[pyo3(get)]
    pub barrels: Vec<(f64, f64)>,
    #[pyo3(get)]
    pub via_pitch_m: Option<f64>,
    #[pyo3(get)]
    pub entry_layer: usize,
    #[pyo3(get)]
    pub exit_layer: usize,
    #[pyo3(get)]
    pub drill_diameter_m: f64,
    #[pyo3(get)]
    pub pad_diameter_m: f64,
    #[pyo3(get)]
    pub layers: Vec<PyViaLayerPlan>,
    #[pyo3(get)]
    pub return_vias: Vec<(f64, f64)>,
    #[pyo3(get)]
    pub zone_radius_m: f64,
    #[pyo3(get)]
    pub model: PyVia25dConfig,
    place: Place,
}

#[pymethods]
impl PyViaJumpPlan {
    /// Solves this via alone, for `TracePlan.cascade`. Another `model` shows what it would do to the trace.
    #[pyo3(signature = (model = None))]
    fn solve(&self, py: Python<'_>, model: Option<&PyVia25dConfig>) -> PyResult<PySolvedViaJump> {
        let model = &model.unwrap_or(&self.model).inner;
        let inner = py.detach(|| self.place.solve_via(model)).map_err(|e| value_err(e.to_string()))?;
        Ok(PySolvedViaJump { piece: self.clone(), inner })
    }

    fn __repr__(&self) -> String {
        class_repr(
            "ViaJumpPlan",
            &[
                ("distance_m", float_repr(self.distance_m)),
                ("center", format!("({}, {})", float_repr(self.center.0), float_repr(self.center.1))),
                ("entry_layer", self.entry_layer.to_string()),
                ("exit_layer", self.exit_layer.to_string()),
                ("return_vias", format!("<{} vias>", self.return_vias.len())),
            ],
        )
    }
}

impl PyViaJumpPlan {
    fn new(via: &ViaJumpPlan, place: Place) -> Self {
        let layers = via.layers.iter().map(|layer| PyViaLayerPlan {
            layer: layer.layer,
            is_drilled: layer.is_drilled,
            has_pad: layer.pad_diameter_m.is_some(),
            pad_diameter_m: layer.pad_diameter_m,
            is_plane: layer.is_plane,
            ground_radius_m: layer.ground_radius_m,
            is_slot: layer.is_slot,
        });
        let points = |points: &[[f64; 2]]| points.iter().map(|&p| p.into()).collect();
        Self {
            distance_m: via.distance_m,
            range_m: (via.distance_m, via.distance_m + via.length_m),
            length_m: via.length_m,
            center: via.center.into(),
            barrels: points(&via.barrels),
            via_pitch_m: via.via_pitch_m,
            entry_layer: via.entry_layer,
            exit_layer: via.exit_layer,
            drill_diameter_m: via.drill_diameter_m,
            pad_diameter_m: via.pad_diameter_m,
            layers: layers.collect(),
            return_vias: points(&via.return_vias),
            zone_radius_m: via.zone_radius_m,
            model: via.model.clone().into(),
            place,
        }
    }
}

/// Something that loads the trace, but is no stretch of it.
#[pyclass(name = "LumpedPlan", module = "em_lab.pcb_import", frozen, eq)]
#[derive(Clone, PartialEq)]
pub struct PyLumpedPlan {
    /// `pad`, `branch` or `plane_gap`.
    #[pyo3(get)]
    pub kind: &'static str,
    #[pyo3(get)]
    pub net: String,
    #[pyo3(get)]
    pub at: (f64, f64),
    #[pyo3(get)]
    pub layer: usize,
    #[pyo3(get)]
    pub trace_layer: usize,
    #[pyo3(get)]
    pub range_m: (f64, f64),
    #[pyo3(get)]
    pub branch_length_m: f64,
    place: Place,
}

#[pymethods]
impl PyLumpedPlan {
    /// Solves this pad, branch or gap alone, for `TracePlan.cascade`.
    fn solve(&self, py: Python<'_>) -> PyResult<PySolvedLumped> {
        let inner = py.detach(|| self.place.solve_lumped()).map_err(|e| value_err(e.to_string()))?;
        Ok(PySolvedLumped { piece: self.clone(), inner })
    }

    fn __repr__(&self) -> String {
        class_repr(
            "LumpedPlan",
            &[
                ("kind", format!("{:?}", self.kind)),
                ("net", format!("{:?}", self.net)),
                ("layer", self.layer.to_string()),
                ("range_m", format!("({}, {})", float_repr(self.range_m.0), float_repr(self.range_m.1))),
            ],
        )
    }
}

impl PyLumpedPlan {
    fn new(lumped: &LumpedPlan, place: Place) -> Self {
        Self {
            kind: match lumped.kind {
                LumpedKind::Pad => "pad",
                LumpedKind::Branch => "branch",
                LumpedKind::PlaneGap => "plane_gap",
            },
            net: lumped.net.clone(),
            at: lumped.at.into(),
            layer: lumped.layer,
            trace_layer: lumped.trace_layer,
            range_m: lumped.range_m.into(),
            branch_length_m: lumped.branch_length_m,
            place,
        }
    }
}

/// A plan, and the cuts of it that were solved piece by piece, for those that look the same.
struct PlanOfPieces {
    plan: TracePlan,
    cache: Mutex<SliceCache>,
}

/// Where a piece is in its plan.
#[derive(Clone)]
struct Place {
    plan: Arc<PlanOfPieces>,
    /// Of the segments, or of the lumped elements.
    index: usize,
}

/// Two pieces are equal if they look the same, also in different plans.
impl PartialEq for Place {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Place {
    /// A copy, so that several pieces can be solved at the same time.
    fn cache(&self) -> SliceCache {
        self.plan.cache.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn solve_cut(&self) -> Result<CachedSliceImpedance, ImpedanceError> {
        let TraceSegment::CrossSection(cut) = &self.plan.plan.segments[self.index] else {
            unreachable!("a cross-section has the place of one");
        };
        let mut cache = self.cache();
        let solved = self.plan.plan.solve_cut(cut, &mut cache)?;
        let mut shared = self.plan.cache.lock().unwrap_or_else(PoisonError::into_inner);
        cache.into_iter().for_each(|(signature, solved)| {
            shared.entry(signature).or_insert(solved);
        });
        Ok(solved)
    }

    fn solve_via(&self, model: &Via25dConfig) -> Result<SolvedVia, ImpedanceError> {
        let TraceSegment::ViaJump(via) = &self.plan.plan.segments[self.index] else {
            unreachable!("a via has the place of one");
        };
        self.plan.plan.solve_via(via, model)
    }

    fn solve_lumped(&self) -> Result<SolvedLumped, ImpedanceError> {
        self.plan.plan.solve_lumped(&self.plan.plan.lumped[self.index], &mut self.cache())
    }
}

/// The impedance of a cut.
#[pyclass(name = "SolvedCrossSection", module = "em_lab.pcb_import", frozen, from_py_object)]
#[derive(Clone)]
pub struct PySolvedCrossSection {
    #[pyo3(get)]
    piece: PyCrossSectionPlan,
    inner: CachedSliceImpedance,
}

#[pymethods]
impl PySolvedCrossSection {
    /// Of a pair, the differential one.
    #[getter]
    fn z0_ohms(&self) -> f64 {
        self.inner.z_diff_ohms.or(self.inner.z0_ohms).unwrap_or(f64::NAN)
    }
    #[getter]
    fn z_common_ohms(&self) -> Option<f64> {
        self.inner.z_common_ohms
    }
    #[getter]
    fn eps_eff(&self) -> f64 {
        self.inner.eps_eff
    }

    /// A copy with other values, to see what they do to the trace.
    #[pyo3(signature = (*, z0_ohms = None, eps_eff = None))]
    fn replace(&self, z0_ohms: Option<f64>, eps_eff: Option<f64>) -> PyResult<Self> {
        let is_ok = |value: Option<f64>, lowest: f64| value.is_none_or(|v| v.is_finite() && v >= lowest);
        if !is_ok(z0_ohms, f64::MIN_POSITIVE) || !is_ok(eps_eff, 1.0) {
            return Err(value_err("z0_ohms has to be above 0, and eps_eff at least 1"));
        }
        let mut new = self.clone();
        if let Some(z0_ohms) = z0_ohms {
            let of_pair = new.inner.z_diff_ohms.is_some();
            *(if of_pair { &mut new.inner.z_diff_ohms } else { &mut new.inner.z0_ohms }) = Some(z0_ohms);
        }
        new.inner.eps_eff = eps_eff.unwrap_or(new.inner.eps_eff);
        Ok(new)
    }

    fn __repr__(&self) -> String {
        class_repr(
            "SolvedCrossSection",
            &[
                ("distance_m", float_repr(self.piece.distance_m)),
                ("z0_ohms", float_repr(self.z0_ohms())),
                ("eps_eff", float_repr(self.inner.eps_eff)),
            ],
        )
    }
}

/// The model of a via with its values.
#[pyclass(name = "SolvedViaJump", module = "em_lab.pcb_import", frozen, from_py_object)]
#[derive(Clone)]
pub struct PySolvedViaJump {
    #[pyo3(get)]
    piece: PyViaJumpPlan,
    inner: SolvedVia,
}

#[pymethods]
impl PySolvedViaJump {
    /// What was solved: that of `piece`, or another one in its place.
    #[getter]
    fn model(&self) -> PyVia25dConfig {
        self.inner.model.clone().into()
    }
    #[getter]
    fn core_z_ohms(&self) -> f64 {
        self.inner.network.core_z_ohms
    }
    #[getter]
    fn z0_ohms(&self) -> f64 {
        self.inner.z0_ohms()
    }
    #[getter]
    fn pair_coupling_f(&self) -> (f64, f64) {
        self.inner.pair_coupling_f.into()
    }
    #[getter]
    fn caveats(&self) -> Vec<String> {
        self.inner.caveats.clone()
    }

    fn __repr__(&self) -> String {
        class_repr(
            "SolvedViaJump",
            &[("distance_m", float_repr(self.piece.distance_m)), ("z0_ohms", float_repr(self.z0_ohms()))],
        )
    }
}

/// Something that a [`PyTracePlan`] leaves out, as it hardly changes the impedance.
#[pyclass(name = "Ignored", module = "em_lab.pcb_import", frozen, get_all)]
pub struct PyIgnored {
    name: String,
    reason: String,
    range_m: (f64, f64),
    share: f64,
}

#[pymethods]
impl PyIgnored {
    fn __repr__(&self) -> String {
        let text = |value: &str| format!("{value:?}");
        class_repr("Ignored", &[("name", text(&self.name)), ("reason", text(&self.reason))])
    }
}

/// What a pad, branch or gap adds to the trace.
#[pyclass(name = "SolvedLumped", module = "em_lab.pcb_import", frozen, from_py_object)]
#[derive(Clone)]
pub struct PySolvedLumped {
    #[pyo3(get)]
    piece: PyLumpedPlan,
    inner: SolvedLumped,
}

#[pymethods]
impl PySolvedLumped {
    /// Of a pad or a branch, at low frequency.
    #[getter]
    fn capacitance_f(&self) -> Option<f64> {
        self.inner.capacitance_f()
    }
    /// Of a gap.
    #[getter]
    fn inductance_h(&self) -> Option<f64> {
        self.inner.inductance_h()
    }

    fn __repr__(&self) -> String {
        let repr = |value: Option<f64>| value.map_or("None".into(), float_repr);
        class_repr(
            "SolvedLumped",
            &[
                ("kind", format!("{:?}", self.piece.kind)),
                ("capacitance_f", repr(self.capacitance_f())),
                ("inductance_h", repr(self.inductance_h())),
            ],
        )
    }
}

/// What `TracePlan.cascade` takes.
#[derive(FromPyObject)]
#[expect(clippy::large_enum_variant, reason = "there are few of them")]
enum PySolvedPiece {
    CrossSection(PySolvedCrossSection),
    ViaJump(PySolvedViaJump),
    Lumped(PySolvedLumped),
}

/// One of the segments of a `TracePlan`.
#[derive(IntoPyObject)]
#[expect(clippy::large_enum_variant, reason = "it becomes a Python object at once")]
pub enum PyTraceSegment {
    CrossSection(PyCrossSectionPlan),
    ViaJump(PyViaJumpPlan),
}

/// What is solved to get the impedance of a trace or a pair, measured on the board without solving a field.
#[pyclass(name = "TracePlan", module = "em_lab.pcb_import", frozen)]
pub struct PyTracePlan {
    inner: Arc<PlanOfPieces>,
}

impl PyTracePlan {
    fn place(&self, index: usize) -> Place {
        Place { plan: self.inner.clone(), index }
    }
}

#[pymethods]
impl PyTracePlan {
    #[getter]
    fn net_names(&self) -> Vec<String> {
        self.inner.plan.net_names.clone()
    }
    #[getter]
    fn is_differential(&self) -> bool {
        self.inner.plan.is_differential()
    }
    #[getter]
    fn port_ohms(&self) -> f64 {
        self.inner.plan.port_ohms
    }
    #[getter]
    fn total_length_m(&self) -> f64 {
        self.inner.plan.total_length_m
    }
    #[getter]
    fn coverage(&self) -> Vec<PyPathCoverage> {
        self.inner.plan.coverage.iter().cloned().map(Into::into).collect()
    }
    /// The way of the signal, in its order.
    #[getter]
    fn segments(&self) -> Vec<PyTraceSegment> {
        let segments = self.inner.plan.segments.iter().enumerate().map(|(i, segment)| match segment {
            TraceSegment::CrossSection(cut) => {
                PyTraceSegment::CrossSection(PyCrossSectionPlan::new(cut, self.place(i)))
            }
            TraceSegment::ViaJump(via) => PyTraceSegment::ViaJump(PyViaJumpPlan::new(via, self.place(i))),
        });
        segments.collect()
    }
    /// The cuts among the segments.
    #[getter]
    fn cross_sections(&self) -> Vec<PyCrossSectionPlan> {
        self.segments().into_iter().filter_map(|segment| match segment {
            PyTraceSegment::CrossSection(cut) => Some(cut),
            PyTraceSegment::ViaJump(_) => None,
        }).collect()
    }
    /// The vias among the segments.
    #[getter]
    fn via_jumps(&self) -> Vec<PyViaJumpPlan> {
        self.segments().into_iter().filter_map(|segment| match segment {
            PyTraceSegment::ViaJump(via) => Some(via),
            PyTraceSegment::CrossSection(_) => None,
        }).collect()
    }
    /// What loads the trace beside its way.
    #[getter]
    fn lumped(&self) -> Vec<PyLumpedPlan> {
        self.inner.plan.lumped.iter().enumerate().map(|(i, lumped)| PyLumpedPlan::new(lumped, self.place(i))).collect()
    }
    #[getter]
    fn caveats(&self) -> Vec<String> {
        self.inner.plan.caveats.clone()
    }

    /// What is ignored, along the trace. `None` before [`Self::simplify`].
    #[getter]
    fn ignored(&self) -> Option<Vec<PyIgnored>> {
        let plan = &self.inner.plan;
        let ignored = plan.features.ignored.as_deref()?;
        let one = |one: &IgnoredStretch| PyIgnored {
            name: one.name(&plan.board, &plan.features),
            reason: one.most.reason(&plan.board),
            range_m: one.range_m.into(),
            share: one.most.share,
        };
        Some(stretches_of(ignored).iter().map(one).collect())
    }

    /// The plan without what changes the impedance by less than the tolerance of its config.
    fn simplify(&self, py: Python<'_>) -> PyResult<Self> {
        let plan = &self.inner.plan;
        let simple = py.detach(|| plan.ignoring(plan.small_ones(&plan.score())));
        let plan = simple.map_err(|e| value_err(e.to_string()))?;
        Ok(Self { inner: Arc::new(PlanOfPieces { plan, cache: Mutex::default() }) })
    }

    /// Solves all of it and joins the results.
    fn solve(&self, py: Python<'_>) -> PyResult<PyTraceProfileResults> {
        let inner =
            py.detach(|| TraceAnalysis::new(self.inner.plan.clone()).run()).map_err(|e| value_err(e.to_string()))?;
        Ok(PyTraceProfileResults { inner })
    }

    /// Joins pieces of this plan that were solved one by one, in any order.
    fn cascade(&self, py: Python<'_>, solved: Vec<PySolvedPiece>) -> PyResult<PyTraceProfileResults> {
        let plan = &self.inner.plan;
        let mut segments: Vec<Option<SolvedSegment>> = plan.segments.iter().map(|_| None).collect();
        let mut lumped: Vec<Option<SolvedLumped>> = plan.lumped.iter().map(|_| None).collect();
        for piece in solved {
            let place = match &piece {
                PySolvedPiece::CrossSection(cut) => &cut.piece.place,
                PySolvedPiece::ViaJump(via) => &via.piece.place,
                PySolvedPiece::Lumped(lumped) => &lumped.piece.place,
            };
            if !Arc::ptr_eq(&place.plan, &self.inner) {
                return Err(value_err("a piece belongs to another plan"));
            }
            let index = place.index;
            let is_twice = match piece {
                PySolvedPiece::CrossSection(cut) => {
                    segments[index].replace(SolvedSegment::CrossSection(cut.inner)).is_some()
                }
                PySolvedPiece::ViaJump(via) => {
                    segments[index].replace(SolvedSegment::ViaJump(Box::new(via.inner))).is_some()
                }
                PySolvedPiece::Lumped(one) => lumped[index].replace(one.inner).is_some(),
            };
            if is_twice {
                return Err(value_err("a piece is in the list twice"));
            }
        }
        if let Some(i) = segments.iter().position(Option::is_none) {
            let [from, to] = plan.segments[i].range_m().map(|m| m * 1e3);
            return Err(value_err(format!("the segment from {from:.2} to {to:.2} mm is missing")));
        }
        let segments: Vec<_> = segments.into_iter().flatten().map(Ok).collect();
        let lumped: Vec<_> = lumped.into_iter().map(|one| Ok(one.unwrap_or(SolvedLumped::LEFT_OUT))).collect();
        let inner = py.detach(|| plan.cascade(&segments, &lumped)).map_err(|e| value_err(e.to_string()))?;
        Ok(PyTraceProfileResults { inner })
    }

    fn __repr__(&self) -> String {
        class_repr(
            "TracePlan",
            &[
                ("net_names", format!("{:?}", self.inner.plan.net_names)),
                ("total_length_m", float_repr(self.inner.plan.total_length_m)),
                ("cross_sections", format!("<{}>", self.inner.plan.cross_sections().count())),
                ("via_jumps", format!("<{}>", self.inner.plan.via_jumps().count())),
                ("lumped", format!("<{}>", self.inner.plan.lumped.len())),
            ],
        )
    }
}

fn option_repr(value: Option<usize>) -> String {
    value.map_or("None".into(), |value| value.to_string())
}

/// Splits a trace into the places to solve, without solving them.
#[pyfunction]
#[pyo3(signature = (board, net, trace = None, cuts = None))]
fn plan_trace(
    py: Python<'_>,
    board: &PyPcbBoard,
    net: &str,
    trace: Option<&PyTraceConfig>,
    cuts: Option<&PyCrossSectionConfig>,
) -> PyResult<PyTracePlan> {
    PyTraceSetup::single_ended(board, net, trace)?.plan(py, cuts)
}

/// Like `plan_trace`, for the pair `(net_p, net_n)`.
#[pyfunction]
#[pyo3(signature = (board, net_p, net_n, trace = None, cuts = None))]
fn plan_differential_pair(
    py: Python<'_>,
    board: &PyPcbBoard,
    net_p: &str,
    net_n: &str,
    trace: Option<&PyTraceConfig>,
    cuts: Option<&PyCrossSectionConfig>,
) -> PyResult<PyTracePlan> {
    PyTraceSetup::differential(board, net_p, net_n, trace)?.plan(py, cuts)
}

/// Profiles a single-ended trace (and all its via jumps) on `board`.
#[pyfunction]
#[pyo3(signature = (board, net, trace = None, cuts = None))]
fn analyze_trace(
    py: Python<'_>,
    board: &PyPcbBoard,
    net: &str,
    trace: Option<&PyTraceConfig>,
    cuts: Option<&PyCrossSectionConfig>,
) -> PyResult<PyTraceProfileResults> {
    PyTraceSetup::single_ended(board, net, trace)?.profile(py, cuts)
}

/// Profiles a differential pair `(net_p, net_n)` (and all its via jumps) on `board`.
#[pyfunction]
#[pyo3(signature = (board, net_p, net_n, trace = None, cuts = None))]
fn analyze_differential_pair(
    py: Python<'_>,
    board: &PyPcbBoard,
    net_p: &str,
    net_n: &str,
    trace: Option<&PyTraceConfig>,
    cuts: Option<&PyCrossSectionConfig>,
) -> PyResult<PyTraceProfileResults> {
    PyTraceSetup::differential(board, net_p, net_n, trace)?.profile(py, cuts)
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
    #[pyo3(signature = (board, net, trace = None))]
    fn single_ended(board: &PyPcbBoard, net: &str, trace: Option<&PyTraceConfig>) -> PyResult<Self> {
        let config = PyTraceConfig::or_default(trace);
        let inner = TraceSetup::single_ended(&board.inner, net, &config).map_err(|e| value_err(e.to_string()))?;
        Ok(Self { board: Arc::new(board.inner.clone()), inner })
    }

    #[staticmethod]
    #[pyo3(signature = (board, net_p, net_n, trace = None))]
    fn differential(
        board: &PyPcbBoard,
        net_p: &str,
        net_n: &str,
        trace: Option<&PyTraceConfig>,
    ) -> PyResult<Self> {
        let config = PyTraceConfig::or_default(trace);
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

    /// What the signal meets on its way.
    fn route(&self, py: Python<'_>) -> PyResult<PyRoute> {
        let found = py.detach(|| Route::find(&self.board, &self.inner));
        let inner = found.map_err(|e| value_err(e.to_string()))?;
        Ok(PyRoute { text: inner.to_text(&self.board), inner })
    }

    /// What the traces are solved as, and what each part of them was made from.
    fn structures(&self, py: Python<'_>) -> PyResult<PyStructures> {
        let find = || {
            let features = TraceFeatures::find(&self.board, &self.inner)?;
            let elements = Elements::find(&self.board);
            let inner = Structures::of(&features, &elements);
            let text = inner.to_text(&self.board, &elements, &features);
            let openings_left = features.openings.iter().filter_map(|one| one.role.reason()).collect();
            Ok(PyStructures { inner, openings_left, text })
        };
        py.detach(find).map_err(|e: FeatureError| value_err(e.to_string()))
    }

    /// All places along the whole trace for a port of the 3D simulation: from where to where along the first trace without
    /// its vias, whether one fits there, and why or why not.
    fn port_places(&self, py: Python<'_>) -> PyResult<Vec<PortStretchTuple>> {
        let found = py.detach(|| self.inner.port_places(&self.board));
        let PortPlaces { stretches } = found.map_err(|e| value_err(e.to_string()))?;
        Ok(stretches.iter().map(|one| (one.range_m.into(), one.fit.fits(), one.fit.to_string())).collect())
    }

    /// The same traces with port 1 or 2 at `to_m` along the whole first trace, without its vias.
    fn move_port(&self, py: Python<'_>, port: usize, to_m: f64) -> PyResult<Self> {
        if !(1..=2).contains(&port) {
            return Err(value_err(format!("a trace has port 1 and port 2, not {port}")));
        }
        let moved = py.detach(|| self.inner.move_port(&self.board, port - 1, to_m));
        Ok(Self { board: self.board.clone(), inner: moved.map_err(|e| value_err(e.to_string()))? })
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
    fn config(&self) -> PyTraceConfig {
        PyTraceConfig { inner: self.inner.config.clone() }
    }

    /// What the 2.5D profile solves, without solving it.
    #[pyo3(signature = (cuts = None))]
    fn plan(&self, py: Python<'_>, cuts: Option<&PyCrossSectionConfig>) -> PyResult<PyTracePlan> {
        let cuts = PyCrossSectionConfig::or_default(cuts);
        let inner = py
            .detach(|| TracePlan::new(self.board.clone(), &self.inner, &cuts))
            .map_err(|e| value_err(e.to_string()))?;
        Ok(PyTracePlan { inner: Arc::new(PlanOfPieces { plan: inner, cache: Mutex::default() }) })
    }

    /// The 2.5D profile.
    #[pyo3(signature = (cuts = None))]
    fn profile(&self, py: Python<'_>, cuts: Option<&PyCrossSectionConfig>) -> PyResult<PyTraceProfileResults> {
        let cuts = PyCrossSectionConfig::or_default(cuts);
        let inner = py
            .detach(|| TraceAnalysis::new(TracePlan::new(self.board.clone(), &self.inner, &cuts)?).run())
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
        let inner = self.inner.compare(&profile.inner.tdr).map_err(|e| value_err(e.to_string()))?;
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
    m.add_class::<PyElements>()?;
    m.add_class::<PyPatterns>()?;
    m.add_class::<PyRoute>()?;
    m.add_class::<PyStructures>()?;
    m.add_class::<PyTraceConfig>()?;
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
    m.add_class::<PyTracePlan>()?;
    m.add_class::<PyCrossSectionPlan>()?;
    m.add_class::<PyCutCopper>()?;
    m.add_class::<PyViaJumpPlan>()?;
    m.add_class::<PyViaLayerPlan>()?;
    m.add_class::<PyLumpedPlan>()?;
    m.add_class::<PyIgnored>()?;
    m.add_class::<PySolvedCrossSection>()?;
    m.add_class::<PySolvedViaJump>()?;
    m.add_class::<PySolvedLumped>()?;
    m.add_class::<PyTrace3dResults>()?;
    m.add_class::<PyTdrDifference>()?;
    m.add_function(wrap_pyfunction!(slice_single, m)?)?;
    m.add_function(wrap_pyfunction!(slice_differential, m)?)?;
    m.add_function(wrap_pyfunction!(plan_trace, m)?)?;
    m.add_function(wrap_pyfunction!(plan_differential_pair, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_trace, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_differential_pair, m)?)?;
    m.add_function(wrap_pyfunction!(build_fdtd_scene, m)?)?;
    Ok(())
}
