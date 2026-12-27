//! `em_lab.line_design`: the design of a PCB line, for `em_lab.transmission_line_2d` and `em_lab.transmission_line_3d`.

use line_design::{
    Broadside, CoplanarGuard, CoupledExcitationMode, GuardStitchingVias, HatchAngle, LineConfig, LinePreset,
    LineTopology, PlaneHatch, Settings2d, Settings3d, TraceEtch,
};
use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyDict, PyTuple},
};
use rf_math::LineAnalytics;

use crate::{
    fields::{class_repr, float_repr, given, preset_named, set_fields},
    pcb_stackup::PyPcbStackup,
    rf_math::{
        PyCoupledMicrostripAnalytics, PyCoupledStriplineAnalytics, PyMicrostripAnalytics, PyStriplineAnalytics,
    },
    value_err,
};

/// Ground vias along the guards, `inset_from_edge_m` in from the edge that faces the signal.
#[pyclass(
    name = "GuardStitchingVias",
    module = "em_lab.line_design",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyGuardStitchingVias {
    inner: GuardStitchingVias,
}

#[pymethods]
impl PyGuardStitchingVias {
    #[new]
    fn new(pitch_m: f64, via_radius_m: f64, inset_from_edge_m: f64) -> Self {
        Self {
            inner: GuardStitchingVias {
                pitch_m,
                via_radius_m,
                inset_from_edge_m,
            },
        }
    }

    #[getter]
    fn pitch_m(&self) -> f64 {
        self.inner.pitch_m
    }

    #[getter]
    fn via_radius_m(&self) -> f64 {
        self.inner.via_radius_m
    }

    #[getter]
    fn inset_from_edge_m(&self) -> f64 {
        self.inner.inset_from_edge_m
    }

    fn __repr__(&self) -> String {
        class_repr(
            "GuardStitchingVias",
            &[
                ("pitch_m", float_repr(self.inner.pitch_m)),
                ("via_radius_m", float_repr(self.inner.via_radius_m)),
                (
                    "inset_from_edge_m",
                    float_repr(self.inner.inset_from_edge_m),
                ),
            ],
        )
    }
}

/// Ground copper on the signal layer, on both sides of the trace or pair.
#[pyclass(
    name = "CoplanarGuard",
    module = "em_lab.line_design",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyCoplanarGuard {
    inner: CoplanarGuard,
}

#[pymethods]
impl PyCoplanarGuard {
    /// `gap_m` away from the signal, and `guard_width_m` wide or (`None`) to the board's edge, both at the bottom of
    /// the copper. The sides slope like the trace's.
    #[new]
    #[pyo3(signature = (gap_m, guard_width_m = None, stitching = None))]
    fn new(
        gap_m: f64,
        guard_width_m: Option<f64>,
        stitching: Option<PyGuardStitchingVias>,
    ) -> Self {
        Self {
            inner: CoplanarGuard {
                gap_m,
                guard_width_m,
                stitching: stitching.map(|vias| vias.inner),
            },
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

    #[getter]
    fn stitching(&self) -> Option<PyGuardStitchingVias> {
        self.inner
            .stitching
            .map(|inner| PyGuardStitchingVias { inner })
    }

    fn __repr__(&self) -> String {
        let stitching = self
            .stitching()
            .map_or_else(|| "None".to_owned(), |s| s.__repr__());
        class_repr(
            "CoplanarGuard",
            &[
                ("gap_m", float_repr(self.inner.gap_m)),
                ("guard_width_m", float_repr(self.inner.guard_width_m)),
                ("stitching", stitching),
            ],
        )
    }
}

/// The pattern of a hatched plane: bars with square openings between them.
#[pyclass(name = "PlaneHatch", module = "em_lab.line_design", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPlaneHatch {
    inner: PlaneHatch,
}

#[pymethods]
impl PyPlaneHatch {
    /// Bars of `bar_m` with `gap_m` between their edges, at 45 or 0 degrees to the line. `shift_m` moves the trace
    /// sideways from where bars cross.
    #[new]
    #[pyo3(signature = (bar_m, gap_m, angle_deg = 45.0, shift_m = 0.0))]
    fn new(bar_m: f64, gap_m: f64, angle_deg: f64, shift_m: f64) -> PyResult<Self> {
        let angle = HatchAngle::ALL.into_iter().find(|angle| angle.degrees() == angle_deg);
        let angle = angle.ok_or_else(|| value_err(format!("angle_deg must be 0 or 45 (got {angle_deg})")))?;
        Ok(Self { inner: PlaneHatch { bar_m, gap_m, angle, shift_m } })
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
        self.inner.angle.degrees()
    }

    #[getter]
    fn shift_m(&self) -> f64 {
        self.inner.shift_m
    }

    /// The part of the plane that is copper.
    #[getter]
    fn copper_share(&self) -> f64 {
        self.inner.copper_share()
    }

    fn __repr__(&self) -> String {
        class_repr(
            "PlaneHatch",
            &[
                ("bar_m", float_repr(self.inner.bar_m)),
                ("gap_m", float_repr(self.inner.gap_m)),
                ("angle_deg", float_repr(self.angle_deg())),
                ("shift_m", float_repr(self.inner.shift_m)),
            ],
        )
    }
}

/// What `analytics()` returns.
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

/// Cells and margins of the 2D solver. Immutable.
#[pyclass(name = "Settings2d", module = "em_lab.line_design", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PySettings2d {
    pub(crate) inner: Settings2d,
}

impl PySettings2d {
    fn changed(mut inner: Settings2d, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        set_fields(function, fields, |name, value| {
            match name {
                "resolution_m" => inner.resolution_m = value.extract()?,
                "max_cell_m" => inner.max_cell_m = value.extract()?,
                "max_ratio" => inner.max_ratio = value.extract()?,
                "air_below_m" => inner.air_below_m = value.extract()?,
                "air_above_m" => inner.air_above_m = value.extract()?,
                "side_margin_m" => inner.side_margin_m = value.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        inner.validate().map_err(value_err)?;
        Ok(Self { inner })
    }
}

#[pymethods]
impl PySettings2d {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(Settings2d::default(), "Settings2d", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(self.inner, "replace", changes)
    }

    /// Cell size around the traces.
    #[getter]
    fn resolution_m(&self) -> f64 {
        self.inner.resolution_m
    }

    /// Largest cell, far from the traces.
    #[getter]
    fn max_cell_m(&self) -> f64 {
        self.inner.max_cell_m
    }

    /// How much larger a cell can be than the one beside it.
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

    /// Board and air beside the outermost conductor.
    #[getter]
    fn side_margin_m(&self) -> f64 {
        self.inner.side_margin_m
    }

    fn __repr__(&self) -> String {
        class_repr(
            "Settings2d",
            &[
                ("resolution_m", float_repr(self.inner.resolution_m)),
                ("max_cell_m", float_repr(self.inner.max_cell_m)),
                ("max_ratio", float_repr(self.inner.max_ratio)),
                ("air_below_m", float_repr(self.inner.air_below_m)),
                ("air_above_m", float_repr(self.inner.air_above_m)),
                ("side_margin_m", float_repr(self.inner.side_margin_m)),
            ],
        )
    }
}

fn parse_excitation(excitation: &str) -> PyResult<CoupledExcitationMode> {
    match excitation.to_ascii_lowercase().as_str() {
        "modal" => Ok(CoupledExcitationMode::SingleEndedModal),
        "odd" => Ok(CoupledExcitationMode::OddDifferential),
        "even" => Ok(CoupledExcitationMode::EvenCommon),
        _ => Err(value_err(format!(
            "Invalid excitation '{excitation}': expected 'modal', 'odd' or 'even'"
        ))),
    }
}

/// Cells, pulse and margins of a 3D run. What is `None` goes with the board and the cells. Immutable.
#[pyclass(name = "Settings3d", module = "em_lab.line_design", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PySettings3d {
    pub(crate) inner: Settings3d,
}

impl PySettings3d {
    fn changed(mut inner: Settings3d, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        set_fields(function, fields, |name, value| {
            match name {
                "resolution_m" => inner.resolution_m = value.extract()?,
                "excitation" => inner.excitation = parse_excitation(value.extract()?)?,
                "pml_cells" => inner.pml_cells = value.extract()?,
                "max_reflections" => inner.max_reflections = value.extract()?,
                "f_max_hz" => inner.f_max_hz = value.extract()?,
                "air_below_m" => inner.air_below_m = value.extract()?,
                "air_above_m" => inner.air_above_m = value.extract()?,
                "side_margin_m" => inner.side_margin_m = value.extract()?,
                "launch_x_m" => inner.launch_x_m = value.extract()?,
                "port1_from_launch_m" => inner.port1_from_launch_m = value.extract()?,
                "port_separation_m" => inner.port_separation_m = value.extract()?,
                "board_past_port2_m" => inner.board_past_port2_m = value.extract()?,
                "loop_margin_across_m" => inner.loop_margin_across_m = value.extract()?,
                "loop_margin_above_m" => inner.loop_margin_above_m = value.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        inner.validate().map_err(value_err)?;
        Ok(Self { inner })
    }
}

#[pymethods]
impl PySettings3d {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(Settings3d::default(), "Settings3d", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Self::changed(self.inner, "replace", changes)
    }

    /// Cell size around the traces and through the dielectrics.
    #[getter]
    fn resolution_m(&self) -> f64 {
        self.inner.resolution_m
    }

    /// What drives a pair: one trace (`'modal'`, which measures both modes), both traces against each other (`'odd'`)
    /// or both alike (`'even'`). A single trace doesn't use it.
    #[getter]
    fn excitation(&self) -> &'static str {
        match self.inner.excitation {
            CoupledExcitationMode::SingleEndedModal => "modal",
            CoupledExcitationMode::OddDifferential => "odd",
            CoupledExcitationMode::EvenCommon => "even",
        }
    }

    #[getter]
    fn pml_cells<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.pml_cells)
    }

    /// Round trips along the line that a pair is simulated for after the pulse.
    #[getter]
    fn max_reflections(&self) -> f64 {
        self.inner.max_reflections
    }

    /// Highest frequency of the pulse.
    #[getter]
    fn f_max_hz(&self) -> Option<f64> {
        self.inner.f_max_hz
    }

    #[getter]
    fn air_below_m(&self) -> Option<f64> {
        self.inner.air_below_m
    }

    #[getter]
    fn air_above_m(&self) -> Option<f64> {
        self.inner.air_above_m
    }

    /// Board beside the outermost conductor.
    #[getter]
    fn side_margin_m(&self) -> Option<f64> {
        self.inner.side_margin_m
    }

    /// Distance from the board's edge to the source.
    #[getter]
    fn launch_x_m(&self) -> Option<f64> {
        self.inner.launch_x_m
    }

    #[getter]
    fn port1_from_launch_m(&self) -> Option<f64> {
        self.inner.port1_from_launch_m
    }

    #[getter]
    fn port_separation_m(&self) -> Option<f64> {
        self.inner.port_separation_m
    }

    #[getter]
    fn board_past_port2_m(&self) -> Option<f64> {
        self.inner.board_past_port2_m
    }

    /// Clearance of the current loops beside each trace.
    #[getter]
    fn loop_margin_across_m(&self) -> Option<f64> {
        self.inner.loop_margin_across_m
    }

    #[getter]
    fn loop_margin_above_m(&self) -> Option<f64> {
        self.inner.loop_margin_above_m
    }

    fn __repr__(&self) -> String {
        class_repr(
            "Settings3d",
            &[
                ("resolution_m", float_repr(self.inner.resolution_m)),
                ("excitation", format!("'{}'", self.excitation())),
                ("pml_cells", format!("{:?}", <(usize, usize, usize)>::from(self.inner.pml_cells))),
                ("max_reflections", float_repr(self.inner.max_reflections)),
                ("f_max_hz", float_repr(self.inner.f_max_hz)),
                ("air_below_m", float_repr(self.inner.air_below_m)),
                ("air_above_m", float_repr(self.inner.air_above_m)),
                ("side_margin_m", float_repr(self.inner.side_margin_m)),
                ("launch_x_m", float_repr(self.inner.launch_x_m)),
                ("port1_from_launch_m", float_repr(self.inner.port1_from_launch_m)),
                ("port_separation_m", float_repr(self.inner.port_separation_m)),
                ("board_past_port2_m", float_repr(self.inner.board_past_port2_m)),
                ("loop_margin_across_m", float_repr(self.inner.loop_margin_across_m)),
                ("loop_margin_above_m", float_repr(self.inner.loop_margin_above_m)),
            ],
        )
    }
}

/// A straight trace or differential pair on a `PcbStackup`, for the 2D and the 3D solver. Immutable, and always valid:
/// an impossible geometry raises `ValueError` when it is made.
#[pyclass(
    name = "LineConfig",
    module = "em_lab.line_design",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyLineConfig {
    pub(crate) inner: LineConfig,
}

impl From<LineConfig> for PyLineConfig {
    fn from(inner: LineConfig) -> Self {
        Self { inner }
    }
}

fn changed(
    mut config: LineConfig,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyLineConfig> {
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
                LineTopology::SingleEnded { width_m }
                | LineTopology::DifferentialPair { width_m, .. } => *width_m = value.extract()?,
            },
            "gap_m" => {
                let width_m = c.trace_bottom_width_m();
                c.topology = match value.extract()? {
                    Some(gap_m) => LineTopology::DifferentialPair { width_m, gap_m },
                    None => LineTopology::SingleEnded { width_m },
                };
            }
            "etch_angle_deg" => c.trace_etch = TraceEtch::AngleDeg(value.extract()?),
            "top_width_m" => c.trace_etch = TraceEtch::TopWidthM(value.extract()?),
            "coplanar_guard" => {
                c.coplanar_guard = value.extract::<Option<PyCoplanarGuard>>()?.map(|g| g.inner);
            }
            "broadside_offset_m" => {
                c.broadside =
                    value.extract::<Option<f64>>()?.map(|offset_m| Broadside { offset_m });
            }
            "hatch_below" => c.hatch_below = value.extract::<Option<PyPlaneHatch>>()?.map(|h| h.inner),
            "hatch_above" => c.hatch_above = value.extract::<Option<PyPlaneHatch>>()?.map(|h| h.inner),
            "copper_roughness_m" => c.copper_roughness_m = value.extract()?,
            "settings_2d" => c.settings_2d = value.extract::<PySettings2d>()?.inner,
            "settings_3d" => c.settings_3d = value.extract::<PySettings3d>()?.inner,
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
        if !given(fields, "settings_2d")? {
            config.open_broadside_air();
        }
    }
    config.validate().map_err(value_err)?;
    Ok(config.into())
}

#[pymethods]
impl PyLineConfig {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed(LineConfig::default(), "LineConfig", fields)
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
        config.broadside = Some(Broadside { offset_m });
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
        let preset = preset_named(name, LinePreset::from_name, &LinePreset::ALL.map(LinePreset::name))?;
        Ok(LineConfig::from_preset(preset).into())
    }

    /// The common structures on a typical FR-4 board by name, the same as in the app. Each is close
    /// to 50 ohm, or 100 ohm for a pair. Only broadside mirrored pairs are close to 50 ohm too,
    /// because each of their nets has two traces. All have etched sides, and the microstrips lie
    /// under solder mask. The last one is a pair on a flexible board of polyimide.
    #[staticmethod]
    fn presets(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
        let presets = PyDict::new(py);
        for preset in LinePreset::ALL {
            let config = Self::from(LineConfig::from_preset(preset));
            presets.set_item(preset.name(), config)?;
        }
        Ok(presets)
    }

    /// A trace of copper as thick as a cell of 0.2 mm, on 0.8 mm of FR-4.
    #[staticmethod]
    fn microstrip_50ohm_fr4() -> Self {
        LineConfig::microstrip_50ohm_fr4().into()
    }

    /// A pair of copper without thickness, on 0.9 mm of FR-4.
    #[staticmethod]
    fn diff_microstrip_100ohm_fr4() -> Self {
        LineConfig::diff_microstrip_100ohm_fr4().into()
    }

    /// A trace in the middle of 1.6 mm of FR-4.
    #[staticmethod]
    fn stripline_50ohm_fr4() -> Self {
        LineConfig::stripline_50ohm_fr4().into()
    }

    /// A pair in the middle of 1.6 mm of FR-4.
    #[staticmethod]
    fn diff_stripline_100ohm_fr4() -> Self {
        LineConfig::diff_stripline_100ohm_fr4().into()
    }

    /// A grounded coplanar waveguide with stitching vias.
    #[staticmethod]
    fn gcpw_50ohm_fr4() -> Self {
        LineConfig::gcpw_50ohm_fr4().into()
    }

    /// A trace on the top layer of a 4-layer board.
    #[staticmethod]
    fn four_layer_microstrip_50ohm() -> Self {
        LineConfig::four_layer_microstrip_50ohm().into()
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
            LineTopology::SingleEnded { .. } => None,
            LineTopology::DifferentialPair { gap_m, .. } => Some(gap_m),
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
    fn coplanar_guard(&self) -> Option<PyCoplanarGuard> {
        self.inner.coplanar_guard.map(|inner| PyCoplanarGuard { inner })
    }

    /// How far the lower of two broadside layers is moved sideways, or `None` without broadside
    /// traces.
    #[getter]
    fn broadside_offset_m(&self) -> Option<f64> {
        self.inner.broadside.map(|b| b.offset_m)
    }

    /// The pattern of the plane right below the traces, or `None` if it is solid. Only 3D can solve a hatched plane.
    #[getter]
    fn hatch_below(&self) -> Option<PyPlaneHatch> {
        self.inner.hatch_below.map(|inner| PyPlaneHatch { inner })
    }

    /// The pattern of the plane right above the traces, like `hatch_below`.
    #[getter]
    fn hatch_above(&self) -> Option<PyPlaneHatch> {
        self.inner.hatch_above.map(|inner| PyPlaneHatch { inner })
    }

    /// Roughness of the copper of the traces and the ground: Rz, as in data sheets of foils. 0 is smooth copper, which
    /// still has a loss from its skin effect, and `None` is copper without any loss. Only 2D has a loss.
    #[getter]
    fn copper_roughness_m(&self) -> Option<f64> {
        self.inner.copper_roughness_m
    }

    #[getter]
    fn settings_2d(&self) -> PySettings2d {
        PySettings2d { inner: self.inner.settings_2d }
    }

    #[getter]
    fn settings_3d(&self) -> PySettings3d {
        PySettings3d { inner: self.inner.settings_3d }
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

    /// Whether the signal runs between two planes.
    #[getter]
    fn is_stripline(&self) -> bool {
        self.inner.is_stripline()
    }

    /// The textbook formula for this line, or `None` if none covers it: coplanar guards, hatched planes,
    /// broadside traces, a covered microstrip, or a pair that is not centred between its planes. It takes the trace as
    /// rectangular and `width_m` wide, whatever its etch.
    fn analytics(&self) -> PyResult<Option<Analytics>> {
        self.inner
            .analytics()
            .transpose()
            .map(|a| a.map(Into::into))
            .map_err(value_err)
    }

    fn __repr__(&self) -> String {
        let etch = match self.inner.trace_etch {
            TraceEtch::AngleDeg(deg) => ("etch_angle_deg", float_repr(deg)),
            TraceEtch::TopWidthM(width) => ("top_width_m", float_repr(width)),
        };
        let guard = self.coplanar_guard().map_or_else(|| "None".to_owned(), |g| g.__repr__());
        let hatch = |hatch: Option<PyPlaneHatch>| hatch.map_or_else(|| "None".to_owned(), |h| h.__repr__());
        class_repr(
            "LineConfig",
            &[
                ("label", format!("{:?}", self.inner.label)),
                ("stackup", self.stackup().__repr__()),
                ("signal_layer_index", self.inner.signal_layer_index.to_string()),
                ("width_m", float_repr(self.width_m())),
                ("gap_m", float_repr(self.gap_m())),
                etch,
                ("coplanar_guard", guard),
                ("broadside_offset_m", float_repr(self.broadside_offset_m())),
                ("hatch_below", hatch(self.hatch_below())),
                ("hatch_above", hatch(self.hatch_above())),
                ("copper_roughness_m", float_repr(self.copper_roughness_m())),
                ("settings_2d", self.settings_2d().__repr__()),
                ("settings_3d", self.settings_3d().__repr__()),
            ],
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGuardStitchingVias>()?;
    m.add_class::<PyCoplanarGuard>()?;
    m.add_class::<PyPlaneHatch>()?;
    m.add_class::<PySettings2d>()?;
    m.add_class::<PySettings3d>()?;
    m.add_class::<PyLineConfig>()
}
