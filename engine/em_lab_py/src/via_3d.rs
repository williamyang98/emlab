//! `em_lab.via_3d`: vias between microstrips simulated in 3D FDTD, from a config to a TDR trace,
//! the impedance of the via's core and S-parameters.

use std::collections::BTreeMap;

use ec_fdtd_3d::PulsedRun as _;
use pyo3::{exceptions::PyTypeError, prelude::*, types::PyDict};
use via_3d::{
    AntipadShape, Backdrill, BoardSide, CoplanarPour, FeedEnd, FenceMeshing, FencePitch, GroundViaSpec,
    ReturnViaRing, RingAngles, StitchingFence, TraceWidth, ViaConfig, ViaOptimiseSpec,
    ViaOptimiseStatus, ViaOptimiser, ViaPreset, ViaProbeSet, ViaResults, ViaSearchParam, ViaShape,
    ViaLayer, ViaSimulation, ViaSolver, ViaSpan, ViaTopology,
};

use crate::{
    arrays::{Complexes, Reals, reals, scaled, sparam_arrays},
    design_run::{DesignRun, pulsed_simulation_class, runtime_err},
    fdtd_3d::{PyContinuousScene, PyDiscreteScene, PyMeshReport, PyMesher},
    fields::{class_repr, float_repr, given, preset_named, set_fields, short_f64, unknown_field},
    gpu::PyGpuContext,
    pcb_stackup::PyPcbStackup,
    rf_math::{
        PyCoupledMicrostripAnalytics, PyDiffCoaxAnalytics, PyMicrostripAnalytics, PyTdrProfile,
        PyTdrSection,
    },
    value_err,
    via_25d::PyCoaxAnalytics,
};

/// The height of one dielectric, which always needs its layer.
const THICKNESS: &str = "thickness_m";

/// The sizes that can be tuned, by their names in Python. There is also [`THICKNESS`].
const TUNABLE: [(&str, ViaSearchParam); 11] = [
    ("return_via_distance_m", ViaSearchParam::RingDistance),
    ("antipad_diameter_m", ViaSearchParam::AntipadDiameter),
    ("exit_antipad_diameter_m", ViaSearchParam::ExitAntipadDiameter),
    ("via_pitch_m", ViaSearchParam::ViaPitch),
    ("trace_gap_m", ViaSearchParam::TraceGap(FeedEnd::Entry)),
    ("exit_trace_gap_m", ViaSearchParam::TraceGap(FeedEnd::Exit)),
    ("drill_diameter_m", ViaSearchParam::DrillDiameter),
    ("return_via_diameter_m", ViaSearchParam::ReturnViaDiameter),
    ("pad_diameter_m", ViaSearchParam::PadDiameter),
    ("trace_width_m", ViaSearchParam::TraceWidth(FeedEnd::Entry)),
    ("exit_trace_width_m", ViaSearchParam::TraceWidth(FeedEnd::Exit)),
];

/// The size called `name`, of one layer if `layer` is given.
fn tunable(config: &ViaConfig, name: &str, layer: Option<usize>) -> PyResult<ViaSearchParam> {
    if name == THICKNESS {
        let param = layer.map(ViaSearchParam::LayerThickness).filter(|&param| ViaOptimiseSpec::can_tune(config, param));
        return param.ok_or_else(|| {
            let params = ViaOptimiseSpec::body_params(config).into_iter();
            let layers = params.filter_map(|(param, _)| match param {
                ViaSearchParam::LayerThickness(layer) => Some(layer),
                _ => None,
            });
            let layers: Vec<_> = layers.collect();
            value_err(format!("{name} is that of one dielectric: give it a layer of {layers:?}"))
        });
    }
    let Some(&(_, param)) = TUNABLE.iter().find(|(known, _)| *known == name) else {
        let known = TUNABLE.map(|(known, _)| known).join(", ") + ", " + THICKNESS;
        return Err(value_err(format!("unknown parameter '{name}': expected one of {known}")));
    };
    let Some(layer) = layer else {
        return Ok(param);
    };
    let (what, layers, param) = match param {
        ViaSearchParam::AntipadDiameter => ("antipad", config.antipad_layers(), ViaSearchParam::LayerAntipad(layer)),
        ViaSearchParam::PadDiameter => ("pad", config.pad_layers(), ViaSearchParam::LayerPad(layer)),
        _ => return Err(value_err(format!("{name} is the same on all layers: leave out layer"))),
    };
    if !layers.contains(&layer) {
        return Err(value_err(format!("layer {layer} has no {what}: those with one are {layers:?}")));
    }
    Ok(param)
}

/// The name in Python of a size that can be tuned, and its layer if it is that of one: the reverse of [`tunable`].
pub(crate) fn tunable_name(param: ViaSearchParam) -> (&'static str, Option<usize>) {
    match param {
        ViaSearchParam::LayerAntipad(layer) => ("antipad_diameter_m", Some(layer)),
        ViaSearchParam::LayerPad(layer) => ("pad_diameter_m", Some(layer)),
        ViaSearchParam::LayerThickness(layer) => (THICKNESS, Some(layer)),
        _ => (TUNABLE.iter().find(|(_, known)| *known == param).map_or("", |(name, _)| *name), None),
    }
}

/// A size for the optimiser to tune.
#[derive(FromPyObject)]
pub(crate) enum TunedSize {
    Shared(String),
    OfLayer(String, usize),
}

impl TunedSize {
    pub(crate) fn param(&self, config: &ViaConfig) -> PyResult<ViaSearchParam> {
        match self {
            Self::Shared(name) => tunable(config, name, None),
            Self::OfLayer(name, layer) => tunable(config, name, Some(*layer)),
        }
    }
}

/// What an optimiser does. It tunes `tune`, or what is recommended for `config`.
pub(crate) fn optimise_spec(
    solver: ViaSolver,
    config: &ViaConfig,
    target_ohms: Option<f64>,
    tune: Option<Vec<TunedSize>>,
    max_runs: usize,
) -> PyResult<ViaOptimiseSpec> {
    let target_ohms = target_ohms.unwrap_or(config.port_ohms);
    let mut spec = match tune {
        None => ViaOptimiseSpec { target_ohms, ..ViaOptimiseSpec::default_for(solver, config) },
        Some(tune) => {
            let tune = tune.iter().map(|size| size.param(config));
            let (feed, mut body): (Vec<_>, Vec<_>) = tune
                .collect::<PyResult<Vec<_>>>()?
                .into_iter()
                .partition(|p| p.trace_end().is_some());
            // The antipad of one layer goes after that of all layers, which would overwrite it
            let order: Vec<_> = ViaOptimiseSpec::body_params(config).into_iter().map(|(param, _)| param).collect();
            body.sort_by_key(|param| order.iter().position(|known| known == param));
            ViaOptimiseSpec::new(solver, config, target_ohms, &feed, &body)
        }
    };
    spec.max_runs = max_runs;
    Ok(spec)
}

/// A drill span from Python: `None` through the board, or the `(top, bottom)` layers it starts and
/// stops on, by their index in the stackup.
fn span_from_py(span: Option<(usize, usize)>) -> ViaSpan {
    span.map_or(ViaSpan::Through, |(top, bottom)| ViaSpan::Layers { top, bottom })
}

fn span_to_py(span: ViaSpan) -> Option<(usize, usize)> {
    match span {
        ViaSpan::Through => None,
        ViaSpan::Layers { top, bottom } => Some((top, bottom)),
    }
}

fn span_repr(span: ViaSpan) -> String {
    span_to_py(span).map_or_else(|| "None".to_owned(), |(t, b)| format!("({t}, {b})"))
}

fn shape_from_py(shape: &str) -> PyResult<ViaShape> {
    match shape {
        "round" => Ok(ViaShape::Round),
        "square" => Ok(ViaShape::Square),
        _ => Err(value_err(format!("shape is 'round' or 'square', not '{shape}'"))),
    }
}

fn shape_to_py(shape: ViaShape) -> &'static str {
    match shape {
        ViaShape::Round => "round",
        ViaShape::Square => "square",
    }
}

fn end_from_py(end: &str) -> PyResult<FeedEnd> {
    match end {
        "entry" => Ok(FeedEnd::Entry),
        "exit" => Ok(FeedEnd::Exit),
        _ => Err(value_err(format!("end is 'entry' or 'exit', not '{end}'"))),
    }
}

/// How a diameter differs from the radius that it replaced.
const TWICE: &str = "twice as much";
const ONE_LAYER: &str = "or via.with_layer(4, pad=True) for one layer";
const OWN_ANTIPAD: &str = "as in via.with_layer(4, antipad_diameter_m=1.1e-3)";

/// A ground via: a return via round the signal via, or one of a stitching fence.
#[pyclass(name = "GroundVia", module = "em_lab.via_3d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyGroundVia {
    inner: GroundViaSpec,
}

fn changed_ground_via(
    mut inner: GroundViaSpec,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyGroundVia> {
    set_fields(function, fields, |name, value| {
        match name {
            "diameter_m" => inner.diameter_m = value.extract()?,
            "shape" => inner.shape = shape_from_py(&value.extract::<String>()?)?,
            "span" => inner.span = span_from_py(value.extract()?),
            _ => return unknown_field(name, &[("radius_m", "diameter_m", TWICE)]),
        }
        Ok(true)
    })?;
    Ok(PyGroundVia { inner })
}

#[pymethods]
impl PyGroundVia {
    /// `diameter_m` is a round via's drill, or for a square one that of the round via it stands in
    /// for (its side is `0.847 * diameter_m`). `shape` is `"round"` or `"square"`: a
    /// square via lines up with the grid and meshes with fewer cells. `span` is `None` for a
    /// through hole, or the `(top, bottom)` layers it joins, by their index in `stackup.layers`.
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let base = ReturnViaRing::default().via;
        changed_ground_via(base, "GroundVia", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_ground_via(self.inner, "replace", changes)
    }

    #[getter]
    fn diameter_m(&self) -> f64 {
        self.inner.diameter_m
    }

    #[getter]
    fn shape(&self) -> &'static str {
        shape_to_py(self.inner.shape)
    }

    #[getter]
    fn span(&self) -> Option<(usize, usize)> {
        span_to_py(self.inner.span)
    }

    fn __repr__(&self) -> String {
        class_repr(
            "GroundVia",
            &[
                ("diameter_m", float_repr(self.inner.diameter_m)),
                ("shape", format!("'{}'", self.shape())),
                ("span", span_repr(self.inner.span)),
            ],
        )
    }
}

/// Return vias on a ring round each signal barrel, tying the planes (and the pour) together
/// beside the via.
#[pyclass(name = "ReturnViaRing", module = "em_lab.via_3d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyReturnViaRing {
    inner: ReturnViaRing,
}

fn changed_ring(
    mut inner: ReturnViaRing,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyReturnViaRing> {
    if given(fields, "count")? && given(fields, "angles_deg")? {
        return Err(PyTypeError::new_err(format!(
            "{function}() takes count or angles_deg, not both"
        )));
    }
    set_fields(function, fields, |name, value| {
        match name {
            "distance_m" => inner.distance_m = value.extract()?,
            "via" => inner.via = value.extract::<PyGroundVia>()?.inner,
            "count" => inner.angles = RingAngles::Auto { count: value.extract()? },
            "angles_deg" => {
                inner.angles = match value.extract::<Option<Vec<f64>>>()? {
                    Some(deg) => RingAngles::Explicit(deg),
                    None => RingAngles::Auto { count: inner.angles.count() },
                }
            }
            "mirror" => inner.mirror = value.extract()?,
            _ => return unknown_field(name, &[("radius_m", "distance_m", "with the same value")]),
        }
        Ok(true)
    })?;
    Ok(PyReturnViaRing { inner })
}

#[pymethods]
impl PyReturnViaRing {
    /// `distance_m` is from the centre of a signal barrel to the centres of its return vias.
    ///
    /// - `count` places that many vias automatically, spread over the arcs clear of the traces
    ///   and their pads. `angles_deg` places them yourself instead, anticlockwise from the
    ///   direction the entry trace leaves in (`+x`), for a single via; for a pair, round the
    ///   `+` barrel with `+y` away from the other one.
    /// - `mirror` keeps a single via's ring symmetric across the traces.
    ///
    /// The default is six through-hole vias 1.15 mm out, placed automatically.
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_ring(ReturnViaRing::default(), "ReturnViaRing", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_ring(self.inner.clone(), "replace", changes)
    }

    #[getter]
    fn distance_m(&self) -> f64 {
        self.inner.distance_m
    }

    #[getter]
    fn via(&self) -> PyGroundVia {
        PyGroundVia { inner: self.inner.via }
    }

    /// Vias per barrel.
    #[getter]
    fn count(&self) -> usize {
        self.inner.angles.count()
    }

    /// The angles given, or `None` when they are placed automatically: see
    /// `ViaConfig.return_via_angles_deg` for where they landed.
    #[getter]
    fn angles_deg(&self) -> Option<Vec<f64>> {
        match &self.inner.angles {
            RingAngles::Explicit(deg) => Some(deg.clone()),
            RingAngles::Auto { .. } | RingAngles::Placed(_) => None,
        }
    }

    #[getter]
    fn mirror(&self) -> bool {
        self.inner.mirror
    }

    fn __repr__(&self) -> String {
        let angles = match &self.inner.angles {
            RingAngles::Auto { count } => ("count", count.to_string()),
            RingAngles::Explicit(deg) => ("angles_deg", format!("{deg:?}")),
            RingAngles::Placed(at) => ("placed", format!("{at:?}")),
        };
        class_repr(
            "ReturnViaRing",
            &[
                ("distance_m", float_repr(self.inner.distance_m)),
                ("via", self.via().__repr__()),
                angles,
                ("mirror", if self.inner.mirror { "True" } else { "False" }.to_owned()),
            ],
        )
    }
}

/// Ground vias along both sides of each trace channel in the pour, tying it to the planes.
#[pyclass(name = "StitchingFence", module = "em_lab.via_3d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyStitchingFence {
    inner: StitchingFence,
}

fn changed_fence(
    mut inner: StitchingFence,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyStitchingFence> {
    let by_wavelength = given(fields, "per_wavelength")? || given(fields, "freq_hz")?;
    if given(fields, "pitch_m")? && by_wavelength {
        return Err(PyTypeError::new_err(format!(
            "{function}() takes pitch_m, or per_wavelength and freq_hz, not both"
        )));
    }
    let (mut k, mut f) = match inner.pitch {
        FencePitch::PerWavelength { per_wavelength, freq_hz } => (per_wavelength, freq_hz),
        FencePitch::Fixed(_) => (FencePitch::RF_PER_WAVELENGTH, 10e9),
    };
    set_fields(function, fields, |name, value| {
        match name {
            "pitch_m" => inner.pitch = FencePitch::Fixed(value.extract()?),
            "per_wavelength" => k = value.extract()?,
            "freq_hz" => f = value.extract()?,
            "edge_offset_m" => inner.edge_offset_m = value.extract()?,
            "via" => inner.via = value.extract::<PyGroundVia>()?.inner,
            "snapped" => {
                inner.meshing = if value.extract()? {
                    FenceMeshing::Snapped
                } else {
                    FenceMeshing::Exact
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    if by_wavelength {
        inner.pitch = FencePitch::PerWavelength { per_wavelength: k, freq_hz: f };
    }
    Ok(PyStitchingFence { inner })
}

#[pymethods]
impl PyStitchingFence {
    /// Each row starts at its port and steps towards the via, stopping at the via's clearances.
    ///
    /// - The centre-to-centre pitch is `pitch_m`, or (the default) at most `λ / per_wavelength`
    ///   at `freq_hz` in the most permittive dielectric the fence passes: 20 for an RF fence, 8
    ///   to 10 for edge and EMI fencing.
    /// - `edge_offset_m` is from the pour's edge to the vias' edges.
    /// - `snapped` puts the vias on grid lines the board already needs, so the fence adds no
    ///   cells, at the cost of uneven spacing.
    ///
    /// The default is square through-hole vias 0.3 mm across at λ/20 for 10 GHz.
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_fence(StitchingFence::default(), "StitchingFence", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_fence(self.inner, "replace", changes)
    }

    /// The fixed pitch, or `None` when it follows the wavelength.
    #[getter]
    fn pitch_m(&self) -> Option<f64> {
        match self.inner.pitch {
            FencePitch::Fixed(p) => Some(p),
            FencePitch::PerWavelength { .. } => None,
        }
    }

    #[getter]
    fn per_wavelength(&self) -> Option<f64> {
        match self.inner.pitch {
            FencePitch::PerWavelength { per_wavelength, .. } => Some(per_wavelength),
            FencePitch::Fixed(_) => None,
        }
    }

    #[getter]
    fn freq_hz(&self) -> Option<f64> {
        match self.inner.pitch {
            FencePitch::PerWavelength { freq_hz, .. } => Some(freq_hz),
            FencePitch::Fixed(_) => None,
        }
    }

    #[getter]
    fn edge_offset_m(&self) -> f64 {
        self.inner.edge_offset_m
    }

    #[getter]
    fn via(&self) -> PyGroundVia {
        PyGroundVia { inner: self.inner.via }
    }

    #[getter]
    fn snapped(&self) -> bool {
        self.inner.meshing == FenceMeshing::Snapped
    }

    fn __repr__(&self) -> String {
        let pitch = match self.inner.pitch {
            FencePitch::Fixed(p) => format!("pitch_m={}", float_repr(p)),
            FencePitch::PerWavelength { per_wavelength, freq_hz } => format!(
                "per_wavelength={}, freq_hz={}",
                float_repr(per_wavelength),
                float_repr(freq_hz)
            ),
        };
        format!(
            "StitchingFence({pitch}, edge_offset_m={}, via={}, snapped={})",
            float_repr(self.inner.edge_offset_m),
            self.via().__repr__(),
            if self.snapped() { "True" } else { "False" }
        )
    }
}

/// Ground copper flooding the signal layers round the traces and pads (grounded coplanar).
#[pyclass(name = "CoplanarPour", module = "em_lab.via_3d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyCoplanarPour {
    inner: CoplanarPour,
}

fn changed_pour(
    mut inner: CoplanarPour,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyCoplanarPour> {
    set_fields(function, fields, |name, value| {
        match name {
            "trace_gap_m" => inner.trace_gap_m = value.extract()?,
            "exit_trace_gap_m" => inner.exit_trace_gap_m = value.extract()?,
            "fence" => {
                inner.fence = value.extract::<Option<PyStitchingFence>>()?.map(|f| f.inner);
            }
            _ => return unknown_field(name, &[("pad_gap_m", "the antipad of the layer", OWN_ANTIPAD)]),
        }
        Ok(true)
    })?;
    Ok(PyCoplanarPour { inner })
}

#[pymethods]
impl PyCoplanarPour {
    /// `trace_gap_m` is the clearance from a trace's edge (a pair's outer edges) to the pour, on the
    /// layers the stackup pours (`StackupLayer.poured_signal`, or `ViaConfig.with_poured_feeds()`).
    /// `exit_trace_gap_m` is that of the exit trace, and `None` the same as the entry's.
    /// Round the via, the pour leaves the layer's antipad open. `fence` stitches the pour to the
    /// other ground; without one, only return vias that reach the poured layers tie it down.
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_pour(CoplanarPour::default(), "CoplanarPour", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_pour(self.inner, "replace", changes)
    }

    #[getter]
    fn trace_gap_m(&self) -> f64 {
        self.inner.trace_gap_m
    }

    /// Clearance of the exit trace, its own or that of the entry.
    #[getter]
    fn exit_trace_gap_m(&self) -> f64 {
        self.inner.trace_gap_at(FeedEnd::Exit)
    }

    #[getter]
    fn fence(&self) -> Option<PyStitchingFence> {
        self.inner.fence.map(|inner| PyStitchingFence { inner })
    }

    fn __repr__(&self) -> String {
        let mut fields = vec![("trace_gap_m", float_repr(self.inner.trace_gap_m))];
        fields.extend(self.inner.exit_trace_gap_m.map(|gap_m| ("exit_trace_gap_m", float_repr(gap_m))));
        fields.push(("fence", self.fence().map_or_else(|| "None".to_owned(), |f| f.__repr__())));
        class_repr("CoplanarPour", &fields)
    }
}

/// What one copper layer of a via has of its own. `None` is as on all other layers.
#[pyclass(name = "ViaLayer", module = "em_lab.via_3d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyViaLayer {
    inner: ViaLayer,
}

fn antipad_shape(value: &Bound<'_, PyAny>) -> PyResult<AntipadShape> {
    let name = value.extract::<String>()?;
    let known = AntipadShape::ALL.into_iter().find(|shape| shape.label() == name);
    known.ok_or_else(|| value_err(format!("antipad_shape is \"round\" or \"slot\", not {name:?}")))
}

/// Sets the fields of [`ViaLayer`] that are given.
fn change_layer(inner: &mut ViaLayer, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    set_fields(function, fields, |name, value| {
        match name {
            "antipad_diameter_m" => inner.antipad_diameter_m = value.extract()?,
            "antipad_shape" => {
                inner.antipad_shape = if value.is_none() { None } else { Some(antipad_shape(value)?) };
            }
            "pad" => inner.pad = value.extract()?,
            "pad_diameter_m" => inner.pad_diameter_m = value.extract()?,
            _ => return Ok(false),
        }
        Ok(true)
    })
}

#[pymethods]
impl PyViaLayer {
    /// `antipad_diameter_m` is the opening round each barrel, in a plane or a pour, and `antipad_shape` its
    /// shape. `pad` is whether the barrel has a pad there. It always has one where a trace joins it, and where it ends on a
    /// signal layer. `pad_diameter_m` is the size of that pad.
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut inner = ViaLayer::default();
        change_layer(&mut inner, "ViaLayer", fields)?;
        Ok(Self { inner })
    }

    #[getter]
    fn antipad_diameter_m(&self) -> Option<f64> {
        self.inner.antipad_diameter_m
    }

    #[getter]
    fn antipad_shape(&self) -> Option<&'static str> {
        self.inner.antipad_shape.map(AntipadShape::label)
    }

    #[getter]
    fn pad(&self) -> Option<bool> {
        self.inner.pad
    }

    #[getter]
    fn pad_diameter_m(&self) -> Option<f64> {
        self.inner.pad_diameter_m
    }

    fn __repr__(&self) -> String {
        let pad = self.inner.pad.map_or("None", |pad| if pad { "True" } else { "False" });
        class_repr(
            "ViaLayer",
            &[
                ("antipad_diameter_m", float_repr(self.inner.antipad_diameter_m)),
                ("antipad_shape", self.antipad_shape().map_or("None".to_owned(), |shape| format!("'{shape}'"))),
                ("pad", pad.to_owned()),
                ("pad_diameter_m", float_repr(self.inner.pad_diameter_m)),
            ],
        )
    }
}

/// Drilling out the barrel past a feed layer from one face of the board, to shorten its stub.
#[pyclass(name = "Backdrill", module = "em_lab.via_3d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyBackdrill {
    inner: Backdrill,
}

#[pymethods]
impl PyBackdrill {
    /// `residual_stub_m` of barrel is left past the feed layer, so the drill never cuts into it.
    /// `diameter_m` is that of the backdrill, which has to be wider than the via's drill: fabs
    /// commonly drill 0.2 mm over, and leave 0.15 mm, which is the default.
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let (mut diameter_m, mut residual_stub_m) = (None, Backdrill::COMMON_RESIDUAL_STUB_M);
        set_fields("Backdrill", fields, |name, value| {
            match name {
                "diameter_m" => diameter_m = Some(value.extract()?),
                "residual_stub_m" => residual_stub_m = value.extract()?,
                _ => {
                    let whole = "which is that of the backdrill itself";
                    return unknown_field(name, &[("diameter_oversize_m", "diameter_m", whole)]);
                }
            }
            Ok(true)
        })?;
        let diameter_m = diameter_m.ok_or_else(|| PyTypeError::new_err("Backdrill() needs diameter_m"))?;
        Ok(Self { inner: Backdrill { residual_stub_m, diameter_m } })
    }

    #[getter]
    fn residual_stub_m(&self) -> f64 {
        self.inner.residual_stub_m
    }

    #[getter]
    fn diameter_m(&self) -> f64 {
        self.inner.diameter_m
    }

    fn __repr__(&self) -> String {
        class_repr(
            "Backdrill",
            &[
                ("diameter_m", float_repr(self.inner.diameter_m)),
                ("residual_stub_m", float_repr(self.inner.residual_stub_m)),
            ],
        )
    }
}

/// A feed line from the 2D field solver.
#[pyclass(name = "FeedSolution", module = "em_lab.via_3d", frozen, get_all)]
pub struct PyFeedSolution {
    /// Trace width: solved for `trace_z0_ohms`, or as set.
    width_m: f64,
    /// `Z0`, or `Z_diff` for a pair.
    z_ohms: f64,
    /// Effective permittivity (of the odd mode for a pair).
    eps_eff: f64,
}

#[pymethods]
impl PyFeedSolution {
    fn __repr__(&self) -> String {
        class_repr(
            "FeedSolution",
            &[
                ("width_m", float_repr(self.width_m)),
                ("z_ohms", float_repr(self.z_ohms)),
                ("eps_eff", float_repr(self.eps_eff)),
            ],
        )
    }
}

/// A via stub: barrel past a feed layer that rings at its quarter wavelength.
#[pyclass(name = "ViaStub", module = "em_lab.via_3d", frozen, get_all)]
pub struct PyViaStub {
    /// `"top"` or `"bottom"`: the face of the board the stub runs towards.
    side: &'static str,
    length_m: f64,
    /// Thickness-weighted permittivity of the dielectrics the stub runs through.
    epsilon_r_eff: f64,
    /// First quarter-wave resonance, where the stub notches S21. The pads pull the real notch
    /// somewhat lower.
    quarter_wave_hz: f64,
}

#[pymethods]
impl PyViaStub {
    fn __repr__(&self) -> String {
        format!(
            "ViaStub(side='{}', length_m={}, quarter_wave_hz={})",
            self.side,
            float_repr(self.length_m),
            float_repr(self.quarter_wave_hz)
        )
    }
}

#[derive(IntoPyObject)]
enum FeedAnalytics {
    Single(PyMicrostripAnalytics),
    Pair(PyCoupledMicrostripAnalytics),
}

#[derive(IntoPyObject)]
enum CoreAnalytics {
    Single(PyCoaxAnalytics),
    Pair(PyDiffCoaxAnalytics),
}

/// A via or differential via pair from a trace on one signal layer to a trace on another, through
/// at least two planes, with its drill span, backdrilling, ground pour and return vias. Immutable,
/// and always valid: an impossible geometry raises `ValueError` when it is made.
#[pyclass(
    name = "ViaConfig",
    module = "em_lab.via_3d",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyViaConfig {
    pub(crate) inner: ViaConfig,
}

impl From<ViaConfig> for PyViaConfig {
    fn from(inner: ViaConfig) -> Self {
        Self { inner }
    }
}

fn changed(
    mut config: ViaConfig,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyViaConfig> {
    if given(fields, "trace_width_m")? && given(fields, "trace_z0_ohms")? {
        return Err(PyTypeError::new_err(format!(
            "{function}() takes trace_width_m or trace_z0_ohms, not both"
        )));
    }
    if given(fields, "exit_trace_width_m")? && given(fields, "exit_trace_z0_ohms")? {
        return Err(PyTypeError::new_err(format!(
            "{function}() takes exit_trace_width_m or exit_trace_z0_ohms, not both"
        )));
    }
    let (mut via_pitch_m, mut trace_gap_m) = (config.via_pitch_m(), config.trace_gap_m());
    let c = &mut config;
    set_fields(function, fields, |name, value| {
        match name {
            "stackup" => c.stackup = value.extract::<PyPcbStackup>()?.inner,
            "via_pitch_m" => {
                via_pitch_m = value.extract()?;
                if via_pitch_m.is_none() && !given(fields, "trace_gap_m")? {
                    trace_gap_m = None;
                }
            }
            "trace_gap_m" => trace_gap_m = value.extract()?,
            "exit_trace_gap_m" => c.exit_trace_gap_m = value.extract()?,
            "drill_diameter_m" => c.drill_diameter_m = value.extract()?,
            "pad_diameter_m" => c.pad_diameter_m = value.extract()?,
            "antipad_diameter_m" => c.antipad_diameter_m = value.extract()?,
            "antipad_shape" => c.antipad_shape = antipad_shape(value)?,
            "copper_roughness_m" => c.copper_roughness_m = value.extract()?,
            "entry_layer" => c.entry_layer = value.extract()?,
            "exit_layer" => c.exit_layer = value.extract()?,
            "drill" => c.drill = span_from_py(value.extract()?),
            "backdrill_top" => {
                c.backdrill_top = value.extract::<Option<PyBackdrill>>()?.map(|b| b.inner);
            }
            "backdrill_bottom" => {
                c.backdrill_bottom = value.extract::<Option<PyBackdrill>>()?.map(|b| b.inner);
            }
            "unused_pads" => c.unused_pads = value.extract()?,
            "layers" => {
                let layers = value.extract::<BTreeMap<usize, PyViaLayer>>()?;
                c.layers = layers.into_iter().map(|(i, own)| (i, own.inner)).collect();
                c.layers.retain(|_, own| *own != ViaLayer::default());
            }
            "pour" => c.pour = value.extract::<PyCoplanarPour>()?.inner,
            "return_vias" => c.return_vias = value.extract::<PyReturnViaRing>()?.inner,
            "port_ohms" => c.port_ohms = value.extract()?,
            "trace_width_m" => c.trace_width = TraceWidth::FixedM(value.extract()?),
            "trace_z0_ohms" => c.trace_width = TraceWidth::AutoTargetOhms(value.extract()?),
            "exit_trace_width_m" => {
                c.exit_trace_width = value.extract::<Option<f64>>()?.map(TraceWidth::FixedM);
            }
            "exit_trace_z0_ohms" => {
                c.exit_trace_width = value.extract::<Option<f64>>()?.map(TraceWidth::AutoTargetOhms);
            }
            "entry_length_m" => c.entry_length_m = value.extract()?,
            "exit_length_m" => c.exit_length_m = value.extract()?,
            "port_margin_m" => c.port_margin_m = value.extract()?,
            "board_width_m" => c.board_width_m = value.extract()?,
            "air_padding_m" => c.air_padding_m = value.extract()?,
            "resolution_m" => c.resolution_m = value.extract()?,
            "min_z_step_m" => c.min_z_step_m = value.extract()?,
            "f_max_hz" => c.f_max_hz = value.extract()?,
            "duration_s" => c.duration_s = value.extract()?,
            _ => {
                let renamed = [
                    ("barrel_radius_m", "drill_diameter_m", TWICE),
                    ("antipad_radius_m", "antipad_diameter_m", TWICE),
                    ("exit_antipad_radius_m", "the antipad of each layer near the exit", OWN_ANTIPAD),
                    ("exit_antipad_diameter_m", "the antipad of each layer near the exit", OWN_ANTIPAD),
                    ("non_functional_pads", "unused_pads", ONE_LAYER),
                    ("plane_pads", "unused_pads", ONE_LAYER),
                ];
                return unknown_field(name, &renamed);
            }
        }
        Ok(true)
    })?;
    config.topology = match (via_pitch_m, trace_gap_m) {
        (Some(via_pitch_m), Some(trace_gap_m)) => ViaTopology::Differential {
            via_pitch_m,
            trace_gap_m,
        },
        (None, None) if given(fields, "exit_trace_gap_m")? => {
            return Err(PyTypeError::new_err(format!("{function}(): a single via has no exit_trace_gap_m")));
        }
        (None, None) => {
            config.exit_trace_gap_m = None;
            ViaTopology::SingleEnded
        }
        _ => {
            return Err(PyTypeError::new_err(format!(
                "{function}(): a pair needs both via_pitch_m and trace_gap_m, and a single via neither"
            )));
        }
    };
    config.validate().map_err(value_err)?;
    Ok(config.into())
}

impl PyViaConfig {
    /// Solves the feed widths that are for a target impedance first, so what depends on them (where the
    /// return vias and the fence go, the TDR path, the scene) is what the simulation gets.
    fn sized(&self, py: Python<'_>) -> PyResult<&ViaConfig> {
        py.detach(|| self.inner.solve_auto_widths_2d()).map_err(value_err)?;
        Ok(&self.inner)
    }

    fn target_ohms(&self, end: FeedEnd) -> Option<f64> {
        match self.inner.trace_width_setting(end) {
            TraceWidth::AutoTargetOhms(ohms) => Some(ohms),
            TraceWidth::FixedM(_) | TraceWidth::SameAsEntry => None,
        }
    }
}

#[pymethods]
impl PyViaConfig {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed(ViaConfig::default(), "ViaConfig", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed(self.inner.clone(), "replace", changes)
    }

    /// A copy where `layer`, by its index in `stackup.layers`, has its own `antipad_diameter_m`,
    /// `antipad_shape`, `pad` or `pad_diameter_m`, as in `ViaLayer`. With `None` it is as all the others
    /// again. What isn't given stays.
    #[pyo3(signature = (layer, **changes))]
    fn with_layer(&self, layer: usize, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut inner = self.inner.clone();
        let mut result = Ok(());
        inner.edit_layer(layer, |own| result = change_layer(own, "with_layer", changes));
        result?;
        inner.validate().map_err(value_err)?;
        Ok(Self { inner })
    }

    /// A single through via between top and bottom microstrips, in an even ring of eight return
    /// vias buried between the inner planes: the validation case, whose core matches the 2D
    /// solve.
    #[staticmethod]
    fn coax_4layer() -> Self {
        ViaConfig::coax_4layer_default().into()
    }

    /// What a cheap fab can build on the same board, through-hole drills only: six return vias
    /// placed clear of the traces, ground pour on both signal layers and an RF stitching fence.
    #[staticmethod]
    fn through_hole_4layer() -> Self {
        ViaConfig::through_hole_4layer_default().into()
    }

    /// A pair between 100 ohm traces, with four buried return vias round each barrel's outer
    /// side.
    #[staticmethod]
    fn diff_coax_4layer() -> Self {
        ViaConfig::diff_coax_4layer_default().into()
    }

    /// A 2 mm, 6-layer board with a through via from the top microstrip to a stripline,
    /// leaving 1.6 mm of stub below it that notches S21 near 22 GHz.
    #[staticmethod]
    fn stub_6layer() -> Self {
        ViaConfig::stub_6layer_default().into()
    }

    /// `stub_6layer` backdrilled from the bottom, leaving 0.15 mm of stub.
    #[staticmethod]
    fn backdrilled_6layer() -> Self {
        ViaConfig::backdrilled_6layer_default().into()
    }

    /// `stub_6layer` with a blind via that ends at the stripline: no stub.
    #[staticmethod]
    fn blind_6layer() -> Self {
        ViaConfig::blind_6layer_default().into()
    }

    /// The preset called `name`, as in `presets()`.
    #[staticmethod]
    fn from_preset(name: &str) -> PyResult<Self> {
        let preset = preset_named(name, ViaPreset::from_name, &ViaPreset::ALL.map(ViaPreset::name))?;
        Ok(ViaConfig::from_preset(preset).into())
    }

    /// The vias most boards need by name, the same as in the app, in the order it lists them.
    /// All are drilled through, as a cheap fab builds them: single vias at 50 ohm and pairs at
    /// 100 ohm. Unless the name says otherwise, the feed layers are poured and fenced, and the
    /// return vias are a mirrored pair per single via, or one beside each barrel of a pair.
    #[staticmethod]
    fn presets(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
        let presets = PyDict::new(py);
        for preset in ViaPreset::ALL {
            presets.set_item(preset.name(), Self::from(ViaConfig::from_preset(preset)))?;
        }
        Ok(presets)
    }

    #[getter]
    fn stackup(&self) -> PyPcbStackup {
        PyPcbStackup {
            inner: self.inner.stackup.clone(),
        }
    }

    /// Distance between the barrels of a pair, or `None` for a single via.
    #[getter]
    fn via_pitch_m(&self) -> Option<f64> {
        self.inner.via_pitch_m()
    }

    /// Edge-to-edge gap between the traces of a pair, or `None` for a single via.
    #[getter]
    fn trace_gap_m(&self) -> Option<f64> {
        self.inner.trace_gap_m()
    }

    /// The gap between the exit traces of a pair, their own or that of the entry.
    #[getter]
    fn exit_trace_gap_m(&self) -> Option<f64> {
        self.inner.trace_gap_at(FeedEnd::Exit)
    }

    #[getter]
    fn drill_diameter_m(&self) -> f64 {
        self.inner.drill_diameter_m
    }

    #[getter]
    fn pad_diameter_m(&self) -> f64 {
        self.inner.pad_diameter_m
    }

    #[getter]
    fn antipad_diameter_m(&self) -> f64 {
        self.inner.antipad_diameter_m
    }

    /// What single copper layers have of their own, by their index in `stackup.layers`.
    #[getter]
    fn layers(&self) -> BTreeMap<usize, PyViaLayer> {
        self.inner.layers.iter().map(|(&i, &inner)| (i, PyViaLayer { inner })).collect()
    }

    /// Diameter of the antipad on `layer`: its own, or that of all others.
    fn antipad_diameter_at(&self, layer: usize) -> f64 {
        self.inner.antipad_diameter_at(layer)
    }

    /// The layers where the antipad is a slot.
    fn slot_layers(&self) -> Vec<usize> {
        self.inner.slot_layers()
    }

    /// Diameter that a pad on `layer` has: its own, or that of all others.
    fn pad_diameter_at(&self, layer: usize) -> f64 {
        self.inner.pad_diameter_at(layer)
    }

    /// Whether the barrel has a pad on `layer`.
    fn has_pad(&self, layer: usize) -> bool {
        self.inner.has_pad(layer)
    }

    /// Layer of the entry trace (port 1): its index in `stackup.layers`, the number that the page shows.
    #[getter]
    fn entry_layer(&self) -> usize {
        self.inner.entry_layer
    }

    /// Layer of the exit trace (port 2): its index in `stackup.layers`, the number that the page shows.
    #[getter]
    fn exit_layer(&self) -> usize {
        self.inner.exit_layer
    }

    /// The signal via's drill span: `None` through the board, or the `(top, bottom)`
    /// layers it joins, by their index in `stackup.layers`.
    #[getter]
    fn drill(&self) -> Option<(usize, usize)> {
        span_to_py(self.inner.drill)
    }

    #[getter]
    fn backdrill_top(&self) -> Option<PyBackdrill> {
        self.inner.backdrill_top.map(|inner| PyBackdrill { inner })
    }

    #[getter]
    fn backdrill_bottom(&self) -> Option<PyBackdrill> {
        self.inner.backdrill_bottom.map(|inner| PyBackdrill { inner })
    }

    /// `"round"` for a circle round each barrel, or `"slot"` for one slot round both barrels of a pair, on all
    /// layers. A slot is as wide as the circle would be, and a single via never has one.
    #[getter]
    fn antipad_shape(&self) -> &'static str {
        self.inner.antipad_shape.label()
    }

    /// Roughness of the copper of the traces and the ground beside them: Rz, as in data sheets of foils. 0 is
    /// smooth copper, which still has a loss from its skin effect, and `None` is copper without any loss.
    /// In 3D, the barrel, the pads and the planes have it too.
    #[getter]
    fn copper_roughness_m(&self) -> Option<f64> {
        self.inner.copper_roughness_m
    }

    /// Whether the barrel keeps pads on the layers that it passes without a trace, inside the antipads
    /// of planes and pour. `layers` has the choices for single layers.
    #[getter]
    fn unused_pads(&self) -> bool {
        self.inner.unused_pads
    }

    /// The pour's clearances and fence, used on the layers the stackup pours.
    #[getter]
    fn pour(&self) -> PyCoplanarPour {
        PyCoplanarPour { inner: self.inner.pour }
    }

    /// A copy with ground poured round the traces on the entry and exit layers.
    fn with_poured_feeds(&self) -> Self {
        Self { inner: self.inner.clone().with_poured_feeds() }
    }

    /// A copy with ground poured round the traces on every signal layer.
    fn with_poured_signal_layers(&self) -> Self {
        Self { inner: self.inner.clone().with_poured_signal_layers() }
    }

    #[getter]
    fn return_vias(&self) -> PyReturnViaRing {
        PyReturnViaRing { inner: self.inner.return_vias.clone() }
    }

    /// `"through"`, `"blind"` or `"buried"`: how the drill sits in the board.
    #[getter]
    fn via_kind(&self) -> &'static str {
        match self.inner.via_kind() {
            via_3d::ViaKind::Through => "through",
            via_3d::ViaKind::Blind => "blind",
            via_3d::ViaKind::Buried => "buried",
        }
    }

    /// Reference impedance of the ports: differential for a pair.
    #[getter]
    fn port_ohms(&self) -> f64 {
        self.inner.port_ohms
    }

    /// Width of the entry trace as simulated: set, or solved for `trace_z0_ohms` with the 2D field
    /// solver (see `feed_solution`). The first call for a design can take a few seconds.
    /// Releases the GIL.
    #[getter]
    fn trace_width_m(&self, py: Python<'_>) -> PyResult<f64> {
        self.feed_solution(py, "entry").map(|s| s.width_m)
    }

    /// The impedance the entry trace's width is solved for (differential for a pair), or `None` if
    /// the width is fixed.
    #[getter]
    fn trace_z0_ohms(&self) -> Option<f64> {
        self.target_ohms(FeedEnd::Entry)
    }

    /// Width of the exit trace as simulated, like `trace_width_m`.
    #[getter]
    fn exit_trace_width_m(&self, py: Python<'_>) -> PyResult<f64> {
        self.feed_solution(py, "exit").map(|s| s.width_m)
    }

    /// The impedance the exit trace's width is solved for, or `None` if the width is fixed.
    #[getter]
    fn exit_trace_z0_ohms(&self) -> Option<f64> {
        self.target_ohms(FeedEnd::Exit)
    }

    /// Length of the top trace, from port 1 to the via.
    #[getter]
    fn entry_length_m(&self) -> f64 {
        self.inner.entry_length_m
    }

    /// Length of the bottom trace, from the via to port 2.
    #[getter]
    fn exit_length_m(&self) -> f64 {
        self.inner.exit_length_m
    }

    /// Board past each port.
    #[getter]
    fn port_margin_m(&self) -> f64 {
        self.inner.port_margin_m
    }

    #[getter]
    fn board_width_m(&self) -> f64 {
        self.inner.board_width_m
    }

    #[getter]
    fn air_padding_m(&self) -> f64 {
        self.inner.air_padding_m
    }

    /// Cell size around the via, the traces and the ports.
    #[getter]
    fn resolution_m(&self) -> f64 {
        self.inner.resolution_m
    }

    /// Smallest cell height.
    #[getter]
    fn min_z_step_m(&self) -> f64 {
        self.inner.min_z_step_m
    }

    /// Highest frequency of the pulse.
    #[getter]
    fn f_max_hz(&self) -> f64 {
        self.inner.f_max_hz
    }

    /// Simulated time.
    #[getter]
    fn duration_s(&self) -> f64 {
        self.inner.duration_s
    }

    #[getter]
    fn is_differential(&self) -> bool {
        self.inner.is_differential()
    }

    /// Where the first mode between the inner planes starts to carry energy away from the via.
    #[getter]
    fn core_cutoff_hz(&self) -> f64 {
        self.inner.core_cutoff_hz()
    }

    /// Centre of each signal barrel.
    fn barrel_centres(&self) -> Vec<(f64, f64)> {
        self.inner.barrel_centres()
    }

    /// Centre of each return via. Solves the feed widths first (see `feed_solution`), as
    /// automatic placement keeps clear of the traces.
    fn return_via_positions(&self, py: Python<'_>) -> PyResult<Vec<(f64, f64)>> {
        Ok(self.sized(py)?.return_via_positions())
    }

    /// Where the return vias sit round the `+` barrel, anticlockwise from `+x` (degrees): the
    /// angles given, or where automatic placement put them. Solves the feed widths first.
    fn return_via_angles_deg(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        self.sized(py)?.return_via_angles_deg().map_err(value_err)
    }

    /// Centre of each stitching fence via, in the order of its rows. Solves the feed widths
    /// first, as the rows run beside the traces.
    fn fence_positions(&self, py: Python<'_>) -> PyResult<Vec<(f64, f64)>> {
        Ok(self.sized(py)?.fence_positions())
    }

    /// The fence's centre-to-centre pitch, or `None` without a fence.
    fn fence_pitch_m(&self) -> PyResult<Option<f64>> {
        let layout = self.inner.fence_layout().map_err(value_err)?;
        Ok(layout.map(|l| l.pitch_m))
    }

    /// The stubs the barrel leaves past the feed layers.
    fn stubs(&self) -> Vec<PyViaStub> {
        self.inner
            .stubs()
            .into_iter()
            .map(|s| PyViaStub {
                side: match s.side {
                    BoardSide::Top => "top",
                    BoardSide::Bottom => "bottom",
                },
                length_m: s.length_m,
                epsilon_r_eff: s.epsilon_r_eff,
                quarter_wave_hz: s.quarter_wave_hz,
            })
            .collect()
    }

    /// The feed trace at `end` (`"entry"` or `"exit"`) from the 2D field solver: its own cross-
    /// section, with the pour as coplanar ground where that layer is poured. Kept once solved, so
    /// only the first call for a design takes time. Releases the GIL.
    #[pyo3(signature = (end = "entry"))]
    fn feed_solution(&self, py: Python<'_>, end: &str) -> PyResult<PyFeedSolution> {
        let end = end_from_py(end)?;
        let s = py.detach(|| self.inner.solve_feed_2d(end)).map_err(value_err)?;
        Ok(PyFeedSolution {
            width_m: s.width_m,
            z_ohms: s.z_ohms,
            eps_eff: s.eps_eff,
        })
    }

    /// The textbook formula for the top trace or pair at the width simulated (see
    /// `feed_solution`). It ignores the pour, so it can differ from `feed_solution` by a few
    /// ohms.
    fn feed_analytics(&self, py: Python<'_>) -> PyResult<FeedAnalytics> {
        let config = self.sized(py)?;
        match config.coupled_microstrip_analytics() {
            Some(pair) => pair.map(|a| FeedAnalytics::Pair(a.into())),
            None => config
                .microstrip_analytics()
                .map(|a| FeedAnalytics::Single(a.into())),
        }
        .map_err(value_err)
    }

    /// The via between the inner planes as a long line, from a 2D boundary-element solution, or
    /// `None` for a single via without ground vias.
    fn core_analytics(&self, py: Python<'_>) -> PyResult<Option<CoreAnalytics>> {
        let config = &self.inner;
        let analytics = if config.is_differential() {
            let pair = py.detach(|| config.diff_coax_2d());
            pair.map(|r| r.map(|a| CoreAnalytics::Pair(a.into())))
        } else {
            let eps_eff = short_f64(config.core_er());
            let single = py.detach(|| config.coax_z0_2d());
            single.map(|r| {
                r.map(|z0_ohms| CoreAnalytics::Single(PyCoaxAnalytics { z0_ohms, eps_eff }))
            })
        };
        analytics.transpose().map_err(value_err)
    }

    /// Valid `(lo, hi)` search bounds (metres) for a geometric parameter on this config.
    ///
    /// Accepted names: `"return_via_distance_m"`, `"antipad_diameter_m"`, `"exit_antipad_diameter_m"`,
    /// `"via_pitch_m"`, `"trace_gap_m"`, `"exit_trace_gap_m"`, `"drill_diameter_m"`, `"return_via_diameter_m"`,
    /// `"pad_diameter_m"`, `"trace_width_m"`, `"exit_trace_width_m"`. With `layer`, `"antipad_diameter_m"` and
    /// `"pad_diameter_m"` are those of one copper layer.
    #[pyo3(signature = (param, *, layer = None))]
    fn param_bounds(&self, param: &str, layer: Option<usize>) -> PyResult<(f64, f64)> {
        Ok(self.inner.param_bounds(tunable(&self.inner, param, layer)?))
    }

    /// A copy with one size changed and all others as they are, by its name in `param_bounds`. A trace keeps its width
    /// when its gap changes.
    #[pyo3(signature = (param, value_m, *, layer = None))]
    fn with_size(&self, py: Python<'_>, param: &str, value_m: f64, layer: Option<usize>) -> PyResult<Self> {
        let param = tunable(&self.inner, param, layer)?;
        if !ViaOptimiseSpec::can_tune(&self.inner, param) {
            return Err(value_err(format!("this via has no {}", param.label(&self.inner))));
        }
        // Keeping an automatic width needs to know it
        let via = if matches!(param, ViaSearchParam::TraceGap(_)) { self.sized(py)? } else { &self.inner };
        let inner = via.with_size(param, value_m);
        inner.validate().map_err(value_err)?;
        Ok(Self { inner })
    }

    /// The path from port 1 to port 2, with the feeds' velocities from the 2D solve (see
    /// `feed_solution`), for `em_lab.rf_math.tdr_profile`. Every via has five sections: the entry
    /// trace, the transition over its pad or dogbone, the core down the barrel to the exit layer,
    /// and the transition and trace there.
    fn tdr_path(&self, py: Python<'_>) -> PyResult<Vec<PyTdrSection>> {
        let path = self.sized(py)?.tdr_path().map_err(value_err)?;
        Ok(path
            .into_iter()
            .map(|inner| PyTdrSection { inner })
            .collect())
    }

    /// The board, with lumped ports `port1` and `port2` (or `port1_p`, `port1_n`, ... for a pair).
    /// The traces run along x, and the bottom trace is at `z = 0`.
    fn build(&self) -> PyResult<PyContinuousScene> {
        Python::attach(|py| self.sized(py).cloned())?
            .build()
            .map(|inner| PyContinuousScene { inner })
            .map_err(value_err)
    }

    /// The mesher that `mesh` and `simulate` use, for the shapes of `build()`.
    fn mesher(&self) -> PyResult<PyMesher> {
        let config = Python::attach(|py| self.sized(py).cloned())?;
        (config.build())
            .and_then(|scene| config.mesher_for(&scene))
            .map(|inner| PyMesher { inner })
            .map_err(value_err)
    }

    fn mesh(&self, py: Python<'_>) -> PyResult<(PyContinuousScene, PyDiscreteScene, PyMeshReport)> {
        let (scene, discrete, report) = py.detach(|| self.inner.mesh()).map_err(value_err)?;
        Ok((
            PyContinuousScene { inner: scene },
            PyDiscreteScene::from_inner(py, discrete),
            PyMeshReport { inner: report },
        ))
    }

    fn __repr__(&self) -> String {
        let width = |names: [&'static str; 2], width: TraceWidth| match width {
            TraceWidth::AutoTargetOhms(ohms) => (names[0], float_repr(ohms)),
            TraceWidth::FixedM(width) => (names[1], float_repr(width)),
            TraceWidth::SameAsEntry => unreachable!("trace_width_setting resolves it"),
        };
        let mut fields = vec![
            ("stackup", self.stackup().__repr__()),
            ("via_pitch_m", float_repr(self.via_pitch_m())),
            ("trace_gap_m", float_repr(self.trace_gap_m())),
            ("drill_diameter_m", float_repr(self.inner.drill_diameter_m)),
            ("pad_diameter_m", float_repr(self.inner.pad_diameter_m)),
            ("antipad_diameter_m", float_repr(self.inner.antipad_diameter_m)),
            ("antipad_shape", format!("'{}'", self.antipad_shape())),
            ("unused_pads", if self.inner.unused_pads { "True" } else { "False" }.to_owned()),
            ("layers", {
                let layers: Vec<_> = self.layers().iter().map(|(i, own)| format!("{i}: {}", own.__repr__())).collect();
                format!("{{{}}}", layers.join(", "))
            }),
            ("entry_layer", self.inner.entry_layer.to_string()),
            ("exit_layer", self.inner.exit_layer.to_string()),
            ("drill", span_repr(self.inner.drill)),
            ("return_vias", self.return_vias().__repr__()),
            (
                "pour",
                self.pour().__repr__(),
            ),
            width(["trace_z0_ohms", "trace_width_m"], self.inner.trace_width),
            ("resolution_m", float_repr(self.inner.resolution_m)),
        ];
        fields.extend(self.inner.copper_roughness_m.map(|rz| ("copper_roughness_m", float_repr(rz))));
        fields.extend(self.inner.exit_trace_gap_m.map(|gap_m| ("exit_trace_gap_m", float_repr(gap_m))));
        if self.inner.exit_trace_width.is_some() {
            let exit = self.inner.trace_width_setting(FeedEnd::Exit);
            fields.push(width(["exit_trace_z0_ohms", "exit_trace_width_m"], exit));
        }
        class_repr("ViaConfig", &fields)
    }
}

pulsed_simulation_class! {
    /// A `ViaConfig` on the GPU. Call `run`, or `step` it yourself, also through `simulation`,
    /// and read `results`.
    PyViaSimulation, "Via3dSimulation", "em_lab.via_3d",
    config: PyViaConfig,
    results: PyViaResults,
    runs: ViaProbeSet,
    bake: ViaSimulation::from_meshed,
}

/// What the ports and the probes in the via's core measured. Voltages, currents and impedances are
/// differential for a pair. Fields that need the whole run are `None` until it is `complete`.
#[pyclass(name = "Via3dResults", module = "em_lab.via_3d", frozen, get_all)]
pub struct PyViaResults {
    /// Whether the run is over and every sample has been read back.
    complete: bool,
    steps_completed: usize,
    total_steps: usize,
    dt_s: f64,
    /// Time of each port sample: 0 when the centre of the pulse enters port 1.
    time_s: Reals,
    v1: Reals,
    i1: Reals,
    v2: Reals,
    i2: Reals,
    /// The wave sent into port 1, and what came back from it.
    incident: Reals,
    reflected: Reals,
    /// Impedance along the path from port 1 to port 2, with a region per section.
    tdr: Option<Py<PyTdrProfile>>,
    /// Frequencies of `s11` and `s21`.
    freqs_hz: Option<Reals>,
    s11: Option<Complexes>,
    s21: Option<Complexes>,
    /// Reference impedance of the S-parameters: the config's `port_ohms`.
    z_ref_ohms: Option<f64>,
    /// Impedance of the via's core, from voltages and currents on two planes inside it: the median
    /// of `core_z0_curve`. Also `None` if the core has no probes or is too short to measure.
    core_z0_ohms: Option<f64>,
    /// `(freqs_hz, z0_ohms)` in the band where the two planes resolve it.
    core_z0_curve: Option<(Reals, Reals)>,
    /// Largest port voltage in the last tenth of the run, in percent of the peak. If it is more
    /// than a few percent, raise `duration_s`.
    tail_pct_of_peak: Option<f64>,
}

impl PyViaResults {
    fn new(py: Python<'_>, results: ViaResults) -> PyResult<Self> {
        let reals = |x| reals(py, x);
        let ports = results.port_voltages;
        let tdr = results
            .tdr
            .map(|tdr| Py::new(py, PyTdrProfile { inner: tdr.profile }));
        let z_ref_ohms = results.sparams.as_ref().map(|s| s.port_ohms);
        let (freqs_hz, s11, s21) = match results.sparams {
            Some(sparams) => {
                let (freqs_hz, s11, s21) = sparam_arrays(py, sparams);
                (Some(freqs_hz), Some(s11), Some(s21))
            }
            None => (None, None, None),
        };
        let (core_z0_ohms, core_z0_curve) = match results.via_impedance {
            Some(core) => {
                let (f, z) = core
                    .curve_ghz_ohms
                    .iter()
                    .map(|p| (p[0] * 1e9, p[1]))
                    .unzip();
                (core.median_z0_ohms, Some((reals(f), reals(z))))
            }
            None => (None, None),
        };
        Ok(Self {
            complete: results.complete,
            steps_completed: results.steps_completed,
            total_steps: results.total_steps,
            dt_s: results.dt_s,
            time_s: scaled(py, &ports.time_ps, 1e-12),
            v1: reals(ports.v1),
            i1: reals(ports.i1),
            v2: reals(ports.v2),
            i2: reals(ports.i2),
            incident: reals(ports.incident),
            reflected: reals(ports.reflected),
            tdr: tdr.transpose()?,
            freqs_hz,
            s11,
            s21,
            z_ref_ohms,
            core_z0_ohms,
            core_z0_curve,
            tail_pct_of_peak: results.tail_pct_of_peak,
        })
    }
}

#[pymethods]
impl PyViaResults {
    fn __repr__(&self) -> String {
        let progress = if self.complete {
            "complete".to_owned()
        } else {
            format!("{} of {} steps", self.steps_completed, self.total_steps)
        };
        let core = self
            .core_z0_ohms
            .map_or_else(String::new, |z| format!(", core_z0_ohms={z:.2}"));
        format!("Via3dResults({progress}{core})")
    }
}

/// Runs one candidate of the optimiser, stopping on Ctrl-C like `simulate`.
fn run_candidate(
    py: Python<'_>,
    context: &PyGpuContext,
    config: ViaConfig,
) -> PyResult<ViaResults> {
    let stream = context.inner.stream(Some("via_3d_optimise"));
    let (simulation, scene, discrete, report) = py
        .detach(|| ViaSimulation::from_config(stream, config))
        .map_err(runtime_err)?;
    let design = DesignRun::new(py, simulation.into_parts(), (scene, discrete, report))?;
    design.finish(py)?;
    let steps = design.current_step(py)?;
    Ok(py.detach(|| design.run.results(steps)))
}

/// Tunes the trace widths and the via body together for a flat TDR trace at `target_ohms`, and
/// returns `(best_config, best_results)`. Releases the GIL.
#[pyfunction]
#[pyo3(signature = (context, config, *, target_ohms = None, tune = None, max_runs = 10))]
fn optimise(
    py: Python<'_>,
    context: &PyGpuContext,
    config: &PyViaConfig,
    target_ohms: Option<f64>,
    tune: Option<Vec<TunedSize>>,
    max_runs: usize,
) -> PyResult<(PyViaConfig, PyViaResults)> {
    let base = config.sized(py)?;
    let mut spec = optimise_spec(ViaSolver::Fdtd3d, base, target_ohms, tune, max_runs)?;
    // Its results would be thrown away: only the best design's are returned.
    spec.confirm_resolution_m = None;
    let mut optimiser: ViaOptimiser = py
        .detach(|| via_25d::start_optimiser(base, spec))
        .map_err(value_err)?;
    while let Some((_, candidate)) = optimiser.next_candidate() {
        let results = run_candidate(py, context, candidate.clone())?;
        py.detach(|| optimiser.record(results).clone());
    }
    if let ViaOptimiseStatus::Failed(message) = optimiser.status() {
        return Err(runtime_err(message.clone()));
    }
    let best = optimiser
        .best_index()
        .and_then(|i| Some((optimiser.design(i)?, &optimiser.points()[i].results)));
    let (config, results) = best.ok_or_else(|| runtime_err("the optimiser found no design"))?;
    Ok((config.clone().into(), PyViaResults::new(py, results.clone())?))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGroundVia>()?;
    m.add_class::<PyReturnViaRing>()?;
    m.add_class::<PyStitchingFence>()?;
    m.add_class::<PyCoplanarPour>()?;
    m.add_class::<PyViaLayer>()?;
    m.add_class::<PyBackdrill>()?;
    m.add_class::<PyFeedSolution>()?;
    m.add_class::<PyViaStub>()?;
    m.add_class::<PyViaConfig>()?;
    m.add_class::<PyViaSimulation>()?;
    m.add_class::<PyViaResults>()?;
    m.add_function(wrap_pyfunction!(simulate, m)?)?;
    m.add_function(wrap_pyfunction!(optimise, m)?)
}
