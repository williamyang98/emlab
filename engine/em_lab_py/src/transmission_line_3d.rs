//! `em_lab.transmission_line_3d`: PCB lines simulated in 3D FDTD, from a config to impedances.

use numpy::{IntoPyArray, PyArray1};
use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyDict, PyTuple},
};
use transmission_line_3d::{
    CoplanarGuard, CoupledExcitationMode, GuardStitchingVias, LineAnalytics, LineResultKind,
    SignalTopology, TransmissionLineConfig, TransmissionLineProbeSet, TransmissionLineResults,
    TransmissionLineSimulation,
};

use crate::{
    design_run::pulsed_simulation_class,
    fdtd_3d::{PyContinuousScene, PyDiscreteScene, PyMeshReport, PyMesher},
    fields::{class_repr, float_repr, given, set_fields},
    pcb_stackup::PyPcbStackup,
    rf_math::PyTwoPortNetworkResult,
    transmission_line_2d::Analytics,
    value_err,
};

/// Ground vias along the guards, `inset_from_edge_m` in from the edge that faces the signal.
#[pyclass(
    name = "GuardStitchingVias",
    module = "em_lab.transmission_line_3d",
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
    module = "em_lab.transmission_line_3d",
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
    /// `gap_m` away from the signal, and `guard_width_m` wide or (`None`) to the board's edge.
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

/// A straight trace or differential pair on one layer of a `PcbStackup`, with a source near one
/// end and two measurement planes. Immutable, and always valid: an impossible geometry raises
/// `ValueError` when it is made.
#[pyclass(
    name = "TransmissionLineConfig",
    module = "em_lab.transmission_line_3d",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyTransmissionLineConfig {
    inner: TransmissionLineConfig,
}

impl From<TransmissionLineConfig> for PyTransmissionLineConfig {
    fn from(inner: TransmissionLineConfig) -> Self {
        Self { inner }
    }
}

fn width_m(topology: &SignalTopology) -> f64 {
    match *topology {
        SignalTopology::SingleEnded { width_m }
        | SignalTopology::DifferentialPair { width_m, .. } => width_m,
    }
}

/// Changes `config` without checking the result.
fn set(
    config: &mut TransmissionLineConfig,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let c = &mut *config;
    let mut excitation = None;
    set_fields(function, fields, |name, value| {
        match name {
            "label" => c.label = value.extract()?,
            "stackup" => c.stackup = value.extract::<PyPcbStackup>()?.inner,
            "signal_layer_index" => c.signal_layer_index = value.extract()?,
            "width_m" => match &mut c.topology {
                SignalTopology::SingleEnded { width_m }
                | SignalTopology::DifferentialPair { width_m, .. } => *width_m = value.extract()?,
            },
            "gap_m" => {
                let width_m = width_m(&c.topology);
                let excitation = match c.topology {
                    SignalTopology::SingleEnded { .. } => CoupledExcitationMode::SingleEndedModal,
                    SignalTopology::DifferentialPair { excitation, .. } => excitation,
                };
                c.topology = match value.extract()? {
                    Some(gap_m) => SignalTopology::DifferentialPair {
                        width_m,
                        gap_m,
                        excitation,
                    },
                    None => SignalTopology::SingleEnded { width_m },
                };
            }
            "excitation" => excitation = Some(parse_excitation(value.extract()?)?),
            "coplanar_guard" => {
                c.coplanar_guard = value.extract::<Option<PyCoplanarGuard>>()?.map(|g| g.inner);
            }
            "f_max_hz" => c.f_max_hz = value.extract()?,
            "resolution_m" => c.resolution_m = value.extract()?,
            "pml_cells" => c.pml_cells = value.extract()?,
            "air_below_m" => c.air_below_m = value.extract()?,
            "air_above_m" => c.air_above_m = value.extract()?,
            "side_margin_m" => c.side_margin_m = value.extract()?,
            "launch_x_m" => c.launch_x_m = value.extract()?,
            "port1_from_launch_m" => c.port1_from_launch_m = value.extract()?,
            "port_separation_m" => c.port_separation_m = value.extract()?,
            "board_past_port2_m" => c.board_past_port2_m = value.extract()?,
            "loop_margin_across_m" => c.loop_margin_across_m = value.extract()?,
            "loop_margin_above_m" => c.loop_margin_above_m = value.extract()?,
            "max_reflections" => c.max_reflections = value.extract()?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    if let Some(mode) = excitation {
        match &mut c.topology {
            SignalTopology::DifferentialPair { excitation, .. } => *excitation = mode,
            SignalTopology::SingleEnded { .. } => {
                return Err(PyTypeError::new_err(format!(
                    "{function}() takes excitation only for a pair: give gap_m too"
                )));
            }
        }
    }
    if given(fields, "stackup")? && !given(fields, "signal_layer_index")? {
        let mut signal = Some(c.signal_layer_index);
        c.stackup.reconcile_active_signal(&mut signal);
        c.signal_layer_index = signal.unwrap_or_default();
    }
    Ok(())
}

fn validated(config: TransmissionLineConfig) -> PyResult<PyTransmissionLineConfig> {
    config.validate().map_err(value_err)?;
    Ok(config.into())
}

#[pymethods]
impl PyTransmissionLineConfig {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut config = TransmissionLineConfig {
            label: "Transmission line".to_owned(),
            ..TransmissionLineConfig::default()
        };
        set(&mut config, "TransmissionLineConfig", fields)?;
        // The margins that go with these materials and this resolution, unless given
        config.sync_solver_from_resolution();
        set(&mut config, "TransmissionLineConfig", fields)?;
        validated(config)
    }

    /// A copy with the given fields changed, and no others.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut config = self.inner.clone();
        set(&mut config, "replace", changes)?;
        validated(config)
    }

    /// A copy meshed with `resolution_m` cells, with the bandwidth, margins and port positions
    /// that go with them.
    fn with_resolution(&self, resolution_m: f64) -> PyResult<Self> {
        let mut config = self.inner.clone();
        config.resolution_m = resolution_m;
        config.sync_solver_from_resolution();
        validated(config)
    }

    #[staticmethod]
    fn microstrip_50ohm_fr4() -> Self {
        TransmissionLineConfig::microstrip_50ohm_fr4().into()
    }

    #[staticmethod]
    fn diff_microstrip_100ohm_fr4() -> Self {
        TransmissionLineConfig::diff_microstrip_100ohm_fr4().into()
    }

    #[staticmethod]
    fn stripline_50ohm_fr4() -> Self {
        TransmissionLineConfig::stripline_50ohm_fr4().into()
    }

    #[staticmethod]
    fn diff_stripline_100ohm_fr4() -> Self {
        TransmissionLineConfig::diff_stripline_100ohm_fr4().into()
    }

    /// A grounded coplanar waveguide with stitching vias.
    #[staticmethod]
    fn gcpw_50ohm_fr4() -> Self {
        TransmissionLineConfig::gcpw_50ohm_fr4().into()
    }

    /// A trace on the top layer of a 4-layer board.
    #[staticmethod]
    fn four_layer_microstrip_50ohm() -> Self {
        TransmissionLineConfig::four_layer_microstrip_50ohm().into()
    }

    /// Every preset above.
    #[staticmethod]
    fn presets() -> Vec<Self> {
        vec![
            Self::microstrip_50ohm_fr4(),
            Self::diff_microstrip_100ohm_fr4(),
            Self::stripline_50ohm_fr4(),
            Self::diff_stripline_100ohm_fr4(),
            Self::gcpw_50ohm_fr4(),
            Self::four_layer_microstrip_50ohm(),
        ]
    }

    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn stackup(&self) -> PyPcbStackup {
        PyPcbStackup {
            inner: self.inner.stackup.clone(),
        }
    }

    #[getter]
    fn coplanar_guard(&self) -> Option<PyCoplanarGuard> {
        self.inner
            .coplanar_guard
            .map(|inner| PyCoplanarGuard { inner })
    }

    #[getter]
    fn pml_cells<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.pml_cells)
    }

    #[getter]
    fn signal_layer_index(&self) -> usize {
        self.inner.signal_layer_index
    }

    #[getter]
    fn width_m(&self) -> f64 {
        width_m(&self.inner.topology)
    }

    /// Edge-to-edge gap of a differential pair, or `None` for a single trace.
    #[getter]
    fn gap_m(&self) -> Option<f64> {
        match self.inner.topology {
            SignalTopology::SingleEnded { .. } => None,
            SignalTopology::DifferentialPair { gap_m, .. } => Some(gap_m),
        }
    }

    /// What drives a pair: one trace (`'modal'`, which measures both modes), both traces against
    /// each other (`'odd'`) or both alike (`'even'`). `None` for a single trace.
    #[getter]
    fn excitation(&self) -> Option<&'static str> {
        match self.inner.topology {
            SignalTopology::SingleEnded { .. } => None,
            SignalTopology::DifferentialPair { excitation, .. } => Some(match excitation {
                CoupledExcitationMode::SingleEndedModal => "modal",
                CoupledExcitationMode::OddDifferential => "odd",
                CoupledExcitationMode::EvenCommon => "even",
            }),
        }
    }

    /// Highest frequency of the pulse.
    #[getter]
    fn f_max_hz(&self) -> f64 {
        self.inner.f_max_hz
    }

    /// Cell size around the traces and through the dielectrics.
    #[getter]
    fn resolution_m(&self) -> f64 {
        self.inner.resolution_m
    }

    #[getter]
    fn air_below_m(&self) -> f64 {
        self.inner.air_below_m
    }

    #[getter]
    fn air_above_m(&self) -> f64 {
        self.inner.air_above_m
    }

    /// Board beside the outermost conductor.
    #[getter]
    fn side_margin_m(&self) -> f64 {
        self.inner.side_margin_m
    }

    /// Distance from the board's edge to the source.
    #[getter]
    fn launch_x_m(&self) -> f64 {
        self.inner.launch_x_m
    }

    #[getter]
    fn port1_from_launch_m(&self) -> f64 {
        self.inner.port1_from_launch_m
    }

    #[getter]
    fn port_separation_m(&self) -> f64 {
        self.inner.port_separation_m
    }

    #[getter]
    fn board_past_port2_m(&self) -> f64 {
        self.inner.board_past_port2_m
    }

    /// Clearance of the current loops beside each trace.
    #[getter]
    fn loop_margin_across_m(&self) -> f64 {
        self.inner.loop_margin_across_m
    }

    #[getter]
    fn loop_margin_above_m(&self) -> f64 {
        self.inner.loop_margin_above_m
    }

    /// Round trips along the line that a pair is simulated for after the pulse.
    #[getter]
    fn max_reflections(&self) -> f64 {
        self.inner.max_reflections
    }

    /// Whether this is a differential pair.
    #[getter]
    fn is_coupled(&self) -> bool {
        self.inner.is_coupled()
    }

    /// Whether the signal runs between two planes.
    #[getter]
    fn is_stripline(&self) -> bool {
        self.inner.is_stripline()
    }

    /// The textbook formula for this line, or `None` if none covers it: coplanar guards, a
    /// covered microstrip, or a pair that is not centred between its planes.
    fn analytics(&self) -> PyResult<Option<Analytics>> {
        self.inner
            .analytics()
            .transpose()
            .map(|a| a.map(Into::into))
            .map_err(value_err)
    }

    /// The board, with line ports `port1` and `port2` (`port1_a`, `port1_b`, ... for a pair) and
    /// the sources that launch the pulse. The line runs along x, and the top of the plane below
    /// the signal is at `z = 0`.
    fn build(&self) -> PyResult<PyContinuousScene> {
        self.inner
            .build()
            .map(|inner| PyContinuousScene { inner })
            .map_err(value_err)
    }

    /// The mesher that `mesh` and `simulate` use.
    fn mesher(&self) -> PyResult<PyMesher> {
        self.inner
            .mesher()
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
        let guard = self
            .coplanar_guard()
            .map_or_else(|| "None".to_owned(), |g| g.__repr__());
        class_repr(
            "TransmissionLineConfig",
            &[
                ("label", format!("{:?}", self.inner.label)),
                ("stackup", self.stackup().__repr__()),
                (
                    "signal_layer_index",
                    self.inner.signal_layer_index.to_string(),
                ),
                ("width_m", float_repr(self.width_m())),
                ("gap_m", float_repr(self.gap_m())),
                ("coplanar_guard", guard),
                ("resolution_m", float_repr(self.inner.resolution_m)),
            ],
        )
    }
}

pulsed_simulation_class! {
    /// A `TransmissionLineConfig` on the GPU. Call `run`, or `step` it yourself, also through
    /// `simulation`, and read `results`.
    PyTransmissionLineSimulation, "TransmissionLineSimulation", "em_lab.transmission_line_3d",
    config: PyTransmissionLineConfig,
    results: PyTransmissionLineResults,
    runs: TransmissionLineProbeSet,
    bake: TransmissionLineSimulation::from_config,
}

/// Line parameters measured between two planes. The impedances and permittivities are medians over
/// the pulse's band. Those that do not apply to the line or its excitation, and those that no
/// sample has arrived for yet, are `None`.
///
/// Field names match `em_lab.electrostatic_2d.TemParameters`.
#[pyclass(
    name = "TransmissionLineResults",
    module = "em_lab.transmission_line_3d",
    frozen,
    get_all
)]
pub struct PyTransmissionLineResults {
    /// Whether the run is over and every sample has been read back.
    complete: bool,
    steps_completed: usize,
    total_steps: usize,
    dt_s: f64,
    /// Time of each sample of `waveforms`.
    time_s: Py<PyArray1<f64>>,
    /// Voltages (and, for a single trace, currents) at the ports: `v1`, `i1`, `v2`, `i2`, or
    /// `v1_a`, `v1_b`, `v2_a`, `v2_b`.
    waveforms: Py<PyDict>,
    /// Line and S-parameters of a single trace against frequency.
    network: Option<Py<PyTwoPortNetworkResult>>,
    /// Those of a pair's even mode: both traces driven alike.
    even_network: Option<Py<PyTwoPortNetworkResult>>,
    /// Those of a pair's odd mode: the traces driven against each other.
    odd_network: Option<Py<PyTwoPortNetworkResult>>,
    z0_ohms: Option<f64>,
    eps_eff: Option<f64>,
    z0_even_ohms: Option<f64>,
    z0_odd_ohms: Option<f64>,
    z_diff_ohms: Option<f64>,
    z_common_ohms: Option<f64>,
    eps_eff_even: Option<f64>,
    eps_eff_odd: Option<f64>,
    coupling_k: Option<f64>,
}

impl PyTransmissionLineResults {
    fn new(py: Python<'_>, results: TransmissionLineResults) -> PyResult<Self> {
        let network = |inner: Option<_>| {
            inner
                .map(|inner| Py::new(py, PyTwoPortNetworkResult { inner }))
                .transpose()
        };
        let waveforms = PyDict::new(py);
        let add =
            |name: &str, samples: Vec<f64>| waveforms.set_item(name, samples.into_pyarray(py));
        let common = Self {
            complete: results.complete,
            steps_completed: results.steps_completed,
            total_steps: results.total_steps,
            dt_s: results.dt_s,
            time_s: Vec::new().into_pyarray(py).unbind(),
            waveforms: waveforms.clone().unbind(),
            network: None,
            even_network: None,
            odd_network: None,
            z0_ohms: None,
            eps_eff: None,
            z0_even_ohms: None,
            z0_odd_ohms: None,
            z_diff_ohms: None,
            z_common_ohms: None,
            eps_eff_even: None,
            eps_eff_odd: None,
            coupling_k: None,
        };
        let seconds = |ns: Vec<f64>| -> Py<PyArray1<f64>> {
            let s: Vec<f64> = ns.into_iter().map(|t| t * 1e-9).collect();
            s.into_pyarray(py).unbind()
        };
        Ok(match results.kind {
            LineResultKind::SingleEnded(line) => {
                for (name, samples) in [
                    ("v1", line.v1),
                    ("i1", line.i1),
                    ("v2", line.v2),
                    ("i2", line.i2),
                ] {
                    add(name, samples)?;
                }
                let measured = !line.network.freqs_hz.is_empty();
                Self {
                    time_s: seconds(line.time_ns),
                    network: network(measured.then_some(line.network))?,
                    z0_ohms: line.median_z0_ohms,
                    eps_eff: line.median_eps_eff,
                    ..common
                }
            }
            LineResultKind::Coupled(pair) => {
                for (name, samples) in [
                    ("v1_a", pair.v1_a),
                    ("v1_b", pair.v1_b),
                    ("v2_a", pair.v2_a),
                    ("v2_b", pair.v2_b),
                ] {
                    add(name, samples)?;
                }
                Self {
                    time_s: seconds(pair.time_ns),
                    even_network: network(pair.even_network)?,
                    odd_network: network(pair.odd_network)?,
                    z0_even_ohms: pair.median_z0e_ohms,
                    z0_odd_ohms: pair.median_z0o_ohms,
                    z_diff_ohms: pair.median_z_diff_ohms,
                    z_common_ohms: pair.median_z_comm_ohms,
                    eps_eff_even: pair.median_eps_eff_e,
                    eps_eff_odd: pair.median_eps_eff_o,
                    coupling_k: pair.coupling_k,
                    ..common
                }
            }
        })
    }
}

#[pymethods]
impl PyTransmissionLineResults {
    fn __repr__(&self) -> String {
        let progress = if self.complete {
            "complete".to_owned()
        } else {
            format!("{} of {} steps", self.steps_completed, self.total_steps)
        };
        let values = [
            ("z0_ohms", self.z0_ohms),
            ("eps_eff", self.eps_eff),
            ("z_diff_ohms", self.z_diff_ohms),
            ("z_common_ohms", self.z_common_ohms),
        ];
        let values: String = values
            .iter()
            .filter_map(|&(name, value)| Some(format!(", {name}={:.2}", value?)))
            .collect();
        format!("TransmissionLineResults({progress}{values})")
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGuardStitchingVias>()?;
    m.add_class::<PyCoplanarGuard>()?;
    m.add_class::<PyTransmissionLineConfig>()?;
    m.add_class::<PyTransmissionLineSimulation>()?;
    m.add_class::<PyTransmissionLineResults>()?;
    m.add_function(wrap_pyfunction!(simulate, m)?)
}
