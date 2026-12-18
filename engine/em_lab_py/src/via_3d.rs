//! `em_lab.via_3d`: vias between microstrips simulated in 3D FDTD, from a config to a TDR trace,
//! the impedance of the via's core and S-parameters.

use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1};
use pyo3::{exceptions::PyTypeError, prelude::*, types::PyDict};
use via_3d::{
    GroundViaSpec, ReturnViaRing, RingAngles, TraceWidth, ViaConfig, ViaProbeSet, ViaResults,
    ViaShape, ViaSimulation, ViaSpan, ViaTopology,
};

/// The old evenly spaced cage, kept so the Python API works until it learns the return via ring
/// (see `web_app/docs/guide/todo.md`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct StitchingCage {
    count: usize,
    cage_radius_m: f64,
    rod_radius_m: f64,
    angle_offset_rad: f64,
}

impl StitchingCage {
    /// The ring this cage describes: buried between the core planes of `config` (through-hole
    /// when it has none), evenly round a single via, or over each barrel's outer arc for a pair.
    fn to_ring(self, config: &ViaConfig) -> ReturnViaRing {
        let span = config
            .core_planes()
            .and_then(|(a, b)| Some((config.copper_ordinal(a)?, config.copper_ordinal(b)?)))
            .map_or(ViaSpan::Through, |(top, bottom)| ViaSpan::Layers { top, bottom });
        let n = self.count as f64;
        let angles: Vec<f64> = match config.topology {
            ViaTopology::SingleEnded => (0..self.count)
                .map(|k| (self.angle_offset_rad + std::f64::consts::TAU * k as f64 / n).to_degrees())
                .collect(),
            ViaTopology::Differential { via_pitch_m, .. } => {
                let alpha = (0.5 * via_pitch_m / self.cage_radius_m).clamp(-1.0, 1.0).asin();
                let span = std::f64::consts::PI + 2.0 * alpha;
                (0..self.count)
                    .map(|k| (-alpha + (k as f64 + 0.5) / n * span).to_degrees())
                    .collect()
            }
        };
        ReturnViaRing {
            radius_m: self.cage_radius_m,
            via: GroundViaSpec {
                radius_m: self.rod_radius_m,
                shape: ViaShape::Round,
                span,
            },
            angles: RingAngles::Explicit(angles),
            mirror: true,
        }
    }

    fn from_ring(ring: &ReturnViaRing) -> Self {
        let angle_offset_rad = match &ring.angles {
            RingAngles::Explicit(deg) => deg.first().copied().unwrap_or(0.0).to_radians(),
            RingAngles::Auto { .. } => 0.0,
        };
        Self {
            count: ring.angles.count(),
            cage_radius_m: ring.radius_m,
            rod_radius_m: ring.via.radius_m,
            angle_offset_rad,
        }
    }
}

use crate::{
    design_run::pulsed_simulation_class,
    fdtd_3d::{PyContinuousScene, PyDiscreteScene, PyMeshReport, PyMesher},
    fields::{class_repr, float_repr, given, set_fields, short_f64},
    pcb_stackup::PyPcbStackup,
    rf_math::{
        PyCoupledMicrostripAnalytics, PyDiffCoaxAnalytics, PyMicrostripAnalytics, PyTdrProfile,
        PyTdrSection,
    },
    value_err,
    via_2d::PyCoaxAnalytics,
};

/// Ground vias around the signal via, between the two inner planes: `count` on a ring, or for a
/// pair `count` on an arc around the outer side of each barrel.
#[pyclass(
    name = "StitchingCage",
    module = "em_lab.via_3d",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyStitchingCage {
    inner: StitchingCage,
}

#[pymethods]
impl PyStitchingCage {
    /// `cage_radius_m` is from the centre of a signal barrel to the centres of its ground vias.
    /// `angle_offset_rad` turns a single via's ring.
    #[new]
    #[pyo3(signature = (count, cage_radius_m, rod_radius_m, angle_offset_rad = 0.0))]
    fn new(count: usize, cage_radius_m: f64, rod_radius_m: f64, angle_offset_rad: f64) -> Self {
        Self {
            inner: StitchingCage {
                count,
                cage_radius_m,
                rod_radius_m,
                angle_offset_rad,
            },
        }
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut inner = self.inner;
        set_fields("replace", changes, |name, value| {
            match name {
                "count" => inner.count = value.extract()?,
                "cage_radius_m" => inner.cage_radius_m = value.extract()?,
                "rod_radius_m" => inner.rod_radius_m = value.extract()?,
                "angle_offset_rad" => inner.angle_offset_rad = value.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        Ok(Self { inner })
    }

    #[getter]
    fn count(&self) -> usize {
        self.inner.count
    }

    #[getter]
    fn cage_radius_m(&self) -> f64 {
        self.inner.cage_radius_m
    }

    #[getter]
    fn rod_radius_m(&self) -> f64 {
        self.inner.rod_radius_m
    }

    #[getter]
    fn angle_offset_rad(&self) -> f64 {
        self.inner.angle_offset_rad
    }

    fn __repr__(&self) -> String {
        class_repr(
            "StitchingCage",
            &[
                ("count", self.inner.count.to_string()),
                ("cage_radius_m", float_repr(self.inner.cage_radius_m)),
                ("rod_radius_m", float_repr(self.inner.rod_radius_m)),
                ("angle_offset_rad", float_repr(self.inner.angle_offset_rad)),
            ],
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

/// A via or differential via pair from a microstrip on the top signal layer to one on the bottom
/// signal layer, through at least two planes. Immutable, and always valid: an impossible geometry
/// raises `ValueError` when it is made.
#[pyclass(
    name = "ViaConfig",
    module = "em_lab.via_3d",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyViaConfig {
    inner: ViaConfig,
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
            "barrel_radius_m" => c.barrel_radius_m = value.extract()?,
            "pad_diameter_m" => c.pad_diameter_m = value.extract()?,
            "pad_thickness_m" => c.pad_thickness_m = value.extract()?,
            "antipad_radius_m" => c.antipad_radius_m = value.extract()?,
            "stitching" => {
                c.return_vias = value
                    .extract::<Option<PyStitchingCage>>()?
                    .map(|s| s.inner.to_ring(c));
            }
            "port_ohms" => c.port_ohms = value.extract()?,
            "trace_width_m" => c.trace_width = TraceWidth::FixedM(value.extract()?),
            "trace_z0_ohms" => c.trace_width = TraceWidth::AutoTargetOhms(value.extract()?),
            "entry_length_m" => c.entry_length_m = value.extract()?,
            "exit_length_m" => c.exit_length_m = value.extract()?,
            "port_margin_m" => c.port_margin_m = value.extract()?,
            "board_width_m" => c.board_width_m = value.extract()?,
            "air_padding_m" => c.air_padding_m = value.extract()?,
            "resolution_m" => c.resolution_m = value.extract()?,
            "min_z_step_m" => c.min_z_step_m = value.extract()?,
            "f_max_hz" => c.f_max_hz = value.extract()?,
            "duration_s" => c.duration_s = value.extract()?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    config.topology = match (via_pitch_m, trace_gap_m) {
        (Some(via_pitch_m), Some(trace_gap_m)) => ViaTopology::Differential {
            via_pitch_m,
            trace_gap_m,
        },
        (None, None) => ViaTopology::SingleEnded,
        _ => {
            return Err(PyTypeError::new_err(format!(
                "{function}(): a pair needs both via_pitch_m and trace_gap_m, and a single via neither"
            )));
        }
    };
    config.validate().map_err(value_err)?;
    Ok(config.into())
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

    /// A single via in a ring of eight ground vias.
    #[staticmethod]
    fn coax_4layer() -> Self {
        ViaConfig::coax_4layer_default().into()
    }

    /// A single via without ground vias.
    #[staticmethod]
    fn unstitched_4layer() -> Self {
        ViaConfig::unstitched_4layer_default().into()
    }

    /// A pair between 100 ohm traces, with two arcs of four ground vias.
    #[staticmethod]
    fn diff_coax_4layer() -> Self {
        ViaConfig::diff_coax_4layer_default().into()
    }

    /// Every preset above.
    #[staticmethod]
    fn presets() -> Vec<Self> {
        vec![
            Self::coax_4layer(),
            Self::unstitched_4layer(),
            Self::diff_coax_4layer(),
        ]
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

    #[getter]
    fn barrel_radius_m(&self) -> f64 {
        self.inner.barrel_radius_m
    }

    #[getter]
    fn pad_diameter_m(&self) -> f64 {
        self.inner.pad_diameter_m
    }

    #[getter]
    fn pad_thickness_m(&self) -> f64 {
        self.inner.pad_thickness_m
    }

    #[getter]
    fn antipad_radius_m(&self) -> f64 {
        self.inner.antipad_radius_m
    }

    #[getter]
    fn stitching(&self) -> Option<PyStitchingCage> {
        self.inner.return_vias.as_ref().map(|ring| PyStitchingCage {
            inner: StitchingCage::from_ring(ring),
        })
    }

    /// Reference impedance of the ports: differential for a pair.
    #[getter]
    fn port_ohms(&self) -> f64 {
        self.inner.port_ohms
    }

    /// Width of the traces, also when it comes from `trace_z0_ohms`.
    #[getter]
    fn trace_width_m(&self) -> PyResult<f64> {
        self.inner.resolved_trace_width_m().map_err(value_err)
    }

    /// The analytical impedance the traces' width is chosen for (differential for a pair), or
    /// `None` if the width is fixed.
    #[getter]
    fn trace_z0_ohms(&self) -> Option<f64> {
        match self.inner.trace_width {
            TraceWidth::AutoTargetOhms(ohms) => Some(ohms),
            TraceWidth::FixedM(_) => None,
        }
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

    /// Centre of each ground via.
    fn stitching_rod_positions(&self) -> Vec<(f64, f64)> {
        self.inner.return_via_positions()
    }

    /// The textbook formula for the top trace or pair.
    fn feed_analytics(&self) -> PyResult<FeedAnalytics> {
        match self.inner.coupled_microstrip_analytics() {
            Some(pair) => pair.map(|a| FeedAnalytics::Pair(a.into())),
            None => self
                .inner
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

    /// The path from port 1 to port 2, with analytical velocities, for
    /// `em_lab.rf_math.tdr_profile`.
    fn tdr_path(&self) -> PyResult<Vec<PyTdrSection>> {
        let path = self.inner.tdr_path().map_err(value_err)?;
        Ok(path
            .into_iter()
            .map(|inner| PyTdrSection { inner })
            .collect())
    }

    /// The board, with lumped ports `port1` and `port2` (or `port1_p`, `port1_n`, ... for a pair).
    /// The traces run along x, and the bottom trace is at `z = 0`.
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
        let width = match self.inner.trace_width {
            TraceWidth::AutoTargetOhms(ohms) => ("trace_z0_ohms", float_repr(ohms)),
            TraceWidth::FixedM(width) => ("trace_width_m", float_repr(width)),
        };
        class_repr(
            "ViaConfig",
            &[
                ("stackup", self.stackup().__repr__()),
                ("via_pitch_m", float_repr(self.via_pitch_m())),
                ("trace_gap_m", float_repr(self.trace_gap_m())),
                ("barrel_radius_m", float_repr(self.inner.barrel_radius_m)),
                ("pad_diameter_m", float_repr(self.inner.pad_diameter_m)),
                ("antipad_radius_m", float_repr(self.inner.antipad_radius_m)),
                (
                    "stitching",
                    self.stitching()
                        .map_or_else(|| "None".to_owned(), |s| s.__repr__()),
                ),
                width,
                ("resolution_m", float_repr(self.inner.resolution_m)),
            ],
        )
    }
}

pulsed_simulation_class! {
    /// A `ViaConfig` on the GPU. Call `run`, or `step` it yourself, also through `simulation`,
    /// and read `results`.
    PyViaSimulation, "ViaSimulation", "em_lab.via_3d",
    config: PyViaConfig,
    results: PyViaResults,
    runs: ViaProbeSet,
    bake: ViaSimulation::from_meshed,
}

type Reals = Py<PyArray1<f64>>;

/// What the ports and the probes in the via's core measured. Voltages, currents and impedances are
/// differential for a pair. Fields that need the whole run are `None` until it is `complete`.
#[pyclass(name = "ViaResults", module = "em_lab.via_3d", frozen, get_all)]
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
    s11: Option<Py<PyArray1<Complex64>>>,
    s21: Option<Py<PyArray1<Complex64>>>,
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
        let reals = |x: Vec<f64>| -> Reals { x.into_pyarray(py).unbind() };
        let scaled = |x: &[f64], scale: f64| reals(x.iter().map(|v| v * scale).collect());
        let ports = results.port_voltages;
        let tdr = results
            .tdr
            .map(|tdr| Py::new(py, PyTdrProfile { inner: tdr.profile }));
        let z_ref_ohms = results.sparams.as_ref().map(|s| s.port_ohms);
        let (freqs_hz, s11, s21) = match results.sparams {
            Some(s) => (
                Some(scaled(&s.freqs_ghz, 1e9)),
                Some(s.s11.into_pyarray(py).unbind()),
                Some(s.s21.into_pyarray(py).unbind()),
            ),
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
            time_s: scaled(&ports.time_ps, 1e-12),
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
        format!("ViaResults({progress}{core})")
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStitchingCage>()?;
    m.add_class::<PyViaConfig>()?;
    m.add_class::<PyViaSimulation>()?;
    m.add_class::<PyViaResults>()?;
    m.add_function(wrap_pyfunction!(simulate, m)?)
}
