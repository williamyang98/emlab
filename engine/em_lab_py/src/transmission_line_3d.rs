//! `em_lab.transmission_line_3d`: PCB lines simulated in 3D FDTD, from a `LineConfig` to impedances.

use ec_fdtd_3d::{ContinuousScene, DiscreteScene, MeshReport};
use gpu_common::GpuStream;
use line_design::LineConfig;
use numpy::IntoPyArray;
use pyo3::{prelude::*, types::PyDict};
use transmission_line_3d::{
    Line3d, LineResultKind, ModeCurves, TransmissionLineProbeSet, TransmissionLineResults, TransmissionLineSimulation,
};

use crate::{
    arrays::{Reals, reals, scaled},
    design_run::pulsed_simulation_class,
    fdtd_3d::{PyContinuousScene, PyDiscreteScene, PyMeshReport, PyMesher},
    line_design::{PyLineConfig, PySettings3d},
    rf_math::{PyLineModes, PyTwoPortNetworkResult},
    transmission_line_2d::PyLineLoss,
    value_err,
};

fn line(config: &PyLineConfig) -> Line3d {
    Line3d(config.inner.clone())
}

/// The `settings_3d` of a line, with what a run uses for each value that they leave out.
#[pyfunction]
fn run_settings(config: &PyLineConfig) -> PySettings3d {
    let mut inner = config.inner.settings_3d;
    line(config).run_settings().fix_in(&mut inner);
    PySettings3d { inner }
}

/// The board, with line ports `port1` and `port2` (`port1_a`, `port1_b`, ... for a pair) and
/// the sources that launch the pulse. The line runs along x, and the top of the plane below
/// the signal is at `z = 0`.
#[pyfunction]
fn build(config: &PyLineConfig) -> PyResult<PyContinuousScene> {
    line(config).build().map(|inner| PyContinuousScene { inner }).map_err(value_err)
}

/// The mesher that `mesh` and `simulate` use.
#[pyfunction]
fn mesher(config: &PyLineConfig) -> PyResult<PyMesher> {
    line(config).mesher().map(|inner| PyMesher { inner }).map_err(value_err)
}

/// `build` and `mesher` in one.
#[pyfunction]
fn mesh(py: Python<'_>, config: &PyLineConfig) -> PyResult<(PyContinuousScene, PyDiscreteScene, PyMeshReport)> {
    let line = line(config);
    let (scene, discrete, report) = py.detach(|| line.mesh()).map_err(value_err)?;
    Ok((PyContinuousScene { inner: scene }, PyDiscreteScene::from_inner(py, discrete), PyMeshReport { inner: report }))
}

/// For [`pulsed_simulation_class`], whose other designs can build themselves.
impl PyLineConfig {
    fn build(&self) -> PyResult<PyContinuousScene> {
        build(self)
    }

    fn mesher(&self) -> PyResult<PyMesher> {
        mesher(self)
    }
}

impl From<Line3d> for PyLineConfig {
    fn from(line: Line3d) -> Self {
        line.0.into()
    }
}

fn bake(
    stream: GpuStream,
    config: LineConfig,
    scene: &ContinuousScene,
    discrete: DiscreteScene,
    report: &MeshReport,
) -> Result<TransmissionLineSimulation, String> {
    TransmissionLineSimulation::from_meshed(stream, Line3d(config), scene, discrete, report)
}

pulsed_simulation_class! {
    /// A `LineConfig` on the GPU. Call `run`, or `step` it yourself, also through
    /// `simulation`, and read `results`.
    PyTransmissionLineSimulation, "TransmissionLineSimulation", "em_lab.transmission_line_3d",
    config: PyLineConfig,
    results: PyTransmissionLineResults,
    runs: TransmissionLineProbeSet,
    bake: bake,
}

/// Line parameters measured between two planes. The impedances and permittivities are medians over
/// the pulse's band. Those that do not apply to the line or its excitation, and those that no
/// sample has arrived for yet, are `None`.
///
/// The dielectrics have the loss of their layers, and the copper that of its
/// `copper_roughness_m`. The impedances and permittivities are those without loss. The waveforms and networks are those with it.
///
/// Field names match `em_lab.electrostatic_2d.TemParameters`.
#[pyclass(
    name = "TransmissionLineResults",
    module = "em_lab.transmission_line_3d",
    frozen
)]
pub struct PyTransmissionLineResults {
    curves: ModeCurves,
    /// The frequencies that the impedances and permittivities are of (Hz).
    #[pyo3(get)]
    band_hz: (f64, f64),
    /// Whether the run is over and every sample has been read back.
    #[pyo3(get)]
    complete: bool,
    #[pyo3(get)]
    steps_completed: usize,
    #[pyo3(get)]
    total_steps: usize,
    #[pyo3(get)]
    dt_s: f64,
    /// Time of each sample of `waveforms`.
    #[pyo3(get)]
    time_s: Reals,
    /// Voltages (and, for a single trace, currents) at the ports: `v1`, `i1`, `v2`, `i2`, or
    /// `v1_a`, `v1_b`, `v2_a`, `v2_b`.
    #[pyo3(get)]
    waveforms: Py<PyDict>,
    /// Line and S-parameters of a single trace against frequency.
    #[pyo3(get)]
    network: Option<Py<PyTwoPortNetworkResult>>,
    /// Those of a pair's even mode: both traces driven alike.
    #[pyo3(get)]
    even_network: Option<Py<PyTwoPortNetworkResult>>,
    /// Those of a pair's odd mode: the traces driven against each other.
    #[pyo3(get)]
    odd_network: Option<Py<PyTwoPortNetworkResult>>,
    /// Each measured mode with its delay, inductance and capacitance per length.
    #[pyo3(get)]
    modes: Py<PyLineModes>,
    #[pyo3(get)]
    z0_ohms: Option<f64>,
    #[pyo3(get)]
    eps_eff: Option<f64>,
    #[pyo3(get)]
    z0_even_ohms: Option<f64>,
    #[pyo3(get)]
    z0_odd_ohms: Option<f64>,
    #[pyo3(get)]
    z_diff_ohms: Option<f64>,
    #[pyo3(get)]
    z_common_ohms: Option<f64>,
    #[pyo3(get)]
    eps_eff_even: Option<f64>,
    #[pyo3(get)]
    eps_eff_odd: Option<f64>,
    #[pyo3(get)]
    coupling_k: Option<f64>,
    /// Loss tangent of the dielectrics and the air as a whole, like `TemResults2d.loss_tangent`:
    /// the median over the pulse's band.
    #[pyo3(get)]
    loss_tangent: Option<f64>,
    /// Squares of copper that follow each other in a metre, like `TemResults2d.squares_per_m`:
    /// the median over the pulse's band.
    #[pyo3(get)]
    squares_per_m: Option<f64>,
    /// What the line takes of the only mode or the differential one, over the pulse's band.
    #[pyo3(get)]
    loss: Option<Py<PyLineLoss>>,
}

impl PyTransmissionLineResults {
    fn new(py: Python<'_>, results: TransmissionLineResults) -> PyResult<Self> {
        let network = |inner: Option<_>| {
            inner
                .map(|inner| Py::new(py, PyTwoPortNetworkResult { inner }))
                .transpose()
        };
        let points = results.loss_tangent_curve.iter().map(|point| point[0] * 1e9);
        let lost = points.filter_map(|hz| Some((hz, results.signal_loss_at(hz)?.db_per_m(hz))));
        let (freqs_hz, lost): (Vec<f64>, Vec<_>) = lost.unzip();
        let loss = (!lost.is_empty()).then(|| Py::new(py, PyLineLoss::new(py, freqs_hz, &lost))).transpose()?;
        let waveforms = PyDict::new(py);
        let add =
            |name: &str, samples: Vec<f64>| waveforms.set_item(name, samples.into_pyarray(py));
        let common = Self {
            curves: results.mode_curves(),
            band_hz: results.band_hz,
            complete: results.complete,
            steps_completed: results.steps_completed,
            total_steps: results.total_steps,
            dt_s: results.dt_s,
            time_s: reals(py, Vec::new()),
            waveforms: waveforms.clone().unbind(),
            network: None,
            even_network: None,
            odd_network: None,
            modes: Py::new(py, PyLineModes { inner: results.modes() })?,
            z0_ohms: None,
            eps_eff: None,
            z0_even_ohms: None,
            z0_odd_ohms: None,
            z_diff_ohms: None,
            z_common_ohms: None,
            eps_eff_even: None,
            eps_eff_odd: None,
            coupling_k: None,
            loss_tangent: results.median_loss_tangent,
            squares_per_m: results.median_squares_per_m,
            loss,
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
                    time_s: scaled(py, &line.time_ns, 1e-9),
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
                    time_s: scaled(py, &pair.time_ns, 1e-9),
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
    /// `modes` over other frequencies, without what is outside of `band_hz`.
    fn modes_between(&self, from_hz: f64, to_hz: f64) -> PyResult<PyLineModes> {
        self.curves.between(from_hz, to_hz).map(|inner| PyLineModes { inner }).map_err(value_err)
    }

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
    m.add_class::<PyTransmissionLineSimulation>()?;
    m.add_class::<PyTransmissionLineResults>()?;
    m.add_function(wrap_pyfunction!(run_settings, m)?)?;
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(mesher, m)?)?;
    m.add_function(wrap_pyfunction!(mesh, m)?)?;
    m.add_function(wrap_pyfunction!(simulate, m)?)
}
