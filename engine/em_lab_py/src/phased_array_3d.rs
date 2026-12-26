//! `em_lab.phased_array_3d`: planar microstrip patch arrays simulated in 3D FDTD, from a config to
//! radiation patterns. The beam can be steered while the simulation runs.

use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArrayLike1};
use phased_array_3d::{
    DEFAULT_RAMP_CYCLES, DEFAULT_TOTAL_CYCLES, PhasedArrayConfig, PhasedArrayProbeSet,
    PhasedArrayResults, PhasedArraySimulation, analytical_cut_dbi,
};
use pyo3::{prelude::*, types::PyDict};
use rf_math::ArrayTaper;

use crate::{
    arrays::{Reals, reals},
    design_run::{DesignRun, mesh_scene, runtime_err},
    fdtd_3d::{
        PyContinuousScene, PyDiscreteScene, PyFarFieldResult, PyMeshReport, PyMesher,
        PyNtffProbeHandle, PySimulation, PySourceHandle,
    },
    fields::{class_repr, float_repr, set_fields},
    gpu::{PyGpuContext, PyGpuStream},
    rf_math::parse_taper,
    value_err,
};

/// A grid of probe-fed patches over a ground plane, radiating towards +z, with the phases that
/// steer its beam. Immutable, and always valid: an impossible geometry raises `ValueError` when it
/// is made.
#[pyclass(
    name = "PhasedArrayConfig",
    module = "em_lab.phased_array_3d",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyPhasedArrayConfig {
    inner: PhasedArrayConfig,
}

impl From<PhasedArrayConfig> for PyPhasedArrayConfig {
    fn from(inner: PhasedArrayConfig) -> Self {
        Self { inner }
    }
}

fn changed(
    mut config: PhasedArrayConfig,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyPhasedArrayConfig> {
    let c = &mut config;
    set_fields(function, fields, |name, value| {
        match name {
            "label" => c.label = value.extract()?,
            "freq_hz" => c.freq_hz = value.extract()?,
            "resolution_m" => c.resolution_m = value.extract()?,
            "epsilon_r" => c.epsilon_r = value.extract()?,
            "substrate_height_m" => c.substrate_height_m = value.extract()?,
            "patch_length_m" => c.patch_length_m = value.extract()?,
            "patch_width_m" => c.patch_width_m = value.extract()?,
            "feed_inset_m" => c.feed_inset_m = value.extract()?,
            "nx_elements" => c.nx_elements = value.extract()?,
            "ny_elements" => c.ny_elements = value.extract()?,
            "spacing_wavelengths" => c.spacing_wavelengths = value.extract()?,
            "taper" => c.taper = parse_taper(value.extract()?)?,
            "steer_theta_deg" => c.steer_theta_deg = value.extract()?,
            "steer_phi_deg" => c.steer_phi_deg = value.extract()?,
            "gnd_margin_m" => c.gnd_margin_m = value.extract()?,
            "air_side_m" => c.air_side_m = value.extract()?,
            "air_below_m" => c.air_below_m = value.extract()?,
            "air_above_m" => c.air_above_m = value.extract()?,
            "pml_cells" => c.pml_cells = value.extract()?,
            "ntff_pml_margin" => c.ntff_pml_margin = value.extract()?,
            "ntff_decay_cycles" => c.ntff_decay_cycles = value.extract()?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    config.validate().map_err(value_err)?;
    Ok(config.into())
}

#[pymethods]
impl PyPhasedArrayConfig {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let config = PhasedArrayConfig {
            label: "Phased array".to_owned(),
            ..PhasedArrayConfig::default()
        };
        changed(config, "PhasedArrayConfig", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed(self.inner.clone(), "replace", changes)
    }

    #[staticmethod]
    fn broadside_4x4() -> Self {
        PhasedArrayConfig::broadside_4x4().into()
    }

    #[staticmethod]
    fn steered_30_45_4x4() -> Self {
        PhasedArrayConfig::steered_30_45_4x4().into()
    }

    #[staticmethod]
    fn linear_broadside_4x1() -> Self {
        PhasedArrayConfig::linear_broadside_4x1().into()
    }

    #[staticmethod]
    fn linear_steered_30_4x1() -> Self {
        PhasedArrayConfig::linear_steered_30_4x1().into()
    }

    #[staticmethod]
    fn linear_binomial_4x1() -> Self {
        PhasedArrayConfig::linear_binomial_4x1().into()
    }

    /// Elements one wavelength apart, which have a second main lobe.
    #[staticmethod]
    fn linear_grating_lobe_3x1() -> Self {
        PhasedArrayConfig::linear_grating_lobe_3x1().into()
    }

    /// Every preset above.
    #[staticmethod]
    fn presets() -> Vec<Self> {
        vec![
            Self::broadside_4x4(),
            Self::steered_30_45_4x4(),
            Self::linear_broadside_4x1(),
            Self::linear_steered_30_4x1(),
            Self::linear_binomial_4x1(),
            Self::linear_grating_lobe_3x1(),
        ]
    }

    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn freq_hz(&self) -> f64 {
        self.inner.freq_hz
    }

    /// Cell width in the substrate.
    #[getter]
    fn resolution_m(&self) -> f64 {
        self.inner.resolution_m
    }

    /// Permittivity of the substrate.
    #[getter]
    fn epsilon_r(&self) -> f64 {
        self.inner.epsilon_r
    }

    #[getter]
    fn substrate_height_m(&self) -> f64 {
        self.inner.substrate_height_m
    }

    /// Size of each patch along x, the direction of its currents.
    #[getter]
    fn patch_length_m(&self) -> f64 {
        self.inner.patch_length_m
    }

    /// Size of each patch along y.
    #[getter]
    fn patch_width_m(&self) -> f64 {
        self.inner.patch_width_m
    }

    /// Distance from each patch's -x edge to its feed.
    #[getter]
    fn feed_inset_m(&self) -> f64 {
        self.inner.feed_inset_m
    }

    #[getter]
    fn nx_elements(&self) -> usize {
        self.inner.nx_elements
    }

    #[getter]
    fn ny_elements(&self) -> usize {
        self.inner.ny_elements
    }

    /// Distance between elements in free-space wavelengths.
    #[getter]
    fn spacing_wavelengths(&self) -> f64 {
        self.inner.spacing_wavelengths
    }

    /// Distance between elements as built: at least a patch and two cells.
    #[getter]
    fn spacing_m(&self) -> f64 {
        self.inner.spacing_m()
    }

    /// How the feeds' amplitudes fall off towards the edges: `'uniform'` or `'binomial'`.
    #[getter]
    fn taper(&self) -> &'static str {
        match self.inner.taper {
            ArrayTaper::Uniform => "uniform",
            ArrayTaper::Binomial => "binomial",
        }
    }

    /// Angle of the beam from +z.
    #[getter]
    fn steer_theta_deg(&self) -> f64 {
        self.inner.steer_theta_deg
    }

    /// Direction the beam leans in, from +x towards +y.
    #[getter]
    fn steer_phi_deg(&self) -> f64 {
        self.inner.steer_phi_deg
    }

    /// Ground and substrate beyond the outer patches.
    #[getter]
    fn gnd_margin_m(&self) -> f64 {
        self.inner.gnd_margin_m
    }

    #[getter]
    fn air_side_m(&self) -> f64 {
        self.inner.air_side_m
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
    fn pml_cells(&self) -> usize {
        self.inner.pml_cells
    }

    /// Cells between the PML and the box whose surface fields give the far field.
    #[getter]
    fn ntff_pml_margin(&self) -> usize {
        self.inner.ntff_pml_margin
    }

    /// Cycles after which the far field has mostly forgotten the fields before them, or `None` if
    /// it weighs the whole run alike.
    #[getter]
    fn ntff_decay_cycles(&self) -> Option<f64> {
        self.inner.ntff_decay_cycles
    }

    /// The analytical pattern (array factor times element factor) in dBi for pairs of angles, with
    /// its peak over them at `peak_dbi`.
    #[pyo3(signature = (theta_rad, phi_rad, peak_dbi = 0.0))]
    fn analytical_pattern_dbi<'py>(
        &self,
        py: Python<'py>,
        theta_rad: PyArrayLike1<'py, f64, AllowTypeChange>,
        phi_rad: PyArrayLike1<'py, f64, AllowTypeChange>,
        peak_dbi: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (theta, phi) = (theta_rad.as_array().to_vec(), phi_rad.as_array().to_vec());
        if theta.len() != phi.len() {
            return Err(value_err("theta_rad and phi_rad must have the same length"));
        }
        Ok(analytical_cut_dbi(&self.inner, &theta, &phi, peak_dbi).into_pyarray(py))
    }

    /// The board, with a source `patch_{x}_{y}` per element and the far-field box
    /// `planar_array_ntff`. The ground plane is at `z = 0`.
    fn build(&self) -> PyResult<PyContinuousScene> {
        self.inner
            .build()
            .map(|inner| PyContinuousScene { inner })
            .map_err(value_err)
    }

    /// The mesher that `mesh` and `simulate` use.
    fn mesher(&self) -> PyMesher {
        PyMesher {
            inner: self.inner.mesher(),
        }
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
        let c = &self.inner;
        class_repr(
            "PhasedArrayConfig",
            &[
                ("label", format!("{:?}", c.label)),
                ("freq_hz", float_repr(c.freq_hz)),
                ("nx_elements", c.nx_elements.to_string()),
                ("ny_elements", c.ny_elements.to_string()),
                ("spacing_wavelengths", float_repr(c.spacing_wavelengths)),
                ("taper", format!("'{}'", self.taper())),
                ("steer_theta_deg", float_repr(c.steer_theta_deg)),
                ("steer_phi_deg", float_repr(c.steer_phi_deg)),
            ],
        )
    }
}

/// A `PhasedArrayConfig` on the GPU, driven by a continuous sine at `freq_hz`. Call `run`, or
/// `step` it yourself, `steer` the beam, and `evaluate` the pattern.
#[pyclass(name = "PhasedArraySimulation", module = "em_lab.phased_array_3d")]
pub struct PyPhasedArraySimulation {
    design: DesignRun<PhasedArrayProbeSet>,
}

#[pymethods]
impl PyPhasedArraySimulation {
    /// Meshes the array and bakes it onto `stream`. `scene` is meshed instead of `config.build()`,
    /// with `mesher` instead of `config.mesher()`. Releases the GIL.
    #[new]
    #[pyo3(signature = (stream, config, *, scene = None, mesher = None))]
    fn new(
        py: Python<'_>,
        stream: &PyGpuStream,
        config: &PyPhasedArrayConfig,
        scene: Option<PyContinuousScene>,
        mesher: Option<PyMesher>,
    ) -> PyResult<Self> {
        let scene = scene.map_or_else(|| config.build(), Ok)?;
        let meshed = mesh_scene(py, scene, mesher.unwrap_or_else(|| config.mesher()))?;
        let (stream, config) = (stream.inner.clone(), config.inner.clone());
        let simulation = py
            .detach(|| {
                let (scene, discrete, report) = &meshed;
                PhasedArraySimulation::from_meshed(stream, config, scene, discrete.clone(), report)
            })
            .map_err(runtime_err)?;
        Ok(Self {
            design: DesignRun::new(py, simulation.into_parts(), meshed)?,
        })
    }

    /// The config, with the current steering and taper.
    #[getter]
    fn config(&self) -> PyPhasedArrayConfig {
        self.design.run.config.clone().into()
    }

    #[getter]
    fn scene(&self, py: Python<'_>) -> Py<PyContinuousScene> {
        self.design.scene.clone_ref(py)
    }

    /// The meshed scene. Changing it does not change the simulation.
    #[getter]
    fn discrete(&self, py: Python<'_>) -> Py<PyDiscreteScene> {
        self.design.discrete.clone_ref(py)
    }

    #[getter]
    fn mesh(&self, py: Python<'_>) -> Py<PyMeshReport> {
        self.design.mesh.clone_ref(py)
    }

    /// The simulation that `step` and `run` advance.
    #[getter]
    fn simulation(&self, py: Python<'_>) -> Py<PySimulation> {
        self.design.simulation.clone_ref(py)
    }

    /// The source of each element, with x varying fastest.
    #[getter]
    fn sources(&self) -> Vec<PySourceHandle> {
        let sources = self.design.run.source_handles.iter();
        sources.map(|&inner| PySourceHandle { inner }).collect()
    }

    /// The far-field box, for other cuts with `Simulation.eval_ntff_far_field` and its variants.
    #[getter]
    fn far_field(&self) -> PyNtffProbeHandle {
        PyNtffProbeHandle {
            inner: self.design.run.ntff_probe.clone(),
        }
    }

    /// Changes the beam's direction or the taper from the next step on. Arguments left out stay
    /// as they are. The far field still holds the fields of the old beam: `reset` the run, or set
    /// `ntff_decay_cycles` and run a few times that many cycles.
    #[pyo3(signature = (theta_deg = None, phi_deg = None, taper = None))]
    fn steer(
        &mut self,
        theta_deg: Option<f64>,
        phi_deg: Option<f64>,
        taper: Option<&str>,
    ) -> PyResult<()> {
        let mut config = self.design.run.config.clone();
        config.steer_theta_deg = theta_deg.unwrap_or(config.steer_theta_deg);
        config.steer_phi_deg = phi_deg.unwrap_or(config.steer_phi_deg);
        if let Some(taper) = taper {
            config.taper = parse_taper(taper)?;
        }
        config.validate().map_err(value_err)?;
        self.design.run.config = config;
        Ok(())
    }

    /// Steps in `cycles` periods of the sine, rounded up.
    fn steps_in(&self, cycles: f64) -> usize {
        self.design.run.total_steps(cycles)
    }

    /// Queues `steps` steps, with the sine ramping up over the run's first `ramp_cycles`. Releases
    /// the GIL.
    #[pyo3(signature = (steps, ramp_cycles = DEFAULT_RAMP_CYCLES))]
    fn step(&self, py: Python<'_>, steps: usize, ramp_cycles: f64) -> PyResult<()> {
        self.design
            .with_sim(py, |run, sim| run.step(sim, steps, ramp_cycles))
    }

    /// Clears the fields and the far field, ready for step 0.
    fn reset(&self, py: Python<'_>) -> PyResult<()> {
        self.design.with_sim(py, |_, sim| {
            sim.reset_fields();
            sim.flush();
            Ok::<_, String>(())
        })
    }

    /// The pattern from the fields so far. Waits for the GPU, and releases the GIL.
    fn evaluate(&self, py: Python<'_>) -> PyResult<PyPhasedArrayResults> {
        let results = self
            .design
            .with_sim(py, |run, sim| pollster::block_on(run.evaluate(sim)))?;
        PyPhasedArrayResults::new(py, results)
    }

    /// Runs until `total_cycles` after the start, and returns the pattern. Releases the GIL.
    #[pyo3(signature = (total_cycles = DEFAULT_TOTAL_CYCLES, ramp_cycles = DEFAULT_RAMP_CYCLES))]
    fn run(
        &self,
        py: Python<'_>,
        total_cycles: f64,
        ramp_cycles: f64,
    ) -> PyResult<PyPhasedArrayResults> {
        self.design
            .step_until(py, self.steps_in(total_cycles), |run, sim, steps| {
                run.step(sim, steps, ramp_cycles)
            })?;
        self.evaluate(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let c = &self.design.run.config;
        Ok(format!(
            "PhasedArraySimulation({}x{}, theta={} deg, phi={} deg, step {})",
            c.nx_elements,
            c.ny_elements,
            c.steer_theta_deg,
            c.steer_phi_deg,
            self.design.current_step(py)?
        ))
    }
}

/// Directivity of an array: two cuts through its beam next to the analytical pattern, and the
/// whole sphere.
#[pyclass(
    name = "PhasedArrayResults",
    module = "em_lab.phased_array_3d",
    frozen,
    get_all
)]
pub struct PyPhasedArrayResults {
    /// Cut from the horizon behind the steering direction (-90) over +z (0) to the one it leans
    /// towards (90).
    elevation_deg: Reals,
    elevation_dbi: Reals,
    /// The analytical pattern, with its peak at the measured one.
    elevation_ref_dbi: Reals,
    /// Round +z at the beam's angle from it (25 degrees if the beam is steered by less than 8).
    azimuth_deg: Reals,
    azimuth_dbi: Reals,
    azimuth_ref_dbi: Reals,
    /// Peak of the elevation cut.
    theta_peak_deg: f64,
    /// Peak of the azimuth cut.
    phi_peak_deg: f64,
    /// Largest directivity towards +z.
    d_max_dbi: f64,
    front_to_back_db: f64,
    /// Correlation of the elevation cut with the analytical one.
    elevation_corr: f64,
    /// RMS difference between the two, up to 75 degrees from +z. Levels more than 20 dB below the
    /// peak count as equal, as a real ground plane never has the perfect nulls of the formula.
    elevation_rms_error_db: f64,
    /// The raw evaluations behind the fields above. The sphere's samples are in rows of
    /// `sphere_shape[1]` azimuths.
    elevation_cut: Py<PyFarFieldResult>,
    azimuth_cut: Py<PyFarFieldResult>,
    sphere: Py<PyFarFieldResult>,
    sphere_shape: (usize, usize),
}

impl PyPhasedArrayResults {
    fn new(py: Python<'_>, r: PhasedArrayResults) -> PyResult<Self> {
        let reals = |x| reals(py, x);
        let far_field = |inner| Py::new(py, PyFarFieldResult { inner });
        Ok(Self {
            elevation_deg: reals(r.elevation_deg),
            elevation_dbi: reals(r.elevation_dbi),
            elevation_ref_dbi: reals(r.elevation_ref_dbi),
            azimuth_deg: reals(r.azimuth_deg),
            azimuth_dbi: reals(r.azimuth_dbi),
            azimuth_ref_dbi: reals(r.azimuth_ref_dbi),
            theta_peak_deg: r.theta_peak_deg,
            phi_peak_deg: r.phi_peak_deg,
            d_max_dbi: r.d_max_dbi,
            front_to_back_db: r.front_to_back_db,
            elevation_corr: r.elevation_corr,
            elevation_rms_error_db: r.elevation_rms_error_db,
            elevation_cut: far_field(r.elev_cut)?,
            azimuth_cut: far_field(r.azim_cut)?,
            sphere: far_field(r.sphere)?,
            sphere_shape: (r.sphere_n_theta, r.sphere_n_phi),
        })
    }
}

#[pymethods]
impl PyPhasedArrayResults {
    fn __repr__(&self) -> String {
        format!(
            "PhasedArrayResults({:.1} dBi at theta={:.0} deg, phi={:.0} deg)",
            self.d_max_dbi, self.theta_peak_deg, self.phi_peak_deg
        )
    }
}

/// Meshes, bakes and runs an array for the default number of cycles. `scene` and `mesher`
/// replace those of `config`. Releases the GIL.
#[pyfunction]
#[pyo3(signature = (context, config, *, scene = None, mesher = None))]
fn simulate(
    py: Python<'_>,
    context: &PyGpuContext,
    config: &PyPhasedArrayConfig,
    scene: Option<PyContinuousScene>,
    mesher: Option<PyMesher>,
) -> PyResult<PyPhasedArrayResults> {
    let stream = PyGpuStream::new(context.inner.stream(Some("phased_array_3d")));
    let simulation = PyPhasedArraySimulation::new(py, &stream, config, scene, mesher)?;
    simulation.run(py, DEFAULT_TOTAL_CYCLES, DEFAULT_RAMP_CYCLES)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPhasedArrayConfig>()?;
    m.add_class::<PyPhasedArraySimulation>()?;
    m.add_class::<PyPhasedArrayResults>()?;
    m.add_function(wrap_pyfunction!(simulate, m)?)?;
    m.add("DEFAULT_RAMP_CYCLES", DEFAULT_RAMP_CYCLES)?;
    m.add("DEFAULT_TOTAL_CYCLES", DEFAULT_TOTAL_CYCLES)
}
