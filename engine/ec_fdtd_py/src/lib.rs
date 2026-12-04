mod driver;
mod offscreen;
mod parse;
mod streamer;
mod window;

use std::sync::OnceLock;

use ec_fdtd_3d::{
    grid::{
        AIR_EPSILON_R, COPPER_SIGMA, DEFAULT_COURANT_NUMBER, FR4_EPSILON_R, FieldView, VACUUM_MU_R,
    },
    lumped::{LumpedElement, PecSheet},
    probes::{MicrostripPortSpec, PortProbe, ProbeSpec},
    runner::{CurrentSource, GpuCurrentSource, Setup},
    simulation::{
        DecayStepOutcome, DecayStopConfig, DecayStopResult, DecayStopTracker, Simulation,
        StopCondition,
    },
};
use gpu_common::{GpuContext, GpuEvent, GpuReadback, GpuStream, primitives::HasAxis3D};
use ndarray::s;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use visualise_running::LaunchOptions;

use crate::{
    driver::PyCallbackDriver,
    offscreen::{PyImageReadback, PyOffscreenRenderer, PySliceCamera, PyVolumeCamera},
    parse::{
        extract_array1_f32, extract_array2_f32, extract_array3_f32, extract_matrix_f32,
        parse_axis, parse_field_component, parse_pml_config, parse_reduction, parse_vec3_f32,
        parse_vec3_u32, parse_vec3_usize, parse_viewer_kind,
    },
    streamer::{
        PyArrayReadback, PyFieldStreamer, PyStreamFrame, PyStreamFrameReadback, parse_stride_2d,
        parse_stride_3d,
    },
    window::{PyProbeReadback, PyWindow},
};

type PyPortViPair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
type PyGridLinesTriple<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
);

static DEFAULT_CONTEXT: OnceLock<Result<GpuContext, String>> = OnceLock::new();

/// Invokes a one-shot Python completion callback safely from any thread (including the native
/// `gpu_common` background `PollDriver` thread), releasing the `Py<PyAny>` handle while attached.
pub(crate) fn invoke_py_callback(callback: Py<PyAny>) {
    Python::attach(|py| {
        let _ = callback.call0(py);
        drop(callback);
    });
}

/// Delegates `__await__` on a Rust readback/event handle to the matching event-driven helper in
/// `ec_fdtd.async_helpers`.
pub(crate) fn await_via_helper<'py>(
    py: Python<'py>,
    slf: &Bound<'py, PyAny>,
    helper_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let helpers = py.import("ec_fdtd.async_helpers")?;
    let coro = helpers.getattr(helper_name)?.call1((slf,))?;
    coro.call_method0("__await__")
}

/// Non-blocking GPU timeline completion event returned by `Simulation.record_event()`.
///
/// Mirrors CUDA events: supports non-blocking `is_ready`, GIL-releasing `wait()`, event-driven
/// `on_ready(callback)`, and direct `await event` in Python `asyncio`.
#[pyclass(name = "GpuEvent")]
#[derive(Clone)]
pub struct PyGpuEvent {
    inner: GpuEvent,
}

impl PyGpuEvent {
    pub(crate) fn new(inner: GpuEvent) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyGpuEvent {
    #[getter]
    fn is_ready(&self) -> bool {
        self.inner.is_ready().unwrap_or(false)
    }

    /// Registers a one-shot callback invoked when all GPU work before this event finishes (or
    /// immediately if already complete).
    fn on_ready(&self, callback: Py<PyAny>) {
        self.inner.on_ready(move || invoke_py_callback(callback));
    }

    fn __await__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        await_via_helper(slf.py(), slf.as_any(), "_await_event")
    }

    /// Releases the GIL and waits until the GPU completes all work up to this event.
    fn wait(&self, py: Python<'_>) -> PyResult<()> {
        let ev = self.inner.clone();
        py.detach(move || ev.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

/// Cheap, cloneable, detached zero-copy handle to a simulation's GPU field and material buffers
/// plus 1D physical axis metadata.
///
/// Pass a `FieldView` (obtained via `sim.field_view()`) to `OffscreenRenderer` or `FieldStreamer`
/// to render or stream directly from VRAM without borrowing `Simulation`.
#[pyclass(name = "FieldView")]
#[derive(Clone)]
pub struct PyFieldView {
    pub(crate) inner: FieldView,
}

#[pymethods]
impl PyFieldView {
    #[getter]
    fn size(&self) -> (usize, usize, usize) {
        let s = self.inner.grid_size;
        (s.x, s.y, s.z)
    }

    #[getter]
    fn dt(&self) -> f32 {
        self.inner.dt
    }

    #[getter]
    fn physical_min(&self) -> (f32, f32) {
        (self.inner.physical_min.x, self.inner.physical_min.y)
    }

    #[getter]
    fn physical_extent(&self) -> (f32, f32) {
        (self.inner.physical_extent.x, self.inner.physical_extent.y)
    }

    /// Returns the `(nz, ny, nx)` tensor shape of one field component (`'vx'`, `'vy'`, `'vz'`,
    /// `'ix'`, `'iy'`, `'iz'`).
    fn field_shape(&self, field: &str) -> PyResult<(usize, usize, usize)> {
        let comp = parse_field_component(field)?;
        let [nz, ny, nx] = self.inner.field_shape(comp);
        Ok((nz, ny, nx))
    }

    fn __repr__(&self) -> String {
        let s = self.inner.grid_size;
        format!(
            "FieldView(size=({}, {}, {}), dt={:.4e})",
            s.x, s.y, s.z, self.inner.dt
        )
    }
}

/// Explicit ordered GPU command stream (CUDA stream equivalent).
///
/// Encode multiple simulation steps, source updates, probe recordings, readbacks, renders, and
/// `FieldStreamer` captures onto a single `GpuStream` and commit them in one GPU submission via
/// `submit()` / `submit_with_event()` (or automatically when exiting a `with sim.stream() as s:`
/// block).
#[pyclass(unsendable, name = "GpuStream")]
pub struct PyGpuStream {
    inner: Option<GpuStream>,
}

impl PyGpuStream {
    pub(crate) fn new(stream: GpuStream) -> Self {
        Self {
            inner: Some(stream),
        }
    }

    pub(crate) fn stream_mut(&mut self) -> PyResult<&mut GpuStream> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("GpuStream has already been submitted"))
    }
}

#[pymethods]
impl PyGpuStream {
    #[getter]
    fn is_submitted(&self) -> bool {
        self.inner.is_none()
    }

    /// Records a non-blocking `GpuEvent` at the current point in this stream.
    fn record_event(&mut self) -> PyResult<PyGpuEvent> {
        Ok(PyGpuEvent::new(self.stream_mut()?.record_event()))
    }

    /// Submits all encoded commands on this stream to the GPU queue.
    fn submit(&mut self) -> PyResult<()> {
        let stream = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("GpuStream has already been submitted"))?;
        stream.submit();
        Ok(())
    }

    /// Submits all encoded commands on this stream and returns a `GpuEvent` tracking completion.
    fn submit_with_event(&mut self) -> PyResult<PyGpuEvent> {
        let stream = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("GpuStream has already been submitted"))?;
        Ok(PyGpuEvent::new(stream.submit_with_event()))
    }

    fn __enter__<'py>(slf: Bound<'py, Self>) -> Bound<'py, Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) {
        if let Some(stream) = self.inner.take() {
            stream.submit();
        }
    }
}

/// Non-blocking `(electric_energy, magnetic_energy)` readback handle.
#[pyclass(name = "EnergyReadback")]
pub struct PyEnergyReadback {
    pending: Option<GpuReadback<(f32, f32)>>,
}

impl PyEnergyReadback {
    pub(crate) fn new(pending: GpuReadback<(f32, f32)>) -> Self {
        Self {
            pending: Some(pending),
        }
    }
}

#[pymethods]
impl PyEnergyReadback {
    #[getter]
    fn is_consumed(&self) -> bool {
        self.pending
            .as_ref()
            .is_none_or(GpuReadback::is_consumed)
    }

    fn try_take(&mut self) -> PyResult<Option<(f32, f32)>> {
        let Some(pending) = self.pending.as_mut() else {
            return Ok(None);
        };
        let Some(pair) = pending
            .try_take()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        else {
            return Ok(None);
        };
        self.pending = None;
        Ok(Some(pair))
    }

    fn on_ready(&self, callback: Py<PyAny>) {
        match self.pending.as_ref() {
            Some(pending) => {
                pending.on_ready(move || invoke_py_callback(callback));
            }
            None => invoke_py_callback(callback),
        }
    }

    fn __await__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        await_via_helper(slf.py(), slf.as_any(), "_await_readback")
    }

    fn wait(&mut self, py: Python<'_>) -> PyResult<(f32, f32)> {
        let pending = self.pending.take().ok_or_else(|| {
            PyRuntimeError::new_err("EnergyReadback has already been consumed")
        })?;
        py.detach(move || pending.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

fn default_gpu_context() -> PyResult<GpuContext> {
    let res = DEFAULT_CONTEXT.get_or_init(|| {
        pollster::block_on(GpuContext::new_default()).map_err(|e| e.to_string())
    });
    res.clone().map_err(PyRuntimeError::new_err)
}

/// Shared WebGPU device/queue context that can be reused across multiple `Simulation` objects,
/// `OffscreenRenderer`, `FieldStreamer`, and the live native visualiser.
#[pyclass(name = "GpuContext")]
#[derive(Clone)]
pub struct PyGpuContext {
    inner: GpuContext,
}

#[pymethods]
impl PyGpuContext {
    #[new]
    #[pyo3(signature = (strict_webgpu_limits = false))]
    fn new(py: Python<'_>, strict_webgpu_limits: bool) -> PyResult<Self> {
        let limits = if strict_webgpu_limits {
            Some(wgpu::Limits::default())
        } else {
            None
        };
        let ctx = py
            .detach(|| pollster::block_on(GpuContext::new(limits, Some("ec_fdtd_py_device"))))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner: ctx })
    }

    #[getter]
    fn max_storage_buffers_per_shader_stage(&self) -> u32 {
        self.inner
            .device
            .limits()
            .max_storage_buffers_per_shader_stage
    }

    /// Opens a new explicit ordered `GpuStream` on this context.
    #[pyo3(signature = (label = None))]
    fn stream(&self, label: Option<&str>) -> PyGpuStream {
        PyGpuStream::new(self.inner.stream(label))
    }
}

fn resolve_context(context: Option<&PyGpuContext>) -> PyResult<GpuContext> {
    match context {
        Some(ctx) => Ok(ctx.inner.clone()),
        None => default_gpu_context(),
    }
}

/// Non-blocking state machine for energy-decay auto-stop loops (`Simulation.enqueue_decay_step`).
#[pyclass(name = "DecayStopTracker")]
pub struct PyDecayStopTracker {
    inner: DecayStopTracker,
}

#[pymethods]
impl PyDecayStopTracker {
    #[new]
    #[pyo3(signature = (
        decay_db = -50.0,
        min_steps = 64,
        max_steps = 10_000,
        check_every = 64,
        batch_size = 64,
        record_stride = None,
        waveform_steps = None,
    ))]
    fn new(
        decay_db: f32,
        min_steps: usize,
        max_steps: usize,
        check_every: usize,
        batch_size: usize,
        record_stride: Option<usize>,
        waveform_steps: Option<usize>,
    ) -> PyResult<Self> {
        let cfg = DecayStopConfig {
            decay_db,
            min_steps,
            max_steps,
            check_every,
            batch_size,
            record_stride,
        };
        let inner = DecayStopTracker::new(cfg, waveform_steps).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn steps_run(&self) -> usize {
        self.inner.steps_run()
    }

    #[getter]
    fn peak_energy(&self) -> f32 {
        self.inner.current_result().peak_energy
    }

    #[getter]
    fn latest_energy(&self) -> f32 {
        self.inner.current_result().final_energy
    }

    #[getter]
    fn decay_db(&self) -> f32 {
        self.inner.current_result().final_decay_db
    }

    /// Feeds one completed `(electric_energy, magnetic_energy)` measurement back into the tracker.
    /// Returns a `DecayStopResult` once converged or `max_steps` is reached, or `None` to continue.
    fn record_energy(
        &mut self,
        steps_encoded: usize,
        electric_energy: f32,
        magnetic_energy: f32,
    ) -> PyResult<Option<PyDecayStopResult>> {
        let done = self
            .inner
            .observe_energy(steps_encoded, electric_energy, magnetic_energy)
            .map_err(PyRuntimeError::new_err)?;
        Ok(done.map(|inner| PyDecayStopResult { inner }))
    }
}

/// Summary returned by `Simulation.run_until_decayed(...)`.
#[pyclass(name = "DecayStopResult")]
#[derive(Clone, Copy, Debug)]
pub struct PyDecayStopResult {
    inner: DecayStopResult,
}

#[pymethods]
impl PyDecayStopResult {
    #[getter]
    fn steps_run(&self) -> usize {
        self.inner.steps_run
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn peak_energy(&self) -> f32 {
        self.inner.peak_energy
    }

    #[getter]
    fn final_energy(&self) -> f32 {
        self.inner.final_energy
    }

    #[getter]
    fn final_decay_db(&self) -> f32 {
        self.inner.final_decay_db
    }

    fn __repr__(&self) -> String {
        format!(
            "DecayStopResult(steps_run={}, converged={}, final_decay_db={:.2}, peak_energy={:.3e}, final_energy={:.3e})",
            self.inner.steps_run,
            self.inner.converged,
            self.inner.final_decay_db,
            self.inner.peak_energy,
            self.inner.final_energy
        )
    }
}

/// Composable, physics-driven stop condition for [`Simulation::run_until_stop`].
///
/// Supports fixed step counts, physical wave transit / reflection counts
/// (`pulse_duration_s + transits * path_length_m * sqrt(eps_eff) / c0`), GPU energy-decay
/// thresholds, and combined `any_of` / `all_of` rules.
#[pyclass(name = "StopCondition")]
#[derive(Clone, Debug)]
pub struct PyStopCondition {
    inner: StopCondition,
}

#[pymethods]
impl PyStopCondition {
    #[staticmethod]
    fn fixed_steps(steps: usize) -> Self {
        Self {
            inner: StopCondition::fixed_steps(steps),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (path_length_m, eps_eff, transits, pulse_duration_s = 0.0))]
    fn transits(
        path_length_m: f64,
        eps_eff: f64,
        transits: f64,
        pulse_duration_s: f64,
    ) -> PyResult<Self> {
        let cond = StopCondition::transits(path_length_m, eps_eff, transits, pulse_duration_s);
        cond.validate().map_err(PyValueError::new_err)?;
        Ok(Self { inner: cond })
    }

    #[staticmethod]
    #[pyo3(signature = (line_length_m, eps_eff, max_reflections, pulse_duration_s = 0.0))]
    fn reflections(
        line_length_m: f64,
        eps_eff: f64,
        max_reflections: f64,
        pulse_duration_s: f64,
    ) -> PyResult<Self> {
        let cond =
            StopCondition::reflections(line_length_m, eps_eff, max_reflections, pulse_duration_s);
        cond.validate().map_err(PyValueError::new_err)?;
        Ok(Self { inner: cond })
    }

    #[staticmethod]
    #[pyo3(signature = (decay_db = -50.0, min_steps = 128, max_steps = 4096, check_every = 64))]
    fn energy_decay(
        decay_db: f32,
        min_steps: usize,
        max_steps: usize,
        check_every: usize,
    ) -> PyResult<Self> {
        let cond = StopCondition::energy_decay(decay_db, min_steps, max_steps, check_every);
        cond.validate().map_err(PyValueError::new_err)?;
        Ok(Self { inner: cond })
    }

    #[staticmethod]
    #[pyo3(signature = (
        path_length_m,
        eps_eff,
        min_transits,
        max_transits,
        dt,
        pulse_duration_s = 0.0,
        decay_db = -50.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn transits_or_decay(
        path_length_m: f64,
        eps_eff: f64,
        min_transits: f64,
        max_transits: f64,
        dt: f64,
        pulse_duration_s: f64,
        decay_db: f32,
    ) -> PyResult<Self> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(PyValueError::new_err("dt must be finite and positive"));
        }
        let cond = StopCondition::transits_or_decay(
            path_length_m,
            eps_eff,
            min_transits,
            max_transits,
            pulse_duration_s,
            decay_db,
            dt,
        );
        cond.validate().map_err(PyValueError::new_err)?;
        Ok(Self { inner: cond })
    }

    #[staticmethod]
    fn any_of(conditions: Vec<PyRef<'_, PyStopCondition>>) -> PyResult<Self> {
        let cond = StopCondition::AnyOf(conditions.into_iter().map(|c| c.inner.clone()).collect());
        cond.validate().map_err(PyValueError::new_err)?;
        Ok(Self { inner: cond })
    }

    #[staticmethod]
    fn all_of(conditions: Vec<PyRef<'_, PyStopCondition>>) -> PyResult<Self> {
        let cond = StopCondition::AllOf(conditions.into_iter().map(|c| c.inner.clone()).collect());
        cond.validate().map_err(PyValueError::new_err)?;
        Ok(Self { inner: cond })
    }

    fn max_steps(&self, dt: f64) -> PyResult<usize> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(PyValueError::new_err("dt must be finite and positive"));
        }
        Ok(self.inner.max_steps(dt))
    }

    fn describe(&self, dt: f64) -> PyResult<String> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(PyValueError::new_err("dt must be finite and positive"));
        }
        Ok(self.inner.describe(dt))
    }

    fn __repr__(&self) -> String {
        format!("StopCondition({:?})", self.inner)
    }
}

/// Handle to five GPU probe channels forming one spatially co-located `(V, I)` planar port plane.
#[pyclass(name = "PortProbe")]
#[derive(Clone, Debug)]
pub struct PyPortProbe {
    inner: PortProbe,
}

#[pymethods]
impl PyPortProbe {
    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn x_index(&self) -> usize {
        self.inner.x_index
    }

    #[getter]
    fn v_probe_id(&self) -> usize {
        self.inner.v_probe_id
    }

    #[getter]
    fn iy_top_id(&self) -> usize {
        self.inner.iy_top_id
    }

    #[getter]
    fn iy_bot_id(&self) -> usize {
        self.inner.iy_bot_id
    }

    #[getter]
    fn iz_right_id(&self) -> usize {
        self.inner.iz_right_id
    }

    #[getter]
    fn iz_left_id(&self) -> usize {
        self.inner.iz_left_id
    }

    #[getter]
    fn spatial_average_x(&self) -> bool {
        self.inner.spatial_average_x
    }

    /// Extracts `(V(t), I(t))` in Volts and Amperes from a 2D `(num_samples, num_probes)` matrix.
    fn extract_vi<'py>(
        &self,
        py: Python<'py>,
        probe_matrix: &Bound<'_, PyAny>,
    ) -> PyResult<PyPortViPair<'py>> {
        let raw = extract_matrix_f32(probe_matrix)?;
        let max_id = [
            self.inner.v_probe_id,
            self.inner.iy_top_id,
            self.inner.iy_bot_id,
            self.inner.iz_right_id,
            self.inner.iz_left_id,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        if max_id >= raw.ncols() {
            return Err(PyValueError::new_err(format!(
                "PortProbe '{}' requires at least {} probe columns, got {}",
                self.inner.label,
                max_id + 1,
                raw.ncols()
            )));
        }
        let (v_t, i_t) = self.inner.extract_vi(&raw);
        Ok((v_t.into_pyarray(py), i_t.into_pyarray(py)))
    }

    fn __repr__(&self) -> String {
        format!(
            "PortProbe(label={:?}, x_index={}, v_probe_id={}, spatial_average_x={})",
            self.inner.label,
            self.inner.x_index,
            self.inner.v_probe_id,
            self.inner.spatial_average_x
        )
    }
}

/// WebGPU-accelerated 3D Equivalent-Circuit FDTD simulation with NumPy interop, GPU probe
/// recording, customisable update loops, and zero-copy live visualiser inspection.
#[pyclass(unsendable, name = "Simulation")]
pub struct PySimulation {
    inner: Simulation,
}

impl PySimulation {
    pub(crate) fn sim(&self) -> &Simulation {
        &self.inner
    }

    pub(crate) fn sim_mut(&mut self) -> &mut Simulation {
        &mut self.inner
    }

    pub(crate) fn gpu_context(&self) -> &GpuContext {
        self.inner.context()
    }

    fn from_setup(ctx: GpuContext, setup: Setup, bake: bool) -> Self {
        let sim = if bake {
            Simulation::new_baked(ctx, setup)
        } else {
            Simulation::new(ctx, setup)
        };
        Self { inner: sim }
    }
}

#[pymethods]
impl PySimulation {
    /// Creates an empty free-space uniform grid of size `(nx, ny, nz)`.
    ///
    /// Defaults to `bake=False` so you can edit material arrays (`edit_materials()`, `epsilon_r`,
    /// `sigma_k`, `mu_r`), add PEC sheets / lumped elements / sources, and call `bake_materials()`.
    #[new]
    #[pyo3(signature = (
        size,
        cell_spacing = (1.0, 1.0, 1.0),
        pml = None,
        dt = None,
        bake = false,
        context = None,
        courant_number = DEFAULT_COURANT_NUMBER
    ))]
    fn new(
        size: (usize, usize, usize),
        cell_spacing: (f32, f32, f32),
        pml: Option<&Bound<'_, PyAny>>,
        dt: Option<f32>,
        bake: bool,
        context: Option<&PyGpuContext>,
        courant_number: f32,
    ) -> PyResult<Self> {
        let size = parse_vec3_usize(size, "size")?;
        let spacing = parse_vec3_f32(cell_spacing, "cell_spacing")?;
        let pml_cfg = parse_pml_config(pml)?;
        let ctx = resolve_context(context)?;

        let mut setup = Setup::new(ctx.device.clone(), size);
        setup
            .grid
            .set_courant_number(courant_number)
            .map_err(PyValueError::new_err)?;
        setup.grid.init_uniform_empty(spacing);
        setup.grid.pml = pml_cfg;
        if let Some(custom_dt) = dt {
            if !custom_dt.is_finite() || custom_dt <= 0.0 {
                return Err(PyValueError::new_err("dt must be finite and positive"));
            }
            setup.grid.dt = custom_dt;
        }
        Ok(Self::from_setup(ctx, setup, bake))
    }

    /// Alias for `Simulation(size, cell_spacing=..., pml=..., dt=..., bake=..., context=..., courant_number=...)`.
    #[classmethod]
    #[pyo3(signature = (
        size,
        cell_spacing = (1.0, 1.0, 1.0),
        pml = None,
        dt = None,
        bake = false,
        context = None,
        courant_number = DEFAULT_COURANT_NUMBER
    ))]
    #[allow(clippy::too_many_arguments)]
    fn empty(
        _cls: &Bound<'_, pyo3::types::PyType>,
        size: (usize, usize, usize),
        cell_spacing: (f32, f32, f32),
        pml: Option<&Bound<'_, PyAny>>,
        dt: Option<f32>,
        bake: bool,
        context: Option<&PyGpuContext>,
        courant_number: f32,
    ) -> PyResult<Self> {
        Self::new(size, cell_spacing, pml, dt, bake, context, courant_number)
    }

    // --- Properties ---

    #[getter]
    fn size(&self) -> (usize, usize, usize) {
        let s = self.sim().setup().size;
        (s.x, s.y, s.z)
    }

    #[getter]
    fn dt(&self) -> f32 {
        self.sim().setup().grid.dt
    }

    #[setter]
    fn set_dt(&mut self, value: f32) -> PyResult<()> {
        if !value.is_finite() || value <= 0.0 {
            return Err(PyValueError::new_err("dt must be finite and positive"));
        }
        self.sim_mut().setup_mut().grid.dt = value;
        Ok(())
    }

    #[getter]
    fn courant_number(&self) -> f32 {
        self.sim().setup().grid.courant_number
    }

    #[setter]
    fn set_courant_number(&mut self, value: f32) -> PyResult<()> {
        self.sim_mut()
            .setup_mut()
            .grid
            .set_courant_number(value)
            .map_err(PyValueError::new_err)?;
        Ok(())
    }

    #[getter]
    fn current_step(&self) -> usize {
        self.sim().current_step()
    }

    #[getter]
    fn num_sources(&self) -> usize {
        self.sim().setup().sources.len()
    }

    #[getter]
    fn num_pec_sheets(&self) -> usize {
        self.sim().setup().pec_sheets.len()
    }

    #[getter]
    fn num_lumped_elements(&self) -> usize {
        self.sim().setup().lumped_elements.len()
    }

    #[getter]
    fn num_probes(&self) -> usize {
        self.sim().probes().len()
    }

    #[getter]
    fn recorded_samples(&self) -> usize {
        self.sim().probes().recorded_samples()
    }

    #[getter]
    fn pml_enabled(&self) -> bool {
        self.sim().setup().grid.pml.is_enabled()
    }

    /// Returns a detached zero-copy `FieldView` handle to this simulation's live GPU buffers.
    fn field_view(&self) -> PyFieldView {
        PyFieldView {
            inner: self.sim().field_view(),
        }
    }

    #[pyo3(signature = (courant_number = None))]
    fn calculate_minimum_timestep(&self, courant_number: Option<f32>) -> PyResult<f32> {
        let grid = &self.sim().setup().grid;
        match courant_number {
            Some(c) => {
                if !c.is_finite() || c <= 0.0 || c > 1.0 {
                    return Err(PyValueError::new_err(format!(
                        "courant_number must be finite and in (0, 1] (got {c})"
                    )));
                }
                Ok(grid.calculate_minimum_timestep_with_courant(c))
            }
            None => Ok(grid.calculate_minimum_timestep()),
        }
    }

    // --- Material & grid NumPy interop ---

    #[getter]
    fn epsilon_r<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f32>> {
        self.sim().setup().grid.epsilon_r.cpu.clone().into_pyarray(py)
    }

    #[setter]
    fn set_epsilon_r(&mut self, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let shape = self.sim().setup().grid.epsilon_r.gpu.shape;
        let data = extract_array3_f32(arr, shape)?;
        self.sim_mut().setup_mut().grid.epsilon_r.cpu = data;
        Ok(())
    }

    #[getter]
    fn sigma_k<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f32>> {
        self.sim().setup().grid.sigma_k.cpu.clone().into_pyarray(py)
    }

    #[setter]
    fn set_sigma_k(&mut self, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let shape = self.sim().setup().grid.sigma_k.gpu.shape;
        let data = extract_array3_f32(arr, shape)?;
        self.sim_mut().setup_mut().grid.sigma_k.cpu = data;
        Ok(())
    }

    #[getter]
    fn mu_r<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f32>> {
        self.sim().setup().grid.mu_r.cpu.clone().into_pyarray(py)
    }

    #[setter]
    fn set_mu_r(&mut self, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let shape = self.sim().setup().grid.mu_r.gpu.shape;
        let data = extract_array3_f32(arr, shape)?;
        self.sim_mut().setup_mut().grid.mu_r.cpu = data;
        Ok(())
    }

    /// Paints an axis-aligned material box `[offset .. offset + size)` (in `(x, y, z)` cell
    /// indices) on CPU material arrays. Call `bake_materials()` afterwards to upload and re-bake.
    #[pyo3(signature = (offset, size, epsilon_r = None, sigma_k = None, mu_r = None))]
    fn fill_material_box(
        &mut self,
        offset: (usize, usize, usize),
        size: (usize, usize, usize),
        epsilon_r: Option<f32>,
        sigma_k: Option<f32>,
        mu_r: Option<f32>,
    ) -> PyResult<()> {
        let grid_size = self.sim().setup().size;
        let (ox, oy, oz) = offset;
        let (sx, sy, sz) = size;
        if ox + sx > grid_size.x || oy + sy > grid_size.y || oz + sz > grid_size.z {
            return Err(PyValueError::new_err(format!(
                "Material box ({ox}..{}, {oy}..{}, {oz}..{}) exceeds grid size ({}, {}, {})",
                ox + sx,
                oy + sy,
                oz + sz,
                grid_size.x,
                grid_size.y,
                grid_size.z
            )));
        }
        let grid = &mut self.sim_mut().setup_mut().grid;
        if let Some(val) = epsilon_r {
            grid.epsilon_r
                .cpu
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        if let Some(val) = sigma_k {
            grid.sigma_k
                .cpu
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        if let Some(val) = mu_r {
            grid.mu_r
                .cpu
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        Ok(())
    }

    /// Returns a context manager for ergonomic in-place NumPy editing of `epsilon_r`, `sigma_k`,
    /// and `mu_r` with automatic commit (and optional GPU re-baking) on clean exit.
    #[pyo3(signature = (bake = true))]
    fn edit_materials(slf: Py<Self>, py: Python<'_>, bake: bool) -> PyResult<Py<PyAny>> {
        let cls = py.import("ec_fdtd.materials")?.getattr("MaterialEditor")?;
        let editor = cls.call1((slf, bake))?;
        Ok(editor.unbind())
    }

    /// Sets potentially non-uniform 1D cell spacings `dx`, `dy`, `dz` (lengths `nx`, `ny`, `nz`),
    /// updates `grid_lines`, and recalculates the CFL timestep `dt`. Call `bake_materials()` after.
    fn set_grid_spacing(
        &mut self,
        dx: &Bound<'_, PyAny>,
        dy: &Bound<'_, PyAny>,
        dz: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let dx_arr = extract_array1_f32(dx)?;
        let dy_arr = extract_array1_f32(dy)?;
        let dz_arr = extract_array1_f32(dz)?;
        self.sim_mut()
            .setup_mut()
            .grid
            .set_spacing(dx_arr, dy_arr, dz_arr)
            .map_err(PyValueError::new_err)
    }

    fn get_grid_lines<'py>(&self, py: Python<'py>) -> PyGridLinesTriple<'py> {
        let lines = &self.sim().setup().grid.grid_lines;
        (
            lines.x.cpu.clone().into_pyarray(py),
            lines.y.cpu.clone().into_pyarray(py),
            lines.z.cpu.clone().into_pyarray(py),
        )
    }

    fn set_pml(&mut self, pml: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let cfg = parse_pml_config(pml)?;
        self.sim_mut().setup_mut().grid.pml = cfg;
        Ok(())
    }

    // --- 2D PEC sheets & lumped circuit elements ---

    /// Adds a zero-thickness 2D PEC sheet on grid plane `plane_index` normal to `normal`
    /// (`'x'`, `'y'`, or `'z'`) spanning `[u_range[0]..u_range[1], v_range[0]..v_range[1])`.
    /// Call `bake_materials()` afterwards to apply it to GPU coefficients.
    fn add_pec_sheet(
        &mut self,
        normal: &str,
        plane_index: usize,
        u_range: (usize, usize),
        v_range: (usize, usize),
    ) -> PyResult<usize> {
        let axis = parse_axis(normal)?;
        let sheet = PecSheet {
            normal: axis,
            plane_index,
            u_range: u_range.0..u_range.1,
            v_range: v_range.0..v_range.1,
        };
        self.sim_mut()
            .add_pec_sheet(sheet)
            .map_err(PyValueError::new_err)
    }

    fn clear_pec_sheets(&mut self) {
        self.sim_mut().clear_pec_sheets();
    }

    /// Adds a lumped resistor of total resistance `r_ohms` distributed across `[offset..offset+size)`
    /// along `direction`. Call `bake_materials()` afterwards.
    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z", r_ohms = 50.0))]
    fn add_lumped_resistor(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
        r_ohms: f32,
    ) -> PyResult<usize> {
        let elem = LumpedElement::resistor(
            parse_axis(direction)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            r_ohms,
        );
        self.sim_mut()
            .add_lumped_element(elem)
            .map_err(PyValueError::new_err)
    }

    /// Adds a lumped capacitor of total capacitance `c_farads` distributed across
    /// `[offset..offset+size)` along `direction`. Call `bake_materials()` afterwards.
    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z", c_farads = 1e-12))]
    fn add_lumped_capacitor(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
        c_farads: f32,
    ) -> PyResult<usize> {
        let elem = LumpedElement::capacitor(
            parse_axis(direction)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            c_farads,
        );
        self.sim_mut()
            .add_lumped_element(elem)
            .map_err(PyValueError::new_err)
    }

    /// Adds a lumped inductor of total inductance `l_henries` distributed across
    /// `[offset..offset+size)` along `direction`. Call `bake_materials()` afterwards.
    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z", l_henries = 1e-9))]
    fn add_lumped_inductor(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
        l_henries: f32,
    ) -> PyResult<usize> {
        let elem = LumpedElement::inductor(
            parse_axis(direction)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            l_henries,
        );
        self.sim_mut()
            .add_lumped_element(elem)
            .map_err(PyValueError::new_err)
    }

    /// Adds a parallel lumped RLC combination distributed across `[offset..offset+size)` along
    /// `direction`. Call `bake_materials()` afterwards.
    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z", r_ohms = None, c_farads = None, l_henries = None))]
    fn add_lumped_rlc(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
        r_ohms: Option<f32>,
        c_farads: Option<f32>,
        l_henries: Option<f32>,
    ) -> PyResult<usize> {
        let elem = LumpedElement::parallel_rlc(
            parse_axis(direction)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            r_ohms,
            c_farads,
            l_henries,
        );
        self.sim_mut()
            .add_lumped_element(elem)
            .map_err(PyValueError::new_err)
    }

    /// Forces voltage edges in `[offset..offset+size)` along `direction` to PEC (`alpha=0, beta=0`).
    /// Call `bake_materials()` afterwards.
    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z"))]
    fn add_lumped_pec(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
    ) -> PyResult<usize> {
        let elem = LumpedElement::pec(
            parse_axis(direction)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
        );
        self.sim_mut()
            .add_lumped_element(elem)
            .map_err(PyValueError::new_err)
    }

    fn clear_lumped_elements(&mut self) {
        self.sim_mut().clear_lumped_elements();
    }

    /// Uploads raw materials and CPML profiles and executes the GPU bake kernels.
    fn bake_materials(&mut self, py: Python<'_>) {
        let sim = self.sim_mut();
        py.detach(|| sim.bake_materials());
    }

    /// Zeroes all GPU voltage, current, CPML auxiliary fields, and lumped inductor branch
    /// currents via `clear_buffer`, clears probe samples, and resets `current_step` to 0.
    fn reset_fields(&mut self) {
        self.sim_mut().reset_fields();
    }

    // --- Sources ---

    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z", value = 1.0, label = None))]
    fn add_current_source(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
        value: f32,
        label: Option<&str>,
    ) -> PyResult<usize> {
        let axis = parse_axis(direction)?;
        if size.0 == 0 || size.1 == 0 || size.2 == 0 {
            return Err(PyValueError::new_err(
                "Source size must be >= 1 on every axis",
            ));
        }
        let shape = self.sim().setup().grid.voltage.get_axis(axis).shape;
        let [nz, ny, nx] = shape;
        if (offset.0 + size.0) as usize > nx
            || (offset.1 + size.1) as usize > ny
            || (offset.2 + size.2) as usize > nz
        {
            return Err(PyValueError::new_err(format!(
                "Source box ({}..{}, {}..{}, {}..{}) exceeds {:?} voltage shape [{nz}, {ny}, {nx}]",
                offset.0,
                offset.0 + size.0,
                offset.1,
                offset.1 + size.1,
                offset.2,
                offset.2 + size.2,
                axis
            )));
        }

        let device = self.inner.device().clone();
        let mut source = GpuCurrentSource::new(device, label);
        source.cpu = CurrentSource {
            offset: parse_vec3_u32(offset),
            size: parse_vec3_u32(size),
            direction: axis,
            value,
        };
        let sources = &mut self.sim_mut().setup_mut().sources;
        let idx = sources.len();
        sources.push(source);
        Ok(idx)
    }

    fn clear_sources(&mut self) {
        self.sim_mut().setup_mut().sources.clear();
    }

    fn set_source_value(&mut self, source_idx: usize, value: f32) -> PyResult<()> {
        self.sim_mut()
            .set_source_value(source_idx, value)
            .map_err(PyValueError::new_err)
    }

    fn set_source_values(&mut self, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let vals = extract_array1_f32(values)?;
        let slice = vals
            .as_slice()
            .expect("extracted 1D array is contiguous");
        self.sim_mut()
            .set_source_values(slice)
            .map_err(PyValueError::new_err)
    }

    // --- Probes ---

    #[pyo3(signature = (
        label,
        field,
        offset,
        size = (1, 1, 1),
        reduction = "sum",
        stride = None,
        sample_stride = 1
    ))]
    #[allow(clippy::too_many_arguments)]
    fn add_probe(
        &mut self,
        label: &str,
        field: &str,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        reduction: &str,
        stride: Option<&Bound<'_, PyAny>>,
        sample_stride: u32,
    ) -> PyResult<usize> {
        let [sx, sy, sz] = parse_stride_3d(stride)?;
        let spec = ProbeSpec::box_probe(
            label,
            parse_field_component(field)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            parse_reduction(reduction)?,
        )
        .with_stride(cgmath::Vector3::new(sx as u32, sy as u32, sz as u32))
        .with_sample_stride(sample_stride);
        self.sim_mut()
            .add_probe(spec)
            .map_err(PyValueError::new_err)
    }

    fn add_point_probe(
        &mut self,
        label: &str,
        field: &str,
        pos: (u32, u32, u32),
    ) -> PyResult<usize> {
        let spec = ProbeSpec::point(label, parse_field_component(field)?, parse_vec3_u32(pos));
        self.sim_mut()
            .add_probe(spec)
            .map_err(PyValueError::new_err)
    }

    fn add_line_voltage_probe(
        &mut self,
        label: &str,
        axis: &str,
        offset: (u32, u32, u32),
        length: u32,
    ) -> PyResult<usize> {
        let spec = ProbeSpec::line_voltage(label, parse_axis(axis)?, parse_vec3_u32(offset), length);
        self.sim_mut()
            .add_probe(spec)
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (label, field, stride = None, sample_stride = 1))]
    fn add_domain_energy_probe(
        &mut self,
        label: &str,
        field: &str,
        stride: Option<&Bound<'_, PyAny>>,
        sample_stride: u32,
    ) -> PyResult<usize> {
        let comp = parse_field_component(field)?;
        let [sx, sy, sz] = parse_stride_3d(stride)?;
        let spec = ProbeSpec::domain_energy(label, comp, &self.sim().setup().grid)
            .with_stride(cgmath::Vector3::new(sx as u32, sy as u32, sz as u32))
            .with_sample_stride(sample_stride);
        self.sim_mut()
            .add_probe(spec)
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (label, field, stride = None, sample_stride = 1))]
    fn add_interior_energy_probe(
        &mut self,
        label: &str,
        field: &str,
        stride: Option<&Bound<'_, PyAny>>,
        sample_stride: u32,
    ) -> PyResult<usize> {
        let comp = parse_field_component(field)?;
        let [sx, sy, sz] = parse_stride_3d(stride)?;
        let spec = ProbeSpec::interior_energy(label, comp, &self.sim().setup().grid)
            .with_stride(cgmath::Vector3::new(sx as u32, sy as u32, sz as u32))
            .with_sample_stride(sample_stride);
        self.sim_mut()
            .add_probe(spec)
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (label, field, stride = None, sample_stride = 1))]
    fn add_domain_max_abs_probe(
        &mut self,
        label: &str,
        field: &str,
        stride: Option<&Bound<'_, PyAny>>,
        sample_stride: u32,
    ) -> PyResult<usize> {
        let comp = parse_field_component(field)?;
        let [sx, sy, sz] = parse_stride_3d(stride)?;
        let spec = ProbeSpec::domain_max_abs(label, comp, &self.sim().setup().grid)
            .with_stride(cgmath::Vector3::new(sx as u32, sy as u32, sz as u32))
            .with_sample_stride(sample_stride);
        self.sim_mut()
            .add_probe(spec)
            .map_err(PyValueError::new_err)
    }

    /// Registers a spatially co-located `(V, I)` planar transmission-line port probe at `x = x_index`.
    #[pyo3(signature = (
        label,
        x_index,
        trace_y_range,
        sub_z_range,
        trace_z_end,
        loop_margin_y = 2,
        loop_margin_z = 2,
        spatial_average_x = true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn add_microstrip_port(
        &mut self,
        label: &str,
        x_index: usize,
        trace_y_range: (usize, usize),
        sub_z_range: (usize, usize),
        trace_z_end: usize,
        loop_margin_y: usize,
        loop_margin_z: usize,
        spatial_average_x: bool,
    ) -> PyResult<PyPortProbe> {
        let spec = MicrostripPortSpec {
            label: label.to_owned(),
            x_index,
            trace_y_range: trace_y_range.0..trace_y_range.1,
            sub_z_range: sub_z_range.0..sub_z_range.1,
            trace_z_end,
            loop_margin_y,
            loop_margin_z,
            spatial_average_x,
        };
        let port = self
            .sim_mut()
            .add_microstrip_port(&spec)
            .map_err(PyValueError::new_err)?;
        Ok(PyPortProbe { inner: port })
    }

    fn probe_labels(&self) -> Vec<String> {
        self.sim()
            .probes()
            .specs()
            .iter()
            .map(|s| s.label.clone())
            .collect()
    }

    fn record_probes(&mut self) -> Option<usize> {
        self.sim_mut().record_probes()
    }

    fn clear_probe_samples(&mut self) {
        self.sim_mut().clear_probe_samples();
    }

    fn clear_probes(&mut self) {
        self.sim_mut().clear_probes();
    }

    fn reserve_probe_samples(&mut self, min_capacity: usize) {
        self.sim_mut().reserve_probe_samples(min_capacity);
    }

    /// Opens a new explicit ordered `GpuStream` bound to this simulation's shared `GpuContext`.
    /// Flushes any buffered single-step work first so stream ordering is preserved.
    #[pyo3(signature = (label = None))]
    fn stream(&mut self, label: Option<&str>) -> PyGpuStream {
        PyGpuStream::new(self.sim_mut().stream(label))
    }

    /// Encodes a single Yee FDTD step onto an explicit `GpuStream`.
    fn encode_step_once(&mut self, stream: &mut PyGpuStream) -> PyResult<()> {
        let s = stream.stream_mut()?;
        self.sim_mut().encode_step_once(s);
        Ok(())
    }

    /// Encodes `steps` Yee FDTD steps (optionally recording probes every `record_stride` steps)
    /// onto an explicit `GpuStream`.
    #[pyo3(signature = (stream, steps, record_stride = None))]
    fn encode_steps(
        &mut self,
        stream: &mut PyGpuStream,
        steps: usize,
        record_stride: Option<usize>,
    ) -> PyResult<()> {
        let s = stream.stream_mut()?;
        self.sim_mut().encode_steps(s, steps, record_stride);
        Ok(())
    }

    /// Encodes a stream-ordered source amplitude update onto an explicit `GpuStream`.
    fn encode_set_source_value(
        &mut self,
        stream: &mut PyGpuStream,
        source_index: usize,
        value: f32,
    ) -> PyResult<()> {
        let s = stream.stream_mut()?;
        self.sim_mut()
            .encode_set_source_value(s, source_index, value)
            .map_err(PyValueError::new_err)
    }

    /// Encodes one GPU probe reduction sample onto an explicit `GpuStream`, returning the sample
    /// slot index (or `None` if no probes are registered).
    fn encode_record_probes(&mut self, stream: &mut PyGpuStream) -> PyResult<Option<usize>> {
        let s = stream.stream_mut()?;
        Ok(self.sim_mut().encode_record_probes(s))
    }

    /// Encodes a probe readback onto an explicit `GpuStream`, returning a `ProbeReadback` (or
    /// `None` if no probe samples have been recorded yet).
    fn encode_read_probes(&mut self, stream: &mut PyGpuStream) -> PyResult<Option<PyProbeReadback>> {
        let s = stream.stream_mut()?;
        Ok(self
            .sim_mut()
            .encode_read_probes(s)
            .map(PyProbeReadback::new))
    }

    /// Encodes a 2D slice extraction + readback onto an explicit `GpuStream`.
    #[pyo3(signature = (stream, field, axis = "z", index = 0, stride = None))]
    fn encode_read_slice(
        &mut self,
        stream: &mut PyGpuStream,
        field: &str,
        axis: &str,
        index: usize,
        stride: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyArrayReadback> {
        let comp = parse_field_component(field)?;
        let ax = parse_axis(axis)?;
        let stride_2d = parse_stride_2d(stride)?;
        let s = stream.stream_mut()?;
        let pending = self
            .sim_mut()
            .encode_read_slice(s, comp, ax, index, stride_2d)
            .map_err(PyValueError::new_err)?;
        Ok(PyArrayReadback::new(pending))
    }

    /// Encodes a full 3D field readback onto an explicit `GpuStream`.
    fn encode_read_field(
        &mut self,
        stream: &mut PyGpuStream,
        field: &str,
    ) -> PyResult<PyArrayReadback> {
        let comp = parse_field_component(field)?;
        let s = stream.stream_mut()?;
        let pending = self
            .sim_mut()
            .encode_read_subvolume(s, comp, [0, 0, 0], None, [1, 1, 1])
            .map_err(PyValueError::new_err)?;
        Ok(PyArrayReadback::new(pending))
    }

    /// Encodes a full-domain `(electric_energy, magnetic_energy)` reduction onto an explicit
    /// `GpuStream`.
    fn encode_sample_energies(&mut self, stream: &mut PyGpuStream) -> PyResult<PyEnergyReadback> {
        let s = stream.stream_mut()?;
        Ok(PyEnergyReadback::new(
            self.sim_mut().encode_sample_energies(s),
        ))
    }

    /// Enqueues the next non-blocking energy-decay window using `tracker`.
    ///
    /// Returns either:
    /// - `(steps_encoded, EnergyReadback)` while the simulation is still running (await the
    ///   `EnergyReadback` and pass `(steps_encoded, e_v, e_i)` to `tracker.record_energy(...)`), or
    /// - `DecayStopResult` if the tracker has already reached `max_steps`.
    #[pyo3(signature = (tracker, waveforms = None))]
    fn enqueue_decay_step(
        &mut self,
        py: Python<'_>,
        tracker: &PyDecayStopTracker,
        waveforms: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let wf = match waveforms {
            Some(obj) => Some(extract_array2_f32(obj, self.sim().setup().sources.len())?),
            None => None,
        };
        let outcome = self
            .sim_mut()
            .enqueue_decay_step(&tracker.inner, wf.as_ref())
            .map_err(PyValueError::new_err)?;
        match outcome {
            DecayStepOutcome::Finished(res) => {
                Ok(Py::new(py, PyDecayStopResult { inner: res })?.into_any())
            }
            DecayStepOutcome::PendingEnergy {
                steps_encoded,
                energy,
            } => {
                let rb = Py::new(py, PyEnergyReadback::new(energy))?;
                Ok((steps_encoded, rb).into_pyobject(py)?.into_any().unbind())
            }
        }
    }

    /// Reads all GPU-recorded probe samples back as a 2D `float32` NumPy array of shape
    /// `(recorded_samples, num_probes)`.
    fn read_probes<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let num_probes = self.sim().probes().len();
        let Some(pending) = self.sim_mut().begin_read_probes() else {
            return Ok(ndarray::Array2::<f32>::zeros((0, num_probes)).into_pyarray(py));
        };
        let data = py
            .detach(move || pending.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(data.into_pyarray(py))
    }

    /// Starts a non-blocking GPU-to-CPU probe readback, returning a `ProbeReadback` handle
    /// (or `None` when no probe samples have been recorded yet).
    ///
    /// Directly awaitable in `asyncio` (`await sim.begin_read_probes()`) with zero-spin
    /// event-driven completion.
    fn begin_read_probes(&mut self) -> Option<PyProbeReadback> {
        self.sim_mut()
            .begin_read_probes()
            .map(PyProbeReadback::new)
    }

    // --- Field read/write ---

    /// Reads one full 3D field component (`'vx'`, `'vy'`, `'vz'`, `'ix'`, `'iy'`, `'iz'`) from GPU
    /// as a 3D `float32` NumPy array of shape `(nz, ny, nx)`.
    fn read_field<'py>(
        &mut self,
        py: Python<'py>,
        field: &str,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let comp = parse_field_component(field)?;
        let pending = self
            .sim_mut()
            .begin_read_field(comp)
            .map_err(PyValueError::new_err)?;
        let arr_dyn = py
            .detach(move || pending.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let data = arr_dyn
            .into_dimensionality::<ndarray::Ix3>()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(data.into_pyarray(py))
    }

    /// Starts a non-blocking GPU-to-CPU readback of a 2D slice along `axis` (`"x"`, `"y"`, `"z"`).
    #[pyo3(signature = (field, axis = "z", index = 0, stride = None))]
    fn begin_read_slice(
        &mut self,
        field: &str,
        axis: &str,
        index: usize,
        stride: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyArrayReadback> {
        let comp = parse_field_component(field)?;
        let ax = parse_axis(axis)?;
        let stride_2d = parse_stride_2d(stride)?;
        let pending = self
            .sim_mut()
            .begin_read_slice(comp, ax, index, stride_2d)
            .map_err(PyValueError::new_err)?;
        Ok(PyArrayReadback::new(pending))
    }

    /// Starts a non-blocking GPU-to-CPU readback of a 3D ROI / strided downsampled subvolume.
    #[pyo3(signature = (field, offset = (0, 0, 0), size = None, stride = None))]
    fn begin_read_subvolume(
        &mut self,
        field: &str,
        offset: (usize, usize, usize),
        size: Option<(usize, usize, usize)>,
        stride: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyArrayReadback> {
        let comp = parse_field_component(field)?;
        let stride_3d = parse_stride_3d(stride)?;
        let pending = self
            .sim_mut()
            .begin_read_subvolume(
                comp,
                [offset.0, offset.1, offset.2],
                size.map(|sz| [sz.0, sz.1, sz.2]),
                stride_3d,
            )
            .map_err(PyValueError::new_err)?;
        Ok(PyArrayReadback::new(pending))
    }

    /// Starts a non-blocking GPU-to-CPU readback of one full 3D field (`shape = (nz, ny, nx)`).
    fn begin_read_field(&mut self, field: &str) -> PyResult<PyArrayReadback> {
        let comp = parse_field_component(field)?;
        let pending = self
            .sim_mut()
            .begin_read_field(comp)
            .map_err(PyValueError::new_err)?;
        Ok(PyArrayReadback::new(pending))
    }

    /// Writes a 3D `float32`/`float64` NumPy array directly into one GPU field buffer.
    fn write_field(&mut self, field: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let comp = parse_field_component(field)?;
        let shape = comp.shape(&self.sim().setup().grid);
        let arr = extract_array3_f32(data, shape)?;
        self.sim_mut()
            .write_field(comp, &arr)
            .map_err(PyValueError::new_err)
    }

    // --- Execution: high-level max-rate batched & low-level custom loop ---

    #[pyo3(signature = (steps, batch_size = 64, record_stride = None))]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        steps: usize,
        batch_size: usize,
        record_stride: Option<usize>,
    ) {
        let sim = self.sim_mut();
        py.detach(|| sim.run_steps(steps, batch_size, record_stride));
    }

    #[pyo3(signature = (waveforms, batch_size = 64, record_stride = None))]
    fn run_with_waveforms(
        &mut self,
        py: Python<'_>,
        waveforms: &Bound<'_, PyAny>,
        batch_size: usize,
        record_stride: Option<usize>,
    ) -> PyResult<()> {
        let num_sources = self.sim().setup().sources.len();
        let wf = extract_array2_f32(waveforms, num_sources)?;
        let sim = self.sim_mut();
        py.detach(|| sim.run_with_waveforms(&wf, batch_size, record_stride))
            .map_err(PyValueError::new_err)
    }

    /// Runs FDTD steps (optionally driving `waveforms` first, then zero-source ringdown) until
    /// domain energy decays below `decay_db` relative to peak or `max_steps` is reached.
    #[pyo3(signature = (
        waveforms = None,
        decay_db = -50.0,
        check_every = 128,
        min_steps = None,
        max_steps = 4096,
        batch_size = 64,
        record_stride = Some(1)
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_until_decayed(
        &mut self,
        py: Python<'_>,
        waveforms: Option<&Bound<'_, PyAny>>,
        decay_db: f32,
        check_every: usize,
        min_steps: Option<usize>,
        max_steps: usize,
        batch_size: usize,
        record_stride: Option<usize>,
    ) -> PyResult<PyDecayStopResult> {
        let num_sources = self.sim().setup().sources.len();
        let wf = match waveforms {
            Some(arr) => Some(extract_array2_f32(arr, num_sources)?),
            None => None,
        };
        let resolved_min = min_steps.unwrap_or_else(|| {
            wf.as_ref().map_or(check_every, |w| w.ncols())
        });
        let config = DecayStopConfig {
            decay_db,
            min_steps: resolved_min,
            max_steps,
            check_every,
            batch_size,
            record_stride,
        };
        let sim = self.sim_mut();
        let res = py
            .detach(|| {
                pollster::block_on(async {
                    match &wf {
                        Some(w) => sim.run_with_waveforms_until_decayed(w, config).await,
                        None => sim.run_until_decayed(config).await,
                    }
                })
            })
            .map_err(PyValueError::new_err)?;
        Ok(PyDecayStopResult { inner: res })
    }

    /// Runs FDTD steps (optionally driving `waveforms` first, then zero-source ringdown) until
    /// the composable `StopCondition` is satisfied.
    #[pyo3(signature = (
        condition,
        waveforms = None,
        batch_size = 64,
        record_stride = Some(1)
    ))]
    fn run_until_stop(
        &mut self,
        py: Python<'_>,
        condition: &PyStopCondition,
        waveforms: Option<&Bound<'_, PyAny>>,
        batch_size: usize,
        record_stride: Option<usize>,
    ) -> PyResult<PyDecayStopResult> {
        let num_sources = self.sim().setup().sources.len();
        let wf = match waveforms {
            Some(arr) => Some(extract_array2_f32(arr, num_sources)?),
            None => None,
        };
        let cond = condition.inner.clone();
        let sim = self.sim_mut();
        let res = py
            .detach(|| {
                pollster::block_on(sim.run_until_stop(&cond, wf.as_ref(), batch_size, record_stride))
            })
            .map_err(PyValueError::new_err)?;
        Ok(PyDecayStopResult { inner: res })
    }

    fn apply_sources(&mut self) {
        self.sim_mut().apply_sources();
    }

    fn step_voltage(&mut self) {
        self.sim_mut().step_voltage();
    }

    fn step_current(&mut self) {
        self.sim_mut().step_current();
    }

    fn step_once(&mut self) {
        self.sim_mut().step_once();
    }

    fn flush(&mut self) {
        self.sim_mut().flush();
    }

    /// Submits any pending commands and returns a non-blocking `GpuEvent` that resolves once all
    /// GPU work submitted so far has completed.
    fn record_event(&mut self) -> PyGpuEvent {
        PyGpuEvent::new(self.sim_mut().record_event())
    }

    fn sync(&mut self, py: Python<'_>) {
        let sim = self.sim_mut();
        py.detach(|| sim.sync());
    }

    // --- Visualiser integration ---

    /// Opens the native 3D/2D visualiser directly on this simulation's live GPU buffers
    /// (zero-copy). Returns when the window is closed, keeping the simulation usable.
    #[pyo3(signature = (
        title = "Python Simulation",
        read_only = false,
        viewer = "volume",
        steps_per_frame = 16,
        window_size = (1280.0, 800.0)
    ))]
    fn inspect(
        &mut self,
        py: Python<'_>,
        title: &str,
        read_only: bool,
        viewer: &str,
        steps_per_frame: usize,
        window_size: (f32, f32),
    ) -> PyResult<()> {
        let viewer_kind = parse_viewer_kind(viewer)?;
        let options = LaunchOptions {
            window_title: title.to_owned(),
            initial_size: Some([window_size.0, window_size.1]),
            viewer_kind,
            steps_per_frame,
            suggested_z_slice: None,
        };
        let ctx = self.inner.context().clone();
        let title_owned = title.to_owned();
        let sim = self.sim_mut();
        py.detach(|| {
            visualise_running::inspect_simulation(&ctx, sim, title_owned, read_only, options)
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Opens the native 3D/2D visualiser driven by a custom Python callback `on_step(sim, steps)`.
    ///
    /// On every `Step` or running frame, `on_step` receives this exact `Simulation` instance and
    /// the requested step count. Any Python exception raised inside `on_step` pauses playback and
    /// is shown in the visualiser UI without crashing.
    #[pyo3(signature = (
        on_step,
        title = "Python Simulation",
        viewer = "volume",
        steps_per_frame = 16,
        window_size = (1280.0, 800.0)
    ))]
    fn run_visualiser(
        slf: &Bound<'_, Self>,
        on_step: Py<PyAny>,
        title: &str,
        viewer: &str,
        steps_per_frame: usize,
        window_size: (f32, f32),
    ) -> PyResult<()> {
        let viewer_kind = parse_viewer_kind(viewer)?;
        let options = LaunchOptions {
            window_title: title.to_owned(),
            initial_size: Some([window_size.0, window_size.1]),
            viewer_kind,
            steps_per_frame,
            suggested_z_slice: None,
        };

        let ctx = slf.borrow().inner.context().clone();
        let py_sim = slf.clone().unbind();
        let driver = PyCallbackDriver::new(slf.py(), title.to_owned(), py_sim, on_step);
        visualise_running::launch_driver(&ctx, driver, options)
            .map(|_| ())
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }
}

#[pymodule]
fn _ec_fdtd(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGpuContext>()?;
    m.add_class::<PyGpuStream>()?;
    m.add_class::<PyGpuEvent>()?;
    m.add_class::<PyFieldView>()?;
    m.add_class::<PyEnergyReadback>()?;
    m.add_class::<PyDecayStopResult>()?;
    m.add_class::<PyDecayStopTracker>()?;
    m.add_class::<PyStopCondition>()?;
    m.add_class::<PyPortProbe>()?;
    m.add_class::<PyProbeReadback>()?;
    m.add_class::<PyVolumeCamera>()?;
    m.add_class::<PySliceCamera>()?;
    m.add_class::<PyImageReadback>()?;
    m.add_class::<PyOffscreenRenderer>()?;
    m.add_class::<PyArrayReadback>()?;
    m.add_class::<PyStreamFrame>()?;
    m.add_class::<PyStreamFrameReadback>()?;
    m.add_class::<PyFieldStreamer>()?;
    m.add_class::<PyWindow>()?;
    m.add_class::<PySimulation>()?;
    m.add("AIR_EPSILON_R", AIR_EPSILON_R)?;
    m.add("FR4_EPSILON_R", FR4_EPSILON_R)?;
    m.add("VACUUM_MU_R", VACUUM_MU_R)?;
    m.add("COPPER_SIGMA", COPPER_SIGMA)?;
    m.add("DEFAULT_COURANT_NUMBER", DEFAULT_COURANT_NUMBER)?;
    Ok(())
}
