//! Python / NumPy bindings for the solver, built with `maturin` as the `ec_fdtd` package.
//!
//! The Python API follows the Rust one:
//!
//! - **Geometry**: `ContinuousScene` (`Material` / `Shape` in metres plus ports, loads, sources,
//!   probes, far-field boxes and line ports, each returning a `SceneId`) and the `Mesher`
//!   builder (`mesh` gives a `DiscreteScene` and a `MeshReport`, `grid` a `MeshGrid`, and
//!   `mesh_onto` reuses a grid).
//! - **Simulation**: `DiscreteScene.bake_simulation`, then `Simulation.source` / `probe` /
//!   `port` / `line_port` / `far_field` look features up by id. Probes, ports, PEC sheets,
//!   lumped RLC and NTFF far-field evaluation (`eval_ntff_*`) are all exposed, with readbacks
//!   (`*Readback`, `ProbeTicket`) that can be awaited from `asyncio`.
//! - **GPU**: `GpuContext`, `GpuStream`, `GpuEvent` and `FieldData`.
//! - **Rendering**: a shared `Camera3D`, `VolumeRenderer` / `SliceRenderer` / `LobeRenderer` /
//!   `OverlayRenderer` composited onto a `RenderTarget`, and `FieldStreamer`.
//! - **Live window**: `Window` (through `remote_workbench`) shows a running simulation in the
//!   workbench UI. `geometry=` / `set_geometry(scene, discrete, report)` adds the Geometry and
//!   Mesh layers and the inspector; `set_layers`, `set_inspector`, `show_docks`, `focus_tab`,
//!   `docks` and `set_camera_view` control what is shown. `Simulation.inspect` and
//!   `run_visualiser` open one too.
//! - **RF helpers**: the pure-NumPy `ec_fdtd.rf` module (closed-form formulas, pulses, spectra).

mod driver;
mod ntff;
mod parse;
mod renderers;
mod scene;
mod streamer;
mod window;

use cgmath::Vector3;
use ec_fdtd_3d::{
    AIR_EPSILON_R, COPPER_SIGMA, DEFAULT_COURANT_NUMBER, DEFAULT_PROBE_BATCH_SIZE,
    DEFAULT_PROBE_RING_SLOTS, FR4_EPSILON_R, FdtdError, FieldData, LumpedElement,
    MicrostripPortSpec, PecSheet, PortProbe, ProbeHandle, ProbeSample, ProbeSpec, ProbeTicket,
    ReadSpec, DiscreteScene, Simulation, SourceHandle, SourceSpec, VACUUM_MU_R, VectorProbeHandle,
    VectorProbeSpec, WriteSpec,
};
use gpu_common::{GpuContext, GpuEvent, GpuStream, primitives::AsNdArrayShape};
use ndarray::{Array1, Array2, s};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::{
    exceptions::{PyMemoryError, PyRuntimeError, PyValueError},
    prelude::*,
    types::PyAny,
};

pub(crate) fn fdtd_err_to_py(err: FdtdError) -> PyErr {
    match err {
        FdtdError::BufferTooLarge { .. } => PyMemoryError::new_err(err.to_string()),
        FdtdError::Gpu(_) => PyRuntimeError::new_err(err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}
use remote_workbench::LaunchOptions;

use crate::{
    driver::PyCallbackDriver,
    ntff::{
        PyFacePhasors, PyFarFieldResult, PyFarFieldTicket, PyNtffProbeHandle, PyNtffProbeSpec,
        PyNtffSurfaceData, PyNtffTicket, extract_freqs,
    },
    parse::{
        extract_array1_f32, extract_array3_f32, parse_axis, parse_field_component,
        parse_field_target, parse_field_vector, parse_pml_config, parse_reduction,
        parse_stride_2d, parse_stride_3d, parse_vec3_u32,
    },
    renderers::{
        PyCamera3D, PyImageReadback, PyLobeRenderer, PyOverlayRenderer, PyRenderTarget,
        PySliceRenderer, PyVolumeRenderer, render_field_data_to_target,
    },
    streamer::{PyArrayReadback, PyFieldStreamer, PyStreamFrame, PyStreamFrameReadback},
    window::{PyGeometry, PyWindow, scene_geometry},
};

type PyGridLinesTriple<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
);
type PyPortVi<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

type PyScalarSamples<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f32>>);
type PyVectorSamples<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f32>>);

fn scalar_samples_to_py<'py>(
    py: Python<'py>,
    samples: &[ProbeSample<f32>],
) -> PyScalarSamples<'py> {
    let mut times = Vec::with_capacity(samples.len());
    let mut vals = Vec::with_capacity(samples.len());
    for s in samples {
        times.push(s.time);
        vals.push(s.value);
    }
    (
        Array1::from_vec(times).into_pyarray(py),
        Array1::from_vec(vals).into_pyarray(py),
    )
}

fn vector_samples_to_py<'py>(
    py: Python<'py>,
    samples: &[ProbeSample<Vector3<f32>>],
) -> PyVectorSamples<'py> {
    let mut times = Vec::with_capacity(samples.len());
    let mut flat = Vec::with_capacity(samples.len() * 3);
    for s in samples {
        times.push(s.time);
        flat.push(s.value.x);
        flat.push(s.value.y);
        flat.push(s.value.z);
    }
    let arr = Array2::from_shape_vec((samples.len(), 3), flat)
        .expect("vector probe shape matches flat len");
    (Array1::from_vec(times).into_pyarray(py), arr.into_pyarray(py))
}

// ============================================================================
// GpuContext, GpuStream, GpuEvent
// ============================================================================

/// Shared headless WebGPU context (`Instance`, `Adapter`, `Device`, `Queue`, and pooled staging
/// buffers) that can be reused across multiple `GpuStream`s, `Simulation`s, and renderers.
#[pyclass(name = "GpuContext", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyGpuContext {
    pub(crate) inner: GpuContext,
}

#[pymethods]
impl PyGpuContext {
    #[new]
    #[pyo3(signature = (strict_webgpu_limits = false, staging_pool_mb = None))]
    fn new(
        py: Python<'_>,
        strict_webgpu_limits: bool,
        staging_pool_mb: Option<u64>,
    ) -> PyResult<Self> {
        let inner = py
            .detach(|| {
                if strict_webgpu_limits {
                    pollster::block_on(GpuContext::new(
                        Some(wgpu::Limits::default()),
                        Some("ec_fdtd_strict_webgpu"),
                    ))
                } else {
                    pollster::block_on(GpuContext::new_default())
                }
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        if let Some(mb) = staging_pool_mb {
            inner.set_staging_pool_budget_bytes(mb.saturating_mul(1024 * 1024));
        }
        Ok(Self { inner })
    }

    /// Creates a new persistent, cheaply cloneable `GpuStream` bound to this context.
    #[pyo3(signature = (label = None))]
    fn stream(&self, label: Option<&str>) -> PyGpuStream {
        PyGpuStream::new(self.inner.stream(label))
    }

    /// Non-blockingly polls the GPU device to advance submitted readbacks and events.
    fn poll(&self) {
        self.inner.poll_once();
    }

    #[getter]
    fn max_storage_buffers_per_shader_stage(&self) -> u32 {
        self.inner.device.limits().max_storage_buffers_per_shader_stage
    }

    #[getter]
    fn strict_webgpu_limits(&self) -> bool {
        self.inner.device.limits().max_storage_buffers_per_shader_stage <= 8
    }
}

/// Non-blocking completion handle for submitted GPU work on a `GpuStream`.
///
/// Directly awaitable in `asyncio` (`await event`) and deadlock-free (waiting or awaiting
/// automatically flushes the originating `GpuStream` if still encoded).
#[pyclass(name = "GpuEvent", module = "ec_fdtd._ec_fdtd")]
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
    fn is_ready(&self) -> PyResult<bool> {
        self.inner
            .is_ready()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn poll(&self) -> PyResult<bool> {
        self.inner
            .is_ready()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn wait(&self, py: Python<'_>) -> PyResult<()> {
        let ev = self.inner.clone();
        py.detach(move || ev.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn on_ready(&self, callback: Py<PyAny>) {
        self.inner.on_ready(move || {
            Python::attach(|py| {
                let _ = callback.call0(py);
            });
        });
    }

    fn __await__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helpers = py.import("ec_fdtd.async_helpers")?;
        let coro = helpers.call_method1("_await_event", (slf,))?;
        Ok(coro.call_method0("__await__")?.unbind())
    }
}

/// Persistent, cheaply cloneable ordered GPU command stream.
///
/// Multiple components (`Simulation`, `RenderTarget`, `FieldStreamer`) can share clones of
/// the same `GpuStream`; GPU execution order matches host call order automatically without
/// manual barriers. Supports `with stream:` context-manager scoping that flushes on exit.
#[pyclass(name = "GpuStream", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyGpuStream {
    pub(crate) inner: GpuStream,
}

impl PyGpuStream {
    pub(crate) fn new(inner: GpuStream) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyGpuStream {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }

    fn context(&self) -> PyGpuContext {
        PyGpuContext {
            inner: self.inner.context().clone(),
        }
    }

    fn flush(&self) {
        self.inner.flush();
    }

    fn flush_with_event(&self) -> PyGpuEvent {
        PyGpuEvent::new(self.inner.flush_with_event())
    }

    fn record_event(&self) -> PyGpuEvent {
        PyGpuEvent::new(self.inner.record_event())
    }

    fn sync(&self, py: Python<'_>) -> PyResult<()> {
        let s = self.inner.clone();
        py.detach(move || s.sync())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (ops = None))]
    fn set_auto_flush_threshold(&self, ops: Option<usize>) {
        self.inner.set_auto_flush_threshold(ops);
    }

    #[getter]
    fn auto_flush_threshold(&self) -> Option<usize> {
        self.inner.auto_flush_threshold()
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(
        &self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) {
        self.inner.flush();
    }
}

// ============================================================================
// FieldData (cheap cloneable GPU buffer handle)
// ============================================================================

/// Cheap, cloneable, zero-copy handle to a baked simulation's live GPU buffers and grid metadata.
///
/// Pass `(sim.field_data(), sim.stream())` to `field_data.render(...)` or `FieldStreamer` (or pass
/// `sim` directly as a convenience).
#[pyclass(name = "FieldData", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyFieldData {
    pub(crate) inner: FieldData,
}

#[pymethods]
impl PyFieldData {
    #[getter]
    fn size(&self) -> (usize, usize, usize) {
        let s = self.inner.grid_size;
        (s.x, s.y, s.z)
    }

    #[getter]
    fn dt(&self) -> f64 {
        self.inner.dt
    }

    #[getter]
    fn current_step(&self) -> usize {
        self.inner.current_step()
    }

    #[getter]
    fn current_time(&self) -> f64 {
        self.inner.current_time()
    }

    #[getter]
    fn pml_enabled(&self) -> bool {
        self.inner.pml.is_enabled()
    }

    fn field_shape(&self, field: &str) -> PyResult<(usize, usize, usize)> {
        let target = parse_field_target(field)?;
        let [nz, ny, nx] = self.inner.target_shape(target).into_ndarray_shape();
        Ok((nz, ny, nx))
    }

    fn grid_lines<'py>(&self, py: Python<'py>) -> PyGridLinesTriple<'py> {
        (
            self.inner.x_lines_cpu.clone().into_pyarray(py),
            self.inner.y_lines_cpu.clone().into_pyarray(py),
            self.inner.z_lines_cpu.clone().into_pyarray(py),
        )
    }

    /// Renders this `FieldData`'s live GPU fields into `target` on `stream` (100% GPU, no CPU
    /// readback). Chain `target.read_to_cpu(stream)` to copy the image back to CPU.
    fn render(
        &self,
        stream: &PyGpuStream,
        renderer: &Bound<'_, PyAny>,
        target: &PyRenderTarget,
    ) -> PyResult<()> {
        render_field_data_to_target(&self.inner, &stream.inner, renderer, target)
    }
}

// ============================================================================
// Pure-CPU DiscreteScene -> bake_simulation()
// ============================================================================

/// Pure-CPU geometry, grid spacing, CPML, material, PEC sheet, and lumped-element specification.
///
/// Holds no GPU resources and can be constructed, edited, and copied without a GPU. Its material
/// properties (`epsilon_r`, `sigma_k`, `mu_r`) are live `(nz, ny, nx)` `float32` NumPy arrays
/// that can be mutated in-place directly (`setup.epsilon_r[z0:z1, :, :] = 4.4`). Call
/// `setup.bake_simulation(stream=...)` to allocate GPU buffers and obtain a live `Simulation`.
#[pyclass(name = "DiscreteScene", module = "ec_fdtd._ec_fdtd")]
pub struct PyDiscreteScene {
    pub(crate) inner: DiscreteScene,
    epsilon_r: Py<PyArray3<f32>>,
    sigma_k: Py<PyArray3<f32>>,
    mu_r: Py<PyArray3<f32>>,
}

impl PyDiscreteScene {
    /// Wraps a meshed scene, exposing its material arrays as live NumPy arrays.
    pub(crate) fn from_inner(py: Python<'_>, inner: DiscreteScene) -> Self {
        let epsilon_r = inner.epsilon_r.clone().into_pyarray(py).unbind();
        let sigma_k = inner.sigma_k.clone().into_pyarray(py).unbind();
        let mu_r = inner.mu_r.clone().into_pyarray(py).unbind();
        Self {
            inner,
            epsilon_r,
            sigma_k,
            mu_r,
        }
    }

    /// The scene with the live NumPy material arrays applied: what `bake_simulation` bakes.
    pub(crate) fn snapshot(&self, py: Python<'_>) -> DiscreteScene {
        let mut snapshot = self.inner.clone();
        snapshot
            .epsilon_r
            .assign(&self.epsilon_r.bind(py).readonly().as_array());
        snapshot
            .sigma_k
            .assign(&self.sigma_k.bind(py).readonly().as_array());
        snapshot
            .mu_r
            .assign(&self.mu_r.bind(py).readonly().as_array());
        snapshot
    }
}

#[pymethods]
impl PyDiscreteScene {
    #[new]
    #[pyo3(signature = (
        size,
        cell_spacing = (1.0, 1.0, 1.0),
        pml = None,
        dt = None,
        courant_number = None
    ))]
    fn new(
        py: Python<'_>,
        size: (usize, usize, usize),
        cell_spacing: (f32, f32, f32),
        pml: Option<&Bound<'_, PyAny>>,
        dt: Option<f64>,
        courant_number: Option<f64>,
    ) -> PyResult<Self> {
        let mut inner = DiscreteScene::uniform(
            Vector3::new(size.0, size.1, size.2),
            Vector3::new(cell_spacing.0, cell_spacing.1, cell_spacing.2),
        )
        .map_err(fdtd_err_to_py)?;
        inner.pml = parse_pml_config(pml)?;
        if let Some(c) = courant_number {
            inner.set_courant_number(c).map_err(fdtd_err_to_py)?;
        }
        if let Some(dt_val) = dt {
            if !dt_val.is_finite() || dt_val <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "dt must be finite and positive (got {dt_val})"
                )));
            }
            inner.dt = dt_val;
        }
        Ok(Self::from_inner(py, inner))
    }

    #[getter]
    fn size(&self) -> (usize, usize, usize) {
        let s = self.inner.size;
        (s.x, s.y, s.z)
    }

    #[getter]
    fn dt(&self) -> f64 {
        self.inner.dt
    }

    #[setter]
    fn set_dt(&mut self, value: f64) -> PyResult<()> {
        if !value.is_finite() || value <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "dt must be finite and positive (got {value})"
            )));
        }
        self.inner.dt = value;
        Ok(())
    }

    #[getter]
    fn courant_number(&self) -> f64 {
        self.inner.courant_number
    }

    #[setter]
    fn set_courant_number(&mut self, value: f64) -> PyResult<()> {
        self.inner
            .set_courant_number(value)
            .map_err(fdtd_err_to_py)?;
        Ok(())
    }

    #[getter]
    fn pml_enabled(&self) -> bool {
        self.inner.pml.is_enabled()
    }

    #[getter]
    fn num_pec_sheets(&self) -> usize {
        self.inner.pec_sheets.len()
    }

    #[getter]
    fn num_lumped_elements(&self) -> usize {
        self.inner.lumped_elements.len()
    }

    #[pyo3(signature = (courant_number = None))]
    fn calculate_minimum_timestep(&self, courant_number: Option<f64>) -> PyResult<f64> {
        match courant_number {
            Some(c) => {
                if !c.is_finite() || c <= 0.0 || c > 1.0 {
                    return Err(PyValueError::new_err(format!(
                        "courant_number must be finite and in (0, 1] (got {c})"
                    )));
                }
                Ok(self.inner.calculate_minimum_timestep_with_courant(c))
            }
            None => Ok(self.inner.calculate_minimum_timestep()),
        }
    }

    // --- Materials (live in-place NumPy arrays of shape = (nz, ny, nx)) ---

    #[getter]
    fn epsilon_r(&self, py: Python<'_>) -> Py<PyArray3<f32>> {
        self.epsilon_r.clone_ref(py)
    }

    #[setter]
    fn set_epsilon_r(&mut self, py: Python<'_>, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = self.inner.size;
        let data = extract_array3_f32(arr, [s.z, s.y, s.x])?;
        let mut dst = self.epsilon_r.bind(py).readwrite();
        dst.as_array_mut().assign(&data);
        Ok(())
    }

    #[getter]
    fn sigma_k(&self, py: Python<'_>) -> Py<PyArray3<f32>> {
        self.sigma_k.clone_ref(py)
    }

    #[setter]
    fn set_sigma_k(&mut self, py: Python<'_>, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = self.inner.size;
        let data = extract_array3_f32(arr, [s.z, s.y, s.x])?;
        let mut dst = self.sigma_k.bind(py).readwrite();
        dst.as_array_mut().assign(&data);
        Ok(())
    }

    #[getter]
    fn mu_r(&self, py: Python<'_>) -> Py<PyArray3<f32>> {
        self.mu_r.clone_ref(py)
    }

    #[setter]
    fn set_mu_r(&mut self, py: Python<'_>, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = self.inner.size;
        let data = extract_array3_f32(arr, [s.z, s.y, s.x])?;
        let mut dst = self.mu_r.bind(py).readwrite();
        dst.as_array_mut().assign(&data);
        Ok(())
    }

    #[pyo3(signature = (offset, size, epsilon_r = None, sigma_k = None, mu_r = None))]
    fn fill_material_box(
        &mut self,
        py: Python<'_>,
        offset: (usize, usize, usize),
        size: (usize, usize, usize),
        epsilon_r: Option<f32>,
        sigma_k: Option<f32>,
        mu_r: Option<f32>,
    ) -> PyResult<()> {
        let gs = self.inner.size;
        let (ox, oy, oz) = offset;
        let (sx, sy, sz) = size;
        if ox + sx > gs.x || oy + sy > gs.y || oz + sz > gs.z {
            return Err(PyValueError::new_err(format!(
                "Material box ({ox}..{}, {oy}..{}, {oz}..{}) exceeds grid size ({}, {}, {})",
                ox + sx,
                oy + sy,
                oz + sz,
                gs.x,
                gs.y,
                gs.z
            )));
        }
        if let Some(val) = epsilon_r {
            let mut dst = self.epsilon_r.bind(py).readwrite();
            dst.as_array_mut()
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        if let Some(val) = sigma_k {
            let mut dst = self.sigma_k.bind(py).readwrite();
            dst.as_array_mut()
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        if let Some(val) = mu_r {
            let mut dst = self.mu_r.bind(py).readwrite();
            dst.as_array_mut()
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        Ok(())
    }

    fn set_grid_spacing(
        &mut self,
        dx: &Bound<'_, PyAny>,
        dy: &Bound<'_, PyAny>,
        dz: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let dx_arr = extract_array1_f32(dx)?;
        let dy_arr = extract_array1_f32(dy)?;
        let dz_arr = extract_array1_f32(dz)?;
        self.inner
            .set_spacing(dx_arr, dy_arr, dz_arr)
            .map_err(fdtd_err_to_py)
    }

    fn get_grid_lines<'py>(&self, py: Python<'py>) -> PyGridLinesTriple<'py> {
        (
            self.inner.grid_lines.x.clone().into_pyarray(py),
            self.inner.grid_lines.y.clone().into_pyarray(py),
            self.inner.grid_lines.z.clone().into_pyarray(py),
        )
    }

    fn set_pml(&mut self, pml: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.inner.pml = parse_pml_config(pml)?;
        Ok(())
    }

    // --- 2D PEC sheets & lumped circuit elements ---

    fn add_pec_sheet(
        &mut self,
        normal: &str,
        plane_index: usize,
        u_range: (usize, usize),
        v_range: (usize, usize),
    ) -> PyResult<usize> {
        let sheet = PecSheet {
            normal: parse_axis(normal)?,
            plane_index,
            u_range: u_range.0..u_range.1,
            v_range: v_range.0..v_range.1,
        };
        self.inner
            .add_pec_sheet(sheet)
            .map_err(fdtd_err_to_py)
    }

    fn clear_pec_sheets(&mut self) {
        self.inner.pec_sheets.clear();
    }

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
        self.inner
            .add_lumped_element(elem)
            .map_err(fdtd_err_to_py)
    }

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
        self.inner
            .add_lumped_element(elem)
            .map_err(fdtd_err_to_py)
    }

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
        self.inner
            .add_lumped_element(elem)
            .map_err(fdtd_err_to_py)
    }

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
        self.inner
            .add_lumped_element(elem)
            .map_err(fdtd_err_to_py)
    }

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
        self.inner
            .add_lumped_element(elem)
            .map_err(fdtd_err_to_py)
    }

    fn clear_lumped_elements(&mut self) {
        self.inner.lumped_elements.clear();
    }

    /// Cell widths `(dx, dy, dz)` in metres (`n` per axis).
    #[getter]
    fn grid_spacing<'py>(&self, py: Python<'py>) -> PyGridLinesTriple<'py> {
        let s = &self.inner.grid_spacing;
        (
            s.x.clone().into_pyarray(py),
            s.y.clone().into_pyarray(py),
            s.z.clone().into_pyarray(py),
        )
    }

    /// Sources declared by a meshed `ContinuousScene`, baked with the scene.
    #[getter]
    fn num_sources(&self) -> usize {
        self.inner.sources.len()
    }

    /// Probes declared by a meshed `ContinuousScene`, baked with the scene.
    #[getter]
    fn num_probes(&self) -> usize {
        self.inner.probes.len()
    }

    /// Lumped ports declared by a meshed `ContinuousScene`, baked with the scene.
    #[getter]
    fn num_ports(&self) -> usize {
        self.inner.ports.len()
    }

    /// Far-field boxes declared by a meshed `ContinuousScene`, baked with the scene.
    #[getter]
    fn num_far_fields(&self) -> usize {
        self.inner.far_fields.len()
    }

    /// Transmission-line ports declared by a meshed `ContinuousScene`, baked with the scene.
    #[getter]
    fn num_line_ports(&self) -> usize {
        self.inner.line_ports.len()
    }

    /// Gives every declared far-field box a leaky DFT with per-sample decay `decay` in
    /// `(0, 1]`, so its spectrum tracks a changing excitation. Call before baking.
    fn set_far_field_decay(&mut self, decay: f32) -> PyResult<()> {
        if !decay.is_finite() || decay <= 0.0 || decay > 1.0 {
            return Err(PyValueError::new_err(format!(
                "decay must be in (0, 1] (got {decay})"
            )));
        }
        for ff in &mut self.inner.far_fields {
            *ff = ff.clone().with_decay(decay);
        }
        Ok(())
    }

    fn copy(&self, py: Python<'_>) -> Self {
        let eps = self.epsilon_r.bind(py).readonly().as_array().to_owned();
        let sig = self.sigma_k.bind(py).readonly().as_array().to_owned();
        let mu = self.mu_r.bind(py).readonly().as_array().to_owned();
        let mut inner = self.inner.clone();
        inner.epsilon_r.assign(&eps);
        inner.sigma_k.assign(&sig);
        inner.mu_r.assign(&mu);
        Self {
            inner,
            epsilon_r: eps.into_pyarray(py).unbind(),
            sigma_k: sig.into_pyarray(py).unbind(),
            mu_r: mu.into_pyarray(py).unbind(),
        }
    }

    /// Allocates GPU buffers, bakes equivalent-circuit coefficients onto `stream`, and returns a
    /// live `Simulation` bound to `stream`.
    ///
    /// If neither `stream` nor `context` is provided, creates a fresh `GpuContext` and stream.
    #[pyo3(signature = (stream = None, context = None))]
    fn bake_simulation(
        &self,
        py: Python<'_>,
        stream: Option<&PyGpuStream>,
        context: Option<&PyGpuContext>,
    ) -> PyResult<PySimulation> {
        let snapshot = self.snapshot(py);

        let gpu_stream = if let Some(s) = stream {
            s.inner.clone()
        } else if let Some(c) = context {
            c.inner.stream(Some("simulation"))
        } else {
            let ctx = py
                .detach(|| pollster::block_on(GpuContext::new_default()))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            ctx.stream(Some("simulation"))
        };
        let sim = py
            .detach(move || snapshot.bake_simulation(gpu_stream))
            .map_err(fdtd_err_to_py)?;
        Ok(PySimulation { inner: sim })
    }
}

// ============================================================================
// Source, Probe, VectorProbe, PortProbe, ProbeTicket, WriteSpec, ReadSpec
// ============================================================================

/// Typed handle to a current source attached to a `Simulation`.
#[pyclass(name = "SourceHandle", module = "ec_fdtd._ec_fdtd", from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PySourceHandle {
    pub(crate) inner: SourceHandle,
}

#[pymethods]
impl PySourceHandle {
    #[getter]
    fn index(&self) -> usize {
        self.inner.index()
    }

    fn __repr__(&self) -> String {
        format!("SourceHandle(index={})", self.inner.index())
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> isize {
        self.inner.index() as isize
    }
}

/// Typed, cheaply cloneable handle to a scalar GPU probe (`f32`) with its own circular-buffer
/// history and drop diagnostics.
#[pyclass(name = "ProbeHandle", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyProbeHandle {
    pub(crate) inner: ProbeHandle,
}

#[pymethods]
impl PyProbeHandle {
    #[getter]
    fn id(&self) -> usize {
        self.inner.id()
    }

    #[getter]
    fn label(&self) -> &str {
        self.inner.label()
    }

    #[getter]
    fn batch_size(&self) -> usize {
        self.inner.spec().batch_size
    }

    #[getter]
    fn ring_slots(&self) -> usize {
        self.inner.spec().ring_slots
    }

    #[getter]
    fn retain_history(&self) -> bool {
        self.inner.spec().retain_history
    }

    #[getter]
    fn allow_overwrite(&self) -> bool {
        self.inner.spec().allow_overwrite
    }

    #[getter]
    fn in_flight_batches(&self) -> usize {
        self.inner.in_flight_batches()
    }

    #[getter]
    fn dropped_samples(&self) -> usize {
        self.inner.dropped_samples()
    }

    /// Non-blockingly drains completed batches and returns `(times_f64, values_f32)`.
    fn history<'py>(&self, py: Python<'py>) -> PyScalarSamples<'py> {
        scalar_samples_to_py(py, &self.inner.history())
    }

    /// Non-blockingly drains completed batches, clears CPU history, and returns `(times_f64, values_f32)`.
    fn drain_history<'py>(&self, py: Python<'py>) -> PyScalarSamples<'py> {
        scalar_samples_to_py(py, &self.inner.drain_history())
    }

    /// Waits for all currently in-flight GPU batches (auto-flushing if needed) and returns the
    /// complete `(times_f64, values_f32)` history.
    fn wait_history<'py>(&self, py: Python<'py>) -> PyResult<PyScalarSamples<'py>> {
        let h = self.inner.clone();
        let samples = py
            .detach(move || pollster::block_on(h.read_history()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(scalar_samples_to_py(py, &samples))
    }

    fn clear_history(&self) {
        self.inner.clear_history();
    }

    fn __repr__(&self) -> String {
        format!(
            "ProbeHandle(id={}, label={:?}, batch_size={}, dropped={})",
            self.inner.id(),
            self.inner.label(),
            self.inner.spec().batch_size,
            self.inner.dropped_samples()
        )
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

/// Composite handle to a 3-axis vector GPU probe (`Vector3<f32>`) backed by three `ProbeHandle`s.
#[pyclass(name = "VectorProbeHandle", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyVectorProbeHandle {
    pub(crate) inner: VectorProbeHandle,
}

#[pymethods]
impl PyVectorProbeHandle {
    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn x(&self) -> PyProbeHandle {
        PyProbeHandle {
            inner: self.inner.x.clone(),
        }
    }

    #[getter]
    fn y(&self) -> PyProbeHandle {
        PyProbeHandle {
            inner: self.inner.y.clone(),
        }
    }

    #[getter]
    fn z(&self) -> PyProbeHandle {
        PyProbeHandle {
            inner: self.inner.z.clone(),
        }
    }

    #[getter]
    fn dropped_samples(&self) -> usize {
        self.inner.dropped_samples()
    }

    /// Non-blockingly drains completed batches and returns `(times_f64, values_nx3_f32)`.
    fn history<'py>(&self, py: Python<'py>) -> PyVectorSamples<'py> {
        vector_samples_to_py(py, &self.inner.history())
    }

    /// Waits for all in-flight GPU batches (auto-flushing if needed) and returns `(times_f64, values_nx3_f32)`.
    fn wait_history<'py>(&self, py: Python<'py>) -> PyResult<PyVectorSamples<'py>> {
        let h = self.inner.clone();
        let samples = py
            .detach(move || pollster::block_on(h.read_history()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(vector_samples_to_py(py, &samples))
    }

    fn clear_history(&self) {
        self.inner.clear_history();
    }

    fn __repr__(&self) -> String {
        format!(
            "VectorProbeHandle(label={:?}, dropped={})",
            self.inner.label,
            self.inner.dropped_samples()
        )
    }
}

/// Handle to the two GPU probes forming one spatially co-located `(V, I)` planar port plane.
#[pyclass(name = "PortProbe", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyPortProbe {
    pub(crate) inner: PortProbe,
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
    fn spatial_average_x(&self) -> bool {
        self.inner.spatial_average_x
    }

    #[getter]
    fn v_probe(&self) -> PyProbeHandle {
        PyProbeHandle {
            inner: self.inner.v_probe.clone(),
        }
    }

    #[getter]
    fn i_probe(&self) -> PyProbeHandle {
        PyProbeHandle {
            inner: self.inner.i_probe.clone(),
        }
    }

    fn handles(&self) -> Vec<PyProbeHandle> {
        vec![self.v_probe(), self.i_probe()]
    }

    /// Extracts `(V(t), I(t))` as `float64` NumPy arrays from the probes' current CPU histories.
    fn extract_vi<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let (v, i) = self.inner.extract_vi_from_history();
        (
            Array1::from_vec(v).into_pyarray(py),
            Array1::from_vec(i).into_pyarray(py),
        )
    }

    /// Waits for all in-flight batches on both port probes and returns `(V(t), I(t))` in `float64`.
    fn wait_vi<'py>(&self, py: Python<'py>) -> PyResult<PyPortVi<'py>> {
        let p = self.inner.clone();
        let (v, i) = py
            .detach(move || pollster::block_on(p.read_vi()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok((
            Array1::from_vec(v).into_pyarray(py),
            Array1::from_vec(i).into_pyarray(py),
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "PortProbe(label={:?}, x_index={}, spatial_average_x={})",
            self.inner.label, self.inner.x_index, self.inner.spatial_average_x
        )
    }
}

/// Ticket returned by `sim.sample_probes(...)` / `sim.sample_probe(...)` / `sim.flush_probes(...)`.
///
/// - When the probe's GPU batch buffer did not fill, `ticket.is_empty` is `True` and awaiting or
///   calling `.wait()` resolves immediately to `None` with zero overhead.
/// - When a batch readback was enqueued, awaiting (`await ticket`) or calling `.wait()` resolves to
///   `(times_f64, values_f32)` (auto-flushing the stream if still encoded to prevent deadlocks).
#[pyclass(name = "ProbeTicket", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyProbeTicket {
    inner: Option<ProbeTicket<f32>>,
}

impl PyProbeTicket {
    pub(crate) fn new(ticket: ProbeTicket<f32>) -> Self {
        Self {
            inner: Some(ticket),
        }
    }
}

#[pymethods]
impl PyProbeTicket {
    #[getter]
    fn is_empty(&self) -> bool {
        matches!(self.inner, Some(ProbeTicket::Empty))
    }

    #[getter]
    fn is_consumed(&self) -> bool {
        self.inner.is_none()
    }

    fn try_take<'py>(&mut self, py: Python<'py>) -> PyResult<Option<PyScalarSamples<'py>>> {
        let Some(ticket) = self.inner.as_mut() else {
            return Ok(None);
        };
        if ticket.is_empty() {
            self.inner = None;
            return Ok(None);
        }
        match ticket.try_take() {
            Ok(Some(samples)) => {
                self.inner = None;
                Ok(Some(scalar_samples_to_py(py, &samples)))
            }
            Ok(None) => Ok(None),
            Err(err) => {
                self.inner = None;
                Err(PyRuntimeError::new_err(err.to_string()))
            }
        }
    }

    fn on_ready(&self, callback: Py<PyAny>) -> PyResult<()> {
        let Some(ticket) = self.inner.as_ref() else {
            return Err(PyRuntimeError::new_err("ProbeTicket was already consumed"));
        };
        ticket.on_ready(move || {
            Python::attach(|py| {
                let _ = callback.call0(py);
            });
        });
        Ok(())
    }

    fn wait<'py>(&mut self, py: Python<'py>) -> PyResult<Option<PyScalarSamples<'py>>> {
        let Some(ticket) = self.inner.take() else {
            return Err(PyRuntimeError::new_err("ProbeTicket was already consumed"));
        };
        if ticket.is_empty() {
            return Ok(None);
        }
        let samples = py
            .detach(move || ticket.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(samples.map(|s| scalar_samples_to_py(py, &s)))
    }

    fn __await__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helpers = py.import("ec_fdtd.async_helpers")?;
        let coro = helpers.call_method1("_await_probe_ticket", (slf,))?;
        Ok(coro.call_method0("__await__")?.unbind())
    }
}

/// Ticket returned by `sim.sample_probe(vector_handle)` / `sim.flush_probe(vector_handle)`.
///
/// Resolves immediately to `None` when `is_empty` is `True`, or to `(times_f64, values_nx3_f32)`.
#[pyclass(name = "VectorProbeTicket", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyVectorProbeTicket {
    inner: Option<ProbeTicket<Vector3<f32>>>,
}

impl PyVectorProbeTicket {
    pub(crate) fn new(ticket: ProbeTicket<Vector3<f32>>) -> Self {
        Self {
            inner: Some(ticket),
        }
    }
}

#[pymethods]
impl PyVectorProbeTicket {
    #[getter]
    fn is_empty(&self) -> bool {
        matches!(self.inner, Some(ProbeTicket::Empty))
    }

    #[getter]
    fn is_consumed(&self) -> bool {
        self.inner.is_none()
    }

    fn try_take<'py>(&mut self, py: Python<'py>) -> PyResult<Option<PyVectorSamples<'py>>> {
        let Some(ticket) = self.inner.as_mut() else {
            return Ok(None);
        };
        if ticket.is_empty() {
            self.inner = None;
            return Ok(None);
        }
        match ticket.try_take() {
            Ok(Some(samples)) => {
                self.inner = None;
                Ok(Some(vector_samples_to_py(py, &samples)))
            }
            Ok(None) => Ok(None),
            Err(err) => {
                self.inner = None;
                Err(PyRuntimeError::new_err(err.to_string()))
            }
        }
    }

    fn on_ready(&self, callback: Py<PyAny>) -> PyResult<()> {
        let Some(ticket) = self.inner.as_ref() else {
            return Err(PyRuntimeError::new_err(
                "VectorProbeTicket was already consumed",
            ));
        };
        ticket.on_ready(move || {
            Python::attach(|py| {
                let _ = callback.call0(py);
            });
        });
        Ok(())
    }

    fn wait<'py>(&mut self, py: Python<'py>) -> PyResult<Option<PyVectorSamples<'py>>> {
        let Some(ticket) = self.inner.take() else {
            return Err(PyRuntimeError::new_err(
                "VectorProbeTicket was already consumed",
            ));
        };
        if ticket.is_empty() {
            return Ok(None);
        }
        let samples = py
            .detach(move || ticket.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(samples.map(|s| vector_samples_to_py(py, &s)))
    }

    fn __await__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helpers = py.import("ec_fdtd.async_helpers")?;
        let coro = helpers.call_method1("_await_probe_ticket", (slf,))?;
        Ok(coro.call_method0("__await__")?.unbind())
    }
}

/// Declarative descriptor for a scalar GPU probe registered via `sim.add_probe(spec)`.
///
/// Construct directly (`ProbeSpec(label, field, ...)`) for custom setups, or use one of the
/// static recipe helpers (`ProbeSpec.point`, `ProbeSpec.box`, `ProbeSpec.line_voltage`,
/// `ProbeSpec.edge_current`, `ProbeSpec.domain_energy`, `ProbeSpec.interior_energy`,
/// `ProbeSpec.domain_max_abs`) and chain `.with_*` modifiers.
#[pyclass(name = "ProbeSpec", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyProbeSpec {
    pub(crate) inner: ProbeSpec,
}

#[pymethods]
impl PyProbeSpec {
    #[new]
    #[pyo3(signature = (
        label,
        field,
        offset = (0, 0, 0),
        size = (1, 1, 1),
        reduction = "sum",
        stride = None,
        batch_size = DEFAULT_PROBE_BATCH_SIZE,
        ring_slots = DEFAULT_PROBE_RING_SLOTS,
        retain_history = true,
        history_capacity = 0,
        allow_overwrite = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        label: &str,
        field: &str,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        reduction: &str,
        stride: Option<&Bound<'_, PyAny>>,
        batch_size: usize,
        ring_slots: usize,
        retain_history: bool,
        history_capacity: usize,
        allow_overwrite: bool,
    ) -> PyResult<Self> {
        let [sx, sy, sz] = parse_stride_3d(stride)?;
        let inner = ProbeSpec::box_probe(
            label,
            parse_field_component(field)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            parse_reduction(reduction)?,
        )
        .with_stride(Vector3::new(sx as u32, sy as u32, sz as u32))
        .with_batch_size(batch_size)
        .with_ring_slots(ring_slots)
        .with_retain_history(retain_history)
        .with_history_capacity(history_capacity)
        .with_allow_overwrite(allow_overwrite);
        Ok(Self { inner })
    }

    #[staticmethod]
    fn point(label: &str, field: &str, pos: (u32, u32, u32)) -> PyResult<Self> {
        Ok(Self {
            inner: ProbeSpec::point(label, parse_field_component(field)?, parse_vec3_u32(pos)),
        })
    }

    #[staticmethod]
    #[pyo3(name = "box", signature = (label, field, offset, size, reduction = "sum"))]
    fn box_probe(
        label: &str,
        field: &str,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        reduction: &str,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ProbeSpec::box_probe(
                label,
                parse_field_component(field)?,
                parse_vec3_u32(offset),
                parse_vec3_u32(size),
                parse_reduction(reduction)?,
            ),
        })
    }

    #[staticmethod]
    fn line_voltage(
        label: &str,
        axis: &str,
        offset: (u32, u32, u32),
        length: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ProbeSpec::line_voltage(label, parse_axis(axis)?, parse_vec3_u32(offset), length),
        })
    }

    #[staticmethod]
    fn edge_current(
        label: &str,
        axis: &str,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ProbeSpec::edge_current(
                label,
                parse_axis(axis)?,
                parse_vec3_u32(offset),
                parse_vec3_u32(size),
            ),
        })
    }

    #[staticmethod]
    fn domain_energy(label: &str, field: &str) -> PyResult<Self> {
        Ok(Self {
            inner: ProbeSpec::domain_energy(label, parse_field_component(field)?),
        })
    }

    #[staticmethod]
    fn interior_energy(label: &str, field: &str) -> PyResult<Self> {
        Ok(Self {
            inner: ProbeSpec::interior_energy(label, parse_field_component(field)?),
        })
    }

    #[staticmethod]
    fn domain_max_abs(label: &str, field: &str) -> PyResult<Self> {
        Ok(Self {
            inner: ProbeSpec::domain_max_abs(label, parse_field_component(field)?),
        })
    }

    fn with_offset(&self, offset: (u32, u32, u32)) -> Self {
        Self {
            inner: self.inner.clone().with_offset(parse_vec3_u32(offset)),
        }
    }

    fn with_size(&self, size: (u32, u32, u32)) -> Self {
        Self {
            inner: self.inner.clone().with_size(parse_vec3_u32(size)),
        }
    }

    fn with_box(&self, offset: (u32, u32, u32), size: (u32, u32, u32)) -> Self {
        Self {
            inner: self
                .inner
                .clone()
                .with_box(parse_vec3_u32(offset), parse_vec3_u32(size)),
        }
    }

    fn with_full_domain(&self) -> Self {
        Self {
            inner: self.inner.clone().with_full_domain(),
        }
    }

    fn with_interior(&self) -> Self {
        Self {
            inner: self.inner.clone().with_interior(),
        }
    }

    fn with_reduction(&self, reduction: &str) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .with_reduction(parse_reduction(reduction)?),
        })
    }

    fn with_stride(&self, stride: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let [sx, sy, sz] = parse_stride_3d(stride)?;
        Ok(Self {
            inner: self
                .inner
                .clone()
                .with_stride(Vector3::new(sx as u32, sy as u32, sz as u32)),
        })
    }

    fn with_batch_size(&self, batch_size: usize) -> Self {
        Self {
            inner: self.inner.clone().with_batch_size(batch_size),
        }
    }

    fn with_ring_slots(&self, ring_slots: usize) -> Self {
        Self {
            inner: self.inner.clone().with_ring_slots(ring_slots),
        }
    }

    fn with_retain_history(&self, retain_history: bool) -> Self {
        Self {
            inner: self.inner.clone().with_retain_history(retain_history),
        }
    }

    fn with_history_capacity(&self, capacity: usize) -> Self {
        Self {
            inner: self.inner.clone().with_history_capacity(capacity),
        }
    }

    fn with_allow_overwrite(&self, allow_overwrite: bool) -> Self {
        Self {
            inner: self.inner.clone().with_allow_overwrite(allow_overwrite),
        }
    }

    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn offset(&self) -> (u32, u32, u32) {
        (
            self.inner.offset.x,
            self.inner.offset.y,
            self.inner.offset.z,
        )
    }

    #[getter]
    fn size(&self) -> (u32, u32, u32) {
        (self.inner.size.x, self.inner.size.y, self.inner.size.z)
    }

    #[getter]
    fn stride(&self) -> (u32, u32, u32) {
        (
            self.inner.stride.x,
            self.inner.stride.y,
            self.inner.stride.z,
        )
    }

    #[getter]
    fn batch_size(&self) -> usize {
        self.inner.batch_size
    }

    #[getter]
    fn ring_slots(&self) -> usize {
        self.inner.ring_slots
    }

    #[getter]
    fn retain_history(&self) -> bool {
        self.inner.retain_history
    }

    #[getter]
    fn history_capacity(&self) -> usize {
        self.inner.history_capacity
    }

    #[getter]
    fn allow_overwrite(&self) -> bool {
        self.inner.allow_overwrite
    }
}

/// Declarative descriptor for a 3-axis vector GPU probe registered via `sim.add_probe(spec)`.
#[pyclass(name = "VectorProbeSpec", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyVectorProbeSpec {
    pub(crate) inner: VectorProbeSpec,
}

#[pymethods]
impl PyVectorProbeSpec {
    #[new]
    #[pyo3(signature = (
        label,
        field = "v",
        offset = (0, 0, 0),
        size = (1, 1, 1),
        reduction = "sum",
        stride = None,
        batch_size = DEFAULT_PROBE_BATCH_SIZE,
        ring_slots = DEFAULT_PROBE_RING_SLOTS,
        retain_history = true,
        history_capacity = 0,
        allow_overwrite = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        label: &str,
        field: &str,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        reduction: &str,
        stride: Option<&Bound<'_, PyAny>>,
        batch_size: usize,
        ring_slots: usize,
        retain_history: bool,
        history_capacity: usize,
        allow_overwrite: bool,
    ) -> PyResult<Self> {
        let [sx, sy, sz] = parse_stride_3d(stride)?;
        let inner = VectorProbeSpec::box_probe(
            label,
            parse_field_vector(field)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            parse_reduction(reduction)?,
        )
        .with_stride(Vector3::new(sx as u32, sy as u32, sz as u32))
        .with_batch_size(batch_size)
        .with_ring_slots(ring_slots)
        .with_retain_history(retain_history)
        .with_history_capacity(history_capacity)
        .with_allow_overwrite(allow_overwrite);
        Ok(Self { inner })
    }

    #[staticmethod]
    fn point(label: &str, field: &str, pos: (u32, u32, u32)) -> PyResult<Self> {
        Ok(Self {
            inner: VectorProbeSpec::point(label, parse_field_vector(field)?, parse_vec3_u32(pos)),
        })
    }

    #[staticmethod]
    #[pyo3(name = "box", signature = (label, field, offset, size, reduction = "sum"))]
    fn box_probe(
        label: &str,
        field: &str,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        reduction: &str,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: VectorProbeSpec::box_probe(
                label,
                parse_field_vector(field)?,
                parse_vec3_u32(offset),
                parse_vec3_u32(size),
                parse_reduction(reduction)?,
            ),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (label, field = "v"))]
    fn domain_energy(label: &str, field: &str) -> PyResult<Self> {
        Ok(Self {
            inner: VectorProbeSpec::domain_energy(label, parse_field_vector(field)?),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (label, field = "v"))]
    fn interior_energy(label: &str, field: &str) -> PyResult<Self> {
        Ok(Self {
            inner: VectorProbeSpec::interior_energy(label, parse_field_vector(field)?),
        })
    }

    fn with_offset(&self, offset: (u32, u32, u32)) -> Self {
        Self {
            inner: self.inner.clone().with_offset(parse_vec3_u32(offset)),
        }
    }

    fn with_size(&self, size: (u32, u32, u32)) -> Self {
        Self {
            inner: self.inner.clone().with_size(parse_vec3_u32(size)),
        }
    }

    fn with_box(&self, offset: (u32, u32, u32), size: (u32, u32, u32)) -> Self {
        Self {
            inner: self
                .inner
                .clone()
                .with_box(parse_vec3_u32(offset), parse_vec3_u32(size)),
        }
    }

    fn with_full_domain(&self) -> Self {
        Self {
            inner: self.inner.clone().with_full_domain(),
        }
    }

    fn with_interior(&self) -> Self {
        Self {
            inner: self.inner.clone().with_interior(),
        }
    }

    fn with_reduction(&self, reduction: &str) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .with_reduction(parse_reduction(reduction)?),
        })
    }

    fn with_stride(&self, stride: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let [sx, sy, sz] = parse_stride_3d(stride)?;
        Ok(Self {
            inner: self
                .inner
                .clone()
                .with_stride(Vector3::new(sx as u32, sy as u32, sz as u32)),
        })
    }

    fn with_batch_size(&self, batch_size: usize) -> Self {
        Self {
            inner: self.inner.clone().with_batch_size(batch_size),
        }
    }

    fn with_ring_slots(&self, ring_slots: usize) -> Self {
        Self {
            inner: self.inner.clone().with_ring_slots(ring_slots),
        }
    }

    fn with_retain_history(&self, retain_history: bool) -> Self {
        Self {
            inner: self.inner.clone().with_retain_history(retain_history),
        }
    }

    fn with_history_capacity(&self, capacity: usize) -> Self {
        Self {
            inner: self.inner.clone().with_history_capacity(capacity),
        }
    }

    fn with_allow_overwrite(&self, allow_overwrite: bool) -> Self {
        Self {
            inner: self.inner.clone().with_allow_overwrite(allow_overwrite),
        }
    }

    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn x(&self) -> PyProbeSpec {
        PyProbeSpec {
            inner: self.inner.x.clone(),
        }
    }

    #[getter]
    fn y(&self) -> PyProbeSpec {
        PyProbeSpec {
            inner: self.inner.y.clone(),
        }
    }

    #[getter]
    fn z(&self) -> PyProbeSpec {
        PyProbeSpec {
            inner: self.inner.z.clone(),
        }
    }
}

/// Specification for stream-ordered host-to-GPU writes via `sim.write_data(data, spec)`.
///
/// Supports dynamic fields (`"Vx".."Iz"`) and equivalent-circuit parameters (`"Rx".."Lz"`).
/// Mutating `R` or `C` automatically re-bakes `alpha`/`beta` on that axis in stream order;
/// mutating `L` automatically re-bakes `phi` in stream order.
#[pyclass(name = "WriteSpec", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyWriteSpec {
    pub(crate) inner: WriteSpec,
}

#[pymethods]
impl PyWriteSpec {
    #[new]
    #[pyo3(signature = (field, offset = (0, 0, 0), size = None))]
    fn new(
        field: &str,
        offset: (usize, usize, usize),
        size: Option<(usize, usize, usize)>,
    ) -> PyResult<Self> {
        let target = parse_field_target(field)?;
        Ok(Self {
            inner: WriteSpec {
                field: target,
                offset: Vector3::new(offset.0, offset.1, offset.2),
                size: size.map(|sz| Vector3::new(sz.0, sz.1, sz.2)),
            },
        })
    }

    #[getter]
    fn offset(&self) -> (usize, usize, usize) {
        (
            self.inner.offset.x,
            self.inner.offset.y,
            self.inner.offset.z,
        )
    }

    #[getter]
    fn size(&self) -> Option<(usize, usize, usize)> {
        self.inner.size.map(|s| (s.x, s.y, s.z))
    }
}

/// Specification for stream-ordered GPU-to-CPU field readbacks via `sim.read_data(spec)`.
#[pyclass(name = "ReadSpec", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyReadSpec {
    pub(crate) inner: ReadSpec,
}

#[pymethods]
impl PyReadSpec {
    #[new]
    #[pyo3(signature = (
        field,
        offset = (0, 0, 0),
        size = None,
        stride = None,
        axis = None,
        index = None
    ))]
    fn new(
        field: &str,
        offset: (usize, usize, usize),
        size: Option<(usize, usize, usize)>,
        stride: Option<&Bound<'_, PyAny>>,
        axis: Option<&str>,
        index: Option<usize>,
    ) -> PyResult<Self> {
        let target = parse_field_target(field)?;
        if let Some(ax_str) = axis {
            let ax = parse_axis(ax_str)?;
            let idx = index.unwrap_or(0);
            let s2 = parse_stride_2d(stride)?;
            return Ok(Self {
                inner: ReadSpec::slice(target, ax, idx, s2),
            });
        }
        let s3 = parse_stride_3d(stride)?;
        Ok(Self {
            inner: ReadSpec::subvolume(
                target,
                Vector3::new(offset.0, offset.1, offset.2),
                size.map(|sz| Vector3::new(sz.0, sz.1, sz.2)),
                Vector3::new(s3[0], s3[1], s3[2]),
            ),
        })
    }

    #[staticmethod]
    fn full(field: &str) -> PyResult<Self> {
        Ok(Self {
            inner: ReadSpec::full(parse_field_target(field)?),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (field, axis = "z", index = 0, stride = None))]
    fn slice(
        field: &str,
        axis: &str,
        index: usize,
        stride: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let target = parse_field_target(field)?;
        let ax = parse_axis(axis)?;
        let s2 = parse_stride_2d(stride)?;
        Ok(Self {
            inner: ReadSpec::slice(target, ax, index, s2),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (field, offset = (0, 0, 0), size = None, stride = None))]
    fn subvolume(
        field: &str,
        offset: (usize, usize, usize),
        size: Option<(usize, usize, usize)>,
        stride: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let target = parse_field_target(field)?;
        let s3 = parse_stride_3d(stride)?;
        Ok(Self {
            inner: ReadSpec::subvolume(
                target,
                Vector3::new(offset.0, offset.1, offset.2),
                size.map(|sz| Vector3::new(sz.0, sz.1, sz.2)),
                Vector3::new(s3[0], s3[1], s3[2]),
            ),
        })
    }
}

// ============================================================================
// Simulation
// ============================================================================

/// Stream-ordered 3D EC-FDTD runtime simulation created by `DiscreteScene.bake_simulation(...)`.
///
/// Owns the FDTD compute kernels, dynamic current sources, and batched circular-buffer probes,
/// while sharing cheaply cloneable `FieldData` and `GpuStream` handles with external renderers
/// (`VolumeRenderer`/`SliceRenderer` + `RenderTarget`), streamers (`FieldStreamer`), or native windows (`Window`).
#[pyclass(name = "Simulation", module = "ec_fdtd._ec_fdtd", unsendable)]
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
}

#[pymethods]
impl PySimulation {
    // --- Metadata & shared handles ---

    #[getter]
    fn size(&self) -> (usize, usize, usize) {
        let s = self.inner.size();
        (s.x, s.y, s.z)
    }

    #[getter]
    fn dt(&self) -> f64 {
        self.inner.dt()
    }

    #[getter]
    fn current_step(&self) -> usize {
        self.inner.current_step()
    }

    #[getter]
    fn current_time(&self) -> f64 {
        self.inner.current_time()
    }

    #[getter]
    fn num_sources(&self) -> usize {
        self.inner.num_sources()
    }

    #[getter]
    fn num_probes(&self) -> usize {
        self.inner.num_probes()
    }

    #[getter]
    fn pml_enabled(&self) -> bool {
        self.inner.pml().is_enabled()
    }

    fn context(&self) -> PyGpuContext {
        PyGpuContext {
            inner: self.inner.context().clone(),
        }
    }

    /// Cheap, cloneable handle to the underlying persistent `GpuStream`.
    fn stream(&self) -> PyGpuStream {
        PyGpuStream::new(self.inner.stream())
    }

    /// Cheap, cloneable zero-copy handle to all baked GPU buffers and grid metadata.
    fn field_data(&self) -> PyFieldData {
        PyFieldData {
            inner: self.inner.field_data(),
        }
    }

    fn probes(&self) -> Vec<PyProbeHandle> {
        self.inner
            .probes()
            .into_iter()
            .map(|inner| PyProbeHandle { inner })
            .collect()
    }

    // --- Dynamic sources ---

    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z", value = 0.0, label = "source"))]
    fn add_source(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
        value: f32,
        label: &str,
    ) -> PyResult<PySourceHandle> {
        let spec = SourceSpec::new(
            label,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            parse_axis(direction)?,
            value,
        );
        let handle = self
            .inner
            .add_source(spec)
            .map_err(fdtd_err_to_py)?;
        Ok(PySourceHandle { inner: handle })
    }

    /// The source a meshed `ContinuousScene` declared as `id`.
    fn source(&self, id: &scene::PySceneId) -> PyResult<PySourceHandle> {
        let sid = id.source()?;
        self.inner
            .source(sid)
            .map(|inner| PySourceHandle { inner })
            .ok_or_else(|| missing_feature(id))
    }

    /// The probe a meshed `ContinuousScene` declared as `id`, with its scale.
    fn probe(&self, id: &scene::PySceneId) -> PyResult<scene::PyScaledProbe> {
        self.inner
            .probe(id.probe()?)
            .map(|p| scene::PyScaledProbe { inner: p.clone() })
            .ok_or_else(|| missing_feature(id))
    }

    /// The lumped port a meshed `ContinuousScene` declared as `id`.
    fn port(&self, id: &scene::PySceneId) -> PyResult<scene::PyLumpedPort> {
        self.inner
            .port(id.port()?)
            .map(|p| scene::PyLumpedPort { inner: p.clone() })
            .ok_or_else(|| missing_feature(id))
    }

    /// The transmission-line port a meshed `ContinuousScene` declared as `id`.
    fn line_port(&self, id: &scene::PySceneId) -> PyResult<PyPortProbe> {
        self.inner
            .line_port(id.line_port()?)
            .map(|p| PyPortProbe { inner: p.clone() })
            .ok_or_else(|| missing_feature(id))
    }

    /// The far-field box a meshed `ContinuousScene` declared as `id`.
    fn far_field(&self, id: &scene::PySceneId) -> PyResult<ntff::PyNtffProbeHandle> {
        self.inner
            .far_field(id.far_field()?)
            .map(|h| ntff::PyNtffProbeHandle { inner: h.clone() })
            .ok_or_else(|| missing_feature(id))
    }

    fn update_source(&mut self, handle: PySourceHandle, value: f32) -> PyResult<()> {
        self.inner
            .update_source(handle.inner, value)
            .map_err(fdtd_err_to_py)
    }

    fn update_sources(&mut self, updates: Vec<(PySourceHandle, f32)>) -> PyResult<()> {
        let pairs: Vec<(SourceHandle, f32)> =
            updates.into_iter().map(|(h, v)| (h.inner, v)).collect();
        self.inner
            .update_sources(&pairs)
            .map_err(fdtd_err_to_py)
    }

    // --- Stepping ---

    /// Enqueues one complete Yee FDTD step (`voltage -> sources -> current`) onto the stream.
    fn step(&mut self) {
        self.inner.step();
    }

    fn step_voltage(&mut self) {
        self.inner.step_voltage();
    }

    fn apply_sources(&mut self) {
        self.inner.apply_sources();
    }

    fn step_current(&mut self) {
        self.inner.step_current();
    }

    /// Zeroes all GPU fields, CPML auxiliary buffers, lumped inductor branch currents, and probe
    /// histories/cursors, and resets `current_step` to 0.
    fn reset_fields(&mut self) {
        self.inner.reset_fields();
    }

    // --- Dynamic probes ---

    fn add_probe(&mut self, py: Python<'_>, spec: PyAnyProbeSpec<'_>) -> PyResult<Py<PyAny>> {
        match spec {
            PyAnyProbeSpec::Scalar(s) => {
                let handle = self
                    .inner
                    .add_probe(s.inner.clone())
                    .map_err(fdtd_err_to_py)?;
                Ok(Py::new(py, PyProbeHandle { inner: handle })?.into_any())
            }
            PyAnyProbeSpec::Vector(s) => {
                let handle = self
                    .inner
                    .add_probe(s.inner.clone())
                    .map_err(fdtd_err_to_py)?;
                Ok(Py::new(py, PyVectorProbeHandle { inner: handle })?.into_any())
            }
            PyAnyProbeSpec::Ntff(s) => {
                let handle = self
                    .inner
                    .add_probe(s.inner.clone())
                    .map_err(fdtd_err_to_py)?;
                Ok(Py::new(py, PyNtffProbeHandle { inner: handle })?.into_any())
            }
        }
    }

    #[pyo3(signature = (
        label,
        x_index,
        trace_y_range,
        sub_z_range,
        trace_z_end,
        loop_margin_y = 0,
        loop_margin_z = 0,
        spatial_average_x = true,
        batch_size = DEFAULT_PROBE_BATCH_SIZE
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
        batch_size: usize,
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
            batch_size,
        };
        let port = self.inner.add_probe(spec).map_err(fdtd_err_to_py)?;
        Ok(PyPortProbe { inner: port })
    }

    /// Enqueues GPU sampling for any mix of scalar, vector, and NTFF probe handles onto the
    /// stream and returns one matching ticket per handle in input order.
    ///
    /// All scalar `ProbeHandle` entries are automatically grouped into a single batched GPU pass
    /// per touched field component.
    fn sample_probes(
        &mut self,
        py: Python<'_>,
        handles: Vec<PyAnyProbeHandle<'_>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let mut out: Vec<Option<Py<PyAny>>> = (0..handles.len()).map(|_| None).collect();
        let mut scalar_indices = Vec::new();
        let mut scalar_refs: Vec<&ProbeHandle> = Vec::new();
        for (idx, h) in handles.iter().enumerate() {
            if let PyAnyProbeHandle::Scalar(s) = h {
                scalar_indices.push(idx);
                scalar_refs.push(&s.inner);
            }
        }
        if !scalar_refs.is_empty() {
            let tickets = self
                .inner
                .sample_probes(&scalar_refs)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            for (idx, ticket) in scalar_indices.into_iter().zip(tickets) {
                out[idx] = Some(Py::new(py, PyProbeTicket::new(ticket))?.into_any());
            }
        }
        for (idx, h) in handles.iter().enumerate() {
            match h {
                PyAnyProbeHandle::Scalar(_) => {}
                PyAnyProbeHandle::Vector(v) => {
                    let ticket = self
                        .inner
                        .sample_probe(&v.inner)
                        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                    out[idx] = Some(Py::new(py, PyVectorProbeTicket::new(ticket))?.into_any());
                }
                PyAnyProbeHandle::Ntff(n) => {
                    let ticket = self
                        .inner
                        .sample_probe(&n.inner)
                        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                    out[idx] = Some(Py::new(py, PyNtffTicket::new(ticket))?.into_any());
                }
            }
        }
        Ok(out.into_iter().map(Option::unwrap).collect())
    }

    /// Single-probe sampling for scalar, vector, or NTFF handles returning the matching ticket.
    fn sample_probe(
        &mut self,
        py: Python<'_>,
        handle: PyAnyProbeHandle<'_>,
    ) -> PyResult<Py<PyAny>> {
        match handle {
            PyAnyProbeHandle::Scalar(s) => {
                let ticket = self
                    .inner
                    .sample_probe(&s.inner)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                Ok(Py::new(py, PyProbeTicket::new(ticket))?.into_any())
            }
            PyAnyProbeHandle::Vector(v) => {
                let ticket = self
                    .inner
                    .sample_probe(&v.inner)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                Ok(Py::new(py, PyVectorProbeTicket::new(ticket))?.into_any())
            }
            PyAnyProbeHandle::Ntff(n) => {
                let ticket = self
                    .inner
                    .sample_probe(&n.inner)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                Ok(Py::new(py, PyNtffTicket::new(ticket))?.into_any())
            }
        }
    }

    /// Forces a flush / snapshot readback for a single scalar, vector, or NTFF probe handle.
    fn flush_probe(
        &mut self,
        py: Python<'_>,
        handle: PyAnyProbeHandle<'_>,
    ) -> PyResult<Py<PyAny>> {
        match handle {
            PyAnyProbeHandle::Scalar(s) => {
                let ticket = self
                    .inner
                    .flush_probe(&s.inner)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                Ok(Py::new(py, PyProbeTicket::new(ticket))?.into_any())
            }
            PyAnyProbeHandle::Vector(v) => {
                let ticket = self
                    .inner
                    .flush_probe(&v.inner)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                Ok(Py::new(py, PyVectorProbeTicket::new(ticket))?.into_any())
            }
            PyAnyProbeHandle::Ntff(n) => {
                let ticket = self
                    .inner
                    .flush_probe(&n.inner)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                Ok(Py::new(py, PyNtffTicket::new(ticket))?.into_any())
            }
        }
    }

    /// Forces flushes / snapshot readbacks for any mix of scalar, vector, and NTFF probe handles.
    fn flush_probes(
        &mut self,
        py: Python<'_>,
        handles: Vec<PyAnyProbeHandle<'_>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let mut out: Vec<Option<Py<PyAny>>> = (0..handles.len()).map(|_| None).collect();
        let mut scalar_indices = Vec::new();
        let mut scalar_refs: Vec<&ProbeHandle> = Vec::new();
        for (idx, h) in handles.iter().enumerate() {
            if let PyAnyProbeHandle::Scalar(s) = h {
                scalar_indices.push(idx);
                scalar_refs.push(&s.inner);
            }
        }
        if !scalar_refs.is_empty() {
            let tickets = self
                .inner
                .flush_probes(&scalar_refs)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            for (idx, ticket) in scalar_indices.into_iter().zip(tickets) {
                out[idx] = Some(Py::new(py, PyProbeTicket::new(ticket))?.into_any());
            }
        }
        for (idx, h) in handles.iter().enumerate() {
            match h {
                PyAnyProbeHandle::Scalar(_) => {}
                PyAnyProbeHandle::Vector(v) => {
                    let ticket = self
                        .inner
                        .flush_probe(&v.inner)
                        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                    out[idx] = Some(Py::new(py, PyVectorProbeTicket::new(ticket))?.into_any());
                }
                PyAnyProbeHandle::Ntff(n) => {
                    let ticket = self
                        .inner
                        .flush_probe(&n.inner)
                        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                    out[idx] = Some(Py::new(py, PyNtffTicket::new(ticket))?.into_any());
                }
            }
        }
        Ok(out.into_iter().map(Option::unwrap).collect())
    }

    /// Forces partial batch readbacks for all registered probes with buffered samples.
    fn flush_all_probes(&mut self) -> PyResult<Vec<PyProbeTicket>> {
        let tickets = self
            .inner
            .flush_all_probes()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(tickets.into_iter().map(PyProbeTicket::new).collect())
    }

    /// Evaluates the NTFF Huygens far-field integral directly on the GPU from the VRAM DFT
    /// accumulator, returning an async `FarFieldTicket`.
    #[pyo3(signature = (handle, theta_rad, phi_rad, freq_indices = None))]
    fn eval_ntff_far_field(
        &mut self,
        handle: &PyNtffProbeHandle,
        theta_rad: &Bound<'_, PyAny>,
        phi_rad: &Bound<'_, PyAny>,
        freq_indices: Option<Vec<usize>>,
    ) -> PyResult<PyFarFieldTicket> {
        let th = extract_freqs(theta_rad)?;
        let ph = extract_freqs(phi_rad)?;
        let ticket = self
            .inner
            .eval_ntff_far_field(&handle.inner, &th, &ph, freq_indices.as_deref())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyFarFieldTicket::new(ticket))
    }

    /// GPU-accelerated elevation cut at fixed azimuth `phi_rad` spanning `theta in [0, pi]`.
    #[pyo3(signature = (handle, phi_rad, n_theta = 181, freq_indices = None))]
    fn eval_ntff_phi_cut(
        &mut self,
        handle: &PyNtffProbeHandle,
        phi_rad: f64,
        n_theta: usize,
        freq_indices: Option<Vec<usize>>,
    ) -> PyResult<PyFarFieldTicket> {
        let ticket = self
            .inner
            .eval_ntff_phi_cut(&handle.inner, phi_rad, n_theta, freq_indices.as_deref())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyFarFieldTicket::new(ticket))
    }

    /// GPU-accelerated azimuth cut at fixed elevation `theta_rad` spanning `phi in [0, 2*pi]`.
    #[pyo3(signature = (handle, theta_rad, n_phi = 181, freq_indices = None))]
    fn eval_ntff_theta_cut(
        &mut self,
        handle: &PyNtffProbeHandle,
        theta_rad: f64,
        n_phi: usize,
        freq_indices: Option<Vec<usize>>,
    ) -> PyResult<PyFarFieldTicket> {
        let ticket = self
            .inner
            .eval_ntff_theta_cut(&handle.inner, theta_rad, n_phi, freq_indices.as_deref())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyFarFieldTicket::new(ticket))
    }

    /// GPU-accelerated full 360° elevation plane cut at `phi_rad` (and opposite half `phi_rad + pi`).
    #[pyo3(signature = (handle, phi_rad, n_half = 181, freq_indices = None))]
    fn eval_ntff_full_phi_cut(
        &mut self,
        handle: &PyNtffProbeHandle,
        phi_rad: f64,
        n_half: usize,
        freq_indices: Option<Vec<usize>>,
    ) -> PyResult<PyFarFieldTicket> {
        let ticket = self
            .inner
            .eval_ntff_full_phi_cut(&handle.inner, phi_rad, n_half, freq_indices.as_deref())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyFarFieldTicket::new(ticket))
    }

    /// GPU-accelerated full-sphere `(n_theta × n_phi)` far-field grid spanning `theta in [0, pi]`
    /// and `phi in [0, 2*pi]` in row-major `[it * n_phi + ip]` order.
    #[pyo3(signature = (handle, n_theta = 49, n_phi = 97, freq_indices = None))]
    fn eval_ntff_sphere(
        &mut self,
        handle: &PyNtffProbeHandle,
        n_theta: usize,
        n_phi: usize,
        freq_indices: Option<Vec<usize>>,
    ) -> PyResult<PyFarFieldTicket> {
        let ticket = self
            .inner
            .eval_ntff_sphere(&handle.inner, n_theta, n_phi, freq_indices.as_deref())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyFarFieldTicket::new(ticket))
    }

    // --- Stream-ordered runtime field & circuit I/O ---

    /// Stream-ordered host-to-GPU write into a field (`Vx..Iz`) or equivalent-circuit parameter
    /// (`Rx..Lz`), automatically re-baking `alpha`/`beta` or `phi` on GPU in stream order.
    #[pyo3(signature = (data, spec = None, *, field = None, offset = (0, 0, 0), size = None))]
    fn write_data(
        &mut self,
        data: &Bound<'_, PyAny>,
        spec: Option<&PyWriteSpec>,
        field: Option<&str>,
        offset: (usize, usize, usize),
        size: Option<(usize, usize, usize)>,
    ) -> PyResult<()> {
        let write_spec = match spec {
            Some(s) => s.inner,
            None => {
                let f = field.ok_or_else(|| {
                    PyValueError::new_err("Provide either `spec=WriteSpec(...)` or `field=...`")
                })?;
                WriteSpec {
                    field: parse_field_target(f)?,
                    offset: Vector3::new(offset.0, offset.1, offset.2),
                    size: size.map(|sz| Vector3::new(sz.0, sz.1, sz.2)),
                }
            }
        };
        let expected_shape = match write_spec.size {
            Some(sz) => sz.into_ndarray_shape(),
            None => {
                let dst = self.inner.field_data().target_shape(write_spec.field);
                Vector3::new(
                    dst.x.saturating_sub(write_spec.offset.x),
                    dst.y.saturating_sub(write_spec.offset.y),
                    dst.z.saturating_sub(write_spec.offset.z),
                )
                .into_ndarray_shape()
            }
        };
        let arr = extract_array3_f32(data, expected_shape)?;
        self.inner
            .write_data(&arr, write_spec)
            .map_err(fdtd_err_to_py)
    }

    /// Stream-ordered GPU-to-CPU readback of a full field, 3D ROI, or 2D slice, returning an
    /// awaitable `ArrayReadback` ticket.
    #[pyo3(signature = (spec = None, *, field = None, offset = (0, 0, 0), size = None, stride = None, axis = None, index = None))]
    #[allow(clippy::too_many_arguments)]
    fn read_data(
        &mut self,
        spec: Option<&PyReadSpec>,
        field: Option<&str>,
        offset: (usize, usize, usize),
        size: Option<(usize, usize, usize)>,
        stride: Option<&Bound<'_, PyAny>>,
        axis: Option<&str>,
        index: Option<usize>,
    ) -> PyResult<PyArrayReadback> {
        let read_spec = match spec {
            Some(s) => s.inner.clone(),
            None => {
                let f = field.ok_or_else(|| {
                    PyValueError::new_err("Provide either `spec=ReadSpec(...)` or `field=...`")
                })?;
                let target = parse_field_target(f)?;
                if let Some(ax_str) = axis {
                    let ax = parse_axis(ax_str)?;
                    let idx = index.unwrap_or(0);
                    let s2 = parse_stride_2d(stride)?;
                    ReadSpec::slice(target, ax, idx, s2)
                } else {
                    let s3 = parse_stride_3d(stride)?;
                    ReadSpec::subvolume(
                        target,
                        Vector3::new(offset.0, offset.1, offset.2),
                        size.map(|sz| Vector3::new(sz.0, sz.1, sz.2)),
                        Vector3::new(s3[0], s3[1], s3[2]),
                    )
                }
            }
        };
        let pending = self
            .inner
            .read_data(read_spec)
            .map_err(fdtd_err_to_py)?;
        Ok(PyArrayReadback::new(pending))
    }

    // --- Stream control ---

    fn flush(&mut self) {
        self.inner.flush();
    }

    fn record_event(&mut self) -> PyGpuEvent {
        PyGpuEvent::new(self.inner.record_event())
    }

    fn sync(&mut self, py: Python<'_>) -> PyResult<()> {
        let sim = &mut self.inner;
        py.detach(|| sim.sync())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    // --- Visualiser integration ---

    /// Opens the workbench on this simulation zero-copy and blocks until it is closed. Start,
    /// Step and Reset step it with its sources held constant, or are disabled when `read_only`.
    /// `geometry=(scene, discrete, report)` fills the Geometry tab and the 3D scene's geometry
    /// layers, as for `Window`.
    #[pyo3(signature = (
        title = "Python Simulation",
        read_only = false,
        steps_per_frame = 16,
        window_size = (1280.0, 800.0),
        geometry = None
    ))]
    fn inspect(
        &mut self,
        py: Python<'_>,
        title: &str,
        read_only: bool,
        steps_per_frame: usize,
        window_size: (f32, f32),
        geometry: Option<PyGeometry<'_>>,
    ) -> PyResult<()> {
        let geometry = geometry.as_ref().map(|g| scene_geometry(py, g));
        let options = LaunchOptions {
            window_title: title.to_owned(),
            initial_size: Some([window_size.0, window_size.1]),
            steps_per_frame,
            suggested_z_slice: None,
        };
        let ctx = self.inner.context().clone();
        let title_owned = title.to_owned();
        let sim = &mut self.inner;
        py.detach(|| {
            if read_only {
                let fd = sim.field_data();
                remote_workbench::inspect_field_data(&ctx, fd, title_owned, geometry, options)
            } else {
                remote_workbench::inspect_simulation(
                    &ctx,
                    sim,
                    title_owned,
                    false,
                    geometry,
                    options,
                )
            }
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Renders this simulation's live GPU fields into `target` on its stream (100% GPU, no CPU
    /// readback). Chain `target.read_to_cpu(sim.stream())` to copy the image back to CPU.
    fn render(&self, renderer: &Bound<'_, PyAny>, target: &PyRenderTarget) -> PyResult<()> {
        let fd = self.inner.field_data();
        let st = self.inner.stream();
        render_field_data_to_target(&fd, &st, renderer, target)
    }

    /// Opens the workbench on this simulation and blocks until it is closed, calling
    /// `on_step(sim, steps)` whenever Start or Step advances it; an exception pauses playback
    /// and is shown in the toolbar. `geometry` as for `inspect`.
    #[pyo3(signature = (
        on_step,
        title = "Python Simulation",
        steps_per_frame = 16,
        window_size = (1280.0, 800.0),
        geometry = None
    ))]
    fn run_visualiser(
        slf: &Bound<'_, Self>,
        on_step: Py<PyAny>,
        title: &str,
        steps_per_frame: usize,
        window_size: (f32, f32),
        geometry: Option<PyGeometry<'_>>,
    ) -> PyResult<()> {
        let options = LaunchOptions {
            window_title: title.to_owned(),
            initial_size: Some([window_size.0, window_size.1]),
            steps_per_frame,
            suggested_z_slice: None,
        };

        let ctx = slf.borrow().inner.context().clone();
        let py_sim = slf.clone().unbind();
        let mut driver = PyCallbackDriver::new(slf.py(), title.to_owned(), py_sim, on_step);
        if let Some(g) = &geometry {
            driver = driver
                .with_scene_geometry(scene_geometry(slf.py(), g))
                .map_err(PyValueError::new_err)?;
        }
        remote_workbench::launch_driver(&ctx, driver, options)
            .map(|_| ())
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }
}

#[derive(FromPyObject)]
enum PyAnyProbeSpec<'py> {
    Scalar(PyRef<'py, PyProbeSpec>),
    Vector(PyRef<'py, PyVectorProbeSpec>),
    Ntff(PyRef<'py, PyNtffProbeSpec>),
}

#[derive(FromPyObject)]
enum PyAnyProbeHandle<'py> {
    Scalar(PyRef<'py, PyProbeHandle>),
    Vector(PyRef<'py, PyVectorProbeHandle>),
    Ntff(PyRef<'py, PyNtffProbeHandle>),
}

fn missing_feature(id: &scene::PySceneId) -> PyErr {
    pyo3::exceptions::PyKeyError::new_err(format!(
        "this simulation has no {}: was it baked from the scene that declared it?",
        id.inner
    ))
}

/// RAII profiler session guard exposed to Python as a context manager (`with ec_fdtd.profile_session("run"):`).
///
/// Marks a named stretch of work in the process-wide profiler. When the profiler is in
/// "Only during runs" mode (the default), recording starts when the session is created and stops
/// when it exits (or `.stop()` / `.close()` is called). Works with or without a `Window`.
#[pyclass(name = "ProfileSession", module = "ec_fdtd._ec_fdtd")]
pub struct PyProfileSession {
    name: String,
    session: Option<gpu_common::profiler::ProfileSession>,
}

#[pymethods]
impl PyProfileSession {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[getter]
    fn active(&self) -> bool {
        self.session.is_some()
    }

    /// Ends the profiler session immediately. Idempotent.
    fn stop(&mut self) {
        self.session = None;
    }

    /// Alias for [`Self::stop`].
    fn close(&mut self) {
        self.stop();
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) {
        self.stop();
    }
}

/// Starts a named profiler session and returns a context manager that stops it on exit.
///
/// Use `with ec_fdtd.profile_session("my_run"):` around your simulation stepping loop so the
/// profiler records only the run and stops automatically when the loop exits.
#[pyfunction]
#[pyo3(signature = (name = "python"))]
fn profile_session(name: &str) -> PyProfileSession {
    PyProfileSession {
        name: name.to_owned(),
        session: Some(gpu_common::profiler::session(name.to_owned())),
    }
}

#[pymodule]
fn _ec_fdtd(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyProfileSession>()?;
    m.add_function(wrap_pyfunction!(profile_session, m)?)?;
    m.add_class::<PyGpuContext>()?;
    m.add_class::<PyGpuStream>()?;
    m.add_class::<PyGpuEvent>()?;
    m.add_class::<PyFieldData>()?;
    m.add_class::<PyDiscreteScene>()?;
    m.add_class::<PySourceHandle>()?;
    m.add_class::<PyProbeHandle>()?;
    m.add_class::<PyVectorProbeHandle>()?;
    m.add_class::<PyProbeSpec>()?;
    m.add_class::<PyVectorProbeSpec>()?;
    m.add_class::<PyNtffProbeSpec>()?;
    m.add_class::<PyNtffProbeHandle>()?;
    m.add_class::<PyNtffTicket>()?;
    m.add_class::<PyNtffSurfaceData>()?;
    m.add_class::<PyFacePhasors>()?;
    m.add_class::<PyFarFieldResult>()?;
    m.add_class::<PyFarFieldTicket>()?;
    m.add_class::<PyPortProbe>()?;
    m.add_class::<PyProbeTicket>()?;
    m.add_class::<PyVectorProbeTicket>()?;
    m.add_class::<PyWriteSpec>()?;
    m.add_class::<PyReadSpec>()?;
    m.add_class::<PyCamera3D>()?;
    m.add_class::<PyVolumeRenderer>()?;
    m.add_class::<PySliceRenderer>()?;
    m.add_class::<PyLobeRenderer>()?;
    m.add_class::<PyOverlayRenderer>()?;
    m.add_class::<PyRenderTarget>()?;
    m.add_class::<PyImageReadback>()?;
    m.add_class::<PyArrayReadback>()?;
    m.add_class::<PyStreamFrame>()?;
    m.add_class::<PyStreamFrameReadback>()?;
    m.add_class::<PyFieldStreamer>()?;
    m.add_class::<PyWindow>()?;
    m.add_class::<PySimulation>()?;
    m.add_class::<scene::PySceneId>()?;
    m.add_class::<scene::PyMaterial>()?;
    m.add_class::<scene::PyShape>()?;
    m.add_class::<scene::PyContinuousScene>()?;
    m.add_class::<scene::PyMesher>()?;
    m.add_class::<scene::PyMeshGrid>()?;
    m.add_class::<scene::PyMeshReport>()?;
    m.add_class::<scene::PyScaledProbe>()?;
    m.add_class::<scene::PyLumpedPort>()?;
    m.add("AIR_EPSILON_R", AIR_EPSILON_R)?;
    m.add("FR4_EPSILON_R", FR4_EPSILON_R)?;
    m.add("VACUUM_MU_R", VACUUM_MU_R)?;
    m.add("COPPER_SIGMA", COPPER_SIGMA)?;
    m.add("DEFAULT_COURANT_NUMBER", DEFAULT_COURANT_NUMBER)?;
    m.add("DEFAULT_PROBE_BATCH_SIZE", DEFAULT_PROBE_BATCH_SIZE)?;
    m.add("DEFAULT_PROBE_RING_SLOTS", DEFAULT_PROBE_RING_SLOTS)?;
    Ok(())
}
