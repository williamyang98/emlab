use cgmath::Vector3;
use ec_fdtd_3d::{FarFieldResult, FieldData, RenderTarget, RgbaImage};
use gpu_common::{GpuReadback, GpuStream, primitives::Axis3D};
use numpy::{IntoPyArray, PyArray3};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
};
use visualise_running::visualiser_ui::{
    camera::Camera3D,
    ec_fdtd_3d_viewer::Quantity,
    layers::{Lobe3DLayer, OverlayLayer, Slice3DLayer, VolumeLayer},
    lobe_viewer::{LobeScaleMode, RadiationPattern3DData},
    overlays::SceneOverlay,
};

use crate::{
    PyFieldData, PyGpuContext, PyGpuStream, PySimulation, ntff::PyFarFieldResult, parse::parse_axis,
};

pub(crate) fn parse_quantity(s: &str) -> PyResult<Quantity> {
    match s.trim().to_ascii_lowercase().as_str() {
        "voltage" | "v" | "e" => Ok(Quantity::Voltage),
        "face_current" | "facecurrent" | "i_face" | "h" => Ok(Quantity::FaceCurrent),
        "edge_current" | "edgecurrent" | "i_edge" | "j" => Ok(Quantity::EdgeCurrent),
        "epsilon_r" | "eps_r" | "permittivity" => Ok(Quantity::EpsilonR),
        "sigma_k" | "sigma" | "conductivity" => Ok(Quantity::SigmaK),
        "mu_r" | "permeability" => Ok(Quantity::MuR),
        other => Err(PyValueError::new_err(format!(
            "Invalid quantity '{other}'; expected one of 'voltage', 'face_current', 'edge_current', 'epsilon_r', 'sigma_k', 'mu_r'"
        ))),
    }
}

pub(crate) fn quantity_name(q: Quantity) -> &'static str {
    match q {
        Quantity::Voltage => "voltage",
        Quantity::FaceCurrent => "face_current",
        Quantity::EdgeCurrent => "edge_current",
        Quantity::EpsilonR => "epsilon_r",
        Quantity::SigmaK => "sigma_k",
        Quantity::MuR => "mu_r",
    }
}

pub(crate) fn axis_name(a: Axis3D) -> &'static str {
    match a {
        Axis3D::X => "x",
        Axis3D::Y => "y",
        Axis3D::Z => "z",
    }
}

fn check_finite_f32(val: f32, name: &str) -> PyResult<f32> {
    if !val.is_finite() {
        return Err(PyValueError::new_err(format!("{name} must be finite")));
    }
    Ok(val)
}

fn check_vec3_finite(v: (f32, f32, f32), name: &str) -> PyResult<[f32; 3]> {
    if !v.0.is_finite() || !v.1.is_finite() || !v.2.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{name} entries must all be finite (got {v:?})"
        )));
    }
    Ok([v.0, v.1, v.2])
}

fn check_rgba(v: (f32, f32, f32, f32), name: &str) -> PyResult<[f32; 4]> {
    if !v.0.is_finite() || !v.1.is_finite() || !v.2.is_finite() || !v.3.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{name} entries must all be finite (got {v:?})"
        )));
    }
    Ok([v.0, v.1, v.2, v.3])
}

fn parse_lobe_scale_mode(s: &str) -> PyResult<LobeScaleMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "db" | "dbi" | "decibel" => Ok(LobeScaleMode::Decibel),
        "lin" | "linear" | "linear_power" => Ok(LobeScaleMode::LinearPower),
        other => Err(PyValueError::new_err(format!(
            "Invalid lobe scale mode '{other}'; expected 'dbi' or 'linear'"
        ))),
    }
}

fn lobe_scale_mode_name(m: LobeScaleMode) -> &'static str {
    match m {
        LobeScaleMode::Decibel => "dbi",
        LobeScaleMode::LinearPower => "linear",
    }
}

fn resolve_camera(py: Python<'_>, camera: Option<Py<PyCamera3D>>) -> PyResult<Py<PyCamera3D>> {
    match camera {
        Some(cam) => Ok(cam),
        None => Py::new(
            py,
            PyCamera3D {
                inner: Camera3D::default(),
            },
        ),
    }
}

/// Non-blocking GPU-to-CPU handle for an offscreen RGBA8 frame (`(height, width, 4)` `uint8`).
///
/// Directly awaitable in `asyncio` (`await target.read_to_cpu(stream)`) and deadlock-free
/// (waiting or awaiting automatically flushes the originating `GpuStream` if still encoded).
#[pyclass(name = "ImageReadback", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyImageReadback {
    pending: Option<GpuReadback<RgbaImage>>,
}

impl PyImageReadback {
    pub(crate) fn new(pending: GpuReadback<RgbaImage>) -> Self {
        Self {
            pending: Some(pending),
        }
    }
}

#[pymethods]
impl PyImageReadback {
    #[getter]
    fn is_consumed(&self) -> bool {
        self.pending.is_none()
    }

    fn try_take<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray3<u8>>>> {
        let Some(p) = self.pending.as_mut() else {
            return Ok(None);
        };
        match p.try_take() {
            Ok(Some(img)) => {
                self.pending = None;
                Ok(Some(img.into_array3().into_pyarray(py)))
            }
            Ok(None) => Ok(None),
            Err(err) => {
                self.pending = None;
                Err(PyRuntimeError::new_err(err.to_string()))
            }
        }
    }

    fn on_ready(&self, callback: Py<PyAny>) -> PyResult<()> {
        let Some(p) = self.pending.as_ref() else {
            return Err(PyRuntimeError::new_err("ImageReadback was already consumed"));
        };
        p.on_ready(move || {
            Python::attach(|py| {
                let _ = callback.call0(py);
            });
        });
        Ok(())
    }

    fn wait<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let Some(p) = self.pending.take() else {
            return Err(PyRuntimeError::new_err("ImageReadback was already consumed"));
        };
        let img = py
            .detach(move || p.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(img.into_array3().into_pyarray(py))
    }

    fn __await__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helpers = py.import("ec_fdtd.async_helpers")?;
        let coro = helpers.call_method1("_await_readback", (slf,))?;
        Ok(coro.call_method0("__await__")?.unbind())
    }
}

pub(crate) fn extract_field_data_and_stream(
    target: &Bound<'_, PyAny>,
    stream: Option<&PyGpuStream>,
) -> PyResult<(FieldData, GpuStream)> {
    if let Ok(sim) = target.extract::<PyRef<'_, PySimulation>>() {
        let fd = sim.sim().field_data();
        let st = match stream {
            Some(s) => s.inner.clone(),
            None => sim.sim().stream(),
        };
        return Ok((fd, st));
    }
    if let Ok(fd) = target.extract::<PyRef<'_, PyFieldData>>() {
        let Some(s) = stream else {
            return Err(PyValueError::new_err(
                "Passing FieldData requires an explicit `stream=GpuStream` argument",
            ));
        };
        return Ok((fd.inner.clone(), s.inner.clone()));
    }
    Err(PyTypeError::new_err(
        "Expected a Simulation or FieldData instance",
    ))
}

/// Reusable GPU 2D RGBA8 render target that composes with `sim.render(renderer, target)` /
/// `field_data.render(stream, renderer, target)`, explicit `target.clear(stream, color)`, and
/// stream-ordered CPU readback via `target.read_to_cpu(stream)`.
#[pyclass(name = "RenderTarget", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyRenderTarget {
    pub(crate) inner: RenderTarget,
}

#[pymethods]
impl PyRenderTarget {
    #[new]
    #[pyo3(signature = (context, width = 640, height = 480))]
    fn new(context: &PyGpuContext, width: u32, height: u32) -> PyResult<Self> {
        let inner =
            RenderTarget::rgba8(&context.inner, width, height).map_err(crate::fdtd_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn size(&self) -> (u32, u32) {
        (self.inner.width(), self.inner.height())
    }

    #[getter]
    fn width(&self) -> u32 {
        self.inner.width()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    fn resize(&mut self, width: u32, height: u32) -> PyResult<()> {
        self.inner
            .resize(width, height)
            .map_err(crate::fdtd_err_to_py)
    }

    /// Enqueues a stream-ordered clear of this render target to `color` (`(r, g, b, a)` in `0..1`).
    #[pyo3(signature = (stream, color = (0.02, 0.03, 0.06, 1.0)))]
    fn clear(&self, stream: &PyGpuStream, color: (f32, f32, f32, f32)) -> PyResult<()> {
        let rgba = check_rgba(color, "color")?;
        self.inner.clear(&stream.inner, rgba);
        Ok(())
    }

    /// Enqueues a stream-ordered GPU-to-CPU RGBA8 readback onto `stream`, returning an awaitable
    /// `ImageReadback` (`await target.read_to_cpu(stream)` or `.wait()`).
    fn read_to_cpu(&self, stream: &PyGpuStream) -> PyResult<PyImageReadback> {
        let rb = self
            .inner
            .read_to_cpu(&stream.inner)
            .map_err(crate::fdtd_err_to_py)?;
        Ok(PyImageReadback::new(rb))
    }
}

pub(crate) fn far_field_to_pattern_3d(
    ff: &FarFieldResult,
    n_theta: usize,
    n_phi: usize,
    freq_idx: usize,
    title: Option<String>,
    origin: Option<(f32, f32, f32)>,
) -> PyResult<RadiationPattern3DData> {
    if n_theta < 2 || n_phi < 3 {
        return Err(PyValueError::new_err(
            "n_theta must be >= 2 and n_phi must be >= 3",
        ));
    }
    if freq_idx >= ff.freqs_hz.len() {
        return Err(PyValueError::new_err(format!(
            "freq_idx {freq_idx} out of bounds for {} frequencies",
            ff.freqs_hz.len()
        )));
    }
    let na = n_theta * n_phi;
    let total_angles = ff.theta_rad.len();
    if total_angles != na {
        return Err(PyValueError::new_err(format!(
            "FarFieldResult has {total_angles} angles, expected n_theta * n_phi = {na}"
        )));
    }
    let start = freq_idx * na;
    let end = start + na;
    if end > ff.directivity_dbi.len() {
        return Err(PyValueError::new_err(
            "FarFieldResult directivity_dbi buffer shorter than expected",
        ));
    }
    let freq_hz = ff.freqs_hz[freq_idx];
    let theta_rad: Vec<f64> = (0..n_theta)
        .map(|it| std::f64::consts::PI * (it as f64) / ((n_theta - 1) as f64))
        .collect();
    let phi_rad: Vec<f64> = (0..n_phi)
        .map(|ip| 2.0 * std::f64::consts::PI * (ip as f64) / ((n_phi - 1) as f64))
        .collect();
    Ok(RadiationPattern3DData {
        title: title.unwrap_or_else(|| format!("3D Radiation Lobe @ {:.2} GHz", freq_hz * 1e-9)),
        freq_hz,
        n_theta,
        n_phi,
        theta_rad,
        phi_rad,
        directivity_dbi: ff.directivity_dbi[start..end].to_vec(),
        radiated_power_w: ff.radiated_power.get(freq_idx).copied().unwrap_or(0.0),
        origin: origin.map(|o| check_vec3_finite(o, "origin")).transpose()?,
    })
}

/// Shared 3D orbit camera passed by reference to `VolumeRenderer`, `SliceRenderer`,
/// `LobeRenderer`, and `OverlayRenderer`.
///
/// Mutating a `Camera3D` instance (e.g. `cam.yaw += 0.02`) automatically updates every renderer
/// holding a reference to it; call `cam.copy()` to create an independent camera.
#[pyclass(name = "Camera3D", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyCamera3D {
    pub(crate) inner: Camera3D,
}

#[pymethods]
impl PyCamera3D {
    #[new]
    #[pyo3(signature = (
        target = (0.0, 0.0, 0.0),
        yaw = 0.7,
        pitch = 0.45,
        distance = 50.0,
        fov_deg = 45.0,
    ))]
    fn new(
        target: (f32, f32, f32),
        yaw: f32,
        pitch: f32,
        distance: f32,
        fov_deg: f32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Camera3D {
                target: check_vec3_finite(target, "target")?,
                yaw: check_finite_f32(yaw, "yaw")?,
                pitch: check_finite_f32(pitch, "pitch")?,
                distance: check_finite_f32(distance, "distance")?,
                fov_deg: check_finite_f32(fov_deg, "fov_deg")?,
            },
        })
    }

    #[staticmethod]
    fn fit_to_grid(grid_size: (usize, usize, usize)) -> Self {
        Self {
            inner: Camera3D::fit_to_grid(Vector3::new(grid_size.0, grid_size.1, grid_size.2)),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (grid_size, slice_axis = "z", slice_index = 0, aspect = 1.0, fov_deg = 45.0))]
    fn fit_slice(
        grid_size: (usize, usize, usize),
        slice_axis: &str,
        slice_index: usize,
        aspect: f32,
        fov_deg: f32,
    ) -> PyResult<Self> {
        let ax = parse_axis(slice_axis)?;
        Ok(Self {
            inner: Camera3D::fit_slice(
                Vector3::new(grid_size.0, grid_size.1, grid_size.2),
                ax,
                slice_index,
                check_finite_f32(aspect, "aspect")?,
                check_finite_f32(fov_deg, "fov_deg")?,
            ),
        })
    }

    fn fit_in_place(&mut self, grid_size: (usize, usize, usize)) {
        self.inner
            .fit_in_place(Vector3::new(grid_size.0, grid_size.1, grid_size.2));
    }

    fn look_at(&mut self, position: (f32, f32, f32), target: (f32, f32, f32)) -> PyResult<()> {
        let p = check_vec3_finite(position, "position")?;
        let t = check_vec3_finite(target, "target")?;
        if !self.inner.look_at(p, t) {
            return Err(PyValueError::new_err(
                "position and target must not be identical",
            ));
        }
        Ok(())
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    #[getter]
    fn target(&self) -> (f32, f32, f32) {
        (
            self.inner.target[0],
            self.inner.target[1],
            self.inner.target[2],
        )
    }
    #[setter]
    fn set_target(&mut self, v: (f32, f32, f32)) -> PyResult<()> {
        self.inner.target = check_vec3_finite(v, "target")?;
        Ok(())
    }

    #[getter]
    fn yaw(&self) -> f32 {
        self.inner.yaw
    }
    #[setter]
    fn set_yaw(&mut self, v: f32) -> PyResult<()> {
        self.inner.yaw = check_finite_f32(v, "yaw")?;
        Ok(())
    }

    #[getter]
    fn pitch(&self) -> f32 {
        self.inner.pitch
    }
    #[setter]
    fn set_pitch(&mut self, v: f32) -> PyResult<()> {
        self.inner.pitch = check_finite_f32(v, "pitch")?;
        Ok(())
    }

    #[getter]
    fn distance(&self) -> f32 {
        self.inner.distance
    }
    #[setter]
    fn set_distance(&mut self, v: f32) -> PyResult<()> {
        self.inner.distance = check_finite_f32(v, "distance")?;
        Ok(())
    }

    #[getter]
    fn fov_deg(&self) -> f32 {
        self.inner.fov_deg
    }
    #[setter]
    fn set_fov_deg(&mut self, v: f32) -> PyResult<()> {
        self.inner.fov_deg = check_finite_f32(v, "fov_deg")?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "Camera3D(target=({:.2}, {:.2}, {:.2}), yaw={:.3}, pitch={:.3}, distance={:.2}, fov_deg={:.1})",
            self.inner.target[0],
            self.inner.target[1],
            self.inner.target[2],
            self.inner.yaw,
            self.inner.pitch,
            self.inner.distance,
            self.inner.fov_deg,
        )
    }
}

/// Composable 3D ray-marched field volume renderer (`sim.render(renderer, target)`).
#[pyclass(name = "VolumeRenderer", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyVolumeRenderer {
    pub(crate) camera: Py<PyCamera3D>,
    pub(crate) inner: VolumeLayer,
}

#[pymethods]
impl PyVolumeRenderer {
    #[new]
    #[pyo3(signature = (
        camera = None,
        quantity = "voltage",
        axis = "z",
        scale_db = 0.0,
        density = 0.1,
        max_steps = None,
        clip_min = (0.0, 0.0, 0.0),
        clip_max = (1.0, 1.0, 1.0),
        show_bounds = true,
        opacity = 1.0,
        visible = true,
        clear_color = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        camera: Option<Py<PyCamera3D>>,
        quantity: &str,
        axis: &str,
        scale_db: f32,
        density: f32,
        max_steps: Option<usize>,
        clip_min: (f32, f32, f32),
        clip_max: (f32, f32, f32),
        show_bounds: bool,
        opacity: f32,
        visible: bool,
        clear_color: Option<(f32, f32, f32, f32)>,
    ) -> PyResult<Self> {
        let cam = resolve_camera(py, camera)?;
        let mut inner = VolumeLayer::default();
        inner.quantity = parse_quantity(quantity)?;
        inner.axis = parse_axis(axis)?;
        inner.scale_db = check_finite_f32(scale_db, "scale_db")?;
        inner.density = check_finite_f32(density, "density")?;
        inner.max_steps = max_steps;
        inner.clip_min = check_vec3_finite(clip_min, "clip_min")?;
        inner.clip_max = check_vec3_finite(clip_max, "clip_max")?;
        inner.show_bounds = show_bounds;
        inner.opacity = check_finite_f32(opacity, "opacity")?.clamp(0.0, 1.0);
        inner.visible = visible;
        inner.clear_color = clear_color
            .map(|c| check_rgba(c, "clear_color"))
            .transpose()?;
        Ok(Self { camera: cam, inner })
    }

    #[getter]
    fn camera(&self, py: Python<'_>) -> Py<PyCamera3D> {
        self.camera.clone_ref(py)
    }
    #[setter]
    fn set_camera(&mut self, c: Py<PyCamera3D>) {
        self.camera = c;
    }

    #[getter]
    fn visible(&self) -> bool {
        self.inner.visible
    }
    #[setter]
    fn set_visible(&mut self, v: bool) {
        self.inner.visible = v;
    }

    #[getter]
    fn opacity(&self) -> f32 {
        self.inner.opacity
    }
    #[setter]
    fn set_opacity(&mut self, v: f32) -> PyResult<()> {
        self.inner.opacity = check_finite_f32(v, "opacity")?.clamp(0.0, 1.0);
        Ok(())
    }

    #[getter]
    fn quantity(&self) -> &'static str {
        quantity_name(self.inner.quantity)
    }
    #[setter]
    fn set_quantity(&mut self, val: &str) -> PyResult<()> {
        self.inner.quantity = parse_quantity(val)?;
        Ok(())
    }

    #[getter]
    fn axis(&self) -> &'static str {
        axis_name(self.inner.axis)
    }
    #[setter]
    fn set_axis(&mut self, val: &str) -> PyResult<()> {
        self.inner.axis = parse_axis(val)?;
        Ok(())
    }

    #[getter]
    fn scale_db(&self) -> f32 {
        self.inner.scale_db
    }
    #[setter]
    fn set_scale_db(&mut self, val: f32) -> PyResult<()> {
        self.inner.scale_db = check_finite_f32(val, "scale_db")?;
        Ok(())
    }

    #[getter]
    fn density(&self) -> f32 {
        self.inner.density
    }
    #[setter]
    fn set_density(&mut self, val: f32) -> PyResult<()> {
        self.inner.density = check_finite_f32(val, "density")?;
        Ok(())
    }

    #[getter]
    fn max_steps(&self) -> Option<usize> {
        self.inner.max_steps
    }
    #[setter]
    fn set_max_steps(&mut self, val: Option<usize>) {
        self.inner.max_steps = val;
    }

    #[getter]
    fn clip_min(&self) -> (f32, f32, f32) {
        let c = self.inner.clip_min;
        (c[0], c[1], c[2])
    }
    #[setter]
    fn set_clip_min(&mut self, val: (f32, f32, f32)) -> PyResult<()> {
        self.inner.clip_min = check_vec3_finite(val, "clip_min")?;
        Ok(())
    }

    #[getter]
    fn clip_max(&self) -> (f32, f32, f32) {
        let c = self.inner.clip_max;
        (c[0], c[1], c[2])
    }
    #[setter]
    fn set_clip_max(&mut self, val: (f32, f32, f32)) -> PyResult<()> {
        self.inner.clip_max = check_vec3_finite(val, "clip_max")?;
        Ok(())
    }

    #[getter]
    fn show_bounds(&self) -> bool {
        self.inner.show_bounds
    }
    #[setter]
    fn set_show_bounds(&mut self, val: bool) {
        self.inner.show_bounds = val;
    }

    #[getter]
    fn clear_color(&self) -> Option<(f32, f32, f32, f32)> {
        self.inner.clear_color.map(|c| (c[0], c[1], c[2], c[3]))
    }
    #[setter]
    fn set_clear_color(&mut self, c: Option<(f32, f32, f32, f32)>) -> PyResult<()> {
        self.inner.clear_color = c.map(|v| check_rgba(v, "clear_color")).transpose()?;
        Ok(())
    }
}

/// Composable 3D / head-on 2D axis-aligned field slice renderer (`sim.render(renderer, target)`).
///
/// Copies only the single active 2D slice plane along X, Y, or Z. Use `xray_transparency=True`
/// to composite over a 3D volume, or `xray_transparency=False` with `Camera3D.fit_slice(...)`
/// for a flat head-on 2D slice view.
#[pyclass(name = "SliceRenderer", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PySliceRenderer {
    pub(crate) camera: Py<PyCamera3D>,
    pub(crate) inner: Slice3DLayer,
}

#[pymethods]
impl PySliceRenderer {
    #[new]
    #[pyo3(signature = (
        camera = None,
        slice_axis = "z",
        slice_index = 0,
        quantity = "voltage",
        field_axis = "z",
        scale_db = 0.0,
        opacity = 0.75,
        visible = true,
        xray_transparency = true,
        show_border = true,
        clear_color = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        camera: Option<Py<PyCamera3D>>,
        slice_axis: &str,
        slice_index: usize,
        quantity: &str,
        field_axis: &str,
        scale_db: f32,
        opacity: f32,
        visible: bool,
        xray_transparency: bool,
        show_border: bool,
        clear_color: Option<(f32, f32, f32, f32)>,
    ) -> PyResult<Self> {
        let cam = resolve_camera(py, camera)?;
        let mut inner = Slice3DLayer::default();
        inner.slice_axis = parse_axis(slice_axis)?;
        inner.slice_index = slice_index;
        inner.quantity = parse_quantity(quantity)?;
        inner.field_axis = parse_axis(field_axis)?;
        inner.scale_db = check_finite_f32(scale_db, "scale_db")?;
        inner.opacity = check_finite_f32(opacity, "opacity")?.clamp(0.0, 1.0);
        inner.visible = visible;
        inner.xray_transparency = xray_transparency;
        inner.show_border = show_border;
        inner.clear_color = clear_color
            .map(|c| check_rgba(c, "clear_color"))
            .transpose()?;
        Ok(Self { camera: cam, inner })
    }

    #[getter]
    fn camera(&self, py: Python<'_>) -> Py<PyCamera3D> {
        self.camera.clone_ref(py)
    }
    #[setter]
    fn set_camera(&mut self, c: Py<PyCamera3D>) {
        self.camera = c;
    }

    #[getter]
    fn visible(&self) -> bool {
        self.inner.visible
    }
    #[setter]
    fn set_visible(&mut self, v: bool) {
        self.inner.visible = v;
    }

    #[getter]
    fn opacity(&self) -> f32 {
        self.inner.opacity
    }
    #[setter]
    fn set_opacity(&mut self, v: f32) -> PyResult<()> {
        self.inner.opacity = check_finite_f32(v, "opacity")?.clamp(0.0, 1.0);
        Ok(())
    }

    #[getter]
    fn slice_axis(&self) -> &'static str {
        axis_name(self.inner.slice_axis)
    }
    #[setter]
    fn set_slice_axis(&mut self, val: &str) -> PyResult<()> {
        self.inner.slice_axis = parse_axis(val)?;
        Ok(())
    }

    #[getter]
    fn slice_index(&self) -> usize {
        self.inner.slice_index
    }
    #[setter]
    fn set_slice_index(&mut self, idx: usize) {
        self.inner.slice_index = idx;
    }

    #[getter]
    fn quantity(&self) -> &'static str {
        quantity_name(self.inner.quantity)
    }
    #[setter]
    fn set_quantity(&mut self, val: &str) -> PyResult<()> {
        self.inner.quantity = parse_quantity(val)?;
        Ok(())
    }

    #[getter]
    fn field_axis(&self) -> &'static str {
        axis_name(self.inner.field_axis)
    }
    #[setter]
    fn set_field_axis(&mut self, val: &str) -> PyResult<()> {
        self.inner.field_axis = parse_axis(val)?;
        Ok(())
    }

    #[getter]
    fn scale_db(&self) -> f32 {
        self.inner.scale_db
    }
    #[setter]
    fn set_scale_db(&mut self, val: f32) -> PyResult<()> {
        self.inner.scale_db = check_finite_f32(val, "scale_db")?;
        Ok(())
    }

    #[getter]
    fn xray_transparency(&self) -> bool {
        self.inner.xray_transparency
    }
    #[setter]
    fn set_xray_transparency(&mut self, val: bool) {
        self.inner.xray_transparency = val;
    }

    #[getter]
    fn show_border(&self) -> bool {
        self.inner.show_border
    }
    #[setter]
    fn set_show_border(&mut self, val: bool) {
        self.inner.show_border = val;
    }

    #[getter]
    fn clear_color(&self) -> Option<(f32, f32, f32, f32)> {
        self.inner.clear_color.map(|c| (c[0], c[1], c[2], c[3]))
    }
    #[setter]
    fn set_clear_color(&mut self, c: Option<(f32, f32, f32, f32)>) -> PyResult<()> {
        self.inner.clear_color = c.map(|v| check_rgba(v, "clear_color")).transpose()?;
        Ok(())
    }
}

/// Composable hardware-depth-buffered 3D radiation lobe renderer (`sim.render(renderer, target)`).
#[pyclass(name = "LobeRenderer", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyLobeRenderer {
    pub(crate) camera: Py<PyCamera3D>,
    pub(crate) inner: Lobe3DLayer,
}

#[pymethods]
impl PyLobeRenderer {
    #[new]
    #[pyo3(signature = (
        camera = None,
        opacity = 0.60,
        size_scale = 0.90,
        scale_mode = "dbi",
        dynamic_range_db = 35.0,
        show_contours = true,
        contour_step_db = 3.0,
        visible = true,
        clear_color = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        camera: Option<Py<PyCamera3D>>,
        opacity: f32,
        size_scale: f32,
        scale_mode: &str,
        dynamic_range_db: f64,
        show_contours: bool,
        contour_step_db: f32,
        visible: bool,
        clear_color: Option<(f32, f32, f32, f32)>,
    ) -> PyResult<Self> {
        let cam = resolve_camera(py, camera)?;
        let mut inner = Lobe3DLayer::default();
        inner.opacity = check_finite_f32(opacity, "opacity")?.clamp(0.0, 1.0);
        inner.size_scale = check_finite_f32(size_scale, "size_scale")?;
        inner.scale_mode = parse_lobe_scale_mode(scale_mode)?;
        inner.dynamic_range_db = dynamic_range_db;
        inner.show_contours = show_contours;
        inner.contour_step_db = check_finite_f32(contour_step_db, "contour_step_db")?;
        inner.visible = visible;
        inner.clear_color = clear_color
            .map(|c| check_rgba(c, "clear_color"))
            .transpose()?;
        Ok(Self { camera: cam, inner })
    }

    #[pyo3(signature = (far_field, n_theta, n_phi, freq_idx = 0, title = None, origin = None))]
    fn set_pattern(
        &mut self,
        far_field: Option<&PyFarFieldResult>,
        n_theta: usize,
        n_phi: usize,
        freq_idx: usize,
        title: Option<String>,
        origin: Option<(f32, f32, f32)>,
    ) -> PyResult<()> {
        let pat = match far_field {
            Some(ff) => Some(far_field_to_pattern_3d(
                &ff.inner, n_theta, n_phi, freq_idx, title, origin,
            )?),
            None => None,
        };
        self.inner.set_pattern(pat);
        Ok(())
    }

    #[getter]
    fn colorbar_range(&self) -> Option<(f64, f64, f64)> {
        self.inner.colorbar_range()
    }

    #[getter]
    fn camera(&self, py: Python<'_>) -> Py<PyCamera3D> {
        self.camera.clone_ref(py)
    }
    #[setter]
    fn set_camera(&mut self, c: Py<PyCamera3D>) {
        self.camera = c;
    }

    #[getter]
    fn visible(&self) -> bool {
        self.inner.visible
    }
    #[setter]
    fn set_visible(&mut self, v: bool) {
        self.inner.visible = v;
    }

    #[getter]
    fn opacity(&self) -> f32 {
        self.inner.opacity
    }
    #[setter]
    fn set_opacity(&mut self, v: f32) -> PyResult<()> {
        self.inner.opacity = check_finite_f32(v, "opacity")?.clamp(0.0, 1.0);
        Ok(())
    }

    #[getter]
    fn size_scale(&self) -> f32 {
        self.inner.size_scale
    }
    #[setter]
    fn set_size_scale(&mut self, v: f32) -> PyResult<()> {
        self.inner.size_scale = check_finite_f32(v, "size_scale")?;
        Ok(())
    }

    #[getter]
    fn scale_mode(&self) -> &'static str {
        lobe_scale_mode_name(self.inner.scale_mode)
    }
    #[setter]
    fn set_scale_mode(&mut self, v: &str) -> PyResult<()> {
        self.inner.scale_mode = parse_lobe_scale_mode(v)?;
        Ok(())
    }

    #[getter]
    fn dynamic_range_db(&self) -> f64 {
        self.inner.dynamic_range_db
    }
    #[setter]
    fn set_dynamic_range_db(&mut self, v: f64) {
        self.inner.dynamic_range_db = v;
    }

    #[getter]
    fn show_contours(&self) -> bool {
        self.inner.show_contours
    }
    #[setter]
    fn set_show_contours(&mut self, v: bool) {
        self.inner.show_contours = v;
    }

    #[getter]
    fn contour_step_db(&self) -> f32 {
        self.inner.contour_step_db
    }
    #[setter]
    fn set_contour_step_db(&mut self, v: f32) -> PyResult<()> {
        self.inner.contour_step_db = check_finite_f32(v, "contour_step_db")?;
        Ok(())
    }

    #[getter]
    fn clear_color(&self) -> Option<(f32, f32, f32, f32)> {
        self.inner.clear_color.map(|c| (c[0], c[1], c[2], c[3]))
    }
    #[setter]
    fn set_clear_color(&mut self, c: Option<(f32, f32, f32, f32)>) -> PyResult<()> {
        self.inner.clear_color = c.map(|v| check_rgba(v, "clear_color")).transpose()?;
        Ok(())
    }
}

/// Composable headless `egui` overlay renderer (PECs, lumped RLC, sources, probes, CPML,
/// labels, and optional dBi colorbar legend).
#[pyclass(name = "OverlayRenderer", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyOverlayRenderer {
    pub(crate) camera: Py<PyCamera3D>,
    pub(crate) inner: OverlayLayer,
}

#[pymethods]
impl PyOverlayRenderer {
    #[new]
    #[pyo3(signature = (
        camera = None,
        visible = true,
        opacity = 1.0,
        labels = true,
        probes = true,
        ntff_boxes = true,
        sources = true,
        pec_sheets = true,
        lumped_elements = true,
        pml_bounds = true,
        axes = true,
        clear_color = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        camera: Option<Py<PyCamera3D>>,
        visible: bool,
        opacity: f32,
        labels: bool,
        probes: bool,
        ntff_boxes: bool,
        sources: bool,
        pec_sheets: bool,
        lumped_elements: bool,
        pml_bounds: bool,
        axes: bool,
        clear_color: Option<(f32, f32, f32, f32)>,
    ) -> PyResult<Self> {
        let cam = resolve_camera(py, camera)?;
        let mut inner = OverlayLayer::default();
        inner.visible = visible;
        inner.opacity = check_finite_f32(opacity, "opacity")?.clamp(0.0, 1.0);
        inner.visibility.labels = labels;
        inner.visibility.probes = probes;
        inner.visibility.ntff_boxes = ntff_boxes;
        inner.visibility.sources = sources;
        inner.visibility.pec_sheets = pec_sheets;
        inner.visibility.lumped_elements = lumped_elements;
        inner.visibility.pml_bounds = pml_bounds;
        inner.visibility.axes = axes;
        inner.clear_color = clear_color
            .map(|c| check_rgba(c, "clear_color"))
            .transpose()?;
        Ok(Self { camera: cam, inner })
    }

    fn sync_from_simulation(&mut self, sim: &PySimulation) {
        self.inner.scene_overlay = Some(SceneOverlay::from_simulation(sim.sim()));
    }

    #[getter]
    fn camera(&self, py: Python<'_>) -> Py<PyCamera3D> {
        self.camera.clone_ref(py)
    }
    #[setter]
    fn set_camera(&mut self, c: Py<PyCamera3D>) {
        self.camera = c;
    }

    #[getter]
    fn visible(&self) -> bool {
        self.inner.visible
    }
    #[setter]
    fn set_visible(&mut self, v: bool) {
        self.inner.visible = v;
    }

    #[getter]
    fn opacity(&self) -> f32 {
        self.inner.opacity
    }
    #[setter]
    fn set_opacity(&mut self, v: f32) -> PyResult<()> {
        self.inner.opacity = check_finite_f32(v, "opacity")?.clamp(0.0, 1.0);
        Ok(())
    }

    #[getter]
    fn lobe_colorbar(&self) -> Option<(f64, f64, f64)> {
        self.inner.lobe_colorbar
    }
    #[setter]
    fn set_lobe_colorbar(&mut self, v: Option<(f64, f64, f64)>) {
        self.inner.lobe_colorbar = v;
    }

    #[getter]
    fn labels(&self) -> bool {
        self.inner.visibility.labels
    }
    #[setter]
    fn set_labels(&mut self, v: bool) {
        self.inner.visibility.labels = v;
    }

    #[getter]
    fn probes(&self) -> bool {
        self.inner.visibility.probes
    }
    #[setter]
    fn set_probes(&mut self, v: bool) {
        self.inner.visibility.probes = v;
    }

    #[getter]
    fn ntff_boxes(&self) -> bool {
        self.inner.visibility.ntff_boxes
    }
    #[setter]
    fn set_ntff_boxes(&mut self, v: bool) {
        self.inner.visibility.ntff_boxes = v;
    }

    #[getter]
    fn axes(&self) -> bool {
        self.inner.visibility.axes
    }
    #[setter]
    fn set_axes(&mut self, v: bool) {
        self.inner.visibility.axes = v;
    }

    #[getter]
    fn sources(&self) -> bool {
        self.inner.visibility.sources
    }
    #[setter]
    fn set_sources(&mut self, v: bool) {
        self.inner.visibility.sources = v;
    }

    #[getter]
    fn pec_sheets(&self) -> bool {
        self.inner.visibility.pec_sheets
    }
    #[setter]
    fn set_pec_sheets(&mut self, v: bool) {
        self.inner.visibility.pec_sheets = v;
    }

    #[getter]
    fn lumped_elements(&self) -> bool {
        self.inner.visibility.lumped_elements
    }
    #[setter]
    fn set_lumped_elements(&mut self, v: bool) {
        self.inner.visibility.lumped_elements = v;
    }

    #[getter]
    fn pml_bounds(&self) -> bool {
        self.inner.visibility.pml_bounds
    }
    #[setter]
    fn set_pml_bounds(&mut self, v: bool) {
        self.inner.visibility.pml_bounds = v;
    }

    #[getter]
    fn clear_color(&self) -> Option<(f32, f32, f32, f32)> {
        self.inner.clear_color.map(|c| (c[0], c[1], c[2], c[3]))
    }
    #[setter]
    fn set_clear_color(&mut self, c: Option<(f32, f32, f32, f32)>) -> PyResult<()> {
        self.inner.clear_color = c.map(|v| check_rgba(v, "clear_color")).transpose()?;
        Ok(())
    }
}

pub(crate) fn render_field_data_to_target(
    field_data: &FieldData,
    stream: &GpuStream,
    renderer: &Bound<'_, PyAny>,
    target: &PyRenderTarget,
) -> PyResult<()> {
    let py = renderer.py();
    if let Ok(mut vol) = renderer.extract::<PyRefMut<'_, PyVolumeRenderer>>() {
        let cam = vol.camera.borrow(py).inner;
        vol.inner.camera = cam;
        return field_data
            .render(stream, &mut vol.inner, &target.inner)
            .map_err(crate::fdtd_err_to_py);
    }
    if let Ok(mut slc) = renderer.extract::<PyRefMut<'_, PySliceRenderer>>() {
        let cam = slc.camera.borrow(py).inner;
        slc.inner.camera = cam;
        return field_data
            .render(stream, &mut slc.inner, &target.inner)
            .map_err(crate::fdtd_err_to_py);
    }
    if let Ok(mut lobe) = renderer.extract::<PyRefMut<'_, PyLobeRenderer>>() {
        let cam = lobe.camera.borrow(py).inner;
        lobe.inner.camera = cam;
        return field_data
            .render(stream, &mut lobe.inner, &target.inner)
            .map_err(crate::fdtd_err_to_py);
    }
    if let Ok(mut ov) = renderer.extract::<PyRefMut<'_, PyOverlayRenderer>>() {
        let cam = ov.camera.borrow(py).inner;
        ov.inner.camera = cam;
        return field_data
            .render(stream, &mut ov.inner, &target.inner)
            .map_err(crate::fdtd_err_to_py);
    }
    Err(PyTypeError::new_err(
        "Expected a VolumeRenderer, SliceRenderer, LobeRenderer, or OverlayRenderer instance",
    ))
}
