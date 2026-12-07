use cgmath::Vector3;
use ec_fdtd_3d::{FieldData, RenderTarget, RgbaImage};
use gpu_common::{GpuReadback, GpuStream, primitives::Axis3D};
use numpy::{IntoPyArray, PyArray3};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
};
use visualise_running::visualiser_ui::{
    ec_fdtd_3d_viewer::Quantity,
    renderers::{SliceCameraConfig, SliceRenderer, VolumeCameraConfig, VolumeRenderer},
};

use crate::{PyFieldData, PyGpuContext, PyGpuStream, PySimulation, parse::parse_axis};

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

/// Programmable 3D ray-marched volume camera & transfer-function configuration.
#[pyclass(name = "VolumeCamera", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone, Debug)]
pub struct PyVolumeCamera {
    pub(crate) inner: VolumeCameraConfig,
}

#[pymethods]
impl PyVolumeCamera {
    #[new]
    #[pyo3(signature = (
        quantity = "voltage",
        axis = "z",
        scale_db = 0.0,
        density = 0.08,
        max_steps = None,
        yaw = 0.7,
        pitch = 0.45,
        distance = None,
        target = None,
        fov_deg = 45.0,
        clip_min = (0.0, 0.0, 0.0),
        clip_max = (1.0, 1.0, 1.0),
        show_bounds = true,
        background = (0.02, 0.03, 0.06, 1.0),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        quantity: &str,
        axis: &str,
        scale_db: f32,
        density: f32,
        max_steps: Option<usize>,
        yaw: f32,
        pitch: f32,
        distance: Option<f32>,
        target: Option<(f32, f32, f32)>,
        fov_deg: f32,
        clip_min: (f32, f32, f32),
        clip_max: (f32, f32, f32),
        show_bounds: bool,
        background: (f32, f32, f32, f32),
    ) -> PyResult<Self> {
        let cfg = VolumeCameraConfig {
            quantity: parse_quantity(quantity)?,
            axis: parse_axis(axis)?,
            scale_db: check_finite_f32(scale_db, "scale_db")?,
            density: check_finite_f32(density, "density")?,
            max_steps,
            yaw: check_finite_f32(yaw, "yaw")?,
            pitch: check_finite_f32(pitch, "pitch")?,
            distance: distance
                .map(|d| check_finite_f32(d, "distance"))
                .transpose()?,
            target: target
                .map(|t| check_vec3_finite(t, "target"))
                .transpose()?,
            fov_deg: check_finite_f32(fov_deg, "fov_deg")?,
            clip_min: check_vec3_finite(clip_min, "clip_min")?,
            clip_max: check_vec3_finite(clip_max, "clip_max")?,
            show_bounds,
            background: check_rgba(background, "background")?,
        };
        Ok(Self { inner: cfg })
    }

    #[staticmethod]
    fn fit_to_size(size: (usize, usize, usize)) -> ((f32, f32, f32), f32) {
        let (t, dist) = VolumeCameraConfig::default_fit(Vector3::new(size.0, size.1, size.2));
        ((t[0], t[1], t[2]), dist)
    }

    fn look_at(&mut self, position: (f32, f32, f32), target: (f32, f32, f32)) -> PyResult<()> {
        let p = check_vec3_finite(position, "position")?;
        let t = check_vec3_finite(target, "target")?;
        let dx = p[0] - t[0];
        let dy = p[1] - t[1];
        let dz = p[2] - t[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist < 1e-6 {
            return Err(PyValueError::new_err(
                "position and target must not be identical",
            ));
        }
        let pitch = (dy / dist).clamp(-1.0, 1.0).asin().clamp(-1.55, 1.55);
        let yaw = dx.atan2(dz);
        self.inner.target = Some(t);
        self.inner.distance = Some(dist);
        self.inner.yaw = yaw;
        self.inner.pitch = pitch;
        Ok(())
    }

    fn copy(&self) -> Self {
        self.clone()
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
    fn yaw(&self) -> f32 {
        self.inner.yaw
    }
    #[setter]
    fn set_yaw(&mut self, val: f32) -> PyResult<()> {
        self.inner.yaw = check_finite_f32(val, "yaw")?;
        Ok(())
    }

    #[getter]
    fn pitch(&self) -> f32 {
        self.inner.pitch
    }
    #[setter]
    fn set_pitch(&mut self, val: f32) -> PyResult<()> {
        self.inner.pitch = check_finite_f32(val, "pitch")?;
        Ok(())
    }

    #[getter]
    fn distance(&self) -> Option<f32> {
        self.inner.distance
    }
    #[setter]
    fn set_distance(&mut self, val: Option<f32>) -> PyResult<()> {
        self.inner.distance = val.map(|d| check_finite_f32(d, "distance")).transpose()?;
        Ok(())
    }

    #[getter]
    fn target(&self) -> Option<(f32, f32, f32)> {
        self.inner.target.map(|t| (t[0], t[1], t[2]))
    }
    #[setter]
    fn set_target(&mut self, val: Option<(f32, f32, f32)>) -> PyResult<()> {
        self.inner.target = val.map(|t| check_vec3_finite(t, "target")).transpose()?;
        Ok(())
    }

    #[getter]
    fn fov_deg(&self) -> f32 {
        self.inner.fov_deg
    }
    #[setter]
    fn set_fov_deg(&mut self, val: f32) -> PyResult<()> {
        self.inner.fov_deg = check_finite_f32(val, "fov_deg")?;
        Ok(())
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
    fn background(&self) -> (f32, f32, f32, f32) {
        let b = self.inner.background;
        (b[0], b[1], b[2], b[3])
    }
    #[setter]
    fn set_background(&mut self, val: (f32, f32, f32, f32)) -> PyResult<()> {
        self.inner.background = check_rgba(val, "background")?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "VolumeCamera(quantity='{}', axis='{}', scale_db={:.1}, density={:.3}, yaw={:.3}, pitch={:.3}, distance={:?})",
            quantity_name(self.inner.quantity),
            axis_name(self.inner.axis),
            self.inner.scale_db,
            self.inner.density,
            self.inner.yaw,
            self.inner.pitch,
            self.inner.distance,
        )
    }
}

/// Programmable 2D Z-slice camera & colormap configuration.
#[pyclass(name = "SliceCamera", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone, Debug)]
pub struct PySliceCamera {
    pub(crate) inner: SliceCameraConfig,
}

#[pymethods]
impl PySliceCamera {
    #[new]
    #[pyo3(signature = (
        quantity = "voltage",
        axis = "z",
        z_slice = 0,
        scale_db = 0.0,
        zoom = None,
        offset = None,
        background = (0.02, 0.03, 0.06, 1.0),
        mask_colour = (0.18, 0.2, 0.24, 1.0),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        quantity: &str,
        axis: &str,
        z_slice: usize,
        scale_db: f32,
        zoom: Option<f32>,
        offset: Option<(f32, f32)>,
        background: (f32, f32, f32, f32),
        mask_colour: (f32, f32, f32, f32),
    ) -> PyResult<Self> {
        let offset_arr = match offset {
            Some((ox, oy)) => {
                if !ox.is_finite() || !oy.is_finite() {
                    return Err(PyValueError::new_err("offset entries must be finite"));
                }
                Some([ox, oy])
            }
            None => None,
        };
        let cfg = SliceCameraConfig {
            quantity: parse_quantity(quantity)?,
            axis: parse_axis(axis)?,
            z_slice,
            scale_db: check_finite_f32(scale_db, "scale_db")?,
            zoom: zoom.map(|z| check_finite_f32(z, "zoom")).transpose()?,
            offset: offset_arr,
            background: check_rgba(background, "background")?,
            mask_colour: check_rgba(mask_colour, "mask_colour")?,
        };
        Ok(Self { inner: cfg })
    }

    fn copy(&self) -> Self {
        self.clone()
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
    fn z_slice(&self) -> usize {
        self.inner.z_slice
    }
    #[setter]
    fn set_z_slice(&mut self, val: usize) {
        self.inner.z_slice = val;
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
    fn zoom(&self) -> Option<f32> {
        self.inner.zoom
    }
    #[setter]
    fn set_zoom(&mut self, val: Option<f32>) -> PyResult<()> {
        self.inner.zoom = val.map(|z| check_finite_f32(z, "zoom")).transpose()?;
        Ok(())
    }

    #[getter]
    fn offset(&self) -> Option<(f32, f32)> {
        self.inner.offset.map(|o| (o[0], o[1]))
    }
    #[setter]
    fn set_offset(&mut self, val: Option<(f32, f32)>) -> PyResult<()> {
        self.inner.offset = match val {
            Some((ox, oy)) => {
                if !ox.is_finite() || !oy.is_finite() {
                    return Err(PyValueError::new_err("offset entries must be finite"));
                }
                Some([ox, oy])
            }
            None => None,
        };
        Ok(())
    }

    #[getter]
    fn background(&self) -> (f32, f32, f32, f32) {
        let b = self.inner.background;
        (b[0], b[1], b[2], b[3])
    }
    #[setter]
    fn set_background(&mut self, val: (f32, f32, f32, f32)) -> PyResult<()> {
        self.inner.background = check_rgba(val, "background")?;
        Ok(())
    }

    #[getter]
    fn mask_colour(&self) -> (f32, f32, f32, f32) {
        let m = self.inner.mask_colour;
        (m[0], m[1], m[2], m[3])
    }
    #[setter]
    fn set_mask_colour(&mut self, val: (f32, f32, f32, f32)) -> PyResult<()> {
        self.inner.mask_colour = check_rgba(val, "mask_colour")?;
        Ok(())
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

/// 3D ray-marched volume renderer passed to `sim.render(renderer, target)`
/// or `field_data.render(stream, renderer, target)`.
///
/// Lazily caches its GPU pipelines, uniform buffers, and 3D volume texture across frames.
#[pyclass(name = "VolumeRenderer", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyVolumeRenderer {
    pub(crate) inner: VolumeRenderer,
}

#[pymethods]
impl PyVolumeRenderer {
    #[new]
    #[pyo3(signature = (camera = None))]
    fn new(camera: Option<&PyVolumeCamera>) -> Self {
        let cfg = camera.map(|c| c.inner.clone()).unwrap_or_default();
        Self {
            inner: VolumeRenderer::new(cfg),
        }
    }

    #[getter]
    fn camera(&self) -> PyVolumeCamera {
        PyVolumeCamera {
            inner: self.inner.config.clone(),
        }
    }

    #[setter]
    fn set_camera(&mut self, camera: &PyVolumeCamera) {
        self.inner.config = camera.inner.clone();
    }
}

/// 2D Z-slice field renderer passed to `sim.render(renderer, target)`
/// or `field_data.render(stream, renderer, target)`.
///
/// Lazily caches its GPU pipelines and uniform buffers across frames.
#[pyclass(name = "SliceRenderer", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PySliceRenderer {
    pub(crate) inner: SliceRenderer,
}

#[pymethods]
impl PySliceRenderer {
    #[new]
    #[pyo3(signature = (camera = None))]
    fn new(camera: Option<&PySliceCamera>) -> Self {
        let cfg = camera.map(|c| c.inner.clone()).unwrap_or_default();
        Self {
            inner: SliceRenderer::new(cfg),
        }
    }

    #[getter]
    fn camera(&self) -> PySliceCamera {
        PySliceCamera {
            inner: self.inner.config.clone(),
        }
    }

    #[setter]
    fn set_camera(&mut self, camera: &PySliceCamera) {
        self.inner.config = camera.inner.clone();
    }
}

/// Reusable GPU 2D RGBA8 render target that composes with `sim.render(renderer, target)` /
/// `field_data.render(stream, renderer, target)` and explicit CPU readback via
/// `target.read_to_cpu(stream)`.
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

pub(crate) fn render_field_data_to_target(
    field_data: &FieldData,
    stream: &GpuStream,
    renderer: &Bound<'_, PyAny>,
    target: &PyRenderTarget,
) -> PyResult<()> {
    if let Ok(mut vol) = renderer.extract::<PyRefMut<'_, PyVolumeRenderer>>() {
        return field_data
            .render(stream, &mut vol.inner, &target.inner)
            .map_err(crate::fdtd_err_to_py);
    }
    if let Ok(mut slc) = renderer.extract::<PyRefMut<'_, PySliceRenderer>>() {
        return field_data
            .render(stream, &mut slc.inner, &target.inner)
            .map_err(crate::fdtd_err_to_py);
    }
    Err(PyTypeError::new_err(
        "Expected a VolumeRenderer or SliceRenderer instance",
    ))
}
