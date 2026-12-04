//! Python bindings for headless GPU offscreen rendering (`OffscreenRenderer`),
//! programmable camera configs (`VolumeCamera`, `SliceCamera`), and non-blocking
//! frame readbacks (`PendingImageReadback`).

use cgmath::Vector3;
use gpu_common::primitives::Axis3D;
use numpy::{IntoPyArray, PyArray3};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use visualiser_ui::{
    ec_fdtd_3d_viewer::Quantity,
    offscreen::{OffscreenRenderer, PendingImageReadback, SliceCameraConfig, VolumeCameraConfig},
};

use crate::{
    PyFieldView, PyGpuContext, PyGpuStream, PySimulation, await_via_helper, invoke_py_callback,
    parse::parse_axis, resolve_context,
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

/// Programmable 3D ray-marched volume camera & transfer-function configuration.
///
/// Can be passed to `OffscreenRenderer.render_volume(...)`, `OffscreenRenderer.begin_render_volume(...)`,
/// or applied live to a native `Window.set_volume_camera(...)`.
#[pyclass(name = "VolumeCamera")]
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

    /// Returns the default auto-fitted `(target, distance)` in grid-cell units for `size = (nx, ny, nz)`.
    #[staticmethod]
    fn fit_to_size(size: (usize, usize, usize)) -> ((f32, f32, f32), f32) {
        let (t, dist) = VolumeCameraConfig::default_fit(Vector3::new(size.0, size.1, size.2));
        ((t[0], t[1], t[2]), dist)
    }

    /// Positions the camera in grid-cell coordinates looking from `position` toward `target`.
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
#[pyclass(name = "SliceCamera")]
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

    fn __repr__(&self) -> String {
        format!(
            "SliceCamera(quantity='{}', axis='{}', z_slice={}, scale_db={:.1}, zoom={:?})",
            quantity_name(self.inner.quantity),
            axis_name(self.inner.axis),
            self.inner.z_slice,
            self.inner.scale_db,
            self.inner.zoom,
        )
    }
}

/// Non-blocking in-flight GPU-to-CPU RGBA frame readback started by `OffscreenRenderer`.
#[pyclass(name = "ImageReadback")]
pub struct PyImageReadback {
    pending: Option<PendingImageReadback>,
}

#[pymethods]
impl PyImageReadback {
    #[getter]
    fn is_consumed(&self) -> bool {
        self.pending
            .as_ref()
            .is_none_or(PendingImageReadback::is_consumed)
    }

    /// Polls the GPU non-blockingly and returns an `(height, width, 4)` `uint8` RGBA NumPy array
    /// once ready, or `None` if the GPU copy/map is still in flight (or already consumed).
    fn try_take<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray3<u8>>>> {
        let Some(pending) = self.pending.as_mut() else {
            return Ok(None);
        };
        let Some(img) = pending
            .try_take()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        else {
            return Ok(None);
        };
        self.pending = None;
        Ok(Some(img.into_pyarray(py)))
    }

    /// Registers a one-shot callback invoked when the GPU readback completes (or immediately if
    /// already ready). Designed for `loop.call_soon_threadsafe(...)` in `asyncio`.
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

    /// Releases the GIL and blocks until the GPU frame readback completes.
    fn wait<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let pending = self.pending.take().ok_or_else(|| {
            PyRuntimeError::new_err("ImageReadback has already been consumed")
        })?;
        let img = py
            .detach(move || pending.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(img.into_pyarray(py))
    }
}

/// Headless GPU offscreen renderer producing `(height, width, 4)` `uint8` RGBA frames.
///
/// Shares GPU buffers zero-copy with any `Simulation` created on the same `GpuContext`.
/// Supports synchronous `render_volume`/`render_slice`, pipelined non-blocking
/// `begin_render_volume`/`begin_render_slice`, and explicit stream composition via
/// `encode_render_volume`/`encode_render_slice`.
#[pyclass(name = "OffscreenRenderer")]
pub struct PyOffscreenRenderer {
    inner: OffscreenRenderer,
}

#[pymethods]
impl PyOffscreenRenderer {
    #[new]
    #[pyo3(signature = (width = 640, height = 480, context = None))]
    fn new(width: u32, height: u32, context: Option<&PyGpuContext>) -> PyResult<Self> {
        let ctx = resolve_context(context)?;
        let inner = OffscreenRenderer::new(ctx, width, height)
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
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
            .map_err(PyValueError::new_err)
    }

    /// Encodes a 3D ray-marched volume render + readback onto an explicit `GpuStream`.
    /// Accepts either a `Simulation` or a detached `FieldView`.
    #[pyo3(signature = (stream, sim, camera = None))]
    fn encode_render_volume(
        &mut self,
        stream: &mut PyGpuStream,
        sim: &Bound<'_, PyAny>,
        camera: Option<&PyVolumeCamera>,
    ) -> PyResult<PyImageReadback> {
        let default_cfg = VolumeCameraConfig::default();
        let cfg = camera.map_or(&default_cfg, |c| &c.inner);
        let s_stream = stream.stream_mut()?;
        let pending = if let Ok(mut sim_ref) = sim.extract::<PyRefMut<'_, PySimulation>>() {
            let s = sim_ref.sim_mut();
            s.flush();
            let view = s.field_view();
            self.inner.encode_render_volume(s_stream, &view, cfg)
        } else if let Ok(view_ref) = sim.extract::<PyRef<'_, PyFieldView>>() {
            self.inner
                .encode_render_volume(s_stream, &view_ref.inner, cfg)
        } else {
            return Err(PyValueError::new_err(
                "Expected a Simulation or FieldView instance",
            ));
        };
        Ok(PyImageReadback {
            pending: Some(pending),
        })
    }

    /// Encodes a 2D Z-slice render + readback onto an explicit `GpuStream`.
    /// Accepts either a `Simulation` or a detached `FieldView`.
    #[pyo3(signature = (stream, sim, camera = None))]
    fn encode_render_slice(
        &mut self,
        stream: &mut PyGpuStream,
        sim: &Bound<'_, PyAny>,
        camera: Option<&PySliceCamera>,
    ) -> PyResult<PyImageReadback> {
        let default_cfg = SliceCameraConfig::default();
        let cfg = camera.map_or(&default_cfg, |c| &c.inner);
        let s_stream = stream.stream_mut()?;
        let pending = if let Ok(mut sim_ref) = sim.extract::<PyRefMut<'_, PySimulation>>() {
            let s = sim_ref.sim_mut();
            s.flush();
            let view = s.field_view();
            self.inner.encode_render_slice(s_stream, &view, cfg)
        } else if let Ok(view_ref) = sim.extract::<PyRef<'_, PyFieldView>>() {
            self.inner
                .encode_render_slice(s_stream, &view_ref.inner, cfg)
        } else {
            return Err(PyValueError::new_err(
                "Expected a Simulation or FieldView instance",
            ));
        };
        Ok(PyImageReadback {
            pending: Some(pending),
        })
    }

    /// Starts a non-blocking 3D ray-marched volume render and returns an `ImageReadback`.
    /// Accepts either a `Simulation` or a detached `FieldView`.
    #[pyo3(signature = (sim, camera = None))]
    fn begin_render_volume(
        &mut self,
        sim: &Bound<'_, PyAny>,
        camera: Option<&PyVolumeCamera>,
    ) -> PyResult<PyImageReadback> {
        let default_cfg = VolumeCameraConfig::default();
        let cfg = camera.map_or(&default_cfg, |c| &c.inner);
        let pending = if let Ok(mut sim_ref) = sim.extract::<PyRefMut<'_, PySimulation>>() {
            let s = sim_ref.sim_mut();
            s.flush();
            let view = s.field_view();
            self.inner.begin_render_volume(&view, cfg)
        } else if let Ok(view_ref) = sim.extract::<PyRef<'_, PyFieldView>>() {
            self.inner.begin_render_volume(&view_ref.inner, cfg)
        } else {
            return Err(PyValueError::new_err(
                "Expected a Simulation or FieldView instance",
            ));
        };
        Ok(PyImageReadback {
            pending: Some(pending),
        })
    }

    /// Starts a non-blocking 2D Z-slice render and returns an `ImageReadback`.
    /// Accepts either a `Simulation` or a detached `FieldView`.
    #[pyo3(signature = (sim, camera = None))]
    fn begin_render_slice(
        &mut self,
        sim: &Bound<'_, PyAny>,
        camera: Option<&PySliceCamera>,
    ) -> PyResult<PyImageReadback> {
        let default_cfg = SliceCameraConfig::default();
        let cfg = camera.map_or(&default_cfg, |c| &c.inner);
        let pending = if let Ok(mut sim_ref) = sim.extract::<PyRefMut<'_, PySimulation>>() {
            let s = sim_ref.sim_mut();
            s.flush();
            let view = s.field_view();
            self.inner.begin_render_slice(&view, cfg)
        } else if let Ok(view_ref) = sim.extract::<PyRef<'_, PyFieldView>>() {
            self.inner.begin_render_slice(&view_ref.inner, cfg)
        } else {
            return Err(PyValueError::new_err(
                "Expected a Simulation or FieldView instance",
            ));
        };
        Ok(PyImageReadback {
            pending: Some(pending),
        })
    }

    /// Synchronously renders one 3D volume frame to an `(height, width, 4)` `uint8` RGBA array.
    /// Accepts either a `Simulation` or a detached `FieldView`.
    #[pyo3(signature = (sim, camera = None))]
    fn render_volume<'py>(
        &mut self,
        py: Python<'py>,
        sim: &Bound<'_, PyAny>,
        camera: Option<&PyVolumeCamera>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let mut pending = self.begin_render_volume(sim, camera)?;
        pending.wait(py)
    }

    /// Synchronously renders one 2D Z-slice frame to an `(height, width, 4)` `uint8` RGBA array.
    /// Accepts either a `Simulation` or a detached `FieldView`.
    #[pyo3(signature = (sim, camera = None))]
    fn render_slice<'py>(
        &mut self,
        py: Python<'py>,
        sim: &Bound<'_, PyAny>,
        camera: Option<&PySliceCamera>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let mut pending = self.begin_render_slice(sim, camera)?;
        pending.wait(py)
    }
}
