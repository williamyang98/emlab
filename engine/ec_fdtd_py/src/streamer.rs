//! Python bindings for buffered zero-stall GPU field streaming (`FieldStreamer`, `StreamFrame`)
//! and standalone non-blocking field/slice readbacks (`PendingArrayReadback`).

use ec_fdtd_3d::{
    probes::FieldComponent,
    streamer::{FieldStreamer, OverflowPolicy, PendingFieldReadback, StreamChannelSpec, StreamFrame},
};
use gpu_common::primitives::Axis3D;
use numpy::{IntoPyArray, PyArrayDyn};
use pyo3::{
    exceptions::{PyKeyError, PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};

use crate::{
    PySimulation, PyWgpuContext,
    parse::{parse_axis, parse_field_component},
    resolve_context,
};

pub(crate) fn field_component_name(field: FieldComponent) -> &'static str {
    match field {
        FieldComponent::Voltage(Axis3D::X) => "vx",
        FieldComponent::Voltage(Axis3D::Y) => "vy",
        FieldComponent::Voltage(Axis3D::Z) => "vz",
        FieldComponent::Current(Axis3D::X) => "ix",
        FieldComponent::Current(Axis3D::Y) => "iy",
        FieldComponent::Current(Axis3D::Z) => "iz",
    }
}

fn parse_overflow_policy(s: &str) -> PyResult<OverflowPolicy> {
    match s.trim().to_ascii_lowercase().as_str() {
        "drop_oldest" | "dropoldest" | "latest" => Ok(OverflowPolicy::DropOldest),
        "drop_newest" | "dropnewest" | "skip" => Ok(OverflowPolicy::DropNewest),
        "block" | "wait" => Ok(OverflowPolicy::Block),
        other => Err(PyValueError::new_err(format!(
            "Invalid overflow policy '{other}'; expected 'drop_oldest', 'drop_newest', or 'block'"
        ))),
    }
}

fn overflow_policy_name(p: OverflowPolicy) -> &'static str {
    match p {
        OverflowPolicy::DropOldest => "drop_oldest",
        OverflowPolicy::DropNewest => "drop_newest",
        OverflowPolicy::Block => "block",
    }
}

pub(crate) fn parse_stride_2d(obj: Option<&Bound<'_, PyAny>>) -> PyResult<[usize; 2]> {
    let Some(obj) = obj else {
        return Ok([1, 1]);
    };
    if obj.is_none() {
        return Ok([1, 1]);
    }
    if let Ok(s) = obj.extract::<usize>() {
        if s == 0 {
            return Err(PyValueError::new_err("stride must be >= 1"));
        }
        return Ok([s, s]);
    }
    if let Ok((s0, s1)) = obj.extract::<(usize, usize)>() {
        if s0 == 0 || s1 == 0 {
            return Err(PyValueError::new_err("stride entries must be >= 1"));
        }
        return Ok([s0, s1]);
    }
    Err(PyValueError::new_err(
        "slice stride must be an int or a (s0, s1) tuple of ints >= 1",
    ))
}

pub(crate) fn parse_stride_3d(obj: Option<&Bound<'_, PyAny>>) -> PyResult<[usize; 3]> {
    let Some(obj) = obj else {
        return Ok([1, 1, 1]);
    };
    if obj.is_none() {
        return Ok([1, 1, 1]);
    }
    if let Ok(s) = obj.extract::<usize>() {
        if s == 0 {
            return Err(PyValueError::new_err("stride must be >= 1"));
        }
        return Ok([s, s, s]);
    }
    if let Ok((sx, sy, sz)) = obj.extract::<(usize, usize, usize)>() {
        if sx == 0 || sy == 0 || sz == 0 {
            return Err(PyValueError::new_err("stride entries must be >= 1"));
        }
        return Ok([sx, sy, sz]);
    }
    Err(PyValueError::new_err(
        "subvolume stride must be an int or a (sx, sy, sz) tuple of ints >= 1",
    ))
}

/// Non-blocking single-channel GPU-to-CPU field/slice/subvolume readback.
#[pyclass(name = "PendingArrayReadback")]
pub struct PyPendingArrayReadback {
    device: wgpu::Device,
    step: usize,
    field_name: &'static str,
    shape: Vec<usize>,
    pending: Option<PendingFieldReadback>,
}

impl PyPendingArrayReadback {
    pub(crate) fn new(device: wgpu::Device, pending: PendingFieldReadback) -> Self {
        Self {
            device,
            step: pending.step(),
            field_name: field_component_name(pending.field()),
            shape: pending.shape().to_vec(),
            pending: Some(pending),
        }
    }
}

#[pymethods]
impl PyPendingArrayReadback {
    #[getter]
    fn step(&self) -> usize {
        self.step
    }

    #[getter]
    fn field(&self) -> &'static str {
        self.field_name
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    #[getter]
    fn is_consumed(&self) -> bool {
        self.pending
            .as_ref()
            .is_none_or(PendingFieldReadback::is_consumed)
    }

    /// Polls the GPU non-blockingly and returns the extracted `float32` NumPy array once ready,
    /// or `None` if still in flight (or already consumed).
    fn try_take<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArrayDyn<f32>>> {
        let pending = self.pending.as_mut()?;
        let arr = pending.try_take(&self.device)?;
        self.pending = None;
        Some(arr.into_pyarray(py))
    }

    /// Releases the GIL and waits until the GPU readback completes.
    fn wait<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let pending = self.pending.take().ok_or_else(|| {
            PyRuntimeError::new_err("PendingArrayReadback has already been consumed")
        })?;
        let device = self.device.clone();
        let arr = py.detach(move || pending.wait_and_take(&device));
        Ok(arr.into_pyarray(py))
    }
}

/// Completed multi-channel snapshot delivered by `FieldStreamer`.
#[pyclass(name = "StreamFrame")]
pub struct PyStreamFrame {
    step: usize,
    dropped_before: u64,
    fields: Py<PyDict>,
}

impl PyStreamFrame {
    fn from_rust(py: Python<'_>, frame: StreamFrame) -> PyResult<Self> {
        let dict = PyDict::new(py);
        for (name, arr) in frame.fields {
            dict.set_item(name, arr.into_pyarray(py))?;
        }
        Ok(Self {
            step: frame.step,
            dropped_before: frame.dropped_before,
            fields: dict.unbind(),
        })
    }
}

#[pymethods]
impl PyStreamFrame {
    #[getter]
    fn step(&self) -> usize {
        self.step
    }

    #[getter]
    fn dropped_before(&self) -> u64 {
        self.dropped_before
    }

    #[getter]
    fn fields<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.fields.bind(py).clone()
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        self.fields
            .bind(py)
            .get_item(key)?
            .ok_or_else(|| PyKeyError::new_err(format!("Unknown channel '{key}' in StreamFrame")))
    }

    fn __contains__(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
        self.fields.bind(py).contains(key)
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.fields.bind(py).len()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let keys: Vec<String> = self
            .fields
            .bind(py)
            .keys()
            .iter()
            .map(|k| k.extract::<String>())
            .collect::<PyResult<_>>()?;
        Ok(format!(
            "StreamFrame(step={}, dropped_before={}, channels={:?})",
            self.step, self.dropped_before, keys
        ))
    }
}

/// Ring-buffered, zero-stall GPU-to-CPU field streamer for external Python visualisers and
/// `asyncio` pipelines.
///
/// Packs all registered 2D slices, 3D ROIs, and downsampled volumes into a single GPU command
/// submission and a single pooled `MAP_READ` staging buffer per captured step so FDTD execution
/// is never blocked by downstream Python visualization or I/O.
#[pyclass(name = "FieldStreamer")]
pub struct PyFieldStreamer {
    inner: FieldStreamer,
}

#[pymethods]
impl PyFieldStreamer {
    #[new]
    #[pyo3(signature = (max_in_flight = 8, overflow = "drop_oldest", context = None))]
    fn new(
        max_in_flight: usize,
        overflow: &str,
        context: Option<&PyWgpuContext>,
    ) -> PyResult<Self> {
        if max_in_flight == 0 {
            return Err(PyValueError::new_err("max_in_flight must be >= 1"));
        }
        let policy = parse_overflow_policy(overflow)?;
        let ctx = resolve_context(context)?;
        let inner = FieldStreamer::new(ctx.device, ctx.queue, max_in_flight, policy);
        Ok(Self { inner })
    }

    /// Registers a 2D slice channel along `axis` (`"x"`, `"y"`, or `"z"`) at `index`.
    #[pyo3(signature = (sim, name, field, axis = "z", index = 0, stride = None))]
    fn add_slice(
        &mut self,
        sim: &mut PySimulation,
        name: &str,
        field: &str,
        axis: &str,
        index: usize,
        stride: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let comp = parse_field_component(field)?;
        let ax = parse_axis(axis)?;
        let stride_2d = parse_stride_2d(stride)?;
        let s = sim.sim_mut()?;
        let field_shape = comp.shape(&s.setup().grid);
        let spec = StreamChannelSpec::slice(name, comp, ax, index, stride_2d, field_shape)
            .map_err(PyValueError::new_err)?;
        self.inner
            .add_channel(&s.setup().grid, spec)
            .map_err(PyValueError::new_err)
    }

    /// Registers a 3D ROI or strided downsampled subvolume channel with `(x, y, z)` coordinates.
    #[pyo3(signature = (sim, name, field, offset = (0, 0, 0), size = None, stride = None))]
    fn add_subvolume(
        &mut self,
        sim: &mut PySimulation,
        name: &str,
        field: &str,
        offset: (usize, usize, usize),
        size: Option<(usize, usize, usize)>,
        stride: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let comp = parse_field_component(field)?;
        let stride_3d = parse_stride_3d(stride)?;
        let s = sim.sim_mut()?;
        let field_shape = comp.shape(&s.setup().grid);
        let spec = StreamChannelSpec::subvolume(
            name,
            comp,
            [offset.0, offset.1, offset.2],
            size.map(|sz| [sz.0, sz.1, sz.2]),
            stride_3d,
            field_shape,
        )
        .map_err(PyValueError::new_err)?;
        self.inner
            .add_channel(&s.setup().grid, spec)
            .map_err(PyValueError::new_err)
    }

    /// Registers a full 3D field channel (`shape = (nz, ny, nx)`).
    fn add_field(
        &mut self,
        sim: &mut PySimulation,
        name: &str,
        field: &str,
    ) -> PyResult<usize> {
        let comp = parse_field_component(field)?;
        let s = sim.sim_mut()?;
        let field_shape = comp.shape(&s.setup().grid);
        let spec = StreamChannelSpec::full_field(name, comp, field_shape)
            .map_err(PyValueError::new_err)?;
        self.inner
            .add_channel(&s.setup().grid, spec)
            .map_err(PyValueError::new_err)
    }

    fn clear_channels(&mut self) {
        self.inner.clear_channels();
    }

    /// Flushes `sim` and captures all registered channels in a single non-blocking GPU submission.
    fn capture(&mut self, sim: &mut PySimulation) -> PyResult<bool> {
        let s = sim.sim_mut()?;
        s.flush();
        let step = s.current_step();
        self.inner
            .capture(&s.setup().grid, step)
            .map_err(PyRuntimeError::new_err)
    }

    /// Non-blockingly polls the GPU and returns the number of completed frames ready to read.
    fn poll(&mut self) -> usize {
        self.inner.poll()
    }

    /// Non-blockingly pops the oldest completed `StreamFrame`, or returns `None`.
    fn try_next(&mut self, py: Python<'_>) -> PyResult<Option<PyStreamFrame>> {
        match self.inner.try_next() {
            Some(frame) => Ok(Some(PyStreamFrame::from_rust(py, frame)?)),
            None => Ok(None),
        }
    }

    /// Non-blockingly drains and returns all currently ready `StreamFrame`s in order.
    fn take_all_ready(&mut self, py: Python<'_>) -> PyResult<Vec<PyStreamFrame>> {
        self.inner
            .take_all_ready()
            .into_iter()
            .map(|f| PyStreamFrame::from_rust(py, f))
            .collect()
    }

    /// Releases the GIL and waits for the next frame (`None` if no frames are queued or in flight).
    fn wait_next(&mut self, py: Python<'_>) -> PyResult<Option<PyStreamFrame>> {
        let frame = py.detach(|| self.inner.wait_next());
        match frame {
            Some(f) => Ok(Some(PyStreamFrame::from_rust(py, f)?)),
            None => Ok(None),
        }
    }

    /// Releases the GIL and drains all remaining buffered/in-flight frames in order.
    fn drain(&mut self, py: Python<'_>) -> PyResult<Vec<PyStreamFrame>> {
        let frames = py.detach(|| self.inner.drain());
        frames
            .into_iter()
            .map(|f| PyStreamFrame::from_rust(py, f))
            .collect()
    }

    /// Signals that the producer will not capture any more frames (terminates `stream_frames_async`).
    fn finish(&mut self) {
        self.inner.finish();
    }

    /// Clears queued frames/counters and re-opens the stream while keeping registered channels.
    fn reset_stream(&mut self) {
        self.inner.reset_stream();
    }

    #[getter]
    fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }

    #[getter]
    fn max_in_flight(&self) -> usize {
        self.inner.max_in_flight()
    }

    #[getter]
    fn overflow(&self) -> &'static str {
        overflow_policy_name(self.inner.overflow())
    }

    #[getter]
    fn in_flight(&self) -> usize {
        self.inner.in_flight_count()
    }

    #[getter]
    fn ready_count(&self) -> usize {
        self.inner.ready_count()
    }

    #[getter]
    fn captured_frames(&self) -> u64 {
        self.inner.captured_frames()
    }

    #[getter]
    fn dropped_frames(&self) -> u64 {
        self.inner.dropped_frames()
    }

    #[getter]
    fn num_channels(&self) -> usize {
        self.inner.num_channels()
    }

    #[getter]
    fn channel_names(&self) -> Vec<String> {
        self.inner.channel_names()
    }
}
