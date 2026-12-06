use ec_fdtd_3d::{FieldStreamer, StreamChannelSpec, StreamFrame};
use gpu_common::{GpuReadback, primitives::AsNdArrayShape};
use ndarray::ArrayD;
use numpy::{IntoPyArray, PyArrayDyn};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};

use crate::{
    PyGpuStream,
    offscreen::extract_field_data_and_stream,
    parse::{
        parse_axis, parse_field_target, parse_overflow_policy, parse_stride_2d, parse_stride_3d,
    },
};

/// Non-blocking GPU-to-CPU handle for a single field/slice/subvolume `float32` NumPy readback.
///
/// Directly awaitable in `asyncio` (`await sim.read_data(...)`) and deadlock-free (waiting or
/// awaiting automatically flushes the originating `GpuStream` if still encoded).
#[pyclass(name = "ArrayReadback", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyArrayReadback {
    pending: Option<GpuReadback<ArrayD<f32>>>,
}

impl PyArrayReadback {
    pub(crate) fn new(pending: GpuReadback<ArrayD<f32>>) -> Self {
        Self {
            pending: Some(pending),
        }
    }
}

#[pymethods]
impl PyArrayReadback {
    #[getter]
    fn is_consumed(&self) -> bool {
        self.pending.is_none()
    }

    fn try_take<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArrayDyn<f32>>>> {
        let Some(p) = self.pending.as_mut() else {
            return Ok(None);
        };
        match p.try_take() {
            Ok(Some(arr)) => {
                self.pending = None;
                Ok(Some(arr.into_pyarray(py)))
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
            return Err(PyRuntimeError::new_err("ArrayReadback was already consumed"));
        };
        p.on_ready(move || {
            Python::attach(|py| {
                let _ = callback.call0(py);
            });
        });
        Ok(())
    }

    fn wait<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let Some(p) = self.pending.take() else {
            return Err(PyRuntimeError::new_err("ArrayReadback was already consumed"));
        };
        let arr = py
            .detach(move || p.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    fn __await__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helpers = py.import("ec_fdtd.async_helpers")?;
        let coro = helpers.call_method1("_await_readback", (slf,))?;
        Ok(coro.call_method0("__await__")?.unbind())
    }
}

/// One completed multi-channel frame yielded by `FieldStreamer`.
#[pyclass(name = "StreamFrame", module = "ec_fdtd._ec_fdtd")]
pub struct PyStreamFrame {
    pub(crate) inner: StreamFrame,
}

#[pymethods]
impl PyStreamFrame {
    #[getter]
    fn step(&self) -> usize {
        self.inner.step
    }

    #[getter]
    fn dropped_before(&self) -> u64 {
        self.inner.dropped_before
    }

    #[getter]
    fn fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (name, arr) in &self.inner.fields {
            dict.set_item(name, arr.clone().into_pyarray(py))?;
        }
        Ok(dict)
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let Some((_, arr)) = self.inner.fields.iter().find(|(k, _)| k == key) else {
            return Err(PyValueError::new_err(format!(
                "StreamFrame has no channel '{key}'"
            )));
        };
        Ok(arr.clone().into_pyarray(py))
    }

    fn keys(&self) -> Vec<String> {
        self.inner.fields.iter().map(|(k, _)| k.clone()).collect()
    }

    fn __repr__(&self) -> String {
        let keys: Vec<&str> = self.inner.fields.iter().map(|(k, _)| k.as_str()).collect();
        format!(
            "StreamFrame(step={}, dropped_before={}, fields={keys:?})",
            self.inner.step, self.inner.dropped_before
        )
    }
}

/// Non-blocking GPU-to-CPU handle for a single standalone `StreamFrame` readback.
#[pyclass(name = "StreamFrameReadback", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyStreamFrameReadback {
    pending: Option<GpuReadback<StreamFrame>>,
}

impl PyStreamFrameReadback {
    pub(crate) fn new(pending: GpuReadback<StreamFrame>) -> Self {
        Self {
            pending: Some(pending),
        }
    }
}

#[pymethods]
impl PyStreamFrameReadback {
    #[getter]
    fn is_consumed(&self) -> bool {
        self.pending.is_none()
    }

    fn try_take(&mut self) -> PyResult<Option<PyStreamFrame>> {
        let Some(p) = self.pending.as_mut() else {
            return Ok(None);
        };
        match p.try_take() {
            Ok(Some(frame)) => {
                self.pending = None;
                Ok(Some(PyStreamFrame { inner: frame }))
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
            return Err(PyRuntimeError::new_err(
                "StreamFrameReadback was already consumed",
            ));
        };
        p.on_ready(move || {
            Python::attach(|py| {
                let _ = callback.call0(py);
            });
        });
        Ok(())
    }

    fn wait(&mut self, py: Python<'_>) -> PyResult<PyStreamFrame> {
        let Some(p) = self.pending.take() else {
            return Err(PyRuntimeError::new_err(
                "StreamFrameReadback was already consumed",
            ));
        };
        let frame = py
            .detach(move || p.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyStreamFrame { inner: frame })
    }

    fn __await__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helpers = py.import("ec_fdtd.async_helpers")?;
        let coro = helpers.call_method1("_await_readback", (slf,))?;
        Ok(coro.call_method0("__await__")?.unbind())
    }
}

/// Bounded zero-stall GPU-to-CPU async field/slice streamer bound to `(FieldData, GpuStream)`.
#[pyclass(name = "FieldStreamer", module = "ec_fdtd._ec_fdtd", unsendable)]
pub struct PyFieldStreamer {
    inner: FieldStreamer,
}

#[pymethods]
impl PyFieldStreamer {
    #[new]
    #[pyo3(signature = (target, max_in_flight = 8, overflow = "drop_oldest", stream = None))]
    fn new(
        target: &Bound<'_, PyAny>,
        max_in_flight: usize,
        overflow: &str,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Self> {
        let (field_data, gpu_stream) = extract_field_data_and_stream(target, stream)?;
        let policy = parse_overflow_policy(overflow)?;
        Ok(Self {
            inner: FieldStreamer::new(field_data, gpu_stream, max_in_flight, policy),
        })
    }

    #[getter]
    fn max_in_flight(&self) -> usize {
        self.inner.max_in_flight()
    }

    #[getter]
    fn overflow(&self) -> &'static str {
        match self.inner.overflow() {
            ec_fdtd_3d::OverflowPolicy::DropOldest => "drop_oldest",
            ec_fdtd_3d::OverflowPolicy::DropNewest => "drop_newest",
            ec_fdtd_3d::OverflowPolicy::Block => "block",
        }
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
    fn in_flight(&self) -> usize {
        self.inner.in_flight_count()
    }

    #[getter]
    fn ready_count(&self) -> usize {
        self.inner.ready_count()
    }

    #[getter]
    fn num_channels(&self) -> usize {
        self.inner.num_channels()
    }

    #[getter]
    fn channel_names(&self) -> Vec<String> {
        self.inner.channel_names()
    }

    #[getter]
    fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }

    fn stream(&self) -> PyGpuStream {
        PyGpuStream::new(self.inner.stream().clone())
    }

    #[pyo3(signature = (name, field, axis = "z", index = 0, stride = None))]
    fn add_slice(
        &mut self,
        name: &str,
        field: &str,
        axis: &str,
        index: usize,
        stride: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let target = parse_field_target(field)?;
        let ax = parse_axis(axis)?;
        let s2 = parse_stride_2d(stride)?;
        let shape = self
            .inner
            .field_data()
            .target_shape(target)
            .into_ndarray_shape();
        let spec =
            StreamChannelSpec::slice(name, target, ax, index, s2, shape).map_err(PyValueError::new_err)?;
        self.inner.add_channel(spec).map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (name, field, offset = (0, 0, 0), size = None, stride = None))]
    fn add_subvolume(
        &mut self,
        name: &str,
        field: &str,
        offset: (usize, usize, usize),
        size: Option<(usize, usize, usize)>,
        stride: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let target = parse_field_target(field)?;
        let s3 = parse_stride_3d(stride)?;
        let shape = self
            .inner
            .field_data()
            .target_shape(target)
            .into_ndarray_shape();
        let spec = StreamChannelSpec::subvolume(
            name,
            target,
            [offset.0, offset.1, offset.2],
            size.map(|sz| [sz.0, sz.1, sz.2]),
            s3,
            shape,
        )
        .map_err(PyValueError::new_err)?;
        self.inner.add_channel(spec).map_err(PyValueError::new_err)
    }

    fn add_field(&mut self, name: &str, field: &str) -> PyResult<usize> {
        let target = parse_field_target(field)?;
        let shape = self
            .inner
            .field_data()
            .target_shape(target)
            .into_ndarray_shape();
        let spec =
            StreamChannelSpec::full_field(name, target, shape).map_err(PyValueError::new_err)?;
        self.inner.add_channel(spec).map_err(PyValueError::new_err)
    }

    fn clear_channels(&mut self) {
        self.inner.clear_channels();
    }

    /// Captures all registered channels into the bounded ring queue on the shared `GpuStream`.
    fn capture(&mut self) -> PyResult<bool> {
        self.inner.capture().map_err(PyValueError::new_err)
    }

    /// Captures all registered channels as a standalone awaitable `StreamFrameReadback` ticket
    /// (bypassing the internal ring queue).
    fn capture_ticket(&mut self) -> PyResult<Option<PyStreamFrameReadback>> {
        let opt = self.inner.capture_ticket().map_err(PyValueError::new_err)?;
        Ok(opt.map(PyStreamFrameReadback::new))
    }

    fn poll(&mut self) -> usize {
        self.inner.poll()
    }

    fn try_next(&mut self) -> Option<PyStreamFrame> {
        self.inner.try_next().map(|inner| PyStreamFrame { inner })
    }

    fn take_all_ready(&mut self) -> Vec<PyStreamFrame> {
        self.inner
            .take_all_ready()
            .into_iter()
            .map(|inner| PyStreamFrame { inner })
            .collect()
    }

    fn on_next_ready(&mut self, callback: Py<PyAny>) -> bool {
        self.inner.on_next_ready(move || {
            Python::attach(|py| {
                let _ = callback.call0(py);
            });
        })
    }

    fn wait_next(&mut self, py: Python<'_>) -> Option<PyStreamFrame> {
        let inner = &mut self.inner;
        py.detach(|| inner.wait_next())
            .map(|inner| PyStreamFrame { inner })
    }

    fn drain(&mut self, py: Python<'_>) -> Vec<PyStreamFrame> {
        let inner = &mut self.inner;
        py.detach(|| inner.drain())
            .into_iter()
            .map(|inner| PyStreamFrame { inner })
            .collect()
    }

    fn finish(&mut self) {
        self.inner.finish();
    }

    fn reset_stream(&mut self) {
        self.inner.reset_stream();
    }
}
