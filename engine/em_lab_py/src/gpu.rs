//! `em_lab.gpu`: the GPU context, ordered command streams and completion events every GPU solver
//! shares.

use gpu_common::{GpuContext, GpuEvent, GpuStream};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyAny};

use crate::notify::on_notifier_thread;

/// Shared headless WebGPU context (`Instance`, `Adapter`, `Device`, `Queue`, and pooled staging
/// buffers) that can be reused across multiple `GpuStream`s, `Simulation`s, and renderers.
#[pyclass(name = "GpuContext", module = "em_lab.gpu")]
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
                        Some("em_lab_strict_webgpu"),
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
#[pyclass(name = "GpuEvent", module = "em_lab.gpu")]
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
        self.inner.on_ready(on_notifier_thread(callback));
    }

    fn __await__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helpers = py.import("em_lab._async")?;
        let coro = helpers.call_method1("_await_event", (slf,))?;
        Ok(coro.call_method0("__await__")?.unbind())
    }
}

/// Persistent, cheaply cloneable ordered GPU command stream.
///
/// Multiple components (`Simulation`, `RenderTarget`, `FieldStreamer`) can share clones of
/// the same `GpuStream`; GPU execution order matches host call order automatically without
/// manual barriers. Supports `with stream:` context-manager scoping that flushes on exit.
#[pyclass(name = "GpuStream", module = "em_lab.gpu")]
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

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGpuContext>()?;
    m.add_class::<PyGpuStream>()?;
    m.add_class::<PyGpuEvent>()?;
    Ok(())
}
