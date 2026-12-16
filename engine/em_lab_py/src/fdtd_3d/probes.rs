//! Sources, scalar/vector probes and transmission-line port probes: specs, handles and tickets.

use cgmath::Vector3;
use ec_fdtd_3d::{
    DEFAULT_PROBE_BATCH_SIZE, DEFAULT_PROBE_RING_SLOTS, PortProbe, ProbeHandle, ProbeSample,
    ProbeSpec, ProbeTicket, SourceHandle, VectorProbeHandle, VectorProbeSpec,
};
use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyAny};

use crate::{
    notify::on_notifier_thread,
    parse::{
        parse_axis, parse_field_component, parse_field_vector, parse_reduction, parse_stride_3d,
        parse_vec3_u32,
    },
};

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

/// Typed handle to a current source attached to a `Simulation`.
#[pyclass(name = "SourceHandle", module = "em_lab.ec_fdtd_3d", from_py_object)]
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
#[pyclass(name = "ProbeHandle", module = "em_lab.ec_fdtd_3d")]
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

    /// Waits for all currently in-flight GPU batches (submitting them if needed) and returns the
    /// `(times_f64, values_f32)` history. It lacks samples that do not fill a batch yet: call
    /// `Simulation.flush_probes` first to include them.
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
#[pyclass(name = "VectorProbeHandle", module = "em_lab.ec_fdtd_3d")]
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

    /// Waits for all in-flight GPU batches (submitting them if needed) and returns
    /// `(times_f64, values_nx3_f32)`. Call `Simulation.flush_probes` first to include samples that
    /// do not fill a batch yet.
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
#[pyclass(name = "PortProbe", module = "em_lab.ec_fdtd_3d")]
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
#[pyclass(name = "ProbeTicket", module = "em_lab.ec_fdtd_3d")]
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
        ticket.on_ready(on_notifier_thread(callback));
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
        let helpers = py.import("em_lab._async")?;
        let coro = helpers.call_method1("_await_probe_ticket", (slf,))?;
        Ok(coro.call_method0("__await__")?.unbind())
    }
}

/// Ticket returned by `sim.sample_probe(vector_handle)` / `sim.flush_probe(vector_handle)`.
///
/// Resolves immediately to `None` when `is_empty` is `True`, or to `(times_f64, values_nx3_f32)`.
#[pyclass(name = "VectorProbeTicket", module = "em_lab.ec_fdtd_3d")]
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
        ticket.on_ready(on_notifier_thread(callback));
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
        let helpers = py.import("em_lab._async")?;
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
#[pyclass(name = "ProbeSpec", module = "em_lab.ec_fdtd_3d")]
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
#[pyclass(name = "VectorProbeSpec", module = "em_lab.ec_fdtd_3d")]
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
