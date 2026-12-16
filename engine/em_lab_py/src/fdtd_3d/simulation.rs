//! `Simulation`: the live GPU run, its sources, probes, far-field evaluation and transfers.

use cgmath::Vector3;
use ec_fdtd_3d::{
    DEFAULT_PROBE_BATCH_SIZE, MicrostripPortSpec, ProbeHandle, ReadSpec, Simulation, SourceHandle,
    SourceSpec, WriteSpec,
};
use gpu_common::primitives::AsNdArrayShape;
use pyo3::{
    exceptions::{PyKeyError, PyRuntimeError, PyValueError},
    prelude::*,
    types::PyAny,
};

use super::*;
use crate::{
    fdtd_err_to_py,
    gpu::{PyGpuContext, PyGpuEvent, PyGpuStream},
    parse::{
        extract_array3_f32, parse_axis, parse_field_target, parse_stride_2d, parse_stride_3d,
        parse_vec3_u32,
    },
};

/// Stream-ordered 3D EC-FDTD runtime simulation created by `DiscreteScene.bake_simulation(...)`.
///
/// Owns the FDTD compute kernels, dynamic current sources, and batched circular-buffer probes,
/// while sharing cheaply cloneable `FieldData` and `GpuStream` handles with streamers
/// (`FieldStreamer`) and, in `em_lab.ui`, renderers and the native `Window`.
#[pyclass(name = "Simulation", module = "em_lab.ec_fdtd_3d")]
pub struct PySimulation {
    pub(super) inner: Simulation,
}

impl PySimulation {
    pub(crate) fn sim(&self) -> &Simulation {
        &self.inner
    }

    #[cfg(feature = "ui")]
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
    fn source(&self, id: &PySceneId) -> PyResult<PySourceHandle> {
        let sid = id.source()?;
        self.inner
            .source(sid)
            .map(|inner| PySourceHandle { inner })
            .ok_or_else(|| missing_feature(id))
    }

    /// The probe a meshed `ContinuousScene` declared as `id`, with its scale.
    fn probe(&self, id: &PySceneId) -> PyResult<PyScaledProbe> {
        self.inner
            .probe(id.probe()?)
            .map(|p| PyScaledProbe { inner: p.clone() })
            .ok_or_else(|| missing_feature(id))
    }

    /// The lumped port a meshed `ContinuousScene` declared as `id`.
    fn port(&self, id: &PySceneId) -> PyResult<PyLumpedPort> {
        self.inner
            .port(id.port()?)
            .map(|p| PyLumpedPort { inner: p.clone() })
            .ok_or_else(|| missing_feature(id))
    }

    /// The transmission-line port a meshed `ContinuousScene` declared as `id`.
    fn line_port(&self, id: &PySceneId) -> PyResult<PyPortProbe> {
        self.inner
            .line_port(id.line_port()?)
            .map(|p| PyPortProbe { inner: p.clone() })
            .ok_or_else(|| missing_feature(id))
    }

    /// The far-field box a meshed `ContinuousScene` declared as `id`.
    fn far_field(&self, id: &PySceneId) -> PyResult<PyNtffProbeHandle> {
        self.inner
            .far_field(id.far_field()?)
            .map(|h| PyNtffProbeHandle { inner: h.clone() })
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

fn missing_feature(id: &PySceneId) -> PyErr {
    PyKeyError::new_err(format!(
        "this simulation has no {}: was it baked from the scene that declared it?",
        id.inner
    ))
}
