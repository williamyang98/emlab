//! `FieldData`: the live GPU field buffers and grid of a baked simulation.

use ec_fdtd_3d::FieldData;
use gpu_common::{GpuStream, primitives::AsNdArrayShape};
use numpy::{IntoPyArray, PyArray1};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
};

use crate::{fdtd_3d::PySimulation, gpu::PyGpuStream, parse::parse_field_target};

pub(super) type PyGridLinesTriple<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
);

/// Cheap, cloneable, zero-copy handle to a baked simulation's live GPU buffers and grid metadata.
///
/// Pass it with `stream=sim.stream()` to `em_lab.ui.render(...)` or `FieldStreamer` (or pass `sim`
/// directly as a convenience).
#[pyclass(name = "FieldData", module = "em_lab.ec_fdtd_3d")]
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
}

/// The `(FieldData, GpuStream)` behind a `Simulation`, or behind a `FieldData` and its `stream`.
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
