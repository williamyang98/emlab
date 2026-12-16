//! `WriteSpec` and `ReadSpec`: which part of which field a stream-ordered transfer covers.

use cgmath::Vector3;
use ec_fdtd_3d::{ReadSpec, WriteSpec};
use pyo3::{prelude::*, types::PyAny};

use crate::parse::{parse_axis, parse_field_target, parse_stride_2d, parse_stride_3d};

/// Specification for stream-ordered host-to-GPU writes via `sim.write_data(data, spec)`.
///
/// Supports dynamic fields (`"Vx".."Iz"`) and equivalent-circuit parameters (`"Rx".."Lz"`).
/// Mutating `R` or `C` automatically re-bakes `alpha`/`beta` on that axis in stream order;
/// mutating `L` automatically re-bakes `phi` in stream order.
#[pyclass(name = "WriteSpec", module = "em_lab.ec_fdtd_3d")]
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
#[pyclass(name = "ReadSpec", module = "em_lab.ec_fdtd_3d")]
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
