//! NumPy arrays of what a design's results share.

use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use via_3d::SParamResult;

pub(crate) type Reals = Py<PyArray1<f64>>;
pub(crate) type Complexes = Py<PyArray1<Complex64>>;

pub(crate) fn reals(py: Python<'_>, values: Vec<f64>) -> Reals {
    values.into_pyarray(py).unbind()
}

/// `values` in SI units, `scale` being the size of the unit they are in.
pub(crate) fn scaled(py: Python<'_>, values: &[f64], scale: f64) -> Reals {
    reals(py, values.iter().map(|v| v * scale).collect())
}

/// `(freqs_hz, s11, s21)`.
pub(crate) fn sparam_arrays(py: Python<'_>, sparams: SParamResult) -> (Reals, Complexes, Complexes) {
    (
        scaled(py, &sparams.freqs_ghz, 1e9),
        sparams.s11.into_pyarray(py).unbind(),
        sparams.s21.into_pyarray(py).unbind(),
    )
}
