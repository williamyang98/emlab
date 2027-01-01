//! `em_lab.electrothermal_25d`: direct current and heat in stacked sheets of copper, from a scene in metres to voltages,
//! currents and temperatures. CPU only; meshing and solving release the GIL.
//!
//! Python names nets by `str` where Rust uses `NetId`, and materials by themselves. All other ids are the `int` that is
//! their place in the lists of the scene.

mod mesh;
mod scene;
mod solve;

use electrothermal_25d::{ElectrothermalError, Grid, LayerId, Side};
use pyo3::{
    exceptions::{PyIndexError, PyRuntimeError},
    prelude::*,
};

pub(crate) use mesh::{HasSheets, PyBridgedGap, PyHeatSheet, PyMesher25d, PySheetMap, sheet_maps};
pub(crate) use scene::PyContinuousScene25d;
pub(crate) use solve::{
    PyDrive, PyHottest, PyOperatingPoint, PySolution25d, PySolvedBy, PyStretch, PyTemperatureMap, method_from_py, method_repr,
    method_to_py,
};

use crate::value_err;

/// In metres.
type Point = (f64, f64);

fn to_py(err: ElectrothermalError) -> PyErr {
    match err {
        ElectrothermalError::Unsolved(_) => PyRuntimeError::new_err(err.to_string()),
        other => value_err(other.to_string()),
    }
}

/// The one of `len` things that Python counts as `index`.
pub(crate) fn checked(index: usize, len: usize, what: &str) -> PyResult<usize> {
    if index < len { Ok(index) } else { Err(PyIndexError::new_err(format!("there is no {what} {index}, only {len}"))) }
}

/// A node by its place in an array, `(row, column)`.
fn node_at(grid: &Grid, (row, column): (usize, usize)) -> PyResult<usize> {
    Ok(grid.index(checked(column, grid.nx, "column")?, checked(row, grid.ny, "row")?))
}

fn side_name(side: Side) -> &'static str {
    match side {
        Side::Plus => "plus",
        Side::Minus => "minus",
    }
}

fn layer_pair(layers: [LayerId; 2]) -> (usize, usize) {
    layers.map(LayerId::index).into()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    scene::register(m)?;
    mesh::register(m)?;
    solve::register(m)
}
