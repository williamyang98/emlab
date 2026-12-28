//! `em_lab.electrostatic_2d`: 2D electrostatic cross-sections, from a scene in metres to
//! potentials, capacitance matrices and quasi-TEM line parameters. CPU only; solves release the
//! GIL, so threads can run them in parallel.
//!
//! Python names nets by `str` where Rust uses `NetId`.

mod mesh;
mod scene;
mod solve;

use electrostatic_2d::{Axis2d, CoordSystem2d, ElectrostaticError, NetId};
use ndarray::Array2;
use numpy::{Element, IntoPyArray, PyArray2};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

pub use mesh::{PyDiscreteScene2d, PyMeshReport2d, PyMesher2d};
pub use scene::PyContinuousScene2d;
pub use solve::{PyTemParameters, PyTemResults2d};

use crate::value_err;

fn to_py(err: ElectrostaticError) -> PyErr {
    match err {
        ElectrostaticError::SparseAssembly(_) | ElectrostaticError::Factorisation(_) => {
            PyRuntimeError::new_err(err.to_string())
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Accepts the cylindrical names `r` and `z` too.
fn parse_axis(name: &str) -> PyResult<Axis2d> {
    match name.to_ascii_lowercase().as_str() {
        "x" | "r" => Ok(Axis2d::X),
        "y" | "z" => Ok(Axis2d::Y),
        _ => Err(value_err(format!(
            "Invalid axis '{name}': expected 'x' or 'y' ('r' or 'z' when cylindrical)"
        ))),
    }
}

fn parse_coord_system(name: &str) -> PyResult<CoordSystem2d> {
    match name.to_ascii_lowercase().as_str() {
        "cartesian" => Ok(CoordSystem2d::Cartesian),
        "cylindrical" => Ok(CoordSystem2d::Cylindrical),
        _ => Err(value_err(format!(
            "Invalid coordinate system '{name}': expected 'cartesian' or 'cylindrical'"
        ))),
    }
}

fn coord_system_name(system: CoordSystem2d) -> &'static str {
    match system {
        CoordSystem2d::Cartesian => "cartesian",
        CoordSystem2d::Cylindrical => "cylindrical",
    }
}

fn find_net(nets: &[String], name: &str) -> PyResult<NetId> {
    nets.iter()
        .position(|n| n == name)
        .map(|i| NetId(i as u32))
        .ok_or_else(|| value_err(format!("unknown net '{name}': the scene has {nets:?}")))
}

/// Row-major data with `x` fastest, as an array of shape `(rows, columns)`, which is `(y, x)`.
pub(crate) fn array2<'py, T: Element>(
    py: Python<'py>,
    rows: usize,
    columns: usize,
    data: Vec<T>,
) -> Bound<'py, PyArray2<T>> {
    Array2::from_shape_vec((rows, columns), data)
        .expect("one value per grid entry")
        .into_pyarray(py)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    scene::register(m)?;
    mesh::register(m)?;
    solve::register(m)
}
