//! `em_lab.transmission_line_2d`: PCB line cross-sections, from a `LineConfig` to impedances.

use gpu_common::profile_scope;
use pyo3::prelude::*;
use transmission_line_2d::Line2d;

use crate::{
    electrostatic_2d::{PyContinuousScene2d, PyDiscreteScene2d, PyMeshReport2d, PyMesher2d, PyTemResults2d},
    line_design::PyLineConfig,
    value_err,
};

fn line(config: &PyLineConfig) -> Line2d {
    Line2d(config.inner.clone())
}

/// The cross-section: net `gnd`, and `sig` or (for a pair) `sig_p` and `sig_n`. The top of the
/// plane below the signal is at `y = 0`, or that of the lower signal layer without such a plane.
#[pyfunction]
fn build(config: &PyLineConfig) -> PyResult<PyContinuousScene2d> {
    line(config).build().map(|inner| PyContinuousScene2d { inner }).map_err(value_err)
}

/// The mesher that `mesh` and `solve` use.
#[pyfunction]
fn mesher(config: &PyLineConfig) -> PyResult<PyMesher2d> {
    line(config).mesher().map(Into::into).map_err(value_err)
}

/// `build` and `mesher` in one.
#[pyfunction]
fn mesh(
    py: Python<'_>,
    config: &PyLineConfig,
) -> PyResult<(PyContinuousScene2d, PyDiscreteScene2d, PyMeshReport2d)> {
    let line = line(config);
    let (scene, discrete, report) = py.detach(|| line.mesh()).map_err(value_err)?;
    Ok((PyContinuousScene2d { inner: scene }, discrete.into(), report.into()))
}

/// Meshes and solves a line's cross-section. `scene` is meshed instead of `build(config)`, with
/// `mesher` instead of `mesher(config)`. Releases the GIL.
#[pyfunction]
#[pyo3(signature = (config, *, scene = None, mesher = None))]
fn solve(
    py: Python<'_>,
    config: &PyLineConfig,
    scene: Option<PyContinuousScene2d>,
    mesher: Option<PyMesher2d>,
) -> PyResult<PyTemResults2d> {
    let scene = scene.map_or_else(|| build(config), Ok)?;
    let mesher = mesher.map_or_else(|| self::mesher(config), Ok)?;
    let line = line(config);
    let results = py
        .detach(|| {
            profile_scope!("transmission_line_2d::solve");
            line.prepare_meshed(mesher.mesh_design(scene)?)?.run()
        })
        .map_err(value_err)?;
    PyTemResults2d::new(py, results)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(mesher, m)?)?;
    m.add_function(wrap_pyfunction!(mesh, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)
}
