//! `em_lab.transmission_line_2d`: PCB line cross-sections, from a `LineConfig` to impedances and losses.

use gpu_common::profile_scope;
use numpy::{AllowTypeChange, PyArrayLike1};
use pyo3::prelude::*;
use rf_math::DbPerM;
use transmission_line_2d::{Line2d, tem_with_hatches};

use crate::{
    arrays::{Reals, reals},
    electrostatic_2d::{
        PyContinuousScene2d, PyDiscreteScene2d, PyMeshReport2d, PyMesher2d, PyTemParameters, PyTemResults2d,
    },
    line_design::PyLineConfig,
    planar_mom::{PyHatchEffect, PyHatchPictures, PyPlanarLine},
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
/// `mesher` instead of `mesher(config)`. What hatched planes change is that of `planar` instead of `planar(config)`.
/// Releases the GIL.
#[pyfunction]
#[pyo3(signature = (config, *, scene = None, mesher = None, planar = None))]
fn solve(
    py: Python<'_>,
    config: &PyLineConfig,
    scene: Option<PyContinuousScene2d>,
    mesher: Option<PyMesher2d>,
    planar: Option<PyPlanarLine>,
) -> PyResult<PyTemResults2d> {
    let scene = scene.map_or_else(|| build(config), Ok)?;
    let mesher = mesher.map_or_else(|| self::mesher(config), Ok)?;
    let planar = planar.map_or_else(|| self::planar(config), |planar| Ok(Some(planar)))?.map(|planar| planar.inner);
    let line = line(config);
    let results = py
        .detach(|| {
            profile_scope!("transmission_line_2d::solve");
            line.prepare_with(mesher.mesh_design(scene)?, planar)?.run()
        })
        .map_err(value_err)?;
    PyTemResults2d::new(py, results)
}

/// How much weaker a wave gets for each metre of a line, at each of `freqs_hz`.
#[pyclass(name = "LineLoss", module = "em_lab.transmission_line_2d", frozen, get_all)]
pub struct PyLineLoss {
    freqs_hz: Reals,
    total_db_per_m: Reals,
    /// What the dielectrics take.
    dielectric_db_per_m: Reals,
    /// What the copper takes on top.
    copper_db_per_m: Reals,
}

impl PyLineLoss {
    pub(crate) fn new(py: Python<'_>, freqs_hz: Vec<f64>, lost: &[DbPerM]) -> Self {
        let of = |read: fn(&DbPerM) -> f64| reals(py, lost.iter().map(read).collect());
        Self {
            total_db_per_m: of(DbPerM::total),
            dielectric_db_per_m: of(|lost| lost.dielectric),
            copper_db_per_m: of(|lost| lost.copper),
            freqs_hz: reals(py, freqs_hz),
        }
    }
}

/// The loss of `config`, or of its differential mode, from what `solve(config)` gave. Solves nothing again.
#[pyfunction]
fn loss(
    py: Python<'_>,
    config: &PyLineConfig,
    results: &PyTemResults2d,
    freqs_hz: PyArrayLike1<'_, f64, AllowTypeChange>,
) -> PyResult<PyLineLoss> {
    let freqs: Vec<f64> = freqs_hz.as_array().to_vec();
    if !freqs.iter().all(|f| f.is_finite() && *f >= 0.0) {
        return Err(value_err("freqs_hz must be 0 or more"));
    }
    let numbers = results.numbers();
    if numbers.modes.single.is_none() && numbers.modes.odd.is_none() {
        return Err(value_err("results must be of one trace or a pair"));
    }
    let loss = numbers.loss(&config.inner).ok_or_else(|| {
        value_err("the loss of the copper isn't known for some shapes, and for hatched planes if some copper has no thickness: copper_roughness_m=None leaves it out")
    })?;
    let lost: Vec<DbPerM> = freqs.iter().map(|&f| loss.db_per_m(f)).collect();
    Ok(PyLineLoss::new(py, freqs, &lost))
}

/// The line and its board from above, for `em_lab.planar_mom`. `None` if all planes are solid.
#[pyfunction]
fn planar(config: &PyLineConfig) -> PyResult<Option<PyPlanarLine>> {
    let planar = line(config).planar().map_err(value_err)?;
    Ok(planar.map(|inner| PyPlanarLine { inner }))
}

/// What [`with_hatches`] takes.
#[derive(FromPyObject)]
enum OfSolidPlanes<'py> {
    Results(Bound<'py, PyTemResults2d>),
    Tem(Bound<'py, PyTemParameters>),
}

/// What [`with_hatches`] returns.
#[derive(IntoPyObject)]
enum OfHatchedPlanes {
    Results(PyTemResults2d),
    Tem(PyTemParameters),
}

/// The results of a line with solid planes, with what `effect` says that hatches change.
#[pyfunction]
fn with_hatches(py: Python<'_>, results: OfSolidPlanes<'_>, effect: &PyHatchEffect) -> PyResult<OfHatchedPlanes> {
    let scaled = |tem: &PyTemParameters| {
        let inner = tem_with_hatches(&tem.inner, &effect.inner).map_err(value_err)?;
        Ok::<_, PyErr>(tem.with(inner))
    };
    Ok(match results {
        OfSolidPlanes::Tem(tem) => OfHatchedPlanes::Tem(scaled(tem.get())?),
        OfSolidPlanes::Results(results) => {
            let results = results.get();
            let squares_per_m = effect.inner.squares_per_m(results.numbers().squares_per_m);
            OfHatchedPlanes::Results(results.with(py, scaled(results.tem(py))?, squares_per_m)?)
        }
    })
}

/// Solves a line with a hatched plane from above. Releases the GIL.
#[pyfunction]
#[pyo3(signature = (config, *, even = false))]
fn hatch_pictures(py: Python<'_>, config: &PyLineConfig, even: bool) -> PyResult<PyHatchPictures> {
    let line = planar(config)?.ok_or_else(|| value_err("the line needs a hatched plane: hatch_below or hatch_above"))?;
    line.hatch_pictures(py, even)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(mesher, m)?)?;
    m.add_function(wrap_pyfunction!(mesh, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_class::<PyLineLoss>()?;
    m.add_function(wrap_pyfunction!(loss, m)?)?;
    m.add_function(wrap_pyfunction!(planar, m)?)?;
    m.add_function(wrap_pyfunction!(with_hatches, m)?)?;
    m.add_function(wrap_pyfunction!(hatch_pictures, m)?)
}
