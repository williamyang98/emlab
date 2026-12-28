//! `em_lab.transmission_line_2d`: PCB line cross-sections, from a `LineConfig` to impedances and losses.

use gpu_common::profile_scope;
use numpy::{AllowTypeChange, IntoPyArray, PyArray2, PyArray3, PyArrayLike1, PyArrayMethods};
use pyo3::prelude::*;
use rf_math::DbPerM;
use transmission_line_2d::{HatchPictures, Line2d, PlanarMode, PlanarSolve, SheetPlace};

use crate::{
    arrays::{Reals, reals},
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

/// One layer of copper from above. Cells are `[along the line, across it]`.
#[pyclass(name = "SheetPicture", module = "em_lab.transmission_line_2d", frozen, get_all)]
pub struct PySheetPicture {
    /// `"plane_below"`, `"traces"` or `"plane_above"`.
    place: &'static str,
    copper: Py<PyArray2<f32>>,
    charge_c_per_m2: Py<PyArray3<f32>>,
    voltage_v: Py<PyArray3<f32>>,
    stream_a: Py<PyArray3<f32>>,
    current_a_per_m: Py<PyArray3<f32>>,
    flux_t: Py<PyArray3<f32>>,
}

/// The charge and the current of a line from above.
#[pyclass(name = "PlanarSolve", module = "em_lab.transmission_line_2d", frozen, get_all)]
pub struct PyPlanarSolve {
    period_m: f64,
    width_m: f64,
    sheets: Vec<Py<PySheetPicture>>,
    capacitance_f_per_m: Reals,
    inductance_h_per_m: Reals,
}

impl PyPlanarSolve {
    fn new(py: Python<'_>, solve: PlanarSolve) -> PyResult<Self> {
        let shape = [solve.nx, solve.ny];
        let picture = |values: Vec<f32>| Ok::<_, PyErr>(values.into_pyarray(py).reshape(shape)?.unbind());
        let rounds = |values: &[Vec<f32>]| {
            let shape = [values.len(), solve.nx, solve.ny];
            Ok::<_, PyErr>(values.concat().into_pyarray(py).reshape(shape)?.unbind())
        };
        let sheets = solve.sheets.iter().map(|sheet| {
            let current: Vec<Vec<f32>> = (0..solve.current_rounds()).map(|round| solve.current(sheet, round)).collect();
            let picture = PySheetPicture {
                place: match sheet.place {
                    SheetPlace::PlaneBelow => "plane_below",
                    SheetPlace::Traces => "traces",
                    SheetPlace::PlaneAbove => "plane_above",
                },
                copper: picture(sheet.copper.clone())?,
                charge_c_per_m2: rounds(&sheet.charge)?,
                voltage_v: rounds(&sheet.voltage)?,
                stream_a: rounds(&sheet.stream)?,
                current_a_per_m: rounds(&current)?,
                flux_t: rounds(&sheet.flux)?,
            };
            Py::new(py, picture)
        });
        Ok(Self {
            period_m: solve.period_m,
            width_m: solve.width_m,
            sheets: sheets.collect::<PyResult<_>>()?,
            capacitance_f_per_m: reals(py, solve.capacitance.clone()),
            inductance_h_per_m: reals(py, solve.inductance.clone()),
        })
    }
}

/// What a line with hatched planes looks like from above, and the same line with solid ones.
#[pyclass(name = "HatchPictures", module = "em_lab.transmission_line_2d", frozen, get_all)]
pub struct PyHatchPictures {
    hatched: Py<PyPlanarSolve>,
    solid: Py<PyPlanarSolve>,
    capacitance_factor: f64,
    inductance_factor: f64,
}

/// Solves a line with a hatched plane from above. Releases the GIL.
#[pyfunction]
#[pyo3(signature = (config, *, even = false))]
fn hatch_pictures(py: Python<'_>, config: &PyLineConfig, even: bool) -> PyResult<PyHatchPictures> {
    let mode = if even { PlanarMode::Even } else { PlanarMode::Signal };
    let job = line(config).hatch_pictures(mode).map_err(value_err)?;
    let job = job.ok_or_else(|| value_err("the line needs a hatched plane: hatch_below or hatch_above"))?;
    let pictures = py.detach(|| job.execute()).map_err(value_err)?;
    let factors = pictures.factors();
    let HatchPictures { hatched, solid } = pictures;
    let solve = |solve| Py::new(py, PyPlanarSolve::new(py, solve)?);
    Ok(PyHatchPictures {
        hatched: solve(hatched)?,
        solid: solve(solid)?,
        capacitance_factor: factors.capacitance,
        inductance_factor: factors.inductance,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(mesher, m)?)?;
    m.add_function(wrap_pyfunction!(mesh, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_class::<PyLineLoss>()?;
    m.add_function(wrap_pyfunction!(loss, m)?)?;
    m.add_class::<PySheetPicture>()?;
    m.add_class::<PyPlanarSolve>()?;
    m.add_class::<PyHatchPictures>()?;
    m.add_function(wrap_pyfunction!(hatch_pictures, m)?)
}
