//! `em_lab.via_2d`: via cross-sections. The top view is a slice across the barrels, solved per unit
//! length; the side view is a whole single-ended via, revolved about its axis.
//!
//! Binds two crates, `via_top_2d` and `single_ended_via_side_2d`, whose configs are
//! `ViaTop2dConfig` and `ViaSide2dConfig` in Python.

use gpu_common::profile_scope;
use pyo3::{prelude::*, types::PyDict};
use single_ended_via_side_2d::{
    InductanceModel, SingleEndedVia2dConfig, SingleEndedVia2dResults, ViaCopperSpec,
};
use via_top_2d::{
    GroundReturn2d, StitchingCage2d, ViaTop2dConfig, ViaTop2dResults, ViaTopAnalytics2d,
    ViaTopTopology,
};

use crate::{
    electrostatic_2d::{
        PyContinuousScene2d, PyDiscreteScene2d, PyMeshReport2d, PyMesher2d, PySolution2d,
        PyTemResults2d,
    },
    fields::{class_repr, float_repr, set_fields, short_f64},
    pcb_stackup::PyPcbStackup,
    rf_math::PyDiffCoaxAnalytics,
    value_err,
};

// Top view -------------------------------------------------------------------------------------

/// Ground vias around the signal via: `count` on a ring, or for a pair `count` on an arc around
/// the outer side of each barrel.
#[pyclass(name = "StitchingCage2d", module = "em_lab.via_2d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyStitchingCage2d {
    inner: StitchingCage2d,
}

#[pymethods]
impl PyStitchingCage2d {
    /// `cage_radius_m` is from the centre of a signal barrel to the centres of its ground vias.
    /// `angle_offset_rad` turns a single via's ring.
    #[new]
    #[pyo3(signature = (count, cage_radius_m, rod_diameter_m, angle_offset_rad = 0.0))]
    fn new(count: usize, cage_radius_m: f64, rod_diameter_m: f64, angle_offset_rad: f64) -> Self {
        Self {
            inner: StitchingCage2d { count, cage_radius_m, rod_diameter_m, angle_offset_rad },
        }
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut inner = self.inner;
        set_fields("replace", changes, |name, value| {
            match name {
                "count" => inner.count = value.extract()?,
                "cage_radius_m" => inner.cage_radius_m = value.extract()?,
                "rod_diameter_m" => inner.rod_diameter_m = value.extract()?,
                "angle_offset_rad" => inner.angle_offset_rad = value.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        Ok(Self { inner })
    }

    #[getter]
    fn count(&self) -> usize {
        self.inner.count
    }

    #[getter]
    fn cage_radius_m(&self) -> f64 {
        self.inner.cage_radius_m
    }

    #[getter]
    fn rod_diameter_m(&self) -> f64 {
        self.inner.rod_diameter_m
    }

    #[getter]
    fn angle_offset_rad(&self) -> f64 {
        self.inner.angle_offset_rad
    }

    fn __repr__(&self) -> String {
        class_repr(
            "StitchingCage2d",
            &[
                ("count", self.inner.count.to_string()),
                ("cage_radius_m", float_repr(self.inner.cage_radius_m)),
                ("rod_diameter_m", float_repr(self.inner.rod_diameter_m)),
                ("angle_offset_rad", float_repr(self.inner.angle_offset_rad)),
            ],
        )
    }
}

/// A ground plane with a hole of `antipad_diameter_m` around each barrel.
#[pyclass(
    name = "AntipadPlane2d",
    module = "em_lab.via_2d",
    frozen,
    eq,
    get_all,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyAntipadPlane2d {
    antipad_diameter_m: f64,
}

#[pymethods]
impl PyAntipadPlane2d {
    #[new]
    fn new(antipad_diameter_m: f64) -> Self {
        Self { antipad_diameter_m }
    }

    fn __repr__(&self) -> String {
        class_repr(
            "AntipadPlane2d",
            &[("antipad_diameter_m", float_repr(self.antipad_diameter_m))],
        )
    }
}

#[derive(FromPyObject, IntoPyObject)]
enum GroundReturn {
    Cage(PyStitchingCage2d),
    Plane(PyAntipadPlane2d),
}

/// Analytical parameters of a single via as a coaxial line.
#[pyclass(name = "CoaxAnalytics", module = "em_lab.via_2d", frozen, eq, get_all)]
#[derive(PartialEq)]
pub struct PyCoaxAnalytics {
    pub(crate) z0_ohms: f64,
    pub(crate) eps_eff: f64,
}

#[pymethods]
impl PyCoaxAnalytics {
    fn __repr__(&self) -> String {
        class_repr(
            "CoaxAnalytics",
            &[("z0_ohms", float_repr(self.z0_ohms)), ("eps_eff", float_repr(self.eps_eff))],
        )
    }
}

#[derive(IntoPyObject)]
enum Analytics {
    Single(PyCoaxAnalytics),
    Pair(PyDiffCoaxAnalytics),
}

/// A slice across a via or differential via pair, in the plane of the board. Immutable, and always
/// valid: an impossible geometry raises `ValueError` when it is made.
#[pyclass(name = "ViaTop2dConfig", module = "em_lab.via_2d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyViaTop2dConfig {
    inner: ViaTop2dConfig,
}

impl From<ViaTop2dConfig> for PyViaTop2dConfig {
    fn from(inner: ViaTop2dConfig) -> Self {
        Self { inner }
    }
}

fn changed_top(
    mut config: ViaTop2dConfig,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyViaTop2dConfig> {
    let c = &mut config;
    set_fields(function, fields, |name, value| {
        match name {
            "label" => c.label = value.extract()?,
            "barrel_diameter_m" => c.barrel_diameter_m = value.extract()?,
            "via_pitch_m" => {
                c.topology = match value.extract()? {
                    Some(via_pitch_m) => ViaTopTopology::Differential { via_pitch_m },
                    None => ViaTopTopology::SingleEnded,
                };
            }
            "ground_return" => {
                c.ground_return = match value.extract()? {
                    Some(GroundReturn::Cage(cage)) => GroundReturn2d::StitchingCage(cage.inner),
                    Some(GroundReturn::Plane(PyAntipadPlane2d { antipad_diameter_m })) => {
                        GroundReturn2d::AntipadPlane { antipad_diameter_m }
                    }
                    None => GroundReturn2d::None,
                };
            }
            "dielectric_er" => c.dielectric_er = value.extract()?,
            "dielectric_material" => c.dielectric_material = value.extract()?,
            "outer_margin_m" => c.outer_margin_m = value.extract()?,
            "resolution_m" => c.resolution_m = value.extract()?,
            "max_cell_m" => c.max_cell_m = value.extract()?,
            "max_ratio" => c.max_ratio = value.extract()?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    config.validate().map_err(value_err)?;
    Ok(config.into())
}

#[pymethods]
impl PyViaTop2dConfig {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let config = ViaTop2dConfig {
            label: "Via, top view".to_owned(),
            ..ViaTop2dConfig::single_ended_cage_50ohm_fr4()
        };
        changed_top(config, "ViaTop2dConfig", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_top(self.inner.clone(), "replace", changes)
    }

    /// A single via in a ring of eight ground vias.
    #[staticmethod]
    fn single_ended_cage_50ohm_fr4() -> Self {
        ViaTop2dConfig::single_ended_cage_50ohm_fr4().into()
    }

    /// A single via through a ground plane.
    #[staticmethod]
    fn single_ended_antipad_50ohm_fr4() -> Self {
        ViaTop2dConfig::single_ended_antipad_50ohm_fr4().into()
    }

    /// A pair between two arcs of four ground vias.
    #[staticmethod]
    fn diff_coax_cage_100ohm_fr4() -> Self {
        ViaTop2dConfig::diff_coax_cage_100ohm_fr4().into()
    }

    /// A pair with no ground nearby.
    #[staticmethod]
    fn diff_unstitched_100ohm_fr4() -> Self {
        ViaTop2dConfig::diff_unstitched_100ohm_fr4().into()
    }

    /// A pair through a ground plane.
    #[staticmethod]
    fn diff_antipad_100ohm_fr4() -> Self {
        ViaTop2dConfig::diff_antipad_100ohm_fr4().into()
    }

    /// Every preset above.
    #[staticmethod]
    fn presets() -> Vec<Self> {
        ViaTop2dConfig::presets().into_iter().map(Into::into).collect()
    }

    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn barrel_diameter_m(&self) -> f64 {
        self.inner.barrel_diameter_m
    }

    /// Distance between the barrels of a pair, or `None` for a single via.
    #[getter]
    fn via_pitch_m(&self) -> Option<f64> {
        self.inner.via_pitch_m()
    }

    #[getter]
    fn ground_return(&self) -> Option<GroundReturn> {
        match self.inner.ground_return {
            GroundReturn2d::StitchingCage(inner) => {
                Some(GroundReturn::Cage(PyStitchingCage2d { inner }))
            }
            GroundReturn2d::AntipadPlane { antipad_diameter_m } => {
                Some(GroundReturn::Plane(PyAntipadPlane2d { antipad_diameter_m }))
            }
            GroundReturn2d::None => None,
        }
    }

    #[getter]
    fn dielectric_er(&self) -> f64 {
        short_f64(self.inner.dielectric_er)
    }

    #[getter]
    fn dielectric_material(&self) -> &str {
        &self.inner.dielectric_material
    }

    #[getter]
    fn outer_margin_m(&self) -> f64 {
        self.inner.outer_margin_m
    }

    #[getter]
    fn resolution_m(&self) -> f64 {
        self.inner.resolution_m
    }

    #[getter]
    fn max_cell_m(&self) -> f64 {
        self.inner.max_cell_m
    }

    #[getter]
    fn max_ratio(&self) -> f64 {
        self.inner.max_ratio
    }

    #[getter]
    fn is_differential(&self) -> bool {
        self.inner.is_differential()
    }

    /// Centre of each signal barrel.
    fn barrel_centres(&self) -> Vec<(f64, f64)> {
        self.inner.barrel_centres()
    }

    /// Centre of each ground via of a `StitchingCage2d`.
    fn stitching_rod_positions(&self) -> Vec<(f64, f64)> {
        self.inner.stitching_rod_positions()
    }

    /// The closed-form or boundary-element reference for this slice, or `None` for a pair through
    /// a ground plane, which has none.
    fn analytics(&self, py: Python<'_>) -> PyResult<Option<Analytics>> {
        let analytics = py.detach(|| self.inner.analytics()).transpose().map_err(value_err)?;
        Ok(analytics.map(|a| match a {
            ViaTopAnalytics2d::SingleEnded { z0_ohms, eps_eff } => {
                Analytics::Single(PyCoaxAnalytics { z0_ohms, eps_eff })
            }
            ViaTopAnalytics2d::Differential(a) => Analytics::Pair(a.into()),
        }))
    }

    /// The slice: net `gnd`, and `sig` or (for a pair) `sig_p` and `sig_n`.
    fn build(&self) -> PyResult<PyContinuousScene2d> {
        self.inner
            .build()
            .map(|inner| PyContinuousScene2d { inner })
            .map_err(value_err)
    }

    /// The mesher that `mesh` and `solve` use.
    fn mesher(&self) -> PyResult<PyMesher2d> {
        self.inner.mesher().map(Into::into).map_err(value_err)
    }

    fn mesh(
        &self,
        py: Python<'_>,
    ) -> PyResult<(PyContinuousScene2d, PyDiscreteScene2d, PyMeshReport2d)> {
        let (scene, discrete, report) = py.detach(|| self.inner.mesh()).map_err(value_err)?;
        Ok((PyContinuousScene2d { inner: scene }, discrete.into(), report.into()))
    }

    fn __repr__(&self) -> String {
        let ground = match self.ground_return() {
            Some(GroundReturn::Cage(cage)) => cage.__repr__(),
            Some(GroundReturn::Plane(plane)) => plane.__repr__(),
            None => "None".to_owned(),
        };
        class_repr(
            "ViaTop2dConfig",
            &[
                ("label", format!("{:?}", self.inner.label)),
                ("barrel_diameter_m", float_repr(self.inner.barrel_diameter_m)),
                ("via_pitch_m", float_repr(self.via_pitch_m())),
                ("ground_return", ground),
                ("dielectric_er", format!("{:?}", self.inner.dielectric_er)),
            ],
        )
    }
}

// Side view ------------------------------------------------------------------------------------

/// A via's pad and antipad on one copper layer.
#[pyclass(name = "ViaCopperSpec", module = "em_lab.via_2d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyViaCopperSpec {
    inner: ViaCopperSpec,
}

#[pymethods]
impl PyViaCopperSpec {
    /// The pad on a signal layer.
    #[staticmethod]
    fn signal(pad_diameter_m: f64) -> Self {
        Self {
            inner: ViaCopperSpec::signal_pad(pad_diameter_m, 0.0),
        }
    }

    /// The hole in a plane layer, optionally with a pad inside it.
    #[staticmethod]
    #[pyo3(signature = (antipad_diameter_m, pad_diameter_m = None))]
    fn plane(antipad_diameter_m: f64, pad_diameter_m: Option<f64>) -> Self {
        Self {
            inner: ViaCopperSpec::ground_plane(antipad_diameter_m, pad_diameter_m),
        }
    }

    #[getter]
    fn pad_diameter_m(&self) -> Option<f64> {
        self.inner.pad_diameter_m
    }

    /// Ignored on a signal layer.
    #[getter]
    fn antipad_diameter_m(&self) -> f64 {
        self.inner.antipad_diameter_m
    }

    fn __repr__(&self) -> String {
        class_repr(
            "ViaCopperSpec",
            &[
                ("pad_diameter_m", float_repr(self.inner.pad_diameter_m)),
                ("antipad_diameter_m", float_repr(self.inner.antipad_diameter_m)),
            ],
        )
    }
}

const INDUCTANCE_MODELS: [(&str, InductanceModel); 5] = [
    ("howard_johnson", InductanceModel::HowardJohnson),
    ("grover", InductanceModel::Grover),
    ("goldfarb_pucel", InductanceModel::GoldfarbPucel),
    ("sapongin_prokopenko", InductanceModel::SaponginProkopenko),
    ("quasi_tem_vacuum", InductanceModel::QuasiTemVacuum),
];

fn parse_inductance_model(name: &str) -> PyResult<InductanceModel> {
    let wanted = name.to_ascii_lowercase();
    INDUCTANCE_MODELS
        .iter()
        .find(|(n, _)| *n == wanted)
        .map(|&(_, model)| model)
        .ok_or_else(|| {
            let names = INDUCTANCE_MODELS.map(|(n, _)| format!("'{n}'")).join(", ");
            value_err(format!("Invalid inductance model '{name}': expected one of {names}"))
        })
}

/// A single via through a `PcbStackup`, revolved about its axis. Immutable, and always valid: an
/// impossible geometry raises `ValueError` when it is made.
#[pyclass(name = "ViaSide2dConfig", module = "em_lab.via_2d", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyViaSide2dConfig {
    inner: SingleEndedVia2dConfig,
}

impl From<SingleEndedVia2dConfig> for PyViaSide2dConfig {
    fn from(inner: SingleEndedVia2dConfig) -> Self {
        Self { inner }
    }
}

fn changed_side(
    mut config: SingleEndedVia2dConfig,
    function: &str,
    fields: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyViaSide2dConfig> {
    let c = &mut config;
    set_fields(function, fields, |name, value| {
        match name {
            "label" => c.label = value.extract()?,
            "stackup" => c.stackup = value.extract::<PyPcbStackup>()?.inner,
            "copper_specs" => {
                let specs: Vec<PyViaCopperSpec> = value.extract()?;
                c.copper_specs = specs.into_iter().map(|s| s.inner).collect();
            }
            "barrel_diameter_m" => c.barrel_diameter_m = value.extract()?,
            "barrel_thickness_m" => c.barrel_thickness_m = value.extract()?,
            "barrel_fill_er" => c.barrel_fill_er = value.extract()?,
            "board_radius_m" => c.board_radius_m = value.extract()?,
            "air_vertical_m" => c.air_vertical_m = value.extract()?,
            "air_radial_m" => c.air_radial_m = value.extract()?,
            "resolution_m" => c.resolution_m = value.extract()?,
            "max_cell_m" => c.max_cell_m = value.extract()?,
            "max_ratio" => c.max_ratio = value.extract()?,
            "inductance_model" => {
                c.inductance_model = parse_inductance_model(&value.extract::<String>()?)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    config.validate().map_err(value_err)?;
    Ok(config.into())
}

#[pymethods]
impl PyViaSide2dConfig {
    #[new]
    #[pyo3(signature = (**fields))]
    fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let config = SingleEndedVia2dConfig {
            label: "Via, side view".to_owned(),
            ..SingleEndedVia2dConfig::standard_3layer_fr4()
        };
        changed_side(config, "ViaSide2dConfig", fields)
    }

    /// A copy with the given fields changed.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        changed_side(self.inner.clone(), "replace", changes)
    }

    /// Signal, ground, signal, with a 0.15 mm barrel.
    #[staticmethod]
    fn standard_3layer_fr4() -> Self {
        SingleEndedVia2dConfig::standard_3layer_fr4().into()
    }

    /// Signal, two grounds, signal, with a 0.2 mm barrel.
    #[staticmethod]
    fn standard_4layer_fr4() -> Self {
        SingleEndedVia2dConfig::standard_4layer_fr4().into()
    }

    /// Every preset above.
    #[staticmethod]
    fn presets() -> Vec<Self> {
        SingleEndedVia2dConfig::presets().into_iter().map(Into::into).collect()
    }

    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn stackup(&self) -> PyPcbStackup {
        PyPcbStackup { inner: self.inner.stackup.clone() }
    }

    /// One spec per copper layer of `stackup`, top to bottom.
    #[getter]
    fn copper_specs(&self) -> Vec<PyViaCopperSpec> {
        self.inner.copper_specs.iter().map(|&inner| PyViaCopperSpec { inner }).collect()
    }

    #[getter]
    fn barrel_diameter_m(&self) -> f64 {
        self.inner.barrel_diameter_m
    }

    #[getter]
    fn barrel_thickness_m(&self) -> f64 {
        self.inner.barrel_thickness_m
    }

    #[getter]
    fn barrel_fill_er(&self) -> f64 {
        self.inner.barrel_fill_er
    }

    #[getter]
    fn board_radius_m(&self) -> f64 {
        self.inner.board_radius_m
    }

    #[getter]
    fn air_vertical_m(&self) -> f64 {
        self.inner.air_vertical_m
    }

    #[getter]
    fn air_radial_m(&self) -> f64 {
        self.inner.air_radial_m
    }

    #[getter]
    fn resolution_m(&self) -> f64 {
        self.inner.resolution_m
    }

    #[getter]
    fn max_cell_m(&self) -> f64 {
        self.inner.max_cell_m
    }

    #[getter]
    fn max_ratio(&self) -> f64 {
        self.inner.max_ratio
    }

    #[getter]
    fn inductance_model(&self) -> &'static str {
        INDUCTANCE_MODELS
            .iter()
            .find(|(_, model)| *model == self.inner.inductance_model)
            .map_or("unknown", |(name, _)| name)
    }

    /// Length of the barrel, from the bottom of the lowest copper to the top of the highest.
    #[getter]
    fn barrel_height_m(&self) -> f64 {
        self.inner.barrel_height_m()
    }

    /// The `(r, z)` section, with nets `gnd` and `via`. The bottom of the barrel is at `z = 0`.
    fn build(&self) -> PyResult<PyContinuousScene2d> {
        self.inner
            .build()
            .map(|inner| PyContinuousScene2d { inner })
            .map_err(value_err)
    }

    /// The mesher that `mesh` and `solve` use.
    fn mesher(&self) -> PyResult<PyMesher2d> {
        self.inner.mesher().map(Into::into).map_err(value_err)
    }

    fn mesh(
        &self,
        py: Python<'_>,
    ) -> PyResult<(PyContinuousScene2d, PyDiscreteScene2d, PyMeshReport2d)> {
        let (scene, discrete, report) = py.detach(|| self.inner.mesh()).map_err(value_err)?;
        Ok((PyContinuousScene2d { inner: scene }, discrete.into(), report.into()))
    }

    fn __repr__(&self) -> String {
        class_repr(
            "ViaSide2dConfig",
            &[
                ("label", format!("{:?}", self.inner.label)),
                ("stackup", self.stackup().__repr__()),
                ("barrel_diameter_m", float_repr(self.inner.barrel_diameter_m)),
                ("barrel_thickness_m", float_repr(self.inner.barrel_thickness_m)),
                ("inductance_model", format!("{:?}", self.inductance_model())),
            ],
        )
    }
}

/// A solved `ViaSide2dConfig`: the via as one lumped capacitance and inductance.
#[pyclass(name = "ViaSide2dResults", module = "em_lab.via_2d", frozen, get_all)]
pub struct PyViaSide2dResults {
    scene: Py<PyContinuousScene2d>,
    discrete: Py<PyDiscreteScene2d>,
    mesh: Py<PyMeshReport2d>,
    /// The potential with the via at 1 V.
    solution: Py<PySolution2d>,
    capacitance_f: f64,
    /// The capacitance with every dielectric replaced by vacuum.
    capacitance_vacuum_f: f64,
    /// From the config's `inductance_model`, not from the field.
    inductance_h: f64,
    /// `sqrt(L / C)`.
    z0_ohms: f64,
    /// `sqrt(L * C)`.
    propagation_delay_s: f64,
    /// `1 / (2 pi sqrt(L * C))`.
    resonant_freq_hz: f64,
    dc_resistance_ohms: f64,
    eps_eff: f64,
}

#[pymethods]
impl PyViaSide2dResults {
    fn __repr__(&self) -> String {
        class_repr(
            "ViaSide2dResults",
            &[
                ("capacitance_f", float_repr(self.capacitance_f)),
                ("inductance_h", float_repr(self.inductance_h)),
                ("z0_ohms", float_repr(self.z0_ohms)),
            ],
        )
    }
}

#[derive(FromPyObject)]
enum ViaConfig {
    Top(PyViaTop2dConfig),
    Side(PyViaSide2dConfig),
}

#[derive(IntoPyObject)]
enum ViaResults {
    Top(PyTemResults2d),
    Side(PyViaSide2dResults),
}

/// Meshes and solves a via's cross-section. `scene` is meshed instead of `config.build()`, with
/// `mesher` instead of `config.mesher()`. Releases the GIL.
#[pyfunction]
#[pyo3(signature = (config, *, scene = None, mesher = None))]
fn solve(
    py: Python<'_>,
    config: ViaConfig,
    scene: Option<PyContinuousScene2d>,
    mesher: Option<PyMesher2d>,
) -> PyResult<ViaResults> {
    match config {
        ViaConfig::Top(config) => {
            let scene = scene.map_or_else(|| config.build(), Ok)?;
            let mesher = mesher.map_or_else(|| config.mesher(), Ok)?;
            let ViaTop2dResults { scene, discrete, mesh, tem, solutions, .. } = py
                .detach(|| {
                    profile_scope!("via_2d::solve_top");
                    via_top_2d::run_meshed_sync(&config.inner, mesher.mesh_design(scene)?)
                })
                .map_err(value_err)?;
            PyTemResults2d::new(py, scene, discrete, mesh, tem, solutions).map(ViaResults::Top)
        }
        ViaConfig::Side(config) => {
            let scene = scene.map_or_else(|| config.build(), Ok)?;
            let mesher = mesher.map_or_else(|| config.mesher(), Ok)?;
            let r: SingleEndedVia2dResults = py
                .detach(|| {
                    profile_scope!("via_2d::solve_side");
                    single_ended_via_side_2d::run_meshed_sync(
                        &config.inner,
                        mesher.mesh_design(scene)?,
                    )
                })
                .map_err(value_err)?;
            Ok(ViaResults::Side(PyViaSide2dResults {
                scene: Py::new(py, PyContinuousScene2d { inner: r.scene })?,
                discrete: Py::new(py, PyDiscreteScene2d::from(r.discrete))?,
                mesh: Py::new(py, PyMeshReport2d::from(r.mesh))?,
                solution: Py::new(py, PySolution2d::from(r.solution))?,
                capacitance_f: r.capacitance_f,
                capacitance_vacuum_f: r.capacitance_vacuum_f,
                inductance_h: r.inductance_h,
                z0_ohms: r.z0_ohms,
                propagation_delay_s: r.propagation_delay_s,
                resonant_freq_hz: r.resonant_freq_hz,
                dc_resistance_ohms: r.dc_resistance_ohms,
                eps_eff: r.eps_eff,
            }))
        }
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStitchingCage2d>()?;
    m.add_class::<PyAntipadPlane2d>()?;
    m.add_class::<PyCoaxAnalytics>()?;
    m.add_class::<PyViaTop2dConfig>()?;
    m.add_class::<PyViaCopperSpec>()?;
    m.add_class::<PyViaSide2dConfig>()?;
    m.add_class::<PyViaSide2dResults>()?;
    m.add_function(wrap_pyfunction!(solve, m)?)
}
