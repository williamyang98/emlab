//! `em_lab.antenna_3d`: antennas made of traces on a board, simulated in 3D FDTD, from a config to S11, gain and
//! efficiency. A config is any Python object that can draw itself, so antennas drawn in Python are measured too.

use std::{convert::Infallible, sync::Arc};

use antenna_3d::{
    AntennaConfig, AntennaDesign, AntennaFarField, AntennaPower, AntennaResults, AntennaRun, AntennaRunSettings,
    AntennaSimulation, FAR_FIELD_LABEL, InvertedFConfig, InvertedFShape, MeanderedArm, PORT_LABEL, PatchConfig,
    Resonance, SOURCE_LABEL, SPHERE_N_PHI, SPHERE_N_THETA, SlotConfig, SlotFeed, SlotMicrostrip, StraightArm,
};
use ec_fdtd_3d::pulsed_run::read_so_far;
use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1};
use pyo3::{exceptions::PyTypeError, prelude::*, types::{PyComplex, PyDict}};

use crate::{
    design_run::{DesignRun, pulsed_simulation_class, runtime_err},
    fdtd_3d::{PyContinuousScene, PyDiscreteScene, PyFarFieldResult, PyMeshReport, PyMesher, PyNtffProbeHandle},
    fields::{class_repr, set_fields},
    gpu::PyGpuContext,
    value_err,
};

// Configs --------------------------------------------------------------------------------------

/// An immutable class around `$inner`, with keyword arguments, `replace`, and a property for each field. The value of a
/// field goes through `$type` on its way from and to Python. `$check` says what is wrong with it. The stubs describe
/// the fields.
macro_rules! config_class {
    (
        $(#[$doc:meta])*
        $class:ident, $name:literal, $inner:ident, default: $default:expr, check: $check:expr,
        fields: { $($field:ident: $type:ty),* $(,)? },
        methods: { $($methods:tt)* } $(,)?
    ) => {
        $(#[$doc])*
        #[pyclass(name = $name, module = "em_lab.antenna_3d", frozen, eq, from_py_object)]
        #[derive(Clone, PartialEq)]
        pub struct $class {
            inner: $inner,
        }

        impl From<$inner> for $class {
            fn from(inner: $inner) -> Self {
                Self { inner }
            }
        }

        impl From<$class> for $inner {
            fn from(class: $class) -> Self {
                class.inner
            }
        }

        impl $class {
            fn changed(mut inner: $inner, function: &str, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
                set_fields(function, fields, |name, value| {
                    match name {
                        $(stringify!($field) => inner.$field = value.extract::<$type>()?.into(),)*
                        _ => return Ok(false),
                    }
                    Ok(true)
                })?;
                let check: fn(&$inner) -> Result<(), String> = $check;
                check(&inner).map_err(value_err)?;
                Ok(Self { inner })
            }
        }

        #[pymethods]
        impl $class {
            #[new]
            #[pyo3(signature = (**fields))]
            fn new(fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
                Self::changed($default, $name, fields)
            }

            /// A copy with the given fields changed.
            #[pyo3(signature = (**changes))]
            fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
                Self::changed(self.inner.clone(), "replace", changes)
            }

            $(
                #[getter]
                fn $field(&self) -> $type {
                    self.inner.$field.clone().into()
                }
            )*

            fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
                let fields = [$(
                    (stringify!($field), slf.getattr(stringify!($field))?.repr()?.to_string()),
                )*];
                Ok(class_repr($name, &fields))
            }

            $($methods)*
        }
    };
}

/// A [`config_class`] of a whole antenna.
macro_rules! antenna_class {
    (
        $(#[$doc:meta])*
        $class:ident, $name:literal, $inner:ident,
        fields: { $($fields:tt)* },
        methods: { $($methods:tt)* } $(,)?
    ) => {
        config_class! {
            $(#[$doc])*
            $class, $name, $inner, default: $inner::default(), check: $inner::validate,
            fields: { $($fields)* },
            methods: {
                $($methods)*

                /// The antenna in metres, with the port `"port1"` that S11 is measured at and the far-field box
                /// `"huygens_box"`.
                fn build(&self) -> PyResult<PyContinuousScene> {
                    self.inner.build().map(|inner| PyContinuousScene { inner }).map_err(value_err)
                }

                /// The mesher that `mesh` and `simulate` use.
                fn mesher(&self) -> PyMesher {
                    PyMesher { inner: self.inner.mesher() }
                }

                fn mesh(&self, py: Python<'_>) -> PyResult<(PyContinuousScene, PyDiscreteScene, PyMeshReport)> {
                    let (scene, discrete, report) = py.detach(|| self.inner.mesh()).map_err(value_err)?;
                    Ok((
                        PyContinuousScene { inner: scene },
                        PyDiscreteScene::from_inner(py, discrete),
                        PyMeshReport { inner: report },
                    ))
                }

                /// What a run has to know about the antenna, besides its scene.
                fn run_settings(&self) -> PyAntennaRunSettings {
                    self.inner.run_settings().into()
                }
            },
        }
    };
}

antenna_class! {
    /// A rectangular patch over a ground plane, fed by a microstrip that reaches into it between two notches. Immutable,
    /// and always valid: an impossible geometry raises `ValueError` when it is made.
    PyPatchConfig, "PatchConfig", PatchConfig,
    fields: {
        target_hz: f64,
        resolution_m: f64,
        epsilon_r: f64,
        loss_tangent: f64,
        copper_roughness_m: Option<f64>,
        substrate_height_m: f64,
        patch_length_m: f64,
        patch_width_m: f64,
        feed_width_m: f64,
        inset_length_m: f64,
        inset_gap_m: f64,
        feed_length_m: f64,
        gnd_margin_x_neg_m: f64,
        gnd_margin_x_pos_m: f64,
        gnd_margin_y_m: f64,
        air_side_m: f64,
        air_below_m: f64,
        air_above_m: f64,
        pml_cells: usize,
        ntff_pml_margin: usize,
        z_ref_ohms: f64,
        f_max_hz: f64,
        run_duration_s: f64,
    },
    methods: {
        #[staticmethod]
        fn rogers_10ghz() -> Self {
            PatchConfig::rogers_10ghz().into()
        }

        /// Every preset above.
        #[staticmethod]
        fn presets() -> Vec<Self> {
            vec![Self::rogers_10ghz()]
        }

        /// Where it should resonate, by the formulas of Balanis.
        #[getter]
        fn estimated_resonance_hz(&self) -> f64 {
            self.inner.estimated_resonance_hz()
        }

        /// How much of its power the patch should radiate, by the formulas of Jackson. Without the losses of its feed.
        #[getter]
        fn estimated_efficiency(&self) -> f64 {
            self.inner.estimated_efficiency()
        }

        /// The impedance of the feed, by formula.
        #[getter]
        fn feed_z0_ohms(&self) -> f64 {
            self.inner.feed_z0_ohms()
        }
    },
}

config_class! {
    /// An arm of an inverted-F that is straight, with two straight legs.
    PyStraightArm, "StraightArm", StraightArm, default: StraightArm::bluetooth(), check: |_| Ok(()),
    fields: {
        arm_length_m: f64,
        arm_width_m: f64,
        height_m: f64,
        ground_leg_width_m: f64,
        leg_gap_m: f64,
        feed_width_m: f64,
        feed_clearance_m: f64,
    },
    methods: {},
}

config_class! {
    /// An arm of an inverted-F that is folded towards the ground and back, with two straight legs.
    PyMeanderedArm, "MeanderedArm", MeanderedArm, default: MeanderedArm::bluetooth(), check: |_| Ok(()),
    fields: {
        arm_width_m: f64,
        height_m: f64,
        ground_leg_width_m: f64,
        leg_gap_m: f64,
        feed_width_m: f64,
        feed_clearance_m: f64,
        first_run_m: f64,
        folds: usize,
        fold_depth_m: f64,
        fold_gap_m: f64,
        top_run_m: f64,
        tip_length_m: f64,
    },
    methods: {},
}

/// What the published shape is called.
const TI_SWRU120: &str = "ti_swru120";

/// An [`InvertedFShape`]: the class of its arm, or [`TI_SWRU120`].
#[derive(IntoPyObject)]
enum PyShape {
    Straight(PyStraightArm),
    Meandered(PyMeanderedArm),
    Published(&'static str),
}

impl FromPyObject<'_, '_> for PyShape {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        if let Ok(arm) = object.extract() {
            return Ok(Self::Straight(arm));
        }
        if let Ok(arm) = object.extract() {
            return Ok(Self::Meandered(arm));
        }
        if object.extract::<String>().is_ok_and(|name| name == TI_SWRU120) {
            return Ok(Self::Published(TI_SWRU120));
        }
        let given = object.repr()?;
        Err(value_err(format!("a shape is a StraightArm, a MeanderedArm or '{TI_SWRU120}', not {given}")))
    }
}

impl From<InvertedFShape> for PyShape {
    fn from(shape: InvertedFShape) -> Self {
        match shape {
            InvertedFShape::Straight(arm) => Self::Straight(arm.into()),
            InvertedFShape::Meandered(arm) => Self::Meandered(arm.into()),
            InvertedFShape::TiSwru120 => Self::Published(TI_SWRU120),
        }
    }
}

impl From<PyShape> for InvertedFShape {
    fn from(shape: PyShape) -> Self {
        match shape {
            PyShape::Straight(arm) => Self::Straight(arm.into()),
            PyShape::Meandered(arm) => Self::Meandered(arm.into()),
            PyShape::Published(_) => Self::TiSwru120,
        }
    }
}

antenna_class! {
    /// An inverted-F at the end of a board that has ground on both sides. Immutable, and always valid: an impossible
    /// geometry raises `ValueError` when it is made.
    PyInvertedFConfig, "InvertedFConfig", InvertedFConfig,
    fields: {
        shape: PyShape,
        target_hz: f64,
        epsilon_r: f64,
        loss_tangent: f64,
        copper_roughness_m: Option<f64>,
        board_thickness_m: f64,
        board_width_m: f64,
        ground_length_m: f64,
        side_gap_m: f64,
        end_gap_m: f64,
        resolution_m: f64,
        edge_cell_m: f64,
        pml_cells: usize,
        ntff_pml_margin: usize,
        z_ref_ohms: f64,
        f_max_hz: f64,
        run_duration_s: f64,
    },
    methods: {
        #[staticmethod]
        fn bluetooth() -> Self {
            InvertedFConfig::bluetooth().into()
        }

        #[staticmethod]
        fn meandered_bluetooth() -> Self {
            InvertedFConfig::meandered_bluetooth().into()
        }

        #[staticmethod]
        fn ti_cc2430db() -> Self {
            InvertedFConfig::ti_cc2430db().into()
        }

        #[staticmethod]
        fn ti_cc2511_dongle() -> Self {
            InvertedFConfig::ti_cc2511_dongle().into()
        }

        /// Every preset above.
        #[staticmethod]
        fn presets() -> Vec<Self> {
            vec![Self::bluetooth(), Self::meandered_bluetooth(), Self::ti_cc2430db(), Self::ti_cc2511_dongle()]
        }

        /// A copy for another frequency, with `f_max_hz` and `run_duration_s` scaled along. The antenna stays as it is.
        fn with_target_hz(&self, target_hz: f64) -> PyResult<Self> {
            let mut inner = self.inner.clone();
            inner.set_target_hz(target_hz);
            inner.validate().map_err(value_err)?;
            Ok(inner.into())
        }

        /// From the ground's far end to the end of the board with the antenna.
        #[getter]
        fn board_length_m(&self) -> f64 {
            self.inner.board_length_m()
        }
    },
}

config_class! {
    /// A board with a slot in its ground below, and a trace on top that crosses the slot and ends open behind it.
    PySlotMicrostrip, "SlotMicrostrip", SlotMicrostrip, default: SlotMicrostrip::bluetooth(), check: |_| Ok(()),
    fields: {
        epsilon_r: f64,
        loss_tangent: f64,
        board_thickness_m: f64,
        feed_width_m: f64,
        feed_offset_m: f64,
        stub_length_m: f64,
    },
    methods: {},
}

/// A [`SlotFeed`]: the trace that feeds the slot, or `None` for a port in the slot of a bare plate.
#[derive(FromPyObject, IntoPyObject)]
#[pyo3(transparent)]
struct PySlotFeed(Option<PySlotMicrostrip>);

impl From<SlotFeed> for PySlotFeed {
    fn from(feed: SlotFeed) -> Self {
        Self(match feed {
            SlotFeed::Direct => None,
            SlotFeed::Microstrip(line) => Some(line.into()),
        })
    }
}

impl From<PySlotFeed> for SlotFeed {
    fn from(PySlotFeed(line): PySlotFeed) -> Self {
        line.map_or(Self::Direct, |line| Self::Microstrip(line.into()))
    }
}

antenna_class! {
    /// A narrow slot in the middle of a ground plane. Immutable, and always valid: an impossible geometry raises
    /// `ValueError` when it is made.
    PySlotConfig, "SlotConfig", SlotConfig,
    fields: {
        target_hz: f64,
        slot_length_m: f64,
        slot_width_m: f64,
        feed: PySlotFeed,
        ground_past_ends_m: f64,
        ground_beside_m: f64,
        copper_roughness_m: Option<f64>,
        resolution_m: f64,
        pml_cells: usize,
        ntff_pml_margin: usize,
        z_ref_ohms: f64,
        f_max_hz: f64,
        run_duration_s: f64,
    },
    methods: {
        #[staticmethod]
        fn bluetooth() -> Self {
            SlotConfig::bluetooth().into()
        }

        #[staticmethod]
        fn bare_plate_10ghz() -> Self {
            SlotConfig::bare_plate_10ghz().into()
        }

        /// Every preset above.
        #[staticmethod]
        fn presets() -> Vec<Self> {
            vec![Self::bluetooth(), Self::bare_plate_10ghz()]
        }

        /// A copy for another frequency, with `f_max_hz` and `run_duration_s` scaled along. The antenna stays as it is.
        fn with_target_hz(&self, target_hz: f64) -> PyResult<Self> {
            let mut inner = self.inner.clone();
            inner.set_target_hz(target_hz);
            inner.validate().map_err(value_err)?;
            Ok(inner.into())
        }

        /// Where the slot would resonate in an endless, thin plate in air. A board lowers it.
        #[getter]
        fn half_wave_hz(&self) -> f64 {
            self.inner.half_wave_hz()
        }
    },
}

// Runs -----------------------------------------------------------------------------------------

/// What a run has to know about an antenna, besides its scene. Immutable, and checked when it is made.
#[pyclass(name = "AntennaRunSettings", module = "em_lab.antenna_3d", frozen, eq, from_py_object, get_all)]
#[derive(Clone, PartialEq)]
pub struct PyAntennaRunSettings {
    f_max_hz: f64,
    run_duration_s: f64,
    band_hz: (f64, f64),
    expected_resonance_hz: f64,
    resonance_range_hz: (f64, f64),
}

impl From<AntennaRunSettings> for PyAntennaRunSettings {
    fn from(settings: AntennaRunSettings) -> Self {
        let AntennaRunSettings { f_max_hz, run_duration_s, band_hz, resonance_range_hz, expected_resonance_hz } = settings;
        Self { f_max_hz, run_duration_s, band_hz, expected_resonance_hz, resonance_range_hz }
    }
}

impl From<PyAntennaRunSettings> for AntennaRunSettings {
    fn from(settings: PyAntennaRunSettings) -> Self {
        let PyAntennaRunSettings { f_max_hz, run_duration_s, band_hz, expected_resonance_hz, resonance_range_hz } = settings;
        Self { f_max_hz, run_duration_s, band_hz, resonance_range_hz, expected_resonance_hz }
    }
}

#[pymethods]
impl PyAntennaRunSettings {
    /// The resonance is looked for in all of `band_hz` unless `resonance_range_hz` is given.
    #[new]
    #[pyo3(signature = (*, f_max_hz, run_duration_s, band_hz, expected_resonance_hz, resonance_range_hz = None))]
    fn new(
        f_max_hz: f64,
        run_duration_s: f64,
        band_hz: (f64, f64),
        expected_resonance_hz: f64,
        resonance_range_hz: Option<(f64, f64)>,
    ) -> PyResult<Self> {
        let resonance_range_hz = resonance_range_hz.unwrap_or(band_hz);
        let settings =
            AntennaRunSettings { f_max_hz, run_duration_s, band_hz, resonance_range_hz, expected_resonance_hz };
        settings.validate().map_err(value_err)?;
        Ok(settings.into())
    }

    fn __repr__(&self) -> String {
        class_repr("AntennaRunSettings", &[
            ("f_max_hz", format!("{:?}", self.f_max_hz)),
            ("run_duration_s", format!("{:?}", self.run_duration_s)),
            ("band_hz", format!("{:?}", self.band_hz)),
            ("expected_resonance_hz", format!("{:?}", self.expected_resonance_hz)),
            ("resonance_range_hz", format!("{:?}", self.resonance_range_hz)),
        ])
    }
}

/// An [`AntennaDesign`] in Python: one of the configs above, or any other object with `build`, `mesher` and
/// `run_settings`.
#[derive(Clone)]
pub struct PyAntennaDesign {
    object: Arc<Py<PyAny>>,
    inner: AntennaRunSettings,
}

impl FromPyObject<'_, '_> for PyAntennaDesign {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        for method in ["build", "mesher", "run_settings"] {
            if !object.hasattr(method)? {
                let class = object.get_type().name()?;
                return Err(PyTypeError::new_err(format!("an antenna needs the method {method}(), which {class} doesn't have")));
            }
        }
        let settings: PyAntennaRunSettings = object.call_method0("run_settings")?.extract()?;
        Ok(Self { object: Arc::new(object.to_owned().unbind()), inner: settings.into() })
    }
}

impl<'py> IntoPyObject<'py> for PyAntennaDesign {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = Infallible;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Infallible> {
        Ok(self.object.bind(py).clone())
    }
}

impl PyAntennaDesign {
    fn build(&self) -> PyResult<PyContinuousScene> {
        Python::attach(|py| Ok(self.object.bind(py).call_method0("build")?.extract()?))
    }

    fn mesher(&self) -> PyResult<PyMesher> {
        Python::attach(|py| Ok(self.object.bind(py).call_method0("mesher")?.extract()?))
    }
}

pulsed_simulation_class! {
    /// An antenna on the GPU, driven by a short pulse. Call `run`, or `step` it yourself, also through `simulation`, and
    /// read `results`.
    PyAntennaSimulation, "AntennaSimulation", "em_lab.antenna_3d",
    config: PyAntennaDesign,
    results: PyAntennaResults,
    runs: AntennaRun,
    bake: AntennaSimulation::from_meshed,
    methods: {
        /// The far-field box, for other cuts with `Simulation.eval_ntff_far_field` and its variants.
        #[getter]
        fn far_field_box(&self) -> PyNtffProbeHandle {
            PyNtffProbeHandle { inner: self.design.run.far_field_box().clone() }
        }

        /// The results so far like `results`, but waits for every sample and works out the far field from the fields so
        /// far. Releases the GIL.
        fn evaluate(&self, py: Python<'_>) -> PyResult<PyAntennaResults> {
            self.design.with_sim(py, |run, sim| pollster::block_on(read_so_far(run, sim)))?;
            self.results(py)
        }
    },
}

// Results --------------------------------------------------------------------------------------

/// Where an antenna takes in the most power.
#[pyclass(name = "Resonance", module = "em_lab.antenna_3d", frozen)]
pub struct PyResonance {
    inner: Resonance,
}

#[pymethods]
impl PyResonance {
    #[getter]
    fn freq_hz(&self) -> f64 {
        self.inner.freq_hz
    }

    #[getter]
    fn s11_db(&self) -> f64 {
        self.inner.s11_db
    }

    /// The ends of the band around it in which S11 is below -10 dB, or `None` if it isn't that low, or still is at the
    /// end of the frequencies.
    #[getter]
    fn band_hz(&self) -> Option<(f64, f64)> {
        self.inner.band_hz
    }

    /// The width of `band_hz`.
    #[getter]
    fn bandwidth_hz(&self) -> Option<f64> {
        self.inner.bandwidth_hz()
    }

    fn __repr__(&self) -> String {
        format!("Resonance({:.4} GHz, {:.1} dB)", self.inner.freq_hz * 1e-9, self.inner.s11_db)
    }
}

/// Where the power of the source goes at one frequency. Only the ratios mean something: the unit is that of a pulse.
#[pyclass(name = "AntennaPower", module = "em_lab.antenna_3d", frozen, get_all)]
pub struct PyAntennaPower {
    /// What the source would give to a matched load.
    available: f64,
    /// The part of it that goes into the antenna and its feed, and doesn't come back.
    accepted: f64,
    /// The part of that which gets away from the board. The rest becomes heat.
    radiated: f64,
}

#[pymethods]
impl PyAntennaPower {
    fn __repr__(&self) -> String {
        format!(
            "AntennaPower({:.1} % accepted, {:.1} % radiated)",
            100.0 * self.accepted / self.available,
            100.0 * self.radiated / self.available
        )
    }
}

/// The far field of an antenna at the recorded frequency nearest to its resonance.
#[pyclass(name = "AntennaFarField", module = "em_lab.antenna_3d", frozen)]
pub struct PyAntennaFarField {
    inner: AntennaFarField,
}

#[pymethods]
impl PyAntennaFarField {
    #[getter]
    fn freq_hz(&self) -> f64 {
        self.inner.freq_hz()
    }

    /// Once round from straight up, over +x and back over -x, in 361 directions.
    #[getter]
    fn xz_plane(&self) -> PyFarFieldResult {
        PyFarFieldResult { inner: self.inner.xz_plane.clone() }
    }

    /// The same over +y and back over -y.
    #[getter]
    fn yz_plane(&self) -> PyFarFieldResult {
        PyFarFieldResult { inner: self.inner.yz_plane.clone() }
    }

    /// All directions, in rows of `sphere_shape[1]` azimuths.
    #[getter]
    fn sphere(&self) -> PyFarFieldResult {
        PyFarFieldResult { inner: self.inner.sphere.clone() }
    }

    #[getter]
    fn sphere_shape(&self) -> (usize, usize) {
        (SPHERE_N_THETA, SPHERE_N_PHI)
    }

    #[getter]
    fn power(&self) -> PyAntennaPower {
        let AntennaPower { available, accepted, radiated } = self.inner.power;
        PyAntennaPower { available, accepted, radiated }
    }

    /// The part of the power it takes in that the antenna radiates: 1 without losses.
    #[getter]
    fn efficiency(&self) -> f64 {
        self.inner.efficiency()
    }

    /// The highest directivity in any direction.
    #[getter]
    fn directivity_dbi(&self) -> f64 {
        self.inner.peak_dbi()
    }

    /// The directivity, less what is lost as heat.
    #[getter]
    fn gain_dbi(&self) -> f64 {
        self.inner.gain_dbi()
    }

    /// The gain, less what comes back to the source.
    #[getter]
    fn realized_gain_dbi(&self) -> f64 {
        self.inner.realized_gain_dbi()
    }

    /// How much more goes straight up than straight down.
    #[getter]
    fn front_to_back_db(&self) -> f64 {
        self.inner.front_to_back_db()
    }

    /// The width of the beam between its half-power points in the XZ and the YZ plane, if it points straight up.
    #[getter]
    fn beamwidths_deg(&self) -> (Option<f64>, Option<f64>) {
        self.inner.beamwidths_deg().into()
    }

    fn __repr__(&self) -> String {
        format!(
            "AntennaFarField({:.4} GHz, gain {:.2} dBi, efficiency {:.3})",
            self.inner.freq_hz() * 1e-9,
            self.inner.gain_dbi(),
            self.inner.efficiency()
        )
    }
}

/// What a run has measured so far: the match at the port, and the far field.
#[pyclass(name = "AntennaResults", module = "em_lab.antenna_3d", frozen)]
pub struct PyAntennaResults {
    inner: AntennaResults,
}

impl PyAntennaResults {
    fn new(_py: Python<'_>, inner: AntennaResults) -> PyResult<Self> {
        Ok(Self { inner })
    }
}

#[pymethods]
impl PyAntennaResults {
    /// Whether the run is over and every sample has been read back.
    #[getter]
    fn complete(&self) -> bool {
        self.inner.complete
    }

    /// The time between the samples of the port.
    #[getter]
    fn dt_s(&self) -> f64 {
        self.inner.mesh.dt_s
    }

    /// The voltage into the antenna at its port, a sample for each step.
    #[getter]
    fn port_voltage_v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.port_voltage_v.clone().into_pyarray(py)
    }

    /// The current into the antenna at its port, half a step after each voltage.
    #[getter]
    fn port_current_a<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.port_current_a.clone().into_pyarray(py)
    }

    /// The frequencies of `s11` and `z_in_ohms`. Empty at the start of a run.
    #[getter]
    fn freqs_hz<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.freqs_hz.clone().into_pyarray(py)
    }

    /// The reflection at the port, relative to `z_ref_ohms`.
    #[getter]
    fn s11<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<Complex64>> {
        self.inner.s11.clone().into_pyarray(py)
    }

    /// The size of `s11` in dB, and -45 dB where it is less.
    #[getter]
    fn s11_db<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.s11_db().into_pyarray(py)
    }

    /// The impedance at the port.
    #[getter]
    fn z_in_ohms<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<Complex64>> {
        self.inner.z_in_ohms.clone().into_pyarray(py)
    }

    /// The resistance of the source.
    #[getter]
    fn z_ref_ohms(&self) -> f64 {
        self.inner.z_ref_ohms
    }

    /// Where S11 is lowest, or `None` at the start of a run.
    #[getter]
    fn resonance(&self) -> Option<PyResonance> {
        self.inner.resonance().map(|inner| PyResonance { inner })
    }

    /// How much S11 still changed in the last 15 % of the run, where 1 is all of the wave. `None` until it is complete.
    #[getter]
    fn s11_drift(&self) -> Option<f64> {
        self.inner.s11_drift
    }

    /// Whether the antenna had died down at the end of the run. If not, give it a longer `run_duration_s`. `None` until
    /// the run is complete.
    #[getter]
    fn was_long_enough(&self) -> Option<bool> {
        self.inner.was_long_enough()
    }

    /// `None` until it is evaluated, which happens at the end of a run and in `AntennaSimulation.evaluate`.
    #[getter]
    fn far_field(&self) -> Option<PyAntennaFarField> {
        self.inner.far_field.clone().map(|inner| PyAntennaFarField { inner })
    }

    /// S11 in dB and the impedance at `freq_hz`, or `None` outside of `freqs_hz`.
    fn match_at<'py>(&self, py: Python<'py>, freq_hz: f64) -> Option<(f64, Bound<'py, PyComplex>)> {
        let (s11_db, z) = self.inner.match_at(freq_hz)?;
        Some((s11_db, PyComplex::from_doubles(py, z.re, z.im)))
    }

    /// The highest S11 in dB between two frequencies, or `None` if they aren't both within `freqs_hz`.
    fn worst_s11_db(&self, lowest_hz: f64, highest_hz: f64) -> Option<f64> {
        self.inner.worst_s11_db(lowest_hz, highest_hz)
    }

    fn __repr__(&self) -> String {
        let progress = if self.inner.complete { "complete" } else { "so far" };
        let resonance = self.resonance().map_or_else(String::new, |r| format!(", {}", r.__repr__()));
        let far_field = self.far_field().map_or_else(String::new, |f| format!(", {}", f.__repr__()));
        format!("AntennaResults({progress}{resonance}{far_field})")
    }
}

// Tuning ---------------------------------------------------------------------------------------

/// One of the antennas that have a length to tune.
#[derive(FromPyObject, IntoPyObject)]
enum PyAntennaConfig {
    Patch(PyPatchConfig),
    InvertedF(PyInvertedFConfig),
    Slot(PySlotConfig),
}

impl From<PyAntennaConfig> for AntennaConfig {
    fn from(config: PyAntennaConfig) -> Self {
        match config {
            PyAntennaConfig::Patch(config) => Self::Patch(config.into()),
            PyAntennaConfig::InvertedF(config) => Self::InvertedF(config.into()),
            PyAntennaConfig::Slot(config) => Self::Slot(config.into()),
        }
    }
}

impl From<AntennaConfig> for PyAntennaConfig {
    fn from(config: AntennaConfig) -> Self {
        match config {
            AntennaConfig::Patch(config) => Self::Patch(config.into()),
            AntennaConfig::InvertedF(config) => Self::InvertedF(config.into()),
            AntennaConfig::Slot(config) => Self::Slot(config.into()),
        }
    }
}

/// Runs one antenna of the tuning, stopping on Ctrl-C like `simulate`.
fn run_one(py: Python<'_>, context: &PyGpuContext, config: &AntennaConfig) -> PyResult<AntennaResults> {
    let stream = context.inner.stream(Some("antenna_3d_tune"));
    let (simulation, scene, discrete, report) =
        py.detach(|| AntennaSimulation::from_config(stream, config)).map_err(runtime_err)?;
    let design = DesignRun::new(py, simulation.into_parts(), (scene, discrete, report))?;
    design.finish(py)?;
    let steps = design.current_step(py)?;
    Ok(py.detach(|| ec_fdtd_3d::PulsedRun::results(&design.run, steps)))
}

/// Changes the length of an antenna until it resonates at its `target_hz`, and returns `(config, results)` of the run that
/// came closest. Releases the GIL.
#[pyfunction]
fn tune(
    py: Python<'_>,
    context: &PyGpuContext,
    config: PyAntennaConfig,
) -> PyResult<(PyAntennaConfig, PyAntennaResults)> {
    let mut tuning = AntennaConfig::from(config).tuning().map_err(value_err)?;
    while let Some(next) = tuning.next_config() {
        let results = run_one(py, context, &next)?;
        tuning.record(next, results).map_err(runtime_err)?;
    }
    let best = tuning.best().ok_or_else(|| runtime_err("the tuning found no antenna"))?;
    Ok((best.config.clone().into(), PyAntennaResults::new(py, best.results.clone())?))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPatchConfig>()?;
    m.add_class::<PyInvertedFConfig>()?;
    m.add_class::<PyStraightArm>()?;
    m.add_class::<PyMeanderedArm>()?;
    m.add_class::<PySlotConfig>()?;
    m.add_class::<PySlotMicrostrip>()?;
    m.add_class::<PyAntennaRunSettings>()?;
    m.add_class::<PyAntennaSimulation>()?;
    m.add_class::<PyAntennaResults>()?;
    m.add_class::<PyAntennaFarField>()?;
    m.add_class::<PyAntennaPower>()?;
    m.add_class::<PyResonance>()?;
    m.add_function(wrap_pyfunction!(simulate, m)?)?;
    m.add_function(wrap_pyfunction!(tune, m)?)?;
    m.add("PORT_LABEL", PORT_LABEL)?;
    m.add("SOURCE_LABEL", SOURCE_LABEL)?;
    m.add("FAR_FIELD_LABEL", FAR_FIELD_LABEL)
}
