//! `em_lab.rf_math`: the `rf_math` crate's formulas, pulses and S-parameter extraction. No GPU.

use ndarray::Zip;
use num_complex::Complex64;
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArrayLike1, PyArrayLikeDyn, PyArrayMethods};
use pyo3::{prelude::*, types::PyAny};
use rf_math::{
    ArrayTaper, CoupledMicrostripAnalytics, CoupledStriplineAnalytics, DiffCoaxAnalytics, LineMode,
    LineModes, MicrostripAnalytics, StriplineAnalytics, TdrProfile, TdrRegion, TdrSection,
    TwoPortNetworkResult,
};

use crate::{
    fields::{class_repr, float_repr},
    value_err,
};

/// A real 1D array argument: anything `numpy.asarray` takes, converted to `float64`.
type Reals<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;
type RealArray<'py> = Bound<'py, PyArray1<f64>>;
type ComplexArray<'py> = Bound<'py, PyArray1<Complex64>>;

fn reals(x: &Reals<'_>) -> Vec<f64> {
    x.as_array().to_vec()
}

fn require(ok: bool, message: &str) -> PyResult<()> {
    if ok { Ok(()) } else { Err(value_err(message)) }
}

/// A read-only Python class with the fields of a struct of numbers.
macro_rules! analytics_class {
    ($(#[$doc:meta])* $class:ident, $name:literal, $inner:ident { $($field:ident: $ty:ty),* $(,)? }) => {
        $(#[$doc])*
        #[pyclass(name = $name, module = "em_lab.rf_math", frozen, eq, get_all)]
        #[derive(PartialEq)]
        pub struct $class { $($field: $ty),* }

        impl From<$inner> for $class {
            fn from(a: $inner) -> Self {
                Self { $($field: a.$field),* }
            }
        }

        #[pymethods]
        impl $class {
            fn __repr__(&self) -> String {
                class_repr($name, &[$((stringify!($field), float_repr(self.$field))),*])
            }
        }
    };
}

analytics_class! {
    /// Analytical quasi-static microstrip parameters.
    PyMicrostripAnalytics, "MicrostripAnalytics", MicrostripAnalytics {
        z0_ohms: f64,
        eps_eff: f64,
        phase_velocity_m_s: f64,
        effective_width_m: f64,
        width_over_height: f64,
    }
}

analytics_class! {
    /// Analytical quasi-static parameters of an edge-coupled microstrip pair.
    PyCoupledMicrostripAnalytics, "CoupledMicrostripAnalytics", CoupledMicrostripAnalytics {
        z0_single_ohms: f64,
        eps_eff_single: f64,
        z0_even_ohms: f64,
        z0_odd_ohms: f64,
        z_diff_ohms: f64,
        z_common_ohms: f64,
        z0_geom_mean_ohms: f64,
        coupling_k: f64,
        coupling_db: f64,
        eps_eff_even: f64,
        eps_eff_odd: f64,
        vp_even_m_s: f64,
        vp_odd_m_s: f64,
        modal_velocity_skew: f64,
        width_over_height: f64,
        gap_over_height: f64,
    }
}

analytics_class! {
    /// Analytical quasi-TEM stripline parameters.
    PyStriplineAnalytics, "StriplineAnalytics", StriplineAnalytics {
        z0_ohms: f64,
        eps_eff: f64,
        phase_velocity_m_s: f64,
        total_plate_spacing_m: f64,
    }
}

analytics_class! {
    /// Analytical parameters of a symmetric edge-coupled stripline pair.
    PyCoupledStriplineAnalytics, "CoupledStriplineAnalytics", CoupledStriplineAnalytics {
        z0_even_ohms: f64,
        z0_odd_ohms: f64,
        z_diff_ohms: f64,
        z_common_ohms: f64,
        coupling_k: f64,
        coupling_db: f64,
        eps_eff: f64,
        phase_velocity_m_s: f64,
    }
}

analytics_class! {
    /// Modal impedances of a differential via pair. The common-mode fields are `None` without
    /// return vias.
    PyDiffCoaxAnalytics, "DiffCoaxAnalytics", DiffCoaxAnalytics {
        z_diff_ohms: f64,
        z_common_ohms: Option<f64>,
        z0_odd_ohms: f64,
        z0_even_ohms: Option<f64>,
        coupling_k: Option<f64>,
    }
}

// Transmission lines ---------------------------------------------------------------------------

/// One wave on a lossless line. Its impedance and permittivity fix everything else.
#[pyclass(name = "LineMode", module = "em_lab.rf_math", frozen, eq)]
#[derive(PartialEq)]
pub struct PyLineMode {
    inner: LineMode,
}

#[pymethods]
impl PyLineMode {
    #[new]
    fn new(z0_ohms: f64, eps_eff: f64) -> PyResult<Self> {
        let positive = |x: f64| x > 0.0 && x.is_finite();
        require(positive(z0_ohms) && positive(eps_eff), "z0_ohms and eps_eff must be positive")?;
        Ok(Self { inner: LineMode { z0_ohms, eps_eff } })
    }

    #[getter]
    fn z0_ohms(&self) -> f64 {
        self.inner.z0_ohms
    }

    #[getter]
    fn eps_eff(&self) -> f64 {
        self.inner.eps_eff
    }

    #[getter]
    fn phase_velocity_m_s(&self) -> f64 {
        self.inner.phase_velocity_m_s()
    }

    #[getter]
    fn delay_s_per_m(&self) -> f64 {
        self.inner.delay_s_per_m()
    }

    #[getter]
    fn inductance_h_per_m(&self) -> f64 {
        self.inner.inductance_h_per_m()
    }

    #[getter]
    fn capacitance_f_per_m(&self) -> f64 {
        self.inner.capacitance_f_per_m()
    }

    fn __repr__(&self) -> String {
        class_repr(
            "LineMode",
            &[
                ("z0_ohms", float_repr(self.inner.z0_ohms)),
                ("eps_eff", float_repr(self.inner.eps_eff)),
            ],
        )
    }
}

/// The modes of a trace or a symmetric pair. Those that do not apply, or were not measured, are
/// `None`.
#[pyclass(name = "LineModes", module = "em_lab.rf_math", frozen, eq)]
#[derive(PartialEq)]
pub struct PyLineModes {
    pub(crate) inner: LineModes,
}

#[pymethods]
impl PyLineModes {
    /// The only mode of a single trace.
    #[getter]
    fn single(&self) -> Option<PyLineMode> {
        self.inner.single.map(|inner| PyLineMode { inner })
    }

    /// Each trace of a pair against ground, with both driven alike.
    #[getter]
    fn even(&self) -> Option<PyLineMode> {
        self.inner.even.map(|inner| PyLineMode { inner })
    }

    /// Each trace of a pair against ground, with the two driven against each other.
    #[getter]
    fn odd(&self) -> Option<PyLineMode> {
        self.inner.odd.map(|inner| PyLineMode { inner })
    }

    /// The odd mode seen between the two traces: twice its impedance.
    #[getter]
    fn differential(&self) -> Option<PyLineMode> {
        self.inner.differential().map(|inner| PyLineMode { inner })
    }

    /// The even mode seen from both traces in parallel: half its impedance.
    #[getter]
    fn common(&self) -> Option<PyLineMode> {
        self.inner.common().map(|inner| PyLineMode { inner })
    }

    /// `(even.z0_ohms - odd.z0_ohms) / (even.z0_ohms + odd.z0_ohms)`.
    #[getter]
    fn coupling_k(&self) -> Option<f64> {
        self.inner.coupling_k()
    }

    fn __repr__(&self) -> String {
        let repr = |mode: Option<PyLineMode>| mode.map_or_else(|| "None".to_owned(), |m| m.__repr__());
        class_repr(
            "LineModes",
            &[
                ("single", repr(self.single())),
                ("even", repr(self.even())),
                ("odd", repr(self.odd())),
            ],
        )
    }
}

#[pyfunction]
#[pyo3(signature = (width_m, height_m, epsilon_r, thickness_m = 0.0))]
fn microstrip_hammerstad_jensen(
    width_m: f64,
    height_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> PyResult<PyMicrostripAnalytics> {
    rf_math::microstrip_hammerstad_jensen(width_m, height_m, epsilon_r, thickness_m)
        .map(Into::into)
        .map_err(value_err)
}

#[pyfunction]
#[pyo3(signature = (width_m, height_m, epsilon_r, thickness_m = 0.0))]
fn microstrip_wheeler(
    width_m: f64,
    height_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> PyResult<PyMicrostripAnalytics> {
    rf_math::microstrip_wheeler(width_m, height_m, epsilon_r, thickness_m)
        .map(Into::into)
        .map_err(value_err)
}

#[pyfunction]
#[pyo3(signature = (z0_ohms, height_m, epsilon_r, thickness_m = 0.0))]
fn microstrip_width_for_z0(
    z0_ohms: f64,
    height_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> PyResult<f64> {
    rf_math::microstrip_width_for_z0(z0_ohms, height_m, epsilon_r, thickness_m).map_err(value_err)
}

#[pyfunction]
#[pyo3(signature = (width_m, gap_m, height_m, epsilon_r, thickness_m = 0.0))]
fn coupled_microstrip_kirschning_jansen(
    width_m: f64,
    gap_m: f64,
    height_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> PyResult<PyCoupledMicrostripAnalytics> {
    rf_math::coupled_microstrip_kirschning_jensen(width_m, gap_m, height_m, epsilon_r, thickness_m)
        .map(Into::into)
        .map_err(value_err)
}

#[pyfunction]
#[pyo3(signature = (z_diff_ohms, gap_m, height_m, epsilon_r, thickness_m = 0.0))]
fn coupled_microstrip_width_for_zdiff(
    z_diff_ohms: f64,
    gap_m: f64,
    height_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> PyResult<f64> {
    rf_math::coupled_microstrip_width_for_zdiff(z_diff_ohms, gap_m, height_m, epsilon_r, thickness_m)
        .map_err(value_err)
}

#[pyfunction]
#[pyo3(signature = (width_m, height_below_m, er_below, height_above_m, er_above, thickness_m = 0.0))]
fn stripline_cohn(
    width_m: f64,
    height_below_m: f64,
    er_below: f64,
    height_above_m: f64,
    er_above: f64,
    thickness_m: f64,
) -> PyResult<PyStriplineAnalytics> {
    rf_math::stripline_cohn(width_m, height_below_m, er_below, height_above_m, er_above, thickness_m)
        .map(Into::into)
        .map_err(value_err)
}

#[pyfunction]
#[pyo3(signature = (width_m, gap_m, plate_spacing_m, epsilon_r, thickness_m = 0.0))]
fn coupled_stripline_cohn(
    width_m: f64,
    gap_m: f64,
    plate_spacing_m: f64,
    epsilon_r: f64,
    thickness_m: f64,
) -> PyResult<PyCoupledStriplineAnalytics> {
    rf_math::coupled_stripline_cohn(width_m, gap_m, plate_spacing_m, epsilon_r, thickness_m)
        .map(Into::into)
        .map_err(value_err)
}

#[pyfunction]
#[pyo3(signature = (width_m, height_m, epsilon_r = 1.0, mu_r = 1.0))]
fn parallel_plate_impedance(
    width_m: f64,
    height_m: f64,
    epsilon_r: f64,
    mu_r: f64,
) -> PyResult<f64> {
    rf_math::parallel_plate_impedance(width_m, height_m, epsilon_r, mu_r).map_err(value_err)
}

// Vias -----------------------------------------------------------------------------------------

#[pyfunction]
fn coax_cage_impedance(
    barrel_radius_m: f64,
    cage_radius_m: f64,
    rod_radius_m: f64,
    rods: usize,
    epsilon_r: f64,
) -> PyResult<f64> {
    rf_math::coax_cage_impedance(barrel_radius_m, cage_radius_m, rod_radius_m, rods, epsilon_r)
        .map_err(value_err)
}

#[pyfunction]
#[pyo3(signature = (barrel_radius_m, cage_radius_m, rod_radius_m, rods, epsilon_r, points = 48))]
fn coax_cage_impedance_2d(
    py: Python<'_>,
    barrel_radius_m: f64,
    cage_radius_m: f64,
    rod_radius_m: f64,
    rods: usize,
    epsilon_r: f64,
    points: usize,
) -> PyResult<f64> {
    py.detach(|| {
        rf_math::coax_cage_impedance_2d(
            barrel_radius_m,
            cage_radius_m,
            rod_radius_m,
            rods,
            epsilon_r,
            points,
        )
    })
    .map_err(value_err)
}

#[pyfunction]
#[pyo3(signature = (barrel_radius_m, via_pitch_m, rod_positions, rod_radius_m, epsilon_r, points = 48))]
fn diff_coax_cage_impedance_2d(
    py: Python<'_>,
    barrel_radius_m: f64,
    via_pitch_m: f64,
    rod_positions: Vec<(f64, f64)>,
    rod_radius_m: f64,
    epsilon_r: f64,
    points: usize,
) -> PyResult<PyDiffCoaxAnalytics> {
    py.detach(|| {
        rf_math::diff_coax_cage_impedance_2d(
            barrel_radius_m,
            via_pitch_m,
            &rod_positions,
            rod_radius_m,
            epsilon_r,
            points,
        )
    })
    .map(Into::into)
    .map_err(value_err)
}

// Pulses ---------------------------------------------------------------------------------------

fn check_pulse(dt: f64, f_max_hz: f64) -> PyResult<()> {
    require(dt > 0.0 && f_max_hz > 0.0, "dt and f_max_hz must be positive")
}

#[pyfunction]
#[pyo3(signature = (
    dt,
    f_max_hz,
    num_steps,
    amplitude = 1.0,
    attenuation_db_at_fmax = 20.0,
    delay_sigmas = 5.0
))]
fn recommended_gaussian_pulse<'py>(
    py: Python<'py>,
    dt: f64,
    f_max_hz: f64,
    num_steps: usize,
    amplitude: f64,
    attenuation_db_at_fmax: f64,
    delay_sigmas: f64,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    check_pulse(dt, f_max_hz)?;
    Ok(rf_math::recommended_gaussian_pulse(
        dt,
        f_max_hz,
        num_steps,
        amplitude,
        attenuation_db_at_fmax,
        delay_sigmas,
    )
    .into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (dt, f_max_hz, attenuation_db_at_fmax = 20.0, delay_sigmas = 5.0))]
fn gaussian_pulse_steps(
    dt: f64,
    f_max_hz: f64,
    attenuation_db_at_fmax: f64,
    delay_sigmas: f64,
) -> PyResult<usize> {
    check_pulse(dt, f_max_hz)?;
    Ok(rf_math::gaussian_pulse_steps(dt, f_max_hz, attenuation_db_at_fmax, delay_sigmas))
}

#[pyfunction]
#[pyo3(signature = (dt, f_max_hz, num_steps = None))]
fn bipolar_gaussian_pulse(
    py: Python<'_>,
    dt: f64,
    f_max_hz: f64,
    num_steps: Option<usize>,
) -> PyResult<Bound<'_, PyArray1<f32>>> {
    check_pulse(dt, f_max_hz)?;
    Ok(match num_steps {
        Some(n) => rf_math::bipolar_gaussian_pulse(dt, f_max_hz, n),
        None => rf_math::bipolar_gaussian_pulse_timed(dt, f_max_hz),
    }
    .into_pyarray(py))
}

// Port spectra and S-parameters ----------------------------------------------------------------

fn check_traces(traces: &[&Vec<f64>], dt: f64, record_stride: usize) -> PyResult<()> {
    let n = traces[0].len();
    require(
        n > 0 && traces.iter().all(|t| t.len() == n),
        "the port traces must be non-empty and the same length",
    )?;
    require(dt > 0.0, "dt must be positive")?;
    require(record_stride >= 1, "record_stride must be >= 1")
}

#[pyfunction]
#[pyo3(signature = (v_t, i_t, dt, record_stride = 1, min_nfft = 0))]
fn compute_port_spectrum<'py>(
    py: Python<'py>,
    v_t: Reals<'py>,
    i_t: Reals<'py>,
    dt: f64,
    record_stride: usize,
    min_nfft: usize,
) -> PyResult<(RealArray<'py>, ComplexArray<'py>, ComplexArray<'py>)> {
    let (v, i) = (reals(&v_t), reals(&i_t));
    check_traces(&[&v, &i], dt, record_stride)?;
    let (f, v_f, i_f) =
        py.detach(|| rf_math::compute_port_spectrum(&v, &i, dt, record_stride, min_nfft));
    Ok((f.into_pyarray(py), v_f.into_pyarray(py), i_f.into_pyarray(py)))
}

/// Frequency-domain line parameters and S-parameters between two ports. Every access to an array
/// returns a new copy.
#[pyclass(name = "TwoPortNetworkResult", module = "em_lab.rf_math", frozen)]
pub struct PyTwoPortNetworkResult {
    pub(crate) inner: TwoPortNetworkResult,
}

/// The class's getters, one per array of [`TwoPortNetworkResult`].
macro_rules! two_port_getters {
    ($($field:ident: $ty:ty),* $(,)?) => {
        #[pymethods]
        impl PyTwoPortNetworkResult {
            $(
                #[getter]
                fn $field<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<$ty>> {
                    self.inner.$field.clone().into_pyarray(py)
                }
            )*

            #[getter]
            fn z_ref_ohms(&self) -> f64 {
                self.inner.z_ref_ohms
            }

            fn __repr__(&self) -> String {
                format!(
                    "TwoPortNetworkResult({} frequencies, z_ref_ohms={:?})",
                    self.inner.freqs_hz.len(),
                    self.inner.z_ref_ohms
                )
            }
        }
    };
}

two_port_getters! {
    freqs_hz: f64,
    z0_port1: Complex64,
    z0_port2: Complex64,
    eps_eff: f64,
    s11: Complex64,
    s21: Complex64,
    v1_f: Complex64,
    i1_f: Complex64,
    v2_f: Complex64,
    i2_f: Complex64,
}

#[pyfunction]
#[pyo3(signature = (
    v1_t,
    i1_t,
    v2_t,
    i2_t,
    dt,
    port_separation_m,
    z_ref_ohms = None,
    record_stride = 1,
    min_nfft = 0
))]
#[allow(clippy::too_many_arguments)]
fn extract_two_port_network(
    py: Python<'_>,
    v1_t: Reals<'_>,
    i1_t: Reals<'_>,
    v2_t: Reals<'_>,
    i2_t: Reals<'_>,
    dt: f64,
    port_separation_m: f64,
    z_ref_ohms: Option<f64>,
    record_stride: usize,
    min_nfft: usize,
) -> PyResult<PyTwoPortNetworkResult> {
    let [v1, i1, v2, i2] = [&v1_t, &i1_t, &v2_t, &i2_t].map(reals);
    check_traces(&[&v1, &i1, &v2, &i2], dt, record_stride)?;
    require(port_separation_m > 0.0, "port_separation_m must be positive")?;
    require(z_ref_ohms.is_none_or(|z| z > 0.0), "z_ref_ohms must be positive")?;
    let inner = py.detach(|| {
        rf_math::extract_two_port_network(
            &v1,
            &i1,
            &v2,
            &i2,
            dt,
            port_separation_m,
            z_ref_ohms,
            record_stride,
            min_nfft,
        )
    });
    Ok(PyTwoPortNetworkResult { inner })
}

#[pyfunction]
fn extract_thru_deembedded_sparams<'py>(
    py: Python<'py>,
    dut: &PyTwoPortNetworkResult,
    thru: &PyTwoPortNetworkResult,
) -> PyResult<(ComplexArray<'py>, ComplexArray<'py>)> {
    require(
        dut.inner.freqs_hz == thru.inner.freqs_hz,
        "dut and thru must share the same frequencies",
    )?;
    let (s11, s21) = rf_math::extract_thru_deembedded_sparams(&dut.inner, &thru.inner);
    Ok((s11.into_pyarray(py), s21.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (
    freqs_hz,
    z_port,
    z_section,
    eps_eff_section,
    length_m,
    feed_length_m = 0.0,
    eps_eff_feed = None
))]
#[allow(clippy::too_many_arguments)]
fn cascaded_line_sparams<'py>(
    py: Python<'py>,
    freqs_hz: Reals<'py>,
    z_port: f64,
    z_section: f64,
    eps_eff_section: f64,
    length_m: f64,
    feed_length_m: f64,
    eps_eff_feed: Option<f64>,
) -> (ComplexArray<'py>, ComplexArray<'py>) {
    let (s11, s21) = rf_math::cascaded_line_sparams(
        &reals(&freqs_hz),
        z_port,
        z_section,
        eps_eff_section,
        length_m,
        feed_length_m,
        eps_eff_feed,
    );
    (s11.into_pyarray(py), s21.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (incident, reflected, z_ref_ohms = 50.0))]
fn tdr_step_impedance<'py>(
    py: Python<'py>,
    incident: Reals<'py>,
    reflected: Reals<'py>,
    z_ref_ohms: f64,
) -> PyResult<(RealArray<'py>, RealArray<'py>)> {
    let (a, b) = (reals(&incident), reals(&reflected));
    require(
        !a.is_empty() && a.len() == b.len(),
        "incident and reflected must be non-empty and the same length",
    )?;
    let (rho, z) = rf_math::tdr_step_impedance(&a, &b, z_ref_ohms);
    Ok((rho.into_pyarray(py), z.into_pyarray(py)))
}

/// A uniform stretch of the path that a TDR trace looks down.
#[pyclass(name = "TdrSection", module = "em_lab.rf_math", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyTdrSection {
    pub(crate) inner: TdrSection,
}

#[pymethods]
impl PyTdrSection {
    #[new]
    fn new(name: String, length_m: f64, velocity_m_s: f64) -> PyResult<Self> {
        require(
            length_m.is_finite() && length_m > 0.0,
            "length_m must be finite and positive",
        )?;
        require(
            velocity_m_s.is_finite() && velocity_m_s > 0.0,
            "velocity_m_s must be finite and positive",
        )?;
        Ok(Self {
            inner: TdrSection::new(name, length_m, velocity_m_s),
        })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn length_m(&self) -> f64 {
        self.inner.length_m
    }

    /// Phase velocity along the section.
    #[getter]
    fn velocity_m_s(&self) -> f64 {
        self.inner.velocity_m_s
    }

    /// Time to the end of the section and back.
    #[getter]
    fn round_trip_s(&self) -> f64 {
        self.inner.round_trip_s()
    }

    fn __repr__(&self) -> String {
        class_repr(
            "TdrSection",
            &[
                ("name", format!("{:?}", self.inner.name)),
                ("length_m", float_repr(self.inner.length_m)),
                ("velocity_m_s", float_repr(self.inner.velocity_m_s)),
            ],
        )
    }
}

/// What a TDR trace reads over one section of its path.
#[pyclass(name = "TdrRegion", module = "em_lab.rf_math", frozen, eq, get_all)]
#[derive(PartialEq)]
pub struct PyTdrRegion {
    name: String,
    start_s: f64,
    end_s: f64,
    start_m: f64,
    end_m: f64,
    samples: usize,
    min_ohms: f64,
    mean_ohms: f64,
    max_ohms: f64,
    std_ohms: f64,
}

impl From<&TdrRegion> for PyTdrRegion {
    fn from(r: &TdrRegion) -> Self {
        Self {
            name: r.name.clone(),
            start_s: r.start_s,
            end_s: r.end_s,
            start_m: r.start_m,
            end_m: r.end_m,
            samples: r.samples,
            min_ohms: r.min_ohms,
            mean_ohms: r.mean_ohms,
            max_ohms: r.max_ohms,
            std_ohms: r.std_ohms,
        }
    }
}

#[pymethods]
impl PyTdrRegion {
    fn __repr__(&self) -> String {
        format!(
            "TdrRegion({:?}, {:.1}-{:.1} ps, {:.1}-{:.1} ohm, mean {:.1} ohm)",
            self.name,
            self.start_s * 1e12,
            self.end_s * 1e12,
            self.min_ohms,
            self.max_ohms,
            self.mean_ohms
        )
    }
}

/// Impedance against round-trip time, as a reflectometer shows it. Every access to an array
/// returns a new copy.
#[pyclass(name = "TdrProfile", module = "em_lab.rf_math", frozen)]
pub struct PyTdrProfile {
    pub(crate) inner: TdrProfile,
}

#[pymethods]
impl PyTdrProfile {
    /// Round-trip time of each sample: 0 when the centre of the pulse leaves the port.
    #[getter]
    fn time_s<'py>(&self, py: Python<'py>) -> RealArray<'py> {
        self.inner.time_s.clone().into_pyarray(py)
    }

    /// Distance from the port of each sample, or `None` without a path. It is 0 before time 0, and
    /// carries on past the end of the path at the last section's velocity.
    #[getter]
    fn distance_m<'py>(&self, py: Python<'py>) -> Option<RealArray<'py>> {
        let distance = &self.inner.distance_m;
        (!distance.is_empty()).then(|| distance.clone().into_pyarray(py))
    }

    /// Reflection coefficient of the step.
    #[getter]
    fn rho<'py>(&self, py: Python<'py>) -> RealArray<'py> {
        self.inner.rho.clone().into_pyarray(py)
    }

    #[getter]
    fn z_ohms<'py>(&self, py: Python<'py>) -> RealArray<'py> {
        self.inner.z_ohms.clone().into_pyarray(py)
    }

    /// One per section of the path that the trace reaches.
    #[getter]
    fn regions(&self) -> Vec<PyTdrRegion> {
        self.inner.regions.iter().map(Into::into).collect()
    }

    /// The whole path, or `None` without one.
    #[getter]
    fn overall(&self) -> Option<PyTdrRegion> {
        self.inner.overall.as_ref().map(Into::into)
    }

    /// Median impedance between two round-trip times, or `None` without a sample there.
    fn median_ohms(&self, start_s: f64, end_s: f64) -> Option<f64> {
        self.inner.median_ohms(start_s, end_s)
    }

    fn __repr__(&self) -> String {
        format!(
            "TdrProfile({} samples, {} regions)",
            self.inner.time_s.len(),
            self.inner.regions.len()
        )
    }
}

#[pyfunction]
#[pyo3(signature = (incident, reflected, dt, z_ref_ohms = 50.0, t0_s = 0.0, path = Vec::new()))]
fn tdr_profile(
    incident: Reals<'_>,
    reflected: Reals<'_>,
    dt: f64,
    z_ref_ohms: f64,
    t0_s: f64,
    path: Vec<PyTdrSection>,
) -> PyResult<PyTdrProfile> {
    let (a, b) = (reals(&incident), reals(&reflected));
    require(
        !a.is_empty() && a.len() == b.len(),
        "incident and reflected must be non-empty and the same length",
    )?;
    require(dt.is_finite() && dt > 0.0, "dt must be finite and positive")?;
    require(a.iter().sum::<f64>() != 0.0, "incident must have a non-zero sum")?;
    let path: Vec<TdrSection> = path.into_iter().map(|s| s.inner).collect();
    Ok(PyTdrProfile {
        inner: TdrProfile::new(&a, &b, dt, t0_s, z_ref_ohms, &path),
    })
}

// Antenna arrays -------------------------------------------------------------------------------

pub(crate) fn parse_taper(taper: &str) -> PyResult<ArrayTaper> {
    match taper.to_ascii_lowercase().as_str() {
        "uniform" => Ok(ArrayTaper::Uniform),
        "binomial" => Ok(ArrayTaper::Binomial),
        other => Err(value_err(format!(
            "Invalid taper '{other}': expected 'uniform' or 'binomial'"
        ))),
    }
}

#[pyfunction]
#[pyo3(signature = (n, taper = "uniform"))]
fn array_taper_weights<'py>(py: Python<'py>, n: usize, taper: &str) -> PyResult<RealArray<'py>> {
    require(n >= 1, "n must be >= 1")?;
    Ok(rf_math::array_taper_weights(n, parse_taper(taper)?).into_pyarray(py))
}

#[pyfunction]
fn planar_array_progressive_phases(
    k0: f64,
    dx_m: f64,
    dy_m: f64,
    theta_0_rad: f64,
    phi_0_rad: f64,
) -> (f64, f64) {
    rf_math::planar_array_progressive_phases(k0, dx_m, dy_m, theta_0_rad, phi_0_rad)
}

/// `f(theta, phi)` over two angle arrays broadcast together, or as a `float` for two numbers.
fn over_angles<'py>(
    py: Python<'py>,
    theta_rad: &Bound<'py, PyAny>,
    phi_rad: &Bound<'py, PyAny>,
    f: impl Fn(f64, f64) -> f64,
) -> PyResult<Bound<'py, PyAny>> {
    type Reals<'py> = PyArrayLikeDyn<'py, f64, AllowTypeChange>;
    // A list in NumPy 1, a tuple in NumPy 2
    let [theta, phi]: [Reals<'py>; 2] = py
        .import("numpy")?
        .call_method1("broadcast_arrays", (theta_rad, phi_rad))?
        .extract()?;
    let out = Zip::from(theta.as_array())
        .and(phi.as_array())
        .map_collect(|&t, &p| f(t, p));
    if out.ndim() == 0 {
        return Ok(out.sum().into_pyobject(py)?.into_any());
    }
    Ok(out.into_pyarray(py).to_dyn().clone().into_any())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn planar_array_factor_power<'py>(
    py: Python<'py>,
    dx_m: f64,
    dy_m: f64,
    k0: f64,
    beta_x: f64,
    beta_y: f64,
    weights_x: Reals<'py>,
    weights_y: Reals<'py>,
    theta_rad: &Bound<'py, PyAny>,
    phi_rad: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (wx, wy) = (reals(&weights_x), reals(&weights_y));
    over_angles(py, theta_rad, phi_rad, |theta, phi| {
        rf_math::planar_array_factor_power(dx_m, dy_m, k0, beta_x, beta_y, &wx, &wy, theta, phi)
    })
}

#[pyfunction]
fn rectangular_patch_element_factor_power<'py>(
    py: Python<'py>,
    length_m: f64,
    width_m: f64,
    k0: f64,
    theta_rad: &Bound<'py, PyAny>,
    phi_rad: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    over_angles(py, theta_rad, phi_rad, |theta, phi| {
        rf_math::rectangular_patch_element_factor_power(length_m, width_m, k0, theta, phi)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("EPSILON_0_SI", rf_math::EPSILON_0_SI)?;
    m.add("MU_0_SI", rf_math::MU_0_SI)?;
    m.add("C0_SI", rf_math::C0_SI)?;
    m.add("ETA_0_SI", rf_math::ETA_0_SI)?;
    m.add_class::<PyLineMode>()?;
    m.add_class::<PyLineModes>()?;
    m.add_class::<PyMicrostripAnalytics>()?;
    m.add_class::<PyCoupledMicrostripAnalytics>()?;
    m.add_class::<PyStriplineAnalytics>()?;
    m.add_class::<PyCoupledStriplineAnalytics>()?;
    m.add_class::<PyDiffCoaxAnalytics>()?;
    m.add_class::<PyTwoPortNetworkResult>()?;
    m.add_function(wrap_pyfunction!(microstrip_hammerstad_jensen, m)?)?;
    m.add_function(wrap_pyfunction!(microstrip_wheeler, m)?)?;
    m.add_function(wrap_pyfunction!(microstrip_width_for_z0, m)?)?;
    m.add_function(wrap_pyfunction!(coupled_microstrip_kirschning_jansen, m)?)?;
    m.add_function(wrap_pyfunction!(coupled_microstrip_width_for_zdiff, m)?)?;
    m.add_function(wrap_pyfunction!(stripline_cohn, m)?)?;
    m.add_function(wrap_pyfunction!(coupled_stripline_cohn, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_plate_impedance, m)?)?;
    m.add_function(wrap_pyfunction!(coax_cage_impedance, m)?)?;
    m.add_function(wrap_pyfunction!(coax_cage_impedance_2d, m)?)?;
    m.add_function(wrap_pyfunction!(diff_coax_cage_impedance_2d, m)?)?;
    m.add_function(wrap_pyfunction!(recommended_gaussian_pulse, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_pulse_steps, m)?)?;
    m.add_function(wrap_pyfunction!(bipolar_gaussian_pulse, m)?)?;
    m.add_function(wrap_pyfunction!(compute_port_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(extract_two_port_network, m)?)?;
    m.add_function(wrap_pyfunction!(extract_thru_deembedded_sparams, m)?)?;
    m.add_function(wrap_pyfunction!(cascaded_line_sparams, m)?)?;
    m.add_class::<PyTdrSection>()?;
    m.add_class::<PyTdrRegion>()?;
    m.add_class::<PyTdrProfile>()?;
    m.add_function(wrap_pyfunction!(tdr_step_impedance, m)?)?;
    m.add_function(wrap_pyfunction!(tdr_profile, m)?)?;
    m.add_function(wrap_pyfunction!(array_taper_weights, m)?)?;
    m.add_function(wrap_pyfunction!(planar_array_progressive_phases, m)?)?;
    m.add_function(wrap_pyfunction!(planar_array_factor_power, m)?)?;
    m.add_function(wrap_pyfunction!(rectangular_patch_element_factor_power, m)?)?;
    Ok(())
}
