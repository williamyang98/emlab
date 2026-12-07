//! PyO3 bindings for the GPU NTFF Huygens-box probe (`NtffProbeSpec`, `NtffProbeHandle`,
//! `NtffTicket`, `NtffSurfaceData`, `FacePhasors`, `FarFieldResult`).

use ec_fdtd_3d::{
    FacePhasors, FarFieldResult, FarFieldTicket, NtffFace, NtffProbeHandle, NtffProbeSpec,
    NtffSurfaceData, NtffTicket,
};
use ndarray::{Array1, Array2, Array3};
use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

use crate::parse::parse_vec3_u32;

fn parse_face_name(name: &str) -> PyResult<NtffFace> {
    match name.trim().to_ascii_lowercase().as_str() {
        "neg_x" | "-x" => Ok(NtffFace::NegX),
        "pos_x" | "+x" => Ok(NtffFace::PosX),
        "neg_y" | "-y" => Ok(NtffFace::NegY),
        "pos_y" | "+y" => Ok(NtffFace::PosY),
        "neg_z" | "-z" => Ok(NtffFace::NegZ),
        "pos_z" | "+z" => Ok(NtffFace::PosZ),
        other => Err(PyValueError::new_err(format!(
            "Invalid NTFF face '{other}'; expected one of 'neg_x', 'pos_x', 'neg_y', 'pos_y', 'neg_z', 'pos_z'"
        ))),
    }
}

pub(crate) fn extract_freqs(freqs: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(arr) = freqs.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_slice()?.to_vec());
    }
    freqs.extract::<Vec<f64>>()
}

/// Declarative descriptor for a 6-face Huygens-box GPU running-DFT probe registered via
/// `sim.add_probe(spec)`.
#[pyclass(name = "NtffProbeSpec", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyNtffProbeSpec {
    pub(crate) inner: NtffProbeSpec,
}

#[pymethods]
impl PyNtffProbeSpec {
    #[new]
    #[pyo3(signature = (
        label,
        offset,
        size,
        freqs_hz,
        faces = None,
        sample_stride = 1
    ))]
    fn new(
        label: &str,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        freqs_hz: &Bound<'_, PyAny>,
        faces: Option<[bool; 6]>,
        sample_stride: usize,
    ) -> PyResult<Self> {
        let mut inner = NtffProbeSpec::box_region(
            label,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            extract_freqs(freqs_hz)?,
        )
        .with_sample_stride(sample_stride);
        if let Some(mask) = faces {
            inner = inner.with_faces(mask);
        }
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(name = "box")]
    fn box_region(
        label: &str,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        freqs_hz: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: NtffProbeSpec::box_region(
                label,
                parse_vec3_u32(offset),
                parse_vec3_u32(size),
                extract_freqs(freqs_hz)?,
            ),
        })
    }

    #[staticmethod]
    fn inset_from_pml(
        label: &str,
        margin: u32,
        freqs_hz: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: NtffProbeSpec::inset_from_pml(label, margin, extract_freqs(freqs_hz)?),
        })
    }

    #[pyo3(signature = (
        neg_x = true,
        pos_x = true,
        neg_y = true,
        pos_y = true,
        neg_z = true,
        pos_z = true
    ))]
    fn with_faces(
        &self,
        neg_x: bool,
        pos_x: bool,
        neg_y: bool,
        pos_y: bool,
        neg_z: bool,
        pos_z: bool,
    ) -> Self {
        Self {
            inner: self
                .inner
                .clone()
                .with_faces([neg_x, pos_x, neg_y, pos_y, neg_z, pos_z]),
        }
    }

    fn with_sample_stride(&self, sample_stride: usize) -> Self {
        Self {
            inner: self.inner.clone().with_sample_stride(sample_stride),
        }
    }

    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn offset(&self) -> (u32, u32, u32) {
        (
            self.inner.offset.x,
            self.inner.offset.y,
            self.inner.offset.z,
        )
    }

    #[getter]
    fn size(&self) -> (u32, u32, u32) {
        (self.inner.size.x, self.inner.size.y, self.inner.size.z)
    }

    #[getter]
    fn freqs_hz<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from_vec(self.inner.freqs_hz.clone()).into_pyarray(py)
    }

    #[getter]
    fn faces(&self) -> [bool; 6] {
        self.inner.faces
    }

    #[getter]
    fn sample_stride(&self) -> usize {
        self.inner.sample_stride
    }
}

/// Handle to a registered GPU NTFF Huygens-box DFT accumulator probe.
#[pyclass(name = "NtffProbeHandle", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyNtffProbeHandle {
    pub(crate) inner: NtffProbeHandle,
}

#[pymethods]
impl PyNtffProbeHandle {
    #[getter]
    fn id(&self) -> usize {
        self.inner.id()
    }

    #[getter]
    fn label(&self) -> &str {
        self.inner.label()
    }

    #[getter]
    fn center_cells(&self) -> (f32, f32, f32) {
        let c = self.inner.center_cells();
        (c[0], c[1], c[2])
    }

    #[getter]
    fn offset(&self) -> (u32, u32, u32) {
        let o = self.inner.spec().offset;
        (o.x, o.y, o.z)
    }

    #[getter]
    fn size(&self) -> (u32, u32, u32) {
        let s = self.inner.spec().size;
        (s.x, s.y, s.z)
    }

    #[getter]
    fn freqs_hz<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from_vec(self.inner.spec().freqs_hz.clone()).into_pyarray(py)
    }
}

/// Decoded SI tangential field phasors on one face of a Huygens box.
#[pyclass(name = "FacePhasors", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyFacePhasors {
    inner: FacePhasors,
}

#[pymethods]
impl PyFacePhasors {
    #[getter]
    fn face(&self) -> &'static str {
        self.inner.face.name()
    }

    #[getter]
    fn normal(&self) -> (f64, f64, f64) {
        let n = self.inner.face.outward_normal();
        (n[0], n[1], n[2])
    }

    #[getter]
    fn u_len(&self) -> usize {
        self.inner.u_len
    }

    #[getter]
    fn v_len(&self) -> usize {
        self.inner.v_len
    }

    #[getter]
    fn num_freqs(&self) -> usize {
        self.inner.num_freqs
    }

    #[getter]
    fn centers_m<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        let mut flat = Vec::with_capacity(self.inner.centers_m.len() * 3);
        for c in &self.inner.centers_m {
            flat.extend_from_slice(c);
        }
        Array3::from_shape_vec((self.inner.v_len, self.inner.u_len, 3), flat)
            .expect("centers shape")
            .into_pyarray(py)
    }

    #[getter]
    fn areas_m2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        Array2::from_shape_vec(
            (self.inner.v_len, self.inner.u_len),
            self.inner.areas_m2.clone(),
        )
        .expect("areas shape")
        .into_pyarray(py)
    }

    #[getter]
    fn e1<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<Complex64>> {
        Array3::from_shape_vec(
            (self.inner.num_freqs, self.inner.v_len, self.inner.u_len),
            self.inner.e1.clone(),
        )
        .expect("e1 shape")
        .into_pyarray(py)
    }

    #[getter]
    fn e2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<Complex64>> {
        Array3::from_shape_vec(
            (self.inner.num_freqs, self.inner.v_len, self.inner.u_len),
            self.inner.e2.clone(),
        )
        .expect("e2 shape")
        .into_pyarray(py)
    }

    #[getter]
    fn h1<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<Complex64>> {
        Array3::from_shape_vec(
            (self.inner.num_freqs, self.inner.v_len, self.inner.u_len),
            self.inner.h1.clone(),
        )
        .expect("h1 shape")
        .into_pyarray(py)
    }

    #[getter]
    fn h2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<Complex64>> {
        Array3::from_shape_vec(
            (self.inner.num_freqs, self.inner.v_len, self.inner.u_len),
            self.inner.h2.clone(),
        )
        .expect("h2 shape")
        .into_pyarray(py)
    }
}

/// Far-field radiation pattern evaluated from an `NtffSurfaceData` snapshot.
#[pyclass(name = "FarFieldResult", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyFarFieldResult {
    pub(crate) inner: FarFieldResult,
}

#[pymethods]
impl PyFarFieldResult {
    #[getter]
    fn freqs_hz<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from_vec(self.inner.freqs_hz.clone()).into_pyarray(py)
    }

    #[getter]
    fn theta_rad<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from_vec(self.inner.theta_rad.clone()).into_pyarray(py)
    }

    #[getter]
    fn phi_rad<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from_vec(self.inner.phi_rad.clone()).into_pyarray(py)
    }

    #[getter]
    fn e_theta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<Complex64>> {
        let nf = self.inner.freqs_hz.len();
        let na = self.inner.theta_rad.len();
        Array2::from_shape_vec((nf, na), self.inner.e_theta.clone())
            .expect("e_theta shape")
            .into_pyarray(py)
    }

    #[getter]
    fn e_phi<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<Complex64>> {
        let nf = self.inner.freqs_hz.len();
        let na = self.inner.theta_rad.len();
        Array2::from_shape_vec((nf, na), self.inner.e_phi.clone())
            .expect("e_phi shape")
            .into_pyarray(py)
    }

    #[getter]
    fn u_intensity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let nf = self.inner.freqs_hz.len();
        let na = self.inner.theta_rad.len();
        Array2::from_shape_vec((nf, na), self.inner.u_intensity.clone())
            .expect("u_intensity shape")
            .into_pyarray(py)
    }

    #[getter]
    fn directivity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let nf = self.inner.freqs_hz.len();
        let na = self.inner.theta_rad.len();
        Array2::from_shape_vec((nf, na), self.inner.directivity.clone())
            .expect("directivity shape")
            .into_pyarray(py)
    }

    #[getter]
    fn directivity_dbi<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let nf = self.inner.freqs_hz.len();
        let na = self.inner.theta_rad.len();
        Array2::from_shape_vec((nf, na), self.inner.directivity_dbi.clone())
            .expect("directivity_dbi shape")
            .into_pyarray(py)
    }

    #[getter]
    fn radiated_power<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from_vec(self.inner.radiated_power.clone()).into_pyarray(py)
    }

    fn realized_gain_dbi<'py>(
        &self,
        py: Python<'py>,
        p_inc: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let p_inc_vec = extract_freqs(p_inc)?;
        if p_inc_vec.len() != self.inner.freqs_hz.len() {
            return Err(PyValueError::new_err(format!(
                "p_inc length ({}) must match freqs_hz length ({})",
                p_inc_vec.len(),
                self.inner.freqs_hz.len()
            )));
        }
        let nf = self.inner.freqs_hz.len();
        let na = self.inner.theta_rad.len();
        let vals = self.inner.realized_gain_dbi(&p_inc_vec);
        Ok(Array2::from_shape_vec((nf, na), vals)
            .expect("gain shape")
            .into_pyarray(py))
    }
}

/// Decoded 6-face Huygens-surface DFT phasor snapshot returned by `NtffTicket`.
#[pyclass(name = "NtffSurfaceData", module = "ec_fdtd._ec_fdtd")]
#[derive(Clone)]
pub struct PyNtffSurfaceData {
    inner: NtffSurfaceData,
}

#[pymethods]
impl PyNtffSurfaceData {
    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn freqs_hz<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from_vec(self.inner.freqs_hz.clone()).into_pyarray(py)
    }

    #[getter]
    fn dt(&self) -> f64 {
        self.inner.dt
    }

    #[getter]
    fn sample_stride(&self) -> usize {
        self.inner.sample_stride
    }

    #[getter]
    fn num_samples(&self) -> usize {
        self.inner.num_samples
    }

    #[getter]
    fn box_center_m(&self) -> (f64, f64, f64) {
        let c = self.inner.box_center_m;
        (c[0], c[1], c[2])
    }

    #[getter]
    fn faces(&self) -> Vec<PyFacePhasors> {
        self.inner
            .faces
            .iter()
            .cloned()
            .map(|f| PyFacePhasors { inner: f })
            .collect()
    }

    fn face(&self, name: &str) -> PyResult<Option<PyFacePhasors>> {
        let f = parse_face_name(name)?;
        Ok(self.inner.face(f).cloned().map(|fp| PyFacePhasors { inner: fp }))
    }

    fn radiated_power<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from_vec(self.inner.radiated_power()).into_pyarray(py)
    }

    fn far_field(
        &self,
        theta_rad: &Bound<'_, PyAny>,
        phi_rad: &Bound<'_, PyAny>,
    ) -> PyResult<PyFarFieldResult> {
        let th = extract_freqs(theta_rad)?;
        let ph = extract_freqs(phi_rad)?;
        if th.len() != ph.len() {
            return Err(PyValueError::new_err(format!(
                "theta_rad ({}) and phi_rad ({}) must have identical length",
                th.len(),
                ph.len()
            )));
        }
        Ok(PyFarFieldResult {
            inner: self.inner.far_field(&th, &ph),
        })
    }

    #[pyo3(signature = (phi_rad, n_theta = 181))]
    fn phi_cut(&self, phi_rad: f64, n_theta: usize) -> PyFarFieldResult {
        PyFarFieldResult {
            inner: self.inner.phi_cut(phi_rad, n_theta),
        }
    }

    #[pyo3(signature = (theta_rad, n_phi = 181))]
    fn theta_cut(&self, theta_rad: f64, n_phi: usize) -> PyFarFieldResult {
        PyFarFieldResult {
            inner: self.inner.theta_cut(theta_rad, n_phi),
        }
    }
}

/// Async ticket for an NTFF Huygens-box GPU DFT readback (`await` / `.wait()` / `.try_take()`).
#[pyclass(name = "NtffTicket", module = "ec_fdtd._ec_fdtd")]
pub struct PyNtffTicket {
    inner: Option<NtffTicket>,
}

impl PyNtffTicket {
    pub(crate) fn new(ticket: NtffTicket) -> Self {
        Self {
            inner: Some(ticket),
        }
    }
}

#[pymethods]
impl PyNtffTicket {
    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.as_ref().is_none_or(NtffTicket::is_empty)
    }

    #[getter]
    fn is_consumed(&self) -> bool {
        self.inner.as_ref().is_none_or(NtffTicket::is_consumed)
    }

    fn try_take(&mut self) -> PyResult<Option<PyNtffSurfaceData>> {
        let Some(ticket) = self.inner.as_mut() else {
            return Err(PyRuntimeError::new_err("NtffTicket was already consumed"));
        };
        if ticket.is_empty() {
            return Ok(None);
        }
        match ticket
            .try_take()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        {
            Some(data) => {
                self.inner = None;
                Ok(Some(PyNtffSurfaceData { inner: data }))
            }
            None => Ok(None),
        }
    }

    fn on_ready(&self, callback: Py<PyAny>) -> PyResult<()> {
        let Some(ticket) = self.inner.as_ref() else {
            return Err(PyRuntimeError::new_err("NtffTicket was already consumed"));
        };
        ticket.on_ready(move || {
            Python::attach(|py| {
                let _ = callback.call0(py);
            });
        });
        Ok(())
    }

    fn wait(&mut self, py: Python<'_>) -> PyResult<Option<PyNtffSurfaceData>> {
        let Some(ticket) = self.inner.take() else {
            return Err(PyRuntimeError::new_err("NtffTicket was already consumed"));
        };
        if ticket.is_empty() {
            return Ok(None);
        }
        let data = py
            .detach(move || ticket.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(data.map(|d| PyNtffSurfaceData { inner: d }))
    }

    fn __await__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helpers = py.import("ec_fdtd.async_helpers")?;
        let coro = helpers.call_method1("_await_probe_ticket", (slf,))?;
        Ok(coro.call_method0("__await__")?.unbind())
    }
}

/// Async ticket for a full-GPU NTFF far-field reduction (`await` / `.wait()` / `.try_take()`).
#[pyclass(name = "FarFieldTicket", module = "ec_fdtd._ec_fdtd")]
pub struct PyFarFieldTicket {
    inner: Option<FarFieldTicket>,
}

impl PyFarFieldTicket {
    pub(crate) fn new(ticket: FarFieldTicket) -> Self {
        Self {
            inner: Some(ticket),
        }
    }
}

#[pymethods]
impl PyFarFieldTicket {
    #[getter]
    fn is_consumed(&self) -> bool {
        self.inner.as_ref().is_none_or(FarFieldTicket::is_consumed)
    }

    fn try_take(&mut self) -> PyResult<Option<PyFarFieldResult>> {
        let Some(ticket) = self.inner.as_mut() else {
            return Err(PyRuntimeError::new_err(
                "FarFieldTicket was already consumed",
            ));
        };
        match ticket
            .try_take()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        {
            Some(res) => {
                self.inner = None;
                Ok(Some(PyFarFieldResult { inner: res }))
            }
            None => Ok(None),
        }
    }

    fn on_ready(&self, callback: Py<PyAny>) -> PyResult<()> {
        let Some(ticket) = self.inner.as_ref() else {
            return Err(PyRuntimeError::new_err(
                "FarFieldTicket was already consumed",
            ));
        };
        ticket.on_ready(move || {
            Python::attach(|py| {
                let _ = callback.call0(py);
            });
        });
        Ok(())
    }

    fn wait(&mut self, py: Python<'_>) -> PyResult<PyFarFieldResult> {
        let Some(ticket) = self.inner.take() else {
            return Err(PyRuntimeError::new_err(
                "FarFieldTicket was already consumed",
            ));
        };
        let res = py
            .detach(move || ticket.wait_blocking())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyFarFieldResult { inner: res })
    }

    fn __await__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helpers = py.import("ec_fdtd.async_helpers")?;
        let coro = helpers.call_method1("_await_readback", (slf,))?;
        Ok(coro.call_method0("__await__")?.unbind())
    }
}
