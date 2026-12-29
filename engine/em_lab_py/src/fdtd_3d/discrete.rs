//! `DiscreteScene`: the meshed, CPU-side description a `Simulation` is baked from.

use cgmath::Vector3;
use ec_fdtd_3d::{DiscreteScene, LumpedElement, PecSheet};
use gpu_common::GpuContext;
use ndarray::s;
use numpy::{IntoPyArray, PyArray3, PyArrayMethods};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyAny,
};

use super::{PySimulation, field_data::PyGridLinesTriple};
use crate::{
    fdtd_err_to_py,
    gpu::{PyGpuContext, PyGpuStream},
    parse::{
        extract_array1_f32, extract_array3_f32, parse_axis, parse_pml_config, parse_vec3_u32,
    },
};

/// Pure-CPU geometry, grid spacing, CPML, material, PEC sheet, and lumped-element specification.
///
/// Holds no GPU resources and can be constructed, edited, and copied without a GPU. Its material
/// properties (`epsilon_r`, `sigma_k`, `mu_r`, `loss_tangent`) are live `(nz, ny, nx)` `float32` NumPy
/// arrays that can be mutated in-place directly (`setup.epsilon_r[z0:z1, :, :] = 4.4`). Call
/// `setup.bake_simulation(stream=...)` to allocate GPU buffers and obtain a live `Simulation`.
#[pyclass(name = "DiscreteScene", module = "em_lab.ec_fdtd_3d")]
pub struct PyDiscreteScene {
    pub(crate) inner: DiscreteScene,
    epsilon_r: Py<PyArray3<f32>>,
    sigma_k: Py<PyArray3<f32>>,
    mu_r: Py<PyArray3<f32>>,
    loss_tangent: Py<PyArray3<f32>>,
}

impl PyDiscreteScene {
    /// Wraps a meshed scene, exposing its material arrays as live NumPy arrays.
    pub(crate) fn from_inner(py: Python<'_>, inner: DiscreteScene) -> Self {
        let epsilon_r = inner.epsilon_r.clone().into_pyarray(py).unbind();
        let sigma_k = inner.sigma_k.clone().into_pyarray(py).unbind();
        let mu_r = inner.mu_r.clone().into_pyarray(py).unbind();
        let loss_tangent = inner.loss_tangent.clone().into_pyarray(py).unbind();
        Self {
            inner,
            epsilon_r,
            sigma_k,
            mu_r,
            loss_tangent,
        }
    }

    /// The scene with the live NumPy material arrays applied: what `bake_simulation` bakes.
    pub(crate) fn snapshot(&self, py: Python<'_>) -> DiscreteScene {
        let mut snapshot = self.inner.clone();
        snapshot
            .epsilon_r
            .assign(&self.epsilon_r.bind(py).readonly().as_array());
        snapshot
            .sigma_k
            .assign(&self.sigma_k.bind(py).readonly().as_array());
        snapshot
            .mu_r
            .assign(&self.mu_r.bind(py).readonly().as_array());
        snapshot
            .loss_tangent
            .assign(&self.loss_tangent.bind(py).readonly().as_array());
        snapshot
    }
}

#[pymethods]
impl PyDiscreteScene {
    #[new]
    #[pyo3(signature = (
        size,
        cell_spacing = (1.0, 1.0, 1.0),
        pml = None,
        dt = None,
        courant_number = None
    ))]
    fn new(
        py: Python<'_>,
        size: (usize, usize, usize),
        cell_spacing: (f32, f32, f32),
        pml: Option<&Bound<'_, PyAny>>,
        dt: Option<f64>,
        courant_number: Option<f64>,
    ) -> PyResult<Self> {
        let mut inner = DiscreteScene::uniform(
            Vector3::new(size.0, size.1, size.2),
            Vector3::new(cell_spacing.0, cell_spacing.1, cell_spacing.2),
        )
        .map_err(fdtd_err_to_py)?;
        inner.pml = parse_pml_config(pml)?;
        if let Some(c) = courant_number {
            inner.set_courant_number(c).map_err(fdtd_err_to_py)?;
        }
        if let Some(dt_val) = dt {
            if !dt_val.is_finite() || dt_val <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "dt must be finite and positive (got {dt_val})"
                )));
            }
            inner.dt = dt_val;
        }
        Ok(Self::from_inner(py, inner))
    }

    #[getter]
    fn size(&self) -> (usize, usize, usize) {
        let s = self.inner.size;
        (s.x, s.y, s.z)
    }

    #[getter]
    fn dt(&self) -> f64 {
        self.inner.dt
    }

    #[setter]
    fn set_dt(&mut self, value: f64) -> PyResult<()> {
        if !value.is_finite() || value <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "dt must be finite and positive (got {value})"
            )));
        }
        self.inner.dt = value;
        Ok(())
    }

    #[getter]
    fn courant_number(&self) -> f64 {
        self.inner.courant_number
    }

    #[setter]
    fn set_courant_number(&mut self, value: f64) -> PyResult<()> {
        self.inner
            .set_courant_number(value)
            .map_err(fdtd_err_to_py)?;
        Ok(())
    }

    #[getter]
    fn pml_enabled(&self) -> bool {
        self.inner.pml.is_enabled()
    }

    #[getter]
    fn num_pec_sheets(&self) -> usize {
        self.inner.pec_sheets.len()
    }

    #[getter]
    fn num_lumped_elements(&self) -> usize {
        self.inner.lumped_elements.len()
    }

    #[pyo3(signature = (courant_number = None))]
    fn calculate_minimum_timestep(&self, courant_number: Option<f64>) -> PyResult<f64> {
        match courant_number {
            Some(c) => {
                if !c.is_finite() || c <= 0.0 || c > 1.0 {
                    return Err(PyValueError::new_err(format!(
                        "courant_number must be finite and in (0, 1] (got {c})"
                    )));
                }
                Ok(self.inner.calculate_minimum_timestep_with_courant(c))
            }
            None => Ok(self.inner.calculate_minimum_timestep()),
        }
    }

    // --- Materials (live in-place NumPy arrays of shape = (nz, ny, nx)) ---

    #[getter]
    fn epsilon_r(&self, py: Python<'_>) -> Py<PyArray3<f32>> {
        self.epsilon_r.clone_ref(py)
    }

    #[setter]
    fn set_epsilon_r(&mut self, py: Python<'_>, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = self.inner.size;
        let data = extract_array3_f32(arr, [s.z, s.y, s.x])?;
        let mut dst = self.epsilon_r.bind(py).readwrite();
        dst.as_array_mut().assign(&data);
        Ok(())
    }

    #[getter]
    fn sigma_k(&self, py: Python<'_>) -> Py<PyArray3<f32>> {
        self.sigma_k.clone_ref(py)
    }

    #[setter]
    fn set_sigma_k(&mut self, py: Python<'_>, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = self.inner.size;
        let data = extract_array3_f32(arr, [s.z, s.y, s.x])?;
        let mut dst = self.sigma_k.bind(py).readwrite();
        dst.as_array_mut().assign(&data);
        Ok(())
    }

    #[getter]
    fn mu_r(&self, py: Python<'_>) -> Py<PyArray3<f32>> {
        self.mu_r.clone_ref(py)
    }

    #[setter]
    fn set_mu_r(&mut self, py: Python<'_>, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = self.inner.size;
        let data = extract_array3_f32(arr, [s.z, s.y, s.x])?;
        let mut dst = self.mu_r.bind(py).readwrite();
        dst.as_array_mut().assign(&data);
        Ok(())
    }

    #[getter]
    fn loss_tangent(&self, py: Python<'_>) -> Py<PyArray3<f32>> {
        self.loss_tangent.clone_ref(py)
    }

    #[setter]
    fn set_loss_tangent(&mut self, py: Python<'_>, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let s = self.inner.size;
        let data = extract_array3_f32(arr, [s.z, s.y, s.x])?;
        let mut dst = self.loss_tangent.bind(py).readwrite();
        dst.as_array_mut().assign(&data);
        Ok(())
    }

    #[pyo3(signature = (offset, size, epsilon_r = None, sigma_k = None, mu_r = None, loss_tangent = None))]
    #[allow(clippy::too_many_arguments)]
    fn fill_material_box(
        &mut self,
        py: Python<'_>,
        offset: (usize, usize, usize),
        size: (usize, usize, usize),
        epsilon_r: Option<f32>,
        sigma_k: Option<f32>,
        mu_r: Option<f32>,
        loss_tangent: Option<f32>,
    ) -> PyResult<()> {
        let gs = self.inner.size;
        let (ox, oy, oz) = offset;
        let (sx, sy, sz) = size;
        if ox + sx > gs.x || oy + sy > gs.y || oz + sz > gs.z {
            return Err(PyValueError::new_err(format!(
                "Material box ({ox}..{}, {oy}..{}, {oz}..{}) exceeds grid size ({}, {}, {})",
                ox + sx,
                oy + sy,
                oz + sz,
                gs.x,
                gs.y,
                gs.z
            )));
        }
        if let Some(val) = epsilon_r {
            let mut dst = self.epsilon_r.bind(py).readwrite();
            dst.as_array_mut()
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        if let Some(val) = sigma_k {
            let mut dst = self.sigma_k.bind(py).readwrite();
            dst.as_array_mut()
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        if let Some(val) = mu_r {
            let mut dst = self.mu_r.bind(py).readwrite();
            dst.as_array_mut()
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        if let Some(val) = loss_tangent {
            let mut dst = self.loss_tangent.bind(py).readwrite();
            dst.as_array_mut()
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        Ok(())
    }

    fn set_grid_spacing(
        &mut self,
        dx: &Bound<'_, PyAny>,
        dy: &Bound<'_, PyAny>,
        dz: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let dx_arr = extract_array1_f32(dx)?;
        let dy_arr = extract_array1_f32(dy)?;
        let dz_arr = extract_array1_f32(dz)?;
        self.inner
            .set_spacing(dx_arr, dy_arr, dz_arr)
            .map_err(fdtd_err_to_py)
    }

    fn get_grid_lines<'py>(&self, py: Python<'py>) -> PyGridLinesTriple<'py> {
        (
            self.inner.grid_lines.x.clone().into_pyarray(py),
            self.inner.grid_lines.y.clone().into_pyarray(py),
            self.inner.grid_lines.z.clone().into_pyarray(py),
        )
    }

    fn set_pml(&mut self, pml: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.inner.pml = parse_pml_config(pml)?;
        Ok(())
    }

    // --- 2D PEC sheets & lumped circuit elements ---

    fn add_pec_sheet(
        &mut self,
        normal: &str,
        plane_index: usize,
        u_range: (usize, usize),
        v_range: (usize, usize),
    ) -> PyResult<usize> {
        let sheet = PecSheet {
            normal: parse_axis(normal)?,
            plane_index,
            u_range: u_range.0..u_range.1,
            v_range: v_range.0..v_range.1,
        };
        self.inner
            .add_pec_sheet(sheet)
            .map_err(fdtd_err_to_py)
    }

    fn clear_pec_sheets(&mut self) {
        self.inner.pec_sheets.clear();
        // The free parts of cut edges would keep it otherwise
        self.inner.cut_copper = Default::default();
    }

    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z", r_ohms = 50.0))]
    fn add_lumped_resistor(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
        r_ohms: f32,
    ) -> PyResult<usize> {
        let elem = LumpedElement::resistor(
            parse_axis(direction)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            r_ohms,
        );
        self.inner
            .add_lumped_element(elem)
            .map_err(fdtd_err_to_py)
    }

    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z", c_farads = 1e-12))]
    fn add_lumped_capacitor(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
        c_farads: f32,
    ) -> PyResult<usize> {
        let elem = LumpedElement::capacitor(
            parse_axis(direction)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            c_farads,
        );
        self.inner
            .add_lumped_element(elem)
            .map_err(fdtd_err_to_py)
    }

    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z", l_henries = 1e-9))]
    fn add_lumped_inductor(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
        l_henries: f32,
    ) -> PyResult<usize> {
        let elem = LumpedElement::inductor(
            parse_axis(direction)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            l_henries,
        );
        self.inner
            .add_lumped_element(elem)
            .map_err(fdtd_err_to_py)
    }

    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z", r_ohms = None, c_farads = None, l_henries = None))]
    fn add_lumped_rlc(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
        r_ohms: Option<f32>,
        c_farads: Option<f32>,
        l_henries: Option<f32>,
    ) -> PyResult<usize> {
        let elem = LumpedElement::parallel_rlc(
            parse_axis(direction)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            r_ohms,
            c_farads,
            l_henries,
        );
        self.inner
            .add_lumped_element(elem)
            .map_err(fdtd_err_to_py)
    }

    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z"))]
    fn add_lumped_pec(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
    ) -> PyResult<usize> {
        let elem = LumpedElement::pec(
            parse_axis(direction)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
        );
        self.inner
            .add_lumped_element(elem)
            .map_err(fdtd_err_to_py)
    }

    fn clear_lumped_elements(&mut self) {
        self.inner.lumped_elements.clear();
        self.inner.cut_copper = Default::default();
    }

    /// Cell widths `(dx, dy, dz)` in metres (`n` per axis).
    #[getter]
    fn grid_spacing<'py>(&self, py: Python<'py>) -> PyGridLinesTriple<'py> {
        let s = &self.inner.grid_spacing;
        (
            s.x.clone().into_pyarray(py),
            s.y.clone().into_pyarray(py),
            s.z.clone().into_pyarray(py),
        )
    }

    /// Sources declared by a meshed `ContinuousScene`, baked with the scene.
    #[getter]
    fn num_sources(&self) -> usize {
        self.inner.sources.len()
    }

    /// Probes declared by a meshed `ContinuousScene`, baked with the scene.
    #[getter]
    fn num_probes(&self) -> usize {
        self.inner.probes.len()
    }

    /// Lumped ports declared by a meshed `ContinuousScene`, baked with the scene.
    #[getter]
    fn num_ports(&self) -> usize {
        self.inner.ports.len()
    }

    /// Far-field boxes declared by a meshed `ContinuousScene`, baked with the scene.
    #[getter]
    fn num_far_fields(&self) -> usize {
        self.inner.far_fields.len()
    }

    /// Transmission-line ports declared by a meshed `ContinuousScene`, baked with the scene.
    #[getter]
    fn num_line_ports(&self) -> usize {
        self.inner.line_ports.len()
    }

    /// Gives every declared far-field box a leaky DFT that decays by `decay` per timestep, in
    /// `(0, 1]`, so its spectrum tracks a changing excitation. Call before baking.
    fn set_far_field_decay(&mut self, decay: f32) -> PyResult<()> {
        if !decay.is_finite() || decay <= 0.0 || decay > 1.0 {
            return Err(PyValueError::new_err(format!(
                "decay must be in (0, 1] (got {decay})"
            )));
        }
        for ff in &mut self.inner.far_fields {
            *ff = ff.clone().with_decay(decay.powi(ff.sample_stride as i32));
        }
        Ok(())
    }

    fn copy(&self, py: Python<'_>) -> Self {
        Self::from_inner(py, self.snapshot(py))
    }

    /// Allocates GPU buffers, bakes equivalent-circuit coefficients onto `stream`, and returns a
    /// live `Simulation` bound to `stream`.
    ///
    /// If neither `stream` nor `context` is provided, creates a fresh `GpuContext` and stream.
    #[pyo3(signature = (stream = None, context = None))]
    fn bake_simulation(
        &self,
        py: Python<'_>,
        stream: Option<&PyGpuStream>,
        context: Option<&PyGpuContext>,
    ) -> PyResult<PySimulation> {
        let snapshot = self.snapshot(py);

        let gpu_stream = if let Some(s) = stream {
            s.inner.clone()
        } else if let Some(c) = context {
            c.inner.stream(Some("simulation"))
        } else {
            let ctx = py
                .detach(|| pollster::block_on(GpuContext::new_default()))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            ctx.stream(Some("simulation"))
        };
        let sim = py
            .detach(move || snapshot.bake_simulation(gpu_stream))
            .map_err(fdtd_err_to_py)?;
        Ok(PySimulation { inner: sim })
    }
}
