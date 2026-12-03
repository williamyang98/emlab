mod driver;
mod parse;

use std::sync::OnceLock;

use ec_fdtd_3d::{
    lumped::{LumpedElement, PecSheet},
    probes::ProbeSpec,
    runner::{CurrentSource, GpuCurrentSource, Setup},
    setups::{
        AIR_EPSILON_R, COPPER_SIGMA, DifferentialPairConfig, DipoleConfig, FR4_EPSILON_R,
        SingleEndedPairConfig, VACUUM_MU_R, create_differential_pair, create_dipole,
        create_single_ended_pair,
    },
    simulation::{DecayStopConfig, DecayStopResult, Simulation},
};
use gpu_common::{WgpuContext, primitives::HasAxis3D};
use ndarray::s;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use visualiser::LaunchOptions;

use crate::{
    driver::PyCallbackDriver,
    parse::{
        extract_array1_f32, extract_array2_f32, extract_array3_f32, parse_axis,
        parse_field_component, parse_pml_config, parse_reduction, parse_vec3_f32, parse_vec3_u32,
        parse_vec3_usize, parse_viewer_kind,
    },
};

static DEFAULT_CONTEXT: OnceLock<Result<WgpuContext, String>> = OnceLock::new();

fn default_wgpu_context() -> PyResult<WgpuContext> {
    let res = DEFAULT_CONTEXT.get_or_init(|| pollster::block_on(WgpuContext::new_default()));
    res.clone().map_err(PyRuntimeError::new_err)
}

/// Shared WebGPU device/queue context that can be reused across multiple `Simulation` objects
/// and the live native visualiser.
#[pyclass(name = "WgpuContext")]
#[derive(Clone)]
pub struct PyWgpuContext {
    inner: WgpuContext,
}

#[pymethods]
impl PyWgpuContext {
    #[new]
    #[pyo3(signature = (strict_webgpu_limits = false))]
    fn new(py: Python<'_>, strict_webgpu_limits: bool) -> PyResult<Self> {
        let limits = if strict_webgpu_limits {
            Some(wgpu::Limits::default())
        } else {
            None
        };
        let ctx = py
            .detach(|| pollster::block_on(WgpuContext::new(limits, Some("ec_fdtd_py_device"))))
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self { inner: ctx })
    }

    #[getter]
    fn max_storage_buffers_per_shader_stage(&self) -> u32 {
        self.inner
            .device
            .limits()
            .max_storage_buffers_per_shader_stage
    }
}

fn resolve_context(context: Option<&PyWgpuContext>) -> PyResult<WgpuContext> {
    match context {
        Some(ctx) => Ok(ctx.inner.clone()),
        None => default_wgpu_context(),
    }
}

/// Summary returned by `Simulation.run_until_decayed(...)`.
#[pyclass(name = "DecayStopResult")]
#[derive(Clone, Copy, Debug)]
pub struct PyDecayStopResult {
    inner: DecayStopResult,
}

#[pymethods]
impl PyDecayStopResult {
    #[getter]
    fn steps_run(&self) -> usize {
        self.inner.steps_run
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn peak_energy(&self) -> f32 {
        self.inner.peak_energy
    }

    #[getter]
    fn final_energy(&self) -> f32 {
        self.inner.final_energy
    }

    #[getter]
    fn final_decay_db(&self) -> f32 {
        self.inner.final_decay_db
    }

    fn __repr__(&self) -> String {
        format!(
            "DecayStopResult(steps_run={}, converged={}, final_decay_db={:.2}, peak_energy={:.3e}, final_energy={:.3e})",
            self.inner.steps_run,
            self.inner.converged,
            self.inner.final_decay_db,
            self.inner.peak_energy,
            self.inner.final_energy
        )
    }
}

/// WebGPU-accelerated 3D Equivalent-Circuit FDTD simulation with NumPy interop, GPU probe
/// recording, customisable update loops, and zero-copy live visualiser inspection.
#[pyclass(unsendable, name = "Simulation")]
pub struct PySimulation {
    ctx: WgpuContext,
    inner: Option<Simulation>,
}

impl PySimulation {
    fn sim(&self) -> PyResult<&Simulation> {
        self.inner.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("Simulation is temporarily borrowed by an active visualiser")
        })
    }

    fn sim_mut(&mut self) -> PyResult<&mut Simulation> {
        self.inner.as_mut().ok_or_else(|| {
            PyRuntimeError::new_err("Simulation is temporarily borrowed by an active visualiser")
        })
    }

    pub(crate) fn restore_sim(&mut self, sim: Simulation) {
        self.inner = Some(sim);
    }

    pub(crate) fn take_sim_unchecked(&mut self) -> Simulation {
        self.inner
            .take()
            .expect("Simulation must be present in PySimulation")
    }

    fn from_setup(ctx: WgpuContext, setup: Setup, bake: bool) -> Self {
        let sim = if bake {
            Simulation::new_baked(ctx.device.clone(), ctx.queue.clone(), setup)
        } else {
            Simulation::new(ctx.device.clone(), ctx.queue.clone(), setup)
        };
        Self {
            ctx,
            inner: Some(sim),
        }
    }
}

#[pymethods]
impl PySimulation {
    /// Creates an empty free-space uniform grid of size `(nx, ny, nz)`.
    ///
    /// Defaults to `bake=False` so you can assign NumPy material arrays (`epsilon_r`, `sigma_k`,
    /// `mu_r`) and add sources before calling `bake_materials()`.
    #[classmethod]
    #[pyo3(signature = (
        size,
        cell_spacing = (1.0, 1.0, 1.0),
        pml = None,
        dt = None,
        bake = false,
        context = None
    ))]
    fn empty(
        _cls: &Bound<'_, pyo3::types::PyType>,
        size: (usize, usize, usize),
        cell_spacing: (f32, f32, f32),
        pml: Option<&Bound<'_, PyAny>>,
        dt: Option<f32>,
        bake: bool,
        context: Option<&PyWgpuContext>,
    ) -> PyResult<Self> {
        let size = parse_vec3_usize(size, "size")?;
        let spacing = parse_vec3_f32(cell_spacing, "cell_spacing")?;
        let pml_cfg = parse_pml_config(pml)?;
        let ctx = resolve_context(context)?;

        let mut setup = Setup::new(ctx.device.clone(), size);
        setup.grid.init_uniform_empty(spacing);
        setup.grid.pml = pml_cfg;
        if let Some(custom_dt) = dt {
            if !custom_dt.is_finite() || custom_dt <= 0.0 {
                return Err(PyValueError::new_err("dt must be finite and positive"));
            }
            setup.grid.dt = custom_dt;
        }
        Ok(Self::from_setup(ctx, setup, bake))
    }

    /// Creates a centered free-space dipole setup using [`ec_fdtd_3d::setups::DipoleConfig`].
    #[classmethod]
    #[pyo3(signature = (
        size = None,
        cell_spacing = None,
        pml = None,
        source_length = None,
        source_direction = None,
        source_amplitude = None,
        bake = true,
        context = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn dipole(
        _cls: &Bound<'_, pyo3::types::PyType>,
        size: Option<(usize, usize, usize)>,
        cell_spacing: Option<(f32, f32, f32)>,
        pml: Option<&Bound<'_, PyAny>>,
        source_length: Option<usize>,
        source_direction: Option<&str>,
        source_amplitude: Option<f32>,
        bake: bool,
        context: Option<&PyWgpuContext>,
    ) -> PyResult<Self> {
        let mut cfg = DipoleConfig::default();
        if let Some(s) = size {
            cfg.size = parse_vec3_usize(s, "size")?;
        }
        if let Some(sp) = cell_spacing {
            cfg.cell_spacing = parse_vec3_f32(sp, "cell_spacing")?;
        }
        if pml.is_some() {
            cfg.pml = parse_pml_config(pml)?;
        }
        if let Some(len) = source_length {
            cfg.source_length = len;
        }
        if let Some(dir) = source_direction {
            cfg.source_direction = parse_axis(dir)?;
        }
        if let Some(amp) = source_amplitude {
            cfg.source_amplitude = amp;
        }
        let ctx = resolve_context(context)?;
        let setup = create_dipole(ctx.device.clone(), &cfg).map_err(PyValueError::new_err)?;
        Ok(Self::from_setup(ctx, setup, bake))
    }

    /// Creates a single-ended microstrip transmission line over FR-4 substrate and ground plane.
    #[classmethod]
    #[pyo3(signature = (
        size = None,
        cell_spacing = None,
        pml = None,
        bottom_air_cells = None,
        metal_thickness = None,
        substrate_thickness = None,
        trace_width = None,
        port_margin_x = None,
        substrate_epsilon_r = None,
        conductor_sigma = None,
        source_amplitude = None,
        bake = true,
        context = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn single_ended_pair(
        _cls: &Bound<'_, pyo3::types::PyType>,
        size: Option<(usize, usize, usize)>,
        cell_spacing: Option<(f32, f32, f32)>,
        pml: Option<&Bound<'_, PyAny>>,
        bottom_air_cells: Option<usize>,
        metal_thickness: Option<usize>,
        substrate_thickness: Option<usize>,
        trace_width: Option<usize>,
        port_margin_x: Option<usize>,
        substrate_epsilon_r: Option<f32>,
        conductor_sigma: Option<f32>,
        source_amplitude: Option<f32>,
        bake: bool,
        context: Option<&PyWgpuContext>,
    ) -> PyResult<Self> {
        let mut cfg = SingleEndedPairConfig::default();
        if let Some(s) = size {
            cfg.size = parse_vec3_usize(s, "size")?;
        }
        if let Some(sp) = cell_spacing {
            cfg.cell_spacing = parse_vec3_f32(sp, "cell_spacing")?;
        }
        if pml.is_some() {
            cfg.pml = parse_pml_config(pml)?;
        }
        if let Some(v) = bottom_air_cells {
            cfg.bottom_air_cells = v;
        }
        if let Some(v) = metal_thickness {
            cfg.metal_thickness = v;
        }
        if let Some(v) = substrate_thickness {
            cfg.substrate_thickness = v;
        }
        if let Some(v) = trace_width {
            cfg.trace_width = v;
        }
        if let Some(v) = port_margin_x {
            cfg.port_margin_x = v;
        }
        if let Some(v) = substrate_epsilon_r {
            cfg.substrate_epsilon_r = v;
        }
        if let Some(v) = conductor_sigma {
            cfg.conductor_sigma = v;
        }
        if let Some(v) = source_amplitude {
            cfg.source_amplitude = v;
        }
        let ctx = resolve_context(context)?;
        let setup =
            create_single_ended_pair(ctx.device.clone(), &cfg).map_err(PyValueError::new_err)?;
        Ok(Self::from_setup(ctx, setup, bake))
    }

    /// Creates a coupled differential microstrip pair over FR-4 substrate and ground plane.
    #[classmethod]
    #[pyo3(signature = (
        size = None,
        cell_spacing = None,
        pml = None,
        bottom_air_cells = None,
        metal_thickness = None,
        substrate_thickness = None,
        trace_width = None,
        trace_gap = None,
        port_margin_x = None,
        substrate_epsilon_r = None,
        conductor_sigma = None,
        source_amplitude = None,
        bake = true,
        context = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn differential_pair(
        _cls: &Bound<'_, pyo3::types::PyType>,
        size: Option<(usize, usize, usize)>,
        cell_spacing: Option<(f32, f32, f32)>,
        pml: Option<&Bound<'_, PyAny>>,
        bottom_air_cells: Option<usize>,
        metal_thickness: Option<usize>,
        substrate_thickness: Option<usize>,
        trace_width: Option<usize>,
        trace_gap: Option<usize>,
        port_margin_x: Option<usize>,
        substrate_epsilon_r: Option<f32>,
        conductor_sigma: Option<f32>,
        source_amplitude: Option<f32>,
        bake: bool,
        context: Option<&PyWgpuContext>,
    ) -> PyResult<Self> {
        let mut cfg = DifferentialPairConfig::default();
        if let Some(s) = size {
            cfg.size = parse_vec3_usize(s, "size")?;
        }
        if let Some(sp) = cell_spacing {
            cfg.cell_spacing = parse_vec3_f32(sp, "cell_spacing")?;
        }
        if pml.is_some() {
            cfg.pml = parse_pml_config(pml)?;
        }
        if let Some(v) = bottom_air_cells {
            cfg.bottom_air_cells = v;
        }
        if let Some(v) = metal_thickness {
            cfg.metal_thickness = v;
        }
        if let Some(v) = substrate_thickness {
            cfg.substrate_thickness = v;
        }
        if let Some(v) = trace_width {
            cfg.trace_width = v;
        }
        if let Some(v) = trace_gap {
            cfg.trace_gap = v;
        }
        if let Some(v) = port_margin_x {
            cfg.port_margin_x = v;
        }
        if let Some(v) = substrate_epsilon_r {
            cfg.substrate_epsilon_r = v;
        }
        if let Some(v) = conductor_sigma {
            cfg.conductor_sigma = v;
        }
        if let Some(v) = source_amplitude {
            cfg.source_amplitude = v;
        }
        let ctx = resolve_context(context)?;
        let setup =
            create_differential_pair(ctx.device.clone(), &cfg).map_err(PyValueError::new_err)?;
        Ok(Self::from_setup(ctx, setup, bake))
    }

    // --- Properties ---

    #[getter]
    fn size(&self) -> PyResult<(usize, usize, usize)> {
        let s = self.sim()?.setup().size;
        Ok((s.x, s.y, s.z))
    }

    #[getter]
    fn dt(&self) -> PyResult<f32> {
        Ok(self.sim()?.setup().grid.dt)
    }

    #[setter]
    fn set_dt(&mut self, value: f32) -> PyResult<()> {
        if !value.is_finite() || value <= 0.0 {
            return Err(PyValueError::new_err("dt must be finite and positive"));
        }
        self.sim_mut()?.setup_mut().grid.dt = value;
        Ok(())
    }

    #[getter]
    fn current_step(&self) -> PyResult<usize> {
        Ok(self.sim()?.current_step())
    }

    #[getter]
    fn num_sources(&self) -> PyResult<usize> {
        Ok(self.sim()?.setup().sources.len())
    }

    #[getter]
    fn num_pec_sheets(&self) -> PyResult<usize> {
        Ok(self.sim()?.setup().pec_sheets.len())
    }

    #[getter]
    fn num_lumped_elements(&self) -> PyResult<usize> {
        Ok(self.sim()?.setup().lumped_elements.len())
    }

    #[getter]
    fn num_probes(&self) -> PyResult<usize> {
        Ok(self.sim()?.probes().len())
    }

    #[getter]
    fn recorded_samples(&self) -> PyResult<usize> {
        Ok(self.sim()?.probes().recorded_samples())
    }

    #[getter]
    fn pml_enabled(&self) -> PyResult<bool> {
        Ok(self.sim()?.setup().grid.pml.is_enabled())
    }

    fn calculate_minimum_timestep(&self) -> PyResult<f32> {
        Ok(self.sim()?.setup().grid.calculate_minimum_timestep())
    }

    // --- Material & grid NumPy interop ---

    #[getter]
    fn epsilon_r<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        Ok(self.sim()?.setup().grid.epsilon_r.cpu.clone().into_pyarray(py))
    }

    #[setter]
    fn set_epsilon_r(&mut self, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let shape = self.sim()?.setup().grid.epsilon_r.gpu.shape;
        let data = extract_array3_f32(arr, shape)?;
        self.sim_mut()?.setup_mut().grid.epsilon_r.cpu = data;
        Ok(())
    }

    #[getter]
    fn sigma_k<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        Ok(self.sim()?.setup().grid.sigma_k.cpu.clone().into_pyarray(py))
    }

    #[setter]
    fn set_sigma_k(&mut self, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let shape = self.sim()?.setup().grid.sigma_k.gpu.shape;
        let data = extract_array3_f32(arr, shape)?;
        self.sim_mut()?.setup_mut().grid.sigma_k.cpu = data;
        Ok(())
    }

    #[getter]
    fn mu_r<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        Ok(self.sim()?.setup().grid.mu_r.cpu.clone().into_pyarray(py))
    }

    #[setter]
    fn set_mu_r(&mut self, arr: &Bound<'_, PyAny>) -> PyResult<()> {
        let shape = self.sim()?.setup().grid.mu_r.gpu.shape;
        let data = extract_array3_f32(arr, shape)?;
        self.sim_mut()?.setup_mut().grid.mu_r.cpu = data;
        Ok(())
    }

    /// Paints an axis-aligned material box `[offset .. offset + size)` (in `(x, y, z)` cell
    /// indices) on CPU material arrays. Call `bake_materials()` afterwards to upload and re-bake.
    #[pyo3(signature = (offset, size, epsilon_r = None, sigma_k = None, mu_r = None))]
    fn fill_material_box(
        &mut self,
        offset: (usize, usize, usize),
        size: (usize, usize, usize),
        epsilon_r: Option<f32>,
        sigma_k: Option<f32>,
        mu_r: Option<f32>,
    ) -> PyResult<()> {
        let grid_size = self.sim()?.setup().size;
        let (ox, oy, oz) = offset;
        let (sx, sy, sz) = size;
        if ox + sx > grid_size.x || oy + sy > grid_size.y || oz + sz > grid_size.z {
            return Err(PyValueError::new_err(format!(
                "Material box ({ox}..{}, {oy}..{}, {oz}..{}) exceeds grid size ({}, {}, {})",
                ox + sx,
                oy + sy,
                oz + sz,
                grid_size.x,
                grid_size.y,
                grid_size.z
            )));
        }
        let grid = &mut self.sim_mut()?.setup_mut().grid;
        if let Some(val) = epsilon_r {
            grid.epsilon_r
                .cpu
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        if let Some(val) = sigma_k {
            grid.sigma_k
                .cpu
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        if let Some(val) = mu_r {
            grid.mu_r
                .cpu
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        Ok(())
    }

    /// Returns a context manager for ergonomic in-place NumPy editing of `epsilon_r`, `sigma_k`,
    /// and `mu_r` with automatic commit (and optional GPU re-baking) on clean exit.
    #[pyo3(signature = (bake = true))]
    fn edit_materials(slf: Py<Self>, py: Python<'_>, bake: bool) -> PyResult<Py<PyAny>> {
        let cls = py.import("ec_fdtd.materials")?.getattr("MaterialEditor")?;
        let editor = cls.call1((slf, bake))?;
        Ok(editor.unbind())
    }

    /// Sets potentially non-uniform 1D cell spacings `dx`, `dy`, `dz` (lengths `nx`, `ny`, `nz`),
    /// updates `grid_lines`, and recalculates the CFL timestep `dt`. Call `bake_materials()` after.
    fn set_grid_spacing(
        &mut self,
        dx: &Bound<'_, PyAny>,
        dy: &Bound<'_, PyAny>,
        dz: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let dx_arr = extract_array1_f32(dx)?;
        let dy_arr = extract_array1_f32(dy)?;
        let dz_arr = extract_array1_f32(dz)?;
        self.sim_mut()?
            .setup_mut()
            .grid
            .set_spacing(dx_arr, dy_arr, dz_arr)
            .map_err(PyValueError::new_err)
    }

    fn get_grid_lines<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
    )> {
        let lines = &self.sim()?.setup().grid.grid_lines;
        Ok((
            lines.x.cpu.clone().into_pyarray(py),
            lines.y.cpu.clone().into_pyarray(py),
            lines.z.cpu.clone().into_pyarray(py),
        ))
    }

    fn set_pml(&mut self, pml: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let cfg = parse_pml_config(pml)?;
        self.sim_mut()?.setup_mut().grid.pml = cfg;
        Ok(())
    }

    // --- 2D PEC sheets & lumped circuit elements ---

    /// Adds a zero-thickness 2D PEC sheet on grid plane `plane_index` normal to `normal`
    /// (`'x'`, `'y'`, or `'z'`) spanning `[u_range[0]..u_range[1], v_range[0]..v_range[1])`.
    /// Call `bake_materials()` afterwards to apply it to GPU coefficients.
    fn add_pec_sheet(
        &mut self,
        normal: &str,
        plane_index: usize,
        u_range: (usize, usize),
        v_range: (usize, usize),
    ) -> PyResult<usize> {
        let axis = parse_axis(normal)?;
        let sheet = PecSheet {
            normal: axis,
            plane_index,
            u_range: u_range.0..u_range.1,
            v_range: v_range.0..v_range.1,
        };
        self.sim_mut()?
            .add_pec_sheet(sheet)
            .map_err(PyValueError::new_err)
    }

    fn clear_pec_sheets(&mut self) -> PyResult<()> {
        self.sim_mut()?.clear_pec_sheets();
        Ok(())
    }

    /// Adds a lumped resistor of total resistance `r_ohms` distributed across `[offset..offset+size)`
    /// along `direction`. Call `bake_materials()` afterwards.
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
        self.sim_mut()?
            .add_lumped_element(elem)
            .map_err(PyValueError::new_err)
    }

    /// Adds a lumped capacitor of total capacitance `c_farads` distributed across
    /// `[offset..offset+size)` along `direction`. Call `bake_materials()` afterwards.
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
        self.sim_mut()?
            .add_lumped_element(elem)
            .map_err(PyValueError::new_err)
    }

    /// Adds a lumped inductor of total inductance `l_henries` distributed across
    /// `[offset..offset+size)` along `direction`. Call `bake_materials()` afterwards.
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
        self.sim_mut()?
            .add_lumped_element(elem)
            .map_err(PyValueError::new_err)
    }

    /// Adds a parallel lumped RLC combination distributed across `[offset..offset+size)` along
    /// `direction`. Call `bake_materials()` afterwards.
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
        self.sim_mut()?
            .add_lumped_element(elem)
            .map_err(PyValueError::new_err)
    }

    /// Forces voltage edges in `[offset..offset+size)` along `direction` to PEC (`alpha=0, beta=0`).
    /// Call `bake_materials()` afterwards.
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
        self.sim_mut()?
            .add_lumped_element(elem)
            .map_err(PyValueError::new_err)
    }

    fn clear_lumped_elements(&mut self) -> PyResult<()> {
        self.sim_mut()?.clear_lumped_elements();
        Ok(())
    }

    /// Uploads raw materials and CPML profiles and executes the GPU bake kernels.
    fn bake_materials(&mut self, py: Python<'_>) -> PyResult<()> {
        let sim = self.sim_mut()?;
        py.detach(|| sim.bake_materials());
        Ok(())
    }

    /// Zeroes all GPU/CPU voltage, current, and CPML auxiliary fields, clears probe samples, and
    /// resets `current_step` to 0.
    fn reset_fields(&mut self) -> PyResult<()> {
        self.sim_mut()?.reset_fields();
        Ok(())
    }

    // --- Sources ---

    #[pyo3(signature = (offset, size = (1, 1, 1), direction = "z", value = 1.0, label = None))]
    fn add_current_source(
        &mut self,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        direction: &str,
        value: f32,
        label: Option<&str>,
    ) -> PyResult<usize> {
        let axis = parse_axis(direction)?;
        if size.0 == 0 || size.1 == 0 || size.2 == 0 {
            return Err(PyValueError::new_err(
                "Source size must be >= 1 on every axis",
            ));
        }
        let shape = self.sim()?.setup().grid.voltage.get_axis(axis).gpu.shape;
        let [nz, ny, nx] = shape;
        if (offset.0 + size.0) as usize > nx
            || (offset.1 + size.1) as usize > ny
            || (offset.2 + size.2) as usize > nz
        {
            return Err(PyValueError::new_err(format!(
                "Source box ({}..{}, {}..{}, {}..{}) exceeds {:?} voltage shape [{nz}, {ny}, {nx}]",
                offset.0,
                offset.0 + size.0,
                offset.1,
                offset.1 + size.1,
                offset.2,
                offset.2 + size.2,
                axis
            )));
        }

        let device = self.ctx.device.clone();
        let mut source = GpuCurrentSource::new(device, label);
        source.cpu = CurrentSource {
            offset: parse_vec3_u32(offset),
            size: parse_vec3_u32(size),
            direction: axis,
            value,
        };
        let sources = &mut self.sim_mut()?.setup_mut().sources;
        let idx = sources.len();
        sources.push(source);
        Ok(idx)
    }

    fn clear_sources(&mut self) -> PyResult<()> {
        self.sim_mut()?.setup_mut().sources.clear();
        Ok(())
    }

    fn set_source_value(&mut self, source_idx: usize, value: f32) -> PyResult<()> {
        self.sim_mut()?
            .set_source_value(source_idx, value)
            .map_err(PyValueError::new_err)
    }

    fn set_source_values(&mut self, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let vals = extract_array1_f32(values)?;
        let slice = vals
            .as_slice()
            .expect("extracted 1D array is contiguous");
        self.sim_mut()?
            .set_source_values(slice)
            .map_err(PyValueError::new_err)
    }

    // --- Probes ---

    #[pyo3(signature = (label, field, offset, size = (1, 1, 1), reduction = "sum"))]
    fn add_probe(
        &mut self,
        label: &str,
        field: &str,
        offset: (u32, u32, u32),
        size: (u32, u32, u32),
        reduction: &str,
    ) -> PyResult<usize> {
        let spec = ProbeSpec::box_probe(
            label,
            parse_field_component(field)?,
            parse_vec3_u32(offset),
            parse_vec3_u32(size),
            parse_reduction(reduction)?,
        );
        self.sim_mut()?
            .add_probe(spec)
            .map_err(PyValueError::new_err)
    }

    fn add_point_probe(
        &mut self,
        label: &str,
        field: &str,
        pos: (u32, u32, u32),
    ) -> PyResult<usize> {
        let spec = ProbeSpec::point(label, parse_field_component(field)?, parse_vec3_u32(pos));
        self.sim_mut()?
            .add_probe(spec)
            .map_err(PyValueError::new_err)
    }

    fn add_line_voltage_probe(
        &mut self,
        label: &str,
        axis: &str,
        offset: (u32, u32, u32),
        length: u32,
    ) -> PyResult<usize> {
        let spec = ProbeSpec::line_voltage(label, parse_axis(axis)?, parse_vec3_u32(offset), length);
        self.sim_mut()?
            .add_probe(spec)
            .map_err(PyValueError::new_err)
    }

    fn add_domain_energy_probe(&mut self, label: &str, field: &str) -> PyResult<usize> {
        let comp = parse_field_component(field)?;
        let spec = ProbeSpec::domain_energy(label, comp, &self.sim()?.setup().grid);
        self.sim_mut()?
            .add_probe(spec)
            .map_err(PyValueError::new_err)
    }

    fn add_domain_max_abs_probe(&mut self, label: &str, field: &str) -> PyResult<usize> {
        let comp = parse_field_component(field)?;
        let spec = ProbeSpec::domain_max_abs(label, comp, &self.sim()?.setup().grid);
        self.sim_mut()?
            .add_probe(spec)
            .map_err(PyValueError::new_err)
    }

    fn probe_labels(&self) -> PyResult<Vec<String>> {
        Ok(self
            .sim()?
            .probes()
            .specs()
            .iter()
            .map(|s| s.label.clone())
            .collect())
    }

    fn record_probes(&mut self) -> PyResult<Option<usize>> {
        Ok(self.sim_mut()?.record_probes())
    }

    fn clear_probe_samples(&mut self) -> PyResult<()> {
        self.sim_mut()?.clear_probe_samples();
        Ok(())
    }

    fn clear_probes(&mut self) -> PyResult<()> {
        self.sim_mut()?.clear_probes();
        Ok(())
    }

    fn reserve_probe_samples(&mut self, min_capacity: usize) -> PyResult<()> {
        self.sim_mut()?.reserve_probe_samples(min_capacity);
        Ok(())
    }

    /// Reads all GPU-recorded probe samples back as a 2D `float32` NumPy array of shape
    /// `(recorded_samples, num_probes)`.
    fn read_probes<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let sim = self.sim_mut()?;
        let data = py.detach(|| pollster::block_on(sim.read_probes()));
        Ok(data.into_pyarray(py))
    }

    // --- Field read/write ---

    /// Reads one full 3D field component (`'vx'`, `'vy'`, `'vz'`, `'ix'`, `'iy'`, `'iz'`) from GPU
    /// as a 3D `float32` NumPy array of shape `(nz, ny, nx)`.
    fn read_field<'py>(
        &mut self,
        py: Python<'py>,
        field: &str,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let comp = parse_field_component(field)?;
        let sim = self.sim_mut()?;
        let data = py.detach(|| pollster::block_on(sim.read_field(comp)));
        Ok(data.into_pyarray(py))
    }

    /// Writes a 3D `float32`/`float64` NumPy array directly into one GPU field buffer.
    fn write_field(&mut self, field: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let comp = parse_field_component(field)?;
        let shape = comp.shape(&self.sim()?.setup().grid);
        let arr = extract_array3_f32(data, shape)?;
        let queue = self.ctx.queue.clone();
        let sim = self.sim_mut()?;
        let binding = comp.array_mut(&mut sim.setup_mut().grid);
        binding.cpu = arr;
        binding.write(&queue);
        Ok(())
    }

    // --- Execution: high-level max-rate batched & low-level custom loop ---

    #[pyo3(signature = (steps, batch_size = 64, record_stride = None))]
    fn run_steps(
        &mut self,
        py: Python<'_>,
        steps: usize,
        batch_size: usize,
        record_stride: Option<usize>,
    ) -> PyResult<()> {
        let sim = self.sim_mut()?;
        py.detach(|| sim.run_steps(steps, batch_size, record_stride));
        Ok(())
    }

    #[pyo3(signature = (waveforms, batch_size = 64, record_stride = None))]
    fn run_with_waveforms(
        &mut self,
        py: Python<'_>,
        waveforms: &Bound<'_, PyAny>,
        batch_size: usize,
        record_stride: Option<usize>,
    ) -> PyResult<()> {
        let num_sources = self.sim()?.setup().sources.len();
        let wf = extract_array2_f32(waveforms, num_sources)?;
        let sim = self.sim_mut()?;
        py.detach(|| sim.run_with_waveforms(&wf, batch_size, record_stride))
            .map_err(PyValueError::new_err)
    }

    /// Runs FDTD steps (optionally driving `waveforms` first, then zero-source ringdown) until
    /// domain energy decays below `decay_db` relative to peak or `max_steps` is reached.
    #[pyo3(signature = (
        waveforms = None,
        decay_db = -50.0,
        check_every = 128,
        min_steps = None,
        max_steps = 4096,
        batch_size = 64,
        record_stride = Some(1)
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_until_decayed(
        &mut self,
        py: Python<'_>,
        waveforms: Option<&Bound<'_, PyAny>>,
        decay_db: f32,
        check_every: usize,
        min_steps: Option<usize>,
        max_steps: usize,
        batch_size: usize,
        record_stride: Option<usize>,
    ) -> PyResult<PyDecayStopResult> {
        let num_sources = self.sim()?.setup().sources.len();
        let wf = match waveforms {
            Some(arr) => Some(extract_array2_f32(arr, num_sources)?),
            None => None,
        };
        let resolved_min = min_steps.unwrap_or_else(|| {
            wf.as_ref().map_or(check_every, |w| w.ncols())
        });
        let config = DecayStopConfig {
            decay_db,
            min_steps: resolved_min,
            max_steps,
            check_every,
            batch_size,
            record_stride,
        };
        let sim = self.sim_mut()?;
        let res = py
            .detach(|| {
                pollster::block_on(async {
                    match &wf {
                        Some(w) => sim.run_with_waveforms_until_decayed(w, config).await,
                        None => sim.run_until_decayed(config).await,
                    }
                })
            })
            .map_err(PyValueError::new_err)?;
        Ok(PyDecayStopResult { inner: res })
    }

    fn apply_sources(&mut self) -> PyResult<()> {
        self.sim_mut()?.apply_sources();
        Ok(())
    }

    fn step_voltage(&mut self) -> PyResult<()> {
        self.sim_mut()?.step_voltage();
        Ok(())
    }

    fn step_current(&mut self) -> PyResult<()> {
        self.sim_mut()?.step_current();
        Ok(())
    }

    fn step_once(&mut self) -> PyResult<()> {
        self.sim_mut()?.step_once();
        Ok(())
    }

    fn flush(&mut self) -> PyResult<()> {
        self.sim_mut()?.flush();
        Ok(())
    }

    fn sync(&mut self, py: Python<'_>) -> PyResult<()> {
        let sim = self.sim_mut()?;
        py.detach(|| sim.sync());
        Ok(())
    }

    // --- Visualiser integration ---

    /// Opens the native 3D/2D visualiser directly on this simulation's live GPU buffers
    /// (zero-copy). Returns when the window is closed, keeping the simulation usable.
    #[pyo3(signature = (
        title = "Python Simulation",
        read_only = false,
        viewer = "volume",
        steps_per_frame = 16,
        window_size = (1280.0, 800.0)
    ))]
    fn inspect(
        &mut self,
        py: Python<'_>,
        title: &str,
        read_only: bool,
        viewer: &str,
        steps_per_frame: usize,
        window_size: (f32, f32),
    ) -> PyResult<()> {
        let viewer_kind = parse_viewer_kind(viewer)?;
        let options = LaunchOptions {
            window_title: title.to_owned(),
            initial_size: Some([window_size.0, window_size.1]),
            viewer_kind,
            steps_per_frame,
        };
        let ctx = self.ctx.clone();
        let title_owned = title.to_owned();
        let sim = self.sim_mut()?;
        py.detach(|| visualiser::inspect_simulation(&ctx, sim, title_owned, read_only, options))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Opens the native 3D/2D visualiser driven by a custom Python callback `on_step(sim, steps)`.
    ///
    /// On every `Step` or running frame, `on_step` receives this exact `Simulation` instance and
    /// the requested step count. Any Python exception raised inside `on_step` pauses playback and
    /// is shown in the visualiser UI without crashing.
    #[pyo3(signature = (
        on_step,
        title = "Python Simulation",
        viewer = "volume",
        steps_per_frame = 16,
        window_size = (1280.0, 800.0)
    ))]
    fn run_visualiser(
        slf: &Bound<'_, Self>,
        on_step: Py<PyAny>,
        title: &str,
        viewer: &str,
        steps_per_frame: usize,
        window_size: (f32, f32),
    ) -> PyResult<()> {
        let viewer_kind = parse_viewer_kind(viewer)?;
        let options = LaunchOptions {
            window_title: title.to_owned(),
            initial_size: Some([window_size.0, window_size.1]),
            viewer_kind,
            steps_per_frame,
        };

        let (ctx, mut sim) = {
            let mut borrowed = slf.borrow_mut();
            let sim = borrowed.inner.take().ok_or_else(|| {
                PyRuntimeError::new_err("Simulation is already open in a visualiser window")
            })?;
            (borrowed.ctx.clone(), sim)
        };
        sim.flush();

        let py_sim = slf.clone().unbind();
        let driver = PyCallbackDriver::new(title.to_owned(), sim, py_sim, on_step);
        let launch_result = visualiser::launch_driver(&ctx, driver, options);

        match launch_result {
            Ok(driver) => {
                slf.borrow_mut().restore_sim(driver.into_simulation());
                Ok(())
            }
            Err(err) => Err(PyRuntimeError::new_err(err.to_string())),
        }
    }
}

#[pymodule]
fn _ec_fdtd(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyWgpuContext>()?;
    m.add_class::<PyDecayStopResult>()?;
    m.add_class::<PySimulation>()?;
    m.add("AIR_EPSILON_R", AIR_EPSILON_R)?;
    m.add("FR4_EPSILON_R", FR4_EPSILON_R)?;
    m.add("VACUUM_MU_R", VACUUM_MU_R)?;
    m.add("COPPER_SIGMA", COPPER_SIGMA)?;
    Ok(())
}
