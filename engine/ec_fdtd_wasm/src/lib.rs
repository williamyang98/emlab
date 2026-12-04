//! WebAssembly / WebGPU TypeScript & JavaScript bindings for `ec_fdtd_3d` and `visualiser_ui`.
//!
//! Designed around CUDA-style asynchronous execution:
//! - All readbacks (`readProbes`, `readField`, `readSlice`, `readSubvolume`, `sync`) return
//!   `Promise`s backed by standalone `'static` [`gpu_common::GpuReadback`] / [`gpu_common::GpuEvent`]
//!   handles via `wasm_bindgen_futures::future_to_promise`, immediately releasing `&mut Simulation`
//!   so JavaScript can overlap stepping, rendering, and readbacks without `RefCell` aliasing errors.
//! - Zero-copy `<canvas>` rendering ([`CanvasRenderer`]) renders 3D volume ray-marching and 2D
//!   Z-slices directly from a detached [`FieldView`] into a browser WebGPU swapchain texture with
//!   zero CPU readbacks.

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::PmlConfig,
    grid::FieldView,
    lumped::{LumpedElement, PecSheet},
    probes::{FieldComponent, ProbeSpec},
    runner::{CurrentSource, GpuCurrentSource, Setup},
    simulation::{DecayStepOutcome, DecayStopConfig, DecayStopResult, DecayStopTracker, Simulation},
};
use gpu_common::{GpuContext, primitives::Axis3D};
use js_sys::{Array, Float32Array, Promise, Uint8ClampedArray, Uint32Array};
use ndarray::{Array2, Array3, s};
use visualiser_ui::{
    ec_fdtd_3d_viewer::Quantity,
    offscreen::{OffscreenRenderer, SliceCameraConfig, VolumeCameraConfig},
};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

fn js_err(msg: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&msg.to_string())
}

fn parse_axis(axis: &str) -> Result<Axis3D, JsValue> {
    match axis.trim().to_ascii_lowercase().as_str() {
        "x" => Ok(Axis3D::X),
        "y" => Ok(Axis3D::Y),
        "z" => Ok(Axis3D::Z),
        other => Err(js_err(format!(
            "Invalid axis '{other}'; expected 'x', 'y', or 'z'"
        ))),
    }
}

fn parse_field_component(field: &str) -> Result<FieldComponent, JsValue> {
    match field.trim().to_ascii_lowercase().as_str() {
        "vx" => Ok(FieldComponent::Voltage(Axis3D::X)),
        "vy" => Ok(FieldComponent::Voltage(Axis3D::Y)),
        "vz" => Ok(FieldComponent::Voltage(Axis3D::Z)),
        "ix" => Ok(FieldComponent::Current(Axis3D::X)),
        "iy" => Ok(FieldComponent::Current(Axis3D::Y)),
        "iz" => Ok(FieldComponent::Current(Axis3D::Z)),
        other => Err(js_err(format!(
            "Invalid field '{other}'; expected one of 'vx', 'vy', 'vz', 'ix', 'iy', 'iz'"
        ))),
    }
}

fn parse_quantity(quantity: &str) -> Result<Quantity, JsValue> {
    match quantity.trim().to_ascii_lowercase().as_str() {
        "voltage" | "v" | "e" => Ok(Quantity::Voltage),
        "face_current" | "facecurrent" | "h" => Ok(Quantity::FaceCurrent),
        "edge_current" | "edgecurrent" | "j" => Ok(Quantity::EdgeCurrent),
        "epsilon_r" | "eps_r" => Ok(Quantity::EpsilonR),
        "sigma_k" | "sigma" => Ok(Quantity::SigmaK),
        "mu_r" => Ok(Quantity::MuR),
        other => Err(js_err(format!(
            "Invalid quantity '{other}'; expected 'voltage', 'face_current', 'edge_current', 'epsilon_r', 'sigma_k', or 'mu_r'"
        ))),
    }
}

/// Shared WebGPU context for browser simulations and zero-copy `<canvas>` renderers.
#[wasm_bindgen(js_name = WebGpuContext)]
#[derive(Clone)]
pub struct WasmWebGpuContext {
    inner: GpuContext,
}

#[wasm_bindgen(js_class = WebGpuContext)]
impl WasmWebGpuContext {
    /// Asynchronously requests a browser WebGPU adapter and device.
    #[wasm_bindgen(js_name = create)]
    pub fn create(strict_webgpu_limits: Option<bool>) -> Promise {
        let strict = strict_webgpu_limits.unwrap_or(false);
        future_to_promise(async move {
            let limits = if strict {
                Some(wgpu::Limits::default())
            } else {
                None
            };
            let inner = GpuContext::new(limits, Some("ec_fdtd_wasm_device"))
                .await
                .map_err(js_err)?;
            Ok(JsValue::from(Self { inner }))
        })
    }

    #[wasm_bindgen(getter, js_name = maxStorageBuffersPerShaderStage)]
    pub fn max_storage_buffers_per_shader_stage(&self) -> u32 {
        self.inner
            .device
            .limits()
            .max_storage_buffers_per_shader_stage
    }
}

/// Detached, zero-copy handle to a simulation's GPU field and material buffers.
///
/// Pass to [`CanvasRenderer`] or [`OffscreenRenderer`] without borrowing [`Simulation`].
#[wasm_bindgen(js_name = FieldView)]
#[derive(Clone)]
pub struct WasmFieldView {
    inner: FieldView,
}

#[wasm_bindgen(js_class = FieldView)]
impl WasmFieldView {
    #[wasm_bindgen(getter)]
    pub fn size(&self) -> Uint32Array {
        let s = self.inner.grid_size;
        Uint32Array::from([s.x as u32, s.y as u32, s.z as u32].as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn dt(&self) -> f32 {
        self.inner.dt
    }

    #[wasm_bindgen(js_name = fieldShape)]
    pub fn field_shape(&self, field: &str) -> Result<Uint32Array, JsValue> {
        let comp = parse_field_component(field)?;
        let [nz, ny, nx] = self.inner.field_shape(comp);
        Ok(Uint32Array::from([nz as u32, ny as u32, nx as u32].as_slice()))
    }
}

/// Completed GPU field / slice / subvolume readback returned by `Simulation.read*` promises.
#[wasm_bindgen(js_name = FieldData)]
pub struct WasmFieldData {
    step: usize,
    shape: Vec<u32>,
    values: Vec<f32>,
}

#[wasm_bindgen(js_class = FieldData)]
impl WasmFieldData {
    #[wasm_bindgen(getter)]
    pub fn step(&self) -> usize {
        self.step
    }

    #[wasm_bindgen(getter)]
    pub fn shape(&self) -> Uint32Array {
        Uint32Array::from(self.shape.as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn data(&self) -> Float32Array {
        Float32Array::from(self.values.as_slice())
    }
}

/// Completed GPU probe matrix `(numSamples, numProbes)` returned by `Simulation.readProbes()`.
#[wasm_bindgen(js_name = ProbeData)]
pub struct WasmProbeData {
    num_samples: usize,
    num_probes: usize,
    values: Vec<f32>,
}

#[wasm_bindgen(js_class = ProbeData)]
impl WasmProbeData {
    #[wasm_bindgen(getter, js_name = numSamples)]
    pub fn num_samples(&self) -> usize {
        self.num_samples
    }

    #[wasm_bindgen(getter, js_name = numProbes)]
    pub fn num_probes(&self) -> usize {
        self.num_probes
    }

    #[wasm_bindgen(getter)]
    pub fn data(&self) -> Float32Array {
        Float32Array::from(self.values.as_slice())
    }
}

/// Summary returned when a [`DecayStopTracker`] reaches convergence or `maxSteps`.
#[wasm_bindgen(js_name = DecayStopResult)]
#[derive(Clone, Copy)]
pub struct WasmDecayStopResult {
    inner: DecayStopResult,
}

#[wasm_bindgen(js_class = DecayStopResult)]
impl WasmDecayStopResult {
    #[wasm_bindgen(getter, js_name = stepsRun)]
    pub fn steps_run(&self) -> usize {
        self.inner.steps_run
    }

    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.inner.converged
    }

    #[wasm_bindgen(getter, js_name = peakEnergy)]
    pub fn peak_energy(&self) -> f32 {
        self.inner.peak_energy
    }

    #[wasm_bindgen(getter, js_name = finalEnergy)]
    pub fn final_energy(&self) -> f32 {
        self.inner.final_energy
    }

    #[wasm_bindgen(getter, js_name = finalDecayDb)]
    pub fn final_decay_db(&self) -> f32 {
        self.inner.final_decay_db
    }
}

/// Pure-data state machine for non-blocking energy-decay auto-stop execution in browser render
/// loops (`requestAnimationFrame` or `async`/`await`).
#[wasm_bindgen(js_name = DecayStopTracker)]
pub struct WasmDecayStopTracker {
    inner: DecayStopTracker,
}

#[wasm_bindgen(js_class = DecayStopTracker)]
impl WasmDecayStopTracker {
    #[wasm_bindgen(constructor)]
    pub fn new(
        decay_db: f32,
        min_steps: usize,
        max_steps: usize,
        check_every: usize,
        batch_size: usize,
        record_stride: Option<usize>,
        waveform_len: Option<usize>,
    ) -> Result<Self, JsValue> {
        let cfg = DecayStopConfig {
            decay_db,
            min_steps,
            max_steps,
            check_every,
            batch_size,
            record_stride,
        };
        let inner = DecayStopTracker::new(cfg, waveform_len).map_err(js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter, js_name = isFinished)]
    pub fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }

    #[wasm_bindgen(getter, js_name = stepsRun)]
    pub fn steps_run(&self) -> usize {
        self.inner.steps_run()
    }

    #[wasm_bindgen(js_name = observeEnergy)]
    pub fn observe_energy(
        &mut self,
        steps_just_run: usize,
        e_v: f32,
        e_i: f32,
    ) -> Result<Option<WasmDecayStopResult>, JsValue> {
        let res = self
            .inner
            .observe_energy(steps_just_run, e_v, e_i)
            .map_err(js_err)?;
        Ok(res.map(|inner| WasmDecayStopResult { inner }))
    }

    #[wasm_bindgen(js_name = currentResult)]
    pub fn current_result(&self) -> WasmDecayStopResult {
        WasmDecayStopResult {
            inner: self.inner.current_result(),
        }
    }
}

/// Energy sample returned by `Simulation.enqueueDecayStep(tracker)`.
#[wasm_bindgen(js_name = DecayEnergySample)]
#[derive(Clone, Copy)]
pub struct WasmDecayEnergySample {
    steps_encoded: usize,
    e_v: f32,
    e_i: f32,
    finished: Option<DecayStopResult>,
}

#[wasm_bindgen(js_class = DecayEnergySample)]
impl WasmDecayEnergySample {
    #[wasm_bindgen(getter, js_name = stepsEncoded)]
    pub fn steps_encoded(&self) -> usize {
        self.steps_encoded
    }

    #[wasm_bindgen(getter, js_name = energyV)]
    pub fn energy_v(&self) -> f32 {
        self.e_v
    }

    #[wasm_bindgen(getter, js_name = energyI)]
    pub fn energy_i(&self) -> f32 {
        self.e_i
    }

    #[wasm_bindgen(getter, js_name = finishedResult)]
    pub fn finished_result(&self) -> Option<WasmDecayStopResult> {
        self.finished.map(|inner| WasmDecayStopResult { inner })
    }
}

/// WebGPU-accelerated 3D Equivalent-Circuit FDTD simulation exposed to JavaScript / TypeScript.
#[wasm_bindgen(js_name = Simulation)]
pub struct WasmSimulation {
    inner: Simulation,
}

#[wasm_bindgen(js_class = Simulation)]
impl WasmSimulation {
    /// Creates an empty free-space uniform grid of size `(nx, ny, nz)` with optional cell spacing
    /// and uniform CPML thickness. Call `bakeMaterials()` after editing materials / PEC / lumped
    /// elements.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &WasmWebGpuContext,
        nx: usize,
        ny: usize,
        nz: usize,
        dx: Option<f32>,
        dy: Option<f32>,
        dz: Option<f32>,
        pml_thickness: Option<usize>,
        bake: Option<bool>,
    ) -> Result<Self, JsValue> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(js_err("Grid dimensions must all be >= 1"));
        }
        let spacing = Vector3::new(dx.unwrap_or(1.0), dy.unwrap_or(1.0), dz.unwrap_or(1.0));
        if !spacing.x.is_finite()
            || spacing.x <= 0.0
            || !spacing.y.is_finite()
            || spacing.y <= 0.0
            || !spacing.z.is_finite()
            || spacing.z <= 0.0
        {
            return Err(js_err("Cell spacing must be finite and positive"));
        }

        let mut setup = Setup::new(ctx.inner.device.clone(), Vector3::new(nx, ny, nz));
        setup.grid.init_uniform_empty(spacing);
        setup.grid.pml = match pml_thickness.unwrap_or(0) {
            0 => PmlConfig::disabled(),
            n => PmlConfig::uniform(n),
        };

        let gpu_ctx = ctx.inner.clone();
        let inner = if bake.unwrap_or(false) {
            Simulation::new_baked(gpu_ctx, setup)
        } else {
            Simulation::new(gpu_ctx, setup)
        };
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn size(&self) -> Uint32Array {
        let s = self.inner.setup().size;
        Uint32Array::from([s.x as u32, s.y as u32, s.z as u32].as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn dt(&self) -> f32 {
        self.inner.setup().grid.dt
    }

    #[wasm_bindgen(getter, js_name = currentStep)]
    pub fn current_step(&self) -> usize {
        self.inner.current_step()
    }

    #[wasm_bindgen(getter, js_name = numSources)]
    pub fn num_sources(&self) -> usize {
        self.inner.setup().sources.len()
    }

    #[wasm_bindgen(getter, js_name = numProbes)]
    pub fn num_probes(&self) -> usize {
        self.inner.probes().len()
    }

    #[wasm_bindgen(getter, js_name = recordedSamples)]
    pub fn recorded_samples(&self) -> usize {
        self.inner.probes().recorded_samples()
    }

    /// Returns a detached zero-copy [`FieldView`] handle to this simulation's GPU buffers.
    #[wasm_bindgen(js_name = fieldView)]
    pub fn field_view(&self) -> WasmFieldView {
        WasmFieldView {
            inner: self.inner.field_view(),
        }
    }

    // --- Materials, PEC sheets & lumped elements ---

    #[wasm_bindgen(js_name = fillMaterialBox)]
    #[allow(clippy::too_many_arguments)]
    pub fn fill_material_box(
        &mut self,
        ox: usize,
        oy: usize,
        oz: usize,
        sx: usize,
        sy: usize,
        sz: usize,
        epsilon_r: Option<f32>,
        sigma_k: Option<f32>,
        mu_r: Option<f32>,
    ) -> Result<(), JsValue> {
        let grid_size = self.inner.setup().size;
        if ox + sx > grid_size.x || oy + sy > grid_size.y || oz + sz > grid_size.z {
            return Err(js_err(format!(
                "Material box ({ox}..{}, {oy}..{}, {oz}..{}) exceeds grid size ({}, {}, {})",
                ox + sx,
                oy + sy,
                oz + sz,
                grid_size.x,
                grid_size.y,
                grid_size.z
            )));
        }
        let grid = &mut self.inner.setup_mut().grid;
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

    #[wasm_bindgen(js_name = setEpsilonR)]
    pub fn set_epsilon_r(&mut self, values: &[f32]) -> Result<(), JsValue> {
        let shape = self.inner.setup().grid.epsilon_r.gpu.shape;
        let arr = Array3::from_shape_vec(shape, values.to_vec()).map_err(js_err)?;
        self.inner.setup_mut().grid.epsilon_r.cpu = arr;
        Ok(())
    }

    #[wasm_bindgen(js_name = setSigmaK)]
    pub fn set_sigma_k(&mut self, values: &[f32]) -> Result<(), JsValue> {
        let shape = self.inner.setup().grid.sigma_k.gpu.shape;
        let arr = Array3::from_shape_vec(shape, values.to_vec()).map_err(js_err)?;
        self.inner.setup_mut().grid.sigma_k.cpu = arr;
        Ok(())
    }

    #[wasm_bindgen(js_name = setMuR)]
    pub fn set_mu_r(&mut self, values: &[f32]) -> Result<(), JsValue> {
        let shape = self.inner.setup().grid.mu_r.gpu.shape;
        let arr = Array3::from_shape_vec(shape, values.to_vec()).map_err(js_err)?;
        self.inner.setup_mut().grid.mu_r.cpu = arr;
        Ok(())
    }

    #[wasm_bindgen(js_name = addPecSheet)]
    pub fn add_pec_sheet(
        &mut self,
        normal: &str,
        plane_index: usize,
        u_start: usize,
        u_end: usize,
        v_start: usize,
        v_end: usize,
    ) -> Result<usize, JsValue> {
        let sheet = PecSheet {
            normal: parse_axis(normal)?,
            plane_index,
            u_range: u_start..u_end,
            v_range: v_start..v_end,
        };
        self.inner.add_pec_sheet(sheet).map_err(js_err)
    }

    #[wasm_bindgen(js_name = addLumpedRlc)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_lumped_rlc(
        &mut self,
        ox: u32,
        oy: u32,
        oz: u32,
        sx: u32,
        sy: u32,
        sz: u32,
        direction: &str,
        r_ohms: Option<f32>,
        c_farads: Option<f32>,
        l_henries: Option<f32>,
    ) -> Result<usize, JsValue> {
        let elem = LumpedElement::parallel_rlc(
            parse_axis(direction)?,
            Vector3::new(ox, oy, oz),
            Vector3::new(sx, sy, sz),
            r_ohms,
            c_farads,
            l_henries,
        );
        self.inner.add_lumped_element(elem).map_err(js_err)
    }

    #[wasm_bindgen(js_name = bakeMaterials)]
    pub fn bake_materials(&mut self) {
        self.inner.bake_materials();
    }

    #[wasm_bindgen(js_name = resetFields)]
    pub fn reset_fields(&mut self) {
        self.inner.reset_fields();
    }

    // --- Sources ---

    #[wasm_bindgen(js_name = addCurrentSource)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_current_source(
        &mut self,
        ox: u32,
        oy: u32,
        oz: u32,
        sx: u32,
        sy: u32,
        sz: u32,
        direction: &str,
        value: Option<f32>,
    ) -> Result<usize, JsValue> {
        if sx == 0 || sy == 0 || sz == 0 {
            return Err(js_err("Source size must be >= 1 on every axis"));
        }
        let axis = parse_axis(direction)?;
        let device = self.inner.device().clone();
        let mut src = GpuCurrentSource::new(device, Some("wasm_source"));
        src.cpu = CurrentSource {
            offset: Vector3::new(ox, oy, oz),
            size: Vector3::new(sx, sy, sz),
            direction: axis,
            value: value.unwrap_or(1.0),
        };
        let sources = &mut self.inner.setup_mut().sources;
        let idx = sources.len();
        sources.push(src);
        Ok(idx)
    }

    #[wasm_bindgen(js_name = clearSources)]
    pub fn clear_sources(&mut self) {
        self.inner.setup_mut().sources.clear();
    }

    #[wasm_bindgen(js_name = setSourceValue)]
    pub fn set_source_value(&mut self, source_idx: usize, value: f32) -> Result<(), JsValue> {
        self.inner
            .set_source_value(source_idx, value)
            .map_err(js_err)
    }

    #[wasm_bindgen(js_name = setSourceValues)]
    pub fn set_source_values(&mut self, values: &[f32]) -> Result<(), JsValue> {
        self.inner.set_source_values(values).map_err(js_err)
    }

    // --- Probes ---

    #[wasm_bindgen(js_name = addPointProbe)]
    pub fn add_point_probe(
        &mut self,
        label: &str,
        field: &str,
        x: u32,
        y: u32,
        z: u32,
    ) -> Result<usize, JsValue> {
        let spec = ProbeSpec::point(label, parse_field_component(field)?, Vector3::new(x, y, z));
        self.inner.add_probe(spec).map_err(js_err)
    }

    #[wasm_bindgen(js_name = addLineVoltageProbe)]
    pub fn add_line_voltage_probe(
        &mut self,
        label: &str,
        axis: &str,
        ox: u32,
        oy: u32,
        oz: u32,
        length: u32,
    ) -> Result<usize, JsValue> {
        let spec = ProbeSpec::line_voltage(label, parse_axis(axis)?, Vector3::new(ox, oy, oz), length);
        self.inner.add_probe(spec).map_err(js_err)
    }

    #[wasm_bindgen(js_name = addDomainEnergyProbe)]
    pub fn add_domain_energy_probe(&mut self, label: &str, field: &str) -> Result<usize, JsValue> {
        let comp = parse_field_component(field)?;
        let spec = ProbeSpec::domain_energy(label, comp, &self.inner.setup().grid);
        self.inner.add_probe(spec).map_err(js_err)
    }

    #[wasm_bindgen(js_name = probeLabels)]
    pub fn probe_labels(&self) -> Array {
        self.inner
            .probes()
            .specs()
            .iter()
            .map(|s| JsValue::from_str(&s.label))
            .collect()
    }

    #[wasm_bindgen(js_name = clearProbeSamples)]
    pub fn clear_probe_samples(&mut self) {
        self.inner.clear_probe_samples();
    }

    // --- Non-blocking execution ---

    #[wasm_bindgen(js_name = stepOnce)]
    pub fn step_once(&mut self) {
        self.inner.step_once();
    }

    #[wasm_bindgen(js_name = runSteps)]
    pub fn run_steps(
        &mut self,
        steps: usize,
        batch_size: Option<usize>,
        record_stride: Option<usize>,
    ) {
        self.inner
            .run_steps(steps, batch_size.unwrap_or(64), record_stride);
    }

    /// Drives `numSteps` FDTD steps from a flat row-major `[numSources, numSteps]` `Float32Array`.
    #[wasm_bindgen(js_name = runWithWaveforms)]
    pub fn run_with_waveforms(
        &mut self,
        waveforms: &[f32],
        num_sources: usize,
        num_steps: usize,
        batch_size: Option<usize>,
        record_stride: Option<usize>,
    ) -> Result<(), JsValue> {
        let wf = Array2::from_shape_vec((num_sources, num_steps), waveforms.to_vec())
            .map_err(js_err)?;
        self.inner
            .run_with_waveforms(&wf, batch_size.unwrap_or(64), record_stride)
            .map_err(js_err)
    }

    pub fn flush(&mut self) {
        self.inner.flush();
    }

    /// Writes a flat `(nz, ny, nx)` `Float32Array` directly into one VRAM field buffer.
    #[wasm_bindgen(js_name = writeField)]
    pub fn write_field(&mut self, field: &str, values: &[f32]) -> Result<(), JsValue> {
        let comp = parse_field_component(field)?;
        let shape = comp.shape(&self.inner.setup().grid);
        let arr = Array3::from_shape_vec(shape, values.to_vec()).map_err(js_err)?;
        self.inner.write_field(comp, &arr).map_err(js_err)
    }

    // --- Standalone Promise readbacks & events (never hold `&mut Simulation` across `await`) ---

    /// Submits any pending work and returns a `Promise<void>` that resolves once the GPU finishes.
    pub fn sync(&mut self) -> Promise {
        let event = self.inner.record_event();
        future_to_promise(async move {
            event.await.map_err(js_err)?;
            Ok(JsValue::UNDEFINED)
        })
    }

    /// Starts a non-blocking GPU probe readback and returns `Promise<ProbeData>`.
    /// Releases `&mut Simulation` immediately so stepping/rendering can overlap with the readback.
    #[wasm_bindgen(js_name = readProbes)]
    pub fn read_probes(&mut self) -> Promise {
        let num_probes = self.inner.probes().len();
        let pending = self.inner.begin_read_probes();
        future_to_promise(async move {
            let data = match pending {
                Some(rb) => rb.await.map_err(js_err)?,
                None => Array2::zeros((0, num_probes)),
            };
            let shape = data.shape();
            let (num_samples, num_probes) = (shape[0], shape[1]);
            let values = data.into_raw_vec_and_offset().0;
            Ok(JsValue::from(WasmProbeData {
                num_samples,
                num_probes,
                values,
            }))
        })
    }

    /// Starts a non-blocking full 3D field readback and returns `Promise<FieldData>`.
    #[wasm_bindgen(js_name = readField)]
    pub fn read_field(&mut self, field: &str) -> Result<Promise, JsValue> {
        let comp = parse_field_component(field)?;
        let pending = self.inner.begin_read_field(comp).map_err(js_err)?;
        let step = pending.step();
        let shape: Vec<u32> = pending.shape().iter().map(|&d| d as u32).collect();
        Ok(future_to_promise(async move {
            let arr = pending.await.map_err(js_err)?;
            let values = arr.into_raw_vec_and_offset().0;
            Ok(JsValue::from(WasmFieldData {
                step,
                shape,
                values,
            }))
        }))
    }

    /// Starts a non-blocking 2D slice readback and returns `Promise<FieldData>`.
    #[wasm_bindgen(js_name = readSlice)]
    pub fn read_slice(
        &mut self,
        field: &str,
        axis: &str,
        index: usize,
        stride0: Option<usize>,
        stride1: Option<usize>,
    ) -> Result<Promise, JsValue> {
        let comp = parse_field_component(field)?;
        let ax = parse_axis(axis)?;
        let pending = self
            .inner
            .begin_read_slice(comp, ax, index, [stride0.unwrap_or(1), stride1.unwrap_or(1)])
            .map_err(js_err)?;
        let step = pending.step();
        let shape: Vec<u32> = pending.shape().iter().map(|&d| d as u32).collect();
        Ok(future_to_promise(async move {
            let arr = pending.await.map_err(js_err)?;
            let values = arr.into_raw_vec_and_offset().0;
            Ok(JsValue::from(WasmFieldData {
                step,
                shape,
                values,
            }))
        }))
    }

    /// Enqueues one non-blocking chunk for a [`DecayStopTracker`] and returns a
    /// `Promise<DecayEnergySample>`, releasing `&mut Simulation` immediately across `await`.
    #[wasm_bindgen(js_name = enqueueDecayStep)]
    pub fn enqueue_decay_step(
        &mut self,
        tracker: &WasmDecayStopTracker,
    ) -> Result<Promise, JsValue> {
        let outcome = self
            .inner
            .enqueue_decay_step(&tracker.inner, None)
            .map_err(js_err)?;
        Ok(future_to_promise(async move {
            let sample = match outcome {
                DecayStepOutcome::Finished(res) => WasmDecayEnergySample {
                    steps_encoded: 0,
                    e_v: res.final_energy,
                    e_i: 0.0,
                    finished: Some(res),
                },
                DecayStepOutcome::PendingEnergy {
                    steps_encoded,
                    energy,
                } => {
                    let (e_v, e_i) = energy.await.map_err(js_err)?;
                    WasmDecayEnergySample {
                        steps_encoded,
                        e_v,
                        e_i,
                        finished: None,
                    }
                }
            };
            Ok(JsValue::from(sample))
        }))
    }
}

/// Zero-copy WebGPU `<canvas>` renderer backed by `visualiser_ui::OffscreenRenderer`.
///
/// Renders 3D ray-marched volumes and 2D Z-slices directly from a detached [`FieldView`] into
/// the canvas swapchain texture with zero CPU readbacks.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = CanvasRenderer)]
pub struct WasmCanvasRenderer {
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    renderer: OffscreenRenderer,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_class = CanvasRenderer)]
impl WasmCanvasRenderer {
    #[wasm_bindgen(constructor)]
    pub fn new(
        ctx: &WasmWebGpuContext,
        canvas: web_sys::HtmlCanvasElement,
    ) -> Result<Self, JsValue> {
        let width = canvas.width().max(1);
        let height = canvas.height().max(1);
        let instance = ctx
            .inner
            .instance
            .as_ref()
            .ok_or_else(|| js_err("GpuContext has no wgpu::Instance"))?;
        let adapter = ctx
            .inner
            .adapter
            .as_ref()
            .ok_or_else(|| js_err("GpuContext has no wgpu::Adapter"))?;
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(js_err)?;
        let caps = surface.get_capabilities(adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| js_err("No compatible WebGPU surface texture format found"))?;
        let mut surface_config = surface
            .get_default_config(adapter, width, height)
            .ok_or_else(|| js_err("WebGPU surface is not compatible with the selected adapter"))?;
        surface_config.format = format;
        surface_config.usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        surface.configure(&ctx.inner.device, &surface_config);
        let renderer = OffscreenRenderer::with_format(
            ctx.inner.clone(),
            width,
            height,
            format,
        )
        .map_err(js_err)?;
        Ok(Self {
            surface,
            surface_config,
            renderer,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), JsValue> {
        let w = width.max(1);
        let h = height.max(1);
        self.surface_config.width = w;
        self.surface_config.height = h;
        self.surface
            .configure(self.renderer.device(), &self.surface_config);
        self.renderer.resize(w, h).map_err(js_err)
    }

    fn acquire_surface_texture(&self) -> Result<Option<wgpu::SurfaceTexture>, JsValue> {
        use wgpu::CurrentSurfaceTexture;
        match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(tex) | CurrentSurfaceTexture::Suboptimal(tex) => {
                Ok(Some(tex))
            }
            CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                self.surface
                    .configure(self.renderer.device(), &self.surface_config);
                Ok(None)
            }
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => Ok(None),
            CurrentSurfaceTexture::Validation => {
                Err(js_err("WebGPU surface validation error while acquiring frame"))
            }
        }
    }

    #[wasm_bindgen(js_name = renderVolume)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_volume(
        &mut self,
        view: &WasmFieldView,
        quantity: Option<String>,
        axis: Option<String>,
        scale_db: Option<f32>,
        density: Option<f32>,
        yaw: Option<f32>,
        pitch: Option<f32>,
    ) -> Result<(), JsValue> {
        let mut cfg = VolumeCameraConfig::default();
        if let Some(q) = quantity {
            cfg.quantity = parse_quantity(&q)?;
        }
        if let Some(a) = axis {
            cfg.axis = parse_axis(&a)?;
        }
        if let Some(s) = scale_db {
            cfg.scale_db = s;
        }
        if let Some(d) = density {
            cfg.density = d;
        }
        if let Some(y) = yaw {
            cfg.yaw = y;
        }
        if let Some(p) = pitch {
            cfg.pitch = p;
        }

        let Some(frame) = self.acquire_surface_texture()? else {
            return Ok(());
        };
        let target = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let vp = (self.surface_config.width, self.surface_config.height);
        let mut stream = self.renderer.context().stream(Some("wasm:canvas_volume"));
        self.renderer
            .encode_volume_to_texture(&mut stream, &view.inner, &cfg, &target, vp);
        stream.submit();
        self.renderer.context().queue.present(frame);
        Ok(())
    }

    #[wasm_bindgen(js_name = renderSlice)]
    pub fn render_slice(
        &mut self,
        view: &WasmFieldView,
        quantity: Option<String>,
        axis: Option<String>,
        z_slice: Option<usize>,
        scale_db: Option<f32>,
    ) -> Result<(), JsValue> {
        let mut cfg = SliceCameraConfig::default();
        if let Some(q) = quantity {
            cfg.quantity = parse_quantity(&q)?;
        }
        if let Some(a) = axis {
            cfg.axis = parse_axis(&a)?;
        }
        if let Some(z) = z_slice {
            cfg.z_slice = z;
        }
        if let Some(s) = scale_db {
            cfg.scale_db = s;
        }

        let Some(frame) = self.acquire_surface_texture()? else {
            return Ok(());
        };
        let target = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let vp = (self.surface_config.width, self.surface_config.height);
        let mut stream = self.renderer.context().stream(Some("wasm:canvas_slice"));
        self.renderer
            .encode_slice_to_texture(&mut stream, &view.inner, &cfg, &target, vp);
        stream.submit();
        self.renderer.context().queue.present(frame);
        Ok(())
    }
}

/// Offscreen RGBA renderer returning `Promise<Uint8ClampedArray>` (compatible with `ImageData` /
/// `<canvas>` 2D fallback or headless screenshot export).
#[wasm_bindgen(js_name = OffscreenRenderer)]
pub struct WasmOffscreenRenderer {
    inner: OffscreenRenderer,
}

#[wasm_bindgen(js_class = OffscreenRenderer)]
impl WasmOffscreenRenderer {
    #[wasm_bindgen(constructor)]
    pub fn new(ctx: &WasmWebGpuContext, width: u32, height: u32) -> Result<Self, JsValue> {
        let inner = OffscreenRenderer::new(ctx.inner.clone(), width, height)
            .map_err(js_err)?;
        Ok(Self { inner })
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), JsValue> {
        self.inner.resize(width, height).map_err(js_err)
    }

    #[wasm_bindgen(js_name = renderVolumeRgba)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_volume_rgba(
        &mut self,
        view: &WasmFieldView,
        quantity: Option<String>,
        axis: Option<String>,
        scale_db: Option<f32>,
        density: Option<f32>,
        yaw: Option<f32>,
        pitch: Option<f32>,
    ) -> Result<Promise, JsValue> {
        let mut cfg = VolumeCameraConfig::default();
        if let Some(q) = quantity {
            cfg.quantity = parse_quantity(&q)?;
        }
        if let Some(a) = axis {
            cfg.axis = parse_axis(&a)?;
        }
        if let Some(s) = scale_db {
            cfg.scale_db = s;
        }
        if let Some(d) = density {
            cfg.density = d;
        }
        if let Some(y) = yaw {
            cfg.yaw = y;
        }
        if let Some(p) = pitch {
            cfg.pitch = p;
        }
        let rb = self.inner.begin_render_volume(&view.inner, &cfg);
        Ok(future_to_promise(async move {
            let img = rb.await.map_err(js_err)?;
            let bytes = img.into_raw_vec_and_offset().0;
            Ok(JsValue::from(Uint8ClampedArray::from(bytes.as_slice())))
        }))
    }

    #[wasm_bindgen(js_name = renderSliceRgba)]
    pub fn render_slice_rgba(
        &mut self,
        view: &WasmFieldView,
        quantity: Option<String>,
        axis: Option<String>,
        z_slice: Option<usize>,
        scale_db: Option<f32>,
    ) -> Result<Promise, JsValue> {
        let mut cfg = SliceCameraConfig::default();
        if let Some(q) = quantity {
            cfg.quantity = parse_quantity(&q)?;
        }
        if let Some(a) = axis {
            cfg.axis = parse_axis(&a)?;
        }
        if let Some(z) = z_slice {
            cfg.z_slice = z;
        }
        if let Some(s) = scale_db {
            cfg.scale_db = s;
        }
        let rb = self.inner.begin_render_slice(&view.inner, &cfg);
        Ok(future_to_promise(async move {
            let img = rb.await.map_err(js_err)?;
            let bytes = img.into_raw_vec_and_offset().0;
            Ok(JsValue::from(Uint8ClampedArray::from(bytes.as_slice())))
        }))
    }
}
