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
    cpml::PmlConfig, field_component::{FieldComponent, HasFieldComponents}, grid::FieldView, lumped::{LumpedElement, PecSheet}, probes::ProbeSpec, runner::{CurrentSource, GpuCurrentSource, Setup}, simulation::{DecayStepOutcome, DecayStopConfig, DecayStopResult, DecayStopTracker, Simulation}, streamer::{FieldStreamer, OverflowPolicy, StreamChannelSpec, StreamFrame},
};
use gpu_common::{GpuContext, GpuStream, primitives::{AsNdArrayShape, Axis3D}};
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
        "edge_ix" | "edge_current_x" | "jx" => Ok(FieldComponent::EdgeCurrent(Axis3D::X)),
        "edge_iy" | "edge_current_y" | "jy" => Ok(FieldComponent::EdgeCurrent(Axis3D::Y)),
        "edge_iz" | "edge_current_z" | "jz" => Ok(FieldComponent::EdgeCurrent(Axis3D::Z)),
        other => Err(js_err(format!(
            "Invalid field '{other}'; expected one of 'vx', 'vy', 'vz', 'ix', 'iy', 'iz', 'edge_ix', 'edge_iy', 'edge_iz'"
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

/// Shared WebGPU context for browser simulations, explicit streams, and zero-copy `<canvas>`
/// renderers.
#[wasm_bindgen(js_name = GpuContext)]
#[derive(Clone)]
pub struct WasmGpuContext {
    inner: GpuContext,
}

#[wasm_bindgen(js_class = GpuContext)]
impl WasmGpuContext {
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

    /// Opens a new explicit ordered [`GpuStream`] bound to this context.
    pub fn stream(&self, label: Option<String>) -> WasmGpuStream {
        WasmGpuStream {
            inner: Some(self.inner.stream(label.as_deref())),
        }
    }
}

/// Explicit ordered WebGPU command stream (CUDA stream equivalent).
#[wasm_bindgen(js_name = GpuStream)]
pub struct WasmGpuStream {
    inner: Option<GpuStream>,
}

impl WasmGpuStream {
    fn stream_mut(&mut self) -> Result<&mut GpuStream, JsValue> {
        self.inner
            .as_mut()
            .ok_or_else(|| js_err("GpuStream has already been submitted"))
    }
}

#[wasm_bindgen(js_class = GpuStream)]
impl WasmGpuStream {
    #[wasm_bindgen(getter, js_name = isSubmitted)]
    pub fn is_submitted(&self) -> bool {
        self.inner.is_none()
    }

    /// Records a GPU completion event at the current point in this stream, returning a `Promise<void>`.
    #[wasm_bindgen(js_name = recordEvent)]
    pub fn record_event(&mut self) -> Result<Promise, JsValue> {
        let ev = self.stream_mut()?.record_event();
        Ok(future_to_promise(async move {
            ev.await.map_err(js_err)?;
            Ok(JsValue::UNDEFINED)
        }))
    }

    /// Submits all encoded commands on this stream to the GPU queue.
    pub fn submit(&mut self) -> Result<(), JsValue> {
        let stream = self
            .inner
            .take()
            .ok_or_else(|| js_err("GpuStream has already been submitted"))?;
        stream.submit();
        Ok(())
    }

    /// Submits all encoded commands and returns a `Promise<void>` resolving when the GPU finishes.
    #[wasm_bindgen(js_name = submitWithEvent)]
    pub fn submit_with_event(&mut self) -> Result<Promise, JsValue> {
        let stream = self
            .inner
            .take()
            .ok_or_else(|| js_err("GpuStream has already been submitted"))?;
        let ev = stream.submit_with_event();
        Ok(future_to_promise(async move {
            ev.await.map_err(js_err)?;
            Ok(JsValue::UNDEFINED)
        }))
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
        let [nz, ny, nx] = self.inner.get_field_shape(comp).into_ndarray_shape();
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
        ctx: &WasmGpuContext,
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
        let shape = self.inner.setup().grid.get_field_shape(comp).into_ndarray_shape();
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

    /// Opens a new explicit ordered [`GpuStream`] bound to this simulation's shared [`GpuContext`].
    pub fn stream(&mut self, label: Option<String>) -> WasmGpuStream {
        WasmGpuStream {
            inner: Some(self.inner.stream(label.as_deref())),
        }
    }

    /// Encodes a single Yee FDTD step onto an explicit [`GpuStream`].
    #[wasm_bindgen(js_name = encodeStepOnce)]
    pub fn encode_step_once(&mut self, stream: &mut WasmGpuStream) -> Result<(), JsValue> {
        let s = stream.stream_mut()?;
        self.inner.encode_step_once(s);
        Ok(())
    }

    /// Encodes `steps` Yee FDTD steps (optionally recording probes every `recordStride` steps)
    /// onto an explicit [`GpuStream`].
    #[wasm_bindgen(js_name = encodeSteps)]
    pub fn encode_steps(
        &mut self,
        stream: &mut WasmGpuStream,
        steps: usize,
        record_stride: Option<usize>,
    ) -> Result<(), JsValue> {
        let s = stream.stream_mut()?;
        self.inner.encode_steps(s, steps, record_stride);
        Ok(())
    }

    /// Encodes a stream-ordered source amplitude update onto an explicit [`GpuStream`].
    #[wasm_bindgen(js_name = encodeSetSourceValue)]
    pub fn encode_set_source_value(
        &mut self,
        stream: &mut WasmGpuStream,
        source_index: usize,
        value: f32,
    ) -> Result<(), JsValue> {
        let s = stream.stream_mut()?;
        self.inner
            .encode_set_source_value(s, source_index, value)
            .map_err(js_err)
    }

    /// Encodes one probe reduction sample onto an explicit [`GpuStream`].
    #[wasm_bindgen(js_name = encodeRecordProbes)]
    pub fn encode_record_probes(
        &mut self,
        stream: &mut WasmGpuStream,
    ) -> Result<Option<usize>, JsValue> {
        let s = stream.stream_mut()?;
        Ok(self.inner.encode_record_probes(s))
    }

    /// Encodes a probe readback onto an explicit [`GpuStream`], returning `Promise<ProbeData>`.
    #[wasm_bindgen(js_name = encodeReadProbes)]
    pub fn encode_read_probes(&mut self, stream: &mut WasmGpuStream) -> Result<Promise, JsValue> {
        let num_probes = self.inner.probes().len();
        let s = stream.stream_mut()?;
        let pending = self.inner.encode_read_probes(s);
        Ok(future_to_promise(async move {
            let Some(rb) = pending else {
                return Ok(JsValue::from(WasmProbeData {
                    num_samples: 0,
                    num_probes,
                    values: Vec::new(),
                }));
            };
            let arr = rb.await.map_err(js_err)?;
            let (num_samples, num_probes) = arr.dim();
            let values = arr.into_raw_vec_and_offset().0;
            Ok(JsValue::from(WasmProbeData {
                num_samples,
                num_probes,
                values,
            }))
        }))
    }

    /// Encodes a 2D slice extraction + readback onto an explicit [`GpuStream`].
    #[wasm_bindgen(js_name = encodeReadSlice)]
    pub fn encode_read_slice(
        &mut self,
        stream: &mut WasmGpuStream,
        field: &str,
        axis: &str,
        index: usize,
        stride0: Option<usize>,
        stride1: Option<usize>,
    ) -> Result<Promise, JsValue> {
        let comp = parse_field_component(field)?;
        let ax = parse_axis(axis)?;
        let s = stream.stream_mut()?;
        let pending = self
            .inner
            .encode_read_slice(s, comp, ax, index, [stride0.unwrap_or(1), stride1.unwrap_or(1)])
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

    /// Encodes a full 3D field readback onto an explicit [`GpuStream`].
    #[wasm_bindgen(js_name = encodeReadField)]
    pub fn encode_read_field(
        &mut self,
        stream: &mut WasmGpuStream,
        field: &str,
    ) -> Result<Promise, JsValue> {
        let comp = parse_field_component(field)?;
        let step = self.inner.current_step();
        let shape = self.inner.setup().grid.get_field_shape(comp);
        let shape = shape.map(|v| v as u32).into_ndarray_shape();
        let shape: Vec<u32> = shape.to_vec();
        let s = stream.stream_mut()?;
        let pending = self.inner.encode_read_field(s, comp)?;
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
}

/// Camera and rendering configuration for 3D ray-marched volume renders.
#[wasm_bindgen(js_name = VolumeCamera)]
#[derive(Clone)]
pub struct WasmVolumeCamera {
    inner: VolumeCameraConfig,
}

#[wasm_bindgen(js_class = VolumeCamera)]
impl WasmVolumeCamera {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: VolumeCameraConfig::default(),
        }
    }

    #[wasm_bindgen(setter)]
    pub fn set_quantity(&mut self, value: &str) -> Result<(), JsValue> {
        self.inner.quantity = parse_quantity(value)?;
        Ok(())
    }

    #[wasm_bindgen(setter)]
    pub fn set_axis(&mut self, value: &str) -> Result<(), JsValue> {
        self.inner.axis = parse_axis(value)?;
        Ok(())
    }

    #[wasm_bindgen(getter, js_name = scaleDb)]
    pub fn scale_db(&self) -> f32 {
        self.inner.scale_db
    }

    #[wasm_bindgen(setter, js_name = scaleDb)]
    pub fn set_scale_db(&mut self, value: f32) {
        self.inner.scale_db = value;
    }

    #[wasm_bindgen(getter)]
    pub fn density(&self) -> f32 {
        self.inner.density
    }

    #[wasm_bindgen(setter)]
    pub fn set_density(&mut self, value: f32) {
        self.inner.density = value;
    }

    #[wasm_bindgen(getter)]
    pub fn yaw(&self) -> f32 {
        self.inner.yaw
    }

    #[wasm_bindgen(setter)]
    pub fn set_yaw(&mut self, value: f32) {
        self.inner.yaw = value;
    }

    #[wasm_bindgen(getter)]
    pub fn pitch(&self) -> f32 {
        self.inner.pitch
    }

    #[wasm_bindgen(setter)]
    pub fn set_pitch(&mut self, value: f32) {
        self.inner.pitch = value;
    }

    #[wasm_bindgen(getter)]
    pub fn distance(&self) -> Option<f32> {
        self.inner.distance
    }

    #[wasm_bindgen(setter)]
    pub fn set_distance(&mut self, value: Option<f32>) {
        self.inner.distance = value;
    }

    #[wasm_bindgen(getter, js_name = fovDeg)]
    pub fn fov_deg(&self) -> f32 {
        self.inner.fov_deg
    }

    #[wasm_bindgen(setter, js_name = fovDeg)]
    pub fn set_fov_deg(&mut self, value: f32) {
        self.inner.fov_deg = value;
    }

    #[wasm_bindgen(getter, js_name = showBounds)]
    pub fn show_bounds(&self) -> bool {
        self.inner.show_bounds
    }

    #[wasm_bindgen(setter, js_name = showBounds)]
    pub fn set_show_bounds(&mut self, value: bool) {
        self.inner.show_bounds = value;
    }

    #[wasm_bindgen(js_name = setClipBounds)]
    pub fn set_clip_bounds(
        &mut self,
        min_x: f32,
        min_y: f32,
        min_z: f32,
        max_x: f32,
        max_y: f32,
        max_z: f32,
    ) {
        self.inner.clip_min = [min_x, min_y, min_z];
        self.inner.clip_max = [max_x, max_y, max_z];
    }

    #[wasm_bindgen(js_name = lookAt)]
    pub fn look_at(
        &mut self,
        pos_x: f32,
        pos_y: f32,
        pos_z: f32,
        tgt_x: f32,
        tgt_y: f32,
        tgt_z: f32,
    ) {
        let dx = pos_x - tgt_x;
        let dy = pos_y - tgt_y;
        let dz = pos_z - tgt_z;
        let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.1);
        self.inner.target = Some([tgt_x, tgt_y, tgt_z]);
        self.inner.distance = Some(dist);
        self.inner.pitch = (dy / dist).clamp(-1.0, 1.0).asin().clamp(-1.55, 1.55);
        self.inner.yaw = dx.atan2(dz);
    }
}

impl Default for WasmVolumeCamera {
    fn default() -> Self {
        Self::new()
    }
}

/// Camera and rendering configuration for 2D Z-slice renders.
#[wasm_bindgen(js_name = SliceCamera)]
#[derive(Clone)]
pub struct WasmSliceCamera {
    inner: SliceCameraConfig,
}

#[wasm_bindgen(js_class = SliceCamera)]
impl WasmSliceCamera {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: SliceCameraConfig::default(),
        }
    }

    #[wasm_bindgen(setter)]
    pub fn set_quantity(&mut self, value: &str) -> Result<(), JsValue> {
        self.inner.quantity = parse_quantity(value)?;
        Ok(())
    }

    #[wasm_bindgen(setter)]
    pub fn set_axis(&mut self, value: &str) -> Result<(), JsValue> {
        self.inner.axis = parse_axis(value)?;
        Ok(())
    }

    #[wasm_bindgen(getter, js_name = zSlice)]
    pub fn z_slice(&self) -> usize {
        self.inner.z_slice
    }

    #[wasm_bindgen(setter, js_name = zSlice)]
    pub fn set_z_slice(&mut self, value: usize) {
        self.inner.z_slice = value;
    }

    #[wasm_bindgen(getter, js_name = scaleDb)]
    pub fn scale_db(&self) -> f32 {
        self.inner.scale_db
    }

    #[wasm_bindgen(setter, js_name = scaleDb)]
    pub fn set_scale_db(&mut self, value: f32) {
        self.inner.scale_db = value;
    }

    #[wasm_bindgen(getter)]
    pub fn zoom(&self) -> Option<f32> {
        self.inner.zoom
    }

    #[wasm_bindgen(setter)]
    pub fn set_zoom(&mut self, value: Option<f32>) {
        self.inner.zoom = value;
    }
}

impl Default for WasmSliceCamera {
    fn default() -> Self {
        Self::new()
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
        ctx: &WasmGpuContext,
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
    pub fn render_volume(
        &mut self,
        view: &WasmFieldView,
        camera: Option<WasmVolumeCamera>,
    ) -> Result<(), JsValue> {
        let cfg = camera.map(|c| c.inner).unwrap_or_default();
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
        camera: Option<WasmSliceCamera>,
    ) -> Result<(), JsValue> {
        let cfg = camera.map(|c| c.inner).unwrap_or_default();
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
    pub fn new(ctx: &WasmGpuContext, width: u32, height: u32) -> Result<Self, JsValue> {
        let inner = OffscreenRenderer::new(ctx.inner.clone(), width, height)
            .map_err(js_err)?;
        Ok(Self { inner })
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), JsValue> {
        self.inner.resize(width, height).map_err(js_err)
    }

    #[wasm_bindgen(js_name = renderVolumeRgba)]
    pub fn render_volume_rgba(
        &mut self,
        view: &WasmFieldView,
        camera: Option<WasmVolumeCamera>,
    ) -> Promise {
        let cfg = camera.map(|c| c.inner).unwrap_or_default();
        let rb = self.inner.begin_render_volume(&view.inner, &cfg);
        future_to_promise(async move {
            let img = rb.await.map_err(js_err)?;
            let bytes = img.into_raw_vec_and_offset().0;
            Ok(JsValue::from(Uint8ClampedArray::from(bytes.as_slice())))
        })
    }

    #[wasm_bindgen(js_name = renderSliceRgba)]
    pub fn render_slice_rgba(
        &mut self,
        view: &WasmFieldView,
        camera: Option<WasmSliceCamera>,
    ) -> Promise {
        let cfg = camera.map(|c| c.inner).unwrap_or_default();
        let rb = self.inner.begin_render_slice(&view.inner, &cfg);
        future_to_promise(async move {
            let img = rb.await.map_err(js_err)?;
            let bytes = img.into_raw_vec_and_offset().0;
            Ok(JsValue::from(Uint8ClampedArray::from(bytes.as_slice())))
        })
    }

    #[wasm_bindgen(js_name = encodeRenderVolumeRgba)]
    pub fn encode_render_volume_rgba(
        &mut self,
        stream: &mut WasmGpuStream,
        view: &WasmFieldView,
        camera: Option<WasmVolumeCamera>,
    ) -> Result<Promise, JsValue> {
        let cfg = camera.map(|c| c.inner).unwrap_or_default();
        let s = stream.stream_mut()?;
        let rb = self.inner.encode_render_volume(s, &view.inner, &cfg);
        Ok(future_to_promise(async move {
            let img = rb.await.map_err(js_err)?;
            let bytes = img.into_raw_vec_and_offset().0;
            Ok(JsValue::from(Uint8ClampedArray::from(bytes.as_slice())))
        }))
    }

    #[wasm_bindgen(js_name = encodeRenderSliceRgba)]
    pub fn encode_render_slice_rgba(
        &mut self,
        stream: &mut WasmGpuStream,
        view: &WasmFieldView,
        camera: Option<WasmSliceCamera>,
    ) -> Result<Promise, JsValue> {
        let cfg = camera.map(|c| c.inner).unwrap_or_default();
        let s = stream.stream_mut()?;
        let rb = self.inner.encode_render_slice(s, &view.inner, &cfg);
        Ok(future_to_promise(async move {
            let img = rb.await.map_err(js_err)?;
            let bytes = img.into_raw_vec_and_offset().0;
            Ok(JsValue::from(Uint8ClampedArray::from(bytes.as_slice())))
        }))
    }
}

/// Completed multi-channel snapshot delivered by [`FieldStreamer`].
#[wasm_bindgen(js_name = StreamFrame)]
pub struct WasmStreamFrame {
    inner: StreamFrame,
}

#[wasm_bindgen(js_class = StreamFrame)]
impl WasmStreamFrame {
    #[wasm_bindgen(getter)]
    pub fn step(&self) -> usize {
        self.inner.step
    }

    #[wasm_bindgen(getter, js_name = droppedBefore)]
    pub fn dropped_before(&self) -> u64 {
        self.inner.dropped_before
    }

    #[wasm_bindgen(js_name = channelNames)]
    pub fn channel_names(&self) -> Array {
        let arr = Array::new();
        for (name, _) in &self.inner.fields {
            arr.push(&JsValue::from_str(name));
        }
        arr
    }

    pub fn field(&self, name: &str) -> Option<WasmFieldData> {
        self.inner.fields.iter().find(|(n, _)| n == name).map(|(_, a)| {
            let shape: Vec<u32> = a.shape().iter().map(|&d| d as u32).collect();
            let values = a.as_standard_layout().iter().copied().collect();
            WasmFieldData {
                step: self.inner.step,
                shape,
                values,
            }
        })
    }
}

/// Pipelined multi-channel GPU-to-CPU field streamer for browser/WASM consumers.
#[wasm_bindgen(js_name = FieldStreamer)]
pub struct WasmFieldStreamer {
    inner: FieldStreamer,
}

#[wasm_bindgen(js_class = FieldStreamer)]
impl WasmFieldStreamer {
    #[wasm_bindgen(constructor)]
    pub fn new(
        ctx: &WasmGpuContext,
        max_in_flight: Option<usize>,
        overflow: Option<String>,
    ) -> Result<Self, JsValue> {
        let cap = max_in_flight.unwrap_or(8);
        if cap == 0 {
            return Err(js_err("maxInFlight must be >= 1"));
        }
        let policy = match overflow.as_deref().unwrap_or("drop_oldest") {
            "drop_oldest" => OverflowPolicy::DropOldest,
            "drop_newest" => OverflowPolicy::DropNewest,
            "block" => OverflowPolicy::Block,
            other => {
                return Err(js_err(format!(
                    "Unknown overflow policy '{other}'; expected 'drop_oldest', 'drop_newest', or 'block'"
                )));
            }
        };
        Ok(Self {
            inner: FieldStreamer::new(ctx.inner.clone(), cap, policy),
        })
    }

    #[wasm_bindgen(js_name = addSlice)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_slice(
        &mut self,
        view: &WasmFieldView,
        name: &str,
        field: &str,
        axis: &str,
        index: usize,
        stride0: Option<usize>,
        stride1: Option<usize>,
    ) -> Result<usize, JsValue> {
        let comp = parse_field_component(field)?;
        let ax = parse_axis(axis)?;
        let shape = view.inner.get_field_shape(comp).into_ndarray_shape();
        let spec = StreamChannelSpec::slice(
            name,
            comp,
            ax,
            index,
            [stride0.unwrap_or(1), stride1.unwrap_or(1)],
            shape,
        )
        .map_err(js_err)?;
        self.inner.add_channel(&view.inner, spec).map_err(js_err)
    }

    #[wasm_bindgen(js_name = addField)]
    pub fn add_field(
        &mut self,
        view: &WasmFieldView,
        name: &str,
        field: &str,
    ) -> Result<usize, JsValue> {
        let comp = parse_field_component(field)?;
        let shape = view.inner.get_field_shape(comp).into_ndarray_shape();
        let spec = StreamChannelSpec::full_field(name, comp, shape).map_err(js_err)?;
        self.inner.add_channel(&view.inner, spec).map_err(js_err)
    }

    #[wasm_bindgen(js_name = clearChannels)]
    pub fn clear_channels(&mut self) {
        self.inner.clear_channels();
    }

    pub fn capture(&mut self, view: &WasmFieldView, step: usize) -> Result<bool, JsValue> {
        self.inner.capture(&view.inner, step).map_err(js_err)
    }

    #[wasm_bindgen(js_name = encodeCapture)]
    pub fn encode_capture(
        &mut self,
        stream: &mut WasmGpuStream,
        view: &WasmFieldView,
        step: usize,
    ) -> Result<Option<Promise>, JsValue> {
        let s = stream.stream_mut()?;
        let pending = self
            .inner
            .encode_capture(s, &view.inner, step)
            .map_err(js_err)?;
        Ok(pending.map(|rb| {
            future_to_promise(async move {
                let frame = rb.await.map_err(js_err)?;
                Ok(JsValue::from(WasmStreamFrame { inner: frame }))
            })
        }))
    }

    pub fn poll(&mut self) -> usize {
        self.inner.poll()
    }

    #[wasm_bindgen(js_name = tryNext)]
    pub fn try_next(&mut self) -> Option<WasmStreamFrame> {
        self.inner
            .try_next()
            .map(|inner| WasmStreamFrame { inner })
    }

    pub fn finish(&mut self) {
        self.inner.finish();
    }

    #[wasm_bindgen(js_name = resetStream)]
    pub fn reset_stream(&mut self) {
        self.inner.reset_stream();
    }

    #[wasm_bindgen(getter, js_name = inFlight)]
    pub fn in_flight(&self) -> usize {
        self.inner.in_flight_count()
    }

    #[wasm_bindgen(getter, js_name = readyCount)]
    pub fn ready_count(&self) -> usize {
        self.inner.ready_count()
    }

    #[wasm_bindgen(getter, js_name = capturedFrames)]
    pub fn captured_frames(&self) -> u64 {
        self.inner.captured_frames()
    }

    #[wasm_bindgen(getter, js_name = droppedFrames)]
    pub fn dropped_frames(&self) -> u64 {
        self.inner.dropped_frames()
    }

    #[wasm_bindgen(getter, js_name = isFinished)]
    pub fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }
}
