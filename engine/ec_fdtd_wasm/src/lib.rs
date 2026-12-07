//! WebAssembly / WebGPU TypeScript & JavaScript bindings for `ec_fdtd_3d` and `visualiser_ui`.
//!
//! Built around the persistent, cloneable `(FieldData, GpuStream)` async command-stream model:
//! - Pure-CPU [`Setup`] holds geometry, spacing, CPML, materials, PEC sheets, and lumped elements
//!   and bakes onto a [`GpuStream`] via `setup.bakeSimulation(stream)`.
//! - All readbacks (`sampleProbe`, `sampleVectorProbe`, `readData`, `readSlice`,
//!   `RenderTarget.readToCpu`, `sync`) return `Promise`s backed by standalone `'static` [`gpu_common::GpuReadback`]
//!   / [`gpu_common::GpuEvent`] handles via `wasm_bindgen_futures::future_to_promise` (auto-flushing
//!   if still encoded so deadlocks cannot occur, and immediately releasing `&mut Simulation`).
//! - `sampleProbe` / `sampleVectorProbe` return an already-resolved `Promise<undefined>` with zero
//!   async task allocation when the probe's GPU batch buffer did not fill (`ProbeTicket::Empty`).
//! - Zero-copy `<canvas>` rendering ([`CanvasRenderer`]) renders [`FieldRenderer`] (3D volume
//!   ray-marching or 2D Z-slices) directly from `(FieldData, GpuStream)` into a browser WebGPU
//!   swapchain texture.

use std::{cell::RefCell, rc::Rc};

use cgmath::Vector3;
use ec_fdtd_3d::{
    DEFAULT_PROBE_BATCH_SIZE, FarFieldResult, FieldComponent, FieldData, FieldRenderShader,
    FieldStreamer, FieldTarget, FieldVector, LumpedElement, MicrostripPortSpec, NtffProbeHandle,
    NtffProbeSpec, NtffSurfaceData, OverflowPolicy, PecSheet, PortProbe, ProbeHandle,
    ProbeReduction, ProbeSample, ProbeSpec, ProbeTicket, ReadSpec, RenderTarget, Setup, Simulation,
    SourceHandle, SourceSpec, StreamChannelSpec, StreamFrame, TextureSpec, VectorProbeHandle,
    VectorProbeSpec, WriteSpec, cpml::PmlConfig,
};
use gpu_common::{
    GpuContext, GpuStream,
    primitives::{AsNdArrayShape, Axis3D},
};
use js_sys::{Array, Float32Array, Float64Array, Promise, Uint8ClampedArray, Uint32Array};
use ndarray::{Array1, Array3, s};
use visualiser_ui::{
    camera::Camera3D,
    ec_fdtd_3d_viewer::Quantity,
    layers::{Lobe3DLayer, OverlayLayer, Slice3DLayer, VolumeLayer},
    lobe_viewer::RadiationPattern3DData,
    overlays::{OverlayVisibility, SceneOverlay},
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

fn parse_field_vector(field: &str) -> Result<FieldVector, JsValue> {
    match field.trim().to_ascii_lowercase().as_str() {
        "v" | "voltage" => Ok(FieldVector::Voltage),
        "i" | "current" => Ok(FieldVector::Current),
        "edge" | "edge_current" | "i_edge" => Ok(FieldVector::EdgeCurrent),
        other => Err(js_err(format!(
            "Invalid field vector '{other}'; expected 'v'/'voltage', 'i'/'current', or 'edge_current'"
        ))),
    }
}

fn parse_field_target(field: &str) -> Result<FieldTarget, JsValue> {
    match field.trim().to_ascii_lowercase().as_str() {
        "vx" => Ok(FieldTarget::Voltage(Axis3D::X)),
        "vy" => Ok(FieldTarget::Voltage(Axis3D::Y)),
        "vz" => Ok(FieldTarget::Voltage(Axis3D::Z)),
        "ix" => Ok(FieldTarget::Current(Axis3D::X)),
        "iy" => Ok(FieldTarget::Current(Axis3D::Y)),
        "iz" => Ok(FieldTarget::Current(Axis3D::Z)),
        "rx" => Ok(FieldTarget::Resistance(Axis3D::X)),
        "ry" => Ok(FieldTarget::Resistance(Axis3D::Y)),
        "rz" => Ok(FieldTarget::Resistance(Axis3D::Z)),
        "cx" => Ok(FieldTarget::Capacitance(Axis3D::X)),
        "cy" => Ok(FieldTarget::Capacitance(Axis3D::Y)),
        "cz" => Ok(FieldTarget::Capacitance(Axis3D::Z)),
        "lx" => Ok(FieldTarget::Inductance(Axis3D::X)),
        "ly" => Ok(FieldTarget::Inductance(Axis3D::Y)),
        "lz" => Ok(FieldTarget::Inductance(Axis3D::Z)),
        "alpha_x" | "alphax" => Ok(FieldTarget::Alpha(Axis3D::X)),
        "alpha_y" | "alphay" => Ok(FieldTarget::Alpha(Axis3D::Y)),
        "alpha_z" | "alphaz" => Ok(FieldTarget::Alpha(Axis3D::Z)),
        "beta_x" | "betax" => Ok(FieldTarget::Beta(Axis3D::X)),
        "beta_y" | "betay" => Ok(FieldTarget::Beta(Axis3D::Y)),
        "beta_z" | "betaz" => Ok(FieldTarget::Beta(Axis3D::Z)),
        "phi_x" | "phix" => Ok(FieldTarget::Phi(Axis3D::X)),
        "phi_y" | "phiy" => Ok(FieldTarget::Phi(Axis3D::Y)),
        "phi_z" | "phiz" => Ok(FieldTarget::Phi(Axis3D::Z)),
        "epsilon_r" | "eps_r" => Ok(FieldTarget::EpsilonR),
        "sigma_k" | "sigma" => Ok(FieldTarget::SigmaK),
        "mu_r" => Ok(FieldTarget::MuR),
        other => Err(js_err(format!(
            "Invalid field target '{other}'; expected Vx..Iz, Rx..Lz, alpha_x..phi_z, epsilon_r, sigma_k, or mu_r"
        ))),
    }
}

fn parse_reduction(s: &str) -> Result<ProbeReduction, JsValue> {
    match s.trim().to_ascii_lowercase().as_str() {
        "sum" => Ok(ProbeReduction::Sum),
        "mean" | "avg" => Ok(ProbeReduction::Mean),
        "max_abs" | "maxabs" => Ok(ProbeReduction::MaxAbs),
        "sum_squares" | "sumsquares" | "energy" => Ok(ProbeReduction::SumSquares),
        other => Err(js_err(format!(
            "Invalid reduction '{other}'; expected 'sum', 'mean', 'max_abs', or 'sum_squares'"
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

fn scalar_ticket_to_promise(ticket: ProbeTicket<f32>) -> Promise {
    if ticket.is_empty() {
        return Promise::resolve(&JsValue::UNDEFINED);
    }
    future_to_promise(async move {
        match ticket.await.map_err(js_err)? {
            Some(samples) => Ok(JsValue::from(WasmProbeBatch::from_samples(&samples))),
            None => Ok(JsValue::UNDEFINED),
        }
    })
}

fn vector_ticket_to_promise(ticket: ProbeTicket<Vector3<f32>>) -> Promise {
    if ticket.is_empty() {
        return Promise::resolve(&JsValue::UNDEFINED);
    }
    future_to_promise(async move {
        match ticket.await.map_err(js_err)? {
            Some(samples) => Ok(JsValue::from(WasmVectorProbeBatch::from_samples(&samples))),
            None => Ok(JsValue::UNDEFINED),
        }
    })
}

// ============================================================================
// GpuContext, GpuStream, FieldData, FieldSnapshot
// ============================================================================

/// Shared WebGPU context for browser simulations, persistent streams, and zero-copy `<canvas>`
/// renderers.
#[wasm_bindgen(js_name = GpuContext)]
#[derive(Clone)]
pub struct WasmGpuContext {
    inner: GpuContext,
}

impl WasmGpuContext {
    /// Rust-callable async constructor used by `#[wasm_bindgen_test]` integration tests
    /// (JS callers use the `Promise`-returning `GpuContext.create()`).
    #[doc(hidden)]
    pub async fn create_async(strict_webgpu_limits: Option<bool>) -> Result<Self, JsValue> {
        let strict = strict_webgpu_limits.unwrap_or(false);
        let limits = if strict {
            Some(wgpu::Limits::default())
        } else {
            None
        };
        let inner = GpuContext::new(limits, Some("ec_fdtd_wasm_device"))
            .await
            .map_err(js_err)?;
        Ok(Self { inner })
    }
}

#[wasm_bindgen(js_class = GpuContext)]
impl WasmGpuContext {
    /// Asynchronously requests a browser WebGPU adapter and device.
    #[wasm_bindgen(js_name = create)]
    pub fn create(strict_webgpu_limits: Option<bool>) -> Promise {
        future_to_promise(async move {
            let ctx = Self::create_async(strict_webgpu_limits).await?;
            Ok(JsValue::from(ctx))
        })
    }

    #[wasm_bindgen(getter, js_name = maxStorageBuffersPerShaderStage)]
    pub fn max_storage_buffers_per_shader_stage(&self) -> u32 {
        self.inner
            .device
            .limits()
            .max_storage_buffers_per_shader_stage
    }

    /// Creates a new persistent, cheaply cloneable [`GpuStream`] bound to this context.
    pub fn stream(&self, label: Option<String>) -> WasmGpuStream {
        WasmGpuStream {
            inner: self.inner.stream(label.as_deref()),
        }
    }
}

/// Persistent, cheaply cloneable ordered WebGPU command stream (CUDA stream equivalent).
#[wasm_bindgen(js_name = GpuStream)]
#[derive(Clone)]
pub struct WasmGpuStream {
    inner: GpuStream,
}

#[wasm_bindgen(js_class = GpuStream)]
impl WasmGpuStream {
    /// Returns a cheap handle clone referencing the exact same underlying command stream.
    #[wasm_bindgen(js_name = cloneStream)]
    pub fn clone_stream(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }

    /// Submits all currently encoded commands to the GPU queue while keeping the stream active.
    pub fn flush(&self) {
        self.inner.flush();
    }

    /// Submits all encoded commands and returns a `Promise<void>` resolving when the GPU finishes.
    #[wasm_bindgen(js_name = flushWithEvent)]
    pub fn flush_with_event(&self) -> Promise {
        let ev = self.inner.flush_with_event();
        future_to_promise(async move {
            ev.await.map_err(js_err)?;
            Ok(JsValue::UNDEFINED)
        })
    }

    /// Alias for `flushWithEvent()`, returning a `Promise<void>` resolving when GPU work completes.
    #[wasm_bindgen(js_name = recordEvent)]
    pub fn record_event(&self) -> Promise {
        self.flush_with_event()
    }

    #[wasm_bindgen(js_name = setAutoFlushThreshold)]
    pub fn set_auto_flush_threshold(&self, ops: Option<usize>) {
        self.inner.set_auto_flush_threshold(ops);
    }

    #[wasm_bindgen(getter, js_name = autoFlushThreshold)]
    pub fn auto_flush_threshold(&self) -> Option<usize> {
        self.inner.auto_flush_threshold()
    }
}

/// Cheap, cloneable zero-copy handle to a baked simulation's live GPU buffers and grid metadata.
///
/// Pass `(sim.fieldData(), sim.stream())` to [`CanvasRenderer`], `fieldData.render(...)`,
/// or [`FieldStreamer`] without borrowing [`Simulation`].
#[wasm_bindgen(js_name = FieldData)]
#[derive(Clone)]
pub struct WasmFieldData {
    inner: FieldData,
}

#[wasm_bindgen(js_class = FieldData)]
impl WasmFieldData {
    #[wasm_bindgen(getter)]
    pub fn size(&self) -> Uint32Array {
        let s = self.inner.grid_size;
        Uint32Array::from([s.x as u32, s.y as u32, s.z as u32].as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn dt(&self) -> f64 {
        self.inner.dt
    }

    #[wasm_bindgen(getter, js_name = currentStep)]
    pub fn current_step(&self) -> usize {
        self.inner.current_step()
    }

    #[wasm_bindgen(getter, js_name = currentTime)]
    pub fn current_time(&self) -> f64 {
        self.inner.current_time()
    }

    #[wasm_bindgen(getter, js_name = pmlEnabled)]
    pub fn pml_enabled(&self) -> bool {
        self.inner.pml.is_enabled()
    }

    #[wasm_bindgen(js_name = fieldShape)]
    pub fn field_shape(&self, field: &str) -> Result<Uint32Array, JsValue> {
        let target = parse_field_target(field)?;
        let [nz, ny, nx] = self.inner.target_shape(target).into_ndarray_shape();
        Ok(Uint32Array::from([nz as u32, ny as u32, nx as u32].as_slice()))
    }

    pub fn render(
        &self,
        stream: &WasmGpuStream,
        renderer: &mut WasmFieldRenderer,
        target: &WasmRenderTarget,
    ) -> Result<(), JsValue> {
        self.inner
            .render(&stream.inner, &mut renderer.inner, &target.inner)
            .map_err(js_err)
    }
}

/// Completed GPU field / slice / subvolume readback returned by `Simulation.readData` / `readSlice`.
#[wasm_bindgen(js_name = FieldSnapshot)]
pub struct WasmFieldSnapshot {
    step: usize,
    shape: Vec<u32>,
    values: Vec<f32>,
}

#[wasm_bindgen(js_class = FieldSnapshot)]
impl WasmFieldSnapshot {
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

// ============================================================================
// Pure-CPU Setup -> bakeSimulation(stream)
// ============================================================================

/// Pure-CPU geometry, grid spacing, CPML, material, PEC sheet, and lumped-element specification.
///
/// Holds no GPU resources and can be constructed, edited, and copied without a GPU. Call
/// `setup.bakeSimulation(stream)` to allocate GPU buffers and obtain a live [`Simulation`].
#[wasm_bindgen(js_name = Setup)]
#[derive(Clone)]
pub struct WasmSetup {
    inner: Setup,
}

#[wasm_bindgen(js_class = Setup)]
impl WasmSetup {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: Option<f32>,
        dy: Option<f32>,
        dz: Option<f32>,
        pml_thickness: Option<usize>,
    ) -> Result<Self, JsValue> {
        let spacing = Vector3::new(dx.unwrap_or(1.0), dy.unwrap_or(1.0), dz.unwrap_or(1.0));
        let mut inner = Setup::uniform(Vector3::new(nx, ny, nz), spacing).map_err(js_err)?;
        inner.pml = match pml_thickness.unwrap_or(0) {
            0 => PmlConfig::disabled(),
            n => PmlConfig::uniform(n),
        };
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn size(&self) -> Uint32Array {
        let s = self.inner.size;
        Uint32Array::from([s.x as u32, s.y as u32, s.z as u32].as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn dt(&self) -> f64 {
        self.inner.dt
    }

    #[wasm_bindgen(setter)]
    pub fn set_dt(&mut self, value: f64) -> Result<(), JsValue> {
        if !value.is_finite() || value <= 0.0 {
            return Err(js_err(format!("dt must be finite and positive (got {value})")));
        }
        self.inner.dt = value;
        Ok(())
    }

    #[wasm_bindgen(getter, js_name = courantNumber)]
    pub fn courant_number(&self) -> f64 {
        self.inner.courant_number
    }

    #[wasm_bindgen(setter, js_name = courantNumber)]
    pub fn set_courant_number(&mut self, value: f64) -> Result<(), JsValue> {
        self.inner.set_courant_number(value).map_err(js_err)?;
        Ok(())
    }

    #[wasm_bindgen(getter, js_name = pmlEnabled)]
    pub fn pml_enabled(&self) -> bool {
        self.inner.pml.is_enabled()
    }

    #[wasm_bindgen(js_name = setPml)]
    pub fn set_pml(&mut self, px: usize, py: usize, pz: usize) {
        let mut cfg = PmlConfig::uniform(0);
        cfg.thickness.x = ec_fdtd_3d::cpml::PmlFaceThickness::uniform(px);
        cfg.thickness.y = ec_fdtd_3d::cpml::PmlFaceThickness::uniform(py);
        cfg.thickness.z = ec_fdtd_3d::cpml::PmlFaceThickness::uniform(pz);
        self.inner.pml = cfg;
    }

    #[wasm_bindgen(js_name = setGridSpacing)]
    pub fn set_grid_spacing(&mut self, dx: &[f32], dy: &[f32], dz: &[f32]) -> Result<(), JsValue> {
        self.inner
            .set_spacing(
                Array1::from_vec(dx.to_vec()),
                Array1::from_vec(dy.to_vec()),
                Array1::from_vec(dz.to_vec()),
            )
            .map_err(js_err)
    }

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
        let gs = self.inner.size;
        if ox + sx > gs.x || oy + sy > gs.y || oz + sz > gs.z {
            return Err(js_err(format!(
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
            self.inner
                .epsilon_r
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        if let Some(val) = sigma_k {
            self.inner
                .sigma_k
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        if let Some(val) = mu_r {
            self.inner
                .mu_r
                .slice_mut(s![oz..oz + sz, oy..oy + sy, ox..ox + sx])
                .fill(val);
        }
        Ok(())
    }

    #[wasm_bindgen(js_name = setEpsilonR)]
    pub fn set_epsilon_r(&mut self, values: &[f32]) -> Result<(), JsValue> {
        let s = self.inner.size;
        self.inner.epsilon_r =
            Array3::from_shape_vec([s.z, s.y, s.x], values.to_vec()).map_err(js_err)?;
        Ok(())
    }

    #[wasm_bindgen(js_name = setSigmaK)]
    pub fn set_sigma_k(&mut self, values: &[f32]) -> Result<(), JsValue> {
        let s = self.inner.size;
        self.inner.sigma_k =
            Array3::from_shape_vec([s.z, s.y, s.x], values.to_vec()).map_err(js_err)?;
        Ok(())
    }

    #[wasm_bindgen(js_name = setMuR)]
    pub fn set_mu_r(&mut self, values: &[f32]) -> Result<(), JsValue> {
        let s = self.inner.size;
        self.inner.mu_r =
            Array3::from_shape_vec([s.z, s.y, s.x], values.to_vec()).map_err(js_err)?;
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

    #[wasm_bindgen(js_name = addLumpedPec)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_lumped_pec(
        &mut self,
        ox: u32,
        oy: u32,
        oz: u32,
        sx: u32,
        sy: u32,
        sz: u32,
        direction: &str,
    ) -> Result<usize, JsValue> {
        let elem = LumpedElement::pec(
            parse_axis(direction)?,
            Vector3::new(ox, oy, oz),
            Vector3::new(sx, sy, sz),
        );
        self.inner.add_lumped_element(elem).map_err(js_err)
    }

    pub fn copy(&self) -> Self {
        self.clone()
    }

    /// Allocates GPU buffers, bakes equivalent-circuit coefficients onto `stream`, and returns a
    /// live [`Simulation`] bound to `stream`.
    #[wasm_bindgen(js_name = bakeSimulation)]
    pub fn bake_simulation(&self, stream: &WasmGpuStream) -> Result<WasmSimulation, JsValue> {
        let inner = self
            .inner
            .bake_simulation(stream.inner.clone())
            .map_err(js_err)?;
        Ok(WasmSimulation { inner })
    }
}

// ============================================================================
// SourceHandle, ProbeHandle, VectorProbeHandle, PortProbe, Batches
// ============================================================================

#[wasm_bindgen(js_name = SourceHandle)]
#[derive(Clone, Copy)]
pub struct WasmSourceHandle {
    inner: SourceHandle,
}

#[wasm_bindgen(js_class = SourceHandle)]
impl WasmSourceHandle {
    #[wasm_bindgen(getter)]
    pub fn index(&self) -> usize {
        self.inner.index()
    }
}

/// Timestamped scalar probe batch `(times: Float64Array, values: Float32Array)`.
#[wasm_bindgen(js_name = ProbeBatch)]
pub struct WasmProbeBatch {
    times: Vec<f64>,
    values: Vec<f32>,
}

impl WasmProbeBatch {
    fn from_samples(samples: &[ProbeSample<f32>]) -> Self {
        let mut times = Vec::with_capacity(samples.len());
        let mut values = Vec::with_capacity(samples.len());
        for s in samples {
            times.push(s.time);
            values.push(s.value);
        }
        Self { times, values }
    }
}

#[wasm_bindgen(js_class = ProbeBatch)]
impl WasmProbeBatch {
    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.values.len()
    }

    #[wasm_bindgen(getter)]
    pub fn times(&self) -> Float64Array {
        Float64Array::from(self.times.as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn values(&self) -> Float32Array {
        Float32Array::from(self.values.as_slice())
    }
}

/// Timestamped 3-axis vector probe batch (`times: Float64Array`, interleaved `values: Float32Array`
/// of length `3 * length`).
#[wasm_bindgen(js_name = VectorProbeBatch)]
pub struct WasmVectorProbeBatch {
    times: Vec<f64>,
    values: Vec<f32>,
}

impl WasmVectorProbeBatch {
    fn from_samples(samples: &[ProbeSample<Vector3<f32>>]) -> Self {
        let mut times = Vec::with_capacity(samples.len());
        let mut values = Vec::with_capacity(samples.len() * 3);
        for s in samples {
            times.push(s.time);
            values.push(s.value.x);
            values.push(s.value.y);
            values.push(s.value.z);
        }
        Self { times, values }
    }
}

#[wasm_bindgen(js_class = VectorProbeBatch)]
impl WasmVectorProbeBatch {
    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.times.len()
    }

    #[wasm_bindgen(getter)]
    pub fn times(&self) -> Float64Array {
        Float64Array::from(self.times.as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn values(&self) -> Float32Array {
        Float32Array::from(self.values.as_slice())
    }
}

/// Typed, cheaply cloneable handle to a scalar GPU probe with its own CPU history and diagnostics.
#[wasm_bindgen(js_name = ProbeHandle)]
#[derive(Clone)]
pub struct WasmProbeHandle {
    inner: ProbeHandle,
}

#[wasm_bindgen(js_class = ProbeHandle)]
impl WasmProbeHandle {
    #[wasm_bindgen(getter)]
    pub fn id(&self) -> usize {
        self.inner.id()
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.inner.label().to_owned()
    }

    #[wasm_bindgen(getter, js_name = batchSize)]
    pub fn batch_size(&self) -> usize {
        self.inner.spec().batch_size
    }

    #[wasm_bindgen(getter, js_name = ringSlots)]
    pub fn ring_slots(&self) -> usize {
        self.inner.spec().ring_slots
    }

    #[wasm_bindgen(getter, js_name = retainHistory)]
    pub fn retain_history(&self) -> bool {
        self.inner.spec().retain_history
    }

    #[wasm_bindgen(getter, js_name = allowOverwrite)]
    pub fn allow_overwrite(&self) -> bool {
        self.inner.spec().allow_overwrite
    }

    #[wasm_bindgen(getter, js_name = inFlightBatches)]
    pub fn in_flight_batches(&self) -> usize {
        self.inner.in_flight_batches()
    }

    #[wasm_bindgen(getter, js_name = droppedSamples)]
    pub fn dropped_samples(&self) -> usize {
        self.inner.dropped_samples()
    }

    pub fn history(&self) -> WasmProbeBatch {
        WasmProbeBatch::from_samples(&self.inner.history())
    }

    #[wasm_bindgen(js_name = drainHistory)]
    pub fn drain_history(&self) -> WasmProbeBatch {
        WasmProbeBatch::from_samples(&self.inner.drain_history())
    }

    #[wasm_bindgen(js_name = readHistory)]
    pub fn read_history(&self) -> Promise {
        let h = self.inner.clone();
        future_to_promise(async move {
            let samples = h.read_history().await.map_err(js_err)?;
            Ok(JsValue::from(WasmProbeBatch::from_samples(&samples)))
        })
    }

    #[wasm_bindgen(js_name = clearHistory)]
    pub fn clear_history(&self) {
        self.inner.clear_history();
    }
}

/// Composite handle to a 3-axis vector GPU probe backed by three scalar [`ProbeHandle`]s.
#[wasm_bindgen(js_name = VectorProbeHandle)]
#[derive(Clone)]
pub struct WasmVectorProbeHandle {
    inner: VectorProbeHandle,
}

#[wasm_bindgen(js_class = VectorProbeHandle)]
impl WasmVectorProbeHandle {
    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.inner.label.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn x(&self) -> WasmProbeHandle {
        WasmProbeHandle {
            inner: self.inner.x.clone(),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn y(&self) -> WasmProbeHandle {
        WasmProbeHandle {
            inner: self.inner.y.clone(),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn z(&self) -> WasmProbeHandle {
        WasmProbeHandle {
            inner: self.inner.z.clone(),
        }
    }

    #[wasm_bindgen(getter, js_name = droppedSamples)]
    pub fn dropped_samples(&self) -> usize {
        self.inner.dropped_samples()
    }

    pub fn history(&self) -> WasmVectorProbeBatch {
        WasmVectorProbeBatch::from_samples(&self.inner.history())
    }

    #[wasm_bindgen(js_name = readHistory)]
    pub fn read_history(&self) -> Promise {
        let h = self.inner.clone();
        future_to_promise(async move {
            let samples = h.read_history().await.map_err(js_err)?;
            Ok(JsValue::from(WasmVectorProbeBatch::from_samples(&samples)))
        })
    }

    #[wasm_bindgen(js_name = clearHistory)]
    pub fn clear_history(&self) {
        self.inner.clear_history();
    }
}

#[wasm_bindgen(js_name = PortViData)]
pub struct WasmPortViData {
    v: Vec<f64>,
    i: Vec<f64>,
}

#[wasm_bindgen(js_class = PortViData)]
impl WasmPortViData {
    #[wasm_bindgen(getter)]
    pub fn voltage(&self) -> Float64Array {
        Float64Array::from(self.v.as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn current(&self) -> Float64Array {
        Float64Array::from(self.i.as_slice())
    }
}

#[wasm_bindgen(js_name = PortProbe)]
#[derive(Clone)]
pub struct WasmPortProbe {
    inner: PortProbe,
}

#[wasm_bindgen(js_class = PortProbe)]
impl WasmPortProbe {
    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.inner.label.clone()
    }

    #[wasm_bindgen(getter, js_name = xIndex)]
    pub fn x_index(&self) -> usize {
        self.inner.x_index
    }

    #[wasm_bindgen(getter, js_name = vProbe)]
    pub fn v_probe(&self) -> WasmProbeHandle {
        WasmProbeHandle {
            inner: self.inner.v_probe.clone(),
        }
    }

    #[wasm_bindgen(getter, js_name = iProbe)]
    pub fn i_probe(&self) -> WasmProbeHandle {
        WasmProbeHandle {
            inner: self.inner.i_probe.clone(),
        }
    }

    #[wasm_bindgen(js_name = extractVi)]
    pub fn extract_vi(&self) -> WasmPortViData {
        let (v, i) = self.inner.extract_vi_from_history();
        WasmPortViData { v, i }
    }

    #[wasm_bindgen(js_name = readVi)]
    pub fn read_vi(&self) -> Promise {
        let p = self.inner.clone();
        future_to_promise(async move {
            let (v, i) = p.read_vi().await.map_err(js_err)?;
            Ok(JsValue::from(WasmPortViData { v, i }))
        })
    }
}

// ============================================================================
// ProbeSpec & VectorProbeSpec
// ============================================================================

/// Declarative descriptor for a scalar GPU probe registered via `sim.addProbe(spec)`.
///
/// Construct via `new ProbeSpec(label, field)` and chain `.with*` modifiers, or start from a
/// static recipe (`ProbeSpec.point`, `ProbeSpec.boxProbe`, `ProbeSpec.lineVoltage`,
/// `ProbeSpec.edgeCurrent`, `ProbeSpec.domainEnergy`, `ProbeSpec.interiorEnergy`,
/// `ProbeSpec.domainMaxAbs`).
#[wasm_bindgen(js_name = ProbeSpec)]
#[derive(Clone)]
pub struct WasmProbeSpec {
    inner: ProbeSpec,
}

#[wasm_bindgen(js_class = ProbeSpec)]
impl WasmProbeSpec {
    /// Builder-pattern constructor starting with a 1x1x1 `sum` probe at `(0, 0, 0)`.
    #[wasm_bindgen(constructor)]
    pub fn new(label: &str, field: &str) -> Result<WasmProbeSpec, JsValue> {
        Ok(Self {
            inner: ProbeSpec::new(label, parse_field_component(field)?),
        })
    }

    pub fn point(label: &str, field: &str, x: u32, y: u32, z: u32) -> Result<WasmProbeSpec, JsValue> {
        Ok(Self {
            inner: ProbeSpec::point(label, parse_field_component(field)?, Vector3::new(x, y, z)),
        })
    }

    #[wasm_bindgen(js_name = boxProbe)]
    #[allow(clippy::too_many_arguments)]
    pub fn box_probe(
        label: &str,
        field: &str,
        ox: u32,
        oy: u32,
        oz: u32,
        sx: u32,
        sy: u32,
        sz: u32,
        reduction: Option<String>,
    ) -> Result<WasmProbeSpec, JsValue> {
        let red = match reduction.as_deref() {
            Some(r) => parse_reduction(r)?,
            None => ProbeReduction::Sum,
        };
        Ok(Self {
            inner: ProbeSpec::box_probe(
                label,
                parse_field_component(field)?,
                Vector3::new(ox, oy, oz),
                Vector3::new(sx, sy, sz),
                red,
            ),
        })
    }

    #[wasm_bindgen(js_name = lineVoltage)]
    pub fn line_voltage(
        label: &str,
        axis: &str,
        ox: u32,
        oy: u32,
        oz: u32,
        length: u32,
    ) -> Result<WasmProbeSpec, JsValue> {
        Ok(Self {
            inner: ProbeSpec::line_voltage(
                label,
                parse_axis(axis)?,
                Vector3::new(ox, oy, oz),
                length,
            ),
        })
    }

    #[wasm_bindgen(js_name = edgeCurrent)]
    #[allow(clippy::too_many_arguments)]
    pub fn edge_current(
        label: &str,
        axis: &str,
        ox: u32,
        oy: u32,
        oz: u32,
        sx: u32,
        sy: u32,
        sz: u32,
    ) -> Result<WasmProbeSpec, JsValue> {
        Ok(Self {
            inner: ProbeSpec::edge_current(
                label,
                parse_axis(axis)?,
                Vector3::new(ox, oy, oz),
                Vector3::new(sx, sy, sz),
            ),
        })
    }

    #[wasm_bindgen(js_name = domainEnergy)]
    pub fn domain_energy(label: &str, field: &str) -> Result<WasmProbeSpec, JsValue> {
        Ok(Self {
            inner: ProbeSpec::domain_energy(label, parse_field_component(field)?),
        })
    }

    #[wasm_bindgen(js_name = interiorEnergy)]
    pub fn interior_energy(label: &str, field: &str) -> Result<WasmProbeSpec, JsValue> {
        Ok(Self {
            inner: ProbeSpec::interior_energy(label, parse_field_component(field)?),
        })
    }

    #[wasm_bindgen(js_name = domainMaxAbs)]
    pub fn domain_max_abs(label: &str, field: &str) -> Result<WasmProbeSpec, JsValue> {
        Ok(Self {
            inner: ProbeSpec::domain_max_abs(label, parse_field_component(field)?),
        })
    }

    #[wasm_bindgen(js_name = withOffset)]
    pub fn with_offset(&self, ox: u32, oy: u32, oz: u32) -> WasmProbeSpec {
        Self {
            inner: self.inner.clone().with_offset(Vector3::new(ox, oy, oz)),
        }
    }

    #[wasm_bindgen(js_name = withSize)]
    pub fn with_size(&self, sx: u32, sy: u32, sz: u32) -> WasmProbeSpec {
        Self {
            inner: self.inner.clone().with_size(Vector3::new(sx, sy, sz)),
        }
    }

    #[wasm_bindgen(js_name = withBox)]
    pub fn with_box(
        &self,
        ox: u32,
        oy: u32,
        oz: u32,
        sx: u32,
        sy: u32,
        sz: u32,
    ) -> WasmProbeSpec {
        Self {
            inner: self
                .inner
                .clone()
                .with_box(Vector3::new(ox, oy, oz), Vector3::new(sx, sy, sz)),
        }
    }

    #[wasm_bindgen(js_name = withFullDomain)]
    pub fn with_full_domain(&self) -> WasmProbeSpec {
        Self {
            inner: self.inner.clone().with_full_domain(),
        }
    }

    #[wasm_bindgen(js_name = withInterior)]
    pub fn with_interior(&self) -> WasmProbeSpec {
        Self {
            inner: self.inner.clone().with_interior(),
        }
    }

    #[wasm_bindgen(js_name = withReduction)]
    pub fn with_reduction(&self, reduction: &str) -> Result<WasmProbeSpec, JsValue> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .with_reduction(parse_reduction(reduction)?),
        })
    }

    #[wasm_bindgen(js_name = withStride)]
    pub fn with_stride(&self, sx: u32, sy: u32, sz: u32) -> WasmProbeSpec {
        Self {
            inner: self.inner.clone().with_stride(Vector3::new(sx, sy, sz)),
        }
    }

    #[wasm_bindgen(js_name = withUniformStride)]
    pub fn with_uniform_stride(&self, stride: u32) -> WasmProbeSpec {
        Self {
            inner: self.inner.clone().with_uniform_stride(stride),
        }
    }

    #[wasm_bindgen(js_name = withBatchSize)]
    pub fn with_batch_size(&self, batch_size: usize) -> WasmProbeSpec {
        Self {
            inner: self.inner.clone().with_batch_size(batch_size),
        }
    }

    #[wasm_bindgen(js_name = withRingSlots)]
    pub fn with_ring_slots(&self, ring_slots: usize) -> WasmProbeSpec {
        Self {
            inner: self.inner.clone().with_ring_slots(ring_slots),
        }
    }

    #[wasm_bindgen(js_name = withRetainHistory)]
    pub fn with_retain_history(&self, retain_history: bool) -> WasmProbeSpec {
        Self {
            inner: self.inner.clone().with_retain_history(retain_history),
        }
    }

    #[wasm_bindgen(js_name = withHistoryCapacity)]
    pub fn with_history_capacity(&self, capacity: usize) -> WasmProbeSpec {
        Self {
            inner: self.inner.clone().with_history_capacity(capacity),
        }
    }

    #[wasm_bindgen(js_name = withAllowOverwrite)]
    pub fn with_allow_overwrite(&self, allow_overwrite: bool) -> WasmProbeSpec {
        Self {
            inner: self.inner.clone().with_allow_overwrite(allow_overwrite),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.inner.label.clone()
    }

    #[wasm_bindgen(getter, js_name = batchSize)]
    pub fn batch_size(&self) -> usize {
        self.inner.batch_size
    }

    #[wasm_bindgen(getter, js_name = ringSlots)]
    pub fn ring_slots(&self) -> usize {
        self.inner.ring_slots
    }

    #[wasm_bindgen(getter, js_name = retainHistory)]
    pub fn retain_history(&self) -> bool {
        self.inner.retain_history
    }

    #[wasm_bindgen(getter, js_name = allowOverwrite)]
    pub fn allow_overwrite(&self) -> bool {
        self.inner.allow_overwrite
    }
}

/// Declarative descriptor for a 3-axis vector GPU probe registered via `sim.addVectorProbe(spec)`.
#[wasm_bindgen(js_name = VectorProbeSpec)]
#[derive(Clone)]
pub struct WasmVectorProbeSpec {
    inner: VectorProbeSpec,
}

#[wasm_bindgen(js_class = VectorProbeSpec)]
impl WasmVectorProbeSpec {
    /// Builder-pattern constructor starting with a 1x1x1 `sum` vector probe at `(0, 0, 0)`.
    #[wasm_bindgen(constructor)]
    pub fn new(label: &str, field: Option<String>) -> Result<WasmVectorProbeSpec, JsValue> {
        let vec_field = parse_field_vector(field.as_deref().unwrap_or("v"))?;
        Ok(Self {
            inner: VectorProbeSpec::new(label, vec_field),
        })
    }

    pub fn point(
        label: &str,
        field: &str,
        x: u32,
        y: u32,
        z: u32,
    ) -> Result<WasmVectorProbeSpec, JsValue> {
        Ok(Self {
            inner: VectorProbeSpec::point(label, parse_field_vector(field)?, Vector3::new(x, y, z)),
        })
    }

    #[wasm_bindgen(js_name = boxProbe)]
    #[allow(clippy::too_many_arguments)]
    pub fn box_probe(
        label: &str,
        field: &str,
        ox: u32,
        oy: u32,
        oz: u32,
        sx: u32,
        sy: u32,
        sz: u32,
        reduction: Option<String>,
    ) -> Result<WasmVectorProbeSpec, JsValue> {
        let red = match reduction.as_deref() {
            Some(r) => parse_reduction(r)?,
            None => ProbeReduction::Sum,
        };
        Ok(Self {
            inner: VectorProbeSpec::box_probe(
                label,
                parse_field_vector(field)?,
                Vector3::new(ox, oy, oz),
                Vector3::new(sx, sy, sz),
                red,
            ),
        })
    }

    #[wasm_bindgen(js_name = domainEnergy)]
    pub fn domain_energy(
        label: &str,
        field: Option<String>,
    ) -> Result<WasmVectorProbeSpec, JsValue> {
        let vec_field = parse_field_vector(field.as_deref().unwrap_or("v"))?;
        Ok(Self {
            inner: VectorProbeSpec::domain_energy(label, vec_field),
        })
    }

    #[wasm_bindgen(js_name = interiorEnergy)]
    pub fn interior_energy(
        label: &str,
        field: Option<String>,
    ) -> Result<WasmVectorProbeSpec, JsValue> {
        let vec_field = parse_field_vector(field.as_deref().unwrap_or("v"))?;
        Ok(Self {
            inner: VectorProbeSpec::interior_energy(label, vec_field),
        })
    }

    #[wasm_bindgen(js_name = withOffset)]
    pub fn with_offset(&self, ox: u32, oy: u32, oz: u32) -> WasmVectorProbeSpec {
        Self {
            inner: self.inner.clone().with_offset(Vector3::new(ox, oy, oz)),
        }
    }

    #[wasm_bindgen(js_name = withSize)]
    pub fn with_size(&self, sx: u32, sy: u32, sz: u32) -> WasmVectorProbeSpec {
        Self {
            inner: self.inner.clone().with_size(Vector3::new(sx, sy, sz)),
        }
    }

    #[wasm_bindgen(js_name = withBox)]
    pub fn with_box(
        &self,
        ox: u32,
        oy: u32,
        oz: u32,
        sx: u32,
        sy: u32,
        sz: u32,
    ) -> WasmVectorProbeSpec {
        Self {
            inner: self
                .inner
                .clone()
                .with_box(Vector3::new(ox, oy, oz), Vector3::new(sx, sy, sz)),
        }
    }

    #[wasm_bindgen(js_name = withFullDomain)]
    pub fn with_full_domain(&self) -> WasmVectorProbeSpec {
        Self {
            inner: self.inner.clone().with_full_domain(),
        }
    }

    #[wasm_bindgen(js_name = withInterior)]
    pub fn with_interior(&self) -> WasmVectorProbeSpec {
        Self {
            inner: self.inner.clone().with_interior(),
        }
    }

    #[wasm_bindgen(js_name = withReduction)]
    pub fn with_reduction(&self, reduction: &str) -> Result<WasmVectorProbeSpec, JsValue> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .with_reduction(parse_reduction(reduction)?),
        })
    }

    #[wasm_bindgen(js_name = withStride)]
    pub fn with_stride(&self, sx: u32, sy: u32, sz: u32) -> WasmVectorProbeSpec {
        Self {
            inner: self.inner.clone().with_stride(Vector3::new(sx, sy, sz)),
        }
    }

    #[wasm_bindgen(js_name = withUniformStride)]
    pub fn with_uniform_stride(&self, stride: u32) -> WasmVectorProbeSpec {
        Self {
            inner: self.inner.clone().with_uniform_stride(stride),
        }
    }

    #[wasm_bindgen(js_name = withBatchSize)]
    pub fn with_batch_size(&self, batch_size: usize) -> WasmVectorProbeSpec {
        Self {
            inner: self.inner.clone().with_batch_size(batch_size),
        }
    }

    #[wasm_bindgen(js_name = withRingSlots)]
    pub fn with_ring_slots(&self, ring_slots: usize) -> WasmVectorProbeSpec {
        Self {
            inner: self.inner.clone().with_ring_slots(ring_slots),
        }
    }

    #[wasm_bindgen(js_name = withRetainHistory)]
    pub fn with_retain_history(&self, retain_history: bool) -> WasmVectorProbeSpec {
        Self {
            inner: self.inner.clone().with_retain_history(retain_history),
        }
    }

    #[wasm_bindgen(js_name = withHistoryCapacity)]
    pub fn with_history_capacity(&self, capacity: usize) -> WasmVectorProbeSpec {
        Self {
            inner: self.inner.clone().with_history_capacity(capacity),
        }
    }

    #[wasm_bindgen(js_name = withAllowOverwrite)]
    pub fn with_allow_overwrite(&self, allow_overwrite: bool) -> WasmVectorProbeSpec {
        Self {
            inner: self.inner.clone().with_allow_overwrite(allow_overwrite),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.inner.label.clone()
    }
}

// ============================================================================
// NTFF Huygens-Box Probe
// ============================================================================

/// Declarative descriptor for a 6-face Huygens-box GPU running-DFT probe.
#[wasm_bindgen(js_name = NtffProbeSpec)]
#[derive(Clone)]
pub struct WasmNtffProbeSpec {
    inner: NtffProbeSpec,
}

#[wasm_bindgen(js_class = NtffProbeSpec)]
impl WasmNtffProbeSpec {
    #[wasm_bindgen(js_name = boxRegion)]
    #[allow(clippy::too_many_arguments)]
    pub fn box_region(
        label: &str,
        ox: u32,
        oy: u32,
        oz: u32,
        sx: u32,
        sy: u32,
        sz: u32,
        freqs_hz: &[f64],
    ) -> WasmNtffProbeSpec {
        Self {
            inner: NtffProbeSpec::box_region(
                label,
                Vector3::new(ox, oy, oz),
                Vector3::new(sx, sy, sz),
                freqs_hz.to_vec(),
            ),
        }
    }

    #[wasm_bindgen(js_name = insetFromPml)]
    pub fn inset_from_pml(label: &str, margin: u32, freqs_hz: &[f64]) -> WasmNtffProbeSpec {
        Self {
            inner: NtffProbeSpec::inset_from_pml(label, margin, freqs_hz.to_vec()),
        }
    }

    #[wasm_bindgen(js_name = withFaces)]
    pub fn with_faces(
        &self,
        neg_x: bool,
        pos_x: bool,
        neg_y: bool,
        pos_y: bool,
        neg_z: bool,
        pos_z: bool,
    ) -> WasmNtffProbeSpec {
        Self {
            inner: self
                .inner
                .clone()
                .with_faces([neg_x, pos_x, neg_y, pos_y, neg_z, pos_z]),
        }
    }

    #[wasm_bindgen(js_name = withSampleStride)]
    pub fn with_sample_stride(&self, sample_stride: usize) -> WasmNtffProbeSpec {
        Self {
            inner: self.inner.clone().with_sample_stride(sample_stride),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.inner.label.clone()
    }
}

/// Handle to a registered GPU NTFF Huygens-box DFT accumulator probe.
#[wasm_bindgen(js_name = NtffProbeHandle)]
#[derive(Clone)]
pub struct WasmNtffProbeHandle {
    inner: NtffProbeHandle,
}

#[wasm_bindgen(js_class = NtffProbeHandle)]
impl WasmNtffProbeHandle {
    #[wasm_bindgen(getter)]
    pub fn id(&self) -> usize {
        self.inner.id()
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.inner.label().to_owned()
    }
}

/// Far-field radiation pattern evaluated from an `NtffSurfaceData` snapshot.
#[wasm_bindgen(js_name = FarFieldResult)]
pub struct WasmFarFieldResult {
    inner: FarFieldResult,
}

#[wasm_bindgen(js_class = FarFieldResult)]
impl WasmFarFieldResult {
    #[wasm_bindgen(getter, js_name = freqsHz)]
    pub fn freqs_hz(&self) -> Float64Array {
        Float64Array::from(self.inner.freqs_hz.as_slice())
    }

    #[wasm_bindgen(getter, js_name = thetaRad)]
    pub fn theta_rad(&self) -> Float64Array {
        Float64Array::from(self.inner.theta_rad.as_slice())
    }

    #[wasm_bindgen(getter, js_name = phiRad)]
    pub fn phi_rad(&self) -> Float64Array {
        Float64Array::from(self.inner.phi_rad.as_slice())
    }

    #[wasm_bindgen(getter, js_name = uIntensity)]
    pub fn u_intensity(&self) -> Float64Array {
        Float64Array::from(self.inner.u_intensity.as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn directivity(&self) -> Float64Array {
        Float64Array::from(self.inner.directivity.as_slice())
    }

    #[wasm_bindgen(getter, js_name = directivityDbi)]
    pub fn directivity_dbi(&self) -> Float64Array {
        Float64Array::from(self.inner.directivity_dbi.as_slice())
    }

    #[wasm_bindgen(getter, js_name = radiatedPower)]
    pub fn radiated_power(&self) -> Float64Array {
        Float64Array::from(self.inner.radiated_power.as_slice())
    }

    #[wasm_bindgen(js_name = realizedGainDbi)]
    pub fn realized_gain_dbi(&self, p_inc: &[f64]) -> Result<Float64Array, JsValue> {
        if p_inc.len() != self.inner.freqs_hz.len() {
            return Err(js_err(format!(
                "p_inc length ({}) must match freqs_hz length ({})",
                p_inc.len(),
                self.inner.freqs_hz.len()
            )));
        }
        Ok(Float64Array::from(
            self.inner.realized_gain_dbi(p_inc).as_slice(),
        ))
    }
}

/// Decoded 6-face Huygens-surface DFT phasor snapshot resolved from `flushNtffProbe`.
#[wasm_bindgen(js_name = NtffSurfaceData)]
pub struct WasmNtffSurfaceData {
    inner: NtffSurfaceData,
}

#[wasm_bindgen(js_class = NtffSurfaceData)]
impl WasmNtffSurfaceData {
    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.inner.label.clone()
    }

    #[wasm_bindgen(getter, js_name = freqsHz)]
    pub fn freqs_hz(&self) -> Float64Array {
        Float64Array::from(self.inner.freqs_hz.as_slice())
    }

    #[wasm_bindgen(getter, js_name = numSamples)]
    pub fn num_samples(&self) -> usize {
        self.inner.num_samples
    }

    #[wasm_bindgen(js_name = radiatedPower)]
    pub fn radiated_power(&self) -> Float64Array {
        Float64Array::from(self.inner.radiated_power().as_slice())
    }

    #[wasm_bindgen(js_name = farField)]
    pub fn far_field(
        &self,
        theta_rad: &[f64],
        phi_rad: &[f64],
    ) -> Result<WasmFarFieldResult, JsValue> {
        if theta_rad.len() != phi_rad.len() {
            return Err(js_err("theta_rad and phi_rad must have identical length"));
        }
        Ok(WasmFarFieldResult {
            inner: self.inner.far_field(theta_rad, phi_rad),
        })
    }

    #[wasm_bindgen(js_name = phiCut)]
    pub fn phi_cut(&self, phi_rad: f64, n_theta: Option<usize>) -> WasmFarFieldResult {
        WasmFarFieldResult {
            inner: self.inner.phi_cut(phi_rad, n_theta.unwrap_or(181)),
        }
    }

    #[wasm_bindgen(js_name = thetaCut)]
    pub fn theta_cut(&self, theta_rad: f64, n_phi: Option<usize>) -> WasmFarFieldResult {
        WasmFarFieldResult {
            inner: self.inner.theta_cut(theta_rad, n_phi.unwrap_or(181)),
        }
    }
}

// ============================================================================
// Simulation
// ============================================================================

/// Stream-ordered 3D EC-FDTD runtime simulation created by `Setup.bakeSimulation(stream)`.
#[wasm_bindgen(js_name = Simulation)]
pub struct WasmSimulation {
    inner: Simulation,
}

#[wasm_bindgen(js_class = Simulation)]
impl WasmSimulation {
    #[wasm_bindgen(getter)]
    pub fn size(&self) -> Uint32Array {
        let s = self.inner.size();
        Uint32Array::from([s.x as u32, s.y as u32, s.z as u32].as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn dt(&self) -> f64 {
        self.inner.dt()
    }

    #[wasm_bindgen(getter, js_name = currentStep)]
    pub fn current_step(&self) -> usize {
        self.inner.current_step()
    }

    #[wasm_bindgen(getter, js_name = currentTime)]
    pub fn current_time(&self) -> f64 {
        self.inner.current_time()
    }

    #[wasm_bindgen(getter, js_name = numSources)]
    pub fn num_sources(&self) -> usize {
        self.inner.num_sources()
    }

    #[wasm_bindgen(getter, js_name = numProbes)]
    pub fn num_probes(&self) -> usize {
        self.inner.num_probes()
    }

    #[wasm_bindgen(getter, js_name = pmlEnabled)]
    pub fn pml_enabled(&self) -> bool {
        self.inner.pml().is_enabled()
    }

    /// Cheap cloneable handle to the simulation's persistent [`GpuStream`].
    pub fn stream(&self) -> WasmGpuStream {
        WasmGpuStream {
            inner: self.inner.stream(),
        }
    }

    /// Cheap cloneable zero-copy handle to the simulation's GPU buffers and grid metadata.
    #[wasm_bindgen(js_name = fieldData)]
    pub fn field_data(&self) -> WasmFieldData {
        WasmFieldData {
            inner: self.inner.field_data(),
        }
    }

    // --- Dynamic sources ---

    #[wasm_bindgen(js_name = addSource)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_source(
        &mut self,
        ox: u32,
        oy: u32,
        oz: u32,
        sx: u32,
        sy: u32,
        sz: u32,
        direction: &str,
        value: Option<f32>,
        label: Option<String>,
    ) -> Result<WasmSourceHandle, JsValue> {
        let spec = SourceSpec::new(
            label.unwrap_or_else(|| "source".to_owned()),
            Vector3::new(ox, oy, oz),
            Vector3::new(sx, sy, sz),
            parse_axis(direction)?,
            value.unwrap_or(0.0),
        );
        let handle = self.inner.add_source(spec).map_err(js_err)?;
        Ok(WasmSourceHandle { inner: handle })
    }

    #[wasm_bindgen(js_name = updateSource)]
    pub fn update_source(&mut self, handle: &WasmSourceHandle, value: f32) -> Result<(), JsValue> {
        self.inner.update_source(handle.inner, value).map_err(js_err)
    }

    // --- Stepping ---

    pub fn step(&mut self) {
        self.inner.step();
    }

    #[wasm_bindgen(js_name = stepVoltage)]
    pub fn step_voltage(&mut self) {
        self.inner.step_voltage();
    }

    #[wasm_bindgen(js_name = applySources)]
    pub fn apply_sources(&mut self) {
        self.inner.apply_sources();
    }

    #[wasm_bindgen(js_name = stepCurrent)]
    pub fn step_current(&mut self) {
        self.inner.step_current();
    }

    #[wasm_bindgen(js_name = resetFields)]
    pub fn reset_fields(&mut self) {
        self.inner.reset_fields();
    }

    // --- Dynamic probes ---

    #[wasm_bindgen(js_name = addProbe)]
    pub fn add_probe(&mut self, spec: &WasmProbeSpec) -> Result<WasmProbeHandle, JsValue> {
        let handle = self
            .inner
            .add_probe(spec.inner.clone())
            .map_err(js_err)?;
        Ok(WasmProbeHandle { inner: handle })
    }

    #[wasm_bindgen(js_name = addVectorProbe)]
    pub fn add_vector_probe(
        &mut self,
        spec: &WasmVectorProbeSpec,
    ) -> Result<WasmVectorProbeHandle, JsValue> {
        let handle = self
            .inner
            .add_probe(spec.inner.clone())
            .map_err(js_err)?;
        Ok(WasmVectorProbeHandle { inner: handle })
    }

    #[wasm_bindgen(js_name = addNtffProbe)]
    pub fn add_ntff_probe(
        &mut self,
        spec: &WasmNtffProbeSpec,
    ) -> Result<WasmNtffProbeHandle, JsValue> {
        let handle = self
            .inner
            .add_probe(spec.inner.clone())
            .map_err(js_err)?;
        Ok(WasmNtffProbeHandle { inner: handle })
    }

    #[wasm_bindgen(js_name = addMicrostripPort)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_microstrip_port(
        &mut self,
        label: &str,
        x_index: usize,
        trace_y_start: usize,
        trace_y_end: usize,
        sub_z_start: usize,
        sub_z_end: usize,
        trace_z_end: usize,
        loop_margin_y: Option<usize>,
        loop_margin_z: Option<usize>,
        spatial_average_x: Option<bool>,
        batch_size: Option<usize>,
    ) -> Result<WasmPortProbe, JsValue> {
        let spec = MicrostripPortSpec {
            label: label.to_owned(),
            x_index,
            trace_y_range: trace_y_start..trace_y_end,
            sub_z_range: sub_z_start..sub_z_end,
            trace_z_end,
            loop_margin_y: loop_margin_y.unwrap_or(0),
            loop_margin_z: loop_margin_z.unwrap_or(0),
            spatial_average_x: spatial_average_x.unwrap_or(true),
            batch_size: batch_size.unwrap_or(DEFAULT_PROBE_BATCH_SIZE),
        };
        let port = self.inner.add_probe(spec).map_err(js_err)?;
        Ok(WasmPortProbe { inner: port })
    }

    /// Samples a scalar probe on the stream. Resolves immediately to `undefined` when the batch
    /// buffer did not fill, or to a [`ProbeBatch`] when a batched readback was enqueued.
    #[wasm_bindgen(js_name = sampleProbe)]
    pub fn sample_probe(&mut self, handle: &WasmProbeHandle) -> Result<Promise, JsValue> {
        let ticket = self.inner.sample_probe(&handle.inner).map_err(js_err)?;
        Ok(scalar_ticket_to_promise(ticket))
    }

    /// Samples a 3-axis vector probe on the stream.
    #[wasm_bindgen(js_name = sampleVectorProbe)]
    pub fn sample_vector_probe(
        &mut self,
        handle: &WasmVectorProbeHandle,
    ) -> Result<Promise, JsValue> {
        let ticket = self.inner.sample_probe(&handle.inner).map_err(js_err)?;
        Ok(vector_ticket_to_promise(ticket))
    }

    /// Accumulates one running-DFT timestep for an NTFF Huygens-box probe on the GPU stream.
    #[wasm_bindgen(js_name = sampleNtffProbe)]
    pub fn sample_ntff_probe(
        &mut self,
        handle: &WasmNtffProbeHandle,
    ) -> Result<Promise, JsValue> {
        drop(self.inner.sample_probe(&handle.inner).map_err(js_err)?);
        Ok(Promise::resolve(&JsValue::UNDEFINED))
    }

    /// Enqueues a non-destructive async snapshot readback of an NTFF Huygens-box probe, resolving
    /// to [`NtffSurfaceData`].
    #[wasm_bindgen(js_name = flushNtffProbe)]
    pub fn flush_ntff_probe(
        &mut self,
        handle: &WasmNtffProbeHandle,
    ) -> Result<Promise, JsValue> {
        let ticket = self.inner.flush_probe(&handle.inner).map_err(js_err)?;
        if ticket.is_empty() {
            return Ok(Promise::resolve(&JsValue::UNDEFINED));
        }
        Ok(future_to_promise(async move {
            match ticket.await.map_err(js_err)? {
                Some(data) => Ok(JsValue::from(WasmNtffSurfaceData { inner: data })),
                None => Ok(JsValue::UNDEFINED),
            }
        }))
    }

    /// Evaluates the NTFF far-field integral directly on the GPU from the VRAM DFT accumulator,
    /// returning a `Promise<FarFieldResult>` without copying surface phasors to CPU.
    #[wasm_bindgen(js_name = evalNtffFarField)]
    pub fn eval_ntff_far_field(
        &mut self,
        handle: &WasmNtffProbeHandle,
        theta_rad: &[f64],
        phi_rad: &[f64],
        freq_indices: Option<Vec<usize>>,
    ) -> Result<Promise, JsValue> {
        let ticket = self
            .inner
            .eval_ntff_far_field(
                &handle.inner,
                theta_rad,
                phi_rad,
                freq_indices.as_deref(),
            )
            .map_err(js_err)?;
        Ok(future_to_promise(async move {
            let res = ticket.await.map_err(js_err)?;
            Ok(JsValue::from(WasmFarFieldResult { inner: res }))
        }))
    }

    /// GPU-accelerated elevation cut at fixed azimuth `phi_rad` spanning `theta in [0, pi]`.
    #[wasm_bindgen(js_name = evalNtffPhiCut)]
    pub fn eval_ntff_phi_cut(
        &mut self,
        handle: &WasmNtffProbeHandle,
        phi_rad: f64,
        n_theta: Option<usize>,
        freq_indices: Option<Vec<usize>>,
    ) -> Result<Promise, JsValue> {
        let ticket = self
            .inner
            .eval_ntff_phi_cut(
                &handle.inner,
                phi_rad,
                n_theta.unwrap_or(181),
                freq_indices.as_deref(),
            )
            .map_err(js_err)?;
        Ok(future_to_promise(async move {
            let res = ticket.await.map_err(js_err)?;
            Ok(JsValue::from(WasmFarFieldResult { inner: res }))
        }))
    }

    /// GPU-accelerated azimuth cut at fixed elevation `theta_rad` spanning `phi in [0, 2*pi]`.
    #[wasm_bindgen(js_name = evalNtffThetaCut)]
    pub fn eval_ntff_theta_cut(
        &mut self,
        handle: &WasmNtffProbeHandle,
        theta_rad: f64,
        n_phi: Option<usize>,
        freq_indices: Option<Vec<usize>>,
    ) -> Result<Promise, JsValue> {
        let ticket = self
            .inner
            .eval_ntff_theta_cut(
                &handle.inner,
                theta_rad,
                n_phi.unwrap_or(181),
                freq_indices.as_deref(),
            )
            .map_err(js_err)?;
        Ok(future_to_promise(async move {
            let res = ticket.await.map_err(js_err)?;
            Ok(JsValue::from(WasmFarFieldResult { inner: res }))
        }))
    }

    /// GPU-accelerated full 360° elevation plane cut at `phi_rad` (and opposite half `phi_rad + pi`).
    #[wasm_bindgen(js_name = evalNtffFullPhiCut)]
    pub fn eval_ntff_full_phi_cut(
        &mut self,
        handle: &WasmNtffProbeHandle,
        phi_rad: f64,
        n_half: Option<usize>,
        freq_indices: Option<Vec<usize>>,
    ) -> Result<Promise, JsValue> {
        let ticket = self
            .inner
            .eval_ntff_full_phi_cut(
                &handle.inner,
                phi_rad,
                n_half.unwrap_or(181),
                freq_indices.as_deref(),
            )
            .map_err(js_err)?;
        Ok(future_to_promise(async move {
            let res = ticket.await.map_err(js_err)?;
            Ok(JsValue::from(WasmFarFieldResult { inner: res }))
        }))
    }

    /// GPU-accelerated full-sphere `(n_theta × n_phi)` far-field grid spanning `theta in [0, pi]`
    /// and `phi in [0, 2*pi]` in row-major `[it * n_phi + ip]` order.
    #[wasm_bindgen(js_name = evalNtffSphere)]
    pub fn eval_ntff_sphere(
        &mut self,
        handle: &WasmNtffProbeHandle,
        n_theta: Option<usize>,
        n_phi: Option<usize>,
        freq_indices: Option<Vec<usize>>,
    ) -> Result<Promise, JsValue> {
        let ticket = self
            .inner
            .eval_ntff_sphere(
                &handle.inner,
                n_theta.unwrap_or(49),
                n_phi.unwrap_or(97),
                freq_indices.as_deref(),
            )
            .map_err(js_err)?;
        Ok(future_to_promise(async move {
            let res = ticket.await.map_err(js_err)?;
            Ok(JsValue::from(WasmFarFieldResult { inner: res }))
        }))
    }

    /// Forces a partial batch readback for one scalar probe if it has buffered samples.
    #[wasm_bindgen(js_name = flushProbe)]
    pub fn flush_probe(&mut self, handle: &WasmProbeHandle) -> Result<Promise, JsValue> {
        let mut tickets = self.inner.flush_probes(&[&handle.inner]).map_err(js_err)?;
        let ticket = tickets.pop().unwrap_or(ProbeTicket::Empty);
        Ok(scalar_ticket_to_promise(ticket))
    }

    /// Forces a partial batch readback for one 3-axis vector probe.
    #[wasm_bindgen(js_name = flushVectorProbe)]
    pub fn flush_vector_probe(
        &mut self,
        handle: &WasmVectorProbeHandle,
    ) -> Result<Promise, JsValue> {
        let ticket = self.inner.flush_probe(&handle.inner).map_err(js_err)?;
        Ok(vector_ticket_to_promise(ticket))
    }

    /// Forces partial batch readbacks for all registered probes with buffered samples, returning
    /// an array of `Promise<ProbeBatch | undefined>`.
    #[wasm_bindgen(js_name = flushAllProbes)]
    pub fn flush_all_probes(&mut self) -> Result<Array, JsValue> {
        let tickets = self.inner.flush_all_probes().map_err(js_err)?;
        let out = Array::new();
        for t in tickets {
            out.push(&scalar_ticket_to_promise(t));
        }
        Ok(out)
    }

    // --- Stream-ordered runtime field & circuit I/O ---

    /// Stream-ordered host-to-GPU write into a field (`Vx..Iz`) or equivalent-circuit parameter
    /// (`Rx..Lz`), automatically re-baking `alpha`/`beta` or `phi` on GPU in stream order.
    #[wasm_bindgen(js_name = writeData)]
    #[allow(clippy::too_many_arguments)]
    pub fn write_data(
        &mut self,
        field: &str,
        values: &[f32],
        ox: Option<usize>,
        oy: Option<usize>,
        oz: Option<usize>,
        sx: Option<usize>,
        sy: Option<usize>,
        sz: Option<usize>,
    ) -> Result<(), JsValue> {
        let target = parse_field_target(field)?;
        let offset = Vector3::new(ox.unwrap_or(0), oy.unwrap_or(0), oz.unwrap_or(0));
        let size = match (sx, sy, sz) {
            (Some(x), Some(y), Some(z)) => Some(Vector3::new(x, y, z)),
            (None, None, None) => None,
            _ => {
                return Err(js_err(
                    "Provide either all three of (sx, sy, sz) or none for full-field write",
                ));
            }
        };
        let expected_shape = match size {
            Some(sz) => sz.into_ndarray_shape(),
            None => {
                let dst = self.inner.field_data().target_shape(target);
                Vector3::new(
                    dst.x.saturating_sub(offset.x),
                    dst.y.saturating_sub(offset.y),
                    dst.z.saturating_sub(offset.z),
                )
                .into_ndarray_shape()
            }
        };
        let arr = Array3::from_shape_vec(expected_shape, values.to_vec()).map_err(js_err)?;
        self.inner
            .write_data(
                &arr,
                WriteSpec {
                    field: target,
                    offset,
                    size,
                },
            )
            .map_err(js_err)
    }

    /// Stream-ordered GPU-to-CPU readback of a full 3D field or strided ROI, returning
    /// `Promise<FieldSnapshot>`.
    #[wasm_bindgen(js_name = readData)]
    #[allow(clippy::too_many_arguments)]
    pub fn read_data(
        &mut self,
        field: &str,
        ox: Option<usize>,
        oy: Option<usize>,
        oz: Option<usize>,
        sx: Option<usize>,
        sy: Option<usize>,
        sz: Option<usize>,
        stride_x: Option<usize>,
        stride_y: Option<usize>,
        stride_z: Option<usize>,
    ) -> Result<Promise, JsValue> {
        let target = parse_field_target(field)?;
        let size = match (sx, sy, sz) {
            (Some(x), Some(y), Some(z)) => Some(Vector3::new(x, y, z)),
            (None, None, None) => None,
            _ => {
                return Err(js_err(
                    "Provide either all three of (sx, sy, sz) or none",
                ));
            }
        };
        let spec = ReadSpec::subvolume(
            target,
            Vector3::new(ox.unwrap_or(0), oy.unwrap_or(0), oz.unwrap_or(0)),
            size,
            Vector3::new(
                stride_x.unwrap_or(1),
                stride_y.unwrap_or(1),
                stride_z.unwrap_or(1),
            ),
        );
        let step = self.inner.current_step();
        let pending = self.inner.read_data(spec).map_err(js_err)?;
        Ok(future_to_promise(async move {
            let arr = pending.await.map_err(js_err)?;
            let shape: Vec<u32> = arr.shape().iter().map(|&d| d as u32).collect();
            let values = arr.into_raw_vec_and_offset().0;
            Ok(JsValue::from(WasmFieldSnapshot {
                step,
                shape,
                values,
            }))
        }))
    }

    /// Stream-ordered GPU-to-CPU readback of a 2D slice along `axis`, returning
    /// `Promise<FieldSnapshot>`.
    #[wasm_bindgen(js_name = readSlice)]
    pub fn read_slice(
        &mut self,
        field: &str,
        axis: &str,
        index: usize,
        stride0: Option<usize>,
        stride1: Option<usize>,
    ) -> Result<Promise, JsValue> {
        let target = parse_field_target(field)?;
        let ax = parse_axis(axis)?;
        let spec = ReadSpec::slice(target, ax, index, [stride0.unwrap_or(1), stride1.unwrap_or(1)]);
        let step = self.inner.current_step();
        let pending = self.inner.read_data(spec).map_err(js_err)?;
        Ok(future_to_promise(async move {
            let arr = pending.await.map_err(js_err)?;
            let shape: Vec<u32> = arr.shape().iter().map(|&d| d as u32).collect();
            let values = arr.into_raw_vec_and_offset().0;
            Ok(JsValue::from(WasmFieldSnapshot {
                step,
                shape,
                values,
            }))
        }))
    }

    pub fn render(
        &self,
        renderer: &mut WasmFieldRenderer,
        target: &WasmRenderTarget,
    ) -> Result<(), JsValue> {
        self.inner
            .render(&mut renderer.inner, &target.inner)
            .map_err(js_err)
    }

    // --- Stream control ---

    pub fn flush(&mut self) {
        self.inner.flush();
    }

    #[wasm_bindgen(js_name = recordEvent)]
    pub fn record_event(&mut self) -> Promise {
        let ev = self.inner.record_event();
        future_to_promise(async move {
            ev.await.map_err(js_err)?;
            Ok(JsValue::UNDEFINED)
        })
    }

    pub fn sync(&mut self) -> Promise {
        self.record_event()
    }
}

// ============================================================================
// Camera3D, RenderTarget, FieldRenderer, CanvasRenderer, FieldStreamer
// ============================================================================

/// Shared 3D orbit camera passed by reference to `FieldRenderer.volume`, `FieldRenderer.slice`,
/// `FieldRenderer.lobe`, and `FieldRenderer.overlay`.
///
/// Mutating a `Camera3D` instance automatically updates every renderer sharing it; call `.copy()`
/// to create an independent camera.
#[wasm_bindgen(js_name = Camera3D)]
#[derive(Clone)]
pub struct WasmCamera3D {
    inner: Rc<RefCell<Camera3D>>,
}

#[wasm_bindgen(js_class = Camera3D)]
impl WasmCamera3D {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Rc::new(RefCell::new(Camera3D::default())),
        }
    }

    #[wasm_bindgen(js_name = fitToGrid)]
    pub fn fit_to_grid(nx: usize, ny: usize, nz: usize) -> Self {
        Self {
            inner: Rc::new(RefCell::new(Camera3D::fit_to_grid(Vector3::new(nx, ny, nz)))),
        }
    }

    #[wasm_bindgen(js_name = fitSlice)]
    #[allow(clippy::too_many_arguments)]
    pub fn fit_slice(
        nx: usize,
        ny: usize,
        nz: usize,
        slice_axis: Option<String>,
        slice_index: Option<usize>,
        aspect: Option<f32>,
        fov_deg: Option<f32>,
    ) -> Result<Self, JsValue> {
        let ax = match slice_axis.as_deref() {
            Some(s) => parse_axis(s)?,
            None => Axis3D::Z,
        };
        Ok(Self {
            inner: Rc::new(RefCell::new(Camera3D::fit_slice(
                Vector3::new(nx, ny, nz),
                ax,
                slice_index.unwrap_or(0),
                aspect.unwrap_or(1.0),
                fov_deg.unwrap_or(45.0),
            ))),
        })
    }

    #[wasm_bindgen(js_name = fitInPlace)]
    pub fn fit_in_place(&self, nx: usize, ny: usize, nz: usize) {
        self.inner
            .borrow_mut()
            .fit_in_place(Vector3::new(nx, ny, nz));
    }

    #[wasm_bindgen(js_name = lookAt)]
    pub fn look_at(
        &self,
        pos_x: f32,
        pos_y: f32,
        pos_z: f32,
        tgt_x: f32,
        tgt_y: f32,
        tgt_z: f32,
    ) -> Result<(), JsValue> {
        if !self
            .inner
            .borrow_mut()
            .look_at([pos_x, pos_y, pos_z], [tgt_x, tgt_y, tgt_z])
        {
            return Err(js_err("position and target must not be identical"));
        }
        Ok(())
    }

    #[wasm_bindgen(js_name = setTarget)]
    pub fn set_target(&self, x: f32, y: f32, z: f32) {
        self.inner.borrow_mut().target = [x, y, z];
    }

    pub fn copy(&self) -> Self {
        Self {
            inner: Rc::new(RefCell::new(*self.inner.borrow())),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn yaw(&self) -> f32 {
        self.inner.borrow().yaw
    }
    #[wasm_bindgen(setter)]
    pub fn set_yaw(&self, v: f32) {
        self.inner.borrow_mut().yaw = v;
    }

    #[wasm_bindgen(getter)]
    pub fn pitch(&self) -> f32 {
        self.inner.borrow().pitch
    }
    #[wasm_bindgen(setter)]
    pub fn set_pitch(&self, v: f32) {
        self.inner.borrow_mut().pitch = v;
    }

    #[wasm_bindgen(getter)]
    pub fn distance(&self) -> f32 {
        self.inner.borrow().distance
    }
    #[wasm_bindgen(setter)]
    pub fn set_distance(&self, v: f32) {
        self.inner.borrow_mut().distance = v;
    }

    #[wasm_bindgen(getter, js_name = fovDeg)]
    pub fn fov_deg(&self) -> f32 {
        self.inner.borrow().fov_deg
    }
    #[wasm_bindgen(setter, js_name = fovDeg)]
    pub fn set_fov_deg(&self, v: f32) {
        self.inner.borrow_mut().fov_deg = v;
    }
}

impl Default for WasmCamera3D {
    fn default() -> Self {
        Self::new()
    }
}

fn wasm_far_field_to_pattern(
    ff: &FarFieldResult,
    n_theta: usize,
    n_phi: usize,
    freq_idx: usize,
    title: Option<String>,
) -> Result<RadiationPattern3DData, JsValue> {
    if n_theta < 2 || n_phi < 3 {
        return Err(js_err("nTheta must be >= 2 and nPhi must be >= 3"));
    }
    if freq_idx >= ff.freqs_hz.len() {
        return Err(js_err(format!("freqIdx {freq_idx} out of bounds")));
    }
    let na = n_theta * n_phi;
    if ff.theta_rad.len() != na {
        return Err(js_err(format!(
            "FarFieldResult has {} angles, expected nTheta * nPhi = {na}",
            ff.theta_rad.len()
        )));
    }
    let start = freq_idx * na;
    let end = start + na;
    if end > ff.directivity_dbi.len() {
        return Err(js_err("FarFieldResult directivity buffer shorter than expected"));
    }
    let freq_hz = ff.freqs_hz[freq_idx];
    let theta_rad: Vec<f64> = (0..n_theta)
        .map(|it| std::f64::consts::PI * (it as f64) / ((n_theta - 1) as f64))
        .collect();
    let phi_rad: Vec<f64> = (0..n_phi)
        .map(|ip| 2.0 * std::f64::consts::PI * (ip as f64) / ((n_phi - 1) as f64))
        .collect();
    Ok(RadiationPattern3DData {
        title: title.unwrap_or_else(|| format!("3D Radiation Lobe @ {:.2} GHz", freq_hz * 1e-9)),
        freq_hz,
        n_theta,
        n_phi,
        theta_rad,
        phi_rad,
        directivity_dbi: ff.directivity_dbi[start..end].to_vec(),
        radiated_power_w: ff.radiated_power.get(freq_idx).copied().unwrap_or(0.0),
        origin: None,
    })
}

enum InnerFieldRenderer {
    Volume(VolumeLayer),
    Slice(Slice3DLayer),
    Lobe(Lobe3DLayer),
    Overlay(OverlayLayer),
}

struct SharedFieldRenderer {
    camera: Rc<RefCell<Camera3D>>,
    layer: InnerFieldRenderer,
}

impl FieldRenderShader for SharedFieldRenderer {
    fn encode_render(
        &mut self,
        stream: &GpuStream,
        field_data: &FieldData,
        target_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) -> ec_fdtd_3d::FdtdResult<()> {
        let cam = *self.camera.borrow();
        match &mut self.layer {
            InnerFieldRenderer::Volume(r) => {
                r.camera = cam;
                r.encode_render(stream, field_data, target_view, spec)
            }
            InnerFieldRenderer::Slice(r) => {
                r.camera = cam;
                r.encode_render(stream, field_data, target_view, spec)
            }
            InnerFieldRenderer::Lobe(r) => {
                r.camera = cam;
                r.encode_render(stream, field_data, target_view, spec)
            }
            InnerFieldRenderer::Overlay(r) => {
                r.camera = cam;
                r.encode_render(stream, field_data, target_view, spec)
            }
        }
    }
}

/// Reusable GPU 2D RGBA8 render target that composes with `sim.render(renderer, target)`,
/// `fieldData.render(stream, renderer, target)`, explicit `target.clear(stream, ...)`, and
/// stream-ordered CPU readback via `target.readToCpu(stream)`.
#[wasm_bindgen(js_name = RenderTarget)]
pub struct WasmRenderTarget {
    inner: RenderTarget,
}

#[wasm_bindgen(js_class = RenderTarget)]
impl WasmRenderTarget {
    #[wasm_bindgen(constructor)]
    pub fn new(context: &WasmGpuContext, width: u32, height: u32) -> Result<Self, JsValue> {
        let inner = RenderTarget::rgba8(&context.inner, width, height).map_err(js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.inner.width()
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), JsValue> {
        self.inner.resize(width, height).map_err(js_err)
    }

    pub fn clear(
        &self,
        stream: &WasmGpuStream,
        r: Option<f32>,
        g: Option<f32>,
        b: Option<f32>,
        a: Option<f32>,
    ) {
        self.inner.clear(
            &stream.inner,
            [
                r.unwrap_or(0.02),
                g.unwrap_or(0.03),
                b.unwrap_or(0.06),
                a.unwrap_or(1.0),
            ],
        );
    }

    #[wasm_bindgen(js_name = readToCpu)]
    pub fn read_to_cpu(&self, stream: &WasmGpuStream) -> Result<Promise, JsValue> {
        let rb = self.inner.read_to_cpu(&stream.inner).map_err(js_err)?;
        Ok(future_to_promise(async move {
            let img = rb.await.map_err(js_err)?;
            Ok(JsValue::from(Uint8ClampedArray::from(img.pixels.as_slice())))
        }))
    }
}

/// Composable GPU field renderer (`FieldRenderer.volume(camera?)`, `FieldRenderer.slice(camera?)`,
/// `FieldRenderer.lobe(camera?)`, `FieldRenderer.overlay(camera?)`) passed to
/// `sim.render(renderer, target)`, `fieldData.render(stream, renderer, target)`, or
/// `canvas.draw(renderer)`.
#[wasm_bindgen(js_name = FieldRenderer)]
pub struct WasmFieldRenderer {
    inner: SharedFieldRenderer,
}

#[wasm_bindgen(js_class = FieldRenderer)]
impl WasmFieldRenderer {
    pub fn volume(camera: Option<WasmCamera3D>, opacity: Option<f32>) -> Self {
        let cam = camera.unwrap_or_default().inner;
        let mut layer = VolumeLayer::default();
        if let Some(op) = opacity {
            layer.opacity = op.clamp(0.0, 1.0);
        }
        Self {
            inner: SharedFieldRenderer {
                camera: cam,
                layer: InnerFieldRenderer::Volume(layer),
            },
        }
    }

    pub fn slice(
        camera: Option<WasmCamera3D>,
        slice_axis: Option<String>,
        slice_index: Option<usize>,
        opacity: Option<f32>,
    ) -> Result<Self, JsValue> {
        let cam = camera.unwrap_or_default().inner;
        let mut layer = Slice3DLayer::default();
        layer.visible = true;
        if let Some(ax) = slice_axis {
            layer.slice_axis = parse_axis(&ax)?;
        }
        if let Some(idx) = slice_index {
            layer.slice_index = idx;
        }
        if let Some(op) = opacity {
            layer.opacity = op.clamp(0.0, 1.0);
        }
        Ok(Self {
            inner: SharedFieldRenderer {
                camera: cam,
                layer: InnerFieldRenderer::Slice(layer),
            },
        })
    }

    pub fn lobe(camera: Option<WasmCamera3D>, opacity: Option<f32>) -> Self {
        let cam = camera.unwrap_or_default().inner;
        let mut layer = Lobe3DLayer::default();
        if let Some(op) = opacity {
            layer.opacity = op.clamp(0.0, 1.0);
        }
        Self {
            inner: SharedFieldRenderer {
                camera: cam,
                layer: InnerFieldRenderer::Lobe(layer),
            },
        }
    }

    pub fn overlay(camera: Option<WasmCamera3D>) -> Self {
        let cam = camera.unwrap_or_default().inner;
        Self {
            inner: SharedFieldRenderer {
                camera: cam,
                layer: InnerFieldRenderer::Overlay(OverlayLayer::default()),
            },
        }
    }

    #[wasm_bindgen(getter)]
    pub fn camera(&self) -> WasmCamera3D {
        WasmCamera3D {
            inner: Rc::clone(&self.inner.camera),
        }
    }

    #[wasm_bindgen(setter)]
    pub fn set_camera(&mut self, camera: WasmCamera3D) {
        self.inner.camera = camera.inner;
    }

    #[wasm_bindgen(getter)]
    pub fn visible(&self) -> bool {
        match &self.inner.layer {
            InnerFieldRenderer::Volume(r) => r.visible,
            InnerFieldRenderer::Slice(r) => r.visible,
            InnerFieldRenderer::Lobe(r) => r.visible,
            InnerFieldRenderer::Overlay(r) => r.visible,
        }
    }

    #[wasm_bindgen(setter)]
    pub fn set_visible(&mut self, visible: bool) {
        match &mut self.inner.layer {
            InnerFieldRenderer::Volume(r) => r.visible = visible,
            InnerFieldRenderer::Slice(r) => r.visible = visible,
            InnerFieldRenderer::Lobe(r) => r.visible = visible,
            InnerFieldRenderer::Overlay(r) => r.visible = visible,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn opacity(&self) -> f32 {
        match &self.inner.layer {
            InnerFieldRenderer::Volume(r) => r.opacity,
            InnerFieldRenderer::Slice(r) => r.opacity,
            InnerFieldRenderer::Lobe(r) => r.opacity,
            InnerFieldRenderer::Overlay(r) => r.opacity,
        }
    }

    #[wasm_bindgen(setter)]
    pub fn set_opacity(&mut self, opacity: f32) {
        let op = opacity.clamp(0.0, 1.0);
        match &mut self.inner.layer {
            InnerFieldRenderer::Volume(r) => r.opacity = op,
            InnerFieldRenderer::Slice(r) => r.opacity = op,
            InnerFieldRenderer::Lobe(r) => r.opacity = op,
            InnerFieldRenderer::Overlay(r) => r.opacity = op,
        }
    }

    #[wasm_bindgen(js_name = configureVolume)]
    pub fn configure_volume(
        &mut self,
        quantity: Option<String>,
        axis: Option<String>,
        scale_db: Option<f32>,
        density: Option<f32>,
        show_bounds: Option<bool>,
    ) -> Result<(), JsValue> {
        let InnerFieldRenderer::Volume(v) = &mut self.inner.layer else {
            return Err(js_err("configureVolume() requires a volume FieldRenderer"));
        };
        if let Some(q) = quantity {
            v.quantity = parse_quantity(&q)?;
        }
        if let Some(ax) = axis {
            v.axis = parse_axis(&ax)?;
        }
        if let Some(db) = scale_db {
            v.scale_db = db;
        }
        if let Some(d) = density {
            v.density = d;
        }
        if let Some(sb) = show_bounds {
            v.show_bounds = sb;
        }
        Ok(())
    }

    #[wasm_bindgen(js_name = configureSlice)]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_slice(
        &mut self,
        slice_axis: Option<String>,
        slice_index: Option<usize>,
        quantity: Option<String>,
        field_axis: Option<String>,
        scale_db: Option<f32>,
        xray: Option<bool>,
        show_border: Option<bool>,
    ) -> Result<(), JsValue> {
        let InnerFieldRenderer::Slice(s) = &mut self.inner.layer else {
            return Err(js_err("configureSlice() requires a slice FieldRenderer"));
        };
        if let Some(ax) = slice_axis {
            s.slice_axis = parse_axis(&ax)?;
        }
        if let Some(idx) = slice_index {
            s.slice_index = idx;
        }
        if let Some(q) = quantity {
            s.quantity = parse_quantity(&q)?;
        }
        if let Some(fax) = field_axis {
            s.field_axis = parse_axis(&fax)?;
        }
        if let Some(db) = scale_db {
            s.scale_db = db;
        }
        if let Some(x) = xray {
            s.xray_transparency = x;
        }
        if let Some(b) = show_border {
            s.show_border = b;
        }
        Ok(())
    }

    #[wasm_bindgen(js_name = setRadiationPattern)]
    pub fn set_radiation_pattern(
        &mut self,
        far_field: Option<WasmFarFieldResult>,
        n_theta: usize,
        n_phi: usize,
        freq_idx: Option<usize>,
        title: Option<String>,
    ) -> Result<(), JsValue> {
        let InnerFieldRenderer::Lobe(l) = &mut self.inner.layer else {
            return Err(js_err("setRadiationPattern() requires a lobe FieldRenderer"));
        };
        let pat = match far_field {
            Some(ff) => Some(wasm_far_field_to_pattern(
                &ff.inner,
                n_theta,
                n_phi,
                freq_idx.unwrap_or(0),
                title,
            )?),
            None => None,
        };
        l.set_pattern(pat);
        Ok(())
    }

    #[wasm_bindgen(js_name = colorbarRange)]
    pub fn colorbar_range(&self) -> Result<Option<Float64Array>, JsValue> {
        let InnerFieldRenderer::Lobe(l) = &self.inner.layer else {
            return Err(js_err("colorbarRange() requires a lobe FieldRenderer"));
        };
        Ok(l.colorbar_range()
            .map(|(lo, hi, dyn_db)| Float64Array::from([lo, hi, dyn_db].as_slice())))
    }

    #[wasm_bindgen(js_name = setLobeColorbar)]
    pub fn set_lobe_colorbar(
        &mut self,
        min_db: Option<f64>,
        max_db: Option<f64>,
        dynamic_range_db: Option<f64>,
    ) -> Result<(), JsValue> {
        let InnerFieldRenderer::Overlay(o) = &mut self.inner.layer else {
            return Err(js_err("setLobeColorbar() requires an overlay FieldRenderer"));
        };
        o.lobe_colorbar = match (min_db, max_db, dynamic_range_db) {
            (Some(lo), Some(hi), Some(dyn_db)) => Some((lo, hi, dyn_db)),
            _ => None,
        };
        Ok(())
    }

    #[wasm_bindgen(js_name = syncOverlays)]
    pub fn sync_overlays(
        &mut self,
        sim: &WasmSimulation,
        labels: Option<bool>,
    ) -> Result<(), JsValue> {
        let InnerFieldRenderer::Overlay(o) = &mut self.inner.layer else {
            return Err(js_err("syncOverlays() requires an overlay FieldRenderer"));
        };
        let mut vis = OverlayVisibility::default();
        if let Some(l) = labels {
            vis.labels = l;
        }
        o.scene_overlay = Some(SceneOverlay::from_simulation(&sim.inner));
        o.visibility = vis;
        Ok(())
    }
}

/// Zero-copy WebGPU `<canvas>` renderer bound to `(FieldData, GpuStream, HTMLCanvasElement)`.
///
/// Supports both single-layer `canvas.render(renderer)` and multi-layer compositing:
/// ```js
/// if (canvas.beginFrame(0.02, 0.03, 0.06, 1.0)) {
///     canvas.draw(volume);
///     if (showSlice) canvas.draw(slice);
///     if (showOverlay) canvas.draw(overlay);
///     canvas.present();
/// }
/// ```
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_name = CanvasRenderer)]
pub struct WasmCanvasRenderer {
    field_data: FieldData,
    stream: GpuStream,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    active_frame: Option<(wgpu::SurfaceTexture, wgpu::TextureView)>,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(js_class = CanvasRenderer)]
impl WasmCanvasRenderer {
    #[wasm_bindgen(constructor)]
    pub fn new(
        field_data: &WasmFieldData,
        stream: &WasmGpuStream,
        canvas: web_sys::HtmlCanvasElement,
    ) -> Result<Self, JsValue> {
        let width = canvas.width().max(1);
        let height = canvas.height().max(1);
        let ctx = stream.inner.context();
        let instance = ctx
            .instance
            .as_ref()
            .ok_or_else(|| js_err("GpuContext has no wgpu::Instance"))?;
        let adapter = ctx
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
        surface.configure(&ctx.device, &surface_config);
        Ok(Self {
            field_data: field_data.inner.clone(),
            stream: stream.inner.clone(),
            surface,
            surface_config,
            active_frame: None,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), JsValue> {
        self.active_frame = None;
        let w = width.max(1);
        let h = height.max(1);
        self.surface_config.width = w;
        self.surface_config.height = h;
        self.surface
            .configure(self.stream.device(), &self.surface_config);
        Ok(())
    }

    fn acquire_surface_texture(&self) -> Result<Option<wgpu::SurfaceTexture>, JsValue> {
        use wgpu::CurrentSurfaceTexture;
        match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(tex) | CurrentSurfaceTexture::Suboptimal(tex) => {
                Ok(Some(tex))
            }
            CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                self.surface
                    .configure(self.stream.device(), &self.surface_config);
                Ok(None)
            }
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => Ok(None),
            CurrentSurfaceTexture::Validation => {
                Err(js_err("WebGPU surface validation error while acquiring frame"))
            }
        }
    }

    /// Acquires the next swapchain frame and clears it to `(r, g, b, a)`. Returns `false` if the
    /// canvas was temporarily occluded/outdated.
    #[wasm_bindgen(js_name = beginFrame)]
    pub fn begin_frame(
        &mut self,
        r: Option<f32>,
        g: Option<f32>,
        b: Option<f32>,
        a: Option<f32>,
    ) -> Result<bool, JsValue> {
        self.active_frame = None;
        let Some(frame) = self.acquire_surface_texture()? else {
            return Ok(false);
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let rgba = [
            r.unwrap_or(0.02),
            g.unwrap_or(0.03),
            b.unwrap_or(0.06),
            a.unwrap_or(1.0),
        ];
        self.stream.with_encoder(|encoder| {
            let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("canvas_renderer:clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: rgba[0] as f64,
                            g: rgba[1] as f64,
                            b: rgba[2] as f64,
                            a: rgba[3] as f64,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        });
        self.active_frame = Some((frame, view));
        Ok(true)
    }

    /// Composites `renderer` into the active swapchain frame opened by `beginFrame()`.
    pub fn draw(&mut self, renderer: &mut WasmFieldRenderer) -> Result<(), JsValue> {
        let Some((_, view)) = self.active_frame.as_ref() else {
            return Err(js_err("draw() requires an active frame from beginFrame()"));
        };
        let spec = TextureSpec {
            width: self.surface_config.width,
            height: self.surface_config.height,
            format: self.surface_config.format,
        };
        self.field_data
            .render(&self.stream, &mut renderer.inner, (view, spec))
            .map_err(js_err)
    }

    /// Flushes the GPU stream and presents the active swapchain frame opened by `beginFrame()`.
    pub fn present(&mut self) -> Result<(), JsValue> {
        let Some((frame, _)) = self.active_frame.take() else {
            return Ok(());
        };
        self.stream.flush();
        self.stream.context().queue.present(frame);
        Ok(())
    }

    /// Convenience single-layer render: `beginFrame()`, `draw(renderer)`, `present()`.
    pub fn render(&mut self, renderer: &mut WasmFieldRenderer) -> Result<(), JsValue> {
        if self.begin_frame(None, None, None, None)? {
            self.draw(renderer)?;
            self.present()?;
        }
        Ok(())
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

    pub fn field(&self, name: &str) -> Option<WasmFieldSnapshot> {
        self.inner
            .fields
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, a)| {
                let shape: Vec<u32> = a.shape().iter().map(|&d| d as u32).collect();
                let values = a.as_standard_layout().iter().copied().collect();
                WasmFieldSnapshot {
                    step: self.inner.step,
                    shape,
                    values,
                }
            })
    }
}

/// Pipelined multi-channel GPU-to-CPU field streamer bound to `(FieldData, GpuStream)`.
#[wasm_bindgen(js_name = FieldStreamer)]
pub struct WasmFieldStreamer {
    inner: FieldStreamer,
}

#[wasm_bindgen(js_class = FieldStreamer)]
impl WasmFieldStreamer {
    #[wasm_bindgen(constructor)]
    pub fn new(
        field_data: &WasmFieldData,
        stream: &WasmGpuStream,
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
            inner: FieldStreamer::new(
                field_data.inner.clone(),
                stream.inner.clone(),
                cap,
                policy,
            ),
        })
    }

    #[wasm_bindgen(js_name = addSlice)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_slice(
        &mut self,
        name: &str,
        field: &str,
        axis: &str,
        index: usize,
        stride0: Option<usize>,
        stride1: Option<usize>,
    ) -> Result<usize, JsValue> {
        let target = parse_field_target(field)?;
        let ax = parse_axis(axis)?;
        let shape = self.inner.field_data().target_shape(target);
        let spec = StreamChannelSpec::slice(
            name,
            target,
            ax,
            index,
            [stride0.unwrap_or(1), stride1.unwrap_or(1)],
            shape,
        )
        .map_err(js_err)?;
        self.inner.add_channel(spec).map_err(js_err)
    }

    #[wasm_bindgen(js_name = addSubvolume)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_subvolume(
        &mut self,
        name: &str,
        field: &str,
        ox: usize,
        oy: usize,
        oz: usize,
        sx: Option<usize>,
        sy: Option<usize>,
        sz: Option<usize>,
        stride_x: Option<usize>,
        stride_y: Option<usize>,
        stride_z: Option<usize>,
    ) -> Result<usize, JsValue> {
        let target = parse_field_target(field)?;
        let size = match (sx, sy, sz) {
            (Some(x), Some(y), Some(z)) => Some(Vector3::new(x, y, z)),
            (None, None, None) => None,
            _ => {
                return Err(js_err(
                    "Provide either all three of (sx, sy, sz) or none",
                ));
            }
        };
        let shape = self.inner.field_data().target_shape(target);
        let spec = StreamChannelSpec::subvolume(
            name,
            target,
            Vector3::new(ox, oy, oz),
            size,
            Vector3::new(
                stride_x.unwrap_or(1),
                stride_y.unwrap_or(1),
                stride_z.unwrap_or(1),
            ),
            shape,
        )
        .map_err(js_err)?;
        self.inner.add_channel(spec).map_err(js_err)
    }

    #[wasm_bindgen(js_name = addField)]
    pub fn add_field(&mut self, name: &str, field: &str) -> Result<usize, JsValue> {
        let target = parse_field_target(field)?;
        let shape = self.inner.field_data().target_shape(target);
        let spec = StreamChannelSpec::full_field(name, target, shape).map_err(js_err)?;
        self.inner.add_channel(spec).map_err(js_err)
    }

    #[wasm_bindgen(js_name = clearChannels)]
    pub fn clear_channels(&mut self) {
        self.inner.clear_channels();
    }

    pub fn capture(&mut self) -> Result<bool, JsValue> {
        self.inner.capture().map_err(js_err)
    }

    #[wasm_bindgen(js_name = captureTicket)]
    pub fn capture_ticket(&mut self) -> Result<Option<Promise>, JsValue> {
        let pending = self.inner.capture_ticket().map_err(js_err)?;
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
