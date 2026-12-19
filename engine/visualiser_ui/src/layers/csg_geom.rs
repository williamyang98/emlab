//! Composable analytical CSG raymarching layer (`CsgGeomLayer`).
//!
//! Renders an [`ec_fdtd_3d::ContinuousScene`] directly on the GPU via sphere tracing, either:
//! - Standalone onto any [`ec_fdtd_3d::RenderTarget`] (`render_to_target`),
//! - Inside an `egui_wgpu::Callback` (`prepare_draw`), or
//! - As an [`ec_fdtd_3d::FieldRenderShader`] (`sim.render(&mut layer, &target)`).

use gpu_common::memory::TrackedDevice as _;
use cgmath::Vector3;
use ec_fdtd_3d::{
    ContinuousScene, FdtdResult, FieldRenderShader, RenderTarget, TextureSpec, grid::FieldData,
};
use gpu_common::{
    GpuStream,
    ndgpuarray::GpuBufferBinding,
    primitives::RGBA,
};

use crate::{
    camera::Camera3D,
    scene_pack::{GpuCsgOp, GpuMaterialVisual, pack_csg_ops, pack_materials},
    shaders::shader_csg_raymarch::{
        CsgRenderSettings, Params as CsgParams, PreparedCsgDraw, ShaderCsgRaymarch,
    },
};

struct CsgLayerGpu {
    target_format: wgpu::TextureFormat,
    params: GpuBufferBinding<CsgParams>,
    ops_buffer: wgpu::Buffer,
    materials_buffer: wgpu::Buffer,
    shader: ShaderCsgRaymarch,
    uploaded_generation: u64,
}

impl CsgLayerGpu {
    #[track_caller]
    fn create_storage_buffer<T: bytemuck::Pod>(
        device: &wgpu::Device,
        label: &str,
        data: &[T],
    ) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let size = (bytes.len().max(std::mem::size_of::<T>()).max(16)) as u64;
        device.tracked_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn new(
        device: wgpu::Device,
        target_format: wgpu::TextureFormat,
        ops: &[GpuCsgOp],
        materials: &[GpuMaterialVisual],
    ) -> Self {
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let params = GpuBufferBinding::new(
            device.clone(),
            Some("csg_layer:params"),
            Some(uniform_usage),
            None,
        );
        let ops_buffer = Self::create_storage_buffer(&device, "csg_layer:ops", ops);
        let materials_buffer =
            Self::create_storage_buffer(&device, "csg_layer:materials", materials);
        let shader = ShaderCsgRaymarch::new(device, target_format);
        Self {
            target_format,
            params,
            ops_buffer,
            materials_buffer,
            shader,
            uploaded_generation: 0,
        }
    }

    fn ensure_target_format(&mut self, format: wgpu::TextureFormat) {
        if self.target_format != format {
            self.shader.set_target_format(format);
            self.target_format = format;
        }
    }

    fn sync_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ops: &[GpuCsgOp],
        materials: &[GpuMaterialVisual],
        generation: u64,
    ) {
        if self.uploaded_generation == generation {
            return;
        }
        let ops_bytes = bytemuck::cast_slice(ops);
        if ops_bytes.len() as u64 > self.ops_buffer.size() {
            self.ops_buffer = Self::create_storage_buffer(device, "csg_layer:ops", ops);
        }
        if !ops_bytes.is_empty() {
            queue.write_buffer(&self.ops_buffer, 0, ops_bytes);
        }

        let mat_bytes = bytemuck::cast_slice(materials);
        if mat_bytes.len() as u64 > self.materials_buffer.size() {
            self.materials_buffer =
                Self::create_storage_buffer(device, "csg_layer:materials", materials);
        }
        if !mat_bytes.is_empty() {
            queue.write_buffer(&self.materials_buffer, 0, mat_bytes);
        }
        self.uploaded_generation = generation;
    }
}

/// GPU analytical CSG geometry raymarcher layer.
pub struct CsgGeomLayer {
    pub visible: bool,
    pub opacity: f32,
    pub clear_color: Option<[f32; 4]>,
    pub camera: Camera3D,
    pub clip_min: [f32; 3],
    pub clip_max: [f32; 3],
    pub max_steps: u32,
    pub background: [f32; 4],
    bounds_min: Vector3<f32>,
    bounds_max: Vector3<f32>,
    ops: Vec<GpuCsgOp>,
    materials: Vec<GpuMaterialVisual>,
    generation: u64,
    gpu: Option<CsgLayerGpu>,
}

impl Default for CsgGeomLayer {
    fn default() -> Self {
        Self {
            visible: true,
            opacity: 1.0,
            clear_color: None,
            camera: Camera3D::default(),
            clip_min: [0.0, 0.0, 0.0],
            clip_max: [1.0, 1.0, 1.0],
            max_steps: 128,
            background: [0.06, 0.08, 0.11, 1.0],
            bounds_min: Vector3::new(0.0, 0.0, 0.0),
            bounds_max: Vector3::new(1.0, 1.0, 1.0),
            ops: Vec::new(),
            materials: Vec::new(),
            generation: 1,
            gpu: None,
        }
    }
}

impl CsgGeomLayer {
    /// Updates the GPU CSG scene data and physical bounding box (and optionally fits `camera`).
    pub fn set_scene(
        &mut self,
        scene: &ContinuousScene,
        bounds_min: Vector3<f32>,
        bounds_max: Vector3<f32>,
        fit_camera: bool,
    ) {
        self.ops = pack_csg_ops(scene);
        self.materials = pack_materials(scene);
        self.bounds_min = bounds_min;
        self.bounds_max = bounds_max;
        self.generation = self.generation.wrapping_add(1).max(1);
        if fit_camera {
            self.camera = Camera3D::fit_to_physical_bounds(bounds_min, bounds_max);
        }
    }

    pub fn bounds(&self) -> (Vector3<f32>, Vector3<f32>) {
        (self.bounds_min, self.bounds_max)
    }

    /// Drops the scene: the layer draws nothing until the next [`Self::set_scene`].
    pub fn clear(&mut self) {
        self.ops.clear();
        self.generation = self.generation.wrapping_add(1).max(1);
    }

    /// Whether a scene is loaded.
    pub fn has_scene(&self) -> bool {
        !self.ops.is_empty()
    }

    /// Updates the GPU material palette (e.g. toggling category visibility or dielectric opacity)
    /// without re-packing geometry ops.
    pub fn set_material_visuals(&mut self, visuals: &[GpuMaterialVisual]) {
        if self.materials.as_slice() != visuals {
            self.materials.clear();
            self.materials.extend_from_slice(visuals);
            self.generation = self.generation.wrapping_add(1).max(1);
        }
    }

    /// Updates per-op `(opacity, flags)` overrides (`origin[3]` and `inv_rot_row0[3]`) in place
    /// without re-packing geometry transforms.
    pub fn set_op_overrides(&mut self, overrides: &[(f32, u32)]) {
        let mut changed = false;
        for (op, &(opacity, flags)) in self.ops.iter_mut().zip(overrides.iter()) {
            let a = opacity.clamp(0.0, 1.0);
            let f = flags as f32;
            if (op.origin[3] - a).abs() > 1e-5 || (op.inv_rot_row0[3] - f).abs() > 1e-5 {
                op.origin[3] = a;
                op.inv_rot_row0[3] = f;
                changed = true;
            }
        }
        if changed {
            self.generation = self.generation.wrapping_add(1).max(1);
        }
    }

    /// The layer's camera as a physical pinhole view (rays, projection, depth) for `aspect`.
    pub fn physical_view(&self, aspect: f32) -> crate::camera::PhysicalView {
        self.camera
            .physical_view(self.bounds_min, self.bounds_max, aspect)
    }

    fn build_settings(&self, aspect: f32) -> CsgRenderSettings {
        let view = self.physical_view(aspect);
        let (position, forward, right, up) = (view.position, view.forward, view.right, view.up);
        CsgRenderSettings {
            camera_position: position,
            camera_forward: forward,
            camera_right: right,
            camera_up: up,
            field_of_view: self.camera.fov_rad(),
            aspect_ratio: aspect.max(1e-3),
            bounds_min: self.bounds_min,
            bounds_max: self.bounds_max,
            clip_min: Vector3::new(self.clip_min[0], self.clip_min[1], self.clip_min[2]),
            clip_max: Vector3::new(self.clip_max[0], self.clip_max[1], self.clip_max[2]),
            op_count: self.ops.len() as u32,
            material_count: self.materials.len() as u32,
            max_steps: self.max_steps,
            background: RGBA {
                r: self.background[0],
                g: self.background[1],
                b: self.background[2],
                a: self.background[3],
            },
            opacity: self.opacity,
            transparent_background: self.clear_color.is_none(),
            depth_near: view.near,
            depth_far: view.far,
        }
    }

    /// Records the layer over `target_view` while writing its surface depth into `depth_view` (a
    /// `VIEW_DEPTH_FORMAT` texture of the same size), for gizmos drawn afterwards.
    pub fn encode_with_depth(
        &mut self,
        stream: &GpuStream,
        target_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) {
        let aspect = spec.width.max(1) as f32 / spec.height.max(1) as f32;
        let Some(draw) =
            self.prepare_draw_depth(stream.device(), stream.queue(), spec.format, aspect)
        else {
            return;
        };
        stream.with_encoder(|encoder| {
            let mut pass =
                super::gizmo::begin_depth_pass(encoder, "csg_geom_layer:depth_pass", target_view, depth_view);
            draw.draw(&mut pass);
        });
    }

    /// Prepares a draw call suitable for recording inside an `egui_wgpu::Callback` render pass.
    /// Like [`prepare_draw`](Self::prepare_draw), on the depth-writing pipeline: for passes with
    /// a `VIEW_DEPTH_FORMAT` depth attachment that gizmos and other geometry then test against.
    pub fn prepare_draw_depth(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        aspect: f32,
    ) -> Option<PreparedCsgDraw> {
        let draw = self.prepare_draw(device, queue, target_format, aspect)?;
        Some(self.gpu.as_mut()?.shader.with_depth(draw))
    }

    pub fn prepare_draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        aspect: f32,
    ) -> Option<PreparedCsgDraw> {
        if !self.visible || self.opacity <= 0.0 || self.ops.is_empty() {
            return None;
        }
        let settings = self.build_settings(aspect);
        let gpu = self.gpu.get_or_insert_with(|| {
            CsgLayerGpu::new(device.clone(), target_format, &self.ops, &self.materials)
        });
        gpu.ensure_target_format(target_format);
        gpu.sync_buffers(device, queue, &self.ops, &self.materials, self.generation);
        ShaderCsgRaymarch::write_params(&mut gpu.params, &settings);
        queue.write_buffer(&gpu.params.gpu.data, 0, bytemuck::bytes_of(&gpu.params.cpu));
        Some(
            gpu.shader
                .prepare(&gpu.params, &gpu.ops_buffer, &gpu.materials_buffer),
        )
    }

    /// Renders directly into `target_view` on `stream` without requiring an FDTD `Simulation`.
    pub fn render_standalone(
        &mut self,
        stream: &GpuStream,
        target_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) -> FdtdResult<()> {
        if !self.visible || self.opacity <= 0.0 {
            return Ok(());
        }
        let aspect = (spec.width as f32) / (spec.height.max(1) as f32);
        let settings = self.build_settings(aspect);
        let device = stream.device().clone();
        let queue = stream.queue().clone();
        let gpu = self.gpu.get_or_insert_with(|| {
            CsgLayerGpu::new(device.clone(), spec.format, &self.ops, &self.materials)
        });
        gpu.ensure_target_format(spec.format);
        gpu.sync_buffers(&device, &queue, &self.ops, &self.materials, self.generation);
        ShaderCsgRaymarch::write_params(&mut gpu.params, &settings);
        gpu.params.stage_write(stream)?;
        let prepared = gpu
            .shader
            .prepare(&gpu.params, &gpu.ops_buffer, &gpu.materials_buffer);

        let load = match self.clear_color {
            Some([r, g, b, a]) => wgpu::LoadOp::Clear(wgpu::Color {
                r: r as f64,
                g: g as f64,
                b: b as f64,
                a: a as f64,
            }),
            None => wgpu::LoadOp::Load,
        };
        stream.with_encoder(|encoder| {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("csg_geom_layer:render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            prepared.draw(&mut rp);
        });
        Ok(())
    }

    /// Convenience wrapper rendering directly to an [`ec_fdtd_3d::RenderTarget`].
    pub fn render_to_target(
        &mut self,
        stream: &GpuStream,
        target: &RenderTarget,
    ) -> FdtdResult<()> {
        self.render_standalone(stream, target.view(), target.spec())
    }
}

impl FieldRenderShader for CsgGeomLayer {
    fn encode_render(
        &mut self,
        stream: &GpuStream,
        _field_data: &FieldData,
        target_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) -> FdtdResult<()> {
        self.render_standalone(stream, target_view, spec)
    }
}
