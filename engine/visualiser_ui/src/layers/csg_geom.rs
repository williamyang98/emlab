//! Composable analytical CSG geometry layer (`CsgGeomLayer`).
//!
//! Renders an [`ec_fdtd_3d::ContinuousScene`] via a hybrid GPU rasterizer (tessellated primitives
//! + per-fragment AABB-culled boolean cuts + inverted cut-walls), either:
//! - Standalone onto any [`ec_fdtd_3d::RenderTarget`] (`render_to_target`),
//! - Inside an `egui_wgpu::Callback` (`prepare_draw_depth`), or
//! - As an [`ec_fdtd_3d::FieldRenderShader`] (`sim.render(&mut layer, &target)`).

use cgmath::Vector3;
use ec_fdtd_3d::{
    ContinuousScene, FdtdResult, FieldRenderShader, RenderTarget, TextureSpec, grid::FieldData,
};
use gpu_common::{
    GpuStream,
    memory::TrackedDevice as _,
    ndgpuarray::GpuBufferBinding,
};

use crate::{
    camera::Camera3D,
    scene_pack::{GpuCsgOp, GpuMaterialVisual, pack_csg_ops, pack_materials},
    shaders::{
        VIEW_DEPTH_FORMAT,
        shader_csg_raster::{
            CsgRasterMesh, CsgRenderSettings, PreparedCsgRasterDraw, RasterParams, ShaderCsgRaster,
            build_csg_raster_mesh,
        },
    },
};

struct CsgLayerGpu {
    target_format: wgpu::TextureFormat,
    params: GpuBufferBinding<RasterParams>,
    ops_buffer: wgpu::Buffer,
    materials_buffer: wgpu::Buffer,
    cut_lists_buffer: wgpu::Buffer,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    shader: ShaderCsgRaster,
    uploaded_generation: u64,
    uploaded_mesh_generation: u64,
    /// Lazily allocated depth texture for standalone renders (`render_standalone`).
    internal_depth: Option<(wgpu::TextureView, u32, u32)>,
}

impl CsgLayerGpu {
    #[track_caller]
    fn create_buffer<T: bytemuck::Pod>(
        device: &wgpu::Device,
        label: &str,
        usage: wgpu::BufferUsages,
        data: &[T],
    ) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let size = (bytes.len().max(std::mem::size_of::<T>()).max(16)) as u64;
        device.tracked_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn new(
        device: wgpu::Device,
        target_format: wgpu::TextureFormat,
        ops: &[GpuCsgOp],
        materials: &[GpuMaterialVisual],
        mesh: &CsgRasterMesh,
    ) -> Self {
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let params = GpuBufferBinding::new(
            device.clone(),
            Some("csg_layer:params"),
            Some(uniform_usage),
            None,
        );
        let ops_buffer =
            Self::create_buffer(&device, "csg_layer:ops", wgpu::BufferUsages::STORAGE, ops);
        let materials_buffer = Self::create_buffer(
            &device,
            "csg_layer:materials",
            wgpu::BufferUsages::STORAGE,
            materials,
        );
        let cut_lists_buffer = Self::create_buffer(
            &device,
            "csg_layer:cut_lists",
            wgpu::BufferUsages::STORAGE,
            &mesh.cut_lists,
        );
        let vertex_buffer = Self::create_buffer(
            &device,
            "csg_layer:vertices",
            wgpu::BufferUsages::VERTEX,
            &mesh.vertices,
        );
        let index_buffer = Self::create_buffer(
            &device,
            "csg_layer:indices",
            wgpu::BufferUsages::INDEX,
            &mesh.indices,
        );
        let shader = ShaderCsgRaster::new(device, target_format);
        Self {
            target_format,
            params,
            ops_buffer,
            materials_buffer,
            cut_lists_buffer,
            vertex_buffer,
            index_buffer,
            index_count: 0,
            shader,
            uploaded_generation: 0,
            uploaded_mesh_generation: 0,
            internal_depth: None,
        }
    }

    fn ensure_target_format_and_samples(
        &mut self,
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        self.shader
            .set_target_format_and_samples(format, sample_count);
        self.target_format = format;
    }

    fn ensure_internal_depth(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> &wgpu::TextureView {
        let w = width.max(1);
        let h = height.max(1);
        let needs_new = self
            .internal_depth
            .as_ref()
            .is_none_or(|(_, cw, ch)| *cw != w || *ch != h);
        if needs_new {
            let tex = device.tracked_texture(&wgpu::TextureDescriptor {
                label: Some("csg_layer:internal_depth"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: VIEW_DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.internal_depth = Some((view, w, h));
        }
        &self.internal_depth.as_ref().expect("created above").0
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ops: &[GpuCsgOp],
        materials: &[GpuMaterialVisual],
        mesh: &CsgRasterMesh,
        generation: u64,
        mesh_generation: u64,
    ) {
        if self.uploaded_generation != generation {
            let ops_bytes = bytemuck::cast_slice(ops);
            if ops_bytes.len() as u64 > self.ops_buffer.size() {
                self.ops_buffer =
                    Self::create_buffer(device, "csg_layer:ops", wgpu::BufferUsages::STORAGE, ops);
            }
            if !ops_bytes.is_empty() {
                queue.write_buffer(&self.ops_buffer, 0, ops_bytes);
            }

            let mat_bytes = bytemuck::cast_slice(materials);
            if mat_bytes.len() as u64 > self.materials_buffer.size() {
                self.materials_buffer = Self::create_buffer(
                    device,
                    "csg_layer:materials",
                    wgpu::BufferUsages::STORAGE,
                    materials,
                );
            }
            if !mat_bytes.is_empty() {
                queue.write_buffer(&self.materials_buffer, 0, mat_bytes);
            }
            self.uploaded_generation = generation;
        }

        if self.uploaded_mesh_generation != mesh_generation {
            let cut_bytes = bytemuck::cast_slice(&mesh.cut_lists);
            if cut_bytes.len() as u64 > self.cut_lists_buffer.size() {
                self.cut_lists_buffer = Self::create_buffer(
                    device,
                    "csg_layer:cut_lists",
                    wgpu::BufferUsages::STORAGE,
                    &mesh.cut_lists,
                );
            }
            if !cut_bytes.is_empty() {
                queue.write_buffer(&self.cut_lists_buffer, 0, cut_bytes);
            }

            let vert_bytes = bytemuck::cast_slice(&mesh.vertices);
            if vert_bytes.len() as u64 > self.vertex_buffer.size() {
                self.vertex_buffer = Self::create_buffer(
                    device,
                    "csg_layer:vertices",
                    wgpu::BufferUsages::VERTEX,
                    &mesh.vertices,
                );
            }
            if !vert_bytes.is_empty() {
                queue.write_buffer(&self.vertex_buffer, 0, vert_bytes);
            }

            let idx_bytes = bytemuck::cast_slice(&mesh.indices);
            if idx_bytes.len() as u64 > self.index_buffer.size() {
                self.index_buffer = Self::create_buffer(
                    device,
                    "csg_layer:indices",
                    wgpu::BufferUsages::INDEX,
                    &mesh.indices,
                );
            }
            if !idx_bytes.is_empty() {
                queue.write_buffer(&self.index_buffer, 0, idx_bytes);
            }
            self.index_count = mesh.indices.len() as u32;
            self.uploaded_mesh_generation = mesh_generation;
        }
    }
}

/// GPU hybrid CSG geometry rasterizer layer.
pub struct CsgGeomLayer {
    pub visible: bool,
    pub opacity: f32,
    pub clear_color: Option<[f32; 4]>,
    pub camera: Camera3D,
    pub clip_min: [f32; 3],
    pub clip_max: [f32; 3],
    pub background: [f32; 4],
    pub sample_count: u32,
    bounds_min: Vector3<f32>,
    bounds_max: Vector3<f32>,
    ops: Vec<GpuCsgOp>,
    materials: Vec<GpuMaterialVisual>,
    mesh: CsgRasterMesh,
    generation: u64,
    mesh_generation: u64,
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
            background: [0.06, 0.08, 0.11, 1.0],
            sample_count: 1,
            bounds_min: Vector3::new(0.0, 0.0, 0.0),
            bounds_max: Vector3::new(1.0, 1.0, 1.0),
            ops: Vec::new(),
            materials: Vec::new(),
            mesh: CsgRasterMesh::default(),
            generation: 1,
            mesh_generation: 1,
            gpu: None,
        }
    }
}

impl CsgGeomLayer {
    /// Updates the GPU CSG scene data, tessellated mesh, and physical bounding box (and optionally
    /// fits `camera`).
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
        self.mesh = build_csg_raster_mesh(scene, &self.ops, bounds_min, bounds_max);
        self.generation = self.generation.wrapping_add(1).max(1);
        self.mesh_generation = self.mesh_generation.wrapping_add(1).max(1);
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
        self.mesh = CsgRasterMesh::default();
        self.generation = self.generation.wrapping_add(1).max(1);
        self.mesh_generation = self.mesh_generation.wrapping_add(1).max(1);
    }

    /// Whether a scene is loaded.
    pub fn has_scene(&self) -> bool {
        !self.ops.is_empty()
    }

    /// Updates the GPU material palette (e.g. toggling category visibility or dielectric opacity)
    /// without rebuilding the tessellated mesh.
    pub fn set_material_visuals(&mut self, visuals: &[GpuMaterialVisual]) {
        if self.materials.as_slice() != visuals {
            self.materials.clear();
            self.materials.extend_from_slice(visuals);
            self.generation = self.generation.wrapping_add(1).max(1);
        }
    }

    /// Updates per-op `(opacity, flags, color_override)` overrides in place without rebuilding the
    /// tessellated mesh.
    pub fn set_op_overrides(&mut self, overrides: &[(f32, u32, [f32; 4])]) {
        let mut changed = false;
        for (op, &(opacity, flags, color_override)) in self.ops.iter_mut().zip(overrides.iter()) {
            let a = opacity.clamp(0.0, 1.0);
            let f = flags as f32;
            let col_changed = (0..4).any(|k| (op.color_override[k] - color_override[k]).abs() > 1e-4);
            if (op.origin[3] - a).abs() > 1e-5
                || (op.inv_rot_row0[3] - f).abs() > 1e-5
                || col_changed
            {
                op.origin[3] = a;
                op.inv_rot_row0[3] = f;
                op.color_override = color_override;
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
            opacity: self.opacity,
            depth_near: view.near,
            depth_far: view.far,
            axis_scale: view.axis_scale,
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
            let mut pass = super::gizmo::begin_depth_pass(
                encoder,
                "csg_geom_layer:depth_pass",
                target_view,
                depth_view,
            );
            draw.draw(&mut pass);
        });
    }

    /// Prepares a draw call suitable for recording inside a render pass with a `VIEW_DEPTH_FORMAT`
    /// depth attachment.
    pub fn prepare_draw_depth(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        aspect: f32,
    ) -> Option<PreparedCsgRasterDraw> {
        if !self.visible || self.opacity <= 0.0 || self.ops.is_empty() {
            return None;
        }
        let settings = self.build_settings(aspect);
        let gpu = self.gpu.get_or_insert_with(|| {
            CsgLayerGpu::new(
                device.clone(),
                target_format,
                &self.ops,
                &self.materials,
                &self.mesh,
            )
        });
        gpu.ensure_target_format_and_samples(target_format, self.sample_count);
        gpu.sync_buffers(
            device,
            queue,
            &self.ops,
            &self.materials,
            &self.mesh,
            self.generation,
            self.mesh_generation,
        );
        ShaderCsgRaster::write_params(&mut gpu.params, &settings);
        queue.write_buffer(
            &gpu.params.gpu.data,
            0,
            bytemuck::bytes_of(&gpu.params.cpu),
        );
        Some(gpu.shader.prepare(
            &gpu.params,
            &gpu.ops_buffer,
            &gpu.materials_buffer,
            &gpu.cut_lists_buffer,
            &gpu.vertex_buffer,
            &gpu.index_buffer,
            gpu.index_count,
        ))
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
            CsgLayerGpu::new(
                device.clone(),
                spec.format,
                &self.ops,
                &self.materials,
                &self.mesh,
            )
        });
        gpu.ensure_target_format_and_samples(spec.format, 1);
        gpu.sync_buffers(
            &device,
            &queue,
            &self.ops,
            &self.materials,
            &self.mesh,
            self.generation,
            self.mesh_generation,
        );
        ShaderCsgRaster::write_params(&mut gpu.params, &settings);
        gpu.params.stage_write(stream)?;
        let prepared = gpu.shader.prepare(
            &gpu.params,
            &gpu.ops_buffer,
            &gpu.materials_buffer,
            &gpu.cut_lists_buffer,
            &gpu.vertex_buffer,
            &gpu.index_buffer,
            gpu.index_count,
        );
        let depth_view = gpu.ensure_internal_depth(&device, spec.width, spec.height);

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
            let mut rp = gpu_common::profiler::begin_render_pass(
                encoder,
                wgpu::RenderPassDescriptor {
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
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                },
            );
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
