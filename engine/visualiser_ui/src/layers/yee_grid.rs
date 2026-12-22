//! Composable non-uniform Yee-grid DDA raystepping layer (`YeeGridLayer`).
//!
//! Renders a meshed [`ec_fdtd_3d::DiscreteScene`] directly on the GPU via exact rectilinear 3D DDA
//! traversal (showing exact variable `dx, dy, dz` cell boundaries, staircasing, translucent
//! dielectrics, and zero-thickness 2D PEC sheets).

use gpu_common::memory::TrackedDevice as _;
use cgmath::Vector3;
use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, FdtdResult, FieldRenderShader, MeshReport, RenderTarget,
    TextureSpec, grid::FieldData,
};
use gpu_common::{
    GpuStream,
    ndgpuarray::GpuBufferBinding,
    primitives::RGBA,
};

use crate::{
    camera::Camera3D,
    scene_pack::{GpuMaterialVisual, PackedYeeGrid, grid_bounds_f32, pack_materials, pack_yee_grid},
    shaders::shader_yee_dda::{
        Params as YeeDdaParams, PreparedYeeDdaDraw, ShaderYeeDda, YeeDdaRenderSettings,
    },
};

struct YeeGridLayerGpu {
    target_format: wgpu::TextureFormat,
    params: GpuBufferBinding<YeeDdaParams>,
    grid_lines_buffer: wgpu::Buffer,
    cell_data_buffer: wgpu::Buffer,
    materials_buffer: wgpu::Buffer,
    cell_colors_buffer: wgpu::Buffer,
    shader: ShaderYeeDda,
    uploaded_generation: u64,
}

impl YeeGridLayerGpu {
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
        packed: &PackedYeeGrid,
        materials: &[GpuMaterialVisual],
    ) -> Self {
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let params = GpuBufferBinding::new(
            device.clone(),
            Some("yee_grid_layer:params"),
            Some(uniform_usage),
            None,
        );
        let grid_lines_buffer =
            Self::create_storage_buffer(&device, "yee_grid_layer:grid_lines", &packed.grid_lines);
        let cell_data_buffer =
            Self::create_storage_buffer(&device, "yee_grid_layer:cell_data", &packed.cell_data);
        let materials_buffer =
            Self::create_storage_buffer(&device, "yee_grid_layer:materials", materials);
        let cell_colors_buffer =
            Self::create_storage_buffer::<u32>(&device, "yee_grid_layer:cell_colors", &[]);
        let shader = ShaderYeeDda::new(device, target_format);
        Self {
            target_format,
            params,
            grid_lines_buffer,
            cell_data_buffer,
            materials_buffer,
            cell_colors_buffer,
            shader,
            uploaded_generation: 0,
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

    fn sync_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        packed: &PackedYeeGrid,
        materials: &[GpuMaterialVisual],
        cell_colors: &[u32],
        generation: u64,
    ) {
        if self.uploaded_generation == generation {
            return;
        }
        let line_bytes = bytemuck::cast_slice(&packed.grid_lines);
        if line_bytes.len() as u64 > self.grid_lines_buffer.size() {
            self.grid_lines_buffer = Self::create_storage_buffer(
                device,
                "yee_grid_layer:grid_lines",
                &packed.grid_lines,
            );
        }
        if !line_bytes.is_empty() {
            queue.write_buffer(&self.grid_lines_buffer, 0, line_bytes);
        }

        let cell_bytes = bytemuck::cast_slice(&packed.cell_data);
        if cell_bytes.len() as u64 > self.cell_data_buffer.size() {
            self.cell_data_buffer =
                Self::create_storage_buffer(device, "yee_grid_layer:cell_data", &packed.cell_data);
        }
        if !cell_bytes.is_empty() {
            queue.write_buffer(&self.cell_data_buffer, 0, cell_bytes);
        }

        let mat_bytes = bytemuck::cast_slice(materials);
        if mat_bytes.len() as u64 > self.materials_buffer.size() {
            self.materials_buffer =
                Self::create_storage_buffer(device, "yee_grid_layer:materials", materials);
        }
        if !mat_bytes.is_empty() {
            queue.write_buffer(&self.materials_buffer, 0, mat_bytes);
        }

        let color_bytes = bytemuck::cast_slice(cell_colors);
        if color_bytes.len() as u64 > self.cell_colors_buffer.size() {
            self.cell_colors_buffer =
                Self::create_storage_buffer(device, "yee_grid_layer:cell_colors", cell_colors);
        }
        if !color_bytes.is_empty() {
            queue.write_buffer(&self.cell_colors_buffer, 0, color_bytes);
        }
        self.uploaded_generation = generation;
    }
}

/// GPU non-uniform Yee-grid DDA raystepping layer.
pub struct YeeGridLayer {
    pub visible: bool,
    pub opacity: f32,
    pub clear_color: Option<[f32; 4]>,
    pub camera: Camera3D,
    pub clip_min: [f32; 3],
    pub clip_max: [f32; 3],
    pub show_gridlines: bool,
    pub gridline_width: f32,
    pub background: [f32; 4],
    pub pec_color: [f32; 4],
    pub sample_count: u32,
    bounds_min: Vector3<f32>,
    bounds_max: Vector3<f32>,
    packed: PackedYeeGrid,
    materials: Vec<GpuMaterialVisual>,
    /// Packed RGBA8 per cell (`[k, j, i]` order) overriding material colours; empty = off.
    cell_colors: Vec<u32>,
    generation: u64,
    gpu: Option<YeeGridLayerGpu>,
}

impl Default for YeeGridLayer {
    fn default() -> Self {
        Self {
            visible: true,
            opacity: 1.0,
            clear_color: None,
            camera: Camera3D::default(),
            clip_min: [0.0, 0.0, 0.0],
            clip_max: [1.0, 1.0, 1.0],
            show_gridlines: true,
            gridline_width: 0.04,
            background: [0.06, 0.08, 0.11, 1.0],
            pec_color: [0.92, 0.64, 0.24, 1.0],
            sample_count: 1,
            bounds_min: Vector3::new(0.0, 0.0, 0.0),
            bounds_max: Vector3::new(1.0, 1.0, 1.0),
            packed: PackedYeeGrid::default(),
            materials: Vec::new(),
            cell_colors: Vec::new(),
            generation: 1,
            gpu: None,
        }
    }
}

impl YeeGridLayer {
    /// Updates the meshed Yee grid (from [`Mesher::mesh`](ec_fdtd_3d::Mesher::mesh)) and the
    /// scene's material palette (and optionally fits `camera`).
    pub fn set_mesh(
        &mut self,
        scene: &ContinuousScene,
        discrete: &DiscreteScene,
        report: &MeshReport,
        fit_camera: bool,
    ) {
        (self.bounds_min, self.bounds_max) = grid_bounds_f32(report);
        self.packed = pack_yee_grid(discrete, report);
        self.materials = pack_materials(scene);
        self.cell_colors.clear();
        self.generation = self.generation.wrapping_add(1).max(1);
        if fit_camera {
            self.camera = Camera3D::fit_to_physical_bounds(self.bounds_min, self.bounds_max);
        }
    }

    pub fn bounds(&self) -> (Vector3<f32>, Vector3<f32>) {
        (self.bounds_min, self.bounds_max)
    }

    /// Drops the mesh: the layer draws nothing until the next [`Self::set_mesh`].
    pub fn clear(&mut self) {
        self.packed = PackedYeeGrid::default();
        self.cell_colors.clear();
        self.generation = self.generation.wrapping_add(1).max(1);
    }

    /// Whether a mesh is loaded.
    pub fn has_mesh(&self) -> bool {
        !self.packed.cell_data.is_empty()
    }

    /// Updates the GPU material palette (e.g. toggling visibility or dielectric opacity)
    /// without re-uploading the Yee grid buffers.
    pub fn set_material_visuals(&mut self, visuals: &[GpuMaterialVisual]) {
        if self.materials.as_slice() != visuals {
            self.materials.clear();
            self.materials.extend_from_slice(visuals);
            self.generation = self.generation.wrapping_add(1).max(1);
        }
    }

    /// Colours volume cells individually (packed RGBA8, `r` in the low byte, one per cell in
    /// `[k, j, i]` order, as from [`pack_rgba8`]) instead of by material; `None` restores
    /// material colours. Pass `2 * N` entries to also colour zero-thickness PEC sheet faces from
    /// the second half `colors[N..2*N]`. Ignored if the length is neither `N` nor `2 * N`.
    pub fn set_cell_colors(&mut self, colors: Option<&[u32]>) {
        let n = (self.packed.size.x * self.packed.size.y * self.packed.size.z) as usize;
        let colors = colors
            .filter(|c| c.len() == n || c.len() == 2 * n)
            .unwrap_or(&[]);
        if self.cell_colors.as_slice() != colors {
            self.cell_colors.clear();
            self.cell_colors.extend_from_slice(colors);
            self.generation = self.generation.wrapping_add(1).max(1);
        }
    }

    /// Whether per-cell colours are active.
    pub fn uses_cell_colors(&self) -> bool {
        !self.cell_colors.is_empty()
    }

    /// The layer's camera as a physical pinhole view (rays, projection, depth) for `aspect`.
    pub fn physical_view(&self, aspect: f32) -> crate::camera::PhysicalView {
        self.camera
            .physical_view(self.bounds_min, self.bounds_max, aspect)
    }

    fn build_settings(&self, aspect: f32) -> YeeDdaRenderSettings {
        let view = self.physical_view(aspect);
        let (position, forward, right, up) = (view.position, view.forward, view.right, view.up);
        YeeDdaRenderSettings {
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
            grid_size: self.packed.size,
            x_offset: self.packed.x_offset,
            y_offset: self.packed.y_offset,
            z_offset: self.packed.z_offset,
            material_count: self.materials.len() as u32,
            show_gridlines: self.show_gridlines,
            gridline_width: self.gridline_width,
            background: RGBA {
                r: self.background[0],
                g: self.background[1],
                b: self.background[2],
                a: self.background[3],
            },
            pec_color: RGBA {
                r: self.pec_color[0],
                g: self.pec_color[1],
                b: self.pec_color[2],
                a: self.pec_color[3],
            },
            opacity: self.opacity,
            transparent_background: self.clear_color.is_none(),
            use_cell_colors: !self.cell_colors.is_empty(),
            use_pec_sheet_colors: {
                let n = (self.packed.size.x * self.packed.size.y * self.packed.size.z) as usize;
                n > 0 && self.cell_colors.len() == 2 * n
            },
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
            let mut pass =
                super::gizmo::begin_depth_pass(encoder, "yee_grid_layer:depth_pass", target_view, depth_view);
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
    ) -> Option<PreparedYeeDdaDraw> {
        let draw = self.prepare_draw(device, queue, target_format, aspect)?;
        Some(self.gpu.as_mut()?.shader.with_depth(draw))
    }

    pub fn prepare_draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        aspect: f32,
    ) -> Option<PreparedYeeDdaDraw> {
        if !self.visible || self.opacity <= 0.0 || self.packed.cell_data.is_empty() {
            return None;
        }
        let settings = self.build_settings(aspect);
        let gpu = self.gpu.get_or_insert_with(|| {
            YeeGridLayerGpu::new(device.clone(), target_format, &self.packed, &self.materials)
        });
        gpu.ensure_target_format_and_samples(target_format, self.sample_count);
        gpu.sync_buffers(
            device,
            queue,
            &self.packed,
            &self.materials,
            &self.cell_colors,
            self.generation,
        );
        ShaderYeeDda::write_params(&mut gpu.params, &settings);
        queue.write_buffer(&gpu.params.gpu.data, 0, bytemuck::bytes_of(&gpu.params.cpu));
        Some(gpu.shader.prepare(
            &gpu.params,
            &gpu.grid_lines_buffer,
            &gpu.cell_data_buffer,
            &gpu.materials_buffer,
            &gpu.cell_colors_buffer,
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
            YeeGridLayerGpu::new(device.clone(), spec.format, &self.packed, &self.materials)
        });
        gpu.ensure_target_format_and_samples(spec.format, 1);
        gpu.sync_buffers(
            &device,
            &queue,
            &self.packed,
            &self.materials,
            &self.cell_colors,
            self.generation,
        );
        ShaderYeeDda::write_params(&mut gpu.params, &settings);
        gpu.params.stage_write(stream)?;
        let prepared = gpu.shader.prepare(
            &gpu.params,
            &gpu.grid_lines_buffer,
            &gpu.cell_data_buffer,
            &gpu.materials_buffer,
            &gpu.cell_colors_buffer,
        );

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
                    label: Some("yee_grid_layer:render_pass"),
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

impl FieldRenderShader for YeeGridLayer {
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

/// Packs a straight RGBA colour in `[0, 1]` into the `u32` layout `YeeGridLayer::set_cell_colors`
/// expects (`unpack4x8unorm` in WGSL).
pub fn pack_rgba8(c: [f32; 4]) -> u32 {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
    b(c[0]) | (b(c[1]) << 8) | (b(c[2]) << 16) | (b(c[3]) << 24)
}
