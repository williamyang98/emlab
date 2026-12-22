//! Composable 3D X-ray slice layer implementing [`ec_fdtd_3d::FieldRenderShader`].

use cgmath::{InnerSpace, Vector3};
use ec_fdtd_3d::{FdtdResult, FieldRenderShader, TextureSpec, grid::FieldData};
use gpu_common::memory::TrackedDevice as _;
use gpu_common::{
    GpuStream,
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref},
    primitives::Axis3D,
};

use crate::{
    camera::Camera3D,
    frame::WorldFrame,
    layers::Quantity,
    shaders::{
        compute_copy_to_texture_3d_edge::{
            ComputeCopyToTexture3DEdge, Params as ComputeEdgeParams,
        },
        compute_copy_to_texture_3d_volume::{
            ComputeCopyToTexture3DVolume, Params as ComputeVolumeParams,
        },
        shader_slice_3d::{ShaderSlice3D, Slice3DUniforms},
    },
    ui::theme::ViewportPalette,
};

struct Slice3DGpu {
    shader_slice: ShaderSlice3D,
    uniforms: GpuBufferBinding<Slice3DUniforms>,
    volume_texture: Option<wgpu::Texture>,
    volume_texture_view: Option<wgpu::TextureView>,
    volume_shape: Vector3<usize>,
    compute_volume_params: GpuBufferBinding<ComputeVolumeParams>,
    compute_edge_params: GpuBufferBinding<ComputeEdgeParams>,
    shader_copy_volume: ComputeCopyToTexture3DVolume,
    shader_copy_edge: ComputeCopyToTexture3DEdge,
}

impl Slice3DGpu {
    fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        Self {
            shader_slice: ShaderSlice3D::new(device.clone(), target_format),
            uniforms: GpuBufferBinding::new(
                device.clone(),
                Some("slice_3d_layer:uniforms"),
                Some(uniform_usage),
                None,
            ),
            volume_texture: None,
            volume_texture_view: None,
            volume_shape: Vector3::new(0, 0, 0),
            compute_volume_params: GpuBufferBinding::new(
                device.clone(),
                Some("slice_3d_layer:compute_volume_params"),
                Some(uniform_usage),
                None,
            ),
            compute_edge_params: GpuBufferBinding::new(
                device.clone(),
                Some("slice_3d_layer:compute_edge_params"),
                Some(uniform_usage),
                None,
            ),
            shader_copy_volume: ComputeCopyToTexture3DVolume::new(device.clone()),
            shader_copy_edge: ComputeCopyToTexture3DEdge::new(device),
        }
    }

    fn ensure_volume_texture(&mut self, device: &wgpu::Device, shape: Vector3<usize>) {
        if shape == self.volume_shape && self.volume_texture.is_some() {
            return;
        }
        let texture = device.tracked_texture(&wgpu::TextureDescriptor {
            label: Some("slice_3d_layer:volume_texture"),
            size: wgpu::Extent3d {
                width: shape.x as u32,
                height: shape.y as u32,
                depth_or_array_layers: shape.z as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("slice_3d_layer:volume_texture_view"),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        self.volume_texture = Some(texture);
        self.volume_texture_view = Some(view);
        self.volume_shape = shape;
    }
}

/// Layer 2: 2D X-ray field slice rendered as an axis-aligned 3D plane inside the 3D scene.
pub struct Slice3DLayer {
    pub visible: bool,
    pub opacity: f32,
    pub clear_color: Option<[f32; 4]>,
    pub camera: Camera3D,
    /// Where cells sit in the camera's world (synced by [`super::SceneComposer`]).
    pub frame: WorldFrame,
    pub slice_axis: Axis3D,
    pub slice_index: usize,
    pub quantity: Quantity,
    pub field_axis: Axis3D,
    pub scale_db: f32,
    pub xray_transparency: bool,
    pub show_border: bool,
    /// Neutral, material and border colours (synced by [`super::SceneComposer`]).
    pub viewport: ViewportPalette,
    pub sample_count: u32,
    gpu: Option<Slice3DGpu>,
}

impl Default for Slice3DLayer {
    fn default() -> Self {
        Self {
            visible: false,
            opacity: 0.75,
            clear_color: None,
            camera: Camera3D::default(),
            frame: WorldFrame::Cells,
            slice_axis: Axis3D::Z,
            slice_index: 0,
            quantity: Quantity::Voltage,
            field_axis: Axis3D::Z,
            scale_db: 0.0,
            xray_transparency: true,
            show_border: true,
            viewport: ViewportPalette::DARK,
            sample_count: 1,
            gpu: None,
        }
    }
}

impl FieldRenderShader for Slice3DLayer {
    fn encode_render(
        &mut self,
        stream: &GpuStream,
        field_data: &FieldData,
        target_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) -> FdtdResult<()> {
        if !self.visible || self.opacity <= 1e-4 {
            return Ok(());
        }

        let device = stream.device().clone();
        let gpu = self
            .gpu
            .get_or_insert_with(|| Slice3DGpu::new(device.clone(), spec.format));
        gpu.shader_slice
            .set_target_format_and_samples(spec.format, self.sample_count);

        let shape = field_data.grid_size;
        let grid_size = [shape.x, shape.y, shape.z];
        let (nx, ny, nz) = (shape.x as f32, shape.y as f32, shape.z as f32);
        let (tex_shape, offset, origin, u_vec, v_vec, axis_id) = match self.slice_axis {
            Axis3D::X => {
                let idx = self.slice_index.min(shape.x.saturating_sub(1));
                let s = (idx as f32) + 0.5;
                (
                    Vector3::new(1, shape.y, shape.z),
                    [idx, 0, 0],
                    [s, 0.0, 0.0],
                    [0.0, ny, 0.0],
                    [0.0, 0.0, nz],
                    0.0,
                )
            }
            Axis3D::Y => {
                let idx = self.slice_index.min(shape.y.saturating_sub(1));
                let s = (idx as f32) + 0.5;
                (
                    Vector3::new(shape.x, 1, shape.z),
                    [0, idx, 0],
                    [0.0, s, 0.0],
                    [nx, 0.0, 0.0],
                    [0.0, 0.0, nz],
                    1.0,
                )
            }
            Axis3D::Z => {
                let idx = self.slice_index.min(shape.z.saturating_sub(1));
                let s = (idx as f32) + 0.5;
                (
                    Vector3::new(shape.x, shape.y, 1),
                    [0, 0, idx],
                    [0.0, 0.0, s],
                    [nx, 0.0, 0.0],
                    [0.0, ny, 0.0],
                    2.0,
                )
            }
        };

        // Only allocate and copy the single 1-voxel-thick active slice (N× less VRAM & bandwidth).
        gpu.ensure_volume_texture(&device, tex_shape);
        let volume_view = gpu.volume_texture_view.as_ref().unwrap();
        let dispatch_size = [tex_shape.x, tex_shape.y, tex_shape.z];
        let topology = self.quantity.topology(self.field_axis);
        let scale = 10.0_f32.powf(self.scale_db / 20.0);

        if self.quantity.is_direct() {
            let data = self
                .quantity
                .direct_data(field_data, self.field_axis)
                .expect("quantity should use direct component copy");
            gpu.shader_copy_volume.encode_pass_subvolume(
                stream,
                volume_view,
                topology,
                &mut gpu.compute_volume_params,
                grid_size,
                offset,
                dispatch_size,
                data,
                scale,
            );
        } else {
            gpu.shader_copy_edge.encode_pass_subvolume(
                stream,
                volume_view,
                topology,
                &mut gpu.compute_edge_params,
                grid_size,
                offset,
                dispatch_size,
                &field_data.current.as_vec_ref(),
                scale,
            );
        }

        let slice_norm = 0.5_f32;

        // The quad in world units: cell centres of the slice plane, spanning the grid.
        let to_world = |p: [f32; 3]| self.frame.to_world(Vector3::new(p[0], p[1], p[2]));
        let corner = to_world(origin);
        let along = |v: [f32; 3]| {
            let w = to_world([origin[0] + v[0], origin[1] + v[1], origin[2] + v[2]]) - corner;
            [w.x, w.y, w.z]
        };
        let (u_vec, v_vec) = (along(u_vec), along(v_vec));
        let origin = [corner.x, corner.y, corner.z];

        let aspect = (spec.width.max(1) as f32) / (spec.height.max(1) as f32);
        let (lo, hi) = self.frame.bounds(shape);
        let extent = (hi - lo).magnitude();
        // Clip planes in world units; `unit` is 1 in cells.
        let unit = self.frame.cell_scale(shape);
        let distance = self.camera.distance * self.frame.camera_scale(shape);
        let near = (distance * 0.01).max(0.05 * unit);
        let far = (distance + extent.max(unit) * 4.0).max(near + 10.0 * unit);
        let vp = self.frame.view_proj(&self.camera, shape, aspect, near, far);

        let is_material = matches!(
            self.quantity,
            Quantity::EpsilonR | Quantity::SigmaK | Quantity::MuR
        );

        gpu.uniforms.cpu = Slice3DUniforms {
            view_proj: vp.into(),
            origin_and_slice: [origin[0], origin[1], origin[2], slice_norm],
            u_vec_and_axis: [u_vec[0], u_vec[1], u_vec[2], axis_id],
            v_vec_and_opacity: [v_vec[0], v_vec[1], v_vec[2], self.opacity.clamp(0.0, 1.0)],
            flags: [
                if self.xray_transparency { 1.0 } else { 0.0 },
                if self.show_border { 1.0 } else { 0.0 },
                if is_material { 1.0 } else { 0.0 },
                if self.frame.is_metres() { 1.0 } else { 0.0 },
            ],
            neutral: self.viewport.slice_neutral,
            material_low: self.viewport.slice_material_low,
            material_high: self.viewport.slice_material_high,
            border: self.viewport.slice_border,
        };

        let load_op = match self.clear_color {
            Some(c) => wgpu::LoadOp::Clear(wgpu::Color {
                r: c[0] as f64,
                g: c[1] as f64,
                b: c[2] as f64,
                a: c[3] as f64,
            }),
            None => wgpu::LoadOp::Load,
        };

        let lines = &field_data.grid_lines;
        gpu.shader_slice.encode_pass_stream(
            stream,
            &mut gpu.uniforms,
            volume_view,
            [&lines.x.data, &lines.y.data, &lines.z.data],
            target_view,
            load_op,
        );
        Ok(())
    }
}
