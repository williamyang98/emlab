//! Composable 3D ray-marched volume layer implementing [`ec_fdtd_3d::FieldRenderShader`].

use cgmath::Vector3;
use ec_fdtd_3d::{FdtdResult, FieldRenderShader, TextureSpec, grid::FieldData};
use gpu_common::memory::TrackedDevice as _;
use gpu_common::{
    GpuStream,
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref},
    primitives::{Axis3D, RGBA},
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
        shader_volume_render::{Params as VolumeRenderParams, RenderSettings, ShaderVolumeRender},
    },
};

struct VolumeLayerGpu {
    target_format: wgpu::TextureFormat,
    volume_texture: Option<wgpu::Texture>,
    volume_texture_view: Option<wgpu::TextureView>,
    volume_shape: Vector3<usize>,
    compute_volume_params: GpuBufferBinding<ComputeVolumeParams>,
    compute_edge_params: GpuBufferBinding<ComputeEdgeParams>,
    render_params: GpuBufferBinding<VolumeRenderParams>,
    shader_copy_volume: ComputeCopyToTexture3DVolume,
    shader_copy_edge: ComputeCopyToTexture3DEdge,
    shader_render_volume: ShaderVolumeRender,
}

impl VolumeLayerGpu {
    fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        Self {
            target_format,
            volume_texture: None,
            volume_texture_view: None,
            volume_shape: Vector3::new(0, 0, 0),
            compute_volume_params: GpuBufferBinding::new(
                device.clone(),
                Some("volume_layer:compute_volume_params"),
                Some(uniform_usage),
                None,
            ),
            compute_edge_params: GpuBufferBinding::new(
                device.clone(),
                Some("volume_layer:compute_edge_params"),
                Some(uniform_usage),
                None,
            ),
            render_params: GpuBufferBinding::new(
                device.clone(),
                Some("volume_layer:render_params"),
                Some(uniform_usage),
                None,
            ),
            shader_copy_volume: ComputeCopyToTexture3DVolume::new(device.clone()),
            shader_copy_edge: ComputeCopyToTexture3DEdge::new(device.clone()),
            shader_render_volume: ShaderVolumeRender::new(device, target_format),
        }
    }

    fn ensure_target_format_and_samples(
        &mut self,
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        self.shader_render_volume
            .set_target_format_and_samples(format, sample_count);
        self.target_format = format;
    }

    fn ensure_volume_texture(&mut self, device: &wgpu::Device, shape: Vector3<usize>) {
        if shape == self.volume_shape && self.volume_texture.is_some() {
            return;
        }
        let texture = device.tracked_texture(&wgpu::TextureDescriptor {
            label: Some("volume_layer:volume_texture"),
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
            label: Some("volume_layer:volume_texture_view"),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        self.volume_texture = Some(texture);
        self.volume_texture_view = Some(view);
        self.volume_shape = shape;
    }
}

/// Layer 1: 3D ray-marched FDTD field volume.
///
/// Implements [`FieldRenderShader`] directly so it can be passed standalone to
/// `sim.render(&mut volume_layer, &target)` or stacked inside [`super::SceneComposer`].
pub struct VolumeLayer {
    pub visible: bool,
    pub opacity: f32,
    /// When `Some(rgba)`, clears the target before drawing; when `None`, composites with
    /// premultiplied alpha over whatever is already in `target_view`.
    pub clear_color: Option<[f32; 4]>,
    pub camera: Camera3D,
    /// Where cells sit in the camera's world (synced by [`super::SceneComposer`]).
    pub frame: WorldFrame,
    pub quantity: Quantity,
    pub axis: Axis3D,
    pub scale_db: f32,
    pub density: f32,
    pub max_steps: Option<usize>,
    pub clip_min: [f32; 3],
    pub clip_max: [f32; 3],
    pub show_bounds: bool,
    pub background: [f32; 4],
    pub sample_count: u32,
    gpu: Option<VolumeLayerGpu>,
}

impl Default for VolumeLayer {
    fn default() -> Self {
        Self {
            visible: true,
            opacity: 1.0,
            clear_color: None,
            camera: Camera3D::default(),
            frame: WorldFrame::Cells,
            quantity: Quantity::Voltage,
            axis: Axis3D::Z,
            scale_db: 0.0,
            density: 0.1,
            max_steps: None,
            clip_min: [0.0, 0.0, 0.0],
            clip_max: [1.0, 1.0, 1.0],
            show_bounds: true,
            background: [0.02, 0.03, 0.06, 1.0],
            sample_count: 1,
            gpu: None,
        }
    }
}

impl FieldRenderShader for VolumeLayer {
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
            .get_or_insert_with(|| VolumeLayerGpu::new(device.clone(), spec.format));
        gpu.ensure_target_format_and_samples(spec.format, self.sample_count);

        let shape = field_data.grid_size;
        gpu.ensure_volume_texture(&device, shape);
        let volume_view = gpu.volume_texture_view.as_ref().unwrap();
        let grid_size = [shape.x, shape.y, shape.z];
        let topology = self.quantity.topology(self.axis);
        let scale = 10.0_f32.powf(self.scale_db / 20.0);

        if self.quantity.is_direct() {
            let data = self
                .quantity
                .direct_data(field_data, self.axis)
                .expect("quantity should use the direct component shader");
            gpu.shader_copy_volume.encode_pass(
                stream,
                volume_view,
                topology,
                &mut gpu.compute_volume_params,
                grid_size,
                data,
                scale,
            );
        } else {
            gpu.shader_copy_edge.encode_pass(
                stream,
                volume_view,
                topology,
                &mut gpu.compute_edge_params,
                grid_size,
                &field_data.current.as_vec_ref(),
                scale,
            );
        }

        let (position, forward, right, up) = self.frame.basis(&self.camera, shape);
        let (bounds_min, bounds_max) = self.frame.bounds(shape);
        let max_steps = self
            .max_steps
            .unwrap_or_else(|| (shape.x + shape.y + shape.z + 8).clamp(64, 4096))
            .clamp(16, 4096);
        let bg = self.clear_color.unwrap_or(self.background);
        let (vp_w, vp_h) = (spec.width.max(1), spec.height.max(1));
        let settings = RenderSettings {
            camera_position: position,
            camera_forward: forward,
            camera_right: right,
            camera_up: up,
            field_of_view: self.camera.fov_rad(),
            aspect_ratio: (vp_w as f32) / (vp_h as f32),
            grid_size: shape,
            bounds_min,
            bounds_max,
            metres: self.frame.is_metres(),
            max_steps,
            density: self.density.clamp(1e-4, 2.0),
            clip_min: Vector3::new(self.clip_min[0], self.clip_min[1], self.clip_min[2]),
            clip_max: Vector3::new(self.clip_max[0], self.clip_max[1], self.clip_max[2]),
            show_bounds: self.show_bounds,
            background: RGBA {
                r: bg[0],
                g: bg[1],
                b: bg[2],
                a: bg[3],
            },
            opacity: self.opacity.clamp(0.0, 1.0),
            transparent_background: self.clear_color.is_none(),
            axis_scale: self.camera.safe_axis_scale(),
        };
        let lines = &field_data.grid_lines;
        let prepared = gpu.shader_render_volume.prepare_draw_stream(
            stream,
            volume_view,
            [&lines.x.data, &lines.y.data, &lines.z.data],
            &mut gpu.render_params,
            settings,
        );

        let load_op = match self.clear_color {
            Some(c) => wgpu::LoadOp::Clear(wgpu::Color {
                r: c[0] as f64,
                g: c[1] as f64,
                b: c[2] as f64,
                a: c[3] as f64,
            }),
            None => wgpu::LoadOp::Load,
        };

        stream.with_encoder(|encoder| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("volume_layer:pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_op,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            prepared.draw(&mut pass);
        });
        Ok(())
    }
}
