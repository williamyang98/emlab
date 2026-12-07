//! Composable 3D X-ray slice layer implementing [`ec_fdtd_3d::FieldRenderShader`].

use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use ec_fdtd_3d::{FdtdResult, FieldRenderShader, TextureSpec, grid::FieldData};
use gpu_common::{
    GpuStream,
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref},
    primitives::Axis3D,
};

use crate::{
    camera::Camera3D,
    ec_fdtd_3d_viewer::Quantity,
    shaders::{
        compute_copy_to_texture_3d_edge::{
            ComputeCopyToTexture3DEdge, Params as ComputeEdgeParams,
        },
        compute_copy_to_texture_3d_volume::{
            ComputeCopyToTexture3DVolume, Params as ComputeVolumeParams,
        },
    },
};

const SLICE_3D_WGSL: &str = include_str!("../../shaders/shader_slice_3d.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Slice3DUniforms {
    view_proj: [[f32; 4]; 4],
    origin_and_slice: [f32; 4],
    u_vec_and_axis: [f32; 4],
    v_vec_and_opacity: [f32; 4],
    flags: [f32; 4],
}

struct Slice3DGpu {
    target_format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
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
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader_slice_3d"),
            source: wgpu::ShaderSource::Wgsl(SLICE_3D_WGSL.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("slice_3d:bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline = Self::create_pipeline(&device, &shader, &bind_group_layout, target_format);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("slice_3d:sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        Self {
            target_format,
            pipeline,
            bind_group_layout,
            sampler,
            uniforms: GpuBufferBinding::new(
                device.clone(),
                Some("slice_3d:uniforms"),
                Some(uniform_usage),
                None,
            ),
            volume_texture: None,
            volume_texture_view: None,
            volume_shape: Vector3::new(0, 0, 0),
            compute_volume_params: GpuBufferBinding::new(
                device.clone(),
                Some("slice_3d:compute_volume_params"),
                Some(uniform_usage),
                None,
            ),
            compute_edge_params: GpuBufferBinding::new(
                device.clone(),
                Some("slice_3d:compute_edge_params"),
                Some(uniform_usage),
                None,
            ),
            shader_copy_volume: ComputeCopyToTexture3DVolume::new(device.clone()),
            shader_copy_edge: ComputeCopyToTexture3DEdge::new(device),
        }
    }

    fn create_pipeline(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        bgl: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("slice_3d:layout"),
            bind_group_layouts: &[Some(bgl)],
            immediate_size: 0,
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("slice_3d:pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_slice"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_slice"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    fn ensure_target_format(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.target_format != format {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("shader_slice_3d"),
                source: wgpu::ShaderSource::Wgsl(SLICE_3D_WGSL.into()),
            });
            self.pipeline = Self::create_pipeline(device, &shader, &self.bind_group_layout, format);
            self.target_format = format;
        }
    }

    fn ensure_volume_texture(&mut self, device: &wgpu::Device, shape: Vector3<usize>) {
        if shape == self.volume_shape && self.volume_texture.is_some() {
            return;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("slice_3d:volume_texture"),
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
            label: Some("slice_3d:volume_texture_view"),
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
    pub slice_axis: Axis3D,
    pub slice_index: usize,
    pub quantity: Quantity,
    pub field_axis: Axis3D,
    pub scale_db: f32,
    pub xray_transparency: bool,
    pub show_border: bool,
    gpu: Option<Slice3DGpu>,
}

impl Default for Slice3DLayer {
    fn default() -> Self {
        Self {
            visible: false,
            opacity: 0.75,
            clear_color: None,
            camera: Camera3D::default(),
            slice_axis: Axis3D::Z,
            slice_index: 0,
            quantity: Quantity::Voltage,
            field_axis: Axis3D::Z,
            scale_db: 0.0,
            xray_transparency: true,
            show_border: true,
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
        gpu.ensure_target_format(&device, spec.format);

        let shape = field_data.grid_size;
        gpu.ensure_volume_texture(&device, shape);
        let volume_view = gpu.volume_texture_view.as_ref().unwrap();
        let grid_size = [shape.x, shape.y, shape.z];
        let topology = self.quantity.topology(self.field_axis);
        let scale = 10.0_f32.powf(self.scale_db / 20.0);

        if self.quantity.is_direct() {
            let data = self
                .quantity
                .direct_data(field_data, self.field_axis)
                .expect("quantity should use direct component copy");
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

        let (nx, ny, nz) = (shape.x as f32, shape.y as f32, shape.z as f32);
        let (origin, u_vec, v_vec, slice_norm, axis_id) = match self.slice_axis {
            Axis3D::X => {
                let idx = self.slice_index.min(shape.x.saturating_sub(1)) as f32;
                let s = idx + 0.5;
                ([s, 0.0, 0.0], [0.0, ny, 0.0], [0.0, 0.0, nz], s / nx.max(1.0), 0.0)
            }
            Axis3D::Y => {
                let idx = self.slice_index.min(shape.y.saturating_sub(1)) as f32;
                let s = idx + 0.5;
                ([0.0, s, 0.0], [nx, 0.0, 0.0], [0.0, 0.0, nz], s / ny.max(1.0), 1.0)
            }
            Axis3D::Z => {
                let idx = self.slice_index.min(shape.z.saturating_sub(1)) as f32;
                let s = idx + 0.5;
                ([0.0, 0.0, s], [nx, 0.0, 0.0], [0.0, ny, 0.0], s / nz.max(1.0), 2.0)
            }
        };

        let aspect = (spec.width.max(1) as f32) / (spec.height.max(1) as f32);
        let extent = (nx * nx + ny * ny + nz * nz).sqrt().max(1.0);
        let near = (self.camera.distance * 0.01).max(0.05);
        let far = (self.camera.distance + extent * 4.0).max(near + 10.0);
        let vp = self.camera.view_proj(aspect, near, far);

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
                0.0,
            ],
        };
        gpu.uniforms
            .stage_write(stream)
            .expect("Slice3DLayer uniform staging must succeed");

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("slice_3d:bg"),
            layout: &gpu.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu.uniforms.gpu.data.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&gpu.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(volume_view),
                },
            ],
        });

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
                label: Some("slice_3d_layer:pass"),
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
            pass.set_pipeline(&gpu.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..6, 0..1);
        });
        Ok(())
    }
}
