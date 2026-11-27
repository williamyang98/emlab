// @bindings(wgpu) shader_volume_render
use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};
use cgmath::{Vector2, Vector3};
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_uniform},
    ndgpuarray::GpuBufferBinding,
    primitives::{RGBA, Vec4f},
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Projection {
    pub tan_half_fov: f32,
    pub aspect_ratio: f32,
    pub inverse_width: f32,
    pub inverse_height: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GridAndSteps {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub max_cell_steps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Density {
    pub _pad_x: f32,
    pub density: f32,
    pub _pad_z: f32,
    pub _pad_w: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Params {
    pub camera_position: Vec4f,
    pub camera_forward: Vec4f,
    pub camera_right: Vec4f,
    pub camera_up: Vec4f,
    pub projection: Projection,
    pub bounds_min: Vec4f,
    pub bounds_max: Vec4f,
    pub grid_size: GridAndSteps,
    pub volume: Density,
    pub clip_min: Vec4f,
    pub clip_max: Vec4f,
    pub background: RGBA<f32>,
}

const _: () = assert!(std::mem::size_of::<Params>() == 192);

#[derive(Clone, Copy, Debug)]
pub struct RenderSettings {
    pub camera_position: Vector3<f32>,
    pub camera_forward: Vector3<f32>,
    pub camera_right: Vector3<f32>,
    pub camera_up: Vector3<f32>,
    pub field_of_view: f32,
    pub aspect_ratio: f32,
    pub render_size: Vector2<u32>,
    pub grid_size: Vector3<usize>,
    pub max_steps: usize,
    pub density: f32,
    pub clip_min: Vector3<f32>,
    pub clip_max: Vector3<f32>,
    pub show_bounds: bool,
    pub background: RGBA<f32>,
}

pub struct ShaderVolumeRender {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub volume_pipeline: wgpu::RenderPipeline,
    pub box_pipeline: wgpu::RenderPipeline,
    pub sampler: wgpu::Sampler,
    pub target_format: wgpu::TextureFormat,
}

impl ShaderVolumeRender {
    pub fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let label = "shader_volume_render";
        let shader_source = Cow::from(include_str!("../../shaders/shader_volume_render.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT), // params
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let volume_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&format!("{label}:volume_pipeline")),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some("volume_vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some("volume_fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let box_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&format!("{label}:box_pipeline")),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some("box_vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some("box_fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(&format!("{label}:sampler")),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        Self {
            device,
            label: label.to_owned(),
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            volume_pipeline,
            box_pipeline,
            sampler,
            target_format,
        }
    }

    /// Ray marches `volume_view` into `texture_view`.
    pub fn create_pass(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        texture_view: &wgpu::TextureView,
        volume_view: &wgpu::TextureView,
        params: &mut GpuBufferBinding<Params>,
        settings: RenderSettings,
    ) {
        let grid_size = settings.grid_size;
        params.cpu.camera_position = Vec4f {
            x: settings.camera_position.x,
            y: settings.camera_position.y,
            z: settings.camera_position.z,
            w: 0.0,
        };
        params.cpu.camera_forward = Vec4f {
            x: settings.camera_forward.x,
            y: settings.camera_forward.y,
            z: settings.camera_forward.z,
            w: 0.0,
        };
        params.cpu.camera_right = Vec4f {
            x: settings.camera_right.x,
            y: settings.camera_right.y,
            z: settings.camera_right.z,
            w: 0.0,
        };
        params.cpu.camera_up = Vec4f {
            x: settings.camera_up.x,
            y: settings.camera_up.y,
            z: settings.camera_up.z,
            w: 0.0,
        };
        params.cpu.projection = Projection {
            tan_half_fov: (settings.field_of_view * 0.5).tan(),
            aspect_ratio: settings.aspect_ratio,
            inverse_width: 1.0 / settings.render_size.x as f32,
            inverse_height: 1.0 / settings.render_size.y as f32,
        };
        params.cpu.bounds_min = Vec4f { x: 0.0, y: 0.0, z: 0.0, w: 0.0 };
        params.cpu.bounds_max = Vec4f {
            x: grid_size.x as f32,
            y: grid_size.y as f32,
            z: grid_size.z as f32,
            w: 0.0,
        };
        params.cpu.grid_size = GridAndSteps {
            nx: grid_size.x as u32,
            ny: grid_size.y as u32,
            nz: grid_size.z as u32,
            max_cell_steps: settings.max_steps as u32,
        };
        params.cpu.volume = Density {
            _pad_x: 0.0,
            density: settings.density,
            _pad_z: 0.0,
            _pad_w: 0.0,
        };
        params.cpu.clip_min = Vec4f {
            x: settings.clip_min.x,
            y: settings.clip_min.y,
            z: settings.clip_min.z,
            w: 0.0,
        };
        params.cpu.clip_max = Vec4f {
            x: settings.clip_max.x,
            y: settings.clip_max.y,
            z: settings.clip_max.z,
            w: 0.0,
        };
        params.cpu.background = settings.background;
        params.write(queue);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(volume_view),
                },
            ],
        });

        let background = wgpu::Color {
            r: settings.background.r as f64,
            g: settings.background.g as f64,
            b: settings.background.b as f64,
            a: settings.background.a as f64,
        };
        let mut pass = command_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(&format!("{}:render_pass", self.label)),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: texture_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(background),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.volume_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
        if settings.show_bounds {
            pass.set_pipeline(&self.box_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..24, 0..1);
        }
    }
}
