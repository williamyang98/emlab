// @bindings(wgpu) shader_volume_render
use std::borrow::Cow;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    ndgpuarray::GpuBufferBinding,
    primitives::{RGBA, Vec4f},
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Projection {
    pub tan_half_fov: f32,
    pub aspect_ratio: f32,
    pub _pad_0: f32,
    pub _pad_1: f32,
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
    /// `1.0` when the bounds are in metres and cells sit between the graded grid lines.
    pub metres: f32,
    pub density: f32,
    pub opacity: f32,
    pub composite_mode: f32,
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
    /// Visual-only axis expansion `(sx, sy, sz, 1.0)`.
    pub axis_scale: Vec4f,
}

const _: () = assert!(std::mem::size_of::<Params>() == 208);

#[derive(Clone, Copy, Debug)]
pub struct RenderSettings {
    pub camera_position: Vector3<f32>,
    pub camera_forward: Vector3<f32>,
    pub camera_right: Vector3<f32>,
    pub camera_up: Vector3<f32>,
    pub field_of_view: f32,
    pub aspect_ratio: f32,
    pub grid_size: Vector3<usize>,
    /// The world box of the grid: `[0, n]` in cells, or the first and last grid lines.
    pub bounds_min: Vector3<f32>,
    pub bounds_max: Vector3<f32>,
    /// Whether the world is in metres (cells follow the bound grid lines) or in cells.
    pub metres: bool,
    pub max_steps: usize,
    pub density: f32,
    pub clip_min: Vector3<f32>,
    pub clip_max: Vector3<f32>,
    pub show_bounds: bool,
    pub background: RGBA<f32>,
    /// Premultiplied layer opacity in `[0.0, 1.0]`.
    pub opacity: f32,
    /// When `true`, ray misses and empty air output transparent `(0, 0, 0, 0)` so this volume
    /// composites cleanly over lower layers; when `false`, fills background opaquely.
    pub transparent_background: bool,
    /// Visual-only axis expansion `[sx, sy, sz]`.
    pub axis_scale: [f32; 3],
}

/// Pre-bound draw state for recording a 3D volume ray-march (and optional wireframe bounds)
/// inside any active `wgpu::RenderPass`, including egui's own render pass via `egui_wgpu::Callback`.
pub struct PreparedVolumeDraw {
    pub volume_pipeline: Arc<wgpu::RenderPipeline>,
    pub box_pipeline: Arc<wgpu::RenderPipeline>,
    pub bind_group: wgpu::BindGroup,
    pub show_bounds: bool,
}

impl PreparedVolumeDraw {
    pub fn draw(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        render_pass.set_pipeline(&self.volume_pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.draw(0..3, 0..1);
        if self.show_bounds {
            render_pass.set_pipeline(&self.box_pipeline);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.draw(0..24, 0..1);
        }
    }
}

pub struct ShaderVolumeRender {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub volume_pipeline: Arc<wgpu::RenderPipeline>,
    pub box_pipeline: Arc<wgpu::RenderPipeline>,
    pub sampler: wgpu::Sampler,
    pub target_format: wgpu::TextureFormat,
    pub sample_count: u32,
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
                // Grid lines per axis, read in the metres frame.
                layout_storage(3, wgpu::ShaderStages::FRAGMENT, true),
                layout_storage(4, wgpu::ShaderStages::FRAGMENT, true),
                layout_storage(5, wgpu::ShaderStages::FRAGMENT, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let sample_count = 1;
        let (volume_pipeline, box_pipeline) = create_pipelines(
            &device,
            &pipeline_layout,
            &shader_module,
            label,
            target_format,
            sample_count,
        );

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
            sample_count,
        }
    }

    /// Updates the colour attachment target format, rebuilding pipelines if it changed.
    pub fn set_target_format(&mut self, target_format: wgpu::TextureFormat) {
        self.set_target_format_and_samples(target_format, self.sample_count);
    }

    /// Updates the MSAA sample count, rebuilding pipelines if it changed.
    pub fn set_sample_count(&mut self, sample_count: u32) {
        self.set_target_format_and_samples(self.target_format, sample_count.max(1));
    }

    pub fn set_target_format_and_samples(
        &mut self,
        target_format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        let sample_count = sample_count.max(1);
        if self.target_format != target_format || self.sample_count != sample_count {
            self.target_format = target_format;
            self.sample_count = sample_count;
            let (volume_pipeline, box_pipeline) = create_pipelines(
                &self.device,
                &self.pipeline_layout,
                &self.shader_module,
                &self.label,
                target_format,
                sample_count,
            );
            self.volume_pipeline = volume_pipeline;
            self.box_pipeline = box_pipeline;
        }
    }

    fn fill_params(params: &mut GpuBufferBinding<Params>, settings: RenderSettings) {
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
            _pad_0: 0.0,
            _pad_1: 0.0,
        };
        params.cpu.bounds_min = Vec4f {
            x: settings.bounds_min.x,
            y: settings.bounds_min.y,
            z: settings.bounds_min.z,
            w: 0.0,
        };
        params.cpu.bounds_max = Vec4f {
            x: settings.bounds_max.x,
            y: settings.bounds_max.y,
            z: settings.bounds_max.z,
            w: 0.0,
        };
        params.cpu.grid_size = GridAndSteps {
            nx: grid_size.x as u32,
            ny: grid_size.y as u32,
            nz: grid_size.z as u32,
            max_cell_steps: settings.max_steps as u32,
        };
        params.cpu.volume = Density {
            metres: if settings.metres { 1.0 } else { 0.0 },
            density: settings.density,
            opacity: settings.opacity.clamp(0.0, 1.0),
            composite_mode: if settings.transparent_background {
                1.0
            } else {
                0.0
            },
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
        params.cpu.axis_scale = Vec4f {
            x: settings.axis_scale[0].max(1e-3),
            y: settings.axis_scale[1].max(1e-3),
            z: settings.axis_scale[2].max(1e-3),
            w: 1.0,
        };
    }

    fn build_prepared(
        &self,
        volume_view: &wgpu::TextureView,
        lines: [&wgpu::Buffer; 3],
        params: &GpuBufferBinding<Params>,
        show_bounds: bool,
    ) -> PreparedVolumeDraw {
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
                bind_gpu_buffer(3, lines[0]),
                bind_gpu_buffer(4, lines[1]),
                bind_gpu_buffer(5, lines[2]),
            ],
        });

        PreparedVolumeDraw {
            volume_pipeline: self.volume_pipeline.clone(),
            box_pipeline: self.box_pipeline.clone(),
            bind_group,
            show_bounds,
        }
    }

    /// Uploads uniforms and builds a [`PreparedVolumeDraw`] that can be drawn inside any active
    /// `wgpu::RenderPass` (including egui's own render pass).
    pub fn prepare_draw(
        &self,
        queue: &wgpu::Queue,
        volume_view: &wgpu::TextureView,
        lines: [&wgpu::Buffer; 3],
        params: &mut GpuBufferBinding<Params>,
        settings: RenderSettings,
    ) -> PreparedVolumeDraw {
        Self::fill_params(params, settings);
        params.write(queue);
        self.build_prepared(volume_view, lines, params, settings.show_bounds)
    }

    /// Stream-ordered variant of [`Self::prepare_draw`] staging camera/transfer uniforms onto `stream`.
    pub fn prepare_draw_stream(
        &self,
        stream: &gpu_common::GpuStream,
        volume_view: &wgpu::TextureView,
        lines: [&wgpu::Buffer; 3],
        params: &mut GpuBufferBinding<Params>,
        settings: RenderSettings,
    ) -> PreparedVolumeDraw {
        Self::fill_params(params, settings);
        params
            .stage_write(stream)
            .expect("ShaderVolumeRender uniform staging must succeed");
        self.build_prepared(volume_view, lines, params, settings.show_bounds)
    }
}

fn create_pipelines(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader_module: &wgpu::ShaderModule,
    label: &str,
    target_format: wgpu::TextureFormat,
    sample_count: u32,
) -> (Arc<wgpu::RenderPipeline>, Arc<wgpu::RenderPipeline>) {
    let multisample = wgpu::MultisampleState {
        count: sample_count.max(1),
        ..Default::default()
    };
    let volume_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(&format!("{label}:volume_pipeline")),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader_module,
            entry_point: Some("volume_vertex"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: shader_module,
            entry_point: Some("volume_fragment"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let box_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(&format!("{label}:box_pipeline")),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader_module,
            entry_point: Some("box_vertex"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: shader_module,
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
    (Arc::new(volume_pipeline), Arc::new(box_pipeline))
}
