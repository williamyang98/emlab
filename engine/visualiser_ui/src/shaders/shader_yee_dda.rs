// @bindings(wgpu) shader_yee_dda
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
pub struct Params {
    pub camera_position: Vec4f,
    pub camera_forward: Vec4f,
    pub camera_right: Vec4f,
    pub camera_up: Vec4f,
    /// `(tan_half_fov, aspect_ratio, gridline_width, show_gridlines)`.
    pub projection: Vec4f,
    pub bounds_min: Vec4f,
    pub bounds_max: Vec4f,
    pub clip_min: Vec4f,
    pub clip_max: Vec4f,
    pub background: RGBA<f32>,
    /// `(nx, ny, nz, max_steps)`.
    pub grid_size: [u32; 4],
    /// `(x_offset, y_offset, z_offset, transparent_background)`.
    pub line_offsets: [u32; 4],
    /// `(opacity, material_count_as_f32, ambient, diffuse)`.
    pub render_opts: Vec4f,
    pub pec_color: RGBA<f32>,
    /// `(near, far, 0, 0)` for the depth-writing entry point.
    pub depth: Vec4f,
    /// `(use_cell_colors, use_pec_sheet_colors, 0, 0)`.
    pub cell_colors_mode: [u32; 4],
    /// Visual-only axis expansion `(sx, sy, sz, 1.0)`.
    pub axis_scale: Vec4f,
}

const _: () = assert!(std::mem::size_of::<Params>() == 272);

#[derive(Clone, Copy, Debug)]
pub struct YeeDdaRenderSettings {
    pub camera_position: Vector3<f32>,
    pub camera_forward: Vector3<f32>,
    pub camera_right: Vector3<f32>,
    pub camera_up: Vector3<f32>,
    pub field_of_view: f32,
    pub aspect_ratio: f32,
    pub bounds_min: Vector3<f32>,
    pub bounds_max: Vector3<f32>,
    pub clip_min: Vector3<f32>,
    pub clip_max: Vector3<f32>,
    pub grid_size: Vector3<u32>,
    pub x_offset: u32,
    pub y_offset: u32,
    pub z_offset: u32,
    pub material_count: u32,
    pub show_gridlines: bool,
    pub gridline_width: f32,
    pub background: RGBA<f32>,
    pub pec_color: RGBA<f32>,
    pub opacity: f32,
    pub transparent_background: bool,
    /// Colour volume cells from the per-cell `cell_colors` buffer instead of their materials.
    pub use_cell_colors: bool,
    pub use_pec_sheet_colors: bool,
    /// Depth range of the view (see `PhysicalView`); only used by the depth pipeline.
    pub depth_near: f32,
    pub depth_far: f32,
    pub axis_scale: [f32; 3],
}

/// Pre-bound draw state for recording a Yee-grid DDA raystep inside any active `wgpu::RenderPass`.
pub struct PreparedYeeDdaDraw {
    pub pipeline: Arc<wgpu::RenderPipeline>,
    pub bind_group: wgpu::BindGroup,
}

impl PreparedYeeDdaDraw {
    pub fn draw(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

pub struct ShaderYeeDda {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub pipeline: Arc<wgpu::RenderPipeline>,
    /// Lazily created variant writing `VIEW_DEPTH_FORMAT` depth (see [`Self::with_depth`]).
    pub depth_pipeline: Option<Arc<wgpu::RenderPipeline>>,
    pub target_format: wgpu::TextureFormat,
    pub sample_count: u32,
}

impl ShaderYeeDda {
    pub fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let label = "shader_yee_dda";
        let shader_source = Cow::from(include_str!("../../shaders/shader_yee_dda.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                layout_storage(1, wgpu::ShaderStages::FRAGMENT, true),
                layout_storage(2, wgpu::ShaderStages::FRAGMENT, true),
                layout_storage(3, wgpu::ShaderStages::FRAGMENT, true),
                layout_storage(4, wgpu::ShaderStages::FRAGMENT, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let sample_count = 1;
        let pipeline = Arc::new(Self::create_pipeline(
            &device,
            &pipeline_layout,
            &shader_module,
            label,
            target_format,
            sample_count,
            false,
        ));
        Self {
            device,
            label: label.to_owned(),
            shader_module,
            bind_group_layout,
            pipeline_layout,
            pipeline,
            depth_pipeline: None,
            target_format,
            sample_count,
        }
    }

    fn create_pipeline(
        device: &wgpu::Device,
        pipeline_layout: &wgpu::PipelineLayout,
        shader_module: &wgpu::ShaderModule,
        label: &str,
        target_format: wgpu::TextureFormat,
        sample_count: u32,
        depth: bool,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&format!("{label}:pipeline{}", if depth { ":depth" } else { "" })),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: shader_module,
                entry_point: Some("dda_vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: depth.then(|| wgpu::DepthStencilState {
                format: super::VIEW_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count.max(1),
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: shader_module,
                entry_point: Some(if depth { "dda_fragment_depth" } else { "dda_fragment" }),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    pub fn set_target_format(&mut self, target_format: wgpu::TextureFormat) {
        self.set_target_format_and_samples(target_format, self.sample_count);
    }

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
            self.pipeline = Arc::new(Self::create_pipeline(
                &self.device,
                &self.pipeline_layout,
                &self.shader_module,
                &self.label,
                target_format,
                sample_count,
                false,
            ));
            self.depth_pipeline = None;
            self.target_format = target_format;
            self.sample_count = sample_count;
        }
    }

    pub fn write_params(binding: &mut GpuBufferBinding<Params>, settings: &YeeDdaRenderSettings) {
        let max_steps = settings
            .grid_size
            .x
            .saturating_add(settings.grid_size.y)
            .saturating_add(settings.grid_size.z)
            .saturating_add(8);
        binding.cpu = Params {
            camera_position: Vec4f {
                x: settings.camera_position.x,
                y: settings.camera_position.y,
                z: settings.camera_position.z,
                w: 0.0,
            },
            camera_forward: Vec4f {
                x: settings.camera_forward.x,
                y: settings.camera_forward.y,
                z: settings.camera_forward.z,
                w: 0.0,
            },
            camera_right: Vec4f {
                x: settings.camera_right.x,
                y: settings.camera_right.y,
                z: settings.camera_right.z,
                w: 0.0,
            },
            camera_up: Vec4f {
                x: settings.camera_up.x,
                y: settings.camera_up.y,
                z: settings.camera_up.z,
                w: 0.0,
            },
            projection: Vec4f {
                x: (0.5 * settings.field_of_view).tan(),
                y: settings.aspect_ratio.max(1e-3),
                z: settings.gridline_width.clamp(0.005, 0.25),
                w: if settings.show_gridlines { 1.0 } else { 0.0 },
            },
            bounds_min: Vec4f {
                x: settings.bounds_min.x,
                y: settings.bounds_min.y,
                z: settings.bounds_min.z,
                w: 0.0,
            },
            bounds_max: Vec4f {
                x: settings.bounds_max.x,
                y: settings.bounds_max.y,
                z: settings.bounds_max.z,
                w: 0.0,
            },
            clip_min: Vec4f {
                x: settings.clip_min.x,
                y: settings.clip_min.y,
                z: settings.clip_min.z,
                w: 0.0,
            },
            clip_max: Vec4f {
                x: settings.clip_max.x,
                y: settings.clip_max.y,
                z: settings.clip_max.z,
                w: 0.0,
            },
            background: settings.background,
            grid_size: [
                settings.grid_size.x,
                settings.grid_size.y,
                settings.grid_size.z,
                max_steps,
            ],
            line_offsets: [
                settings.x_offset,
                settings.y_offset,
                settings.z_offset,
                u32::from(settings.transparent_background),
            ],
            render_opts: Vec4f {
                x: settings.opacity.clamp(0.0, 1.0),
                y: settings.material_count as f32,
                z: 0.24,
                w: 0.78,
            },
            pec_color: settings.pec_color,
            depth: Vec4f {
                x: settings.depth_near,
                y: settings.depth_far,
                z: 0.0,
                w: 0.0,
            },
            cell_colors_mode: [
                u32::from(settings.use_cell_colors),
                u32::from(settings.use_pec_sheet_colors),
                0,
                0,
            ],
            axis_scale: Vec4f {
                x: settings.axis_scale[0],
                y: settings.axis_scale[1],
                z: settings.axis_scale[2],
                w: 1.0,
            },
        };
    }

    pub fn create_bind_group(
        &self,
        params: &GpuBufferBinding<Params>,
        grid_lines_buffer: &wgpu::Buffer,
        cell_data_buffer: &wgpu::Buffer,
        materials_buffer: &wgpu::Buffer,
        cell_colors_buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: grid_lines_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cell_data_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: materials_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cell_colors_buffer.as_entire_binding(),
                },
            ],
        })
    }

    /// Moves a prepared draw onto the depth-writing pipeline: same image, plus the view depth
    /// of the shaded surface written (unconditionally) to a `VIEW_DEPTH_FORMAT` attachment.
    pub fn with_depth(&mut self, mut draw: PreparedYeeDdaDraw) -> PreparedYeeDdaDraw {
        let pipeline = self.depth_pipeline.get_or_insert_with(|| {
            Arc::new(Self::create_pipeline(
                &self.device,
                &self.pipeline_layout,
                &self.shader_module,
                &self.label,
                self.target_format,
                self.sample_count,
                true,
            ))
        });
        draw.pipeline = pipeline.clone();
        draw
    }

    pub fn prepare(
        &self,
        params: &GpuBufferBinding<Params>,
        grid_lines_buffer: &wgpu::Buffer,
        cell_data_buffer: &wgpu::Buffer,
        materials_buffer: &wgpu::Buffer,
        cell_colors_buffer: &wgpu::Buffer,
    ) -> PreparedYeeDdaDraw {
        PreparedYeeDdaDraw {
            pipeline: self.pipeline.clone(),
            bind_group: self.create_bind_group(
                params,
                grid_lines_buffer,
                cell_data_buffer,
                materials_buffer,
                cell_colors_buffer,
            ),
        }
    }
}
