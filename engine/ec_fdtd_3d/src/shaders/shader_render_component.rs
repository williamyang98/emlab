// @bindings(wgpu) shader_render_component
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    camera_2d::Camera2D,
    mesh::SquareMesh,
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
    primitives::{RGBA, Topology3D},
};

/// Backwards-compatible name for the shared topology enum.
pub type ComponentMode = Topology3D;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColourMode {
    PositiveNegative = 0,
    InversePositive = 1,
    Positive = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Params {
    pub scale: f32,
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub clear_colour: RGBA<f32>,
    pub mask_colour: RGBA<f32>,
    pub z_slice: u32,
    pub value_min: f32,
    pub value_max: f32,
    pub _pad_0: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 64);
};

/// Pre-bound draw state for recording a 2D slice render into any active `wgpu::RenderPass`
/// (including egui's own swapchain render pass via `egui_wgpu::Callback`).
pub struct PreparedDraw {
    pub pipeline: Arc<wgpu::RenderPipeline>,
    pub bind_group: wgpu::BindGroup,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_format: wgpu::IndexFormat,
    pub index_count: u32,
    pub instance_count: u32,
}

impl PreparedDraw {
    pub fn draw(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        render_pass.set_index_buffer(self.index_buffer.slice(..), self.index_format);
        render_pass.draw_indexed(0..self.index_count, 0, 0..self.instance_count);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub topology: Topology3D,
    pub colour_mode: ColourMode,
}

pub struct ShaderRenderComponent {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub target_format: wgpu::TextureFormat,
    pub render_pipelines: HashMap<PipelineKey, Arc<wgpu::RenderPipeline>>,
    pub mesh: OnceLock<SquareMesh>,
}

impl ShaderRenderComponent {
    pub fn new(device: wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let label = "shader_render_component";
        let shader_source = Cow::from(include_str!("../../shaders/shader_render_component.wgsl"));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT), // params
                layout_uniform(1, wgpu::ShaderStages::VERTEX),                                // camera
                layout_storage(2, wgpu::ShaderStages::VERTEX, true),                          // x
                layout_storage(3, wgpu::ShaderStages::VERTEX, true),                          // y
                layout_storage(4, wgpu::ShaderStages::VERTEX, true),                          // data
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        Self {
            device,
            label: label.to_owned(),
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            render_pipelines: HashMap::new(),
            target_format,
            mesh: OnceLock::new(),
        }
    }

    /// Updates the colour attachment target format, invalidating cached pipelines if it changed.
    pub fn set_target_format(&mut self, target_format: wgpu::TextureFormat) {
        if self.target_format != target_format {
            self.target_format = target_format;
            self.render_pipelines.clear();
        }
    }

    fn get_render_pipeline(
        &mut self,
        topology: Topology3D,
        colour_mode: ColourMode,
    ) -> Arc<wgpu::RenderPipeline> {
        let key = PipelineKey {
            topology,
            colour_mode,
        };
        if let Some(render_pipeline) = self.render_pipelines.get(&key) {
            return render_pipeline.clone();
        };
        let constants = &[
            ("topology", topology as i32 as f64),
            ("colour_mode", colour_mode as i32 as f64),
        ];
        let render_pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&format!("{}:render_pipeline", self.label)),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.shader_module,
                    entry_point: Some("vertex_main"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        zero_initialize_workgroup_memory: false,
                    },
                    buffers: &[Some(SquareMesh::get_vertex_buffer_layout().clone())],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader_module,
                    entry_point: Some("fragment_main"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        zero_initialize_workgroup_memory: false,
                    },
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.target_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        let render_pipeline = Arc::new(render_pipeline);
        let _old_pipeline = self.render_pipelines.insert(key, render_pipeline.clone());
        render_pipeline
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_params(
        params: &mut GpuBufferBinding<Params>,
        clear_colour: wgpu::Color,
        mask_colour: wgpu::Color,
        grid_lines: &Vector3<&NdGpuArray<f32, 1>>,
        z_slice: usize,
        scale: f32,
    ) {
        params.cpu.scale = scale;
        params.cpu.grid_size_x = grid_lines.x.shape[0] as u32 - 1;
        params.cpu.grid_size_y = grid_lines.y.shape[0] as u32 - 1;
        params.cpu.grid_size_z = grid_lines.z.shape[0] as u32 - 1;
        params.cpu.z_slice = z_slice as u32;
        params.cpu.clear_colour.r = clear_colour.r as f32;
        params.cpu.clear_colour.g = clear_colour.g as f32;
        params.cpu.clear_colour.b = clear_colour.b as f32;
        params.cpu.clear_colour.a = clear_colour.a as f32;
        params.cpu.mask_colour.r = mask_colour.r as f32;
        params.cpu.mask_colour.g = mask_colour.g as f32;
        params.cpu.mask_colour.b = mask_colour.b as f32;
        params.cpu.mask_colour.a = mask_colour.a as f32;
        const MAX_RANGE: f32 = 1e8;
        params.cpu.value_min = -MAX_RANGE;
        params.cpu.value_max = MAX_RANGE;
    }

    #[allow(clippy::too_many_arguments)]
    fn build_prepared(
        &mut self,
        queue: &wgpu::Queue,
        topology: Topology3D,
        colour_mode: ColourMode,
        params: &GpuBufferBinding<Params>,
        camera: &Camera2D,
        grid_lines: &Vector3<&NdGpuArray<f32, 1>>,
        data: &NdGpuArray<f32, 3>,
    ) -> PreparedDraw {
        let nx = params.cpu.grid_size_x as usize;
        let ny = params.cpu.grid_size_y as usize;
        let nz = params.cpu.grid_size_z as usize;
        assert_eq!(grid_lines.x.shape, [nx + 1]);
        assert_eq!(grid_lines.y.shape, [ny + 1]);

        let pipeline = self.get_render_pipeline(topology, colour_mode);
        let data_shape = get_data_shape(Vector3 { x: nx, y: ny, z: nz }, topology);
        assert_eq!(data.shape, [data_shape.z, data_shape.y, data_shape.x]);

        let instance_count = (data_shape.x * data_shape.y) as u32; // slice along z
        let mesh = self
            .mesh
            .get_or_init(|| SquareMesh::new(self.device.clone(), queue));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &camera.gpu.data),
                bind_gpu_buffer(2, &grid_lines.x.data),
                bind_gpu_buffer(3, &grid_lines.y.data),
                bind_gpu_buffer(4, &data.data),
            ],
        });

        PreparedDraw {
            pipeline,
            bind_group,
            vertex_buffer: mesh.vertices.data.clone(),
            index_buffer: mesh.indices.data.clone(),
            index_format: mesh.index_format,
            index_count: mesh.get_total_indices() as u32,
            instance_count,
        }
    }

    /// Uploads uniforms and builds a [`PreparedDraw`] that can be drawn inside any active
    /// `wgpu::RenderPass` (such as egui's own render pass).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_draw(
        &mut self,
        queue: &wgpu::Queue,
        clear_colour: wgpu::Color,
        mask_colour: wgpu::Color,
        topology: Topology3D,
        colour_mode: ColourMode,
        params: &mut GpuBufferBinding<Params>,
        camera: &mut Camera2D,
        grid_lines: &Vector3<&NdGpuArray<f32, 1>>,
        data: &NdGpuArray<f32, 3>,
        z_slice: usize,
        scale: f32,
    ) -> PreparedDraw {
        Self::fill_params(params, clear_colour, mask_colour, grid_lines, z_slice, scale);
        params.write(queue);
        camera.write(queue);
        self.build_prepared(queue, topology, colour_mode, params, camera, grid_lines, data)
    }

    /// Stream-ordered variant of [`Self::prepare_draw`] staging uniforms onto `stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_draw_stream(
        &mut self,
        stream: &mut gpu_common::GpuStream,
        clear_colour: wgpu::Color,
        mask_colour: wgpu::Color,
        topology: Topology3D,
        colour_mode: ColourMode,
        params: &mut GpuBufferBinding<Params>,
        camera: &mut Camera2D,
        grid_lines: &Vector3<&NdGpuArray<f32, 1>>,
        data: &NdGpuArray<f32, 3>,
        z_slice: usize,
        scale: f32,
    ) -> PreparedDraw {
        Self::fill_params(params, clear_colour, mask_colour, grid_lines, z_slice, scale);
        params
            .stage_write(stream)
            .expect("ShaderRenderComponent uniform staging must succeed");
        camera
            .stage_write(stream)
            .expect("Camera2D uniform staging must succeed");
        let queue = stream.queue().clone();
        self.build_prepared(&queue, topology, colour_mode, params, camera, grid_lines, data)
    }

    /// Draws one quad per `(x,y)` instance of the selected component into an offscreen `texture_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn create_pass(
        &mut self,
        command_encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        texture_view: &wgpu::TextureView,
        clear_colour: wgpu::Color,
        mask_colour: wgpu::Color,
        topology: Topology3D,
        colour_mode: ColourMode,
        params: &mut GpuBufferBinding<Params>,
        camera: &mut Camera2D,
        grid_lines: &Vector3<&NdGpuArray<f32, 1>>,
        data: &NdGpuArray<f32, 3>,
        z_slice: usize,
        scale: f32,
    ) {
        let prepared = self.prepare_draw(
            queue,
            clear_colour,
            mask_colour,
            topology,
            colour_mode,
            params,
            camera,
            grid_lines,
            data,
            z_slice,
            scale,
        );

        let mut render_pass = command_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(&format!("{}:render_pass", self.label)),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_colour),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
                resolve_target: None,
                view: texture_view,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        prepared.draw(&mut render_pass);
    }
}

fn get_data_shape(size: Vector3<usize>, topology: Topology3D) -> Vector3<usize> {
    let nx = size.x;
    let ny = size.y;
    let nz = size.z;
    match topology {
        Topology3D::EdgeX => Vector3 { x: nx, y: ny + 1, z: nz + 1 },
        Topology3D::EdgeY => Vector3 { x: nx + 1, y: ny, z: nz + 1 },
        Topology3D::EdgeZ => Vector3 { x: nx + 1, y: ny + 1, z: nz },
        Topology3D::FaceX => Vector3 { x: nx + 1, y: ny, z: nz },
        Topology3D::FaceY => Vector3 { x: nx, y: ny + 1, z: nz },
        Topology3D::FaceZ => Vector3 { x: nx, y: ny, z: nz + 1 },
        Topology3D::Cell => Vector3 { x: nx, y: ny, z: nz },
    }
}
