// @bindings(wgpu) shader_render_component
use std::borrow::Cow;
use std::cell::OnceCell;
use std::sync::Arc;
use std::collections::HashMap;
use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    bindings::{bind_gpu_buffer, layout_storage, layout_uniform},
    camera_2d::Camera2D,
    mesh::SquareMesh,
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
    primitives::RGBA,
};

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComponentMode {
    EdgeX = 0,
    EdgeY = 1,
    EdgeZ = 2,
    FaceX = 3,
    FaceY = 4,
    FaceZ= 5,
    Cell = 6,
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub component_mode: ComponentMode,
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
    pub mesh: OnceCell<SquareMesh>,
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
                layout_uniform(1, wgpu::ShaderStages::VERTEX), // camera
                layout_storage(2, wgpu::ShaderStages::VERTEX, true ), // x
                layout_storage(3, wgpu::ShaderStages::VERTEX, true ), // y
                layout_storage(4, wgpu::ShaderStages::VERTEX, true ), // data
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
            mesh: OnceCell::new(),
        }
    }

    fn get_render_pipeline(&mut self, component_mode: ComponentMode, colour_mode: ColourMode) -> Arc<wgpu::RenderPipeline> {
        let key = PipelineKey {
            component_mode,
            colour_mode,
        };
        if let Some(render_pipeline) = self.render_pipelines.get(&key) {
            return render_pipeline.clone();
        };
        let constants = &[
            ("component_mode", component_mode as i32 as f64),
            ("colour_mode", colour_mode as i32 as f64),
        ];
        let render_pipeline = self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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

    /// Draws one quad per `(x,y)` instance of the selected component.
    pub fn create_pass(&mut self,
        command_encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        texture_view: &wgpu::TextureView,
        clear_colour: wgpu::Color,
        mask_colour: wgpu::Color,
        component_mode: ComponentMode,
        colour_mode: ColourMode,
        params: &mut GpuBufferBinding<Params>,
        camera: &mut Camera2D,
        grid_lines: &Vector3<&NdGpuArray<f32, 1>>,
        data: &NdGpuArray<f32, 3>,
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
        params.write(queue);
        camera.write(queue);

        let nx = params.cpu.grid_size_x as usize;
        let ny = params.cpu.grid_size_y as usize;
        let nz = params.cpu.grid_size_z as usize;
        assert_eq!(grid_lines.x.shape, [nx+1]);
        assert_eq!(grid_lines.y.shape, [ny+1]);

        let render_pipeline = self.get_render_pipeline(component_mode, colour_mode);
        let data_shape = get_data_shape(Vector3 { x: nx, y: ny, z: nz }, component_mode);
        assert_eq!(data.shape, [data_shape.z, data_shape.y, data_shape.x]);

        let instance_count = data_shape.x*data_shape.y; // slice along z
        let mesh = self.mesh.get_or_init(|| {
            SquareMesh::new(self.device.clone(), queue)
        });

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

        let mut render_pass = command_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(&format!("{}:render_pass", self.label)),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_colour),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                    resolve_target: None,
                    view: texture_view,
                }),
            ],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        render_pass.set_pipeline(&render_pipeline);
        render_pass.set_bind_group(0, &bind_group, &[]);
        render_pass.set_vertex_buffer(0, mesh.vertices.data.slice(..));
        render_pass.set_index_buffer(mesh.indices.data.slice(..), mesh.index_format);
        render_pass.draw_indexed(0..mesh.get_total_indices() as u32, 0, 0..instance_count as u32);
    }
}

fn get_data_shape(size: Vector3<usize>, component_mode: ComponentMode) -> Vector3<usize> {
    let nx = size.x;
    let ny = size.y;
    let nz = size.z;
    match component_mode {
        ComponentMode::EdgeX => Vector3 { x: nx, y: ny+1, z: nz+1 },
        ComponentMode::EdgeY => Vector3 { x: nx+1, y: ny, z: nz+1 },
        ComponentMode::EdgeZ => Vector3 { x: nx+1, y: ny+1, z: nz },
        ComponentMode::FaceX => Vector3 { x: nx+1, y: ny, z: nz },
        ComponentMode::FaceY => Vector3 { x: nx, y: ny+1, z: nz },
        ComponentMode::FaceZ => Vector3 { x: nx, y: ny, z: nz+1 },
        ComponentMode::Cell => Vector3 { x: nx, y: ny, z: nz },
    }
}
