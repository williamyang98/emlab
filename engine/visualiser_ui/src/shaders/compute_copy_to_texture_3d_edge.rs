// @bindings(wgpu) compute_copy_to_texture_3d_edge
use std::{borrow::Cow, collections::HashMap, sync::Arc};

use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    bindings::{
        bind_gpu_buffer, layout_storage, layout_storage_texture_3d_write, layout_uniform,
    },
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
    primitives::Topology3D,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GridSize {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Scale {
    pub linear: f32,
    pub offset_x: u32,
    pub offset_y: u32,
    pub offset_z: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Params {
    pub grid_size: GridSize,
    pub scale: Scale,
}

const _: () = assert!(std::mem::size_of::<Params>() == 32);

pub struct ComputeCopyToTexture3DEdge {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub compute_pipelines: HashMap<Topology3D, Arc<wgpu::ComputePipeline>>,
}

impl ComputeCopyToTexture3DEdge {
    pub fn new(device: wgpu::Device) -> Self {
        let label = "compute_copy_to_texture_3d_edge";
        let shader_source = Cow::from(include_str!(
            "../../shaders/compute_copy_to_texture_3d_edge.wgsl"
        ));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE), // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true), // current x
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true), // current y
                layout_storage(3, wgpu::ShaderStages::COMPUTE, true), // current z
                layout_storage_texture_3d_write(
                    4,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::TextureFormat::Rgba16Float,
                ), // volume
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
            compute_pipelines: HashMap::new(),
        }
    }

    fn get_compute_pipeline(&mut self, topology: Topology3D) -> Arc<wgpu::ComputePipeline> {
        assert!(topology.is_edge(), "edge-current shader only supports edge topology");
        if let Some(pipeline) = self.compute_pipelines.get(&topology) {
            return pipeline.clone();
        }
        let constants = [("topology", topology as i32 as f64)];
        let pipeline = Arc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&format!("{}:compute_pipeline:{:?}", self.label, topology)),
            layout: Some(&self.pipeline_layout),
            module: &self.shader_module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        }));
        let _old = self.compute_pipelines.insert(topology, pipeline.clone());
        pipeline
    }

    /// Stream-ordered variant of [`Self::create_pass`] that stages uniforms onto `stream` so
    /// multiple volume renders can share one command submission without uniform clobbering.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_pass(
        &mut self,
        stream: &gpu_common::GpuStream,
        volume_view: &wgpu::TextureView,
        topology: Topology3D,
        params: &mut GpuBufferBinding<Params>,
        grid_size: [usize; 3],
        current: &Vector3<&NdGpuArray<f32, 3>>,
        scale: f32,
    ) {
        self.encode_pass_subvolume(
            stream,
            volume_view,
            topology,
            params,
            grid_size,
            [0, 0, 0],
            grid_size,
            current,
            scale,
        );
    }

    /// Stream-ordered copy of a subvolume (e.g. a single 1-voxel-thick slice) starting at
    /// `offset` with extent `dispatch_size` into `volume_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_pass_subvolume(
        &mut self,
        stream: &gpu_common::GpuStream,
        volume_view: &wgpu::TextureView,
        topology: Topology3D,
        params: &mut GpuBufferBinding<Params>,
        grid_size: [usize; 3],
        offset: [usize; 3],
        dispatch_size: [usize; 3],
        current: &Vector3<&NdGpuArray<f32, 3>>,
        scale: f32,
    ) {
        assert!(topology.is_edge(), "edge-current shader only supports edge topology");
        let [nx, ny, nz] = grid_size;
        params.cpu.grid_size = GridSize {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            _pad: 0,
        };
        params.cpu.scale = Scale {
            linear: scale,
            offset_x: offset[0] as u32,
            offset_y: offset[1] as u32,
            offset_z: offset[2] as u32,
        };
        params
            .stage_write(stream)
            .expect("ComputeCopyToTexture3DEdge uniform staging must succeed");

        assert_eq!(current.x.shape, [nz, ny, nx + 1]);
        assert_eq!(current.y.shape, [nz, ny + 1, nx]);
        assert_eq!(current.z.shape, [nz + 1, ny, nx]);

        let pipeline = self.get_compute_pipeline(topology);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group:{:?}", self.label, topology)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &current.x.data),
                bind_gpu_buffer(2, &current.y.data),
                bind_gpu_buffer(3, &current.z.data),
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(volume_view),
                },
            ],
        });

        let [dx, dy, dz] = dispatch_size;
        stream.with_encoder(|encoder| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&format!("{}:compute_pass", self.label)),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                dx.div_ceil(4) as u32,
                dy.div_ceil(4) as u32,
                dz.div_ceil(4) as u32,
            );
        });
    }

    /// Reconstructs edge current from face currents into a 3D texture.
    #[allow(clippy::too_many_arguments)]
    pub fn create_pass(
        &mut self,
        command_encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        volume_view: &wgpu::TextureView,
        topology: Topology3D,
        params: &mut GpuBufferBinding<Params>,
        grid_size: [usize; 3],
        current: &Vector3<&NdGpuArray<f32, 3>>,
        scale: f32,
    ) {
        assert!(topology.is_edge(), "edge-current shader only supports edge topology");
        let [nx, ny, nz] = grid_size;
        params.cpu.grid_size = GridSize {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            _pad: 0,
        };
        params.cpu.scale = Scale {
            linear: scale,
            offset_x: 0,
            offset_y: 0,
            offset_z: 0,
        };
        params.write(queue);

        assert_eq!(current.x.shape, [nz, ny, nx + 1]);
        assert_eq!(current.y.shape, [nz, ny + 1, nx]);
        assert_eq!(current.z.shape, [nz + 1, ny, nx]);

        let pipeline = self.get_compute_pipeline(topology);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group:{:?}", self.label, topology)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &current.x.data),
                bind_gpu_buffer(2, &current.y.data),
                bind_gpu_buffer(3, &current.z.data),
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(volume_view),
                },
            ],
        });

        let mut pass = command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(&format!("{}:compute_pass", self.label)),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(nx.div_ceil(4) as u32, ny.div_ceil(4) as u32, nz.div_ceil(4) as u32);
    }
}
