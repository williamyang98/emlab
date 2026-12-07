// @bindings(wgpu) compute_copy_to_texture_3d_volume
use std::{borrow::Cow, collections::HashMap, sync::Arc};

use bytemuck::{Pod, Zeroable};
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

pub struct ComputeCopyToTexture3DVolume {
    pub device: wgpu::Device,
    pub label: String,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub compute_pipelines: HashMap<Topology3D, Arc<wgpu::ComputePipeline>>,
}

impl ComputeCopyToTexture3DVolume {
    pub fn new(device: wgpu::Device) -> Self {
        let label = "compute_copy_to_texture_3d_volume";
        let shader_source = Cow::from(include_str!(
            "../../shaders/compute_copy_to_texture_3d_volume.wgsl"
        ));
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE), // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, true), // data
                layout_storage_texture_3d_write(
                    2,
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
        data: &NdGpuArray<f32, 3>,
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
            data,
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
        data: &NdGpuArray<f32, 3>,
        scale: f32,
    ) {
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
            .expect("ComputeCopyToTexture3DVolume uniform staging must succeed");

        let expected_shape = data_shape(grid_size, topology);
        assert_eq!(data.shape, [expected_shape[2], expected_shape[1], expected_shape[0]]);

        let pipeline = self.get_compute_pipeline(topology);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group:{:?}", self.label, topology)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &data.data),
                wgpu::BindGroupEntry {
                    binding: 2,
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

    /// Copies one directly stored scalar field into a 3D texture.
    #[allow(clippy::too_many_arguments)]
    pub fn create_pass(
        &mut self,
        command_encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        volume_view: &wgpu::TextureView,
        topology: Topology3D,
        params: &mut GpuBufferBinding<Params>,
        grid_size: [usize; 3],
        data: &NdGpuArray<f32, 3>,
        scale: f32,
    ) {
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

        let expected_shape = data_shape(grid_size, topology);
        assert_eq!(data.shape, [expected_shape[2], expected_shape[1], expected_shape[0]]);

        let pipeline = self.get_compute_pipeline(topology);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group:{:?}", self.label, topology)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &data.data),
                wgpu::BindGroupEntry {
                    binding: 2,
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

/// Shape of the source buffer in `(x, y, z)` order.
fn data_shape([nx, ny, nz]: [usize; 3], topology: Topology3D) -> [usize; 3] {
    match topology {
        Topology3D::EdgeX => [nx, ny + 1, nz + 1],
        Topology3D::EdgeY => [nx + 1, ny, nz + 1],
        Topology3D::EdgeZ => [nx + 1, ny + 1, nz],
        Topology3D::FaceX => [nx + 1, ny, nz],
        Topology3D::FaceY => [nx, ny + 1, nz],
        Topology3D::FaceZ => [nx, ny, nz + 1],
        Topology3D::Cell => [nx, ny, nz],
    }
}
