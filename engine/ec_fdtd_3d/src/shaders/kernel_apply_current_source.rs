// @bindings(wgpu) kernel_apply_current_source
use std::borrow::Cow;
use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    bindings::{layout_storage, layout_uniform, bind_gpu_buffer},
    ndgpuarray::{NdGpuArray, GpuBufferBinding},
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Params {
    pub data_size_x: u32,
    pub data_size_y: u32,
    pub data_size_z: u32,
    pub source_offset_x: u32,
    pub source_offset_y: u32,
    pub source_offset_z: u32,
    pub source_size_x: u32,
    pub source_size_y: u32,
    pub source_size_z: u32,
    pub i_source: f32,
    pub _pad_0: u32,
    pub _pad_1: u32,
}

pub const I_SOURCE_BYTE_OFFSET: u64 = std::mem::offset_of!(Params, i_source) as u64;

const _: () = {
    assert!(std::mem::size_of::<Params>() == 48);
    assert!(I_SOURCE_BYTE_OFFSET == 36);
    assert!(I_SOURCE_BYTE_OFFSET.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT));
};

pub struct KernelApplyCurrentSource {
    pub device: wgpu::Device,
    pub label: String,
    pub workgroup_size: Vector3<usize>,
    pub shader_source: Cow<'static, str>,
    pub shader_module: wgpu::ShaderModule,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub compute_pipeline: wgpu::ComputePipeline,
}


impl KernelApplyCurrentSource {
    pub fn new(device: wgpu::Device, workgroup_size: Vector3<usize>) -> Self {
        let label = "kernel_apply_current_source";
        let shader_source = Cow::from(include_str!("../../shaders/kernel_apply_current_source.wgsl")); 
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{label}:shader_module")),
            source: wgpu::ShaderSource::Wgsl(shader_source.clone()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{label}:bind_group_layout")),
            entries: &[
                layout_uniform(0, wgpu::ShaderStages::COMPUTE), // params
                layout_storage(1, wgpu::ShaderStages::COMPUTE, false ), // voltage
                layout_storage(2, wgpu::ShaderStages::COMPUTE, true ), // beta
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{label}:pipeline_layout")),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&format!("{label}:compute_pipeline")),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("main"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[
                    ("workgroup_size_x", workgroup_size.x as f64),
                    ("workgroup_size_y", workgroup_size.y as f64),
                    ("workgroup_size_z", workgroup_size.z as f64),
                ],
                zero_initialize_workgroup_memory: false,
            },
        });

        Self {
            device,
            label: label.to_owned(),
            workgroup_size,
            shader_source,
            shader_module,
            bind_group_layout,
            pipeline_layout,
            compute_pipeline,
        }
    }

    pub fn create_bind_group(
        &self,
        voltage: &NdGpuArray<f32, 3>,
        alpha: &NdGpuArray<f32, 3>,
        params: &GpuBufferBinding<Params>,
    ) -> wgpu::BindGroup {
        let [nz, ny, nx] = voltage.shape;
        assert_eq!(voltage.shape, [nz, ny, nx]);
        assert_eq!(alpha.shape, [nz, ny, nx]);
        assert_eq!(params.cpu.data_size_x as usize, nx);
        assert_eq!(params.cpu.data_size_y as usize, ny);
        assert_eq!(params.cpu.data_size_z as usize, nz);

        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{}:bind_group", self.label)),
            layout: &self.bind_group_layout,
            entries: &[
                bind_gpu_buffer(0, &params.gpu.data),
                bind_gpu_buffer(1, &voltage.data),
                bind_gpu_buffer(2, &alpha.data),
            ],
        })
    }

    pub fn create_pass_with_bind_group(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        source_size: Vector3<u32>,
        bind_group: &wgpu::BindGroup,
    ) {
        if source_size.x == 0 || source_size.y == 0 || source_size.z == 0 {
            return;
        }
        let dispatch_size: Vector3<u32> = Vector3 {
            x: (source_size.x as f32 / self.workgroup_size.x as f32).ceil() as u32,
            y: (source_size.y as f32 / self.workgroup_size.y as f32).ceil() as u32,
            z: (source_size.z as f32 / self.workgroup_size.z as f32).ceil() as u32,
        };
        let mut compute_pass = command_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(&format!("{}:compute_pass", self.label)),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(&self.compute_pipeline);
        compute_pass.set_bind_group(0, bind_group, &[]);
        compute_pass.dispatch_workgroups(dispatch_size.x, dispatch_size.y, dispatch_size.z);
    }

    pub fn create_pass(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        voltage: &NdGpuArray<f32, 3>,
        alpha: &NdGpuArray<f32, 3>,
        params: &GpuBufferBinding<Params>,
    ) {
        let bind_group = self.create_bind_group(voltage, alpha, params);
        let source_size = Vector3::new(
            params.cpu.source_size_x,
            params.cpu.source_size_y,
            params.cpu.source_size_z,
        );
        self.create_pass_with_bind_group(command_encoder, source_size, &bind_group);
    }
}
