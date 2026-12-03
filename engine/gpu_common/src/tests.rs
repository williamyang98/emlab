use std::sync::LazyLock;
use ndarray::{Array, Array3, Dim, Dimension, Ix, ShapeBuilder};
use crate::ndgpuarray::NdGpuArray;

static TEST_ADAPTER: LazyLock<wgpu::Adapter> = LazyLock::new(|| {
    let backends = wgpu::Backends::VULKAN
        | wgpu::Backends::GL
        | wgpu::Backends::METAL
        | wgpu::Backends::DX12;

    // compute only
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });

    let adapter = pollster::block_on(
        instance.request_adapter(&wgpu::RequestAdapterOptions::default())
    );
    let adapter = adapter.ok().unwrap();
    adapter
});

static TEST_DEVICE_QUEUE: LazyLock<(wgpu::Device, wgpu::Queue)> = LazyLock::new(|| {
    pollster::block_on(get_test_harness_with_limits(TEST_ADAPTER.limits()))
});

pub async fn get_test_harness() -> (wgpu::Device, wgpu::Queue) {
    TEST_DEVICE_QUEUE.clone()
}

pub async fn get_test_harness_with_limits(limits: wgpu::Limits) -> (wgpu::Device, wgpu::Queue) {
    let (device, queue) = TEST_ADAPTER
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu_common_test_device"),
            required_limits: limits,
            ..Default::default()
        })
        .await
        .expect("Failed to request test wgpu device");

    (device, queue)
}

pub async fn read_array<T, const N: usize>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    gpu: &NdGpuArray<T, N>,
) -> Array<T, Dim<[Ix; N]>>
where
    T: bytemuck::Pod,
    Dim<[Ix; N]>: Dimension,
    [usize; N]: ShapeBuilder<Dim = Dim<[Ix; N]>>,
{
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu_common_test_readback"),
        size: gpu.data.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut cpu: Array<T, Dim<[Ix; N]>> = Array::from_shape_fn(gpu.shape, |_| T::zeroed());
    gpu.mapped_read(queue, &mut cpu, &readback).await;
    cpu
}

pub fn fill_array3(cpu: &mut Array3<f32>, offset: f32) {
    let shape = cpu.raw_dim();
    *cpu = Array3::from_shape_fn(shape, |(k, j, i)| {
        offset + k as f32 * 100.0 + j as f32 * 10.0 + i as f32
    });
}