use std::sync::LazyLock;
use ndarray::Array3;
use crate::{GpuContext, PollMode};

static TEST_ADAPTER: LazyLock<wgpu::Adapter> = LazyLock::new(|| {
    // One backend: starting them all takes seconds, in every test binary. `WGPU_BACKEND` picks
    // another.
    let native = if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else {
        wgpu::Backends::VULKAN
    };
    let request = |backends| {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    };
    request(wgpu::Backends::from_env().unwrap_or(native))
        .or_else(|_| request(wgpu::Backends::all()))
        .expect("no GPU adapter (skip the tests that need one with `--skip gpu_`)")
});

static TEST_DEVICE_QUEUE: LazyLock<(wgpu::Device, wgpu::Queue)> = LazyLock::new(|| {
    pollster::block_on(get_test_harness_with_limits(TEST_ADAPTER.limits()))
});

static TEST_CONTEXT: LazyLock<GpuContext> = LazyLock::new(|| {
    let (device, queue) = TEST_DEVICE_QUEUE.clone();
    GpuContext::from_device_queue(device, queue, PollMode::default_for_target())
});

pub async fn get_test_harness() -> (wgpu::Device, wgpu::Queue) {
    TEST_DEVICE_QUEUE.clone()
}

pub async fn get_test_context() -> GpuContext {
    TEST_CONTEXT.clone()
}

pub async fn get_test_context_with_limits(limits: wgpu::Limits) -> GpuContext {
    let (device, queue) = get_test_harness_with_limits(limits).await;
    GpuContext::from_device_queue(device, queue, PollMode::default_for_target())
}

pub async fn get_test_harness_with_limits(limits: wgpu::Limits) -> (wgpu::Device, wgpu::Queue) {
    let (device, queue) = TEST_ADAPTER
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu_common_test_device"),
            required_limits: limits,
            required_features: TEST_ADAPTER.features() & crate::profiler::OPTIONAL_FEATURES,
            ..Default::default()
        })
        .await
        .expect("Failed to request test wgpu device");

    (device, queue)
}

pub fn fill_array3(cpu: &mut Array3<f32>, offset: f32) {
    let shape = cpu.raw_dim();
    *cpu = Array3::from_shape_fn(shape, |(k, j, i)| {
        offset + k as f32 * 100.0 + j as f32 * 10.0 + i as f32
    });
}