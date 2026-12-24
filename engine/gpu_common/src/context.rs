use std::sync::Arc;

use crate::{
    error::GpuError,
    poller::{PollDriver, PollMode},
    profiler::{self, DeviceProfiler},
    staging::{
        DEFAULT_STAGING_POOL_BUDGET_BYTES, DEFAULT_UPLOAD_POOL_BUDGET_BYTES, StagingPool,
        StagingPoolStats, UploadArenaPool, UploadPoolStats,
    },
    stream::GpuStream,
};

/// Shared WebGPU execution context owning `Device`, `Queue`, pooled readback/upload staging
/// allocators, and the cross-platform completion `PollDriver`.
///
/// Cheaply `Clone`-able: all clones share the same [`StagingPool`], [`UploadArenaPool`], and
/// background poller thread (when using [`PollMode::Background`] on native).
///
/// Supports both standalone creation ([`GpuContext::new`]) and zero-copy adoption of an
/// externally owned `Device`/`Queue` ([`GpuContext::from_device_queue`], e.g. from `eframe`).
#[derive(Clone)]
pub struct GpuContext {
    pub instance: Option<wgpu::Instance>,
    pub adapter: Option<wgpu::Adapter>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    staging_pool: Arc<StagingPool>,
    upload_pool: Arc<UploadArenaPool>,
    poller: Arc<PollDriver>,
    profiler: Arc<DeviceProfiler>,
}

/// How to create a [`wgpu::Instance`] here. The `WGPU_*` environment variables can change it, except for the backends.
///
/// DirectX 12 compiles shaders with FXC, which is part of Windows. By default, `wgpu` takes any `dxcompiler.dll` on
/// the `PATH` instead, and that can be one whose shaders the GPU refuses (`@pitfall(PIT-014)`).
pub fn instance_descriptor(backends: wgpu::Backends) -> wgpu::InstanceDescriptor {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    descriptor.backends = backends;
    descriptor.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc.with_env();
    descriptor
}

/// An adapter from the first of `attempts` that has a real GPU. The last one may also give a software adapter.
async fn first_gpu(attempts: &[wgpu::Backends]) -> Result<(wgpu::Instance, wgpu::Adapter), GpuError> {
    let mut why = String::from("nothing to try");
    for (i, &backends) in attempts.iter().enumerate() {
        let is_last = i + 1 == attempts.len();
        let instance = wgpu::Instance::new(instance_descriptor(backends));
        match instance.request_adapter(&wgpu::RequestAdapterOptions::default()).await {
            Ok(adapter) if is_last || adapter.get_info().device_type != wgpu::DeviceType::Cpu => {
                return Ok((instance, adapter));
            }
            Ok(_) => {}
            Err(err) => why = err.to_string(),
        }
    }
    Err(GpuError::Init(format!("Failed to find a suitable wgpu adapter: {why}")))
}

impl GpuContext {
    pub async fn new(
        limits: Option<wgpu::Limits>,
        label: Option<&str>,
    ) -> Result<Self, GpuError> {
        Self::new_with_poll_mode(limits, label, PollMode::default_for_target()).await
    }

    pub async fn new_with_poll_mode(
        limits: Option<wgpu::Limits>,
        label: Option<&str>,
        poll_mode: PollMode,
    ) -> Result<Self, GpuError> {
        #[cfg(target_arch = "wasm32")]
        let attempts = [wgpu::Backends::BROWSER_WEBGPU];
        // DirectX 12 takes over a second to list its adapters, so it is only asked if the first two have no GPU
        #[cfg(not(target_arch = "wasm32"))]
        let attempts = [
            wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            wgpu::Backends::DX12,
            wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12 | wgpu::Backends::GL,
        ];
        let (instance, adapter) = first_gpu(&attempts).await?;

        let required_limits = limits.unwrap_or_else(|| adapter.limits());
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label,
                required_limits,
                required_features: adapter.features() & profiler::OPTIONAL_FEATURES,
                ..Default::default()
            })
            .await
            .map_err(|err| GpuError::Init(format!("Failed to create wgpu device: {err}")))?;

        Ok(Self::from_parts(
            Some(instance),
            Some(adapter),
            device,
            queue,
            poll_mode,
        ))
    }

    pub async fn new_default() -> Result<Self, GpuError> {
        Self::new(None, Some("ec_fdtd_device")).await
    }

    /// Adopts an existing `wgpu::Device` and `wgpu::Queue` (e.g. from `eframe` or a JS `GPUDevice`).
    pub fn from_device_queue(
        device: wgpu::Device,
        queue: wgpu::Queue,
        poll_mode: PollMode,
    ) -> Self {
        Self::from_parts(None, None, device, queue, poll_mode)
    }

    pub(crate) fn from_parts(
        instance: Option<wgpu::Instance>,
        adapter: Option<wgpu::Adapter>,
        device: wgpu::Device,
        queue: wgpu::Queue,
        poll_mode: PollMode,
    ) -> Self {
        let staging_pool = StagingPool::new(device.clone(), DEFAULT_STAGING_POOL_BUDGET_BYTES);
        let upload_pool = UploadArenaPool::new(device.clone(), DEFAULT_UPLOAD_POOL_BUDGET_BYTES);
        let poller = PollDriver::new(device.clone(), Arc::clone(&staging_pool), poll_mode);
        let profiler = DeviceProfiler::for_device(&device, &queue);
        Self {
            instance,
            adapter,
            device,
            queue,
            staging_pool,
            upload_pool,
            poller,
            profiler,
        }
    }

    /// Creates a new ordered [`GpuStream`] bound to this context.
    pub fn stream(&self, label: Option<&str>) -> GpuStream {
        GpuStream::new(self.clone(), label)
    }

    pub fn poll_mode(&self) -> PollMode {
        self.poller.mode()
    }

    /// Non-blockingly polls the device once and reclaims any cancelled staging buffers.
    pub fn poll_once(&self) {
        self.poller.poll_once();
    }

    pub fn staging_pool(&self) -> &Arc<StagingPool> {
        &self.staging_pool
    }

    /// Updates the idle `MAP_READ` staging buffer cache budget (in bytes) for this context.
    pub fn set_staging_pool_budget_bytes(&self, max_bytes: u64) {
        self.staging_pool.set_max_cached_bytes(max_bytes);
    }

    pub fn upload_pool(&self) -> &Arc<UploadArenaPool> {
        &self.upload_pool
    }

    pub fn staging_stats(&self) -> StagingPoolStats {
        self.staging_pool.stats()
    }

    pub fn upload_stats(&self) -> UploadPoolStats {
        self.upload_pool.stats()
    }

    /// Whether compute passes on this device can be timed: the device was created with
    /// `wgpu::Features::TIMESTAMP_QUERY`. See [`crate::profiler`].
    pub fn supports_gpu_timestamps(&self) -> bool {
        self.profiler.supported()
    }

    /// The adapter this context created its device on; `None` for an adopted device
    /// ([`Self::from_device_queue`]).
    pub fn adapter_info(&self) -> Option<wgpu::AdapterInfo> {
        self.adapter.as_ref().map(|a| a.get_info())
    }

    pub(crate) fn profiler(&self) -> &Arc<DeviceProfiler> {
        &self.profiler
    }

    pub(crate) fn poller(&self) -> &PollDriver {
        &self.poller
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn gpu_is_searched_for_until_a_backend_has_one() {
        let native = wgpu::Backends::VULKAN | wgpu::Backends::METAL;
        let (_, expected) = pollster::block_on(first_gpu(&[native])).unwrap();
        // The first attempt has no adapters at all
        let attempts = [wgpu::Backends::empty(), native];
        let (_, found) = pollster::block_on(first_gpu(&attempts)).unwrap();
        assert_eq!(found.get_info().name, expected.get_info().name);
        assert!(pollster::block_on(first_gpu(&[wgpu::Backends::empty()])).is_err());
    }
}
