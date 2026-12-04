use std::sync::Arc;

use crate::{
    error::GpuError,
    poller::{PollDriver, PollMode},
    staging::{
        DEFAULT_STAGING_POOL_BUDGET_BYTES, DEFAULT_UPLOAD_POOL_BUDGET_BYTES, StagingPool,
        StagingPoolStats, UploadArenaPool, UploadPoolStats,
    },
    stream::GpuStream,
};

/// Shared WebGPU execution context owning `Device`, `Queue`, pooled readback/upload staging
/// allocators, and the cross-platform completion [`PollDriver`].
///
/// Cheaply `Clone`-able: all clones share the same [`StagingPool`], [`UploadArenaPool`], and
/// background poller thread (when using [`PollMode::Background`] on native).
///
/// Supports both standalone creation ([`GpuContext::new`]) and zero-copy adoption of an
/// externally owned `Device`/`Queue` ([`GpuContext::from_device_queue`], e.g. from `eframe` or
/// browser WebGPU JavaScript).
#[derive(Clone)]
pub struct GpuContext {
    pub instance: Option<wgpu::Instance>,
    pub adapter: Option<wgpu::Adapter>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    staging_pool: Arc<StagingPool>,
    upload_pool: Arc<UploadArenaPool>,
    poller: Arc<PollDriver>,
}

impl GpuContext {
    pub async fn new(
        limits: Option<wgpu::Limits>,
        label: Option<&str>,
        poll_mode: PollMode,
    ) -> Result<Self, GpuError> {
        let wgpu_ctx = WgpuContext::new_with_poll_mode(limits, label, poll_mode)
            .await
            .map_err(GpuError::Init)?;
        Ok(wgpu_ctx.gpu)
    }

    pub async fn new_default() -> Result<Self, GpuError> {
        Self::new(None, Some("ec_fdtd_device"), PollMode::default_for_target()).await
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
        Self {
            instance,
            adapter,
            device,
            queue,
            staging_pool,
            upload_pool,
            poller,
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

    pub fn upload_pool(&self) -> &Arc<UploadArenaPool> {
        &self.upload_pool
    }

    pub fn staging_stats(&self) -> StagingPoolStats {
        self.staging_pool.stats()
    }

    pub fn upload_stats(&self) -> UploadPoolStats {
        self.upload_pool.stats()
    }

    pub(crate) fn poller(&self) -> &PollDriver {
        &self.poller
    }
}

/// Shared WebGPU handles (`Instance`, `Adapter`, `Device`, `Queue`) that can be cloned cheaply
/// across a simulation engine and a window/surface host.
///
/// Sharing a single [`WgpuContext`] between headless [`ec_fdtd_3d::simulation::Simulation`] code
/// (Rust or Python) and the native desktop visualiser guarantees that swapchain surfaces created
/// on `instance` / `adapter` are compatible with the simulation's GPU buffers for zero-copy
/// live inspection.
///
/// Internally embeds a shared [`GpuContext`] so all clones also share the same [`StagingPool`],
/// [`UploadArenaPool`], and [`PollDriver`].
#[derive(Clone)]
pub struct WgpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    gpu: GpuContext,
}

impl WgpuContext {
    pub async fn new(limits: Option<wgpu::Limits>, label: Option<&str>) -> Result<Self, String> {
        Self::new_with_poll_mode(limits, label, PollMode::default_for_target()).await
    }

    pub async fn new_with_poll_mode(
        limits: Option<wgpu::Limits>,
        label: Option<&str>,
        poll_mode: PollMode,
    ) -> Result<Self, String> {
        #[cfg(target_arch = "wasm32")]
        let backends = wgpu::Backends::BROWSER_WEBGPU;
        #[cfg(not(target_arch = "wasm32"))]
        let backends = wgpu::Backends::VULKAN
            | wgpu::Backends::GL
            | wgpu::Backends::METAL
            | wgpu::Backends::DX12;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .map_err(|err| format!("Failed to find a suitable wgpu adapter: {err}"))?;

        let required_limits = limits.unwrap_or_else(|| adapter.limits());
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label,
                required_limits,
                ..Default::default()
            })
            .await
            .map_err(|err| format!("Failed to create wgpu device: {err}"))?;

        let gpu = GpuContext::from_parts(
            Some(instance.clone()),
            Some(adapter.clone()),
            device.clone(),
            queue.clone(),
            poll_mode,
        );

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            gpu,
        })
    }

    pub async fn new_default() -> Result<Self, String> {
        Self::new(None, Some("ec_fdtd_device")).await
    }

    /// Returns the shared [`GpuContext`] backing this `WgpuContext`.
    pub fn gpu_context(&self) -> &GpuContext {
        &self.gpu
    }

    /// Convenience shortcut to open a [`GpuStream`] on the shared [`GpuContext`].
    pub fn stream(&self, label: Option<&str>) -> GpuStream {
        self.gpu.stream(label)
    }
}

impl From<&WgpuContext> for GpuContext {
    fn from(ctx: &WgpuContext) -> Self {
        ctx.gpu.clone()
    }
}

impl From<WgpuContext> for GpuContext {
    fn from(ctx: WgpuContext) -> Self {
        ctx.gpu
    }
}
