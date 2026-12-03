/// Shared WebGPU handles (`Instance`, `Adapter`, `Device`, `Queue`) that can be cloned cheaply
/// across a simulation engine and a window/surface host.
///
/// Sharing a single [`WgpuContext`] between headless [`ec_fdtd_3d::simulation::Simulation`] code
/// (Rust or Python) and the native desktop visualiser guarantees that swapchain surfaces created
/// on `instance` / `adapter` are compatible with the simulation's GPU buffers for zero-copy
/// live inspection.
#[derive(Clone)]
pub struct WgpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl WgpuContext {
    pub async fn new(limits: Option<wgpu::Limits>, label: Option<&str>) -> Result<Self, String> {
        #[cfg(target_arch = "wasm32")]
        let backends = wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL;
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

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
        })
    }

    pub async fn new_default() -> Result<Self, String> {
        Self::new(None, Some("ec_fdtd_device")).await
    }
}
