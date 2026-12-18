//! Helpers shared by the rendered UI tests.

use std::sync::Arc;

use egui_wgpu::wgpu;


/// egui_kittest's own setup prefers a software adapter, but on Windows that is WARP, which can
/// fail to create a device. Prefer a real GPU, as the rest of this crate's GPU tests do, and keep
/// software adapters as the last resort (@pitfall(PIT-013)).
pub fn gpu_setup() -> egui_wgpu::WgpuSetup {
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup
        .instance_descriptor
        .backends
        .remove(wgpu::Backends::BROWSER_WEBGPU);
    setup.native_adapter_selector = Some(Arc::new(|adapters, _surface| {
        let rank = |a: &wgpu::Adapter| {
            let info = a.get_info();
            let device = match info.device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::Other | wgpu::DeviceType::VirtualGpu => 2,
                wgpu::DeviceType::Cpu => 3,
            };
            let backend = match info.backend {
                wgpu::Backend::Metal | wgpu::Backend::Vulkan => 0,
                wgpu::Backend::Dx12 => 1,
                _ => 2,
            };
            (device, backend)
        };
        adapters
            .iter()
            .min_by_key(|a| rank(a))
            .cloned()
            .ok_or_else(|| "No adapter found".to_owned())
    }));
    egui_wgpu::WgpuSetup::CreateNew(setup)
}
