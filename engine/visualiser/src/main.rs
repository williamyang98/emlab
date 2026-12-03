use std::{cell::RefCell, rc::Rc};

use ec_fdtd_3d::setups::DipoleConfig;
use visualiser::window::{EguiApp, WinitApplication};
use visualiser_ui::{
    app::VisualiserUi,
    setup_config::{ExcitationConfig, SetupKind, SetupPreset},
};

struct DesktopApp(VisualiserUi);

impl EguiApp for DesktopApp {
    fn on_init(&mut self, renderer: &mut egui_wgpu::Renderer) {
        self.0.on_egui_init(renderer);
    }

    fn on_ui(&mut self, ui: &mut egui::Ui) {
        self.0.render_ui(ui);
    }

    fn on_command_encoder(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        renderer: &mut egui_wgpu::Renderer,
    ) {
        self.0.on_command_encoder(encoder, renderer);
    }
}

struct WgpuInit {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

async fn init_wgpu() -> WgpuInit {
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
        .expect("No adapter found");

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("main_device"),
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .expect("Failed to create wgpu device");

    WgpuInit {
        instance,
        adapter,
        device,
        queue,
    }
}

fn main() -> anyhow::Result<()> {
    env_logger::init();

    let WgpuInit {
        instance,
        adapter,
        device,
        queue,
    } = pollster::block_on(init_wgpu());

    let initial_preset = SetupPreset::Dipole(DipoleConfig::default());
    let initial_excitation = ExcitationConfig::for_setup(SetupKind::Dipole);

    let ui_app = VisualiserUi::new(
        device.clone(),
        queue.clone(),
        initial_preset,
        initial_excitation,
    )
    .map_err(anyhow::Error::msg)?;
    let desktop_app = Rc::new(RefCell::new(DesktopApp(ui_app)));

    let winit_event_loop = winit::event_loop::EventLoop::new()?;
    winit_event_loop.set_control_flow(winit::event_loop::ControlFlow::Wait);

    let mut winit_app = WinitApplication::new(instance, device, adapter, queue, desktop_app);
    let _result = winit_event_loop.run_app(&mut winit_app);

    Ok(())
}
