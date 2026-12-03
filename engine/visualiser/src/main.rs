use std::{
    cell::RefCell,
    rc::Rc,
    sync::{Arc, Mutex},
};
use ec_fdtd_3d::setups::DipoleConfig;
use futures::channel::mpsc;
use visualiser::{
    app::VisualiserApp,
    executor::{Executor, ExecutorCommand, SimulationStats},
    setup_config::{ExcitationConfig, SetupKind, SetupPreset},
    window::{UserEvent, WinitApplication},
};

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

    let wgpu_init = pollster::block_on(init_wgpu());
    let WgpuInit {
        instance,
        adapter,
        device,
        queue,
    } = wgpu_init;

    let initial_preset = SetupPreset::Dipole(DipoleConfig::default());
    let initial_excitation = ExcitationConfig::for_setup(SetupKind::Dipole);
    let initial_setup = initial_preset
        .build(device.clone())
        .expect("default dipole preset must be valid");

    let setup = Arc::new(Mutex::new(initial_setup));
    let stats = Arc::new(Mutex::new(SimulationStats::from_preset(&initial_preset)));
    let wgpu_lock = Arc::new(Mutex::new(()));

    let winit_event_loop = winit::event_loop::EventLoop::<UserEvent>::with_user_event().build()?;
    let (mut tx_executor_commands, rx_executor_commands) = mpsc::channel::<ExecutorCommand>(16);

    let mut executor = Executor::new(
        setup.clone(),
        stats.clone(),
        initial_excitation,
        rx_executor_commands,
        winit_event_loop.create_proxy(),
        device.clone(),
        queue.clone(),
        wgpu_lock.clone(),
    );

    let ui_app = VisualiserApp::new(
        setup,
        stats,
        initial_preset,
        initial_excitation,
        tx_executor_commands.clone(),
        wgpu_lock,
        device.clone(),
        queue.clone(),
    );
    let ui_app = Rc::new(RefCell::new(ui_app));

    let mut winit_app = WinitApplication::new(instance, device, adapter, queue, ui_app);
    winit_event_loop.set_control_flow(winit::event_loop::ControlFlow::Wait);

    let executor_thread = std::thread::spawn(move || {
        pollster::block_on(executor.run());
    });
    let _result = winit_event_loop.run_app(&mut winit_app);

    let _ = tx_executor_commands.try_send(ExecutorCommand::Terminate);
    executor_thread
        .join()
        .expect("Executor failed to join gracefully");

    Ok(())
}
