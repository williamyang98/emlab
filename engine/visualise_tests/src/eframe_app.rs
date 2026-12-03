//! Platform-agnostic `eframe::App` host for [`VisualiserUi<ScenarioDriver>`].
//!
//! Used by the standalone native desktop binary (`visualise_tests`) and structured so a `wasm32`
//! WebGPU entry point can mount the exact same [`WorkbenchApp`] onto an HTML canvas without changes.

use std::sync::Arc;

use ec_fdtd_scenarios::ScenarioId;
use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
use visualiser_ui::app::VisualiserUi;

use crate::scenario_ui::ScenarioDriver;

/// Builds the `egui_wgpu` configuration required by the EC-FDTD compute & 3D volume shaders
/// (compute-capable primary GPU backend on desktop, WebGPU on `wasm32`, no WebGL2 fallback).
pub fn wgpu_configuration() -> WgpuConfiguration {
    let mut create_new = WgpuSetupCreateNew::without_display_handle();
    #[cfg(target_arch = "wasm32")]
    {
        create_new.instance_descriptor.backends = wgpu::Backends::BROWSER_WEBGPU;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        create_new.instance_descriptor.backends =
            wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
    }
    create_new.power_preference =
        wgpu::PowerPreference::from_env().unwrap_or(wgpu::PowerPreference::HighPerformance);
    create_new.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ec_fdtd_visualise_tests_device"),
        required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
        ..Default::default()
    });

    WgpuConfiguration {
        wgpu_setup: WgpuSetup::CreateNew(create_new),
        ..Default::default()
    }
}

/// Standalone `eframe::App` hosting the EC-FDTD 3D Validation Tests Workbench.
pub struct WorkbenchApp {
    ui_app: VisualiserUi<ScenarioDriver>,
}

impl WorkbenchApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        initial_scenario: ScenarioId,
    ) -> Result<Self, String> {
        let render_state = cc.wgpu_render_state.as_ref().ok_or_else(|| {
            "eframe was not initialized with a WebGPU/wgpu render state".to_owned()
        })?;

        let driver = ScenarioDriver::new(
            render_state.device.clone(),
            render_state.queue.clone(),
            initial_scenario,
        )?;
        let mut ui_app = VisualiserUi::with_driver(
            render_state.device.clone(),
            render_state.queue.clone(),
            driver,
        );
        ui_app.on_egui_init(
            &mut render_state.renderer.write(),
            render_state.target_format,
        );
        Ok(Self { ui_app })
    }

    pub fn ui_app(&self) -> &VisualiserUi<ScenarioDriver> {
        &self.ui_app
    }

    pub fn ui_app_mut(&mut self) -> &mut VisualiserUi<ScenarioDriver> {
        &mut self.ui_app
    }
}

impl eframe::App for WorkbenchApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.ui_app.render_ui(ui);
        if let Some(render_state) = frame.wgpu_render_state() {
            self.ui_app
                .sync_renderer(&mut render_state.renderer.write());
        }
    }
}
