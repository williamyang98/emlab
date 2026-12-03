use ec_fdtd_scenarios::ScenarioId;
use visualiser::eframe_app::{WorkbenchApp, wgpu_configuration};

fn main() -> eframe::Result {
    env_logger::init();

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("EC-FDTD 3D Validation Workbench")
            .with_inner_size([1440.0, 900.0]),
        wgpu_options: wgpu_configuration(),
        ..Default::default()
    };

    eframe::run_native(
        "EC-FDTD 3D Validation Workbench",
        native_options,
        Box::new(|cc| {
            let app = WorkbenchApp::new(cc, ScenarioId::Microstrip50OhmFr4)
                .map_err(|msg| -> Box<dyn std::error::Error + Send + Sync> { msg.into() })?;
            Ok(Box::new(app))
        }),
    )
}
