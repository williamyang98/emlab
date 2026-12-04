use ec_fdtd_scenarios::ScenarioId;
use visualise_tests::eframe_app::{WorkbenchApp, wgpu_configuration};

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    env_logger::init();

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("EC-FDTD 3D Validation Tests")
            .with_inner_size([1440.0, 900.0]),
        wgpu_options: wgpu_configuration(),
        ..Default::default()
    };

    eframe::run_native(
        "EC-FDTD 3D Validation Tests",
        native_options,
        Box::new(|cc| {
            let app = WorkbenchApp::new(cc, ScenarioId::Microstrip50OhmFr4)
                .map_err(|msg| -> Box<dyn std::error::Error + Send + Sync> { msg.into() })?;
            Ok(Box::new(app))
        }),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use wasm_bindgen::JsCast as _;

    eframe::WebLogger::init(log::LevelFilter::Info).ok();

    let web_options = eframe::WebOptions {
        wgpu_options: wgpu_configuration(),
        ..Default::default()
    };

    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window()
            .expect("No browser window")
            .document()
            .expect("No document");

        let canvas = document
            .get_element_by_id("ec_fdtd_canvas")
            .expect("Failed to find #ec_fdtd_canvas element")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("#ec_fdtd_canvas is not an HtmlCanvasElement");

        let start_result = eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(|cc| {
                    let app = WorkbenchApp::new(cc, ScenarioId::Microstrip50OhmFr4)
                        .map_err(|msg| -> Box<dyn std::error::Error + Send + Sync> { msg.into() })?;
                    Ok(Box::new(app))
                }),
            )
            .await;

        if let Some(loading) = document.get_element_by_id("loading_overlay") {
            match start_result {
                Ok(()) => loading.remove(),
                Err(err) => {
                    loading.set_inner_html(&format!(
                        "<div style='max-width:600px;text-align:left;'>\
                         <h2>Failed to initialize WebGPU EC-FDTD Workbench</h2>\
                         <p>This app requires a browser with WebGPU enabled (Chrome/Edge 113+, Firefox Nightly, or Safari 18+).</p>\
                         <pre style='white-space:pre-wrap;background:#111827;padding:12px;border-radius:6px;'>{err:?}</pre>\
                         </div>"
                    ));
                }
            }
        }
    });
}
