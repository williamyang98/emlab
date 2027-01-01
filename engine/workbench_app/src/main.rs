use workbench_app::app::wgpu_configuration;

#[cfg(not(target_arch = "wasm32"))]
mod cli;

/// Counts memory by the scope that allocated it, for `mem_track::snapshot`.
#[global_allocator]
static ALLOCATOR: mem_track::TrackingAllocator = mem_track::TrackingAllocator::new();

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    use app_assistant::{link, mcp, window::Agents};
    use clap::Parser as _;
    use workbench_app::app::{PageId, WorkbenchApp};

    let cli = cli::Cli::parse();
    env_logger::init();
    if let Some(cli::Command::Mcp) = cli.command {
        let file = link::default_file().expect("a home folder");
        let pages: Vec<_> = PageId::ALL.iter().map(|page| (page.title(), page.about())).collect();
        let app = link::Bridge::new(file);
        let (greet, call) = (|who| app.introduce(who), |tool: &str, args: &_| app.call(tool, args));
        let done = mcp::serve(&pages, std::io::stdin().lock(), std::io::stdout(), greet, call);
        return done.map_err(|e| eframe::Error::AppCreation(e.into()));
    }

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Impedance Lab Workbench")
            .with_inner_size([1440.0, 900.0]),
        wgpu_options: wgpu_configuration(),
        ..Default::default()
    };

    eframe::run_native(
        "Impedance Lab Workbench",
        native_options,
        Box::new(move |cc| {
            visualiser_ui::ui::theme::install(&cc.egui_ctx);
            let mut app = WorkbenchApp::new(PageId::Tests, None);
            if let Some(file) = link::default_file() {
                app = app.with_agents(Agents::new(&cc.egui_ctx, file, |settings| {
                    settings.is_on &= !cli.mcp_disable;
                    if cli.mcp_port.is_some() {
                        // Who names a port wants it on
                        (settings.is_on, settings.port) = (true, cli.mcp_port);
                    }
                }));
            }
            Ok(Box::new(app))
        }),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use wasm_bindgen::JsCast as _;

    workbench_app::register_jobs();
    // A Web Worker of the job pool runs this too, but it has no window, and only does what the page sends it
    if web_sys::window().is_none() {
        job_pool::start_worker();
        return;
    }

    // Before eframe creates the device, so that it sees every buffer and texture.
    gpu_common::memory::install_browser_hook();
    eframe::WebLogger::init(log::LevelFilter::Info).ok();

    let web_options = eframe::WebOptions {
        wgpu_options: wgpu_configuration(),
        ..Default::default()
    };

    wasm_bindgen_futures::spawn_local(async {
        let window = web_sys::window().expect("No browser window");
        let document = window.document().expect("No document");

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
                    visualiser_ui::ui::theme::install(&cc.egui_ctx);
                    Ok(Box::new(workbench_app::web::WebApp::new(cc)))
                }),
            )
            .await;

        // After an error the rest of the overlay stays, because it links to the home page
        let id = if start_result.is_ok() { "loading_overlay" } else { "loading_card" };
        let Some(element) = document.get_element_by_id(id) else { return };
        match start_result {
            Ok(()) => element.remove(),
            Err(err) => element.set_inner_html(&format!(
                "<div style='text-align:left;'>\
                 <h2>Failed to initialize WebGPU Workbench</h2>\
                 <p>This app requires a browser with WebGPU enabled (Chrome/Edge 113+, Firefox Nightly, or Safari 18+).</p>\
                 <pre style='white-space:pre-wrap;background:var(--card-bg);padding:12px;border-radius:6px;'>{err:?}</pre>\
                 </div>"
            )),
        }
    });
}
