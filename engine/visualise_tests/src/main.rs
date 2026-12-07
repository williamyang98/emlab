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
fn parse_theme_preference(raw: Option<&str>) -> egui::ThemePreference {
    match raw {
        Some("dark") => egui::ThemePreference::Dark,
        Some("light") => egui::ThemePreference::Light,
        _ => egui::ThemePreference::System,
    }
}

#[cfg(target_arch = "wasm32")]
fn read_stored_theme(window: &web_sys::Window) -> egui::ThemePreference {
    let raw = window
        .local_storage()
        .ok()
        .flatten()
        .and_then(|storage| storage.get_item("vitepress-theme-appearance").ok().flatten());
    parse_theme_preference(raw.as_deref())
}

#[cfg(target_arch = "wasm32")]
fn install_web_theme_sync(window: &web_sys::Window, ctx: egui::Context) {
    use wasm_bindgen::JsCast as _;
    use wasm_bindgen::closure::Closure;

    ctx.set_theme(read_stored_theme(window));

    let expected_origin = window.location().origin().ok();

    let msg_ctx = ctx.clone();
    let msg_closure = Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |ev: web_sys::MessageEvent| {
        if let Some(ref origin) = expected_origin
            && ev.origin() != *origin
        {
            return;
        }
        let data = ev.data();
        let Ok(msg_type) = js_sys::Reflect::get(&data, &wasm_bindgen::JsValue::from_str("type")) else {
            return;
        };
        if msg_type.as_string().as_deref() != Some("impedance-lab:theme") {
            return;
        }
        let pref_str = js_sys::Reflect::get(&data, &wasm_bindgen::JsValue::from_str("preference"))
            .ok()
            .and_then(|v| v.as_string());
        msg_ctx.set_theme(parse_theme_preference(pref_str.as_deref()));
        msg_ctx.request_repaint();
    });
    let _ = window.add_event_listener_with_callback("message", msg_closure.as_ref().unchecked_ref());
    msg_closure.forget();

    let storage_closure = Closure::<dyn FnMut(web_sys::StorageEvent)>::new(move |ev: web_sys::StorageEvent| {
        if ev.key().as_deref() == Some("vitepress-theme-appearance") {
            ctx.set_theme(parse_theme_preference(ev.new_value().as_deref()));
            ctx.request_repaint();
        }
    });
    let _ = window.add_event_listener_with_callback("storage", storage_closure.as_ref().unchecked_ref());
    storage_closure.forget();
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
        let window = web_sys::window().expect("No browser window");
        let document = window.document().expect("No document");

        let canvas = document
            .get_element_by_id("ec_fdtd_canvas")
            .expect("Failed to find #ec_fdtd_canvas element")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("#ec_fdtd_canvas is not an HtmlCanvasElement");

        let window_for_theme = window.clone();
        let start_result = eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(move |cc| {
                    install_web_theme_sync(&window_for_theme, cc.egui_ctx.clone());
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
