use workbench_app::app::{PageId, RouteHandle, WorkbenchApp, wgpu_configuration};

/// Counts memory by the scope that allocated it, for `mem_track::snapshot`.
#[global_allocator]
static ALLOCATOR: mem_track::TrackingAllocator = mem_track::TrackingAllocator::new();

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    env_logger::init();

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
        Box::new(|cc| {
            visualiser_ui::ui::theme::install(&cc.egui_ctx);
            Ok(Box::new(WorkbenchApp::new(PageId::Tests3d, RouteHandle::default(), true)))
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
fn read_initial_page(window: &web_sys::Window) -> PageId {
    let search = window.location().search().ok().unwrap_or_default();
    let slug = web_sys::UrlSearchParams::new_with_str(&search)
        .ok()
        .and_then(|params| params.get("page"));
    slug.as_deref()
        .and_then(PageId::from_slug)
        .unwrap_or(PageId::Tests3d)
}

#[cfg(target_arch = "wasm32")]
fn install_web_bridges(window: &web_sys::Window, ctx: egui::Context, route_handle: RouteHandle) {
    use wasm_bindgen::JsCast as _;
    use wasm_bindgen::closure::Closure;

    ctx.set_theme(read_stored_theme(window));

    let expected_origin = window.location().origin().ok();

    let msg_ctx = ctx.clone();
    let msg_closure =
        Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |ev: web_sys::MessageEvent| {
            if let Some(ref origin) = expected_origin
                && ev.origin() != *origin
            {
                return;
            }
            let data = ev.data();
            let Ok(msg_type) =
                js_sys::Reflect::get(&data, &wasm_bindgen::JsValue::from_str("type"))
            else {
                return;
            };
            match msg_type.as_string().as_deref() {
                Some("impedance-lab:theme") => {
                    let pref_str =
                        js_sys::Reflect::get(&data, &wasm_bindgen::JsValue::from_str("preference"))
                            .ok()
                            .and_then(|v| v.as_string());
                    msg_ctx.set_theme(parse_theme_preference(pref_str.as_deref()));
                    msg_ctx.request_repaint();
                }
                Some("impedance-lab:route") => {
                    let page_str =
                        js_sys::Reflect::get(&data, &wasm_bindgen::JsValue::from_str("page"))
                            .ok()
                            .and_then(|v| v.as_string());
                    if let Some(page) = page_str.as_deref().and_then(PageId::from_slug) {
                        route_handle.set_page(page);
                        msg_ctx.request_repaint();
                    }
                }
                _ => {}
            }
        });
    let _ =
        window.add_event_listener_with_callback("message", msg_closure.as_ref().unchecked_ref());
    msg_closure.forget();

    let storage_closure =
        Closure::<dyn FnMut(web_sys::StorageEvent)>::new(move |ev: web_sys::StorageEvent| {
            if ev.key().as_deref() == Some("vitepress-theme-appearance") {
                ctx.set_theme(parse_theme_preference(ev.new_value().as_deref()));
                ctx.request_repaint();
            }
        });
    let _ = window
        .add_event_listener_with_callback("storage", storage_closure.as_ref().unchecked_ref());
    storage_closure.forget();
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

        let initial_page = read_initial_page(&window);
        let route_handle = RouteHandle::default();
        let window_for_bridges = window.clone();

        let start_result = eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(move |cc| {
                    visualiser_ui::ui::theme::install(&cc.egui_ctx);
                    install_web_bridges(
                        &window_for_bridges,
                        cc.egui_ctx.clone(),
                        route_handle.clone(),
                    );
                    Ok(Box::new(WorkbenchApp::new(
                        initial_page,
                        route_handle,
                        false,
                    )))
                }),
            )
            .await;

        if let Some(loading) = document.get_element_by_id("loading_overlay") {
            match start_result {
                Ok(()) => loading.remove(),
                Err(err) => {
                    loading.set_inner_html(&format!(
                        "<div style='max-width:600px;text-align:left;'>\
                         <h2>Failed to initialize WebGPU Workbench</h2>\
                         <p>This app requires a browser with WebGPU enabled (Chrome/Edge 113+, Firefox Nightly, or Safari 18+).</p>\
                         <pre style='white-space:pre-wrap;background:#111827;padding:12px;border-radius:6px;'>{err:?}</pre>\
                         </div>"
                    ));
                }
            }
        }
    });
}
