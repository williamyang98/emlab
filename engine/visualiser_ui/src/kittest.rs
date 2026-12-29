//! Shared GPU setup and headless PNG rendering helpers for `egui_kittest` tests and visual UI
//! inspection (`@pitfall(PIT-013)`).
//!
//! Enable via `visualiser_ui = { path = "../visualiser_ui", features = ["tests"] }` in
//! `[dev-dependencies]`.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
};

use egui_kittest::kittest::NodeT as _;
use egui_wgpu::wgpu;

use crate::ui::theme;

fn adapter_rank(a: &wgpu::Adapter) -> (u8, u8) {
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
}

/// Returns an [`egui_wgpu::WgpuSetup`] for `egui_kittest` that prefers a real GPU across all
/// native backends and keeps software adapters as the last resort (`@pitfall(PIT-013)`).
///
/// `egui_kittest`'s own default prefers a software adapter (WARP on Windows, which can fail to
/// create a device). Respects `WGPU_BACKEND` when set.
pub fn gpu_setup() -> egui_wgpu::WgpuSetup {
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    let mut backends = wgpu::Backends::from_env().unwrap_or(setup.instance_descriptor.backends);
    backends.remove(wgpu::Backends::BROWSER_WEBGPU);
    setup.instance_descriptor = gpu_common::instance_descriptor(backends);
    setup.native_adapter_selector = Some(Arc::new(|adapters, _surface| {
        adapters
            .iter()
            .min_by_key(|a| adapter_rank(a))
            .cloned()
            .ok_or_else(|| {
                "no GPU adapter (skip the tests that need one with `--skip gpu_`)".to_owned()
            })
    }));
    egui_wgpu::WgpuSetup::CreateNew(setup)
}

fn shared_gpu() -> (wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    type Gpu = (wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue);
    static SHARED: OnceLock<Gpu> = OnceLock::new();
    SHARED
        .get_or_init(|| {
            let mut backends = wgpu::Backends::from_env().unwrap_or_else(wgpu::Backends::all);
            backends.remove(wgpu::Backends::BROWSER_WEBGPU);
            let instance = wgpu::Instance::new(gpu_common::instance_descriptor(backends));
            let adapters = pollster::block_on(instance.enumerate_adapters(backends));
            let adapter = adapters
                .into_iter()
                .min_by_key(adapter_rank)
                .expect("no GPU adapter (skip the tests that need one with `--skip gpu_`)");
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                    .expect("failed to request wgpu device for kittest");
            (instance, adapter, device, queue)
        })
        .clone()
}

/// Creates a fresh [`egui_wgpu::RenderState`] backed by a process-wide shared `wgpu` device
/// (`@pitfall(PIT-013)`).
///
/// Each call gets its own `egui_wgpu::Renderer` (so parallel tests never collide on managed
/// texture IDs or callback resources) while sharing one GPU device (avoiding `Device(Lost)` when
/// several tests run at once on Vulkan).
pub fn shared_render_state() -> egui_wgpu::RenderState {
    let (instance, adapter, device, queue) = shared_gpu();
    egui_kittest::wgpu::create_render_state(
        egui_wgpu::WgpuSetup::Existing(egui_wgpu::WgpuSetupExisting {
            instance,
            adapter,
            device,
            queue,
        }),
        egui_wgpu::RendererOptions::PREDICTABLE,
    )
}

/// Renders an `egui` UI closure headlessly on the GPU with the workbench theme installed and
/// saves the frame as a PNG.
///
/// Useful for visually inspecting a widget, card, diagram, or full page in Light and Dark themes
/// without launching `workbench_app`.
pub fn render_to_png(
    path: impl AsRef<Path>,
    size: impl Into<egui::Vec2>,
    ui_theme: egui::Theme,
    ui: impl FnMut(&mut egui::Ui),
) -> Result<(), Box<dyn std::error::Error>> {
    render_to_png_with_setup(path, size, ui_theme, |_| {}, ui)
}

/// Like [`render_to_png`], with a hook to install custom `egui_wgpu::Callback` renderers into the
/// [`egui_wgpu::RenderState`] (such as `design_preview::view::install`) before rendering.
pub fn render_to_png_with_setup(
    path: impl AsRef<Path>,
    size: impl Into<egui::Vec2>,
    ui_theme: egui::Theme,
    setup_render_state: impl FnOnce(&egui_wgpu::RenderState),
    mut ui: impl FnMut(&mut egui::Ui),
) -> Result<(), Box<dyn std::error::Error>> {
    let rs = shared_render_state();
    setup_render_state(&rs);
    let mut harness = egui_kittest::Harness::builder()
        .with_size(size)
        .with_pixels_per_point(1.0)
        .with_theme(ui_theme)
        .with_context_setup(theme::install)
        .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs))
        .build_ui(move |u| {
            egui::CentralPanel::default().show(u, |u| ui(u));
        });
    harness.run();
    let image = harness.render()?;
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    image.save(path)?;
    Ok(())
}

/// Returns the workspace `target/ui_previews` directory (or `$CARGO_TARGET_DIR/ui_previews` when
/// set), independent of which crate's test directory `cargo test` runs from.
pub fn preview_dir() -> PathBuf {
    if let Ok(target) = std::env::var("CARGO_TARGET_DIR") {
        return PathBuf::from(target).join("ui_previews");
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("target")
        .join("ui_previews")
}

/// Renders an `egui` UI closure in both Dark and Light themes to
/// `<preview_dir>/<name>_{dark,light}.png` and returns `(dark_path, light_path)`.
pub fn render_themes_to_png(
    name: &str,
    size: impl Into<egui::Vec2>,
    ui: impl FnMut(&mut egui::Ui),
) -> Result<(PathBuf, PathBuf), Box<dyn std::error::Error>> {
    render_themes_to_png_with_setup(name, size, |_| {}, ui)
}

/// Like [`render_themes_to_png`], with a hook to install custom `egui_wgpu::Callback` renderers
/// into each theme's [`egui_wgpu::RenderState`] before rendering.
pub fn render_themes_to_png_with_setup(
    name: &str,
    size: impl Into<egui::Vec2>,
    mut setup_render_state: impl FnMut(&egui_wgpu::RenderState),
    mut ui: impl FnMut(&mut egui::Ui),
) -> Result<(PathBuf, PathBuf), Box<dyn std::error::Error>> {
    let dir = preview_dir();
    let size = size.into();
    let dark = dir.join(format!("{name}_dark.png"));
    let light = dir.join(format!("{name}_light.png"));
    render_to_png_with_setup(&dark, size, egui::Theme::Dark, &mut setup_render_state, &mut ui)?;
    render_to_png_with_setup(&light, size, egui::Theme::Light, &mut setup_render_state, &mut ui)?;
    Ok((dark, light))
}

/// Every large area that takes clicks or drags but has no name, by its place on the screen. A screen reader, a test or
/// the assistant can't tell what those are, so a page should have none: see [`crate::ui::describe_view`].
pub fn views_without_name<S>(harness: &egui_kittest::Harness<'_, S>) -> Vec<egui::Rect> {
    use egui::accesskit::Action;

    const LARGE: egui::Vec2 = egui::vec2(120.0, 80.0);
    let nodes = harness.root().children_recursive();
    let nameless = nodes.filter(|node| {
        let node = node.accesskit_node();
        let has_name = [node.label(), node.value()].into_iter().flatten().any(|name| !name.is_empty());
        !has_name && node.data().supports_action(Action::Click)
    });
    nameless.map(|node| node.rect()).filter(|rect| rect.width() > LARGE.x && rect.height() > LARGE.y).collect()
}

/// What the view called `name` says that it shows.
pub fn description_of<S>(harness: &egui_kittest::Harness<'_, S>, name: &str) -> String {
    use egui_kittest::kittest::Queryable as _;

    let view = harness.get_by_role_and_label(egui::accesskit::Role::Image, name);
    view.accesskit_node().data().description().unwrap_or_default().to_owned()
}
