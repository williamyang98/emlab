//! The workbench look under test: a rendered snapshot of the style gallery in both themes, and
//! the chrome widgets driven through their accessibility tree.
//!
//! A change to the palette, style, fonts or chrome changes the snapshot on purpose. Review the
//! new image, then accept it with `UPDATE_SNAPSHOTS=1 cargo test -p visualiser_ui --test style`.

use std::sync::Arc;

use egui_kittest::{Harness, kittest::Queryable as _};
use egui_wgpu::wgpu;
use visualiser_ui::ui::{self, StyleGallery, theme};

/// egui_kittest's own setup prefers a software adapter, but on Windows that is WARP, which can
/// fail to create a device. Prefer a real GPU, as the rest of this crate's GPU tests do, and keep
/// software adapters as the last resort.
fn gpu_setup() -> egui_wgpu::WgpuSetup {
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

#[test]
fn style_gallery_matches_snapshot() {
    let mut harness = Harness::builder()
        .with_size([1100.0, 600.0])
        .with_pixels_per_point(1.0)
        .with_theme(egui::Theme::Dark)
        .with_context_setup(theme::install)
        .wgpu_setup(gpu_setup())
        .build_ui_state(
            |ui, gallery: &mut StyleGallery| {
                egui::CentralPanel::default().show(ui, |ui| gallery.ui(ui));
            },
            StyleGallery::default(),
        );
    harness.fit_contents();
    harness.run();
    harness.snapshot("style_gallery");
}

#[test]
fn chrome_tabs_are_tabs_that_select_on_click() {
    let mut harness = Harness::builder()
        .with_context_setup(theme::install)
        .build_ui_state(
            |ui, selected: &mut usize| {
                ui::tab_bar(ui, |ui| {
                    for (idx, title) in ["Setup", "Metrics"].into_iter().enumerate() {
                        if ui::tab(ui, *selected == idx, title).clicked() {
                            *selected = idx;
                        }
                    }
                });
            },
            0usize,
        );
    harness
        .get_by_role_and_label(egui::accesskit::Role::Tab, "Metrics")
        .click();
    harness.run();
    assert_eq!(*harness.state(), 1);
}
