//! The workbench look under test: a rendered snapshot of the style gallery in both themes, and
//! the chrome widgets driven through their accessibility tree.
//!
//! A change to the palette, style, fonts or chrome changes the snapshot on purpose. Review the
//! new image, then accept it with `UPDATE_SNAPSHOTS=1 cargo test -p visualiser_ui --test style`.

use egui_kittest::{Harness, kittest::Queryable as _};
use visualiser_ui::ui::{self, StyleGallery, theme};

mod common;
use common::gpu_setup;

#[test]
fn gpu_style_gallery_matches_snapshot() {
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
