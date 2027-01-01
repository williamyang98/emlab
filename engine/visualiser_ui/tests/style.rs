//! The workbench look under test: a rendered snapshot of the style gallery in both themes, and
//! the chrome widgets driven through their accessibility tree.
//!
//! A change to the palette, style, fonts or chrome changes the snapshot on purpose. Review the
//! new image, then accept it with `UPDATE_SNAPSHOTS=1 cargo test -p visualiser_ui --test style`.

use egui_kittest::{Harness, kittest::Queryable as _};
use visualiser_ui::{
    kittest::gpu_setup,
    plot_panel::PolarPlotState,
    profiler_panel::SharedProfiler,
    report::{InfoRow, PlotData, PlotExport, PlotSeries, PolarPlotData, PolarPlotSeries},
    ui::{self, StyleGallery, ViewBar, ViewTab, theme},
};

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
                ui::page_tabs(ui, |ui| {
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

#[test]
fn dragging_the_edge_of_a_split_resizes_it_within_its_limits() {
    let mut harness = Harness::builder()
        .with_size([800.0, 300.0])
        .with_context_setup(theme::install)
        .build_ui_state(
            |ui, edge: &mut f32| {
                let split = ui::Split::left("test:split").default_size(300.0).min_size(200.0).leave(400.0);
                *edge = split.show(ui, |ui| ui.max_rect().right()).inner;
                ui::main_area(ui, |ui| ui.label("rest"));
            },
            0.0,
        );
    harness.run();
    let start = *harness.state();
    let mut drag_to = |x: f32| {
        harness.drag_at(egui::pos2(*harness.state(), 150.0));
        harness.run();
        harness.hover_at(egui::pos2(x, 150.0));
        harness.run();
        harness.drop_at(egui::pos2(x, 150.0));
        harness.run();
        *harness.state()
    };
    assert!((drag_to(start + 50.0) - (start + 50.0)).abs() <= 2.0);
    let narrowest = drag_to(0.0);
    assert!((narrowest - (start - 100.0)).abs() <= 2.0, "{narrowest}");
    let widest = drag_to(790.0);
    assert!(widest > start + 50.0 && widest <= 408.0, "{widest}");
}

#[test]
fn a_click_on_the_title_bar_or_its_button_folds_a_panel() {
    let mut harness = Harness::builder()
        .with_size([400.0, 300.0])
        .with_context_setup(theme::install)
        .build_ui(|ui| {
            ui::foldable_panel(ui, "test:open", "Open", false, |ui| {
                ui.label("first body");
            });
            ui::folded_panel(ui, "test:folded", "Folded", |ui| {
                ui.label("second body");
            });
        });
    harness.run();
    assert!(harness.query_by_label("first body").is_some());
    assert!(harness.query_by_label("second body").is_none());

    // Both titles are left of their button
    for title in ["Open", "Folded"] {
        let bar = harness.get_by_label(title).rect().center() + egui::vec2(60.0, 0.0);
        harness.drag_at(bar);
        harness.drop_at(bar);
        harness.run();
    }
    assert!(harness.query_by_label("first body").is_none());
    assert!(harness.query_by_label("second body").is_some());

    harness.get_by_label("Show Open").click();
    harness.run();
    assert!(harness.query_by_label("first body").is_some());
}

#[test]
fn a_pinned_panel_is_as_high_as_its_contents() {
    let mut harness = Harness::builder()
        .with_size([400.0, 600.0])
        .with_context_setup(theme::install)
        .build_ui_state(
            |ui, (lines, top): &mut (usize, f32)| {
                ui::pinned_panel(ui, "test:pinned", |ui| {
                    *top = ui.max_rect().top();
                    ui::panel(ui, "Selected", |ui| {
                        for _ in 0..*lines {
                            ui.label("line");
                        }
                    });
                });
                ui::panel_stack(ui, "test:rest", |ui| ui.label("rest"));
            },
            (1, 0.0),
        );
    let mut top_with = |lines: usize| {
        harness.state_mut().0 = lines;
        harness.run_steps(4);
        harness.state().1
    };
    let (one, five) = (top_with(1), top_with(5));
    assert!(five < one - 50.0, "{one} {five}");
    assert_eq!(top_with(1), one, "it shrinks again");
    assert!(top_with(100) > 100.0, "it leaves room for the rest");
}

#[test]
fn the_view_bar_switches_views_and_the_profiler() {
    struct Page {
        view: u8,
        profiler: SharedProfiler,
    }
    let mut harness = Harness::builder()
        .with_size([700.0, 100.0])
        .with_context_setup(theme::install)
        .build_ui_state(
            |ui, page: &mut Page| {
                let tabs = [ViewTab::new(0, "Designer"), ViewTab::workbench(1)];
                let picked =
                    ViewBar::new("test:view_bar", &tabs).show(ui, page.view, &page.profiler, |ui, _| {
                        ui.label("tools");
                    });
                page.view = picked.unwrap_or(page.view);
            },
            Page { view: 0, profiler: SharedProfiler::default() },
        );
    let mut click = |title: &str| {
        harness.get_by_label_contains(title).click();
        harness.run();
        assert!(harness.query_by_label("tools").is_some());
        (harness.state().view, harness.state().profiler.showing())
    };
    assert_eq!(click("Workbench"), (1, false));
    assert_eq!(click("Profiler"), (1, true));
    assert_eq!(click("Designer"), (0, false));
}

/// Where the tabs of a tool are in a row below, its profiler is there too.
#[test]
fn the_view_bar_leaves_the_profiler_to_the_row_below() {
    for is_in_view in [false, true] {
        let mut picked = None;
        let profiler = SharedProfiler::default();
        profiler.show(true);
        let mut harness = Harness::builder().with_size([700.0, 100.0]).with_context_setup(theme::install).build_ui(|ui| {
            let tabs = [ViewTab::new(0, "Importer"), ViewTab::new(1, "DC Power")];
            let bar = ViewBar::new("test:tools", &tabs).profiler_below(is_in_view);
            picked = bar.show(ui, 1, &profiler, |_, _| ()).or(picked);
        });
        assert!(harness.query_by_label_contains("Profiler").is_none());
        harness.get_by_label_contains("Importer").click();
        harness.run();
        drop(harness);
        assert_eq!(picked, Some(0));
    }
}

#[test]
fn a_narrow_view_bar_shows_the_shared_tabs_as_icons() {
    let mut harness = Harness::builder()
        .with_size([900.0, 100.0])
        .with_context_setup(theme::install)
        .build_ui_state(
            |ui, narrow: &mut bool| {
                let tabs = [ViewTab::new(0, "Calculator"), ViewTab::workbench(1)];
                let profiler = SharedProfiler::default();
                let _ = ViewBar::new("test:narrow_bar", &tabs).show(ui, 0, &profiler, |ui, is_narrow| {
                    *narrow = is_narrow;
                    let width = if is_narrow { 100.0 } else { 200.0 };
                    ui.allocate_space(egui::vec2(width, 20.0));
                });
            },
            false,
        );
    let mut resize = |width: f32| {
        harness.set_size(egui::vec2(width, 100.0));
        harness.run();
        let widths = ["Calculator", "Workbench"]
            .map(|name| harness.get_by_label_contains(name).rect().width());
        (*harness.state(), widths)
    };
    let (is_narrow, wide) = resize(900.0);
    assert!(!is_narrow);
    let (is_narrow, narrow) = resize(400.0);
    assert!(is_narrow);
    assert_eq!(narrow[0], wide[0], "the page's own tabs keep their titles");
    assert!(narrow[1] < wide[1] / 2.0, "{narrow:?} {wide:?}");
    assert_eq!(resize(900.0), (false, wide));
}

#[test]
fn every_plot_copies_its_own_data_in_each_format() {
    let [title, x_label, y_label] = ["Impedance", "f (GHz)", "Z0 (Ω)"].map(str::to_owned);
    let series = vec![PlotSeries::solid("3D", vec![[1.0, 50.5], [2.0, 51.0]])];
    let plot = PlotData { title, x_label, y_label, series };
    let polar = PolarPlotData {
        title: "Elevation".to_owned(),
        unit_label: "dBi".to_owned(),
        floor_db: -30.0,
        ceil_db: None,
        series: vec![PolarPlotSeries::solid("Live", vec![[-90.0, 1.0], [0.0, 7.5]])],
    };
    let context = [InfoRow::new("Array", "4 × 4 patches")];
    let table = PlotExport::from(plot.clone()).to_table_text();
    let polar_text = PlotExport { context: context.to_vec(), ..polar.clone().into() }.to_details_text();
    let mut harness = Harness::builder()
        .with_size([1500.0, 400.0])
        .with_context_setup(theme::install)
        .build_ui_state(
            |ui, state: &mut PolarPlotState| {
                ui.columns(3, |columns| {
                    ui::cartesian_plot(&mut columns[0], "first", &plot);
                    ui::plot_view(&mut columns[1], "polar", ui::PlotItem::Polar(&polar), &context, state);
                    ui::cartesian_plot(&mut columns[2], "last", &plot);
                });
            },
            PolarPlotState::default(),
        );
    harness.run();
    assert_eq!(harness.get_all_by_role_and_label(egui::accesskit::Role::Image, "Impedance").count(), 2);
    let pattern = visualiser_ui::kittest::description_of(&harness, "Elevation");
    assert_eq!(pattern, "Polar plot in dBi. Live is highest at 0°, with 7.5 dBi");
    let mut copy = |i: usize, format: &str| {
        let mut buttons: Vec<_> = harness.get_all_by_label("Copy data").collect();
        buttons.sort_by(|a, b| a.rect().left().total_cmp(&b.rect().left()));
        assert_eq!(buttons.len(), 3);
        buttons[i].click();
        harness.run_steps(2);
        harness.get_by_label(format).click();
        harness.step();
        let [text] = copied(harness.output())[..] else { panic!("nothing was copied") };
        let text = text.to_owned();
        harness.run_steps(2);
        text
    };
    assert_eq!(copy(0, "Copy table"), table);
    assert_eq!(copy(1, "Copy as text"), polar_text);
    let json = copy(2, "Copy JSON");
    assert!(json.contains(r#""x":[1.0,2.0],"y":[50.5,51.0]"#), "{json}");
    assert!(json.contains(r#""x":{"label":"f (GHz)","shown":["#), "{json}");
}

/// What the last frame put on the clipboard.
fn copied(output: &egui::FullOutput) -> Vec<&str> {
    let commands = output.platform_output.commands.iter();
    commands
        .filter_map(|command| match command {
            egui::OutputCommand::CopyText(text) => Some(text.as_str()),
            _ => None,
        })
        .collect()
}
