//! Reusable 2D electrostatic Workbench shell (`Workbench2dUi<P>`) mirroring `visualiser_ui`'s
//! `[<Page Tabs> | Workbench | Profiler]` chrome for all 2D electrostatic pages
//! (`transmission_line_2d`, `via_25d`, …).

mod mesher_form;
mod viewport;
pub mod widgets;

use electrostatic_2d::{ContinuousScene2d, DiscreteScene2d, MeshReport2d, Solution2d, SolveProfile};
use gpu_common::memory::{WorkerHeap, record_worker_memory};
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    ui::{self, ViewBar, ViewTab, icon_text, icons},
};

pub use gpu_common::profiler::{CpuScope, ProfileSession, session as profile_session};
pub use viewport::{FieldComponent2d, Viewport2d};
pub use mesher_form::{Mesher2dFields, mesher_2d_panel};
// Moved to the shared UI crate; kept here for the pages that import it from this one.
pub use visualiser_ui::ui::PresetPicker;
pub use visualiser_ui::ui::with_dirty_outline;
pub use widgets::{param_dielectric_er_row, param_length_row, sub_tab_bar};

/// Replays a finished worker [`SolveProfile`] (from a native `std::thread` or a browser Dedicated
/// Web Worker) onto the `"electrostatic_worker"` lane of [`gpu_common::profiler`], and keeps the
/// memory a Web Worker reported for [`gpu_common::memory::MemorySnapshot`].
pub fn record_worker_profile(profile: &SolveProfile) {
    if let Some(memory) = &profile.memory {
        let heap = WorkerHeap {
            heap_bytes: memory.heap_bytes,
            peak_bytes: memory.peak_bytes,
        };
        let scopes = memory.scopes.iter();
        record_worker_memory(heap, scopes.map(|s| (s.path.clone(), s.live_bytes, s.peak_bytes)));
    }
    if profile.spans.is_empty() {
        return;
    }
    let end_ns = gpu_common::profiler::now_ns();
    let base_ns = end_ns.saturating_sub(profile.total_ns);
    let spans: Vec<(&'static str, u16, u64, u64)> = profile
        .spans
        .iter()
        .map(|s| {
            (
                s.kind.as_str(),
                s.depth,
                base_ns.saturating_add(s.start_offset_ns),
                base_ns.saturating_add(s.end_offset_ns),
            )
        })
        .collect();
    gpu_common::profiler::record_external_spans("electrostatic_worker", &spans);
}

/// Snapshot of the latest declared & meshed 2D scene and solved fields exposed to the shared
/// `Workbench` tab.
pub struct Workbench2dData<'a> {
    pub scene: Option<&'a ContinuousScene2d>,
    pub discrete: &'a DiscreteScene2d,
    pub report: &'a MeshReport2d,
    pub solutions: &'a [(String, Solution2d)],
}

/// Trait implemented by each 2D electrostatic feature page (`transmission_line_2d`, `via_25d`, …).
pub trait Page2d {
    /// Which of the page's own tabs is meant, such as its calculator. `()` for a page with only one.
    type Tab: Copy + PartialEq;

    /// The page's own tabs, which the view bar shows before the workbench.
    fn tabs(&self) -> Vec<ViewTab<Self::Tab>>;

    /// The tab that [`Self::page_ui`] draws.
    fn tab(&self) -> Self::Tab;

    /// Lets [`Self::page_ui`] draw `tab`, as its tab was clicked.
    fn set_tab(&mut self, _tab: Self::Tab) {}

    /// Whether the page draws the layers of a board, so that the view bar offers their colours.
    fn has_pcb_layers(&self) -> bool {
        false
    }

    /// Advances any in-flight background solves; called every frame regardless of active tab.
    fn poll(&mut self, ctx: &egui::Context);

    /// Whether a background solve is currently running.
    fn is_running(&self) -> bool;

    /// Renders the page-specific view of the current tab (e.g. 3-column calculator).
    fn page_ui(&mut self, ui: &mut egui::Ui);

    /// Latest meshed scene and solved 2D fields for the shared `Workbench` viewport & inspector.
    fn workbench_data(&self) -> Option<Workbench2dData<'_>>;
}

/// What a tab of the view bar shows.
#[derive(Clone, Copy, PartialEq)]
enum View<T> {
    Page(T),
    Workbench,
}

/// Standardised `[<Page Tabs> | Workbench | Profiler]` shell hosting a [`Page2d`] driver.
pub struct Workbench2dUi<P: Page2d> {
    driver: P,
    is_workbench: bool,
    viewport: Viewport2d,
    profiler: SharedProfiler,
}

impl<P: Page2d> Workbench2dUi<P> {
    pub fn new(driver: P) -> Self {
        Self {
            driver,
            is_workbench: false,
            viewport: Viewport2d::default(),
            profiler: SharedProfiler::default(),
        }
    }

    pub fn driver(&self) -> &P {
        &self.driver
    }

    pub fn driver_mut(&mut self) -> &mut P {
        &mut self.driver
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.profiler = profiler;
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.driver.poll(ui.ctx());
        let is_running = self.driver.is_running();

        let mut tabs: Vec<_> =
            self.driver.tabs().into_iter().map(|tab| tab.map_id(View::Page)).collect();
        tabs.push(ViewTab::workbench(View::Workbench));
        let view =
            if self.is_workbench { View::Workbench } else { View::Page(self.driver.tab()) };
        let picked = ViewBar::new("workbench_2d_view_bar", &tabs)
            .pcb_palette(self.driver.has_pcb_layers())
            .show(ui, view, &self.profiler, |ui, _| {
                if is_running {
                    ui.add_space(10.0);
                    ui.spinner();
                    ui.label("Solving 2D field...");
                }
            });
        match picked {
            Some(View::Page(tab)) => {
                self.is_workbench = false;
                self.driver.set_tab(tab);
            }
            Some(View::Workbench) => self.is_workbench = true,
            None => {}
        }

        if self.profiler.showing() {
            egui::CentralPanel::default().show(ui, |ui| {
                self.profiler.ui(ui);
            });
            return;
        }

        if let Some(data) = self.driver.workbench_data()
            && !data.report.warnings.is_empty()
        {
            egui::Panel::top("workbench_2d_mesh_warnings").show(ui, |ui| {
                for warning in &data.report.warnings {
                    let text = icon_text(icons::ICON_WARNING, format!("Mesh: {warning}"));
                    ui.colored_label(ui::Tone::Warn.in_ui(ui), text);
                }
            });
        }

        if self.is_workbench {
            let data = self.driver.workbench_data();
            self.viewport.ui(ui, data, is_running);
        } else {
            self.driver.page_ui(ui);
        }
    }
}

#[cfg(test)]
mod tests {
    use electrostatic_2d::{Mesher2d, Meshed2d, Shape2d};
    use egui_kittest::{Harness, kittest::Queryable as _};
    use visualiser_ui::ui::StyleGallery;

    use super::*;

    struct MeshedPage(Meshed2d);

    impl Page2d for MeshedPage {
        type Tab = ();

        fn tabs(&self) -> Vec<ViewTab<()>> {
            vec![ViewTab::new((), "Page")]
        }

        fn tab(&self) {}

        fn poll(&mut self, _: &egui::Context) {}

        fn is_running(&self) -> bool {
            false
        }

        fn page_ui(&mut self, _: &mut egui::Ui) {}

        fn workbench_data(&self) -> Option<Workbench2dData<'_>> {
            let (scene, discrete, report) = &self.0;
            Some(Workbench2dData { scene: Some(scene), discrete, report, solutions: &[] })
        }
    }

    #[test]
    fn the_view_bar_opens_and_closes_the_style_gallery() {
        let mut scene = ContinuousScene2d::cartesian();
        let plate = scene.add_net("plate");
        scene.add_conductor(plate, Shape2d::rect([0.0, 0.0], [1e-3, 1e-3]));
        let (discrete, report) = Mesher2d::new().max_cell(0.5e-3).mesh(&scene).unwrap();
        let mut harness = Harness::builder()
            .with_size([1200.0, 800.0])
            .with_accessibility_check(false)
            .with_context_setup(visualiser_ui::ui::theme::install)
            .build_ui_state(
                |ui, page: &mut Workbench2dUi<MeshedPage>| {
                    StyleGallery::window_ui(ui.ctx());
                    page.ui(ui);
                },
                Workbench2dUi::new(MeshedPage((scene, discrete, report))),
            );
        for is_open in [true, false] {
            harness
                .get_by_role_and_label(egui::accesskit::Role::Button, "Style gallery")
                .click_accesskit();
            harness.run();
            assert_eq!(StyleGallery::is_open(&harness.ctx), is_open);
            // Only the gallery has this text
            assert_eq!(harness.query_all_by_label("Strong text").count() > 0, is_open);
        }
    }

    #[test]
    fn every_page_shows_the_warnings_of_its_mesh() {
        let mut scene = ContinuousScene2d::cartesian();
        let plate = scene.add_net("plate");
        scene.add_conductor(plate, Shape2d::rect([0.0, 0.0], [1e-3, 1e-3]));
        let (discrete, mut report) = Mesher2d::new().max_cell(0.5e-3).mesh(&scene).unwrap();
        report.warnings.push("the grid is coarse".to_owned());
        let page = Workbench2dUi::new(MeshedPage((scene, discrete, report)));
        let mut harness = Harness::builder()
            .with_accessibility_check(false)
            .with_context_setup(visualiser_ui::ui::theme::install)
            .build_ui_state(|ui, page: &mut Workbench2dUi<MeshedPage>| page.ui(ui), page);
        harness.run();
        assert!(harness.query_by_label_contains("Mesh: the grid is coarse").is_some());

        harness.state_mut().driver_mut().0.2.warnings.clear();
        harness.run();
        assert!(harness.query_by_label_contains("Mesh:").is_none());
    }

    #[test]
    fn a_header_is_only_above_the_canvas() {
        let mut scene = ContinuousScene2d::cartesian();
        let plate = scene.add_net("plate");
        scene.add_conductor(plate, Shape2d::rect([0.0, 0.0], [1e-3, 1e-3]));
        let (discrete, report) = Mesher2d::new().max_cell(0.5e-3).mesh(&scene).unwrap();
        let mut harness = Harness::builder()
            .with_size([1200.0, 800.0])
            .with_accessibility_check(false)
            .with_context_setup(visualiser_ui::ui::theme::install)
            .build_ui_state(
                |ui, (viewport, page, has_data): &mut (Viewport2d, MeshedPage, bool)| {
                    let data = page.workbench_data().filter(|_| *has_data);
                    viewport.ui_with_header(ui, data, false, |ui| {
                        ui::title_bar(ui, "Slice", |_| ());
                    });
                },
                (Viewport2d::default(), MeshedPage((scene, discrete, report)), true),
            );
        harness.run();
        let title = |h: &Harness<'_, _>, name: &str| h.get_by_label(name).rect();
        let [layers, slice, probe] =
            ["Layers", "Slice", "Cursor Probe"].map(|name| title(&harness, name));
        assert!(layers.right() < slice.left() && slice.right() < probe.left());
        assert!((layers.center().y - slice.center().y).abs() < 1.0);

        // It must stay when the chosen scene can't be shown, so that another can be chosen
        harness.state_mut().2 = false;
        harness.run();
        assert!(harness.query_by_label("Slice").is_some());
        assert!(harness.query_by_label("Layers").is_none());
    }
}
