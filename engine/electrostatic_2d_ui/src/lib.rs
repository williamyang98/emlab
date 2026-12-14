//! Reusable 2D electrostatic Workbench shell (`Workbench2dUi<P>`) mirroring `visualiser_ui`'s
//! `[<Page View> | Workbench | Profiler]` chrome for all 2D electrostatic pages
//! (`transmission_line_2d`, `single_ended_via_side_2d`, and future `via_top_2d`).

mod viewport;
pub mod widgets;

use electrostatic_2d::{ContinuousScene2d, DiscreteScene2d, MeshReport2d, Solution2d, SolveProfile};
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    ui::{self, MaterialIcon, icon_text, icons},
};

pub use gpu_common::profiler::{CpuScope, ProfileSession, session as profile_session};
pub use viewport::{FieldComponent2d, Viewport2d};
pub use widgets::{param_dielectric_er_row, param_length_row, sub_tab_bar, with_dirty_outline};

/// Replays a finished worker [`SolveProfile`] (from a native `std::thread` or a browser Dedicated
/// Web Worker) onto the `"electrostatic_worker"` lane of [`gpu_common::profiler`].
pub fn record_worker_profile(profile: &SolveProfile) {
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

/// Trait implemented by each 2D electrostatic feature page (`transmission_line_2d`,
/// `single_ended_via_side_2d`, `via_top_2d`, ...).
pub trait Page2d {
    /// Label of the page-specific view tab (e.g. `"Calculator"`).
    fn page_title(&self) -> &'static str {
        "Calculator"
    }

    /// Icon for the page-specific view tab.
    fn page_icon(&self) -> MaterialIcon {
        icons::ICON_TUNE
    }

    /// Advances any in-flight background solves; called every frame regardless of active tab.
    fn poll(&mut self, ctx: &egui::Context);

    /// Whether a background solve is currently running.
    fn is_running(&self) -> bool;

    /// Renders the page-specific view (e.g. 3-column calculator).
    fn page_ui(&mut self, ui: &mut egui::Ui);

    /// Latest meshed scene and solved 2D fields for the shared `Workbench` viewport & inspector.
    fn workbench_data(&self) -> Option<Workbench2dData<'_>>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveView {
    Page,
    Workbench,
}

/// Standardised `[<Page View> | Workbench | Profiler]` shell hosting a [`Page2d`] driver.
pub struct Workbench2dUi<P: Page2d> {
    driver: P,
    view: ActiveView,
    viewport: Viewport2d,
    profiler: SharedProfiler,
}

impl<P: Page2d> Workbench2dUi<P> {
    pub fn new(driver: P) -> Self {
        Self {
            driver,
            view: ActiveView::Page,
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
        let showing_profiler = self.profiler.showing();

        // Standardised view bar matching 3D VisualiserUi (`<Page> | Workbench | Profiler`)
        let frame =
            egui::Frame::side_top_panel(ui.style()).inner_margin(egui::Margin::symmetric(8, 0));
        egui::Panel::top("workbench_2d_view_bar")
            .frame(frame)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;

                    let on_page = !showing_profiler && self.view == ActiveView::Page;
                    if ui::tab(
                        ui,
                        on_page,
                        icon_text(self.driver.page_icon(), self.driver.page_title()),
                    )
                    .clicked()
                    {
                        self.view = ActiveView::Page;
                        self.profiler.show(false);
                    }

                    let on_wb = !showing_profiler && self.view == ActiveView::Workbench;
                    if ui::tab(ui, on_wb, icon_text(icons::ICON_LAYERS, "Workbench")).clicked() {
                        self.view = ActiveView::Workbench;
                        self.profiler.show(false);
                    }

                    if ui::tab(
                        ui,
                        showing_profiler,
                        icon_text(icons::ICON_SPEED, "Profiler"),
                    )
                    .clicked()
                    {
                        self.profiler.show(true);
                    }

                    if is_running {
                        ui.add_space(10.0);
                        ui.spinner();
                        ui.label("Solving 2D field...");
                    }
                });
            });

        if self.profiler.showing() {
            egui::CentralPanel::default().show(ui, |ui| {
                self.profiler.ui(ui);
            });
            return;
        }

        match self.view {
            ActiveView::Page => self.driver.page_ui(ui),
            ActiveView::Workbench => {
                let data = self.driver.workbench_data();
                self.viewport.ui(ui, data, is_running);
            }
        }
    }
}
