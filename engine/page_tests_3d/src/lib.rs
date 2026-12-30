//! Interactive 3D validation test page (`page_tests_3d`) complementing headless
//! `cargo test -p test_catalog`.
//!
//! Built on top of [`visualiser_ui`]'s reusable 3D/2D `egui` + `wgpu` widgets.
//!
//! `Tests3dPage` wraps a `VisualiserUi<ScenarioDriver>` that runs any of the built-in
//! scenarios, or the whole suite, with editable parameters. Declared scenarios also show their
//! geometry, Yee mesh and the geometry inspector in the 3D scene. The mesh-convergence
//! scenarios add a "Mesh comparison" tab (`mesh_comparison`): a table of each mesh's `Z0`
//! against Hammerstad-Jensen, the cross-mesh checks, and `Z0`-vs-cell-size and `Z0(f)` charts.

pub mod mesh_comparison;
mod run_state_view;
pub mod scenario_ui;

use ec_fdtd_scenarios::ScenarioId;
use ec_fdtd_scenarios::report::Report;
use visualiser_ui::{
    app::VisualiserUi, solver_report::report_solver,
    ui::{MaterialIcon, OtherParts, ViewId, ViewTab, icons},
};

use crate::scenario_ui::{SCENARIOS_VIEW, ScenarioDriver};

const TITLE: &str = "3D FDTD";
const ICON: MaterialIcon = icons::ICON_FACT_CHECK;
const HOVER: &str = "The 3D tests, the focused one, its plots and its family's views";

/// Host-agnostic 3D validation tests page wrapping [`VisualiserUi<ScenarioDriver>`].
pub struct Tests3dPage {
    ui_app: VisualiserUi<ScenarioDriver>,
}

impl Tests3dPage {
    pub fn new(
        render_state: &egui_wgpu::RenderState,
        initial_scenario: ScenarioId,
    ) -> Result<Self, String> {
        let driver = ScenarioDriver::new(
            render_state.device.clone(),
            render_state.queue.clone(),
            initial_scenario,
        )?;
        let gpu = driver.gpu_context().clone();
        let mut ui_app = VisualiserUi::with_driver(render_state.device.clone(), driver);
        ui_app.set_inspector_gpu(gpu);
        ui_app.on_egui_init(
            &mut render_state.renderer.write(),
            render_state.target_format,
        );
        Ok(Self { ui_app })
    }

    pub fn ui_app(&self) -> &VisualiserUi<ScenarioDriver> {
        &self.ui_app
    }

    /// The tabs of this page, for the bar of the other tests: the second is its workbench.
    pub fn tabs() -> [ViewTab<()>; 2] {
        let page = ViewTab::new((), TITLE).icon(ICON).hover(HOVER);
        [page, OtherParts { workbench_of: "3D", ..Default::default() }.workbench(())]
    }

    /// Shows the workbench, or the page that [`Self::open`] shows.
    pub fn show_workbench(&mut self, is_workbench: bool) {
        self.ui_app.set_view(if is_workbench { ViewId::WORKBENCH } else { SCENARIOS_VIEW });
    }

    /// Shows the tabs of the other tests beside its own.
    pub fn set_other_parts(&mut self, parts: OtherParts) {
        self.ui_app.set_other_parts(parts);
    }

    /// The part whose tab was clicked, if one was.
    pub fn take_picked_part(&mut self) -> Option<usize> {
        self.ui_app.take_picked_part()
    }

    /// Shows `id`, ready to start.
    pub fn open(&mut self, id: ScenarioId) -> Result<(), String> {
        self.ui_app.set_view(SCENARIOS_VIEW);
        self.ui_app.driver_mut().focus_scenario(id)
    }

    /// See [`ScenarioDriver::set_result`].
    pub fn set_result(&mut self, id: ScenarioId, report: &Report, steps: usize, has_passed: bool) {
        self.ui_app.driver_mut().set_result(id, report, steps, has_passed);
    }

    /// See [`ScenarioDriver::result`].
    pub fn result(&self, id: ScenarioId) -> Option<(&Report, bool)> {
        self.ui_app.driver().result(id)
    }

    /// Offers the host's profiler as a tab beside the workspace.
    pub fn set_profiler(&mut self, profiler: visualiser_ui::profiler_panel::SharedProfiler) {
        self.ui_app.set_profiler(profiler);
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        self.ui_app.render_ui(ui);
        report_solver(ui.ctx(), || self.ui_app.driver().solver_report());
        if let Some(render_state) = render_state {
            self.ui_app
                .sync_renderer(&mut render_state.renderer.write());
        }
    }
}
