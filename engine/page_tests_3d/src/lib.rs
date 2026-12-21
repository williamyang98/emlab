//! Interactive 3D validation test page (`page_tests_3d`) complementing headless
//! `cargo test -p ec_fdtd_scenarios`.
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
use visualiser_ui::app::VisualiserUi;

use crate::scenario_ui::ScenarioDriver;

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

    pub fn ui_app_mut(&mut self) -> &mut VisualiserUi<ScenarioDriver> {
        &mut self.ui_app
    }

    /// Offers the host's profiler as a tab beside the workspace.
    pub fn set_profiler(&mut self, profiler: visualiser_ui::profiler_panel::SharedProfiler) {
        self.ui_app.set_profiler(profiler);
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        self.ui_app.render_ui(ui);
        if let Some(render_state) = render_state {
            self.ui_app
                .sync_renderer(&mut render_state.renderer.write());
        }
    }
}
