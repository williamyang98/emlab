//! The 3D run of a via.

use design_runs::Solver3d;
use gpu_common::GpuContext;
use pcb_stackup::LengthUnit;
use via_3d::{ViaProbeSet, ViaSimulation};
use via_design::{ViaConfig, ViaResults};
use visualiser_ui::{geometry_inspector::SceneGeometry, pulsed_driver::PulsedBake};

use crate::run_summary::run_summary_ui;

pub use design_runs::Going;

/// The 3D solver.
pub struct Via3d;

pub type FdtdDriver = design_runs::FdtdDriver<Via3d>;
pub type InspectedRun = design_runs::InspectedRun<Via3d>;

impl Solver3d for Via3d {
    type Design = ViaConfig;
    type Results = ViaResults;
    type Run = ViaProbeSet;

    const RUN_TITLE: &'static str = "Via Run";

    fn bake(ctx: &GpuContext, design: &ViaConfig) -> Result<PulsedBake<ViaProbeSet>, String> {
        let stream = ctx.stream(Some("via_page"));
        let (simulation, scene, discrete, report) = ViaSimulation::from_config(stream, design.clone())?;
        let (sim, run) = simulation.into_parts();
        Ok(PulsedBake {
            title: format!("3D Via ({})", design.label()),
            z_slice: run.core_z_mid,
            sim,
            run,
            geometry: SceneGeometry { scene, discrete, report },
        })
    }

    fn design_of(run: &ViaProbeSet) -> &ViaConfig {
        &run.config
    }

    fn validate(design: &ViaConfig) -> Result<(), String> {
        design.validate()
    }

    fn gives_the_same(a: &ViaConfig, b: &ViaConfig) -> bool {
        a.is_same_in_3d(b)
    }

    fn is_complete(results: &ViaResults) -> bool {
        results.complete
    }

    fn changes(from: &ViaConfig, to: &ViaConfig, unit: LengthUnit) -> Vec<String> {
        to.changes_since(from, unit)
    }

    fn checks_ui(ui: &mut egui::Ui, run: &ViaProbeSet, design: &ViaConfig, results: &ViaResults) {
        run_summary_ui(ui, run, (design, results));
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::Arc;

    use egui_kittest::{Harness, kittest::{NodeT as _, Queryable as _}};
    use visualiser_ui::{
        driver::SimSource as _,
        kittest::shared_render_state,
        ui::{self, Action, Actions, theme},
    };

    use super::*;

    /// A driver below the toolbar of the 3D Workbench.
    fn harness() -> Harness<'static, FdtdDriver> {
        let rs = shared_render_state();
        let design = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[0]);
        let driver = FdtdDriver::new(rs.device.clone(), rs.queue.clone(), design).unwrap();
        Harness::builder()
            .with_size([900.0, 200.0])
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, driver: &mut FdtdDriver| {
                    let mut actions = Actions::default();
                    let (status, blocked) = (driver.status(), driver.cannot_start());
                    ui.horizontal(|ui| {
                        ui::playback_bar(ui, &status, blocked.as_deref(), &mut 1, false, &mut actions);
                    });
                    for action in actions {
                        match action {
                            Action::SetRunning(running) => driver.set_running(running),
                            Action::Step(steps) => driver.step(steps),
                            Action::Reset => driver.reset(),
                            _ => {}
                        }
                    }
                },
                driver,
            )
    }

    fn click(h: &mut Harness<'_, FdtdDriver>, label: &str) {
        h.run();
        // The first match: "Step" is also in "Steps/frame"
        h.get_all_by_label_contains(label).next().unwrap().click();
        h.run();
    }

    fn text(h: &Harness<'_, FdtdDriver>) -> String {
        h.state().run_progress().text
    }

    /// Changes the antipad of the design, which the page does before each frame.
    fn edit(h: &mut Harness<'_, FdtdDriver>, antipad_diameter_m: f64) {
        let design = ViaConfig { antipad_diameter_m, ..h.state().design().clone() };
        h.state_mut().set_design(&design, LengthUnit::Mm);
    }

    #[test]
    fn gpu_the_scene_fits_the_fields_of_every_run() {
        let mut h = harness();
        let driver = h.state_mut();
        assert!(!driver.status().is_running, "it waits to be started");
        let first = driver.scene_geometry().expect("the scene of the design");
        first.check_matches(&driver.field_data()).unwrap();
        assert!(Arc::ptr_eq(&first, &driver.scene_geometry().unwrap()));
        edit(&mut h, 1.2e-3);
        let driver = h.state_mut();
        driver.set_running(true);
        assert_eq!(driver.error(), None);
        let second = driver.scene_geometry().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        second.check_matches(&driver.field_data()).unwrap();
    }

    #[test]
    fn gpu_the_toolbar_runs_the_design_as_it_is_now() {
        let mut h = harness();
        assert_eq!(text(&h), "Not simulated");
        let good = h.state().design().antipad_diameter_m;

        // Start takes the edit, then pauses and resumes the same run
        edit(&mut h, 0.95 * good);
        click(&mut h, "Start");
        assert!(h.state().is_stepping() && *h.state().design() == *h.state().live_design());
        h.state_mut().step(10);
        assert!(text(&h).starts_with("Simulating — 10/"), "{}", text(&h));
        click(&mut h, "Pause");
        assert!(text(&h).starts_with("Paused — 10/"), "{}", text(&h));
        click(&mut h, "Start");
        assert!(text(&h).starts_with("Simulating — 10/"), "it carries on: {}", text(&h));
        // Reset goes back to the start and waits there
        click(&mut h, "Reset");
        assert_eq!(text(&h), "Not simulated");
        click(&mut h, "Step");
        assert!(text(&h).starts_with("Paused — 1/"), "{}", text(&h));
        edit(&mut h, 0.9 * good);
        click(&mut h, "Step");
        assert!(text(&h).starts_with("Paused — 1/"), "an edit is stepped from the start: {}", text(&h));
        assert!(*h.state().design() == *h.state().live_design());

        // An impossible design can't be started
        let loaded = h.state().live_design().clone();
        edit(&mut h, 1.0);
        for label in ["Start", "Step"] {
            h.run();
            let is_disabled = h.get_all_by_label_contains(label).next().unwrap().accesskit_node().is_disabled();
            assert!(is_disabled, "{label}");
        }
        h.state_mut().set_running(true);
        assert!(!h.state().is_stepping() && h.state().error().is_some());
        assert_eq!(*h.state().live_design(), loaded);
        // But a run can be paused meanwhile
        edit(&mut h, good);
        click(&mut h, "Start");
        assert!(h.state().is_stepping());
        edit(&mut h, 1.0);
        click(&mut h, "Pause");
        assert!(!h.state().is_stepping());
    }

    #[test]
    fn gpu_a_paused_optimiser_holds_between_its_runs_whatever_the_design_is() {
        let mut h = harness();
        let design = h.state().design().clone();
        h.state_mut().begin_job("Preparing");
        h.state_mut().run_in_job(&design, "Run 1".to_owned());
        assert!(text(&h).starts_with("Run 1 — "), "{}", text(&h));
        click(&mut h, "Pause");
        assert!(text(&h).starts_with("Paused, Run 1 — "), "{}", text(&h));
        h.state_mut().run_in_job(&design, "Run 2".to_owned());
        assert!(!h.state().is_stepping() && !h.state().status().is_running);
        edit(&mut h, 1.0);
        click(&mut h, "Start");
        assert!(h.state().is_stepping() && h.state().has_job());
        // Its results are its own, also when it can't run what it is given
        assert!(h.state_mut().take_job_results().is_none());
        let impossible = h.state().design().clone();
        h.state_mut().run_in_job(&impossible, "Run 3".to_owned());
        assert!(h.state_mut().take_job_results().unwrap().is_err());
        click(&mut h, "Reset");
        assert!(!h.state().has_job() && !h.state().status().is_running);
    }
}
