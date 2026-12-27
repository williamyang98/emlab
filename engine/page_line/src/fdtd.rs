//! The 3D run of a line, and the checks of it.

use design_runs::Solver3d;
use gpu_common::GpuContext;
use pcb_stackup::LengthUnit;
use rf_math::LineTarget;
use transmission_line_3d::{
    Line3d, LineConfig, TransmissionLineProbeSet, TransmissionLineResults, TransmissionLineSimulation,
};
use visualiser_ui::{
    geometry_inspector::SceneGeometry,
    pulsed_driver::PulsedBake,
    report::{MetricCheck, MetricStatus},
    ui::{self, MetricRow},
};

/// How far 3D may be from the formula.
const FORMULA_TOLERANCE: f64 = 0.08;

/// The 3D solver.
pub struct SolverFdtd;

impl Solver3d for SolverFdtd {
    type Design = Line3d;
    type Results = TransmissionLineResults;
    type Run = TransmissionLineProbeSet;

    const RUN_TITLE: &'static str = "Line Run";

    fn bake(ctx: &GpuContext, design: &Line3d) -> Result<PulsedBake<TransmissionLineProbeSet>, String> {
        let stream = ctx.stream(Some("line_page"));
        let (simulation, scene, discrete, report) = TransmissionLineSimulation::from_config(stream, design.clone())?;
        let (sim, run) = simulation.into_parts();
        Ok(PulsedBake {
            title: format!("3D Line ({})", design.label),
            z_slice: run.trace_z,
            sim,
            run,
            geometry: SceneGeometry { scene, discrete, report },
        })
    }

    fn design_of(run: &TransmissionLineProbeSet) -> &Line3d {
        &run.config
    }

    fn validate(design: &Line3d) -> Result<(), String> {
        design.validate()
    }

    fn gives_the_same(a: &Line3d, b: &Line3d) -> bool {
        // Most often they are equal
        a == b || a.runs_like(b)
    }

    fn is_complete(results: &TransmissionLineResults) -> bool {
        results.complete
    }

    fn changes(from: &Line3d, to: &Line3d, unit: LengthUnit) -> Vec<String> {
        to.changes_in_3d_since(from, unit)
    }

    fn checks_ui(
        ui: &mut egui::Ui,
        run: &TransmissionLineProbeSet,
        design: &Line3d,
        results: &TransmissionLineResults,
    ) {
        let mesh = &run.mesh;
        let [x, y, z] = mesh.grid_size;
        ui.weak(format!("Grid: {x}×{y}×{z} ({} cells)  |  dt = {:.1} fs", mesh.cells, mesh.dt_s * 1e15));
        ui.separator();
        if results.complete && results.analytics.is_none() {
            // Nothing to check them against
            let values = values(design, results).map(|(target, value)| (target.name(), text(target, value)));
            ui::info_grid(ui, "line:run_values", values);
            ui.weak("No formula covers this kind of line, so nothing is checked.");
            return;
        }
        let metrics = run_metrics(design, results);
        ui::metrics_table(ui, "line:run_metrics", "Metric", metrics.iter().map(MetricRow::from));
    }
}

/// What the run has measured of what the line has.
fn values(design: &LineConfig, results: &TransmissionLineResults) -> impl Iterator<Item = (LineTarget, f64)> {
    let modes = results.modes();
    design.targets().into_iter().filter_map(move |target| Some((target, target.read(&modes)?)))
}

fn text(target: LineTarget, value: f64) -> String {
    if target.is_impedance() { format!("{value:.2} Ω") } else { format!("{value:.3}") }
}

/// The values of a run against the formula, or how far the run is. Empty where there is no formula.
pub fn run_metrics(design: &LineConfig, results: &TransmissionLineResults) -> Vec<MetricCheck> {
    if !results.complete {
        return vec![MetricCheck {
            name: "Pulse progress".to_owned(),
            measured: format!("{} / {} steps", results.steps_completed, results.total_steps),
            expected: "Complete".to_owned(),
            error: "—".to_owned(),
            status: MetricStatus::Pending,
        }];
    }
    let check = |(target, value): (LineTarget, f64)| {
        let formula = target.read(&results.analytics?.modes())?;
        let error = value / formula - 1.0;
        Some(MetricCheck {
            name: target.name().to_owned(),
            measured: text(target, value),
            expected: format!("{} ±{:.0} %", text(target, formula), 100.0 * FORMULA_TOLERANCE),
            error: format!("{:+.2} %", 100.0 * error),
            status: if error.abs() <= FORMULA_TOLERANCE { MetricStatus::Pass } else { MetricStatus::Fail },
        })
    };
    // The coupling is a small difference of two large numbers, so its error says little
    values(design, results).filter(|(target, _)| *target != LineTarget::CouplingK).filter_map(check).collect()
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use design_runs::FdtdDriver;
    use rf_math::LineParam;
    use visualiser_ui::{driver::SimSource as _, kittest};

    use super::*;

    #[test]
    fn gpu_pausing_and_restarting_do_not_change_the_results() {
        fn finish(driver: &mut FdtdDriver<SolverFdtd>) {
            let started = std::time::Instant::now();
            while driver.poll().repaint || driver.status().is_running {
                assert!(started.elapsed().as_secs() < 60, "the run did not finish");
                if driver.status().is_running {
                    driver.step(64);
                }
            }
        }
        let rs = kittest::shared_render_state();
        let mut line = Line3d(LineConfig::microstrip_50ohm_fr4());
        line.settings_3d.resolution_m *= 2.0;
        let mut driver = FdtdDriver::<SolverFdtd>::new(rs.device.clone(), rs.queue.clone(), line.clone()).unwrap();
        assert!(!driver.status().is_running, "it only holds the design");
        let geometry = driver.scene_geometry().expect("the declared scene");
        geometry.check_matches(&driver.field_data()).unwrap();
        let printed = |driver: &FdtdDriver<SolverFdtd>| {
            let (design, results) = driver.latest().expect("a finished run");
            format!("{design:?} {results:?}")
        };
        driver.set_running(true);
        finish(&mut driver);
        let uninterrupted = printed(&driver);

        driver.set_running(true);
        assert_eq!(driver.status().current_step, 0, "a finished run starts over");
        driver.set_running(false);
        driver.step(500);
        driver.set_running(false);
        finish(&mut driver);
        assert_eq!(driver.status().current_step, 500);
        assert!(driver.going().is_some_and(|going| going.is_paused));
        driver.set_running(true);
        finish(&mut driver);
        assert!(printed(&driver) == uninterrupted);

        // Start runs the design, and nothing while it is invalid
        let mut invalid = line.clone();
        invalid.settings_3d.resolution_m = -1.0;
        driver.set_design(&invalid, LengthUnit::Mm);
        assert!(driver.cannot_start().is_some());
        driver.set_running(true);
        driver.step(1);
        assert!(!driver.status().is_running && *driver.live_design() == line);
        assert!(printed(&driver) == uninterrupted, "the last good run stays");
        let mut edited = line.clone();
        edited.set_param(LineParam::TraceWidth, 2.0e-3);
        driver.set_design(&edited, LengthUnit::Mm);
        assert_eq!(driver.cannot_start(), None);
        driver.set_running(true);
        assert!(driver.status().is_running && *driver.live_design() == edited);
        let after = driver.scene_geometry().unwrap();
        assert!(!std::sync::Arc::ptr_eq(&geometry, &after));
        after.check_matches(&driver.field_data()).unwrap();
        driver.reset();
        assert_eq!((driver.status().is_running, driver.status().current_step), (false, 0));
    }
}
