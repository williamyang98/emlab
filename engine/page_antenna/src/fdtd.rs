//! The 3D run of every antenna but the array. That of an array is in [`crate::array`].

use antenna_3d::{AntennaConfig, AntennaResults, AntennaRun, AntennaSimulation};
use design_runs::Solver3d;
use gpu_common::GpuContext;
use pcb_stackup::LengthUnit;
use visualiser_ui::{
    geometry_inspector::SceneGeometry,
    pulsed_driver::PulsedBake,
    report::{MetricCheck, RadiationPattern3D},
    ui::{self, MetricRow},
};

use crate::design::single_changes;

/// The 3D solver.
pub struct Antenna3d;

pub type FdtdDriver = design_runs::FdtdDriver<Antenna3d>;

fn name(config: &AntennaConfig) -> &'static str {
    match config {
        AntennaConfig::Patch(_) => "Patch Antenna",
        AntennaConfig::InvertedF(_) => "Inverted-F Antenna",
        AntennaConfig::Slot(_) => "Slot Antenna",
    }
}

impl Solver3d for Antenna3d {
    type Design = AntennaConfig;
    type Results = AntennaResults;
    type Run = AntennaRun;

    const RUN_TITLE: &'static str = "Antenna Run";
    const JOB: &'static str = "the tuning";

    fn bake(ctx: &GpuContext, design: &AntennaConfig) -> Result<PulsedBake<AntennaRun>, String> {
        let stream = ctx.stream(Some("antenna_page"));
        let (simulation, scene, discrete, report) = AntennaSimulation::from_config(stream, design.clone())?;
        let (sim, run) = simulation.into_parts();
        Ok(PulsedBake {
            title: format!("3D {}", name(design)),
            z_slice: run.substrate_z_mid,
            sim,
            run,
            geometry: SceneGeometry { scene, discrete, report },
        })
    }

    fn design_of(run: &AntennaRun) -> &AntennaConfig {
        &run.config
    }

    fn validate(design: &AntennaConfig) -> Result<(), String> {
        design.validate()
    }

    fn gives_the_same(a: &AntennaConfig, b: &AntennaConfig) -> bool {
        a.gives_the_same(b)
    }

    fn is_complete(results: &AntennaResults) -> bool {
        results.complete && results.far_field.is_some()
    }

    fn is_alike(a: &AntennaConfig, b: &AntennaConfig) -> bool {
        std::mem::discriminant(a) == std::mem::discriminant(b)
    }

    fn changes(from: &AntennaConfig, to: &AntennaConfig, unit: LengthUnit) -> Vec<String> {
        single_changes(from, to, unit)
    }

    fn radiation_pattern(run: &AntennaRun, results: &AntennaResults) -> Option<RadiationPattern3D> {
        Some(results.far_field.as_ref()?.pattern_3d(name(&run.config), run.far_field_box().center_cells()))
    }

    fn checks_ui(ui: &mut egui::Ui, run: &AntennaRun, _design: &AntennaConfig, results: &AntennaResults) {
        let [x, y, z] = run.mesh.grid_size;
        ui.weak(format!("Grid: {x}×{y}×{z} ({} cells)  |  dt = {:.1} fs", run.mesh.cells, run.mesh.dt_s * 1e15));
        ui.separator();
        ui::metrics_table(ui, "antenna:run_metrics", "Metric", [died_down(results)].iter().map(MetricRow::from));
    }
}

/// Whether the run was long enough.
fn died_down(results: &AntennaResults) -> MetricCheck {
    const NAME: &str = "Antenna died down";
    let limit = format!("< {}", AntennaResults::MAX_DRIFT);
    match (results.s11_drift, results.was_long_enough()) {
        (Some(drift), Some(was_long_enough)) => {
            MetricCheck::evaluated(NAME, format!("S11 ± {drift:.4}"), limit, "in the last 15 %", was_long_enough)
        }
        _ => MetricCheck::pending(NAME, limit),
    }
}
