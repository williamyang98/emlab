//! The checks of a 3D run, and the panel that shows them beside its fields.

use via_3d::ViaProbeSet;
use via_design::{ViaConfig, ViaResults};
use visualiser_ui::{
    report::{MetricCheck, MetricStatus},
    ui::{self, MetricRow},
};

/// Ring-down threshold matching the coaxial-via scenario check (2% of peak).
const RING_DOWN_PCT: f64 = 2.0;

/// How the checks of a run went, or how far it is.
pub fn run_metrics(cfg: &ViaConfig, res: &ViaResults) -> Vec<MetricCheck> {
    let mut metrics = Vec::new();

    if !res.complete {
        metrics.push(MetricCheck {
            name: "Pulse progress".to_owned(),
            measured: format!("{} / {} steps", res.steps_completed, res.total_steps),
            expected: "Complete".to_owned(),
            error: "—".to_owned(),
            status: MetricStatus::Pending,
        });
        return metrics;
    }

    if let Some(via_z) = &res.via_impedance
        && let (Some(z0), Some(theory)) = (via_z.median_z0_ohms, via_z.theory_2d_ohms)
    {
        let err = z0 / theory - 1.0;
        let tol = cfg.coax_z0_tolerance();
        metrics.push(MetricCheck {
            name: "Via Z0 (two-plane)".to_owned(),
            measured: format!("{z0:.2} Ω"),
            expected: format!("{theory:.2} Ω (±{:.1}%)", 100.0 * tol),
            error: format!("{:+.2}%", 100.0 * err),
            status: if err.abs() <= tol {
                MetricStatus::Pass
            } else {
                MetricStatus::Fail
            },
        });
    }

    if let Some(tdr) = &res.tdr {
        if let Some(coax_tdr) = tdr.via_core_ohms {
            metrics.push(MetricCheck {
                name: "Core TDR level".to_owned(),
                measured: format!("{coax_tdr:.2} Ω"),
                expected: format!("{:.1} Ω nom.", cfg.port_ohms),
                error: "—".to_owned(),
                status: MetricStatus::Pass,
            });
        }
        if let (Some(lo), Some(hi)) = (tdr.z_min_ohms, tdr.z_max_ohms) {
            metrics.push(MetricCheck {
                name: "TDR range".to_owned(),
                measured: format!("{lo:.1} – {hi:.1} Ω"),
                expected: format!("{:.1} Ω nom.", cfg.port_ohms),
                error: format!("Δ {:.1} Ω", hi - lo),
                status: MetricStatus::Pass,
            });
        }
    }

    if let Some(tail) = res.tail_pct_of_peak {
        metrics.push(MetricCheck {
            name: "Board rang down".to_owned(),
            measured: format!("{tail:.2}% of peak"),
            expected: format!("< {RING_DOWN_PCT:.1}%"),
            error: "—".to_owned(),
            status: if tail < RING_DOWN_PCT {
                MetricStatus::Pass
            } else {
                MetricStatus::Fail
            },
        });
    }

    metrics
}

/// The mesh of `run`, and the [checks](run_metrics) of `shown`, which can be of an earlier run.
pub fn run_summary_ui(ui: &mut egui::Ui, run: &ViaProbeSet, shown: (&ViaConfig, &ViaResults)) {
    let m = &run.mesh;
    ui.weak(format!(
        "Grid: {}×{}×{} ({} cells)  |  dt = {:.1} fs",
        m.grid_size[0],
        m.grid_size[1],
        m.grid_size[2],
        m.cells,
        m.dt_s * 1e15
    ));
    ui.separator();
    let metrics = run_metrics(shown.0, shown.1);
    ui::metrics_table(ui, "via:run_metrics", "Metric", metrics.iter().map(MetricRow::from));
}
