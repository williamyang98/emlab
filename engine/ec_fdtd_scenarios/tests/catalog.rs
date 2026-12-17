//! Runs the scenarios declared through a `ScenarioFamily` to their stop rule and checks their
//! declared expectations: one test per variant, named by its slug, so
//! `cargo test -p ec_fdtd_scenarios --test catalog lumped/` runs one namespace.

use ec_fdtd_scenarios::{AnyVariant, family_variants, report::MetricStatus};
use gpu_common::tests::get_test_context;
use libtest_mimic::{Arguments, Failed, Trial};

/// Scenarios that another test runs, to compare their meshes: `mesh_convergence.rs`, and, for the
/// slow meshes, `coax_via.rs`.
const RUN_ELSEWHERE: [&str; 3] = [
    "mesh_convergence/",
    "coax_via/cells_50um",
    "coax_via/cells_25um",
];

/// How many metrics and plots a scenario has to report: `(slug, metrics, plots)`. One that went
/// missing would not fail otherwise.
const REPORTED: [(&str, usize, usize); 2] =
    [("antenna/patch_10ghz", 5, 3), ("antenna/slot_10ghz", 6, 3)];

fn run(variant: &'static dyn AnyVariant) -> Result<(), Failed> {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let mut built = variant.config().build(ctx)?;
        let (stop, report) = built.run_to_stop().await;
        if !stop.converged() {
            return Err(format!("failed to decay: {stop:?}").into());
        }
        if report.all_passed() {
            let counts = (variant.slug(), report.metrics.len(), report.plots.len());
            let expected = REPORTED.iter().find(|r| r.0 == counts.0);
            if let Some(expected) = expected.filter(|&&r| r != counts) {
                return Err(format!("reported {counts:?}, expected {expected:?}").into());
            }
            return Ok(());
        }
        let rows: Vec<String> = report
            .metrics
            .iter()
            .filter(|m| m.status != MetricStatus::Pass)
            .map(|m| {
                format!(
                    "  [{:?}] {}: measured={} | expected={} | {}",
                    m.status, m.name, m.measured, m.expected, m.error
                )
            })
            .collect();
        Err(format!("{}\n{}", report.summary, rows.join("\n")).into())
    })
}

fn main() {
    let mut args = Arguments::from_args();
    // @pitfall(PIT-009): default to one thread (`--test-threads` overrides it). The Vulkan validation
    // layer loaded by debug builds has a data race before SDK 1.3.275 that can crash parallel runs.
    args.test_threads.get_or_insert(1);
    let trials = family_variants()
        .into_iter()
        .filter(|v| !RUN_ELSEWHERE.iter().any(|prefix| v.slug().starts_with(prefix)))
        .map(|v| Trial::test(v.slug(), move || run(v)))
        .collect();
    libtest_mimic::run(&args, trials).exit();
}
