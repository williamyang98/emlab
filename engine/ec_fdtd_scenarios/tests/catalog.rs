//! Runs every scenario declared through a `ScenarioFamily` to its stop rule and checks its
//! declared expectations: one test per variant, named by its slug, so
//! `cargo test -p ec_fdtd_scenarios --test catalog lumped/` runs one namespace.

use ec_fdtd_scenarios::{AnyVariant, family_variants, report::MetricStatus};
use gpu_common::tests::get_test_context;
use libtest_mimic::{Arguments, Failed, Trial};

fn run(variant: &'static dyn AnyVariant) -> Result<(), Failed> {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let mut built = variant.config().build(ctx)?;
        let (stop, report) = built.run_to_stop().await;
        if !stop.converged() {
            return Err(format!("failed to decay: {stop:?}").into());
        }
        if report.all_passed() {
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
    // One scenario at a time unless `--test-threads` says otherwise. The runner's default of one
    // thread per core has them all share one GPU device, which intermittently crashes the process
    // with an access violation on Windows (cause not yet found).
    args.test_threads.get_or_insert(1);
    let trials = family_variants()
        .into_iter()
        .map(|v| Trial::test(v.slug(), move || run(v)))
        .collect();
    libtest_mimic::run(&args, trials).exit();
}
