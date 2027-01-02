//! Runs every test on the list and checks what it declares: one for each, with its slug as the name, after `gpu_` if it
//! needs a GPU. So `cargo test --release -p test_catalog --test catalog lumped/` runs one namespace.
//!
//! Those that take long ([`Tier::Long`]) only run with `--ignored`.
//!
//! A new scenario is tested here by itself. Don't write a test that only runs one and checks that it
//! passes: it would run twice. `scenarios_run_once` fails when a test file does.

use ec_fdtd_scenarios::ScenarioId;
use gpu_common::tests::get_test_context;
use libtest_mimic::{Arguments, Failed, Trial};
use sim_report::Tier;
use test_catalog::TestId;

/// Scenarios that another test runs, to compare their meshes: `mesh_convergence.rs`, and, for the
/// slow meshes, `coax_via.rs`.
const RUN_ELSEWHERE: [&str; 3] = ["mesh_convergence/*", "coax_via/cells_50um", "coax_via/cells_25um"];

/// The files in `ec_fdtd_scenarios/tests` that may run a scenario to its end: the two that compare meshes, and
/// `setups.rs`, which runs small configs that are not on the list.
const MAY_RUN_SCENARIOS: [&str; 3] = ["coax_via.rs", "mesh_convergence.rs", "setups.rs"];

fn scenarios_run_once() -> Result<(), Failed> {
    for entry in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../ec_fdtd_scenarios/tests"))? {
        let path = entry?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if !name.ends_with(".rs") || MAY_RUN_SCENARIOS.contains(&&*name) {
            continue;
        }
        let source = std::fs::read_to_string(&path)?;
        if ["run_to_stop(", "run_and_evaluate("].iter().any(|run| source.contains(run)) {
            return Err(format!(
                "ec_fdtd_scenarios/tests/{name} runs a scenario to its end, which catalog.rs already does for \
                 every scenario. If it checks something the catalog cannot, such as how several runs \
                 compare, add it to MAY_RUN_SCENARIOS, and what it runs to RUN_ELSEWHERE."
            )
            .into());
        }
    }
    Ok(())
}

/// How many metrics and plots a scenario has to report. One that went missing would not fail otherwise.
const REPORTED: [(TestId, usize, usize); 4] = [
    (TestId::Fdtd3d(ScenarioId::PatchAntenna10Ghz), 6, 3),
    (TestId::Fdtd3d(ScenarioId::InvertedFAntenna2p4Ghz), 5, 2),
    (TestId::Fdtd3d(ScenarioId::MeanderedInvertedFAntenna2p4Ghz), 4, 2),
    (TestId::Fdtd3d(ScenarioId::SlotAntenna10Ghz), 6, 3),
];

fn run(id: TestId) -> Result<(), Failed> {
    let ctx = id.needs_gpu().then(|| pollster::block_on(get_test_context()));
    let result = id.run(ctx.as_ref())?;
    if !result.passed() {
        return Err(format!("{}\n  {}", result.report.summary, result.failures().join("\n  ")).into());
    }
    let counts = (id, result.report.metrics.len(), result.report.plots.len());
    match REPORTED.iter().find(|expected| expected.0 == id) {
        Some(expected) if *expected != counts => Err(format!("reported {counts:?}, expected {expected:?}").into()),
        _ => Ok(()),
    }
}

fn main() {
    let mut args = Arguments::from_args();
    // @pitfall(PIT-009): default to one thread (`--test-threads` overrides it). The Vulkan validation
    // layer loaded by debug builds has a data race before SDK 1.3.275 that can crash parallel runs.
    args.test_threads.get_or_insert(1);
    let trials = TestId::all()
        .filter(|id| !RUN_ELSEWHERE.iter().any(|pattern| id.matches(pattern)))
        .map(|id| {
            let prefix = if id.needs_gpu() { "gpu_" } else { "" };
            let is_slow = id.tier() == Tier::Long;
            Trial::test(format!("{prefix}{}", id.slug()), move || run(id)).with_ignored_flag(is_slow)
        })
        .chain([Trial::test("scenarios_run_once", scenarios_run_once)])
        .collect();
    libtest_mimic::run(&args, trials).exit();
}
