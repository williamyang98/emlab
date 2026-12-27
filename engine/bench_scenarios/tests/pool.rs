//! A scenario of the job pool from start to end. Apart from the other tests, as recording is on or off for the whole
//! program.

use bench_scenarios::{
    report::scenario_json,
    run::{RunOptions, run_scenario_pool},
};
use gpu_common::profiler;
use test_catalog::pool::PoolScenarioId;

#[test]
fn a_via_in_the_pool_is_compared_with_one_thread() {
    profiler::set_sessions_only(true);
    profiler::set_enabled(true);
    let options = RunOptions { warmup: 0, reps: 1, stop: None, profile: true, profile_build: false };
    let run = run_scenario_pool(PoolScenarioId::ViaFourLayer, options);
    profiler::set_enabled(false);
    assert!(run.passed(), "{:?} {:?}", run.error, run.reps);

    let results = scenario_json(&run, run.profile.as_ref(), None, None, None);
    let parallel = &results["profile"]["parallel"];
    // The trace, although the run on one thread has solved it before, and the via from above and from the side
    assert_eq!(parallel["jobs"], 3, "{parallel:#}");
    assert_eq!(parallel["chain"]["jobs"][0], "solve a via's trace");
    let of = |key: &str| parallel[key].as_f64().unwrap();
    assert!(of("busy") > 0.5 && of("busy") <= of("workers"), "{parallel:#}");
    assert!(of("speedup") > 0.0 && of("work_s") > 0.0);
    // Every job's time has a name
    for kind in parallel["kinds"].as_array().unwrap() {
        assert_eq!(kind["is_mostly_unnamed"], false, "{kind}");
    }
}
