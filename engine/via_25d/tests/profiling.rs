//! Jobs show up in the profiler by themselves. Apart from the other tests, as recording is on or off for the whole
//! program.

use std::collections::BTreeSet;

use gpu_common::profiler::{self, Recorder};
use via_25d::Via25dConfig;
use via_design::ViaPreset;

#[test]
fn every_job_of_a_via_is_in_the_profile_with_its_steps() {
    profiler::set_enabled(true);
    let recorder = Recorder::start();
    let mut running = Via25dConfig::from_preset(ViaPreset::FourLayer).start(|| ()).unwrap();
    let started = std::time::Instant::now();
    loop {
        if let Some(results) = running.poll() {
            results.unwrap();
            break;
        }
        assert!(started.elapsed().as_secs() < 60, "it never finished");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    profiler::set_enabled(false);
    let batch = recorder.finish();

    let named = |name| batch.cpu_scopes.iter().filter(move |s| s.name == name);
    assert_eq!(named("solve a cut of a via").count(), 2, "only a pair with a slot has a third");
    assert_eq!(named("solve a via's trace").count(), 1, "the exit is the same line as the entry");
    let lane_name = |lane| batch.cpu_lanes.iter().find(|l| l.lane == lane).map_or("", |l| &*l.name);
    for job in named("solve a cut of a via") {
        assert!(lane_name(job.lane).starts_with("job_pool_"), "it ran on '{}'", lane_name(job.lane));
        assert_eq!(job.depth, 0);
        let is_in_it = |s: &&profiler::CpuScopeRecord| {
            s.lane == job.lane && s.depth > 0 && s.start_ns >= job.start_ns && s.end_ns <= job.end_ns
        };
        let steps: BTreeSet<_> = batch.cpu_scopes.iter().filter(is_in_it).map(|s| s.name).collect();
        for step in ["Mesher2d::mesh", "FactorizedSolver::new", "sp_cholesky_numeric"] {
            assert!(steps.contains(step), "no '{step}' in {steps:?}");
        }
    }
}
