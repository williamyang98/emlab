//! Profiling is process-wide and `VisualiserUi::render_ui` drains `profiler::collect()` on every
//! frame, so this test runs in its own integration-test binary isolated from `tests/scenarios.rs`.

use ec_fdtd_scenarios::ScenarioId;
use gpu_common::{
    profiler::{self, SessionEdge},
    tests::get_test_harness,
};
use page_tests_3d::scenario_ui::ScenarioDriver;
use visualiser_ui::driver::SimSource;

#[pollster::test]
async fn gpu_a_focused_run_is_one_profiler_session() {
    let (device, queue) = get_test_harness().await;
    let mut driver = ScenarioDriver::new(device.clone(), queue.clone(), ScenarioId::LumpedRcStep)
        .expect("lumped RC scenario");
    profiler::set_enabled(true);
    driver
        .focus_and_run_scenario(ScenarioId::LumpedRcStep)
        .expect("start the run");
    let name = driver.status().title;
    let mut edges = Vec::new();
    for _ in 0..4000 {
        driver.step(256);
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        driver.poll();
        edges.extend(
            profiler::collect()
                .sessions
                .into_iter()
                .filter(|e| *e.name == *name)
                .map(|e| e.edge),
        );
        if edges.contains(&SessionEdge::End) {
            break;
        }
    }
    profiler::set_enabled(false);
    assert_eq!(edges, [SessionEdge::Begin, SessionEdge::End]);
    assert!(!driver.status().is_running);
    assert!(driver.status().current_step >= driver.built().target_steps());
}
