//! [`TestRunner`], polled as an app does it each frame.

use std::{sync::mpsc, thread, time::Duration};

use ec_fdtd_scenarios::ScenarioId;
use electrostatic_2d_scenarios::Scenario2dId;
use gpu_common::{GpuContext, memory::MemorySample, tests::get_test_context};
use test_catalog::{TestId, TestResult, TestRunner, TestState, pool::PoolScenarioId};

const PARALLEL_PLATE: TestId = TestId::Electrostatic2d(Scenario2dId::AnalyticalParallelPlate);
const VIA_IN_POOL: TestId = TestId::Pool(PoolScenarioId::ViaFourLayer);
const LUMPED_RC: TestId = TestId::Fdtd3d(ScenarioId::LumpedRcStep);
const MICROSTRIP: TestId = TestId::Fdtd3d(ScenarioId::Microstrip33OhmFr4);

/// Polls until nothing is left to run, and returns the tests in the order they ended.
fn run_all(runner: &mut TestRunner, ctx: Option<&GpuContext>) -> Vec<TestId> {
    let mut ended = Vec::new();
    while runner.is_running() {
        ended.extend(runner.poll(ctx, 100));
        thread::sleep(Duration::from_millis(1));
    }
    ended
}

fn passed(runner: &TestRunner, id: TestId) -> &TestResult {
    match runner.state(id) {
        TestState::Done(Ok(result)) if result.passed() => result,
        state => panic!("{}: {state:?}", id.slug()),
    }
}

#[test]
fn tests_run_one_after_the_other_and_one_that_cannot_run_does_not_stop_the_rest() {
    let (sender, progress) = mpsc::channel();
    let mut runner = TestRunner::new(move || {
        let _ = sender.send(());
    });
    assert!(matches!(runner.state(VIA_IN_POOL), TestState::NotRun));
    // Twice the same is once
    runner.start([LUMPED_RC, VIA_IN_POOL, PARALLEL_PLATE, VIA_IN_POOL]);
    assert!(matches!(runner.state(PARALLEL_PLATE), TestState::Waiting));

    assert_eq!(run_all(&mut runner, None), [LUMPED_RC, VIA_IN_POOL, PARALLEL_PLATE]);
    assert!(matches!(runner.state(LUMPED_RC), TestState::Done(Err(why)) if why.contains("GPU")));
    assert!(progress.try_recv().is_ok());
    let plate = passed(&runner, PARALLEL_PLATE);
    assert!(plate.cells.is_some_and(|[nx, ny, nz]| nx > 1 && ny > 1 && nz == 1));
    assert!(plate.workers.is_some_and(|workers| workers > 0) && plate.steps.is_none());
    assert_eq!(passed(&runner, VIA_IN_POOL).checks(), (1, 1));
}

#[test]
fn a_stopped_test_has_no_result_and_can_run_again() {
    let mut runner = TestRunner::new(|| {});
    runner.start([VIA_IN_POOL, PARALLEL_PLATE]);
    runner.poll(None, 1);
    assert_eq!(runner.running_id(), Some(VIA_IN_POOL));
    runner.stop();
    assert!(!runner.is_running());
    assert!([VIA_IN_POOL, PARALLEL_PLATE].iter().all(|&id| matches!(runner.state(id), TestState::NotRun)));

    runner.start([VIA_IN_POOL]);
    run_all(&mut runner, None);
    passed(&runner, VIA_IN_POOL);
}

/// One test function, as it measures the memory of the whole program.
#[pollster::test]
async fn gpu_a_polled_test_ends_as_one_that_is_waited_for_and_leaves_no_memory() {
    let ctx = get_test_context().await;
    let mut built = ScenarioId::Microstrip33OhmFr4.default_config().build(ctx.clone()).unwrap();
    let (outcome, report) = built.run_to_stop().await;
    drop(built);

    let mut runner = TestRunner::new(|| {});
    runner.start([LUMPED_RC]);
    run_all(&mut runner, Some(&ctx));
    let free = |ctx: &GpuContext| {
        ctx.poll_once();
        MemorySample::now().gpu_bytes
    };
    let before = free(&ctx);

    runner.start([MICROSTRIP, LUMPED_RC]);
    assert_eq!(run_all(&mut runner, Some(&ctx)), [MICROSTRIP, LUMPED_RC]);
    let microstrip = passed(&runner, MICROSTRIP);
    assert_eq!(microstrip.steps, Some(outcome.steps_run));
    assert_eq!(microstrip.report.metrics, report.metrics);
    assert!(microstrip.memory.gpu_bytes > 1 << 20 && microstrip.workers.is_none());

    // Stopped halfway, it goes too
    runner.start([MICROSTRIP]);
    while !matches!(runner.state(MICROSTRIP), TestState::Running(Some(progress)) if progress > 0.1) {
        assert_eq!(runner.poll(Some(&ctx), 100), None);
    }
    runner.stop();
    ctx.stream(None).sync().unwrap();
    let after = free(&ctx);
    passed(&runner, LUMPED_RC);
    assert!(after <= before + (1 << 20), "{before} bytes before, {after} after");
}
