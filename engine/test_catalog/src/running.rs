//! One test while it runs, and what is left of it afterwards.

use std::{
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Waker},
};

use board_scenarios::RunningBoardScenario;
use ec_fdtd_scenarios::{BuiltScenario, RunToStop};
use electrostatic_2d_scenarios::RunningScenario;
use electrothermal_25d_scenarios::RunningScenario as RunningHeatScenario;
use gpu_common::{GpuContext, memory::MemorySample, profiler::now_ns};
use job_pool::JobHandle;
use sim_report::{MetricStatus, Report};

use crate::{
    TestId,
    pool::{PoolResult, PoolScenario, RunningPool, SolveOnOneThread},
};

pub(crate) type OnProgress = Arc<dyn Fn() + Send + Sync>;

/// How a test went. The fields, meshes and buffers it had are gone.
#[derive(Clone, Debug)]
pub struct TestResult {
    pub report: Report,
    /// `false` if the time was up before the energy of a 3D test had decayed.
    pub converged: bool,
    /// Meshing, and what is made on the GPU, or reading a board.
    pub build_s: f64,
    /// From the first step to the last result. Without the comparison on one thread.
    pub run_s: f64,
    /// Steps in time, of a test with a 3D simulation. All of them together if there are several.
    pub steps: Option<usize>,
    /// Along x, y and z, with one along z in 2D. `None` for one with several grids.
    pub cells: Option<[usize; 3]>,
    pub memory: PeakMemory,
    /// The threads or Web Workers it could use. `None` for one that runs on the GPU.
    pub workers: Option<usize>,
}

impl TestResult {
    pub fn passed(&self) -> bool {
        self.converged && self.report.all_passed()
    }

    /// How many of its checks passed, and how many it has.
    pub fn checks(&self) -> (usize, usize) {
        let metrics = &self.report.metrics;
        (metrics.iter().filter(|check| check.status == MetricStatus::Pass).count(), metrics.len())
    }

    /// What is wrong, one line for each thing. Empty if it passed.
    pub fn failures(&self) -> Vec<String> {
        let not_converged = (!self.converged).then(|| "the time was up before the energy had decayed".to_owned());
        let no_checks = self.report.metrics.is_empty().then(|| "it checked nothing".to_owned());
        let failed = self.report.metrics.iter().filter(|check| check.status != MetricStatus::Pass);
        not_converged.into_iter().chain(no_checks).chain(failed.map(|check| check.to_string())).collect()
    }
}

/// The most memory a test was seen to use, on top of what there was before. Everything else in the program that
/// allocates meanwhile counts too, and what only existed for a moment may be missing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeakMemory {
    /// 0 if the program doesn't count its memory.
    pub cpu_bytes: u64,
    pub gpu_bytes: u64,
}

/// [`PeakMemory`] so far.
struct MemoryWatch {
    before: MemorySample,
    last_ns: u64,
    peak: PeakMemory,
}

impl MemoryWatch {
    const INTERVAL_NS: u64 = 50_000_000;

    fn start() -> Self {
        let before = MemorySample::now();
        Self { before, last_ns: before.time_ns, peak: PeakMemory::default() }
    }

    fn sample(&mut self) {
        let now = MemorySample::now();
        self.last_ns = now.time_ns;
        self.peak.cpu_bytes = self.peak.cpu_bytes.max(now.cpu_bytes.saturating_sub(self.before.cpu_bytes));
        self.peak.gpu_bytes = self.peak.gpu_bytes.max(now.gpu_bytes.saturating_sub(self.before.gpu_bytes));
    }

    fn sample_now_and_then(&mut self) {
        if now_ns().saturating_sub(self.last_ns) >= Self::INTERVAL_NS {
            self.sample();
        }
    }
}

enum Work {
    Fdtd3d(Box<FdtdWork>),
    Electrostatic2d(Box<RunningScenario>),
    Board(RunningBoardScenario),
    Electrothermal25d(RunningHeatScenario),
    Pool(Box<PoolWork>),
    Done,
}

/// What [`Work`] ends with.
struct Finished {
    report: Report,
    converged: bool,
    steps: Option<usize>,
}

impl Finished {
    fn of_cpu(report: Report) -> Self {
        Self { report, converged: true, steps: None }
    }
}

enum FdtdStage {
    Stepping(Box<BuiltScenario>, RunToStop),
    /// Holds the simulation until the last samples are here.
    Reading(Pin<Box<dyn Future<Output = Report>>>),
    /// Only while going from one to the next.
    Between,
}

struct FdtdWork {
    ctx: GpuContext,
    stage: FdtdStage,
    steps: usize,
    expected_steps: usize,
    converged: bool,
}

impl FdtdWork {
    fn poll(&mut self, max_steps: usize) -> Option<Finished> {
        // On native, nothing comes back from the GPU by itself if the context has no thread for it
        self.ctx.poll_once();
        if let FdtdStage::Stepping(built, run) = &mut self.stage {
            run.poll();
            built.step_run_nonblocking(run, max_steps, false);
            self.steps = built.sim.current_step();
            self.expected_steps = run.expected_end(self.steps);
            if !run.is_done(self.steps) {
                return None;
            }
            // In the browser, the last samples have no place to go until some that were sent before are back
            built.sim.flush();
            if built.scenario.probes().iter().any(|probe| probe.in_flight_batches() > 0) {
                return None;
            }
            self.converged = run.converged();
            let FdtdStage::Stepping(mut built, _) = std::mem::replace(&mut self.stage, FdtdStage::Between) else {
                return None;
            };
            self.stage = FdtdStage::Reading(Box::pin(async move { built.flush_and_evaluate().await }));
        }
        let FdtdStage::Reading(reading) = &mut self.stage else { return None };
        // It is asked again at the next poll anyway, so nobody needs to be woken
        let Poll::Ready(report) = reading.as_mut().poll(&mut Context::from_waker(Waker::noop())) else { return None };
        self.stage = FdtdStage::Between;
        Some(Finished { report, converged: self.converged, steps: Some(self.steps) })
    }
}

/// First on one thread, to compare, then as the app does it.
///
/// The second finds the traces that the first solved. Only a benchmark can use [`crate::pool::PoolScenarioId::forget`]
/// in between: a page may be solving a via, which needs the widths of its traces from there.
enum PoolWork {
    OneThread { scenario: PoolScenario, solving: JobHandle<SolveOnOneThread> },
    InPool { expected: PoolResult, running: RunningPool },
}

/// A test that was started with [`TestId::start`]. Dropping it stops it.
pub struct RunningTest {
    id: TestId,
    work: Work,
    on_progress: OnProgress,
    build_s: f64,
    started_ns: u64,
    cells: Option<[usize; 3]>,
    memory: MemoryWatch,
}

impl TestId {
    /// Builds the test, on this thread, for [`RunningTest::poll`]. Those with [`Self::needs_gpu`] need `ctx`.
    ///
    /// `on_progress` is called when it is worth polling again, on any thread, but not by tests on the GPU: poll those
    /// each frame.
    pub fn start(
        self,
        ctx: Option<&GpuContext>,
        on_progress: impl Fn() + Send + Sync + 'static,
    ) -> Result<RunningTest, String> {
        RunningTest::start(self, ctx, Arc::new(on_progress))
    }

    /// Runs the test to its end.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run(self, ctx: Option<&GpuContext>) -> Result<TestResult, String> {
        use std::{sync::mpsc, thread, time::Duration};

        let (sender, progress) = mpsc::channel();
        let mut running = self.start(ctx, move || {
            let _ = sender.send(());
        })?;
        loop {
            if let Some(result) = running.poll(RunningTest::MANY_STEPS) {
                return result;
            }
            if self.needs_gpu() {
                // Shorter than the steps that the GPU still has to do, so it never waits for this
                thread::sleep(Duration::from_millis(1));
            } else {
                // Waiting for ever would hide a job that doesn't say that it is done
                let _ = progress.recv_timeout(Duration::from_millis(100));
            }
        }
    }
}

impl RunningTest {
    /// Steps for each [`Self::poll`] when nobody waits for a frame.
    pub const MANY_STEPS: usize = 512;

    pub(crate) fn start(id: TestId, ctx: Option<&GpuContext>, on_progress: OnProgress) -> Result<Self, String> {
        let mut memory = MemoryWatch::start();
        let started_ns = now_ns();
        let notify = notifier(&on_progress);
        let (work, cells) = match id {
            TestId::Fdtd3d(scenario) => {
                let ctx = ctx.ok_or("it needs a GPU")?.clone();
                let mut built = scenario.default_config().build(ctx.clone())?;
                let run = built.start(built.stop_rule);
                let size = built.sim.size();
                let expected_steps = run.expected_end(0);
                let stage = FdtdStage::Stepping(Box::new(built), run);
                let work = FdtdWork { ctx, stage, steps: 0, expected_steps, converged: true };
                (Work::Fdtd3d(Box::new(work)), Some([size.x, size.y, size.z]))
            }
            TestId::Electrostatic2d(scenario) => {
                let built = scenario.build()?;
                let [nx, ny] = built.grid_dims();
                (Work::Electrostatic2d(Box::new(built.solve.start(notify)?)), Some([nx, ny, 1]))
            }
            // It builds what it needs as it goes
            TestId::Board(id) => {
                if id.needs_gpu() && ctx.is_none() {
                    return Err("it needs a GPU".to_owned());
                }
                (Work::Board(id.start(ctx, on_progress.clone())), None)
            }
            TestId::Electrothermal25d(id) => (Work::Electrothermal25d(id.start(notify)), None),
            TestId::Pool(id) => {
                let scenario = id.build()?;
                let solving = job_pool::submit(SolveOnOneThread { id }).on_done(notify);
                (Work::Pool(Box::new(PoolWork::OneThread { scenario, solving })), None)
            }
        };
        memory.sample();
        let built_ns = now_ns();
        let build_s = seconds(started_ns, built_ns);
        Ok(Self { id, work, on_progress, build_s, started_ns: built_ns, cells, memory })
    }

    pub fn id(&self) -> TestId {
        self.id
    }

    /// The part that is done, from 0 to 1, if it is known. The end of a 3D test is a guess at first.
    pub fn progress(&self) -> Option<f32> {
        match &self.work {
            Work::Fdtd3d(fdtd) => Some(fdtd.steps as f32 / fdtd.expected_steps.max(1) as f32),
            Work::Board(board) => board.work().progress,
            Work::Electrothermal25d(heat) => Some(heat.progress()),
            _ => None,
        }
    }

    /// Goes on with up to `max_steps` in time, or looks at what the workers have done. The result once it is there,
    /// and `None` before and after that. Never waits.
    pub fn poll(&mut self, max_steps: usize) -> Option<Result<TestResult, String>> {
        self.memory.sample_now_and_then();
        let finished = self.poll_work(max_steps).transpose()?;
        let mut run_s = seconds(self.started_ns, now_ns());
        if let Work::Board(board) = &self.work {
            let work = board.work();
            self.build_s += work.build_s;
            run_s -= work.build_s;
            self.cells = work.cells;
        }
        self.work = Work::Done;
        Some(finished.map(|Finished { report, converged, steps }| TestResult {
            report,
            converged,
            build_s: self.build_s,
            run_s,
            steps,
            cells: self.cells,
            memory: self.memory.peak,
            workers: (!self.id.needs_gpu()).then(|| job_pool::status().max_workers),
        }))
    }

    fn poll_work(&mut self, max_steps: usize) -> Result<Option<Finished>, String> {
        match &mut self.work {
            Work::Fdtd3d(fdtd) => Ok(fdtd.poll(max_steps)),
            Work::Electrostatic2d(solving) => {
                Ok(solving.poll().transpose()?.map(|solved| Finished::of_cpu(solved.report)))
            }
            Work::Board(board) => {
                let Some(report) = board.poll(max_steps).transpose()? else { return Ok(None) };
                let steps = Some(board.work().steps).filter(|&steps| steps > 0);
                Ok(Some(Finished { report, converged: true, steps }))
            }
            Work::Electrothermal25d(heat) => Ok(heat.poll().transpose()?.map(Finished::of_cpu)),
            Work::Pool(pool) => {
                let notify = notifier(&self.on_progress);
                if let PoolWork::OneThread { scenario, solving } = &mut **pool {
                    let Some(expected) = solving.try_take() else { return Ok(None) };
                    let expected = expected.map_err(|e| format!("on one thread: {e}"))?;
                    self.started_ns = now_ns();
                    let running = scenario.start(notify.clone())?;
                    **pool = PoolWork::InPool { expected, running };
                }
                let PoolWork::InPool { expected, running } = &mut **pool else { return Ok(None) };
                Ok(running.poll(&notify).transpose()?.map(|result| {
                    let metrics = vec![result.compare(expected)];
                    Finished::of_cpu(Report { metrics, ..Report::default() })
                }))
            }
            Work::Done => Ok(None),
        }
    }
}

fn notifier(on_progress: &OnProgress) -> impl Fn() + Clone + Send + 'static {
    let on_progress = on_progress.clone();
    move || on_progress()
}

fn seconds(from_ns: u64, to_ns: u64) -> f64 {
    to_ns.saturating_sub(from_ns) as f64 * 1e-9
}
