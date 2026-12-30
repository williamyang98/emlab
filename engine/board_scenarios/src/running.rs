//! Running a scenario a bit at a time. Each is an `async` function that waits with the methods of [`Env`], so that it
//! reads from top to bottom, and still never blocks a page that draws meanwhile.

use std::{
    cell::RefCell,
    future::poll_fn,
    pin::Pin,
    rc::Rc,
    sync::Arc,
    task::{Context, Poll, Waker},
};

use ec_fdtd_3d::{pulsed_run::PulsedRun, simulation::Simulation};
use electrostatic_2d::Solve2d;
use gpu_common::{GpuContext, profiler::now_ns};
use pcb_features::TraceSetup;
use pcb_impedance::{CrossSectionConfig, TraceAnalysis, TracePlan, TraceProfileResults};
use pcb_import::PcbBoard;
use sim_report::Report;
use transmission_line_2d::{HatchEffect, PlanarLine};
use via_25d::{SolvedVia25d, Via25dConfig};

/// What a scenario has done so far.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Work {
    /// Steps in time, of all of its 3D simulations so far.
    pub steps: usize,
    /// The cells of the last 3D simulation along x, y and z.
    pub cells: Option<[usize; 3]>,
    /// Reading boards, finding traces, meshing, and what is made on the GPU.
    pub build_s: f64,
    /// The part of what runs now that is done, from 0 to 1.
    pub progress: Option<f32>,
}

/// What a scenario runs with.
#[derive(Clone)]
pub(crate) struct Env {
    ctx: Option<GpuContext>,
    on_progress: Arc<dyn Fn() + Send + Sync>,
    work: Rc<RefCell<Work>>,
    /// For the next poll.
    max_steps: Rc<RefCell<usize>>,
}

impl Env {
    fn notifier(&self) -> impl Fn() + Clone + Send + 'static {
        let on_progress = self.on_progress.clone();
        move || on_progress()
    }

    /// Runs `build`, and counts its time as [`Work::build_s`].
    pub fn build<T>(&self, build: impl FnOnce() -> T) -> T {
        let started_ns = now_ns();
        let built = build();
        self.work.borrow_mut().build_s += now_ns().saturating_sub(started_ns) as f64 * 1e-9;
        built
    }

    /// Solves a cross-section on the job pool.
    pub async fn solve<R>(&self, solve: Solve2d<R>) -> Result<R, String> {
        let mut running = solve.start(self.notifier());
        poll_fn(|_| running.poll().map_or(Poll::Pending, Poll::Ready)).await
    }

    /// Solves what the hatched planes of a line do on the job pool.
    pub async fn solve_hatch(&self, line: PlanarLine) -> Result<HatchEffect, String> {
        let mut running = job_pool::Polled::new(line.start(), self.notifier());
        poll_fn(|_| running.try_take().map_or(Poll::Pending, Poll::Ready)).await
    }

    /// Solves a 2.5D via on the job pool.
    pub async fn solve_via(&self, config: &Via25dConfig) -> Result<SolvedVia25d, String> {
        let mut running = config.start(self.notifier())?;
        poll_fn(|_| running.poll_solved().map_or(Poll::Pending, Poll::Ready)).await
    }

    /// Solves the 2.5D profile of a trace on the job pool.
    pub async fn solve_trace(&self, board: &PcbBoard, setup: &TraceSetup) -> Result<TraceProfileResults, String> {
        let plan = self.build(|| TracePlan::new(board.clone(), setup, &CrossSectionConfig::default())).map_err(|e| e.to_string())?;
        let mut analysis = TraceAnalysis::new(plan);
        poll_fn(|_| {
            let is_done = analysis.poll(self.notifier());
            self.work.borrow_mut().progress = Some(analysis.progress());
            match is_done {
                Ok(false) => Poll::Pending,
                Ok(true) => Poll::Ready(Ok(())),
                Err(e) => Poll::Ready(Err(e.to_string())),
            }
        })
        .await?;
        analysis.finish().map_err(|e| e.to_string())
    }

    /// Runs a 3D simulation to its end, with as many steps in each poll as that allows.
    pub async fn simulate<R: PulsedRun>(
        &self,
        build: impl FnOnce(&GpuContext) -> Result<(Simulation, R), String>,
    ) -> Result<R::Results, String> {
        let ctx = self.ctx.as_ref().ok_or("it needs a GPU")?;
        let (mut sim, run) = self.build(|| build(ctx))?;
        let (size, total) = (sim.size(), run.total_steps());
        let steps_before = {
            let mut work = self.work.borrow_mut();
            work.cells = Some([size.x, size.y, size.z]);
            work.steps
        };
        poll_fn(|_| {
            // On native, nothing comes back from the GPU by itself if the context has no thread for it
            ctx.poll_once();
            let left = total - sim.current_step();
            if left > 0 {
                let max_steps = std::mem::take(&mut *self.max_steps.borrow_mut());
                if let Err(e) = run.step_nonblocking(&mut sim, left.min(max_steps)) {
                    return Poll::Ready(Err(e));
                }
            }
            let done = sim.current_step();
            let mut work = self.work.borrow_mut();
            (work.steps, work.progress) = (steps_before + done, Some(done as f32 / total.max(1) as f32));
            // In the browser, the last samples have no place to go until some that were sent before are back
            let is_back = run.probes().iter().all(|probe| probe.in_flight_batches() == 0);
            if done == total && is_back { Poll::Ready(Ok(())) } else { Poll::Pending }
        })
        .await?;
        for last_samples in run.flush_probes(&mut sim).map_err(|e| e.to_string())? {
            last_samples.await.map_err(|e| e.to_string())?;
        }
        Ok(run.results(total))
    }
}

type ReportFuture = Pin<Box<dyn Future<Output = Result<Report, String>>>>;

/// A scenario that was started with [`BoardScenarioId::start`](crate::BoardScenarioId::start). Dropping it stops it.
pub struct RunningBoardScenario {
    env: Env,
    /// `None` once it is done.
    report: Option<ReportFuture>,
}

impl RunningBoardScenario {
    pub(crate) fn new<F>(
        ctx: Option<GpuContext>,
        on_progress: Arc<dyn Fn() + Send + Sync>,
        run: impl FnOnce(Env) -> F,
    ) -> Self
    where
        F: Future<Output = Result<Report, String>> + 'static,
    {
        let env = Env { ctx, on_progress, work: Rc::default(), max_steps: Rc::default() };
        Self { report: Some(Box::pin(run(env.clone()))), env }
    }

    /// Goes on with up to `max_steps` in time, or looks at what the workers have done. The report once it is there,
    /// and `None` before and after that. Never waits, but building a 3D simulation can take a second.
    pub fn poll(&mut self, max_steps: usize) -> Option<Result<Report, String>> {
        if let Some(ctx) = &self.env.ctx {
            ctx.poll_once();
        }
        *self.env.max_steps.borrow_mut() = max_steps;
        // It is asked again at the next poll anyway, so nobody needs to be woken
        let mut context = Context::from_waker(Waker::noop());
        let Poll::Ready(report) = self.report.as_mut()?.as_mut().poll(&mut context) else { return None };
        self.report = None;
        Some(report)
    }

    pub fn work(&self) -> Work {
        *self.env.work.borrow()
    }
}
