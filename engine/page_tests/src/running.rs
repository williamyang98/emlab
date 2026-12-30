//! Running tests from a page that is drawn meanwhile: how much to do in a frame, and how busy the GPU was.

use std::{collections::HashMap, sync::atomic::Ordering};

use gpu_common::{
    GpuContext,
    profiler::{self, ProfileSession, now_ns},
};
use test_catalog::{TestId, TestRunner, TestState};
use visualiser_ui::{profiler_panel::SharedProfiler, solver_report::SolverState};

use crate::pacing::Pacer;

/// The last times from the GPU come back a few frames after a test.
const FRAMES_TO_MEASURE: usize = 12;

/// The GPU times of a test that has ended.
struct Measuring {
    id: TestId,
    session: u64,
    frames_left: usize,
}

pub(crate) struct Running {
    runner: TestRunner,
    /// How many were started since nothing ran.
    n_started: usize,
    pacer: Pacer,
    /// Keeps the profile of the test that runs.
    session: Option<(TestId, ProfileSession)>,
    measuring: Vec<Measuring>,
    gpu_busy: HashMap<TestId, f64>,
}

/// How far a run of several tests is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Progress {
    pub running: Option<TestId>,
    pub n_done: usize,
    pub n_all: usize,
    /// From 0 to 1.
    pub part: f32,
}

impl Running {
    pub fn new(ctx: &egui::Context) -> Self {
        let ctx = ctx.clone();
        Self {
            runner: TestRunner::new(move || ctx.request_repaint()),
            n_started: 0,
            pacer: Pacer::new(),
            session: None,
            measuring: Vec::new(),
            gpu_busy: HashMap::new(),
        }
    }

    pub fn state(&self, id: TestId) -> TestState<'_> {
        self.runner.state(id)
    }

    /// From 0 to 1, for a test on the GPU, if the GPU can tell.
    pub fn gpu_busy(&self, id: TestId) -> Option<f64> {
        self.gpu_busy.get(&id).copied()
    }

    pub fn is_running(&self) -> bool {
        self.runner.is_running()
    }

    pub fn progress(&self) -> Option<Progress> {
        if !self.is_running() {
            return None;
        }
        let running = self.runner.running_id();
        let n_done = self.n_started.saturating_sub(self.runner.waiting() + usize::from(running.is_some()));
        let part = match running.map(|id| self.state(id)) {
            Some(TestState::Running(Some(part))) => part.clamp(0.0, 1.0),
            _ => 0.0,
        };
        let n_all = self.n_started.max(1);
        Some(Progress { running, n_done, n_all, part: (n_done as f32 + part) / n_all as f32 })
    }

    /// The tests that were started last. How each went is in the table.
    pub fn report(&self) -> SolverState {
        match self.progress() {
            Some(progress) => {
                SolverState::Running { fraction: Some(progress.part), is_paused: false, other: None }
            }
            None if self.n_started == 0 => SolverState::NotStarted,
            None => SolverState::Done,
        }
    }

    pub fn start(&mut self, tests: impl IntoIterator<Item = TestId>) {
        if !self.is_running() {
            self.n_started = 0;
        }
        let n_before = self.runner.waiting();
        self.runner.start(tests);
        self.n_started += self.runner.waiting() - n_before;
    }

    pub fn stop(&mut self) {
        self.runner.stop();
        self.n_started = 0;
        self.session = None;
    }

    /// Does a frame's worth of work, and returns the tests that have ended.
    pub fn poll(&mut self, gpu: &GpuContext, profiler: &SharedProfiler, ctx: &egui::Context) -> Vec<TestId> {
        self.measure(profiler);
        let mut ended = Vec::new();
        if self.runner.is_running() {
            let steps = self.pacer.steps(now_ns());
            // The next one starts in the same frame, as most tests in 2D take less time than a frame
            loop {
                let is_stepping = steps > 0 && self.runner.running_id().is_some_and(TestId::needs_gpu);
                let last = self.runner.poll(Some(gpu), steps);
                if is_stepping {
                    let done = self.pacer.follow(now_ns());
                    gpu.queue.on_submitted_work_done(move || done.store(now_ns(), Ordering::Release));
                }
                self.follow_session();
                ended.extend(last);
                // The GPU lets go of a test only after this frame
                let is_gpu_done = last.is_some_and(TestId::needs_gpu);
                if is_gpu_done || self.runner.running_id().is_some() || !self.runner.is_running() {
                    break;
                }
            }
            // Those on the workers ask for a frame when they are done
            if self.runner.running_id().is_none_or(TestId::needs_gpu) {
                ctx.request_repaint();
            }
        }
        if !self.measuring.is_empty() {
            ctx.request_repaint();
        }
        ended
    }

    /// Opens a session for each test, so that the profiler records it.
    fn follow_session(&mut self) {
        let running = self.runner.running_id();
        if self.session.as_ref().map(|(id, _)| *id) == running {
            return;
        }
        if let Some((id, session)) = self.session.take()
            && id.needs_gpu()
        {
            self.measuring.push(Measuring { id, session: session.id(), frames_left: FRAMES_TO_MEASURE });
        }
        self.session = running.map(|id| {
            self.gpu_busy.remove(&id);
            self.pacer = Pacer::new();
            (id, profiler::session(id.title()))
        });
    }

    fn measure(&mut self, profiler: &SharedProfiler) {
        self.measuring.retain_mut(|test| {
            if let Some(busy) = profiler.gpu_busy(test.session) {
                self.gpu_busy.insert(test.id, busy);
            }
            test.frames_left -= 1;
            test.frames_left > 0
        });
    }
}
