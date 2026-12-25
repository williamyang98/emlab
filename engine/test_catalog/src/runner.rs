//! [`TestRunner`]: several tests, one after the other.

use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

use gpu_common::GpuContext;

use crate::{
    TestId,
    running::{OnProgress, RunningTest, TestResult},
};

/// What a [`TestRunner`] knows of a test.
#[derive(Clone, Copy, Debug)]
pub enum TestState<'a> {
    NotRun,
    /// Others go first.
    Waiting,
    /// The part that is done, from 0 to 1, if it is known.
    Running(Option<f32>),
    /// The error says why it could not run to its end.
    Done(Result<&'a TestResult, &'a str>),
}

/// Runs tests one at a time, so that each has the GPU and the workers for itself. Call [`Self::poll`] each frame, or in
/// a loop. It keeps the results, but no fields: a test has gone from memory before the next one is built.
pub struct TestRunner {
    waiting: VecDeque<TestId>,
    running: Option<RunningTest>,
    results: HashMap<TestId, Result<TestResult, String>>,
    polls_to_free: usize,
    on_progress: OnProgress,
}

impl TestRunner {
    /// The GPU lets go of a test's memory at a poll after it is dropped.
    const POLLS_TO_FREE_MEMORY: usize = 2;

    /// `on_progress` is called when it is worth polling again: see [`TestId::start`].
    pub fn new(on_progress: impl Fn() + Send + Sync + 'static) -> Self {
        Self {
            waiting: VecDeque::new(),
            running: None,
            results: HashMap::new(),
            polls_to_free: 0,
            on_progress: Arc::new(on_progress),
        }
    }

    /// Runs `tests` after those that wait already. Their earlier results are forgotten.
    pub fn start(&mut self, tests: impl IntoIterator<Item = TestId>) {
        for id in tests {
            if !self.waiting.contains(&id) && self.running_id() != Some(id) {
                self.results.remove(&id);
                self.waiting.push_back(id);
            }
        }
    }

    /// Stops the one that runs and leaves out those that wait. They have no result then.
    pub fn stop(&mut self) {
        self.waiting.clear();
        if self.running.take().is_some() {
            self.polls_to_free = Self::POLLS_TO_FREE_MEMORY;
        }
    }

    pub fn is_running(&self) -> bool {
        self.running.is_some() || !self.waiting.is_empty()
    }

    /// How many have not started yet.
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    pub fn running_id(&self) -> Option<TestId> {
        self.running.as_ref().map(RunningTest::id)
    }

    pub fn state(&self, id: TestId) -> TestState<'_> {
        if let Some(running) = self.running.as_ref().filter(|running| running.id() == id) {
            TestState::Running(running.progress())
        } else if self.waiting.contains(&id) {
            TestState::Waiting
        } else {
            let result = self.results.get(&id);
            result.map_or(TestState::NotRun, |result| TestState::Done(result.as_ref().map_err(String::as_str)))
        }
    }

    /// Goes on with the test that runs, for up to `max_steps` in time, or builds the next one. Returns the one that has
    /// just ended. Never waits for a result, but building a 3D test can take a second.
    pub fn poll(&mut self, ctx: Option<&GpuContext>, max_steps: usize) -> Option<TestId> {
        if let Some(running) = &mut self.running {
            let result = running.poll(max_steps)?;
            let id = running.id();
            self.running = None;
            self.polls_to_free = Self::POLLS_TO_FREE_MEMORY;
            return Some(self.finish(id, result));
        }
        if let Some(ctx) = ctx.filter(|_| self.polls_to_free > 0) {
            ctx.poll_once();
            self.polls_to_free -= 1;
            return None;
        }
        let id = self.waiting.pop_front()?;
        match RunningTest::start(id, ctx, self.on_progress.clone()) {
            Ok(running) => {
                self.running = Some(running);
                None
            }
            Err(why) => Some(self.finish(id, Err(why))),
        }
    }

    fn finish(&mut self, id: TestId, result: Result<TestResult, String>) -> TestId {
        self.results.insert(id, result);
        id
    }
}
