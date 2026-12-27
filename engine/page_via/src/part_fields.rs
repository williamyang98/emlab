//! What the 2.5D Workbench works out about a part of the circuit when it is looked at: the field across a trace, which
//! a solve of the via doesn't keep, and which sizes move it. Draws nothing.

use design_runs::QuickSolver as _;
use via_25d::{PartGuide, RunningPartGuide, RunningTraceField, SolvedSlice2d, Via25dConfig, Via25dResults, trace_field};
use via_design::FeedEnd;

use crate::cuts::Cuts;

/// Something that is worked out for one design, in the background.
struct ForDesign<T, R> {
    done: Option<(Via25dConfig, Result<T, String>)>,
    running: Option<(Via25dConfig, R)>,
}

impl<T, R> Default for ForDesign<T, R> {
    fn default() -> Self {
        Self { done: None, running: None }
    }
}

impl<T, R> ForDesign<T, R> {
    /// Takes what is done, and starts it for `design` if that isn't it. The last one that worked stays until then.
    fn follow(
        &mut self,
        design: &Via25dConfig,
        poll: impl FnOnce(&mut R) -> Option<Result<T, String>>,
        start: impl FnOnce() -> Result<R, String>,
    ) {
        if let Some((_, running)) = &mut self.running
            && let Some(result) = poll(running)
        {
            self.done = self.running.take().map(|(config, _)| (config, result));
        }
        if self.is_of(design) || self.running.as_ref().is_some_and(|(config, _)| Cuts::gives_the_same(config, design)) {
            return;
        }
        match start() {
            Ok(running) => self.running = Some((design.clone(), running)),
            Err(why) => (self.done, self.running) = (Some((design.clone(), Err(why))), None),
        }
    }

    fn is_of(&self, design: &Via25dConfig) -> bool {
        self.done.as_ref().is_some_and(|(config, _)| Cuts::gives_the_same(config, design))
    }

    /// What was worked out for `design`, or why it couldn't be.
    fn of(&self, design: &Via25dConfig) -> Option<Result<&T, &str>> {
        let (_, result) = self.done.as_ref().filter(|_| self.is_of(design))?;
        Some(result.as_ref().map_err(String::as_str))
    }
}

/// The fields across the two traces.
#[derive(Default)]
pub(crate) struct TraceFields([ForDesign<SolvedSlice2d, RunningTraceField>; 2]);

impl TraceFields {
    /// Solves the trace at `end` of the via in `results`, unless that is done. Call it once a frame while it is wanted.
    pub(crate) fn follow(
        &mut self,
        results: &Via25dResults,
        end: FeedEnd,
        on_progress: impl Fn() + Clone + Send + 'static,
    ) {
        let start = || Ok(trace_field(&results.config.via, end, results.trace_width_m(end))?.start(on_progress));
        self.0[end as usize].follow(&results.config, RunningTraceField::poll, start);
    }

    /// The field, which can be that of the design before.
    pub(crate) fn get(&self, end: FeedEnd) -> Option<&SolvedSlice2d> {
        self.0[end as usize].done.as_ref()?.1.as_ref().ok()
    }

    /// Whether [`Self::get`] is that of `design`, or why there is none.
    pub(crate) fn state(&self, design: &Via25dConfig, end: FeedEnd) -> Option<Result<(), &str>> {
        self.0[end as usize].of(design).map(|field| field.map(|_| ()))
    }
}

/// Which sizes move the parts of a circuit, and where they show in the TDR.
#[derive(Default)]
pub(crate) struct MeasuredGuide(ForDesign<PartGuide, RunningPartGuide>);

impl MeasuredGuide {
    /// Measures it for `design`, unless that is done. Call it once a frame while it is wanted.
    pub(crate) fn follow(&mut self, design: &Via25dConfig, on_done: impl FnOnce() + Send + 'static) {
        self.0.follow(design, RunningPartGuide::poll, || Ok(RunningPartGuide::start(design, on_done)));
    }

    pub(crate) fn of(&self, design: &Via25dConfig) -> Option<Result<&PartGuide, &str>> {
        self.0.of(design)
    }
}
