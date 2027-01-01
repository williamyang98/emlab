//! Runs the via optimiser of `via_design` on 2.5D, and gets it ready for any solver: 3D starts from a fit in 2.5D.
//!
//! How the optimiser works: @design(analysis/via_tuning#in-2-5d-and-in-3d). Getting ready can be a job: @design(web_workers).

use job_pool::{Job, JobContext, JobError, JobHandle, Priority, submit_with};
use serde::{Deserialize, Serialize};
use via_design::{
    FirstRuns, KnownFeeds, OptimisedResults, ViaConfig, ViaMeasurements, ViaOptimiseSpec, ViaOptimiseStatus,
    ViaOptimiser, ViaSearchParam, ViaSolver,
};

use crate::{Via25dConfig, Via25dResults, run_sync};

/// Most tuning runs in 2.5D before the first one in 3D.
const WARM_START_RUNS: usize = 6;

impl OptimisedResults for Via25dResults {
    fn measurements<'a>(&'a self, _: &'a ViaConfig) -> ViaMeasurements<'a> {
        self.measurements()
    }
}

/// The optimiser of `base`, ready for its first run. Solves automatic trace widths first, so that it starts from those
/// that `base` is solved with. For 3D it also fits the via body in 2.5D, before spending FDTD runs.
pub fn start_optimiser<R: OptimisedResults>(
    base: &ViaConfig,
    spec: ViaOptimiseSpec,
) -> Result<ViaOptimiser<R>, String> {
    KnownFeeds::solve_auto(base)?.with(|| {
        let mut optimiser = ViaOptimiser::new(base, spec)?;
        // Without a better one, it keeps the start of the 2D models
        if optimiser.spec().has_warm_start()
            && let Ok(fitted) = fit_body(optimiser.seed(), optimiser.spec())
            && fitted.validate().is_ok()
        {
            optimiser.set_warm_start(fitted);
        }
        Ok(optimiser)
    })
}

/// `seed` with the via body that `spec` tunes fitted in 2.5D. The traces stay as they are, unless their heights move.
fn fit_body(seed: &ViaConfig, spec: &ViaOptimiseSpec) -> Result<ViaConfig, String> {
    let body: Vec<ViaSearchParam> = spec.body.iter().map(|var| var.param).collect();
    if body.is_empty() {
        return Ok(seed.clone());
    }
    let traces = spec.feed.iter().filter(|_| spec.moves_traces());
    let traces: Vec<ViaSearchParam> = traces.map(|var| var.param).collect();
    // Coarser than usual, so that it takes less than half a second
    let config = Via25dConfig {
        resolution_2d_m: 0.04e-3,
        max_cell_2d_m: 0.35e-3,
        ..Via25dConfig::from_via(seed.clone())
    };
    let spec = ViaOptimiseSpec {
        max_runs: WARM_START_RUNS,
        ..ViaOptimiseSpec::new(ViaSolver::Cuts25d, seed, spec.target_ohms, &traces, &body)
    };
    let optimiser = optimise_via_25d(&config, spec)?;
    Ok(optimiser.best().map_or_else(|| seed.clone(), |best| best.config.clone()))
}

/// Runs the optimiser in 2.5D until it finishes, on this thread.
pub fn optimise_via_25d(
    base: &Via25dConfig,
    spec: ViaOptimiseSpec,
) -> Result<ViaOptimiser<Via25dResults>, String> {
    base.validate()?;
    let mut optimiser = start_optimiser(&base.via, spec)?;
    while let Some((_, via)) = optimiser.next_candidate() {
        let results = run_sync(&Via25dConfig { via: via.clone(), ..base.clone() })?;
        optimiser.record(results);
    }
    match optimiser.status() {
        ViaOptimiseStatus::Failed(message) => Err(message.clone()),
        _ => Ok(optimiser),
    }
}

/// [`start_optimiser`] as a job.
#[derive(Serialize, Deserialize)]
pub(crate) struct StartOptimiser {
    base: ViaConfig,
    spec: ViaOptimiseSpec,
    known: KnownFeeds,
}

impl Job for StartOptimiser {
    const NAME: &'static str = "prepare the via optimiser";
    type Output = FirstRuns;
    type Error = String;

    fn run(self, context: &JobContext) -> Result<FirstRuns, JobError<String>> {
        let feeds = self.known.with(|| KnownFeeds::solve_auto(&self.base)).map_err(JobError::Failed)?;
        context.check_stop()?;
        let optimiser: ViaOptimiser =
            feeds.with(|| start_optimiser(&self.base, self.spec)).map_err(JobError::Failed)?;
        Ok(optimiser.first_runs())
    }
}

/// A [`ViaOptimiser`] that is being prepared. Dropping it stops that.
pub struct StartingOptimiser {
    base: ViaConfig,
    spec: ViaOptimiseSpec,
    job: JobHandle<StartOptimiser>,
}

impl StartingOptimiser {
    /// Starts [`start_optimiser`] in the background, as it can take a second. `on_done` is called when
    /// there is a result, for example to request a repaint.
    pub fn new(
        base: &ViaConfig,
        spec: ViaOptimiseSpec,
        on_done: impl FnOnce() + Send + 'static,
    ) -> Result<Self, String> {
        // Says at once what is wrong
        ViaOptimiser::<Via25dResults>::without_warm_start(base, spec.clone())?;
        let job = StartOptimiser { base: base.clone(), spec: spec.clone(), known: KnownFeeds::of(base) };
        Ok(Self { base: base.clone(), spec, job: submit_with(Priority::First, job).on_done(on_done) })
    }

    /// The optimiser once it is ready, and `None` before and after that. Never blocks.
    pub fn poll<R: OptimisedResults>(&mut self) -> Option<Result<ViaOptimiser<R>, String>> {
        Some(match self.job.try_take()? {
            Ok(first) => ViaOptimiser::from_first_runs(&self.base, self.spec.clone(), first),
            Err(why) => Err(why.to_string()),
        })
    }
}
