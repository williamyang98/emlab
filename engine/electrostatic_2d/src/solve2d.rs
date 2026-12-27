//! [`Solve2d`]: a design's meshed scene, ready to solve on this thread or in the background, and
//! [`TemResults2d`], what that gives for the cross-section of a line.

use job_pool::{JobError, JobHandle, Priority, submit_with};
use rf_math::LineModes;
use serde::{Deserialize, Serialize};

use crate::{
    ContinuousScene2d, DiscreteScene2d, MeshReport2d, Meshed2d,
    Solution2d, SolveJob, SolveOutput, TemParameters,
};

type Finish<R> = Box<dyn FnOnce(Vec<SolveOutput>) -> Result<R, String> + Send>;

/// Solver jobs and how to turn their outputs into results. [`Self::run`] and [`Self::start`] give
/// the same results.
pub struct Solve2d<R> {
    jobs: Vec<SolveJob>,
    finish: Finish<R>,
}

impl<R> Solve2d<R> {
    /// `finish` gets the output of each job, in the order of `jobs`.
    pub fn new(
        jobs: Vec<SolveJob>,
        finish: impl FnOnce(Vec<SolveOutput>) -> Result<R, String> + Send + 'static,
    ) -> Self {
        Self { jobs, finish: Box::new(finish) }
    }

    /// Transforms the finished result while keeping the underlying solver jobs unchanged,
    /// so both [`Self::run`] and [`Self::start`] stay composable.
    pub fn map<U>(
        self,
        f: impl FnOnce(R) -> Result<U, String> + Send + 'static,
    ) -> Solve2d<U>
    where
        R: 'static,
    {
        let finish = self.finish;
        Solve2d {
            jobs: self.jobs,
            finish: Box::new(move |outputs| finish(outputs).and_then(f)),
        }
    }

    /// Solves on this thread.
    pub fn run(self) -> Result<R, String> {
        let outputs: Result<_, String> =
            self.jobs.into_iter().map(SolveJob::execute).collect();
        (self.finish)(outputs?)
    }

    /// Solves on the [`job_pool`]. `on_progress` is called after each job, for example to request a
    /// repaint. Poll for the results then.
    pub fn start(self, on_progress: impl Fn() + Clone + Send + 'static) -> RunningSolve2d<R> {
        let jobs = self
            .jobs
            .into_iter()
            .map(|job| (submit_with(Priority::First, job).on_done(on_progress.clone()), None))
            .collect();
        RunningSolve2d { jobs, finish: Some(self.finish) }
    }
}

impl Solve2d<TemResults2d> {
    /// The quasi-TEM parameters of a line's cross-section above the net `reference`, and its fields
    /// with the signals driven. `signals` names one net, or the two of a pair. A pair
    /// needs no conductor on `reference`, but has no common mode without one.
    pub fn tem(
        (scene, discrete, mesh): Meshed2d,
        reference: &str,
        signals: &[&str],
    ) -> Result<Self, String> {
        let net = |name: &str| {
            scene.net_by_name(name).ok_or_else(|| format!("the scene has no net '{name}'"))
        };
        let (field_excitations, labels) = match signals {
            [signal] => (vec![vec![(net(signal)?, 1.0)]], vec!["Signal (+1 V)"]),
            [p, n] => {
                let (p, n) = (net(p)?, net(n)?);
                (
                    vec![vec![(p, 0.5), (n, -0.5)], vec![(p, 1.0), (n, 1.0)]],
                    vec!["Differential (+0.5 V / -0.5 V)", "Common (+1 V / +1 V)"],
                )
            }
            _ => return Err("a line has one or two signal nets".to_owned()),
        };
        let job = SolveJob::SolveTem {
            scene: discrete.clone(),
            reference: net(reference)?,
            field_excitations,
        };
        Ok(Self::new(vec![job], move |outputs| {
            let Ok([SolveOutput::Tem { tem, solutions, squares_per_m, solve_s }]) =
                <[_; 1]>::try_from(outputs)
            else {
                return Err("the solver returned something other than TEM parameters".to_owned());
            };
            // Without ground, the same voltage on both nets makes no field
            let fields = if tem.is_grounded() { solutions.len() } else { 1 };
            Ok(TemResults2d {
                scene,
                discrete,
                mesh,
                tem,
                solutions: labels.into_iter().map(str::to_owned).zip(solutions).take(fields).collect(),
                squares_per_m,
                solve_s,
            })
        }))
    }
}

type JobOutput = Result<SolveOutput, String>;

/// A [`Solve2d`] in the background. Dropping it stops it.
pub struct RunningSolve2d<R> {
    /// With the output of those that are done.
    jobs: Vec<(JobHandle<SolveJob>, Option<JobOutput>)>,
    finish: Option<Finish<R>>,
}

impl<R> RunningSolve2d<R> {
    /// The results once every job is done, and `None` before and after that. Never blocks.
    pub fn poll(&mut self) -> Option<Result<R, String>> {
        for (job, output) in &mut self.jobs {
            if output.is_none() {
                *output = job.try_take().map(|result| result.map_err(|e: JobError<String>| e.to_string()));
            }
        }
        if self.jobs.iter().any(|(_, output)| output.is_none()) {
            return None;
        }
        let finish = self.finish.take()?;
        let outputs: Result<_, String> =
            std::mem::take(&mut self.jobs).into_iter().filter_map(|(_, output)| output).collect();
        Some(outputs.and_then(finish))
    }
}

/// The solved cross-section of a line.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TemResults2d {
    pub scene: ContinuousScene2d,
    pub discrete: DiscreteScene2d,
    pub mesh: MeshReport2d,
    pub tem: TemParameters,
    /// Named fields: the signal at 1 V, or for a pair the differential and then the common mode.
    pub solutions: Vec<(String, Solution2d)>,
    /// What the copper of the signals and the ground adds up to for the signal or the differential mode: a metre of the
    /// line has as much resistance as this many squares of its surface, one after the other. At high frequency, where
    /// the current only flows in a thin skin. `None` if the copper isn't made of rectangles. A sheet without thickness
    /// has none.
    pub squares_per_m: Option<f64>,
    /// How long the solver took (seconds).
    pub solve_s: f64,
}

impl TemResults2d {
    /// Impedance, permittivity, and everything per length of each mode.
    pub fn modes(&self) -> LineModes {
        self.tem.modes()
    }

    /// The loss tangent of the single or differential mode, see [`Solution2d::loss_tangent`].
    pub fn loss_tangent(&self) -> f64 {
        self.solutions.first().map_or(0.0, |(_, field)| field.loss_tangent(&self.discrete))
    }
}
