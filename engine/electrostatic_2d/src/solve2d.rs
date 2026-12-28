//! [`Solve2d`]: a design's meshed scene, ready to solve on this thread or in the background, and
//! [`TemResults2d`], what that gives for the cross-section of a line.

use std::{any::Any, future::Future, pin::Pin};

use job_pool::{Polled, Priority, submit_with};
use rf_math::LineModes;
use serde::{Deserialize, Serialize};

use crate::{
    ContinuousScene2d, DiscreteScene2d, MeshReport2d, Meshed2d,
    Solution2d, SolveJob, SolveOutput, TemParameters,
};

/// The output of work of any kind.
type AnyOutput = Box<dyn Any + Send>;
type AnyResult = Result<AnyOutput, String>;
type Finish<R> = Box<dyn FnOnce(Vec<AnyOutput>) -> Result<R, String> + Send>;

/// Work of any kind that is not started yet.
trait AnyWork: Send {
    fn run(self: Box<Self>) -> AnyResult;
    fn start(self: Box<Self>) -> Pin<Box<dyn Future<Output = AnyResult> + Send>>;
}

/// Some work, how it is done on this thread, and how with jobs.
struct Work<W, F, G> {
    work: W,
    run: F,
    start: G,
}

impl<W, T, F, G, B> AnyWork for Work<W, F, G>
where
    W: Send,
    T: Send + 'static,
    F: FnOnce(W) -> Result<T, String> + Send,
    G: FnOnce(W) -> B + Send,
    B: Future<Output = Result<T, String>> + Send + 'static,
{
    fn run(self: Box<Self>) -> AnyResult {
        (self.run)(self.work).map(|output| Box::new(output) as AnyOutput)
    }

    fn start(self: Box<Self>) -> Pin<Box<dyn Future<Output = AnyResult> + Send>> {
        let running = (self.start)(self.work);
        Box::pin(async { running.await.map(|output| Box::new(output) as AnyOutput) })
    }
}

async fn on_the_pool(job: SolveJob) -> Result<SolveOutput, String> {
    submit_with(Priority::First, job).await.map_err(|e| e.to_string())
}

/// `output` as what the work that made it gives.
fn output_of<T: 'static>(output: AnyOutput) -> Result<T, String> {
    output.downcast().map(|output| *output).map_err(|_| "a job gave the output of another".to_owned())
}

/// Solver jobs and how to turn their outputs into results. [`Self::run`] and [`Self::start`] give
/// the same results.
pub struct Solve2d<R> {
    work: Vec<Box<dyn AnyWork>>,
    finish: Finish<R>,
}

impl<R> Solve2d<R> {
    /// `finish` gets the output of each job, in the order of `jobs`.
    pub fn new(
        jobs: Vec<SolveJob>,
        finish: impl FnOnce(Vec<SolveOutput>) -> Result<R, String> + Send + 'static,
    ) -> Self {
        let any = |work| Box::new(Work { work, run: SolveJob::execute, start: on_the_pool }) as Box<dyn AnyWork>;
        Self {
            work: jobs.into_iter().map(any).collect(),
            finish: Box::new(move |outputs| finish(outputs.into_iter().map(output_of).collect::<Result<_, _>>()?)),
        }
    }

    /// Also does `work`, at the same time in the background, and then turns both results into one. `run` does the work
    /// on this thread, and `start` with jobs, of which some may need the results of others.
    pub fn with_work<W, T, B, U>(
        self,
        work: W,
        run: impl FnOnce(W) -> Result<T, String> + Send + 'static,
        start: impl FnOnce(W) -> B + Send + 'static,
        finish: impl FnOnce(R, T) -> Result<U, String> + Send + 'static,
    ) -> Solve2d<U>
    where
        W: Send + 'static,
        T: Send + 'static,
        B: Future<Output = Result<T, String>> + Send + 'static,
        R: 'static,
    {
        let Self { work: mut all, finish: before } = self;
        all.push(Box::new(Work { work, run, start }));
        Solve2d {
            work: all,
            finish: Box::new(move |mut outputs| {
                let output = outputs.pop().ok_or("a job gave no output")?;
                finish(before(outputs)?, output_of(output)?)
            }),
        }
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
            work: self.work,
            finish: Box::new(move |outputs| finish(outputs).and_then(f)),
        }
    }

    /// Solves on this thread.
    pub fn run(self) -> Result<R, String> {
        let outputs: Result<_, String> =
            self.work.into_iter().map(AnyWork::run).collect();
        (self.finish)(outputs?)
    }

    /// Solves on the [`job_pool`]. `on_progress` is called when there is something for [`RunningSolve2d::poll`], for
    /// example to request a repaint.
    pub fn start(self, on_progress: impl Fn() + Clone + Send + 'static) -> RunningSolve2d<R> {
        let start = |work: Box<dyn AnyWork>| (Polled::new(work.start(), on_progress.clone()), None);
        RunningSolve2d { work: self.work.into_iter().map(start).collect(), finish: Some(self.finish) }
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
            let Ok([SolveOutput::Tem { tem, solutions, loss_tangent, squares_per_m, solve_s }]) =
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
                loss_tangent,
                squares_per_m,
                solve_s,
            })
        }))
    }
}

/// A [`Solve2d`] in the background. Dropping it stops it.
pub struct RunningSolve2d<R> {
    /// With the output of each once it is done.
    work: Vec<(Polled<AnyResult>, Option<AnyResult>)>,
    finish: Option<Finish<R>>,
}

impl<R> RunningSolve2d<R> {
    /// The results once every job is done, and `None` before and after that. Never blocks. Work of several steps only
    /// goes on to the next when this is called.
    pub fn poll(&mut self) -> Option<Result<R, String>> {
        for (work, output) in &mut self.work {
            if output.is_none() {
                *output = work.try_take();
            }
        }
        if self.work.iter().any(|(_, output)| output.is_none()) {
            return None;
        }
        let finish = self.finish.take()?;
        let outputs: Result<_, String> =
            std::mem::take(&mut self.work).into_iter().filter_map(|(_, output)| output).collect();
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
    /// The loss tangent of the single or odd mode, see [`Solution2d::loss_tangent`].
    pub loss_tangent: f64,
    /// What the copper of the signals and the ground adds up to for the single or the odd mode: a metre of the
    /// line has as much resistance as this many squares of its surface, one after the other. At high frequency, where
    /// the current only flows in a thin skin. `None` if some copper is neither a rectangle nor a trace with slanted
    /// sides. A sheet without thickness has none. `transmission_line_2d` adds what hatched planes change.
    pub squares_per_m: Option<f64>,
    /// How long the solver took (seconds).
    pub solve_s: f64,
}

impl TemResults2d {
    /// Impedance, permittivity, and everything per length of each mode.
    pub fn modes(&self) -> LineModes {
        self.tem.modes()
    }
}
