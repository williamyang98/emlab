//! Synchronous (headless/test) and non-blocking background (native `std::thread` + browser
//! Dedicated Web Worker) runner for [`TransmissionLine2dConfig`].

use electrostatic_2d::{
    BackgroundSolve, ContinuousScene2d, DiscreteScene2d, MeshReport2d, Meshed2d, NetId, SolveJob, SolveOutput,
};
use rf_math::LineAnalytics;

use crate::{TransmissionLine2dConfig, TransmissionLine2dResults};

#[allow(clippy::type_complexity)]
fn build_job(
    config: &TransmissionLine2dConfig,
    (scene, discrete, report): Meshed2d,
) -> Result<
    (
        SolveJob,
        ContinuousScene2d,
        DiscreteScene2d,
        MeshReport2d,
        Option<LineAnalytics>,
        Vec<String>,
    ),
    String,
> {
    let gnd = scene
        .net_by_name("gnd")
        .ok_or_else(|| "scene missing 'gnd' net".to_owned())?;

    let (field_excitations, field_labels): (Vec<Vec<(NetId, f64)>>, Vec<String>) =
        if config.is_coupled() {
            let sig_p = scene
                .net_by_name("sig_p")
                .ok_or_else(|| "coupled scene missing 'sig_p' net".to_owned())?;
            let sig_n = scene
                .net_by_name("sig_n")
                .ok_or_else(|| "coupled scene missing 'sig_n' net".to_owned())?;
            (
                vec![
                    vec![(sig_p, 0.5), (sig_n, -0.5)],
                    vec![(sig_p, 1.0), (sig_n, 1.0)],
                ],
                vec![
                    "Differential (+0.5 V / -0.5 V)".to_owned(),
                    "Common (+1 V / +1 V)".to_owned(),
                ],
            )
        } else {
            let sig = scene
                .net_by_name("sig")
                .ok_or_else(|| "single-ended scene missing 'sig' net".to_owned())?;
            (vec![vec![(sig, 1.0)]], vec!["Signal (+1 V)".to_owned()])
        };

    let analytics = config.analytics().and_then(Result::ok);
    let job = SolveJob::SolveTem {
        scene: discrete.clone(),
        reference: gnd,
        field_excitations,
    };
    Ok((job, scene, discrete, report, analytics, field_labels))
}

/// Runs a 2D transmission-line solve synchronously on the calling thread (ideal for tests and CLI).
pub fn run_sync(config: &TransmissionLine2dConfig) -> Result<TransmissionLine2dResults, String> {
    run_meshed_sync(config, config.mesh()?)
}

/// [`run_sync`] for a cross-section that is already meshed, such as the one `config` builds with
/// more shapes added to it. It must have the nets of `config.build()`.
/// The analytical model still describes `config`.
pub fn run_meshed_sync(
    config: &TransmissionLine2dConfig,
    meshed: Meshed2d,
) -> Result<TransmissionLine2dResults, String> {
    let (job, scene, discrete, mesh, analytics, labels) = build_job(config, meshed)?;
    let profiled = job.execute_profiled()?;
    match profiled.output {
        SolveOutput::Tem { tem, solutions } => Ok(TransmissionLine2dResults {
            scene,
            discrete,
            mesh,
            analytics,
            tem,
            solutions: labels.into_iter().zip(solutions).collect(),
            profile: profiled.profile,
        }),
        _ => Err("unexpected SolveOutput variant".to_owned()),
    }
}

/// Non-blocking runner that executes the `faer` sparse LU solve on a background thread
/// (`std::thread` on native, Dedicated Web Worker on browser `wasm32`).
pub struct TransmissionLine2dRunner {
    handle: BackgroundSolve,
    scene: ContinuousScene2d,
    discrete: DiscreteScene2d,
    mesh: MeshReport2d,
    analytics: Option<LineAnalytics>,
    field_labels: Vec<String>,
}

impl TransmissionLine2dRunner {
    /// Meshes `config` and launches the sparse LU solve in the background.
    /// `on_done` is invoked once the solve finishes (for example `ctx.request_repaint()`).
    pub fn start<F>(config: &TransmissionLine2dConfig, on_done: F) -> Result<Self, String>
    where
        F: FnOnce() + Send + 'static,
    {
        let (job, scene, discrete, mesh, analytics, field_labels) =
            build_job(config, config.mesh()?)?;
        let handle = BackgroundSolve::spawn(job, on_done);
        Ok(Self {
            handle,
            scene,
            discrete,
            mesh,
            analytics,
            field_labels,
        })
    }

    /// Returns `true` while the background solve is still running.
    #[inline]
    pub fn is_running(&self) -> bool {
        !self.handle.is_finished()
    }

    /// Non-blockingly checks whether the background solve finished and takes its result.
    pub fn poll(&mut self) -> Option<Result<TransmissionLine2dResults, String>> {
        let profiled = self.handle.try_take_profiled()?;
        Some(profiled.and_then(|p| match p.output {
            SolveOutput::Tem { tem, solutions } => Ok(TransmissionLine2dResults {
                scene: self.scene.clone(),
                discrete: self.discrete.clone(),
                mesh: self.mesh.clone(),
                analytics: self.analytics,
                tem,
                solutions: self.field_labels.clone().into_iter().zip(solutions).collect(),
                profile: p.profile,
            }),
            _ => Err("unexpected SolveOutput variant".to_owned()),
        }))
    }
}
