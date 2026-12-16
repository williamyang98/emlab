//! Synchronous (headless/test) and non-blocking background (native `std::thread` + browser
//! Dedicated Web Worker) runner for [`ViaTop2dConfig`].

use electrostatic_2d::{
    BackgroundSolve, ContinuousScene2d, DiscreteScene2d, MeshReport2d, Meshed2d, NetId, SolveJob, SolveOutput,
};

use crate::{ViaTop2dConfig, ViaTop2dResults, ViaTopAnalytics2d};

#[allow(clippy::type_complexity)]
fn build_job(
    config: &ViaTop2dConfig,
    (scene, discrete, report): Meshed2d,
) -> Result<
    (
        SolveJob,
        ContinuousScene2d,
        DiscreteScene2d,
        MeshReport2d,
        Option<ViaTopAnalytics2d>,
        Vec<String>,
    ),
    String,
> {
    let gnd = scene
        .net_by_name("gnd")
        .ok_or_else(|| "via_top_2d scene missing 'gnd' net".to_owned())?;

    let (field_excitations, field_labels): (Vec<Vec<(NetId, f64)>>, Vec<String>) =
        if config.is_differential() {
            let sig_p = scene
                .net_by_name("sig_p")
                .ok_or_else(|| "differential scene missing 'sig_p' net".to_owned())?;
            let sig_n = scene
                .net_by_name("sig_n")
                .ok_or_else(|| "differential scene missing 'sig_n' net".to_owned())?;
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

/// Runs a 2D top cross-section via solve synchronously on the calling thread.
pub fn run_sync(config: &ViaTop2dConfig) -> Result<ViaTop2dResults, String> {
    run_meshed_sync(config, config.mesh()?)
}

/// [`run_sync`] for a cross-section that is already meshed, such as the one `config` builds with
/// more shapes added to it. It must have the nets of `config.build()`.
/// The analytical model still describes `config`.
pub fn run_meshed_sync(
    config: &ViaTop2dConfig,
    meshed: Meshed2d,
) -> Result<ViaTop2dResults, String> {
    let (job, scene, discrete, mesh, analytics, labels) = build_job(config, meshed)?;
    let profiled = job.execute_profiled()?;
    match profiled.output {
        SolveOutput::Tem { tem, solutions } => Ok(ViaTop2dResults {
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

/// Non-blocking runner executing the `faer` sparse LU solve on a background thread
/// (`std::thread` on native, Dedicated Web Worker on browser `wasm32`).
pub struct ViaTop2dRunner {
    handle: BackgroundSolve,
    scene: ContinuousScene2d,
    discrete: DiscreteScene2d,
    mesh: MeshReport2d,
    analytics: Option<ViaTopAnalytics2d>,
    field_labels: Vec<String>,
}

impl ViaTop2dRunner {
    pub fn start<F>(config: &ViaTop2dConfig, on_done: F) -> Result<Self, String>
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

    #[inline]
    pub fn is_running(&self) -> bool {
        !self.handle.is_finished()
    }

    pub fn poll(&mut self) -> Option<Result<ViaTop2dResults, String>> {
        let profiled = self.handle.try_take_profiled()?;
        Some(profiled.and_then(|p| match p.output {
            SolveOutput::Tem { tem, solutions } => Ok(ViaTop2dResults {
                scene: self.scene.clone(),
                discrete: self.discrete.clone(),
                mesh: self.mesh.clone(),
                analytics: self.analytics,
                tem,
                solutions: self.field_labels.iter().cloned().zip(solutions).collect(),
                profile: p.profile,
            }),
            _ => Err("unexpected SolveOutput variant".to_owned()),
        }))
    }
}
