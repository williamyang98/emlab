//! Synchronous (headless/test) and non-blocking background (native `std::thread` + browser
//! Dedicated Web Worker) runner for [`SingleEndedVia2dConfig`].

use electrostatic_2d::{
    BackgroundSolve, ContinuousScene2d, DiscreteScene2d, MeshReport2d, Meshed2d, NetId, ProfiledSolveOutput,
    SolveJob, SolveOutput,
};

use crate::{SingleEndedVia2dConfig, SingleEndedVia2dResults};

#[allow(clippy::type_complexity)]
fn build_jobs(
    (scene, discrete, report): Meshed2d,
) -> Result<
    (
        SolveJob,
        SolveJob,
        ContinuousScene2d,
        MeshReport2d,
        DiscreteScene2d,
        NetId,
    ),
    String,
> {
    let via = scene
        .net_by_name("via")
        .ok_or_else(|| "via scene missing 'via' net".to_owned())?;

    let diel_job = SolveJob::SolveNets {
        scene: discrete.clone(),
        excitations: vec![vec![(via, 1.0)]],
    };
    let vac_job = SolveJob::SolveNets {
        scene: discrete.with_vacuum_dielectric(),
        excitations: vec![vec![(via, 1.0)]],
    };
    Ok((diel_job, vac_job, scene, report, discrete, via))
}

/// Runs the axisymmetric 2D via solve synchronously on the calling thread (for tests and CLI).
pub fn run_sync(config: &SingleEndedVia2dConfig) -> Result<SingleEndedVia2dResults, String> {
    run_meshed_sync(config, config.mesh()?)
}

/// [`run_sync`] for a cross-section that is already meshed, such as the one `config` builds with
/// more shapes added to it. It must have the nets of `config.build()`.
/// The inductance and the DC resistance are those of the barrel that `config` describes.
pub fn run_meshed_sync(
    config: &SingleEndedVia2dConfig,
    meshed: Meshed2d,
) -> Result<SingleEndedVia2dResults, String> {
    let (diel_job, vac_job, scene, mesh, discrete, via) = build_jobs(meshed)?;

    let diel_p = diel_job.execute_profiled()?;
    let vac_p = vac_job.execute_profiled()?;

    let diel_sol = match diel_p.output {
        SolveOutput::Solutions(mut sols) => sols.pop().ok_or("missing dielectric solution")?,
        _ => return Err("unexpected SolveOutput variant".to_owned()),
    };
    let vac_sol = match vac_p.output {
        SolveOutput::Solutions(mut sols) => sols.pop().ok_or("missing vacuum solution")?,
        _ => return Err("unexpected SolveOutput variant".to_owned()),
    };

    let c_diel = diel_sol.conductor_charge(discrete.net_nodes(via).iter().copied());
    let c_vac = vac_sol.conductor_charge(discrete.net_nodes(via).iter().copied());
    Ok(SingleEndedVia2dResults::from_solves(
        config,
        scene,
        discrete,
        mesh,
        c_diel,
        c_vac,
        diel_sol,
        vec![diel_p.profile, vac_p.profile],
    ))
}

/// Non-blocking runner executing both the dielectric and vacuum cylindrical solves off the UI
/// thread (`std::thread` on native, Dedicated Web Worker on browser `wasm32`).
pub struct SingleEndedVia2dRunner {
    config: SingleEndedVia2dConfig,
    scene: ContinuousScene2d,
    mesh: MeshReport2d,
    discrete: DiscreteScene2d,
    via: NetId,
    diel_handle: BackgroundSolve,
    vac_handle: BackgroundSolve,
    diel_done: Option<Result<ProfiledSolveOutput, String>>,
    vac_done: Option<Result<ProfiledSolveOutput, String>>,
}

impl SingleEndedVia2dRunner {
    pub fn start<F>(config: &SingleEndedVia2dConfig, on_done: F) -> Result<Self, String>
    where
        F: Fn() + Send + Sync + 'static,
    {
        let (diel_job, vac_job, scene, mesh, discrete, via) = build_jobs(config.mesh()?)?;
        let cb = std::sync::Arc::new(on_done);
        let cb1 = std::sync::Arc::clone(&cb);
        let cb2 = cb;
        let diel_handle = BackgroundSolve::spawn(diel_job, move || cb1());
        let vac_handle = BackgroundSolve::spawn(vac_job, move || cb2());
        Ok(Self {
            config: config.clone(),
            scene,
            mesh,
            discrete,
            via,
            diel_handle,
            vac_handle,
            diel_done: None,
            vac_done: None,
        })
    }

    pub fn is_running(&self) -> bool {
        self.diel_done.is_none() || self.vac_done.is_none()
    }

    pub fn poll(&mut self) -> Option<Result<SingleEndedVia2dResults, String>> {
        if self.diel_done.is_none()
            && let Some(r) = self.diel_handle.try_take_profiled()
        {
            self.diel_done = Some(r);
        }
        if self.vac_done.is_none()
            && let Some(r) = self.vac_handle.try_take_profiled()
        {
            self.vac_done = Some(r);
        }
        if self.diel_done.is_none() || self.vac_done.is_none() {
            return None;
        }

        let diel_res = self.diel_done.take()?;
        let vac_res = self.vac_done.take()?;

        let (diel_sol, diel_profile) = match diel_res {
            Ok(ProfiledSolveOutput {
                output: SolveOutput::Solutions(mut s),
                profile,
            }) => match s.pop() {
                Some(sol) => (sol, profile),
                None => return Some(Err("missing dielectric solution".to_owned())),
            },
            Ok(_) => return Some(Err("unexpected SolveOutput variant".to_owned())),
            Err(e) => return Some(Err(e)),
        };
        let (vac_sol, vac_profile) = match vac_res {
            Ok(ProfiledSolveOutput {
                output: SolveOutput::Solutions(mut s),
                profile,
            }) => match s.pop() {
                Some(sol) => (sol, profile),
                None => return Some(Err("missing vacuum solution".to_owned())),
            },
            Ok(_) => return Some(Err("unexpected SolveOutput variant".to_owned())),
            Err(e) => return Some(Err(e)),
        };

        let c_diel = diel_sol.conductor_charge(self.discrete.net_nodes(self.via).iter().copied());
        let c_vac = vac_sol.conductor_charge(self.discrete.net_nodes(self.via).iter().copied());

        Some(Ok(SingleEndedVia2dResults::from_solves(
            &self.config,
            self.scene.clone(),
            self.discrete.clone(),
            self.mesh.clone(),
            c_diel,
            c_vac,
            diel_sol,
            vec![diel_profile, vac_profile],
        )))
    }
}
