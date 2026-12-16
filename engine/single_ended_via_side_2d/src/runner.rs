//! Solving a [`SingleEndedVia2dConfig`], or a changed version of its scene.

use electrostatic_2d::{Meshed2d, ProfiledSolveOutput, Solve2d, SolveJob, SolveOutput};

use crate::{SingleEndedVia2dConfig, SingleEndedVia2dResults};

impl SingleEndedVia2dConfig {
    /// Meshes the cross-section. Then `run` or `start` the solve.
    pub fn prepare(&self) -> Result<Solve2d<SingleEndedVia2dResults>, String> {
        self.prepare_meshed(self.mesh()?)
    }

    /// [`Self::prepare`] for a cross-section that is already meshed, such as the one this config
    /// builds with more shapes added to it. It must have the nets of [`Self::build`]. The
    /// inductance and the DC resistance are those of the barrel that this config describes.
    pub fn prepare_meshed(
        &self,
        (scene, discrete, mesh): Meshed2d,
    ) -> Result<Solve2d<SingleEndedVia2dResults>, String> {
        let via = scene.net_by_name("via").ok_or("the scene has no net 'via'")?;
        let at_one_volt = |scene| SolveJob::SolveNets {
            scene,
            excitations: vec![vec![(via, 1.0)]],
        };
        let jobs = vec![
            at_one_volt(discrete.clone()),
            at_one_volt(discrete.with_vacuum_dielectric()),
        ];
        let config = self.clone();
        Ok(Solve2d::new(jobs, move |outputs| {
            let (mut solutions, mut profiles) = (Vec::new(), Vec::new());
            for ProfiledSolveOutput { output, profile } in outputs {
                if let SolveOutput::Solutions(solved) = output {
                    solutions.extend(solved);
                }
                profiles.push(profile);
            }
            let [dielectric, vacuum] = <[_; 2]>::try_from(solutions)
                .map_err(|_| "the solver did not return a field for each job".to_owned())?;
            let nodes = || discrete.net_nodes(via).iter().copied();
            let capacitance_f = dielectric.conductor_charge(nodes());
            let capacitance_vacuum_f = vacuum.conductor_charge(nodes());
            Ok(SingleEndedVia2dResults::from_solves(
                &config,
                scene,
                discrete,
                mesh,
                capacitance_f,
                capacitance_vacuum_f,
                dielectric,
                profiles,
            ))
        }))
    }
}

/// Meshes and solves a via's cross-section on this thread.
pub fn run_sync(config: &SingleEndedVia2dConfig) -> Result<SingleEndedVia2dResults, String> {
    config.prepare()?.run()
}
