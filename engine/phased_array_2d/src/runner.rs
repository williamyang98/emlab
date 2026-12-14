//! [`PhasedArraySimulation`]: bakes a [`DiscreteScene`] into a [`Simulation`], resolves feed
//! sources, near-field probes, and the NTFF Huygens box by label from [`ContinuousScene`], and
//! supports both live steering without rebake and headless `run_to_completion().await`.

use std::f64::consts::PI;

use cgmath::Vector3;
use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, FarFieldId, FarFieldTicket, MeshReport, NtffProbeHandle,
    ProbeId, ScaledProbe, SceneId, SourceId,
    probes::ProbeHandle,
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuContext, GpuStream, primitives::Axis3D};

use crate::{
    config::{DEFAULT_RAMP_CYCLES, DEFAULT_TOTAL_CYCLES, PhasedArrayConfig},
    results::PhasedArrayResults,
};

const HEADLESS_CUT_SAMPLES: usize = 181;
const HEADLESS_SPHERE_N_THETA: usize = 49;
const HEADLESS_SPHERE_N_PHI: usize = 97;

fn find_source(scene: &ContinuousScene, label: &str) -> Result<SourceId, String> {
    scene
        .feature_ids()
        .find_map(|id| match id {
            SceneId::Source(s) if scene.label_of(id) == Some(label) => Some(s),
            _ => None,
        })
        .ok_or_else(|| format!("ContinuousScene is missing source '{label}'"))
}

fn find_probe(scene: &ContinuousScene, label: &str) -> Result<ProbeId, String> {
    scene
        .feature_ids()
        .find_map(|id| match id {
            SceneId::Probe(p) if scene.label_of(id) == Some(label) => Some(p),
            _ => None,
        })
        .ok_or_else(|| format!("ContinuousScene is missing probe '{label}'"))
}

fn find_far_field(scene: &ContinuousScene, label: &str) -> Result<FarFieldId, String> {
    scene
        .feature_ids()
        .find_map(|id| match id {
            SceneId::FarField(f) if scene.label_of(id) == Some(label) => Some(f),
            _ => None,
        })
        .ok_or_else(|| format!("ContinuousScene is missing far-field box '{label}'"))
}

/// Detached handles and metadata from a baked [`PhasedArraySimulation`], for callers (such as
/// `ec_fdtd_scenarios::LiveRun`) that own the [`Simulation`] separately.
pub struct PhasedArrayProbeSet {
    pub config: PhasedArrayConfig,
    /// `(mx, my, SourceHandle)` per patch element, row by row.
    pub feeds: Vec<(usize, usize, SourceHandle)>,
    pub source_handles: Vec<SourceHandle>,
    /// Distributed co-polar `Ex` near-field probes above the array.
    pub nf_probes: Vec<ScaledProbe>,
    pub ntff_probe: NtffProbeHandle,
    pub z_patch: usize,
    pub grid_size: Vector3<usize>,
    pub dt_s: f64,
}

impl PhasedArrayProbeSet {
    pub fn probes(&self) -> Vec<&ProbeHandle> {
        self.nf_probes.iter().map(|p| &p.handle).collect()
    }

    /// Computes the CW excitation sample for element `(mx, my)` at `step` with `ramp_cycles`.
    pub fn feed_sample(
        config: &PhasedArrayConfig,
        dt: f64,
        ramp_cycles: f64,
        step: usize,
        mx: usize,
        my: usize,
    ) -> f32 {
        let omega = 2.0 * PI * config.freq_hz;
        let t_ramp = ramp_cycles / config.freq_hz;
        let t = (step as f64) * dt;
        let ramp = 0.5 * (1.0 - (PI * (t / t_ramp).min(1.0)).cos());
        let (beta_x, beta_y) = config.progressive_phases_rad();
        let wx = config.axis_weights(config.nx_elements);
        let wy = config.axis_weights(config.ny_elements);
        let cx = 0.5 * ((config.nx_elements as f64) - 1.0);
        let cy = 0.5 * ((config.ny_elements as f64) - 1.0);
        let w_max = wx.iter().copied().fold(1e-12_f64, f64::max)
            * wy.iter().copied().fold(1e-12_f64, f64::max);
        let w = (wx[mx] * wy[my]) / w_max;
        let phase = ((mx as f64) - cx) * beta_x + ((my as f64) - cy) * beta_y;
        (w * ramp * (omega * t + phase).sin()) as f32
    }

    pub fn total_steps(&self, total_cycles: f64) -> usize {
        ((total_cycles / self.config.freq_hz) / self.dt_s).ceil() as usize
    }

    /// Enqueues the 3 standard GPU NTFF reductions (elevation cut, azimuth cut, 3D sphere).
    pub fn enqueue_ntff_eval(
        &self,
        sim: &mut Simulation,
        cut_samples: usize,
        sphere_n_theta: usize,
        sphere_n_phi: usize,
    ) -> Vec<FarFieldTicket> {
        if sim.current_step() == 0 {
            return Vec::new();
        }
        let phi0_rad = self.config.steer_phi_deg.to_radians();
        let theta_cut_rad = self.config.azimuth_cut_theta_deg().to_radians();
        let mut tickets = Vec::with_capacity(3);
        if let Ok(t) =
            sim.eval_ntff_full_phi_cut(&self.ntff_probe, phi0_rad, cut_samples, Some(&[0]))
        {
            tickets.push(t);
        }
        if let Ok(t) =
            sim.eval_ntff_theta_cut(&self.ntff_probe, theta_cut_rad, cut_samples, Some(&[0]))
        {
            tickets.push(t);
        }
        if let Ok(t) =
            sim.eval_ntff_sphere(&self.ntff_probe, sphere_n_theta, sphere_n_phi, Some(&[0]))
        {
            tickets.push(t);
        }
        tickets
    }
}

/// Live GPU simulation of a [`PhasedArrayConfig`], supporting both live phase/taper steering
/// without rebaking and headless `run_to_completion().await`.
pub struct PhasedArraySimulation {
    sim: Simulation,
    handles: PhasedArrayProbeSet,
}

impl PhasedArraySimulation {
    /// Runs `PhasedArrayConfig -> ContinuousScene -> Mesher -> DiscreteScene -> Simulation`, also
    /// returning `(ContinuousScene, DiscreteScene, MeshReport)` for callers that inspect geometry.
    pub fn from_config(
        stream: GpuStream,
        config: PhasedArrayConfig,
    ) -> Result<(Self, ContinuousScene, DiscreteScene, MeshReport), String> {
        let (scene, discrete, report) = config.mesh()?;
        let runner = Self::bake(stream, config, &scene, discrete.clone(), &report)?;
        Ok((runner, scene, discrete, report))
    }

    /// Bakes an already-meshed [`DiscreteScene`] into a [`PhasedArraySimulation`], resolving
    /// feeds, near-field probes, and the NTFF box by label from `scene`.
    pub fn bake(
        stream: GpuStream,
        config: PhasedArrayConfig,
        scene: &ContinuousScene,
        discrete: DiscreteScene,
        report: &MeshReport,
    ) -> Result<Self, String> {
        let mut feed_ids = Vec::with_capacity(config.nx_elements * config.ny_elements);
        for my in 0..config.ny_elements {
            for mx in 0..config.nx_elements {
                let id = find_source(scene, &format!("patch_{mx}_{my}"))?;
                feed_ids.push((mx, my, id));
            }
        }
        let nf_labels = ["nf_center", "nf_pos_x", "nf_neg_x", "nf_pos_y", "nf_neg_y"];
        let nf_ids: Vec<ProbeId> = nf_labels
            .iter()
            .map(|label| find_probe(scene, label))
            .collect::<Result<_, _>>()?;
        let ff_id = find_far_field(scene, "planar_array_ntff")?;

        let sim = discrete
            .bake_simulation(stream)
            .map_err(|e| e.to_string())?;
        let dt_s = sim.dt();

        let feeds: Vec<(usize, usize, SourceHandle)> = feed_ids
            .into_iter()
            .map(|(mx, my, id)| {
                let handle = sim
                    .source(id)
                    .ok_or_else(|| format!("feed ({mx}, {my}) was not baked"))?;
                Ok((mx, my, handle))
            })
            .collect::<Result<_, String>>()?;
        let source_handles: Vec<SourceHandle> = feeds.iter().map(|&(_, _, h)| h).collect();
        let nf_probes: Vec<ScaledProbe> = nf_ids
            .into_iter()
            .map(|id| {
                sim.probe(id)
                    .cloned()
                    .ok_or_else(|| "a near-field probe was not baked".to_owned())
            })
            .collect::<Result<_, String>>()?;
        let ntff_probe = sim
            .far_field(ff_id)
            .cloned()
            .ok_or_else(|| "far-field box was not baked".to_owned())?;
        let z_patch = report
            .grid
            .nearest_line(Axis3D::Z, config.substrate_height_m)
            .0;

        Ok(Self {
            sim,
            handles: PhasedArrayProbeSet {
                config,
                feeds,
                source_handles,
                nf_probes,
                ntff_probe,
                z_patch,
                grid_size: report.grid.size,
                dt_s,
            },
        })
    }

    pub fn into_parts(self) -> (Simulation, PhasedArrayProbeSet) {
        (self.sim, self.handles)
    }

    pub fn config(&self) -> &PhasedArrayConfig {
        &self.handles.config
    }

    pub fn config_mut(&mut self) -> &mut PhasedArrayConfig {
        &mut self.handles.config
    }

    pub fn sim(&self) -> &Simulation {
        &self.sim
    }

    pub fn sim_mut(&mut self) -> &mut Simulation {
        &mut self.sim
    }

    pub fn handles(&self) -> &PhasedArrayProbeSet {
        &self.handles
    }

    /// Advances `steps` CW time steps using the current `config` steering angles and taper
    /// (allowing live beam steering without rebaking), sampling the NTFF box each step.
    pub fn step_live(&mut self, steps: usize, ramp_cycles: f64) -> Result<(), String> {
        if steps == 0 {
            return Ok(());
        }
        let dt = self.sim.dt();
        let omega = 2.0 * PI * self.handles.config.freq_hz;
        let t_ramp = ramp_cycles / self.handles.config.freq_hz;
        let (beta_x, beta_y) = self.handles.config.progressive_phases_rad();
        let wx = self.handles.config.axis_weights(self.handles.config.nx_elements);
        let wy = self.handles.config.axis_weights(self.handles.config.ny_elements);
        let cx = 0.5 * ((self.handles.config.nx_elements as f64) - 1.0);
        let cy = 0.5 * ((self.handles.config.ny_elements as f64) - 1.0);
        let w_max = wx.iter().copied().fold(1e-12_f64, f64::max)
            * wy.iter().copied().fold(1e-12_f64, f64::max);

        let mut updates = Vec::with_capacity(self.handles.feeds.len());
        for _ in 0..steps {
            let step_idx = self.sim.current_step();
            let t = (step_idx as f64) * dt;
            let ramp = 0.5 * (1.0 - (PI * (t / t_ramp).min(1.0)).cos());

            updates.clear();
            for &(mx, my, handle) in &self.handles.feeds {
                let w = (wx[mx] * wy[my]) / w_max;
                let phase = ((mx as f64) - cx) * beta_x + ((my as f64) - cy) * beta_y;
                let value = (w * ramp * (omega * t + phase).sin()) as f32;
                updates.push((handle, value));
            }
            self.sim
                .update_sources(&updates)
                .map_err(|e| e.to_string())?;
            self.sim.step();
            self.sim
                .sample_probe(&self.handles.ntff_probe)
                .map_err(|e| e.to_string())?;
        }
        self.sim.flush();
        Ok(())
    }

    /// Headlessly runs `total_cycles` of CW excitation, evaluates the 3 GPU NTFF reductions, and
    /// returns [`PhasedArrayResults`].
    pub async fn run_to_completion(
        &mut self,
        total_cycles: f64,
        ramp_cycles: f64,
    ) -> Result<PhasedArrayResults, String> {
        let target = self.handles.total_steps(total_cycles);
        let remaining = target.saturating_sub(self.sim.current_step());
        if remaining > 0 {
            self.step_live(remaining, ramp_cycles)?;
        }
        let tickets = self.handles.enqueue_ntff_eval(
            &mut self.sim,
            HEADLESS_CUT_SAMPLES,
            HEADLESS_SPHERE_N_THETA,
            HEADLESS_SPHERE_N_PHI,
        );
        self.sim.flush();
        if tickets.len() < 3 {
            return Err("failed to enqueue all 3 NTFF reductions".to_owned());
        }
        let mut results = Vec::with_capacity(3);
        for t in tickets {
            results.push(t.await.map_err(|e| e.to_string())?);
        }
        let mut it = results.into_iter();
        let elev_cut = it.next().unwrap();
        let azim_cut = it.next().unwrap();
        let sphere = it.next().unwrap();
        Ok(PhasedArrayResults::from_ntff(
            &self.handles.config,
            elev_cut,
            azim_cut,
            sphere,
            HEADLESS_CUT_SAMPLES,
            HEADLESS_SPHERE_N_THETA,
            HEADLESS_SPHERE_N_PHI,
        ))
    }
}

/// One-shot headless entry point for tests and scripts:
/// `PhasedArrayConfig -> ContinuousScene -> Mesher -> DiscreteScene -> Simulation -> PhasedArrayResults`.
pub async fn simulate_phased_array(
    ctx: &GpuContext,
    config: &PhasedArrayConfig,
) -> Result<PhasedArrayResults, String> {
    let stream = ctx.stream(Some("phased_array_2d"));
    let (mut runner, _, _, _) = PhasedArraySimulation::from_config(stream, config.clone())?;
    runner
        .run_to_completion(DEFAULT_TOTAL_CYCLES, DEFAULT_RAMP_CYCLES)
        .await
}
