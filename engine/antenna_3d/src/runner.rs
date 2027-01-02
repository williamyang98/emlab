//! [`AntennaSimulation`]: an antenna that is driven with a short pulse until it has died down. The voltage and the
//! current at its port give S11, and a box around it records the far field.

use std::{
    f64::consts::FRAC_PI_2,
    sync::{Mutex, MutexGuard},
};

use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, FarFieldResult, FarFieldTicket, MeshReport, MeshSummary, NtffProbeHandle,
    PortProbe, ProbeHandle, PulsedRun, Simulation, SourceHandle, pulsed_run::run_to_completion,
};
use gpu_common::{GpuContext, GpuStream};
use rf_math::{gaussian_pulse_steps, gaussian_pulse_window_s, recommended_gaussian_pulse};

use crate::{
    PatchConfig,
    results::{AntennaFarField, AntennaResults, CUT_HALF_SAMPLES, SPHERE_N_PHI, SPHERE_N_THETA},
};

/// How far the pulse, before it is differentiated, has dropped at the highest frequency (dB).
const PULSE_DROP_DB: f64 = 15.0;
/// How many of its standard deviations it starts before its peak.
const PULSE_DELAY_SIGMAS: f64 = 5.0;

/// What drives and measures an antenna, without its [`Simulation`].
pub struct AntennaRun {
    pub config: PatchConfig,
    pub mesh: MeshSummary,
    sources: [SourceHandle; 1],
    port: PortProbe,
    far_field_box: NtffProbeHandle,
    /// Peaks at 1.
    pulse: Vec<f32>,
    /// The slice halfway up the substrate.
    pub substrate_z_mid: usize,
    /// What [`PulsedRun::set_far_field`] was given last.
    evaluated: Mutex<Option<AntennaFarField>>,
}

impl AntennaRun {
    pub fn far_field_box(&self) -> &NtffProbeHandle {
        &self.far_field_box
    }

    /// How long the antenna is driven (s).
    pub fn pulse_duration_s(&self) -> f64 {
        gaussian_pulse_window_s(self.config.f_max_hz, PULSE_DROP_DB, PULSE_DELAY_SIGMAS)
    }

    /// [`AntennaResults::far_field`], without working out the rest of the results.
    pub fn far_field(&self) -> Option<AntennaFarField> {
        self.evaluated().clone()
    }

    fn evaluated(&self) -> MutexGuard<'_, Option<AntennaFarField>> {
        self.evaluated.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The results without the far field.
    fn at_port(&self, steps_completed: usize) -> AntennaResults {
        let complete = steps_completed >= self.total_steps();
        AntennaResults::new(&self.config, self.mesh.clone(), complete, self.port.extract_vi_from_history(), None)
    }

    /// The index of the recorded far-field frequency that is nearest to the resonance.
    fn resonant_far_field(&self, step: usize) -> usize {
        let resonance = self.at_port(step).resonance();
        let target = resonance.map_or_else(|| self.config.estimated_resonance_hz(), |r| r.freq_hz);
        let freqs = self.far_field_box.spec().freqs_hz.iter().enumerate();
        freqs.min_by(|(_, a), (_, b)| (*a - target).abs().total_cmp(&(*b - target).abs())).map_or(0, |(at, _)| at)
    }
}

impl PulsedRun for AntennaRun {
    type Results = AntennaResults;

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        self.pulse.get(step).copied().unwrap_or(0.0)
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.port.handles().to_vec()
    }

    fn total_steps(&self) -> usize {
        (self.config.run_duration_s / self.mesh.dt_s).ceil() as usize
    }

    fn results(&self, steps_completed: usize) -> AntennaResults {
        AntennaResults { far_field: self.far_field(), ..self.at_port(steps_completed) }
    }

    fn far_field_boxes(&self) -> Vec<&NtffProbeHandle> {
        vec![&self.far_field_box]
    }

    /// Both planes and the sphere, at the resonance that the port has measured so far.
    fn eval_far_field(&self, sim: &mut Simulation) -> Result<Vec<FarFieldTicket>, String> {
        if sim.current_step() == 0 {
            return Ok(Vec::new());
        }
        let freq = [self.resonant_far_field(sim.current_step())];
        let (at, freq) = (&self.far_field_box, Some(&freq[..]));
        let tickets = [
            sim.eval_ntff_full_phi_cut(at, 0.0, CUT_HALF_SAMPLES, freq),
            sim.eval_ntff_full_phi_cut(at, FRAC_PI_2, CUT_HALF_SAMPLES, freq),
            sim.eval_ntff_sphere(at, SPHERE_N_THETA, SPHERE_N_PHI, freq),
        ];
        tickets.into_iter().collect::<Result<_, _>>().map_err(|e| e.to_string())
    }

    fn set_far_field(&self, evaluated: Vec<FarFieldResult>) {
        *self.evaluated() = AntennaFarField::new(evaluated);
    }
}

/// The derivative of a Gaussian pulse, which has nothing at 0 Hz.
fn differentiated_pulse(dt: f64, f_max_hz: f64) -> Vec<f32> {
    let steps = gaussian_pulse_steps(dt, f_max_hz, PULSE_DROP_DB, PULSE_DELAY_SIGMAS);
    let base = recommended_gaussian_pulse(dt, f_max_hz, steps, 1.0, PULSE_DROP_DB, PULSE_DELAY_SIGMAS);
    let n = base.len();
    let slope: Vec<f64> = (0..n)
        .map(|i| {
            let (before, after) = (i.saturating_sub(1), (i + 1).min(n - 1));
            f64::from(base[after] - base[before]) / (after - before).max(1) as f64
        })
        .collect();
    let peak = slope.iter().fold(1e-12_f64, |peak, v| peak.max(v.abs()));
    slope.into_iter().map(|v| (v / peak) as f32).collect()
}

/// An antenna with its simulation.
pub struct AntennaSimulation {
    sim: Simulation,
    run: AntennaRun,
}

impl AntennaSimulation {
    /// Draws, meshes and bakes `config`. Also gives the scene and its mesh, for those who show them.
    pub fn from_config(
        stream: GpuStream,
        config: PatchConfig,
    ) -> Result<(Self, ContinuousScene, DiscreteScene, MeshReport), String> {
        gpu_common::profile_scope!("AntennaSimulation::from_config");
        let (scene, discrete, report) = config.mesh()?;
        let simulation = Self::from_meshed(stream, config, &scene, discrete.clone(), &report)?;
        Ok((simulation, scene, discrete, report))
    }

    /// Bakes a scene that is already meshed. It finds the source, the port and the far-field box by the labels that
    /// [`PatchConfig::build`] gives them, so the caller can change the rest of the scene. The band and the estimate of
    /// the resonance stay those of `config`.
    pub fn from_meshed(
        stream: GpuStream,
        config: PatchConfig,
        scene: &ContinuousScene,
        discrete: DiscreteScene,
        report: &MeshReport,
    ) -> Result<Self, String> {
        gpu_common::profile_scope!("AntennaSimulation::from_meshed");
        let source = scene.find_source("port1_norton")?;
        let port = scene.find_line_port("port1")?;
        let far_field_box = scene.find_far_field("huygens_box")?;
        let (_, ground_y) = config.ground_size_m();
        let middle_of_feed = [config.port_x_m(), 0.5 * ground_y, 0.5 * config.substrate_height_m];
        let substrate_z_mid = report.grid.cell_at(middle_of_feed.into())?.z;
        let sim = discrete.bake_simulation(stream).map_err(|e| e.to_string())?;
        let run = AntennaRun {
            sources: [sim.source(source).ok_or("the source was not baked")?],
            port: sim.line_port(port).cloned().ok_or("the port was not baked")?,
            far_field_box: sim.far_field(far_field_box).cloned().ok_or("the far-field box was not baked")?,
            pulse: differentiated_pulse(sim.dt(), config.f_max_hz),
            substrate_z_mid,
            mesh: report.summary(sim.dt()),
            evaluated: Mutex::new(None),
            config,
        };
        Ok(Self { sim, run })
    }

    pub fn into_parts(self) -> (Simulation, AntennaRun) {
        (self.sim, self.run)
    }

    pub fn sim(&self) -> &Simulation {
        &self.sim
    }

    pub fn sim_mut(&mut self) -> &mut Simulation {
        &mut self.sim
    }

    pub fn run(&self) -> &AntennaRun {
        &self.run
    }

    /// Runs the remaining steps, evaluates the far field and returns the results.
    pub async fn run_to_completion(&mut self) -> Result<AntennaResults, String> {
        run_to_completion(&self.run, &mut self.sim).await?;
        Ok(self.run.results(self.sim.current_step()))
    }
}

/// From a config to its results in one call.
pub async fn simulate_antenna(ctx: &GpuContext, config: &PatchConfig) -> Result<AntennaResults, String> {
    let (mut antenna, ..) = AntennaSimulation::from_config(ctx.stream(Some("antenna_3d")), config.clone())?;
    antenna.run_to_completion().await
}
