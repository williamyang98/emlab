//! [`AntennaSimulation`]: an antenna that is driven with a short pulse until it has died down. The voltage and the
//! current at its port give S11, and a box around it records the far field.

use std::{
    f64::consts::FRAC_PI_2,
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicUsize, Ordering},
    },
};

use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, FarFieldResult, FarFieldTicket, MeshReport, MeshSummary, NtffProbeHandle,
    LumpedPortHandle, PortProbe, ProbeHandle, PulsedRun, Simulation, SourceHandle, pulsed_run::run_to_completion,
};
use gpu_common::{GpuContext, GpuStream};
use rf_math::{gaussian_pulse_steps, gaussian_pulse_window_s, recommended_gaussian_pulse};

use crate::{
    AntennaDesign, AntennaRunSettings, FAR_FIELD_LABEL, PORT_LABEL, SOURCE_LABEL,
    results::{AntennaFarField, AntennaPower, AntennaResults, CUT_HALF_SAMPLES, SPHERE_N_PHI, SPHERE_N_THETA},
};

/// How far the pulse, before it is differentiated, has dropped at the highest frequency (dB).
const PULSE_DROP_DB: f64 = 15.0;
/// How many of its standard deviations it starts before its peak.
const PULSE_DELAY_SIGMAS: f64 = 5.0;

/// Where the voltage and the current into the antenna are measured.
enum Port {
    /// At the source.
    Lumped,
    /// A plane on the line that leads from the source to the antenna.
    OnLine(PortProbe),
}

/// What drives and measures an antenna, without its [`Simulation`].
pub struct AntennaRun {
    pub settings: AntennaRunSettings,
    pub mesh: MeshSummary,
    sources: [SourceHandle; 1],
    /// With a resistor, between two conductors. All power comes from there.
    source_port: LumpedPortHandle,
    port: Port,
    far_field_box: NtffProbeHandle,
    /// What the source is given at each step.
    pulse: Vec<f32>,
    /// The layer of cells at the middle of the source, which on a board is halfway up.
    pub source_z: usize,
    /// What [`PulsedRun::set_far_field`] was given last.
    evaluated: Mutex<Option<AntennaFarField>>,
    /// The step of the last [`PulsedRun::eval_far_field`].
    evaluated_step: AtomicUsize,
}

impl AntennaRun {
    pub fn far_field_box(&self) -> &NtffProbeHandle {
        &self.far_field_box
    }

    /// How long the antenna is driven (s).
    pub fn pulse_duration_s(&self) -> f64 {
        gaussian_pulse_window_s(self.settings.f_max_hz, PULSE_DROP_DB, PULSE_DELAY_SIGMAS)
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
        let voltage_and_current = match &self.port {
            Port::Lumped => self.source_port.extract_vi_from_history(),
            Port::OnLine(port) => port.extract_vi_from_history(),
        };
        AntennaResults::new(&self.settings, self.source_port.impedance_ohms, self.mesh.clone(), complete, voltage_and_current, None)
    }

    /// What goes in at `freq_hz` up to the step that the far field is of.
    fn power(&self, freq_hz: f64, radiated: f64) -> AntennaPower {
        let (voltage, current) = self.source_port.extract_vi_from_history();
        let steps = voltage.len().min(self.evaluated_step.load(Ordering::Relaxed));
        let samples = (&voltage[..steps], &current[..steps]);
        AntennaPower::new(freq_hz, self.source_port.impedance_ohms, self.mesh.dt_s, samples, radiated)
    }

    /// The index of the recorded far-field frequency that is nearest to the resonance.
    fn resonant_far_field(&self, step: usize) -> usize {
        let resonance = self.at_port(step).resonance();
        let target = resonance.map_or(self.settings.expected_resonance_hz, |r| r.freq_hz);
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
        let mut probes = vec![&self.source_port.voltage.handle, &self.source_port.current.handle];
        if let Port::OnLine(port) = &self.port {
            probes.extend(port.handles());
        }
        probes
    }

    fn total_steps(&self) -> usize {
        (self.settings.run_duration_s / self.mesh.dt_s).ceil() as usize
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
        self.evaluated_step.store(sim.current_step(), Ordering::Relaxed);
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
        let far_field = AntennaFarField::new(evaluated, |freq_hz, radiated| self.power(freq_hz, radiated));
        *self.evaluated() = far_field;
    }
}

/// The derivative of a Gaussian pulse, which has nothing at 0 Hz. It peaks at 1.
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
    /// Draws, meshes and bakes `design`. Also gives the scene and its mesh, for those who show them.
    pub fn from_config(
        stream: GpuStream,
        design: &impl AntennaDesign,
    ) -> Result<(Self, ContinuousScene, DiscreteScene, MeshReport), String> {
        gpu_common::profile_scope!("AntennaSimulation::from_config");
        let (scene, discrete, report) = design.mesh()?;
        let simulation = Self::from_meshed(stream, design.run_settings(), &scene, discrete.clone(), &report)?;
        Ok((simulation, scene, discrete, report))
    }

    /// Bakes a scene that is already meshed: that of a design, one that was changed since, or any other. It finds the
    /// source, the port and the far-field box by the labels in [`AntennaDesign::build`].
    pub fn from_meshed(
        stream: GpuStream,
        settings: AntennaRunSettings,
        scene: &ContinuousScene,
        discrete: DiscreteScene,
        report: &MeshReport,
    ) -> Result<Self, String> {
        gpu_common::profile_scope!("AntennaSimulation::from_meshed");
        settings.validate()?;
        let far_field_box = scene.find_far_field(FAR_FIELD_LABEL)?;
        let (source_port, line_port) = match scene.find_port(PORT_LABEL) {
            Ok(port) => (port, None),
            Err(_) => {
                let port = scene.find_line_port(PORT_LABEL)?;
                (scene.find_port(SOURCE_LABEL)?, Some(port))
            }
        };
        let source_z = report.grid.cell_at(scene.bounds_of(source_port).ok_or("the source has no place")?.center())?.z;
        let sim = discrete.bake_simulation(stream).map_err(|e| e.to_string())?;
        let port = match line_port {
            None => Port::Lumped,
            Some(port) => Port::OnLine(sim.line_port(port).cloned().ok_or("the port was not baked")?),
        };
        let source_port = sim.port(source_port).cloned().ok_or("the source was not baked")?;
        let peak = source_port.source_value(1.0);
        let run = AntennaRun {
            sources: [source_port.source.ok_or("the port has no source")?],
            source_port,
            port,
            far_field_box: sim.far_field(far_field_box).cloned().ok_or("the far-field box was not baked")?,
            pulse: differentiated_pulse(sim.dt(), settings.f_max_hz).into_iter().map(|v| peak * v).collect(),
            source_z,
            mesh: report.summary(sim.dt()),
            evaluated: Mutex::new(None),
            evaluated_step: AtomicUsize::new(0),
            settings,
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

/// From a design to its results in one call.
pub async fn simulate_antenna(ctx: &GpuContext, design: &impl AntennaDesign) -> Result<AntennaResults, String> {
    let (mut antenna, ..) = AntennaSimulation::from_config(ctx.stream(Some("antenna_3d")), design)?;
    antenna.run_to_completion().await
}
