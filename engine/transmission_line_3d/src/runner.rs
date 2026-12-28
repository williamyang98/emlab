//! [`TransmissionLineSimulation`]: bakes a [`DiscreteScene`] into a [`Simulation`], resolves
//! launch sources and [`PortProbe`]s by label from [`ContinuousScene`], drives the line with a
//! broadband Gaussian pulse (balanced opposing sources for stripline), and extracts
//! [`TransmissionLineResults`]. A line with loss is also simulated without it, and one with loss in both its copper and
//! its dielectrics a third time, with perfect copper.

use ec_fdtd_3d::{
    Alongside,
    ContinuousScene, DiscreteScene, MeshReport, MeshSummary, SourceId,
    probes::{PortProbe, ProbeHandle},
    pulsed_run::{PulsedRun, run_to_completion},
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuContext, GpuStream, primitives::Axis3D};
use rf_math::{C0_SI, bipolar_gaussian_pulse_timed, gaussian_pulse_steps, recommended_gaussian_pulse};

use crate::{
    Line3d,
    results::{TransmissionLineResults, extract_coupled, extract_single_ended},
};

/// Port handles resolved on the baked simulation.
pub enum BakedLinePorts {
    SingleEnded {
        port1: PortProbe,
        port2: PortProbe,
    },
    Coupled {
        port1_a: PortProbe,
        port1_b: PortProbe,
        port2_a: PortProbe,
        port2_b: PortProbe,
    },
    /// Broadside traces without ground, measured from the lower to the upper one.
    Ungrounded {
        port1: PortProbe,
        port2: PortProbe,
    },
}

/// Detached handles and excitation metadata from a baked [`TransmissionLineSimulation`], for
/// callers (such as `ec_fdtd_scenarios::LiveRun`) that own the [`Simulation`] separately.
pub struct TransmissionLineProbeSet {
    pub config: Line3d,
    pub mesh: MeshSummary,
    pub sources: Vec<SourceHandle>,
    /// Per-source signed scale factor applied to the base pulse `pulse[step]`.
    pub source_weights: Vec<f32>,
    pub ports: BakedLinePorts,
    pub pulse: Vec<f32>,
    pub total_steps: usize,
    pub trace_z: usize,
    has_copper_loss: bool,
    /// The same line without the loss of its copper, or without any if its copper is perfect. `None` if it has no loss.
    with_less_loss: Option<Box<Alongside<Self>>>,
}

impl PulsedRun for TransmissionLineProbeSet {
    type Results = TransmissionLineResults;

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        match &self.ports {
            BakedLinePorts::SingleEnded { port1, port2 } | BakedLinePorts::Ungrounded { port1, port2 } => {
                vec![
                    &port1.v_probe,
                    &port1.i_probe,
                    &port2.v_probe,
                    &port2.i_probe,
                ]
            }
            BakedLinePorts::Coupled {
                port1_a,
                port1_b,
                port2_a,
                port2_b,
            } => vec![
                &port1_a.v_probe,
                &port1_a.i_probe,
                &port1_b.v_probe,
                &port1_b.i_probe,
                &port2_a.v_probe,
                &port2_a.i_probe,
                &port2_b.v_probe,
                &port2_b.i_probe,
            ],
        }
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        let base = self.pulse.get(step).copied().unwrap_or(0.0);
        let w = self.source_weights.get(source_idx).copied().unwrap_or(0.0);
        base * w
    }

    fn total_steps(&self) -> usize {
        self.total_steps
    }

    fn alongside(&self) -> Option<&Alongside<Self>> {
        self.with_less_loss.as_deref()
    }

    fn results(&self, steps_completed: usize) -> TransmissionLineResults {
        gpu_common::profile_scope!("TransmissionLineProbeSet::results");
        let results = self.of_this_simulation(steps_completed);
        let samples = |run: &Self| run.probes().iter().map(|probe| probe.history().len()).min();
        let mut others = Vec::new();
        let mut next = self.alongside();
        while let Some(other) = next {
            // It is behind if the caller took the steps, and not this run
            if samples(other.run()) < samples(self) {
                return results;
            }
            others.push(other.run().of_this_simulation(steps_completed));
            next = other.run().alongside();
        }
        let mut others = others.into_iter();
        let without_copper = if self.has_copper_loss { others.next() } else { None };
        results.compared_with(without_copper, others.next(), &self.config)
    }
}

impl TransmissionLineProbeSet {
    /// The results without those of [`PulsedRun::alongside`].
    fn of_this_simulation(&self, steps_completed: usize) -> TransmissionLineResults {
        match &self.ports {
            BakedLinePorts::SingleEnded { port1, port2 } => {
                let (v1, i1) = port1.extract_vi_from_history();
                let (v2, i2) = port2.extract_vi_from_history();
                extract_single_ended(
                    &self.config,
                    self.mesh.clone(),
                    steps_completed,
                    self.total_steps,
                    v1,
                    i1,
                    v2,
                    i2,
                )
            }
            BakedLinePorts::Coupled {
                port1_a,
                port1_b,
                port2_a,
                port2_b,
            } => {
                let (mut v1_a, i1_a) = port1_a.extract_vi_from_history();
                let (v1_b, i1_b) = port1_b.extract_vi_from_history();
                let (mut v2_a, i2_a) = port2_a.extract_vi_from_history();
                let (v2_b, i2_b) = port2_b.extract_vi_from_history();
                if self.config.is_upper_measured_from_lower() {
                    for (a, b) in [(&mut v1_a, &v1_b), (&mut v2_a, &v2_b)] {
                        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                    }
                }
                extract_coupled(
                    &self.config,
                    self.mesh.clone(),
                    steps_completed,
                    self.total_steps,
                    v1_a,
                    i1_a,
                    v1_b,
                    i1_b,
                    v2_a,
                    i2_a,
                    v2_b,
                    i2_b,
                )
            }
            BakedLinePorts::Ungrounded { port1, port2 } => {
                // What flows into one trace comes back through the other
                let halves = |port: &PortProbe| {
                    let (v, i) = port.extract_vi_from_history();
                    let scaled = |x: &[f64], by: f64| x.iter().map(|x| by * x).collect::<Vec<f64>>();
                    [scaled(&v, 0.5), i.clone(), scaled(&v, -0.5), scaled(&i, -1.0)]
                };
                let ([v1_a, i1_a, v1_b, i1_b], [v2_a, i2_a, v2_b, i2_b]) = (halves(port1), halves(port2));
                extract_coupled(
                    &self.config,
                    self.mesh.clone(),
                    steps_completed,
                    self.total_steps,
                    v1_a,
                    i1_a,
                    v1_b,
                    i1_b,
                    v2_a,
                    i2_a,
                    v2_b,
                    i2_b,
                )
            }
        }
    }
}

/// Live GPU simulation of a [`Line3d`].
pub struct TransmissionLineSimulation {
    sim: Simulation,
    handles: TransmissionLineProbeSet,
}

impl TransmissionLineSimulation {
    /// Runs `Line3d -> ContinuousScene -> Mesher -> DiscreteScene -> Simulation`.
    pub fn from_config(
        stream: GpuStream,
        config: Line3d,
    ) -> Result<(Self, ContinuousScene, DiscreteScene, MeshReport), String> {
        gpu_common::profile_scope!("TransmissionLineSimulation::from_config");
        let (scene, discrete, report) = config.mesh()?;
        let runner = Self::from_meshed(stream, config, &scene, discrete.clone(), &report)?;
        Ok((runner, scene, discrete, report))
    }

    /// Bakes an already-meshed [`DiscreteScene`] into a [`TransmissionLineSimulation`], resolving
    /// launch sources and `LinePort`s by label from `scene`.
    pub fn from_meshed(
        stream: GpuStream,
        config: Line3d,
        scene: &ContinuousScene,
        discrete: DiscreteScene,
        report: &MeshReport,
    ) -> Result<Self, String> {
        gpu_common::profile_scope!("TransmissionLineSimulation::from_meshed");
        let mut scenes = vec![discrete];
        if scenes[0].copper_surface.is_some() {
            scenes.push(DiscreteScene { copper_surface: None, ..scenes[0].clone() });
        }
        if scenes[0].has_loss() {
            let mut without_loss = scenes[scenes.len() - 1].clone();
            without_loss.loss_tangent.fill(0.0);
            scenes.push(without_loss);
        }
        let mut with_less_loss = None;
        while let Some(discrete) = scenes.pop() {
            let mut line = Self::bake(stream.clone(), config.clone(), scene, discrete, report)?;
            line.handles.with_less_loss = with_less_loss;
            if scenes.is_empty() {
                return Ok(line);
            }
            with_less_loss = Some(Box::new(Alongside::new(line.sim, line.handles)));
        }
        unreachable!("the scene itself is the last one")
    }

    fn bake(
        stream: GpuStream,
        config: Line3d,
        scene: &ContinuousScene,
        discrete: DiscreteScene,
        report: &MeshReport,
    ) -> Result<Self, String> {
        // Resolve feature IDs before baking
        let launches = config.launches()?.into_iter();
        let source_specs = launches
            .map(|launch| Ok((scene.find_source(&launch.label)?, launch.weight)))
            .collect::<Result<Vec<(SourceId, f32)>, String>>()?;
        let names: &[&str] = match (config.is_coupled(), config.has_ground()) {
            (false, _) => &["port1", "port2"],
            (true, true) => &["port1_a", "port1_b", "port2_a", "port2_b"],
            (true, false) => &["port1_a", "port2_a"],
        };
        let port_ids = names.iter().map(|name| scene.find_line_port(name)).collect::<Result<Vec<_>, _>>()?;

        let has_copper_loss = discrete.copper_surface.is_some();
        let sim = discrete
            .bake_simulation(stream)
            .map_err(|e| e.to_string())?;
        let dt = sim.dt();

        let mut sources = Vec::with_capacity(source_specs.len());
        let mut source_weights = Vec::with_capacity(source_specs.len());
        for (id, w) in source_specs {
            let h = sim
                .source(id)
                .ok_or_else(|| "a launch source was not baked".to_owned())?;
            sources.push(h);
            source_weights.push(w);
        }

        let port = |i: usize| {
            sim.line_port(port_ids[i]).cloned().ok_or_else(|| format!("{} was not baked", names[i]))
        };
        let ports = match (config.is_coupled(), config.has_ground()) {
            (false, _) => BakedLinePorts::SingleEnded { port1: port(0)?, port2: port(1)? },
            (true, true) => BakedLinePorts::Coupled {
                port1_a: port(0)?,
                port1_b: port(1)?,
                port2_a: port(2)?,
                port2_b: port(3)?,
            },
            (true, false) => BakedLinePorts::Ungrounded { port1: port(0)?, port2: port(1)? },
        };

        // Compute pulse and total steps matching microstrip_z0 / coupled_microstrip physics
        let eps_eff_est = config
            .analytics()
            .and_then(Result::ok)
            .map(|a| a.eps_eff_max())
            .unwrap_or_else(|| f64::from(config.stackup.max_epsilon_r()));
        let v_phase = C0_SI / eps_eff_est.max(1.0).sqrt();
        let one_way_steps = (config.line_length_m() / (v_phase * dt)).ceil() as usize;

        let f_max_hz = config.run_settings().f_max_hz;
        let (pulse, total_steps) = match config.is_coupled() {
            false => {
                if config.uses_pec_sheets() && !config.is_stripline() {
                    let mut p = bipolar_gaussian_pulse_timed(dt, f_max_hz);
                    let total = (p.len() + (3.5 * one_way_steps as f64).ceil() as usize).max(300);
                    p.resize(total, 0.0);
                    (p, total)
                } else {
                    let pulse_len = gaussian_pulse_steps(dt, f_max_hz, 20.0, 4.5);
                    let total = (pulse_len + (3.0 * one_way_steps as f64).ceil() as usize).max(300);
                    let p = recommended_gaussian_pulse(dt, f_max_hz, total, 1.0, 20.0, 4.5);
                    (p, total)
                }
            }
            true => {
                let pulse_len = gaussian_pulse_steps(dt, f_max_hz, 20.0, 4.5);
                let refl_steps =
                    (2.0 * config.settings_3d.max_reflections * one_way_steps as f64).ceil() as usize;
                let total = (pulse_len + refl_steps).max(400);
                let p = recommended_gaussian_pulse(dt, f_max_hz, total, 1.0, 20.0, 4.5);
                (p, total)
            }
        };

        let z_sig_lo = config.levels()?.signal.0;
        let trace_z = report.grid.nearest_line(Axis3D::Z, z_sig_lo).0;
        let mesh = report.summary(dt);

        Ok(Self {
            sim,
            handles: TransmissionLineProbeSet {
                config,
                mesh,
                sources,
                source_weights,
                ports,
                pulse,
                total_steps,
                trace_z,
                has_copper_loss,
                with_less_loss: None,
            },
        })
    }

    pub fn into_parts(self) -> (Simulation, TransmissionLineProbeSet) {
        (self.sim, self.handles)
    }

    pub fn config(&self) -> &Line3d {
        &self.handles.config
    }

    pub fn sim(&self) -> &Simulation {
        &self.sim
    }

    pub fn sim_mut(&mut self) -> &mut Simulation {
        &mut self.sim
    }

    pub fn handles(&self) -> &TransmissionLineProbeSet {
        &self.handles
    }

    pub fn total_steps(&self) -> usize {
        self.handles.total_steps
    }

    pub fn probes(&self) -> Vec<&ProbeHandle> {
        self.handles.probes()
    }

    /// [`PulsedRun::step`].
    pub fn step(&mut self, steps: usize) -> Result<(), String> {
        self.handles.step(&mut self.sim, steps)
    }

    /// [`PulsedRun::reset`].
    pub fn reset(&mut self) {
        self.handles.reset(&mut self.sim);
    }

    /// The results so far, from the probe samples that have been read back.
    pub fn results(&self) -> TransmissionLineResults {
        self.handles.results(self.sim.current_step())
    }

    /// Runs the remaining steps, waits for every sample and returns the results.
    pub async fn run_to_completion(&mut self) -> Result<TransmissionLineResults, String> {
        run_to_completion(&self.handles, &mut self.sim).await?;
        Ok(self.results())
    }
}

/// One-shot headless entry point for tests and scripts:
/// `Line3d -> ContinuousScene -> Mesher -> DiscreteScene -> Simulation -> TransmissionLineResults`.
pub async fn simulate_transmission_line(
    ctx: &GpuContext,
    config: &Line3d,
) -> Result<TransmissionLineResults, String> {
    let stream = ctx.stream(Some("transmission_line_3d"));
    let (mut runner, _, _, _) = TransmissionLineSimulation::from_config(stream, config.clone())?;
    runner.run_to_completion().await
}
