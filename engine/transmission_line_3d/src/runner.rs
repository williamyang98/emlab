//! [`TransmissionLineSimulation`]: bakes a [`DiscreteScene`] into a [`Simulation`], resolves
//! launch sources and [`PortProbe`]s by label from [`ContinuousScene`], drives the line with a
//! broadband Gaussian pulse (balanced opposing sources for stripline), and extracts
//! [`TransmissionLineResults`].

use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, LinePortId, MeshReport, SceneId, SourceId,
    probes::{PortProbe, ProbeHandle, ProbeTicket},
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuContext, GpuError, GpuStream, primitives::Axis3D};
use rf_math::{C0_SI, bipolar_gaussian_pulse_timed, gaussian_pulse_steps, recommended_gaussian_pulse};

use crate::{
    config::{CoupledExcitationMode, SignalTopology, StackupKind, TransmissionLineConfig},
    results::{LineMeshSummary, TransmissionLineResults, extract_coupled, extract_single_ended},
};

fn find_source(scene: &ContinuousScene, label: &str) -> Result<SourceId, String> {
    scene
        .feature_ids()
        .find_map(|id| match id {
            SceneId::Source(s) if scene.label_of(id) == Some(label) => Some(s),
            _ => None,
        })
        .ok_or_else(|| format!("ContinuousScene is missing source '{label}'"))
}

fn find_line_port(scene: &ContinuousScene, label: &str) -> Result<LinePortId, String> {
    scene
        .feature_ids()
        .find_map(|id| match id {
            SceneId::LinePort(p) if scene.label_of(id) == Some(label) => Some(p),
            _ => None,
        })
        .ok_or_else(|| format!("ContinuousScene is missing line port '{label}'"))
}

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
}

/// Detached handles and excitation metadata from a baked [`TransmissionLineSimulation`], for
/// callers (such as `ec_fdtd_scenarios::LiveRun`) that own the [`Simulation`] separately.
pub struct TransmissionLineProbeSet {
    pub config: TransmissionLineConfig,
    pub mesh: LineMeshSummary,
    pub sources: Vec<SourceHandle>,
    /// Per-source signed scale factor applied to the base pulse `pulse[step]`.
    pub source_weights: Vec<f32>,
    pub ports: BakedLinePorts,
    pub pulse: Vec<f32>,
    pub total_steps: usize,
    pub trace_z: usize,
}

impl TransmissionLineProbeSet {
    pub fn probes(&self) -> Vec<&ProbeHandle> {
        match &self.ports {
            BakedLinePorts::SingleEnded { port1, port2 } => {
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

    pub fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        let base = self.pulse.get(step).copied().unwrap_or(0.0);
        let w = self.source_weights.get(source_idx).copied().unwrap_or(0.0);
        base * w
    }

    pub fn results(&self, steps_completed: usize) -> TransmissionLineResults {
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
                let (v1_a, i1_a) = port1_a.extract_vi_from_history();
                let (v1_b, i1_b) = port1_b.extract_vi_from_history();
                let (v2_a, i2_a) = port2_a.extract_vi_from_history();
                let (v2_b, i2_b) = port2_b.extract_vi_from_history();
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

/// Live GPU simulation of a [`TransmissionLineConfig`].
pub struct TransmissionLineSimulation {
    sim: Simulation,
    handles: TransmissionLineProbeSet,
}

impl TransmissionLineSimulation {
    /// Runs `TransmissionLineConfig -> ContinuousScene -> Mesher -> DiscreteScene -> Simulation`.
    pub fn from_config(
        stream: GpuStream,
        config: TransmissionLineConfig,
    ) -> Result<(Self, ContinuousScene, DiscreteScene, MeshReport), String> {
        let (scene, discrete, report) = config.mesh()?;
        let runner = Self::bake(stream, config, &scene, discrete.clone(), &report)?;
        Ok((runner, scene, discrete, report))
    }

    /// Bakes an already-meshed [`DiscreteScene`] into a [`TransmissionLineSimulation`], resolving
    /// launch sources and `LinePort`s by label from `scene`.
    pub fn bake(
        stream: GpuStream,
        config: TransmissionLineConfig,
        scene: &ContinuousScene,
        discrete: DiscreteScene,
        report: &MeshReport,
    ) -> Result<Self, String> {
        // Resolve feature IDs before baking
        let is_stripline = config.is_stripline();
        let (bot_w, top_w) = match config.stackup {
            StackupKind::Microstrip { .. } => (1.0f32, 0.0f32),
            StackupKind::Stripline {
                height_below_m,
                height_above_m,
                ..
            } => {
                // Zero net voltage between bottom and top ground planes -> pure stripline TEM mode
                let sum = height_below_m + height_above_m;
                (
                    (height_above_m / sum) as f32,
                    -(height_below_m / sum) as f32,
                )
            }
        };

        let mut source_specs: Vec<(SourceId, f32)> = Vec::new();
        let mut push_trace_launch = |prefix: &str, mode_scale: f32| -> Result<(), String> {
            let bot = find_source(scene, &format!("{prefix}_bottom"))?;
            source_specs.push((bot, mode_scale * bot_w));
            if is_stripline {
                let top = find_source(scene, &format!("{prefix}_top"))?;
                source_specs.push((top, mode_scale * top_w));
            }
            Ok(())
        };

        match config.topology {
            SignalTopology::SingleEnded { .. } => {
                push_trace_launch("launch", 1.0)?;
            }
            SignalTopology::DifferentialPair { excitation, .. } => {
                let (sa, sb) = match excitation {
                    CoupledExcitationMode::SingleEndedModal => (1.0, 0.0),
                    CoupledExcitationMode::OddDifferential => (1.0, -1.0),
                    CoupledExcitationMode::EvenCommon => (1.0, 1.0),
                };
                push_trace_launch("launch_a", sa)?;
                push_trace_launch("launch_b", sb)?;
            }
        }

        let port_ids = match config.topology {
            SignalTopology::SingleEnded { .. } => {
                vec![
                    find_line_port(scene, "port1")?,
                    find_line_port(scene, "port2")?,
                ]
            }
            SignalTopology::DifferentialPair { .. } => {
                vec![
                    find_line_port(scene, "port1_a")?,
                    find_line_port(scene, "port1_b")?,
                    find_line_port(scene, "port2_a")?,
                    find_line_port(scene, "port2_b")?,
                ]
            }
        };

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

        let ports = match config.topology {
            SignalTopology::SingleEnded { .. } => BakedLinePorts::SingleEnded {
                port1: sim
                    .line_port(port_ids[0])
                    .cloned()
                    .ok_or("port1 was not baked")?,
                port2: sim
                    .line_port(port_ids[1])
                    .cloned()
                    .ok_or("port2 was not baked")?,
            },
            SignalTopology::DifferentialPair { .. } => BakedLinePorts::Coupled {
                port1_a: sim
                    .line_port(port_ids[0])
                    .cloned()
                    .ok_or("port1_a was not baked")?,
                port1_b: sim
                    .line_port(port_ids[1])
                    .cloned()
                    .ok_or("port1_b was not baked")?,
                port2_a: sim
                    .line_port(port_ids[2])
                    .cloned()
                    .ok_or("port2_a was not baked")?,
                port2_b: sim
                    .line_port(port_ids[3])
                    .cloned()
                    .ok_or("port2_b was not baked")?,
            },
        };

        // Compute pulse and total steps matching microstrip_z0 / coupled_microstrip physics
        let eps_eff_est = config
            .analytics()
            .and_then(Result::ok)
            .map(|a| a.eps_eff_max())
            .unwrap_or_else(|| f64::from(config.max_epsilon_r()));
        let v_phase = C0_SI / eps_eff_est.max(1.0).sqrt();
        let one_way_steps = (config.line_length_m() / (v_phase * dt)).ceil() as usize;

        let (pulse, total_steps) = match config.topology {
            SignalTopology::SingleEnded { .. } => {
                if config.uses_pec_sheets() && !config.is_stripline() {
                    let mut p = bipolar_gaussian_pulse_timed(dt, config.f_max_hz);
                    let total = (p.len() + (3.5 * one_way_steps as f64).ceil() as usize).max(300);
                    p.resize(total, 0.0);
                    (p, total)
                } else {
                    let pulse_len = gaussian_pulse_steps(dt, config.f_max_hz, 20.0, 4.5);
                    let total = (pulse_len + (3.0 * one_way_steps as f64).ceil() as usize).max(300);
                    let p = recommended_gaussian_pulse(dt, config.f_max_hz, total, 1.0, 20.0, 4.5);
                    (p, total)
                }
            }
            SignalTopology::DifferentialPair { .. } => {
                let pulse_len = gaussian_pulse_steps(dt, config.f_max_hz, 20.0, 4.5);
                let refl_steps =
                    (2.0 * config.max_reflections * one_way_steps as f64).ceil() as usize;
                let total = (pulse_len + refl_steps).max(400);
                let p = recommended_gaussian_pulse(dt, config.f_max_hz, total, 1.0, 20.0, 4.5);
                (p, total)
            }
        };

        let (_, _, z_sig_lo, _, _, _) = config.stack_z_levels();
        let trace_z = report.grid.nearest_line(Axis3D::Z, z_sig_lo).0;
        let mesh = LineMeshSummary::from_report(report, dt);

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
            },
        })
    }

    pub fn into_parts(self) -> (Simulation, TransmissionLineProbeSet) {
        (self.sim, self.handles)
    }

    pub fn config(&self) -> &TransmissionLineConfig {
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

    pub fn step(&mut self, steps: usize) -> Result<(), String> {
        if steps == 0 {
            return Ok(());
        }
        let probes: Vec<ProbeHandle> = self.probes().into_iter().cloned().collect();
        let probe_refs: Vec<&ProbeHandle> = probes.iter().collect();
        let mut updates = Vec::with_capacity(self.handles.sources.len());
        for _ in 0..steps {
            let cur = self.sim.current_step();
            updates.clear();
            for (idx, &h) in self.handles.sources.iter().enumerate() {
                updates.push((h, self.handles.source_sample(cur, idx)));
            }
            self.sim
                .update_sources(&updates)
                .map_err(|e| e.to_string())?;
            self.sim.step();
            self.sim
                .sample_probes(&probe_refs)
                .map_err(|e| e.to_string())?;
        }
        self.sim.flush();
        Ok(())
    }

    pub fn step_nonblocking(&mut self, max_steps: usize) -> Result<usize, String> {
        if max_steps == 0 {
            return Ok(0);
        }
        let probes: Vec<ProbeHandle> = self.probes().into_iter().cloned().collect();
        let probe_refs: Vec<&ProbeHandle> = probes.iter().collect();
        let safe = self.sim.max_probe_samples_before_ring_full(&probe_refs);
        let actual = max_steps.min(safe);
        if actual == 0 {
            self.sim.flush();
            return Ok(0);
        }
        self.step(actual)?;
        Ok(actual)
    }

    pub fn flush_probes_nonblocking(&mut self) -> Result<Vec<ProbeTicket<f32>>, GpuError> {
        let probes: Vec<ProbeHandle> = self.probes().into_iter().cloned().collect();
        let probe_refs: Vec<&ProbeHandle> = probes.iter().collect();
        let tickets = self.sim.flush_probes(&probe_refs)?;
        self.sim.flush();
        Ok(tickets)
    }

    pub fn reset(&mut self) {
        self.sim.reset_fields();
        let updates: Vec<(SourceHandle, f32)> = self
            .handles
            .sources
            .iter()
            .enumerate()
            .map(|(i, &h)| (h, self.handles.source_sample(0, i)))
            .collect();
        let _ = self.sim.update_sources(&updates);
        self.sim.flush();
    }

    pub fn results(&self) -> TransmissionLineResults {
        self.handles.results(self.sim.current_step())
    }

    pub async fn run_to_completion(&mut self) -> Result<TransmissionLineResults, String> {
        let remaining = self.total_steps().saturating_sub(self.sim.current_step());
        if remaining > 0 {
            self.step(remaining)?;
        }
        let probes: Vec<ProbeHandle> = self.probes().into_iter().cloned().collect();
        let probe_refs: Vec<&ProbeHandle> = probes.iter().collect();
        let _ = self
            .sim
            .flush_probes(&probe_refs)
            .map_err(|e| e.to_string())?;
        self.sim.flush();
        for p in &probes {
            let _ = p.read_history().await;
        }
        Ok(self.results())
    }
}

/// One-shot headless entry point for tests and scripts:
/// `TransmissionLineConfig -> ContinuousScene -> Mesher -> DiscreteScene -> Simulation -> TransmissionLineResults`.
pub async fn simulate_transmission_line(
    ctx: &GpuContext,
    config: &TransmissionLineConfig,
) -> Result<TransmissionLineResults, String> {
    let stream = ctx.stream(Some("transmission_line_3d"));
    let (mut runner, _, _, _) = TransmissionLineSimulation::from_config(stream, config.clone())?;
    runner.run_to_completion().await
}
