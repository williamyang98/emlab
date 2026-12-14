//! [`ViaSimulation`]: bakes a [`DiscreteScene`] into a [`Simulation`], drives port 1 with a
//! broadband Gaussian pulse, and extracts [`ViaResults`] either headlessly (`async`) or
//! frame-by-frame for the interactive `egui` page.

use std::f64::consts::PI;

use cgmath::Vector3;
use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, LumpedPortHandle, MeshReport, PortId, ProbeId, ScaledProbe,
    SceneId,
    probes::{ProbeHandle, ProbeTicket},
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuContext, GpuError, GpuStream};
use rf_math::recommended_gaussian_pulse;

use crate::{
    config::{ViaConfig, ViaTopology},
    results::{RawCoaxSamples, RawViaSamples, ViaMeshSummary, ViaResults, compute_results},
};

fn find_port(scene: &ContinuousScene, label: &str) -> Result<PortId, String> {
    scene
        .feature_ids()
        .find_map(|id| match id {
            SceneId::Port(p) if scene.label_of(id) == Some(label) => Some(p),
            _ => None,
        })
        .ok_or_else(|| format!("ContinuousScene is missing port '{label}'"))
}

fn find_probe(scene: &ContinuousScene, label: &str) -> Option<ProbeId> {
    scene.feature_ids().find_map(|id| match id {
        SceneId::Probe(p) if scene.label_of(id) == Some(label) => Some(p),
        _ => None,
    })
}

fn probe_values(probe: &ScaledProbe) -> Vec<f64> {
    probe.history().into_iter().map(|(_, v)| v).collect()
}

/// Baked lumped ports for either single-ended or differential via excitation.
pub enum BakedViaPorts {
    SingleEnded {
        port1: LumpedPortHandle,
        port2: LumpedPortHandle,
    },
    Differential {
        port1_p: LumpedPortHandle,
        port1_n: LumpedPortHandle,
        port2_p: LumpedPortHandle,
        port2_n: LumpedPortHandle,
    },
}

/// Baked two-plane core probes for isolating the via's coaxial/twin-lead section impedance.
pub enum BakedCoaxProbes {
    SingleEnded([[ScaledProbe; 4]; 2], [ScaledProbe; 2]),
    Differential {
        v_diff: [ScaledProbe; 2],
        i_p: [ScaledProbe; 2],
        i_n: [ScaledProbe; 2],
    },
}

/// Detached handles and excitation metadata from a baked [`ViaSimulation`], for callers
/// (such as `ec_fdtd_scenarios::LiveRun`) that own the [`Simulation`] separately.
pub struct ViaProbeSet {
    pub config: ViaConfig,
    pub mesh: ViaMeshSummary,
    pub ports: BakedViaPorts,
    pub sources: Vec<SourceHandle>,
    pub coax_probes: Option<BakedCoaxProbes>,
    pub pulse: Vec<f32>,
    pub pulse_delay_s: f64,
    pub core_z_mid: usize,
}

impl ViaProbeSet {
    pub fn probes(&self) -> Vec<&ProbeHandle> {
        let mut out: Vec<&ProbeHandle> = match &self.ports {
            BakedViaPorts::SingleEnded { port1, port2 } => vec![
                &port1.voltage.handle,
                &port1.current.handle,
                &port2.voltage.handle,
                &port2.current.handle,
            ],
            BakedViaPorts::Differential {
                port1_p,
                port1_n,
                port2_p,
                port2_n,
            } => vec![
                &port1_p.voltage.handle,
                &port1_p.current.handle,
                &port1_n.voltage.handle,
                &port1_n.current.handle,
                &port2_p.voltage.handle,
                &port2_p.current.handle,
                &port2_n.voltage.handle,
                &port2_n.current.handle,
            ],
        };
        if let Some(coax) = &self.coax_probes {
            match coax {
                BakedCoaxProbes::SingleEnded(coax_v, coax_i) => {
                    out.extend(coax_v.iter().flatten().map(|p| &p.handle));
                    out.extend(coax_i.iter().map(|p| &p.handle));
                }
                BakedCoaxProbes::Differential { v_diff, i_p, i_n } => {
                    out.extend(v_diff.iter().map(|p| &p.handle));
                    out.extend(i_p.iter().map(|p| &p.handle));
                    out.extend(i_n.iter().map(|p| &p.handle));
                }
            }
        }
        out
    }

    pub fn source_sample_at(&self, step: usize, source_idx: usize) -> f32 {
        let v_open = f64::from(self.pulse.get(step).copied().unwrap_or(0.0));
        match &self.ports {
            BakedViaPorts::SingleEnded { port1, .. } => port1.source_value(v_open),
            BakedViaPorts::Differential {
                port1_p, port1_n, ..
            } => {
                if source_idx == 0 {
                    port1_p.source_value(v_open)
                } else {
                    port1_n.source_value(-v_open)
                }
            }
        }
    }

    pub fn source_sample(&self, step: usize) -> f32 {
        self.source_sample_at(step, 0)
    }

    pub fn total_steps(&self) -> usize {
        self.pulse.len()
    }

    pub fn results(&self, steps_completed: usize) -> ViaResults {
        let (v1, i1, v2, i2) = match &self.ports {
            BakedViaPorts::SingleEnded { port1, port2 } => {
                let (v1, i1) = port1.extract_vi_from_history();
                let (v2, i2) = port2.extract_vi_from_history();
                (v1, i1, v2, i2)
            }
            BakedViaPorts::Differential {
                port1_p,
                port1_n,
                port2_p,
                port2_n,
            } => {
                let (v1p, i1p) = port1_p.extract_vi_from_history();
                let (v1n, i1n) = port1_n.extract_vi_from_history();
                let (v2p, i2p) = port2_p.extract_vi_from_history();
                let (v2n, i2n) = port2_n.extract_vi_from_history();
                let diff = |a: &[f64], b: &[f64], scale: f64| -> Vec<f64> {
                    a.iter().zip(b).map(|(&x, &y)| scale * (x - y)).collect()
                };
                (
                    diff(&v1p, &v1n, 1.0),
                    diff(&i1p, &i1n, 0.5),
                    diff(&v2p, &v2n, 1.0),
                    diff(&i2p, &i2n, 0.5),
                )
            }
        };
        let coax = self.coax_probes.as_ref().map(|c| match c {
            BakedCoaxProbes::SingleEnded(v, i) => RawCoaxSamples::SingleEnded(
                [
                    v[0].each_ref().map(probe_values),
                    v[1].each_ref().map(probe_values),
                ],
                [probe_values(&i[0]), probe_values(&i[1])],
            ),
            BakedCoaxProbes::Differential { v_diff, i_p, i_n } => RawCoaxSamples::Differential {
                v_diff: [probe_values(&v_diff[0]), probe_values(&v_diff[1])],
                i_p: [probe_values(&i_p[0]), probe_values(&i_p[1])],
                i_n: [probe_values(&i_n[0]), probe_values(&i_n[1])],
            },
        });
        compute_results(
            &self.config,
            self.mesh.clone(),
            &self.pulse,
            self.pulse_delay_s,
            steps_completed,
            RawViaSamples {
                v1,
                i1,
                v2,
                i2,
                coax,
            },
        )
    }
}

/// Live GPU simulation of a [`ViaConfig`], supporting both headless `run_to_completion().await`
/// and non-blocking interactive stepping.
pub struct ViaSimulation {
    sim: Simulation,
    handles: ViaProbeSet,
}

impl ViaSimulation {
    /// Runs the full `ViaConfig -> ContinuousScene -> Mesher -> DiscreteScene -> Simulation`
    /// pipeline, also returning `(ContinuousScene, DiscreteScene, MeshReport)` for callers that
    /// want to inspect the geometry or mesh (e.g. `SceneGeometry` in the UI).
    pub fn from_config(
        stream: GpuStream,
        config: ViaConfig,
    ) -> Result<(Self, ContinuousScene, DiscreteScene, MeshReport), String> {
        let (scene, discrete, report) = config.mesh()?;
        let runner = Self::bake(stream, config, &scene, discrete.clone(), &report)?;
        Ok((runner, scene, discrete, report))
    }

    /// Bakes an already-meshed [`DiscreteScene`] into a [`ViaSimulation`], resolving `"port1"`,
    /// `"port2"`, and any optional `"coax_v*"` / `"coax_i*"` probes by label from `scene`.
    pub fn bake(
        stream: GpuStream,
        config: ViaConfig,
        scene: &ContinuousScene,
        discrete: DiscreteScene,
        report: &MeshReport,
    ) -> Result<Self, String> {
        let sim = discrete
            .bake_simulation(stream)
            .map_err(|e| e.to_string())?;
        let dt = sim.dt();

        let (ports, sources, coax_probes) = match config.topology {
            ViaTopology::SingleEnded => {
                let port1_id = find_port(scene, "port1")?;
                let port2_id = find_port(scene, "port2")?;
                let port1 = sim
                    .port(port1_id)
                    .cloned()
                    .ok_or_else(|| "port1 was not baked".to_owned())?;
                let port2 = sim
                    .port(port2_id)
                    .cloned()
                    .ok_or_else(|| "port2 was not baked".to_owned())?;
                let source = port1
                    .source
                    .ok_or_else(|| "port1 is not driven".to_owned())?;
                let coax = (|| -> Option<BakedCoaxProbes> {
                    let get = |label: &str| sim.probe(find_probe(scene, label)?).cloned();
                    let v1 = [
                        get("coax_v1_0")?,
                        get("coax_v1_1")?,
                        get("coax_v1_2")?,
                        get("coax_v1_3")?,
                    ];
                    let v2 = [
                        get("coax_v2_0")?,
                        get("coax_v2_1")?,
                        get("coax_v2_2")?,
                        get("coax_v2_3")?,
                    ];
                    let i1 = get("coax_i1")?;
                    let i2 = get("coax_i2")?;
                    Some(BakedCoaxProbes::SingleEnded([v1, v2], [i1, i2]))
                })();
                (
                    BakedViaPorts::SingleEnded { port1, port2 },
                    vec![source],
                    coax,
                )
            }
            ViaTopology::Differential { .. } => {
                let p1p_id = find_port(scene, "port1_p")?;
                let p1n_id = find_port(scene, "port1_n")?;
                let p2p_id = find_port(scene, "port2_p")?;
                let p2n_id = find_port(scene, "port2_n")?;
                let port1_p = sim
                    .port(p1p_id)
                    .cloned()
                    .ok_or_else(|| "port1_p was not baked".to_owned())?;
                let port1_n = sim
                    .port(p1n_id)
                    .cloned()
                    .ok_or_else(|| "port1_n was not baked".to_owned())?;
                let port2_p = sim
                    .port(p2p_id)
                    .cloned()
                    .ok_or_else(|| "port2_p was not baked".to_owned())?;
                let port2_n = sim
                    .port(p2n_id)
                    .cloned()
                    .ok_or_else(|| "port2_n was not baked".to_owned())?;
                let src_p = port1_p
                    .source
                    .ok_or_else(|| "port1_p is not driven".to_owned())?;
                let src_n = port1_n
                    .source
                    .ok_or_else(|| "port1_n is not driven".to_owned())?;
                let coax = (|| -> Option<BakedCoaxProbes> {
                    let get = |label: &str| sim.probe(find_probe(scene, label)?).cloned();
                    Some(BakedCoaxProbes::Differential {
                        v_diff: [get("coax_vdiff_1")?, get("coax_vdiff_2")?],
                        i_p: [get("coax_ip_1")?, get("coax_ip_2")?],
                        i_n: [get("coax_in_1")?, get("coax_in_2")?],
                    })
                })();
                (
                    BakedViaPorts::Differential {
                        port1_p,
                        port1_n,
                        port2_p,
                        port2_n,
                    },
                    vec![src_p, src_n],
                    coax,
                )
            }
        };

        let steps = (config.duration_s / dt).ceil().max(1.0) as usize;
        let (attenuation_db, delay_sigmas) = (20.0, 5.0);
        let pulse = recommended_gaussian_pulse(
            dt,
            config.f_max_hz,
            steps,
            1.0,
            attenuation_db,
            delay_sigmas,
        );
        let sigma_t = (2.0 * (attenuation_db / 20.0) * 10f64.ln()).sqrt()
            / (2.0 * PI * config.f_max_hz);

        let (vx, yc) = config.via_centre();
        let [_, l3, l2, _] = config.layers_z();
        let core_z_mid = report
            .grid
            .cell_at(Vector3::new(vx, yc, 0.5 * (l3 + l2)))
            .map(|c| c.z)
            .unwrap_or(report.grid.size.z / 2);

        let mesh = ViaMeshSummary::from_report(report, dt);

        Ok(Self {
            sim,
            handles: ViaProbeSet {
                config,
                mesh,
                ports,
                sources,
                coax_probes,
                pulse,
                pulse_delay_s: delay_sigmas * sigma_t,
                core_z_mid,
            },
        })
    }

    /// Splits the owned [`Simulation`] from its baked handles and excitation metadata.
    pub fn into_parts(self) -> (Simulation, ViaProbeSet) {
        (self.sim, self.handles)
    }

    pub fn config(&self) -> &ViaConfig {
        &self.handles.config
    }

    pub fn sim(&self) -> &Simulation {
        &self.sim
    }

    pub fn sim_mut(&mut self) -> &mut Simulation {
        &mut self.sim
    }

    pub fn mesh_summary(&self) -> &ViaMeshSummary {
        &self.handles.mesh
    }

    pub fn ports(&self) -> &BakedViaPorts {
        &self.handles.ports
    }

    pub fn sources(&self) -> &[SourceHandle] {
        &self.handles.sources
    }

    pub fn pulse(&self) -> &[f32] {
        &self.handles.pulse
    }

    pub fn pulse_delay_s(&self) -> f64 {
        self.handles.pulse_delay_s
    }

    pub fn total_steps(&self) -> usize {
        self.handles.total_steps()
    }

    pub fn core_z_mid(&self) -> usize {
        self.handles.core_z_mid
    }

    /// All GPU probe handles sampled every step (port V/I + optional core probes).
    pub fn probes(&self) -> Vec<&ProbeHandle> {
        self.handles.probes()
    }

    /// Current-source drive value for `step` on source `source_idx`.
    pub fn source_sample_at(&self, step: usize, source_idx: usize) -> f32 {
        self.handles.source_sample_at(step, source_idx)
    }

    /// Advances `steps` time steps, updating port 1's source(s) and sampling all probes.
    pub fn step(&mut self, steps: usize) -> Result<(), String> {
        if steps == 0 {
            return Ok(());
        }
        let probes: Vec<ProbeHandle> = self.probes().into_iter().cloned().collect();
        let probe_refs: Vec<&ProbeHandle> = probes.iter().collect();
        let sources: Vec<SourceHandle> = self.handles.sources.clone();
        let mut updates = Vec::with_capacity(sources.len());
        for _ in 0..steps {
            let cur = self.sim.current_step();
            updates.clear();
            for (idx, &src) in sources.iter().enumerate() {
                updates.push((src, self.handles.source_sample_at(cur, idx)));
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

    /// Backpressure-aware step for interactive playback and WASM: caps steps to the probe ring's
    /// free slots so `mapAsync` can drain without blocking.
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

    /// Flushes partial GPU probe batches without blocking, returning tickets to poll per frame.
    pub fn flush_probes_nonblocking(&mut self) -> Result<Vec<ProbeTicket<f32>>, GpuError> {
        let probes: Vec<ProbeHandle> = self.probes().into_iter().cloned().collect();
        let probe_refs: Vec<&ProbeHandle> = probes.iter().collect();
        let tickets = self.sim.flush_probes(&probe_refs)?;
        self.sim.flush();
        Ok(tickets)
    }

    /// Resets the FDTD fields and probe histories to step 0.
    pub fn reset(&mut self) {
        self.sim.reset_fields();
        let updates: Vec<(SourceHandle, f32)> = self
            .handles
            .sources
            .iter()
            .enumerate()
            .map(|(idx, &src)| (src, self.handles.source_sample_at(0, idx)))
            .collect();
        let _ = self.sim.update_sources(&updates);
        self.sim.flush();
    }

    /// Non-blocking snapshot of [`ViaResults`] from whatever probe batches have drained to CPU.
    pub fn results(&self) -> ViaResults {
        self.handles.results(self.sim.current_step())
    }

    /// Headlessly runs the remaining steps to `total_steps()`, flushes and awaits all probe
    /// readbacks, and returns the completed [`ViaResults`].
    pub async fn run_to_completion(&mut self) -> Result<ViaResults, String> {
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
/// `ViaConfig -> ContinuousScene -> Mesher -> DiscreteScene -> Simulation -> ViaResults`.
pub async fn simulate_via(ctx: &GpuContext, config: &ViaConfig) -> Result<ViaResults, String> {
    let stream = ctx.stream(Some("via_3d"));
    let (mut runner, _, _, _) = ViaSimulation::from_config(stream, config.clone())?;
    runner.run_to_completion().await
}
