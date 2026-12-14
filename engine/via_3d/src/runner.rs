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
    config::ViaConfig,
    results::{RawViaSamples, ViaMeshSummary, ViaResults, compute_results},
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

/// Detached handles and excitation metadata from a baked [`ViaSimulation`], for callers
/// (such as `ec_fdtd_scenarios::LiveRun`) that own the [`Simulation`] separately.
pub struct ViaProbeSet {
    pub config: ViaConfig,
    pub mesh: ViaMeshSummary,
    pub port1: LumpedPortHandle,
    pub port2: LumpedPortHandle,
    pub sources: [SourceHandle; 1],
    pub coax_probes: Option<([[ScaledProbe; 4]; 2], [ScaledProbe; 2])>,
    pub pulse: Vec<f32>,
    pub pulse_delay_s: f64,
    pub core_z_mid: usize,
}

impl ViaProbeSet {
    pub fn probes(&self) -> Vec<&ProbeHandle> {
        let mut out: Vec<&ProbeHandle> = vec![
            &self.port1.voltage.handle,
            &self.port1.current.handle,
            &self.port2.voltage.handle,
            &self.port2.current.handle,
        ];
        if let Some((coax_v, coax_i)) = &self.coax_probes {
            out.extend(coax_v.iter().flatten().map(|p| &p.handle));
            out.extend(coax_i.iter().map(|p| &p.handle));
        }
        out
    }

    pub fn source_sample(&self, step: usize) -> f32 {
        let v_open = self.pulse.get(step).copied().unwrap_or(0.0);
        self.port1.source_value(f64::from(v_open))
    }

    pub fn total_steps(&self) -> usize {
        self.pulse.len()
    }

    pub fn results(&self, steps_completed: usize) -> ViaResults {
        let (v1, i1) = self.port1.extract_vi_from_history();
        let (v2, i2) = self.port2.extract_vi_from_history();
        let coax = self.coax_probes.as_ref().map(|(v, i)| {
            let v_hist = [
                v[0].each_ref().map(probe_values),
                v[1].each_ref().map(probe_values),
            ];
            let i_hist = [probe_values(&i[0]), probe_values(&i[1])];
            (v_hist, i_hist)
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
        let port1_id = find_port(scene, "port1")?;
        let port2_id = find_port(scene, "port2")?;

        let sim = discrete
            .bake_simulation(stream)
            .map_err(|e| e.to_string())?;
        let dt = sim.dt();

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

        // Resolve optional two-plane coaxial probes if all 10 were declared on the scene.
        let coax_probes = (|| -> Option<([[ScaledProbe; 4]; 2], [ScaledProbe; 2])> {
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
            Some(([v1, v2], [i1, i2]))
        })();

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
                port1,
                port2,
                sources: [source],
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

    pub fn port1(&self) -> &LumpedPortHandle {
        &self.handles.port1
    }

    pub fn port2(&self) -> &LumpedPortHandle {
        &self.handles.port2
    }

    pub fn source(&self) -> SourceHandle {
        self.handles.sources[0]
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

    /// Current-source drive value for `step`.
    pub fn source_sample(&self, step: usize) -> f32 {
        self.handles.source_sample(step)
    }

    /// Advances `steps` time steps, updating port 1's source and sampling all probes.
    pub fn step(&mut self, steps: usize) -> Result<(), String> {
        if steps == 0 {
            return Ok(());
        }
        let probes: Vec<ProbeHandle> = self.probes().into_iter().cloned().collect();
        let probe_refs: Vec<&ProbeHandle> = probes.iter().collect();
        let source = self.source();
        for _ in 0..steps {
            let cur = self.sim.current_step();
            let val = self.source_sample(cur);
            self.sim
                .update_sources(&[(source, val)])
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
        let v0 = self.source_sample(0);
        let _ = self.sim.update_sources(&[(self.source(), v0)]);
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
