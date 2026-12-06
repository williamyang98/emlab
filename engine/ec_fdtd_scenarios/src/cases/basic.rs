//! Early solver verification scenarios: free-space dipole radiation, single-ended microstrip
//! mode confinement, and differential pair antisymmetry / virtual ground.

use cgmath::Vector3;
use ec_fdtd_3d::{
    field_component::{FieldComponent, FieldVector},
    probes::{ProbeHandle, ProbeSpec, VectorProbeHandle, VectorProbeSpec},
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::{
    Scenario,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries, ScenarioReport},
    setups::{
        DifferentialPairConfig, DipoleConfig, SingleEndedPairConfig, create_differential_pair,
        create_dipole, create_single_ended_pair,
    },
    transit_steps,
};

/// Full duration of the symmetric dipole bipolar Gaussian pulse (`step = 0..=28`, centered at
/// `step = 14`, `sigma = 3.5` so `sum(I) == 0` identically with zero residual static charge).
const DIPOLE_PULSE_STEPS: usize = 29;
/// Transit margin `k` (`1 < k << 2`) applied to `max_distance_to_cpml / c0` so the tail of the
/// radiated spherical wavefront finishes entering and being absorbed by the CPML.
const DIPOLE_CPML_TRANSIT_MARGIN: f64 = 1.35;
/// Required interior electric-energy drop (relative to peak) once the wave has cleared into the
/// CPML (`< -15 dB`, i.e. > 96.8% of peak interior energy radiated & absorbed).
const DIPOLE_CPML_DECAY_TARGET_DB: f64 = -15.0;

/// Free-space dipole excited by a bipolar Gaussian pulse, probing a nearby radiation point and
/// interior electric energy decay across all field components.
pub struct DipoleScenario {
    config: DipoleConfig,
    dt: f64,
    sources: Vec<SourceHandle>,
    obs_probe: ProbeHandle,
    energy_probe: VectorProbeHandle,
}

impl DipoleScenario {
    pub fn build(stream: GpuStream, config: DipoleConfig) -> Result<(Simulation, Self), String> {
        let (setup, source_specs) = create_dipole(&config)?;
        let mut sim = setup.bake_simulation(stream)?;
        let dt = sim.dt();
        let field_data = sim.field_data();

        let mut sources = Vec::with_capacity(source_specs.len());
        for spec in source_specs {
            sources.push(sim.add_source(spec)?);
        }

        let cx = (config.size.x / 2) as u32;
        let cy = (config.size.y / 2) as u32;
        let cz = (config.size.z / 2) as u32;
        let obs_x = (cx + 4).min(config.size.x.saturating_sub(2) as u32);

        let obs_probe = sim.add_probe(ProbeSpec::point(
            "dipole_obs",
            FieldComponent::Voltage(config.source_direction),
            Vector3::new(obs_x, cy, cz),
        ))?;
        let energy_probe = sim.add_vector_probe(VectorProbeSpec::interior_energy(
            "v_interior_energy",
            FieldVector::Voltage,
            &field_data,
        ))?;

        Ok((
            sim,
            Self {
                config,
                dt,
                sources,
                obs_probe,
                energy_probe,
            },
        ))
    }

    /// Maximum Euclidean distance from the centered dipole to the farthest outer CPML corner.
    fn max_distance_to_cpml_m(&self) -> f64 {
        let cx = (self.config.size.x / 2) as f64;
        let cy = (self.config.size.y / 2) as f64;
        let cz = (self.config.size.z / 2) as f64;
        let dx = cx.max((self.config.size.x as f64) - cx) * (self.config.cell_spacing.x as f64);
        let dy = cy.max((self.config.size.y as f64) - cy) * (self.config.cell_spacing.y as f64);
        let dz = cz.max((self.config.size.z as f64) - cz) * (self.config.cell_spacing.z as f64);
        (dx * dx + dy * dy + dz * dz).sqrt().max(1e-9)
    }
}

impl Scenario for DipoleScenario {
    fn title(&self) -> String {
        "Free-Space Dipole (CPML)".to_owned()
    }

    fn description(&self) -> &'static str {
        "Centered dipole current source in free space verifying isotropic wave propagation, stability, and full CPML absorption."
    }

    fn suggested_z_slice(&self) -> usize {
        self.config.size.z / 2
    }

    fn recommended_steps(&self) -> usize {
        let pulse_duration_s = (DIPOLE_PULSE_STEPS as f64) * self.dt;
        transit_steps(
            self.max_distance_to_cpml_m(),
            1.0,
            DIPOLE_CPML_TRANSIT_MARGIN,
            pulse_duration_s,
            self.dt,
        )
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![
            &self.obs_probe,
            &self.energy_probe.x,
            &self.energy_probe.y,
            &self.energy_probe.z,
        ]
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        if step >= DIPOLE_PULSE_STEPS {
            return 0.0;
        }
        let arg = (step as f32 - 14.0) / 3.5;
        self.config.source_amplitude * (-arg * (-0.5 * arg * arg).exp())
    }

    fn evaluate(&self, current_step: usize, _dt: f64) -> ScenarioReport {
        let obs_hist = self.obs_probe.history();
        let energy_hist = self.energy_probe.history();
        let n = obs_hist.len().min(energy_hist.len());
        let target_steps = self.recommended_steps();
        let info = vec![
            InfoRow::new(
                "Grid",
                format!(
                    "{}×{}×{}",
                    self.config.size.x, self.config.size.y, self.config.size.z
                ),
            ),
            InfoRow::new("Spacing", format!("{:.3e} m", self.config.cell_spacing.x)),
            InfoRow::new("dt", format!("{:.3e} s", self.dt)),
            InfoRow::new(
                "Source len",
                format!(
                    "{} cells ({:?})",
                    self.config.source_length, self.config.source_direction
                ),
            ),
            InfoRow::new(
                "Max dist to CPML",
                format!(
                    "{:.2} m (k={:.2}, {} steps)",
                    self.max_distance_to_cpml_m(),
                    DIPOLE_CPML_TRANSIT_MARGIN,
                    target_steps
                ),
            ),
            InfoRow::new(
                "CPML",
                if self.config.pml.is_enabled() {
                    format!(
                        "({}, {}, {}) cells",
                        self.config.pml.thickness.x.neg,
                        self.config.pml.thickness.y.neg,
                        self.config.pml.thickness.z.neg
                    )
                } else {
                    "Disabled".to_owned()
                },
            ),
        ];

        if n < 10 {
            return ScenarioReport {
                summary: format!("Collecting dipole samples ({n} / {target_steps})..."),
                info,
                metrics: vec![
                    MetricCheck::pending("Radiation reached probe", "> 0 V"),
                    MetricCheck::pending("Fields finite", "all finite"),
                    MetricCheck::pending(
                        "CPML energy decay",
                        format!("< {DIPOLE_CPML_DECAY_TARGET_DB:.0} dB"),
                    ),
                ],
                plots: Vec::new(),
            };
        }

        let mut peak_obs = 0.0f64;
        let mut peak_energy = 0.0f64;
        let mut all_finite = true;
        let mut obs_pts = Vec::with_capacity(n);
        let mut total_energy = Vec::with_capacity(n);
        let mut db_pts = Vec::with_capacity(n);

        for t in 0..n {
            let v = obs_hist[t].value as f64;
            let ev = energy_hist[t].value;
            let e = (ev.x as f64) + (ev.y as f64) + (ev.z as f64);
            if !v.is_finite() || !e.is_finite() {
                all_finite = false;
            }
            peak_obs = peak_obs.max(v.abs());
            peak_energy = peak_energy.max(e);
            obs_pts.push([t as f64, v]);
            total_energy.push(e);
        }
        let ref_e = peak_energy.max(1e-30);
        for (t, &e) in total_energy.iter().enumerate() {
            db_pts.push([t as f64, 10.0 * (e.max(1e-30) / ref_e).log10()]);
        }

        let final_db = db_pts.last().map_or(0.0, |p| p[1]);
        let decay_metric = if !self.config.pml.is_enabled() {
            MetricCheck::evaluated(
                "Energy decay (no CPML)",
                format!("{final_db:.1} dB"),
                "CPML disabled",
                format!("at step {current_step}"),
                true,
            )
        } else if current_step < target_steps {
            MetricCheck::pending(
                "CPML energy decay",
                format!(
                    "< {DIPOLE_CPML_DECAY_TARGET_DB:.0} dB (now {final_db:.1} dB at {current_step}/{target_steps})"
                ),
            )
        } else {
            MetricCheck::evaluated(
                "CPML energy decay",
                format!("{final_db:.1} dB"),
                format!("< {DIPOLE_CPML_DECAY_TARGET_DB:.0} dB"),
                format!("{:+.1} dB margin", DIPOLE_CPML_DECAY_TARGET_DB - final_db),
                final_db < DIPOLE_CPML_DECAY_TARGET_DB,
            )
        };

        let metrics = vec![
            MetricCheck::evaluated(
                "Radiation reached probe",
                format!("{peak_obs:.3e} V"),
                "> 0 V",
                if peak_obs > 0.0 {
                    "detected"
                } else {
                    "no signal"
                },
                peak_obs > 0.0,
            ),
            MetricCheck::evaluated(
                "Fields finite",
                if all_finite { "Yes" } else { "NaN/Inf" },
                "All finite",
                if all_finite {
                    "0 non-finite"
                } else {
                    "diverged"
                },
                all_finite,
            ),
            decay_metric,
        ];

        let plots = vec![
            PlotData {
                title: "Observation Probe Voltage".to_owned(),
                x_label: "Step".to_owned(),
                y_label: "V (V)".to_owned(),
                series: vec![PlotSeries::solid("V_obs(t)", obs_pts)],
            },
            PlotData {
                title: "Domain Energy Decay".to_owned(),
                x_label: "Step".to_owned(),
                y_label: "Energy (dB rel. peak)".to_owned(),
                series: vec![PlotSeries::solid("10 log10(E / E_peak)", db_pts)],
            },
        ];

        ScenarioReport {
            summary: format!(
                "Dipole radiation ({n} samples, peak={peak_obs:.2e} V, decay={final_db:.1} dB)"
            ),
            info,
            metrics,
            plots,
        }
    }
}

/// Full duration of the resolved zero-DC bipolar pulse for the basic microstrip scenarios
/// (`t0 = 90`, `sigma = 18` -> `step = 0..=180`, symmetric so `sum(I) == 0` identically and
/// well-resolved at ~18 cells/λ in FR-4 without Nyquist checkerboard ringing).
const LINE_PULSE_STEPS: usize = 181;
const LINE_CPML_TRANSIT_MARGIN: f64 = 1.35;

/// Single-ended microstrip line validating guided wave confinement under the signal trace vs
/// off-trace substrate field.
pub struct SingleEndedMicrostripScenario {
    config: SingleEndedPairConfig,
    dt: f64,
    sources: Vec<SourceHandle>,
    under_probe: ProbeHandle,
    off_probe: ProbeHandle,
}

impl SingleEndedMicrostripScenario {
    pub fn build(
        stream: GpuStream,
        config: SingleEndedPairConfig,
    ) -> Result<(Simulation, Self), String> {
        let (setup, source_specs) = create_single_ended_pair(&config)?;
        let mut sim = setup.bake_simulation(stream)?;
        let dt = sim.dt();

        let mut sources = Vec::with_capacity(source_specs.len());
        for spec in source_specs {
            sources.push(sim.add_source(spec)?);
        }

        let sub_k = (config.substrate_z_range().start + config.substrate_thickness / 2) as u32;
        let trace_center_y = (config.trace_y_range().start + config.trace_width / 2) as u32;
        let far_y = (config.pml.thickness.y.neg + 1).min(config.size.y.saturating_sub(2)) as u32;
        let probe_x = (config.port_x() + 14).min(
            config
                .size
                .x
                .saturating_sub(config.pml.thickness.x.pos + 1)
                .max(config.port_x() + 1),
        ) as u32;

        let under_probe = sim.add_probe(ProbeSpec::point(
            "vz_under_trace",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(probe_x, trace_center_y, sub_k),
        ))?;
        let off_probe = sim.add_probe(ProbeSpec::point(
            "vz_off_trace",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(probe_x, far_y, sub_k),
        ))?;

        Ok((
            sim,
            Self {
                config,
                dt,
                sources,
                under_probe,
                off_probe,
            },
        ))
    }

    fn max_propagation_m(&self) -> f64 {
        let port_x = self.config.port_x();
        let cells = port_x.max(self.config.size.x.saturating_sub(port_x)).max(1);
        (cells as f64) * (self.config.cell_spacing.x as f64)
    }
}

impl Scenario for SingleEndedMicrostripScenario {
    fn title(&self) -> String {
        "Single-Ended Microstrip (Confinement)".to_owned()
    }

    fn description(&self) -> &'static str {
        "Single-ended copper microstrip over FR-4 substrate verifying guided quasi-TEM mode confinement under the trace."
    }

    fn suggested_z_slice(&self) -> usize {
        let sub = self.config.substrate_z_range();
        (sub.start + sub.end) / 2
    }

    fn recommended_steps(&self) -> usize {
        let eps_eff = 0.5 * (self.config.substrate_epsilon_r as f64 + 1.0);
        transit_steps(
            self.max_propagation_m(),
            eps_eff.max(1.0),
            LINE_CPML_TRANSIT_MARGIN,
            (LINE_PULSE_STEPS as f64) * self.dt,
            self.dt,
        )
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![&self.under_probe, &self.off_probe]
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        if step >= LINE_PULSE_STEPS {
            return 0.0;
        }
        let arg = (step as f32 - 90.0) / 18.0;
        self.config.source_amplitude * (-arg * (-0.5 * arg * arg).exp())
    }

    fn evaluate(&self, _current_step: usize, dt: f64) -> ScenarioReport {
        let under_hist = self.under_probe.history();
        let off_hist = self.off_probe.history();
        let n = under_hist.len().min(off_hist.len());
        let dx_mm = self.config.cell_spacing.x * 1e3;
        let info = vec![
            InfoRow::new(
                "Grid",
                format!(
                    "{}×{}×{}",
                    self.config.size.x, self.config.size.y, self.config.size.z
                ),
            ),
            InfoRow::new("Cell size", format!("{dx_mm:.3} mm (dt={:.2} ps)", dt * 1e12)),
            InfoRow::new(
                "Trace W / h",
                format!(
                    "{:.2} mm / {:.2} mm",
                    self.config.trace_width as f32 * dx_mm,
                    self.config.substrate_thickness as f32 * dx_mm
                ),
            ),
            InfoRow::new(
                "Substrate eps_r",
                format!("{:.2}", self.config.substrate_epsilon_r),
            ),
        ];

        if n < 20 {
            return ScenarioReport {
                summary: format!("Propagating pulse along trace ({n} samples)..."),
                info,
                metrics: vec![
                    MetricCheck::pending("Guided wave amplitude", "> 0 V"),
                    MetricCheck::pending("Confinement ratio (under/off)", "> 3.0×"),
                ],
                plots: Vec::new(),
            };
        }

        let mut peak_under = 0.0f64;
        let mut peak_off = 0.0f64;
        let mut under_pts = Vec::with_capacity(n);
        let mut off_pts = Vec::with_capacity(n);
        let mut all_finite = true;
        for t in 0..n {
            let u = under_hist[t].value as f64;
            let o = off_hist[t].value as f64;
            if !u.is_finite() || !o.is_finite() {
                all_finite = false;
            }
            peak_under = peak_under.max(u.abs());
            peak_off = peak_off.max(o.abs());
            let t_ps = under_hist[t].time * 1e12;
            under_pts.push([t_ps, u]);
            off_pts.push([t_ps, o]);
        }

        let ratio = if peak_off > 0.0 {
            peak_under / peak_off
        } else if peak_under > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        let has_arrived = peak_under > 1e-9;

        let metrics = vec![
            MetricCheck::evaluated(
                "Guided wave amplitude",
                format!("{peak_under:.3e} V"),
                "> 0 V",
                if has_arrived { "arrived" } else { "waiting" },
                has_arrived && all_finite,
            ),
            if !has_arrived {
                MetricCheck::pending("Confinement ratio (under/off)", "> 3.0×")
            } else {
                MetricCheck::evaluated(
                    "Confinement ratio (under/off)",
                    format!("{ratio:.2}×"),
                    "> 3.0×",
                    format!("off={peak_off:.2e} V"),
                    ratio > 3.0,
                )
            },
        ];

        let plots = vec![PlotData {
            title: "Substrate Vz: Under Trace vs Off Trace".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Vz (V)".to_owned(),
            series: vec![
                PlotSeries::solid("Under trace", under_pts),
                PlotSeries::dashed("Off trace (far Y)", off_pts),
            ],
        }];

        ScenarioReport {
            summary: format!("Single-ended microstrip ({n} steps, confinement={ratio:.1}×)"),
            info,
            metrics,
            plots,
        }
    }
}

/// Coupled differential microstrip pair validating exact odd-mode antisymmetry (`V+ == -V-`) and
/// virtual ground (`V_mid == 0`) along the symmetry midplane.
pub struct DifferentialPairScenario {
    config: DifferentialPairConfig,
    dt: f64,
    sources: Vec<SourceHandle>,
    pos_probe: ProbeHandle,
    neg_probe: ProbeHandle,
    mid_probe: ProbeHandle,
}

impl DifferentialPairScenario {
    pub fn build(
        stream: GpuStream,
        config: DifferentialPairConfig,
    ) -> Result<(Simulation, Self), String> {
        let (setup, source_specs) = create_differential_pair(&config)?;
        let mut sim = setup.bake_simulation(stream)?;
        let dt = sim.dt();

        let mut sources = Vec::with_capacity(source_specs.len());
        for spec in source_specs {
            sources.push(sim.add_source(spec)?);
        }

        let sub_k = (config.substrate_z_range().start + config.substrate_thickness / 2) as u32;
        let pos_y = (config.pos_trace_y_range().start + config.trace_width / 2) as u32;
        let neg_y = (config.neg_trace_y_range().start + config.trace_width / 2) as u32;
        let mid_y = (config.size.y / 2) as u32;
        let probe_x = (config.port_x() + 14).min(
            config
                .size
                .x
                .saturating_sub(config.pml.thickness.x.pos + 1)
                .max(config.port_x() + 1),
        ) as u32;

        let pos_probe = sim.add_probe(ProbeSpec::point(
            "vz_pos",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(probe_x, pos_y, sub_k),
        ))?;
        let neg_probe = sim.add_probe(ProbeSpec::point(
            "vz_neg",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(probe_x, neg_y, sub_k),
        ))?;
        let mid_probe = sim.add_probe(ProbeSpec::point(
            "vz_mid",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(probe_x, mid_y, sub_k),
        ))?;

        Ok((
            sim,
            Self {
                config,
                dt,
                sources,
                pos_probe,
                neg_probe,
                mid_probe,
            },
        ))
    }

    fn max_propagation_m(&self) -> f64 {
        let port_x = self.config.port_x();
        let cells = port_x.max(self.config.size.x.saturating_sub(port_x)).max(1);
        (cells as f64) * (self.config.cell_spacing.x as f64)
    }
}

impl Scenario for DifferentialPairScenario {
    fn title(&self) -> String {
        "Differential Microstrip Pair (Odd Mode)".to_owned()
    }

    fn description(&self) -> &'static str {
        "Coupled differential pair driven out-of-phase verifying odd-mode antisymmetry (V+ = -V-) and virtual ground on the midplane."
    }

    fn suggested_z_slice(&self) -> usize {
        let sub = self.config.substrate_z_range();
        (sub.start + sub.end) / 2
    }

    fn recommended_steps(&self) -> usize {
        let eps_eff = 0.5 * (self.config.substrate_epsilon_r as f64 + 1.0);
        transit_steps(
            self.max_propagation_m(),
            eps_eff.max(1.0),
            LINE_CPML_TRANSIT_MARGIN,
            (LINE_PULSE_STEPS as f64) * self.dt,
            self.dt,
        )
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![&self.pos_probe, &self.neg_probe, &self.mid_probe]
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        if step >= LINE_PULSE_STEPS {
            return 0.0;
        }
        let arg = (step as f32 - 90.0) / 18.0;
        let pulse = self.config.source_amplitude * (-arg * (-0.5 * arg * arg).exp());
        if source_idx == 0 { pulse } else { -pulse }
    }

    fn evaluate(&self, _current_step: usize, dt: f64) -> ScenarioReport {
        let pos_hist = self.pos_probe.history();
        let neg_hist = self.neg_probe.history();
        let mid_hist = self.mid_probe.history();
        let n = pos_hist.len().min(neg_hist.len()).min(mid_hist.len());
        let dx_mm = self.config.cell_spacing.x * 1e3;
        let info = vec![
            InfoRow::new(
                "Grid",
                format!(
                    "{}×{}×{}",
                    self.config.size.x, self.config.size.y, self.config.size.z
                ),
            ),
            InfoRow::new("Cell size", format!("{dx_mm:.3} mm (dt={:.2} ps)", dt * 1e12)),
            InfoRow::new(
                "W / Gap / h",
                format!(
                    "{:.2} / {:.2} / {:.2} mm",
                    self.config.trace_width as f32 * dx_mm,
                    self.config.trace_gap as f32 * dx_mm,
                    self.config.substrate_thickness as f32 * dx_mm
                ),
            ),
            InfoRow::new(
                "Substrate eps_r",
                format!("{:.2}", self.config.substrate_epsilon_r),
            ),
        ];

        if n < 20 {
            return ScenarioReport {
                summary: format!("Propagating differential pulse ({n} samples)..."),
                info,
                metrics: vec![
                    MetricCheck::pending("Antisymmetry |V+ + V-| / |V+|", "< 1e-4"),
                    MetricCheck::pending("Virtual ground |V_mid| / |V+|", "< 1e-4"),
                ],
                plots: Vec::new(),
            };
        }

        let mut peak_pos = 0.0f64;
        let mut max_antisym = 0.0f64;
        let mut max_mid = 0.0f64;
        let mut pos_pts = Vec::with_capacity(n);
        let mut neg_pts = Vec::with_capacity(n);
        let mut mid_pts = Vec::with_capacity(n);

        for t in 0..n {
            let vp = pos_hist[t].value as f64;
            let vn = neg_hist[t].value as f64;
            let vm = mid_hist[t].value as f64;
            peak_pos = peak_pos.max(vp.abs());
            max_antisym = max_antisym.max((vp + vn).abs());
            max_mid = max_mid.max(vm.abs());
            let t_ps = pos_hist[t].time * 1e12;
            pos_pts.push([t_ps, vp]);
            neg_pts.push([t_ps, vn]);
            mid_pts.push([t_ps, vm]);
        }

        let has_arrived = peak_pos > 1e-9;
        let rel_antisym = if has_arrived {
            max_antisym / peak_pos
        } else {
            1.0
        };
        let rel_mid = if has_arrived { max_mid / peak_pos } else { 1.0 };

        let metrics = vec![
            if !has_arrived {
                MetricCheck::pending("Antisymmetry |V+ + V-| / |V+|", "< 1e-4")
            } else {
                MetricCheck::evaluated(
                    "Antisymmetry |V+ + V-| / |V+|",
                    format!("{rel_antisym:.2e}"),
                    "< 1.0e-4",
                    format!("max diff={max_antisym:.2e} V"),
                    rel_antisym < 1e-4,
                )
            },
            if !has_arrived {
                MetricCheck::pending("Virtual ground |V_mid| / |V+|", "< 1e-4")
            } else {
                MetricCheck::evaluated(
                    "Virtual ground |V_mid| / |V+|",
                    format!("{rel_mid:.2e}"),
                    "< 1.0e-4",
                    format!("max mid={max_mid:.2e} V"),
                    rel_mid < 1e-4,
                )
            },
        ];

        let plots = vec![PlotData {
            title: "Differential Pair Substrate Voltages".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Vz (V)".to_owned(),
            series: vec![
                PlotSeries::solid("V+ (pos trace)", pos_pts),
                PlotSeries::solid("V- (neg trace)", neg_pts),
                PlotSeries::dashed("V_mid (virtual gnd)", mid_pts),
            ],
        }];

        ScenarioReport {
            summary: format!(
                "Differential pair ({n} steps, antisym={rel_antisym:.1e}, mid={rel_mid:.1e})"
            ),
            info,
            metrics,
            plots,
        }
    }
}
