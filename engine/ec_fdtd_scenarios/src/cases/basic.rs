//! Early solver verification scenarios: free-space dipole radiation, single-ended microstrip
//! mode confinement, and differential pair antisymmetry / virtual ground.

use cgmath::Vector3;
use ec_fdtd_3d::{
    probes::{FieldComponent, ProbeSpec},
    simulation::Simulation,
};
use gpu_common::primitives::Axis3D;
use ndarray::Array2;

use crate::{
    Scenario,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries, ScenarioReport},
    setups::{
        DifferentialPairConfig, DipoleConfig, SingleEndedPairConfig, create_differential_pair,
        create_dipole, create_single_ended_pair,
    },
};

/// Free-space dipole excited by a bipolar Gaussian pulse, probing a nearby radiation point and
/// whole-domain electric energy decay.
pub struct DipoleScenario {
    config: DipoleConfig,
    dt: f64,
    obs_probe_id: usize,
    energy_probe_id: usize,
}

impl DipoleScenario {
    pub fn build(
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: DipoleConfig,
    ) -> Result<(Simulation, Self), String> {
        let setup = create_dipole(device.clone(), &config)?;
        let mut sim = Simulation::new_baked(device, queue, setup);
        let dt = sim.setup().grid.dt as f64;

        let cx = (config.size.x / 2) as u32;
        let cy = (config.size.y / 2) as u32;
        let cz = (config.size.z / 2) as u32;
        let obs_x = (cx + 4).min(config.size.x.saturating_sub(2) as u32);

        let obs_probe_id = sim.add_probe(ProbeSpec::point(
            "dipole_obs",
            FieldComponent::Voltage(config.source_direction),
            Vector3::new(obs_x, cy, cz),
        ))?;
        let energy_probe_id = sim.add_probe(ProbeSpec::domain_energy(
            "v_energy",
            FieldComponent::Voltage(config.source_direction),
            &sim.setup().grid,
        ))?;

        Ok((
            sim,
            Self {
                config,
                dt,
                obs_probe_id,
                energy_probe_id,
            },
        ))
    }
}

impl Scenario for DipoleScenario {
    fn title(&self) -> String {
        "Free-Space Dipole (CPML)".to_owned()
    }

    fn description(&self) -> &'static str {
        "Centered dipole current source in free space verifying isotropic wave propagation, stability, and CPML absorption."
    }

    fn suggested_z_slice(&self) -> usize {
        self.config.size.z / 2
    }

    fn recommended_steps(&self) -> usize {
        160
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        let arg = (step as f32 - 14.0) / 3.5;
        self.config.source_amplitude * (-arg * (-0.5 * arg * arg).exp())
    }

    fn evaluate(&self, raw_probes: &Array2<f32>, _dt: f64) -> ScenarioReport {
        let n = raw_probes.nrows();
        let info = vec![
            InfoRow::new(
                "Grid",
                format!("{}×{}×{}", self.config.size.x, self.config.size.y, self.config.size.z),
            ),
            InfoRow::new("Spacing", format!("{:.3e} m", self.config.cell_spacing.x)),
            InfoRow::new("dt", format!("{:.3e} s", self.dt)),
            InfoRow::new("Source len", format!("{} cells ({:?})", self.config.source_length, self.config.source_direction)),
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
                summary: format!("Collecting dipole samples ({n} / 10)..."),
                info,
                metrics: vec![
                    MetricCheck::pending("Radiation reached probe", "> 0 V"),
                    MetricCheck::pending("Fields finite", "all finite"),
                ],
                plots: Vec::new(),
            };
        }

        let mut peak_obs = 0.0f64;
        let mut peak_energy = 0.0f64;
        let mut all_finite = true;
        let mut obs_pts = Vec::with_capacity(n);
        let mut db_pts = Vec::with_capacity(n);

        for t in 0..n {
            let v = raw_probes[[t, self.obs_probe_id]] as f64;
            let e = raw_probes[[t, self.energy_probe_id]] as f64;
            if !v.is_finite() || !e.is_finite() {
                all_finite = false;
            }
            peak_obs = peak_obs.max(v.abs());
            peak_energy = peak_energy.max(e);
            obs_pts.push([t as f64, v]);
        }
        let ref_e = peak_energy.max(1e-30);
        for t in 0..n {
            let e = (raw_probes[[t, self.energy_probe_id]] as f64).max(1e-30);
            db_pts.push([t as f64, 10.0 * (e / ref_e).log10()]);
        }

        let final_db = db_pts.last().map_or(0.0, |p| p[1]);
        let metrics = vec![
            MetricCheck::evaluated(
                "Radiation reached probe",
                format!("{peak_obs:.3e} V"),
                "> 0 V",
                if peak_obs > 0.0 { "detected" } else { "no signal" },
                peak_obs > 0.0,
            ),
            MetricCheck::evaluated(
                "Fields finite",
                if all_finite { "Yes" } else { "NaN/Inf" },
                "All finite",
                if all_finite { "0 non-finite" } else { "diverged" },
                all_finite,
            ),
            MetricCheck::evaluated(
                "Energy decay (end)",
                format!("{final_db:.1} dB"),
                "< -5 dB",
                format!("at step {n}"),
                n < 60 || final_db < -5.0,
            ),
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
            summary: format!("Dipole radiation ({n} samples, peak={peak_obs:.2e} V, decay={final_db:.1} dB)"),
            info,
            metrics,
            plots,
        }
    }
}

/// Single-ended microstrip line validating guided wave confinement under the signal trace vs
/// off-trace substrate field.
pub struct SingleEndedMicrostripScenario {
    config: SingleEndedPairConfig,
    under_probe_id: usize,
    off_probe_id: usize,
}

impl SingleEndedMicrostripScenario {
    pub fn build(
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: SingleEndedPairConfig,
    ) -> Result<(Simulation, Self), String> {
        let setup = create_single_ended_pair(device.clone(), &config)?;
        let mut sim = Simulation::new_baked(device, queue, setup);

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

        let under_probe_id = sim.add_probe(ProbeSpec::point(
            "vz_under_trace",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(probe_x, trace_center_y, sub_k),
        ))?;
        let off_probe_id = sim.add_probe(ProbeSpec::point(
            "vz_off_trace",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(probe_x, far_y, sub_k),
        ))?;

        Ok((
            sim,
            Self {
                config,
                under_probe_id,
                off_probe_id,
            },
        ))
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
        160
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        let arg = (step as f32 - 14.0) / 3.5;
        self.config.source_amplitude * (-arg * (-0.5 * arg * arg).exp())
    }

    fn evaluate(&self, raw_probes: &Array2<f32>, dt: f64) -> ScenarioReport {
        let n = raw_probes.nrows();
        let dx_mm = self.config.cell_spacing.x * 1e3;
        let info = vec![
            InfoRow::new(
                "Grid",
                format!("{}×{}×{}", self.config.size.x, self.config.size.y, self.config.size.z),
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
            InfoRow::new("Substrate eps_r", format!("{:.2}", self.config.substrate_epsilon_r)),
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
            let u = raw_probes[[t, self.under_probe_id]] as f64;
            let o = raw_probes[[t, self.off_probe_id]] as f64;
            if !u.is_finite() || !o.is_finite() {
                all_finite = false;
            }
            peak_under = peak_under.max(u.abs());
            peak_off = peak_off.max(o.abs());
            let t_ps = (t as f64) * dt * 1e12;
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
    pos_probe_id: usize,
    neg_probe_id: usize,
    mid_probe_id: usize,
}

impl DifferentialPairScenario {
    pub fn build(
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: DifferentialPairConfig,
    ) -> Result<(Simulation, Self), String> {
        let setup = create_differential_pair(device.clone(), &config)?;
        let mut sim = Simulation::new_baked(device, queue, setup);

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

        let pos_probe_id = sim.add_probe(ProbeSpec::point(
            "vz_pos",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(probe_x, pos_y, sub_k),
        ))?;
        let neg_probe_id = sim.add_probe(ProbeSpec::point(
            "vz_neg",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(probe_x, neg_y, sub_k),
        ))?;
        let mid_probe_id = sim.add_probe(ProbeSpec::point(
            "vz_mid",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(probe_x, mid_y, sub_k),
        ))?;

        Ok((
            sim,
            Self {
                config,
                pos_probe_id,
                neg_probe_id,
                mid_probe_id,
            },
        ))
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
        160
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        let arg = (step as f32 - 14.0) / 3.5;
        let pulse = self.config.source_amplitude * (-arg * (-0.5 * arg * arg).exp());
        if source_idx == 0 { pulse } else { -pulse }
    }

    fn evaluate(&self, raw_probes: &Array2<f32>, dt: f64) -> ScenarioReport {
        let n = raw_probes.nrows();
        let dx_mm = self.config.cell_spacing.x * 1e3;
        let info = vec![
            InfoRow::new(
                "Grid",
                format!("{}×{}×{}", self.config.size.x, self.config.size.y, self.config.size.z),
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
            InfoRow::new("Substrate eps_r", format!("{:.2}", self.config.substrate_epsilon_r)),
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
            let vp = raw_probes[[t, self.pos_probe_id]] as f64;
            let vn = raw_probes[[t, self.neg_probe_id]] as f64;
            let vm = raw_probes[[t, self.mid_probe_id]] as f64;
            peak_pos = peak_pos.max(vp.abs());
            max_antisym = max_antisym.max((vp + vn).abs());
            max_mid = max_mid.max(vm.abs());
            let t_ps = (t as f64) * dt * 1e12;
            pos_pts.push([t_ps, vp]);
            neg_pts.push([t_ps, vn]);
            mid_pts.push([t_ps, vm]);
        }

        let has_arrived = peak_pos > 1e-9;
        let rel_antisym = if has_arrived { max_antisym / peak_pos } else { 1.0 };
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
            summary: format!("Differential pair ({n} steps, antisym={rel_antisym:.1e}, mid={rel_mid:.1e})"),
            info,
            metrics,
            plots,
        }
    }
}
