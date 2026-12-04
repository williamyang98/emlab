//! Analytical lumped RC step-response and parallel LC resonator validation scenarios.

use std::f64::consts::PI;

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::EPSILON_0,
    field_component::FieldComponent,
    lumped::LumpedElement,
    probes::ProbeSpec,
    runner::{CurrentSource, GpuCurrentSource, Setup},
    simulation::Simulation,
};
use gpu_common::primitives::Axis3D;
use ndarray::Array2;

use crate::{
    Scenario,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries, ScenarioReport},
};

#[derive(Clone, Debug, PartialEq)]
pub struct LumpedRcSpec {
    pub r_ohms: f32,
    pub c_farads: f32,
    pub step_current_a: f32,
    pub cell_size_m: f32,
}

impl Default for LumpedRcSpec {
    fn default() -> Self {
        Self {
            r_ohms: 50.0,
            c_farads: 1.0e-12,
            step_current_a: 1.0,
            cell_size_m: 1.0e-3,
        }
    }
}

/// Isolated single-edge lumped parallel RC circuit validating steady-state Ohm's law (`V_ss = R*I`)
/// and exponential charging curve `V(t) = R*I*(1 - exp(-t/(R*C)))`.
pub struct LumpedRcScenario {
    pub spec: LumpedRcSpec,
    probe_id: usize,
    c_total: f64,
}

impl LumpedRcScenario {
    pub fn build(
        ctx: gpu_common::GpuContext,
        spec: LumpedRcSpec,
    ) -> Result<(Simulation, Self), String> {
        let device = ctx.device.clone();
        let size = Vector3::new(6, 6, 6);
        let dx = spec.cell_size_m;
        let mut setup = Setup::new(device.clone(), size);
        setup.grid.init_uniform_empty(Vector3::new(dx, dx, dx));
        // Decouple surrounding magnetic curl so the edge behaves as an ideal lumped RC node.
        setup.grid.mu_r.cpu.fill(1e12);

        let pos = Vector3::new(3, 3, 3);
        setup.add_lumped_element(LumpedElement::parallel_rlc(
            Axis3D::Z,
            pos,
            Vector3::new(1, 1, 1),
            Some(spec.r_ohms),
            Some(spec.c_farads),
            None,
        ))?;

        let mut src = GpuCurrentSource::new(device.clone(), Some("rc_step"));
        src.cpu = CurrentSource {
            offset: pos,
            size: Vector3::new(1, 1, 1),
            direction: Axis3D::Z,
            value: spec.step_current_a,
        };
        setup.sources.push(src);

        let mut sim = Simulation::new_baked(ctx, setup);
        let probe_id = sim.add_probe(ProbeSpec::point(
            "v_rc",
            FieldComponent::Voltage(Axis3D::Z),
            pos,
        ))?;
        let c_total = (spec.c_farads as f64) + (EPSILON_0 as f64) * (dx as f64);

        Ok((sim, Self { spec, probe_id, c_total }))
    }
}

impl Scenario for LumpedRcScenario {
    fn title(&self) -> String {
        "Lumped RC Step Response (Ohm's Law)".to_owned()
    }

    fn description(&self) -> &'static str {
        "Isolated lumped parallel RC edge driven by a constant current step validating V(t) = R·I·(1 - exp(-t/RC))."
    }

    fn suggested_z_slice(&self) -> usize {
        3
    }

    fn recommended_steps(&self) -> usize {
        400
    }

    fn source_sample(&self, _step: usize, _source_idx: usize) -> f32 {
        self.spec.step_current_a
    }

    fn evaluate(&self, raw_probes: &Array2<f32>, dt: f64) -> ScenarioReport {
        let n = raw_probes.nrows();
        let r = self.spec.r_ohms as f64;
        let v_ss_expected = r * (self.spec.step_current_a as f64);
        let tau = r * self.c_total;

        let info = vec![
            InfoRow::new("R / C", format!("{:.1} Ω || {:.2} pF", self.spec.r_ohms, self.c_total * 1e12)),
            InfoRow::new("Time constant τ", format!("{:.2} ps", tau * 1e12)),
            InfoRow::new("Steady-state V_ss", format!("{v_ss_expected:.2} V")),
        ];

        let mut sim_pts = Vec::with_capacity(n);
        let mut ref_pts = Vec::with_capacity(n);
        for t in 0..n {
            let t_sec = ((t + 1) as f64) * dt;
            let v_sim = raw_probes[[t, self.probe_id]] as f64;
            let v_ref = v_ss_expected * (1.0 - (-t_sec / tau).exp());
            sim_pts.push([t_sec * 1e12, v_sim]);
            ref_pts.push([t_sec * 1e12, v_ref]);
        }

        let plots = vec![PlotData {
            title: "Lumped RC Voltage: FDTD vs Analytical".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![
                PlotSeries::solid("FDTD V(t)", sim_pts),
                PlotSeries::dashed("R·I·(1 - e^-t/τ)", ref_pts),
            ],
        }];

        let k_tau = (tau / dt).round().max(1.0) as usize;
        let tau_metric = if n >= k_tau {
            let t_tau = (k_tau as f64) * dt;
            let v_exp = v_ss_expected * (1.0 - (-t_tau / tau).exp());
            let v_meas = raw_probes[[k_tau - 1, self.probe_id]] as f64;
            let rel = (v_meas - v_exp).abs() / v_exp.abs().max(1e-12);
            MetricCheck::evaluated(
                "Rise at t = τ",
                format!("{v_meas:.3} V"),
                format!("{v_exp:.3} V (±3%)"),
                format!("{:.2}%", rel * 100.0),
                rel < 0.03,
            )
        } else {
            MetricCheck::pending("Rise at t = τ", format!("{:.2} V", v_ss_expected * (1.0 - (-1.0f64).exp())))
        };

        let ss_metric = if n >= k_tau * 8 {
            let v_ss = raw_probes[[n - 1, self.probe_id]] as f64;
            let rel = (v_ss - v_ss_expected).abs() / v_ss_expected.abs().max(1e-12);
            MetricCheck::evaluated(
                "Steady-state Ohm's law",
                format!("{v_ss:.3} V"),
                format!("{v_ss_expected:.2} V (±0.1%)"),
                format!("{:.3}%", rel * 100.0),
                rel < 1e-3,
            )
        } else {
            MetricCheck::pending("Steady-state Ohm's law", format!("{v_ss_expected:.2} V"))
        };

        ScenarioReport {
            summary: format!("Lumped RC ({n} steps, τ={:.1} ps)", tau * 1e12),
            info,
            metrics: vec![tau_metric, ss_metric],
            plots,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LumpedLcSpec {
    pub l_henries: f32,
    pub c_farads: f32,
    pub cell_size_m: f32,
}

impl Default for LumpedLcSpec {
    fn default() -> Self {
        Self {
            l_henries: 1.0e-9,
            c_farads: 1.0e-12,
            cell_size_m: 1.0e-3,
        }
    }
}

/// Isolated single-edge lossless parallel LC oscillator validating symplectic Yee leapfrog
/// resonant frequency `f0 = 1 / (2*pi*sqrt(L*C))`.
pub struct LumpedLcScenario {
    pub spec: LumpedLcSpec,
    probe_id: usize,
    c_total: f64,
}

impl LumpedLcScenario {
    pub fn build(
        ctx: gpu_common::GpuContext,
        spec: LumpedLcSpec,
    ) -> Result<(Simulation, Self), String> {
        let device = ctx.device.clone();
        let size = Vector3::new(6, 6, 6);
        let dx = spec.cell_size_m;
        let mut setup = Setup::new(device.clone(), size);
        setup.grid.init_uniform_empty(Vector3::new(dx, dx, dx));
        setup.grid.mu_r.cpu.fill(1e12);

        let pos = Vector3::new(3, 3, 3);
        setup.add_lumped_element(LumpedElement::parallel_rlc(
            Axis3D::Z,
            pos,
            Vector3::new(1, 1, 1),
            None,
            Some(spec.c_farads),
            Some(spec.l_henries),
        ))?;

        let mut src = GpuCurrentSource::new(device.clone(), Some("lc_impulse"));
        src.cpu = CurrentSource {
            offset: pos,
            size: Vector3::new(1, 1, 1),
            direction: Axis3D::Z,
            value: 0.0,
        };
        setup.sources.push(src);

        let mut sim = Simulation::new_baked(ctx, setup);
        let probe_id = sim.add_probe(ProbeSpec::point(
            "v_lc",
            FieldComponent::Voltage(Axis3D::Z),
            pos,
        ))?;
        let c_total = (spec.c_farads as f64) + (EPSILON_0 as f64) * (dx as f64);

        Ok((sim, Self { spec, probe_id, c_total }))
    }
}

impl Scenario for LumpedLcScenario {
    fn title(&self) -> String {
        "Lumped LC Resonator (f0 = 1/2π√LC)".to_owned()
    }

    fn description(&self) -> &'static str {
        "Lossless parallel lumped LC tank driven by an impulse validating symplectic Yee oscillation frequency."
    }

    fn suggested_z_slice(&self) -> usize {
        3
    }

    fn recommended_steps(&self) -> usize {
        1024
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        if step == 0 { 1.0 } else { 0.0 }
    }

    fn evaluate(&self, raw_probes: &Array2<f32>, dt: f64) -> ScenarioReport {
        let n = raw_probes.nrows();
        let l = self.spec.l_henries as f64;
        let f0_expected = 1.0 / (2.0 * PI * (l * self.c_total).sqrt());

        let info = vec![
            InfoRow::new("L / C", format!("{:.2} nH || {:.3} pF", l * 1e9, self.c_total * 1e12)),
            InfoRow::new("Expected f0", format!("{:.4} GHz", f0_expected * 1e-9)),
            InfoRow::new("Period T0", format!("{:.1} ps", 1e12 / f0_expected)),
        ];

        let v0 = if n > 0 { raw_probes[[0, self.probe_id]] as f64 } else { 0.0 };
        let mut sim_pts = Vec::with_capacity(n);
        let mut ref_pts = Vec::with_capacity(n);
        let mut crossings = Vec::new();
        for t in 0..n {
            let v = raw_probes[[t, self.probe_id]] as f64;
            let t_sec = (t as f64) * dt;
            sim_pts.push([t_sec * 1e12, v]);
            ref_pts.push([t_sec * 1e12, v0 * (2.0 * PI * f0_expected * t_sec).cos()]);
            if t > 0 {
                let prev = raw_probes[[t - 1, self.probe_id]] as f64;
                if prev <= 0.0 && v > 0.0 {
                    let frac = -prev / (v - prev);
                    crossings.push((t - 1) as f64 + frac);
                }
            }
        }

        let plots = vec![PlotData {
            title: "Parallel LC Ringing: FDTD vs cos(2π f0 t)".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![
                PlotSeries::solid("FDTD V(t)", sim_pts),
                PlotSeries::dashed("Ideal cos(2π f0 t)", ref_pts),
            ],
        }];

        let freq_metric = if crossings.len() >= 3 {
            let avg_period_steps =
                (crossings.last().unwrap() - crossings.first().unwrap()) / ((crossings.len() - 1) as f64);
            let f0_meas = 1.0 / (avg_period_steps * dt);
            let rel_err = (f0_meas - f0_expected).abs() / f0_expected;
            MetricCheck::evaluated(
                "Resonant frequency f0",
                format!("{:.4} GHz", f0_meas * 1e-9),
                format!("{:.4} GHz (±1%)", f0_expected * 1e-9),
                format!("{:.3}%", rel_err * 100.0),
                rel_err < 0.01,
            )
        } else {
            MetricCheck::pending("Resonant frequency f0", format!("{:.4} GHz", f0_expected * 1e-9))
        };

        ScenarioReport {
            summary: format!("Lumped LC oscillator ({n} steps, {} cycles)", crossings.len()),
            info,
            metrics: vec![freq_metric],
            plots,
        }
    }
}
