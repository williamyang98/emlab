//! Analytical lumped RC step-response and parallel LC resonator validation scenarios.

use std::f64::consts::PI;

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::EPSILON_0,
    field_component::FieldComponent,
    lumped::LumpedElement,
    probes::{ProbeHandle, ProbeSpec},
    runner::{DiscreteScene, SourceHandle, SourceSpec},
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::{
    ComparedWith,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{InfoRow, PlotData, PlotSeries},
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
    sources: Vec<SourceHandle>,
    probe: ProbeHandle,
    c_total: f64,
}

impl LumpedRcScenario {
    pub fn build(stream: GpuStream, spec: LumpedRcSpec) -> Result<(Simulation, Self), String> {
        let size = Vector3::new(6, 6, 6);
        let dx = spec.cell_size_m;
        let mut setup = DiscreteScene::uniform(size, Vector3::new(dx, dx, dx))?;
        // Decouple surrounding magnetic curl so the edge behaves as an ideal lumped RC node.
        setup.mu_r.fill(1e12);

        let pos = Vector3::new(3, 3, 3);
        setup.add_lumped_element(LumpedElement::parallel_rlc(
            Axis3D::Z,
            pos,
            Vector3::new(1, 1, 1),
            Some(spec.r_ohms),
            Some(spec.c_farads),
            None,
        ))?;

        let mut sim = setup.bake_simulation(stream)?;
        let src = sim.add_source(SourceSpec::new(
            "rc_step",
            pos,
            Vector3::new(1, 1, 1),
            Axis3D::Z,
            spec.step_current_a,
        ))?;
        let probe = sim.add_probe(ProbeSpec::point(
            "v_rc",
            FieldComponent::Voltage(Axis3D::Z),
            pos,
        ))?;
        let c_total = (spec.c_farads as f64) + (EPSILON_0 as f64) * (dx as f64);

        Ok((
            sim,
            Self {
                spec,
                sources: vec![src],
                probe,
                c_total,
            },
        ))
    }
}

impl LiveRun for LumpedRcScenario {
    fn suggested_z_slice(&self) -> usize {
        3
    }

    fn recommended_steps(&self) -> usize {
        400
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![&self.probe]
    }

    fn source_sample(&self, _step: usize, _source_idx: usize) -> f32 {
        self.spec.step_current_a
    }
}

impl LumpedRcScenario {
    /// The time constant `R·C`, with the edge's own `ε0·dx` capacitance.
    pub fn tau_s(&self) -> f64 {
        (self.spec.r_ohms as f64) * self.c_total
    }

    fn v_ss(&self) -> f64 {
        (self.spec.r_ohms as f64) * (self.spec.step_current_a as f64)
    }
}

/// The RC edge charged by a current step.
pub struct LumpedRc;

pub static RC_STEP: Variant<LumpedRc> = Variant {
    slug: "lumped/rc_step",
    label: "Lumped RC Step (Ohm's Law)",
    brief: "Lumped RC step response: Ohm's law & τ = RC",
    spec: LumpedRcSpec::default,
};

/// What the RC edge's voltage did.
#[derive(Clone, Debug)]
pub struct LumpedRcMeasured {
    /// Error of the voltage at `t = τ` against `R·I·(1 - 1/e)` (%).
    pub rise_error_pct: f64,
    /// Error of the last voltage against `R·I` (%).
    pub steady_state_error_pct: f64,
    pub v_at_tau: f64,
    pub v_last: f64,
    /// Samples recorded.
    pub samples: usize,
}

/// Steps in one time constant.
fn steps_per_tau(run: &LumpedRcScenario, dt: f64) -> usize {
    (run.tau_s() / dt).round().max(1.0) as usize
}

impl ScenarioFamily for LumpedRc {
    type Spec = LumpedRcSpec;
    type Run = LumpedRcScenario;
    type Measured = LumpedRcMeasured;

    const NAMESPACE: &'static str = "lumped";
    const CATEGORY: &'static str = "5. Lumped Elements & Loads";
    const DESCRIPTION: &'static str = "Isolated lumped parallel RC edge driven by a constant current step validating V(t) = R·I·(1 - exp(-t/RC)).";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<LumpedRc>; 1] = [&RC_STEP];
        &VARIANTS
    }

    fn title(_spec: &LumpedRcSpec) -> String {
        "Lumped RC Step Response (Ohm's Law)".to_owned()
    }

    fn build(spec: &LumpedRcSpec, stream: GpuStream) -> Result<(Simulation, LumpedRcScenario), String> {
        LumpedRcScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let run = cx.run;
        vec![
            InfoRow::new(
                "R / C",
                format!("{:.1} Ω || {:.2} pF", run.spec.r_ohms, run.c_total * 1e12),
            ),
            InfoRow::new("Time constant τ", format!("{:.2} ps", run.tau_s() * 1e12)),
            InfoRow::new("Steady-state V_ss", format!("{:.2} V", run.v_ss())),
        ]
    }

    fn expectations(_spec: &LumpedRcSpec) -> Vec<Expect<LumpedRcMeasured>> {
        vec![
            Expect::below("Rise at t = τ (error)", |m: &LumpedRcMeasured| m.rise_error_pct, 3.0)
                .digits(2)
                .unit("%"),
            Expect::below("Steady-state Ohm's law (error)", |m: &LumpedRcMeasured| m.steady_state_error_pct, 0.1)
                .digits(3)
                .unit("%"),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<LumpedRcMeasured, Pending> {
        let (run, dt) = (cx.run, cx.dt);
        let hist = run.probe.history();
        let n = hist.len();
        let k_tau = steps_per_tau(run, dt);
        if n < k_tau {
            return Err(Pending(format!("Charging the RC edge ({n} / {k_tau} steps to τ)...")));
        }
        let v_ss = run.v_ss();
        let rel_pct = |v: f64, want: f64| 100.0 * (v - want).abs() / want.abs().max(1e-12);
        let v_at_tau = hist[k_tau - 1].value as f64;
        let v_want = v_ss * (1.0 - (-((k_tau as f64) * dt) / run.tau_s()).exp());
        let v_last = hist[n - 1].value as f64;
        Ok(LumpedRcMeasured {
            rise_error_pct: rel_pct(v_at_tau, v_want),
            steady_state_error_pct: rel_pct(v_last, v_ss),
            v_at_tau,
            v_last,
            samples: n,
        })
    }

    /// Steady state counts after eight time constants.
    fn settled(cx: Cx<'_, Self>, m: &LumpedRcMeasured) -> bool {
        m.samples >= 8 * steps_per_tau(cx.run, cx.dt)
    }

    fn plots(cx: Cx<'_, Self>, _measured: Option<&LumpedRcMeasured>) -> Vec<PlotData> {
        let (run, dt) = (cx.run, cx.dt);
        let (v_ss, tau) = (run.v_ss(), run.tau_s());
        let hist = run.probe.history();
        let t_ps = |t: usize| ((t + 1) as f64) * dt;
        vec![PlotData {
            title: "Lumped RC Voltage: FDTD vs Analytical".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![
                PlotSeries::solid(
                    "FDTD V(t)",
                    hist.iter()
                        .enumerate()
                        .map(|(t, s)| [t_ps(t) * 1e12, s.value as f64])
                        .collect(),
                ),
                PlotSeries::dashed(
                    "R·I·(1 - e^-t/τ)",
                    (0..hist.len())
                        .map(|t| [t_ps(t) * 1e12, v_ss * (1.0 - (-t_ps(t) / tau).exp())])
                        .collect(),
                ),
            ],
        }]
    }

    fn summary(cx: Cx<'_, Self>, m: &LumpedRcMeasured) -> String {
        format!(
            "Lumped RC ({} steps, τ={:.1} ps, V(τ)={:.3} V, V_last={:.3} V)",
            m.samples,
            cx.run.tau_s() * 1e12,
            m.v_at_tau,
            m.v_last
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut LumpedRcSpec, ui: &mut egui::Ui) {
        egui::Grid::new("cfg:rc").num_columns(2).show(ui, |ui| {
            ui.label("Resistance (Ω)");
            ui.add(
                egui::DragValue::new(&mut spec.r_ohms)
                    .speed(1.0)
                    .range(1.0..=10000.0),
            );
            ui.end_row();

            ui.label("Capacitance (pF)");
            let mut pf = spec.c_farads * 1e12;
            if ui
                .add(
                    egui::DragValue::new(&mut pf)
                        .speed(0.1)
                        .range(0.05..=1000.0),
                )
                .changed()
            {
                spec.c_farads = pf * 1e-12;
            }
            ui.end_row();

            ui.label("Step Current (A)");
            ui.add(
                egui::DragValue::new(&mut spec.step_current_a)
                    .speed(0.1)
                    .range(0.01..=100.0),
            );
            ui.end_row();
        });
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
    sources: Vec<SourceHandle>,
    probe: ProbeHandle,
    c_total: f64,
}

impl LumpedLcScenario {
    pub fn build(stream: GpuStream, spec: LumpedLcSpec) -> Result<(Simulation, Self), String> {
        let size = Vector3::new(6, 6, 6);
        let dx = spec.cell_size_m;
        let mut setup = DiscreteScene::uniform(size, Vector3::new(dx, dx, dx))?;
        setup.mu_r.fill(1e12);

        let pos = Vector3::new(3, 3, 3);
        setup.add_lumped_element(LumpedElement::parallel_rlc(
            Axis3D::Z,
            pos,
            Vector3::new(1, 1, 1),
            None,
            Some(spec.c_farads),
            Some(spec.l_henries),
        ))?;

        let mut sim = setup.bake_simulation(stream)?;
        let src = sim.add_source(SourceSpec::new(
            "lc_impulse",
            pos,
            Vector3::new(1, 1, 1),
            Axis3D::Z,
            0.0,
        ))?;
        let probe = sim.add_probe(ProbeSpec::point(
            "v_lc",
            FieldComponent::Voltage(Axis3D::Z),
            pos,
        ))?;
        let c_total = (spec.c_farads as f64) + (EPSILON_0 as f64) * (dx as f64);

        Ok((
            sim,
            Self {
                spec,
                sources: vec![src],
                probe,
                c_total,
            },
        ))
    }
}

impl LiveRun for LumpedLcScenario {
    fn suggested_z_slice(&self) -> usize {
        3
    }

    fn recommended_steps(&self) -> usize {
        1024
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![&self.probe]
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        if step == 0 { 1.0 } else { 0.0 }
    }
}

impl LumpedLcScenario {
    /// `1 / (2π√(L·C))`, with the edge's own `ε0·dx` capacitance.
    pub fn f0_hz(&self) -> f64 {
        1.0 / (2.0 * PI * ((self.spec.l_henries as f64) * self.c_total).sqrt())
    }
}

/// The LC tank rung by an impulse.
pub struct LumpedLc;

pub static LC_RESONATOR: Variant<LumpedLc> = Variant {
    slug: "lumped/lc_resonator",
    label: "Lumped LC Resonator",
    brief: "Lossless parallel LC oscillator: f0 = 1/(2π√LC)",
    spec: LumpedLcSpec::default,
};

/// The tank's ringing frequency.
#[derive(Clone, Debug)]
pub struct LumpedLcMeasured {
    pub f0_hz: f64,
    /// Error against `1/(2π√LC)` (%).
    pub f0_error_pct: f64,
    /// Rising zero crossings counted.
    pub crossings: usize,
    pub samples: usize,
}

/// Rising zero crossings of `v`, interpolated, in samples.
fn rising_crossings(v: &[f64]) -> Vec<f64> {
    v.windows(2)
        .enumerate()
        .filter(|(_, w)| w[0] <= 0.0 && w[1] > 0.0)
        .map(|(t, w)| t as f64 + (-w[0] / (w[1] - w[0])))
        .collect()
}

impl ScenarioFamily for LumpedLc {
    type Spec = LumpedLcSpec;
    type Run = LumpedLcScenario;
    type Measured = LumpedLcMeasured;

    const NAMESPACE: &'static str = "lumped";
    const CATEGORY: &'static str = "5. Lumped Elements & Loads";
    const DESCRIPTION: &'static str = "Lossless parallel lumped LC tank driven by an impulse validating symplectic Yee oscillation frequency.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<LumpedLc>; 1] = [&LC_RESONATOR];
        &VARIANTS
    }

    fn title(_spec: &LumpedLcSpec) -> String {
        "Lumped LC Resonator (f0 = 1/2π√LC)".to_owned()
    }

    fn build(spec: &LumpedLcSpec, stream: GpuStream) -> Result<(Simulation, LumpedLcScenario), String> {
        LumpedLcScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let run = cx.run;
        let f0 = run.f0_hz();
        vec![
            InfoRow::new(
                "L / C",
                format!(
                    "{:.2} nH || {:.3} pF",
                    (run.spec.l_henries as f64) * 1e9,
                    run.c_total * 1e12
                ),
            ),
            InfoRow::new("Expected f0", format!("{:.4} GHz", f0 * 1e-9)),
            InfoRow::new("Period T0", format!("{:.1} ps", 1e12 / f0)),
        ]
    }

    fn expectations(_spec: &LumpedLcSpec) -> Vec<Expect<LumpedLcMeasured>> {
        vec![
            Expect::below("Resonant frequency f0 (error)", |m: &LumpedLcMeasured| m.f0_error_pct, 1.0)
                .digits(3)
                .unit("%"),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<LumpedLcMeasured, Pending> {
        let v: Vec<f64> = cx.run.probe.history().iter().map(|s| s.value as f64).collect();
        let crossings = rising_crossings(&v);
        if crossings.len() < 3 {
            return Err(Pending(format!(
                "Lumped LC oscillator ({} steps, {} cycles)",
                v.len(),
                crossings.len()
            )));
        }
        let period_steps = (crossings[crossings.len() - 1] - crossings[0]) / ((crossings.len() - 1) as f64);
        let f0_hz = 1.0 / (period_steps * cx.dt);
        let f0_want = cx.run.f0_hz();
        Ok(LumpedLcMeasured {
            f0_hz,
            f0_error_pct: 100.0 * (f0_hz - f0_want).abs() / f0_want,
            crossings: crossings.len(),
            samples: v.len(),
        })
    }

    fn plots(cx: Cx<'_, Self>, _measured: Option<&LumpedLcMeasured>) -> Vec<PlotData> {
        let (run, dt) = (cx.run, cx.dt);
        let f0 = run.f0_hz();
        let v: Vec<f64> = run.probe.history().iter().map(|s| s.value as f64).collect();
        let v0 = v.first().copied().unwrap_or(0.0);
        let t_s = |t: usize| (t as f64) * dt;
        vec![PlotData {
            title: "Parallel LC Ringing: FDTD vs cos(2π f0 t)".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![
                PlotSeries::solid(
                    "FDTD V(t)",
                    v.iter().enumerate().map(|(t, &x)| [t_s(t) * 1e12, x]).collect(),
                ),
                PlotSeries::dashed(
                    "Ideal cos(2π f0 t)",
                    (0..v.len())
                        .map(|t| [t_s(t) * 1e12, v0 * (2.0 * PI * f0 * t_s(t)).cos()])
                        .collect(),
                ),
            ],
        }]
    }

    fn summary(_cx: Cx<'_, Self>, m: &LumpedLcMeasured) -> String {
        format!(
            "Lumped LC oscillator ({} steps, {} cycles, f0={:.4} GHz)",
            m.samples,
            m.crossings,
            m.f0_hz * 1e-9
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut LumpedLcSpec, ui: &mut egui::Ui) {
        egui::Grid::new("cfg:lc").num_columns(2).show(ui, |ui| {
            ui.label("Inductance (nH)");
            let mut nh = spec.l_henries * 1e9;
            if ui
                .add(egui::DragValue::new(&mut nh).speed(0.1).range(0.1..=1000.0))
                .changed()
            {
                spec.l_henries = nh * 1e-9;
            }
            ui.end_row();

            ui.label("Capacitance (pF)");
            let mut pf = spec.c_farads * 1e12;
            if ui
                .add(egui::DragValue::new(&mut pf).speed(0.1).range(0.1..=1000.0))
                .changed()
            {
                spec.c_farads = pf * 1e-12;
            }
            ui.end_row();
        });
    }
}
