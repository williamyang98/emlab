//! Zero-thickness 2D PEC microstrip terminated by a lumped resistor (50 Ω matched, 150 Ω
//! mismatched) or PEC short, driven from a matched 50 Ω lumped source port.

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, LinePort, LinePortId, Material, MeshReport, Mesher, Shape, SourceId,
    grid::FR4_EPSILON_R,
    probes::{PortProbe, ProbeHandle},
    runner::{DiscreteScene, SourceHandle},
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

#[cfg(feature = "ui")]
use crate::family::TabCx;
use crate::line_mesh::{LineFeatures, line_mesher};
use crate::materials::substrate;
use crate::{
    ComparedWith, CompiledScene, steps_for,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{InfoRow, PlotData, PlotSeries},
    rf_math::{
        Complex64, bipolar_gaussian_pulse_timed, compute_port_spectrum, median,
        microstrip_hammerstad_jensen,
    },
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LumpedLoadKind {
    /// Infinite line extending into +x CPML (used as matched reference).
    InfiniteCpml,
    /// Lumped resistor `r_ohms` terminating trace to ground at the line end.
    Resistor(f32),
    /// PEC short terminating trace to ground at the line end.
    PecShort,
}

impl LumpedLoadKind {
    pub fn label(&self) -> String {
        match *self {
            Self::InfiniteCpml => "Infinite CPML (Ref)".to_owned(),
            Self::Resistor(r) => format!("{r:.0} Ω Lumped Load"),
            Self::PecShort => "PEC Short Load".to_owned(),
        }
    }

    pub fn expected_gamma_mag(&self, z0: f64) -> f64 {
        match *self {
            Self::InfiniteCpml => 0.0,
            Self::Resistor(r) => ((r as f64) - z0).abs() / ((r as f64) + z0),
            Self::PecShort => 1.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LumpedLoadSpec {
    /// Trace width (m).
    pub trace_width_m: f64,
    /// Substrate height (m).
    pub substrate_height_m: f64,
    pub epsilon_r: f32,
    pub source_ohms: f32,
    pub load: LumpedLoadKind,
    /// Highest frequency the launch pulse excites (Hz). The reflection is read over
    /// `0.04..0.14 f_max`.
    pub f_max_hz: f64,
    /// Cell width at the trace and through the substrate under it (m); elsewhere the cells are
    /// graded coarser (see [`crate::line_mesh`]).
    pub resolution_m: f64,
}

impl LumpedLoadSpec {
    /// Simulated time the workbench runs (seconds), whatever the mesh's time step.
    pub const RUN_DURATION_S: f64 = 0.35e-9;

    pub fn matched_50ohm() -> Self {
        Self {
            trace_width_m: 1.6e-3,
            substrate_height_m: 0.8e-3,
            epsilon_r: FR4_EPSILON_R,
            source_ohms: 50.0,
            load: LumpedLoadKind::Resistor(50.0),
            f_max_hz: 70e9,
            resolution_m: 0.2e-3,
        }
    }

    pub fn mismatched_150ohm() -> Self {
        Self {
            load: LumpedLoadKind::Resistor(150.0),
            ..Self::matched_50ohm()
        }
    }

    pub fn pec_short() -> Self {
        Self {
            load: LumpedLoadKind::PecShort,
            ..Self::matched_50ohm()
        }
    }

    pub fn infinite_ref() -> Self {
        Self {
            load: LumpedLoadKind::InfiniteCpml,
            ..Self::matched_50ohm()
        }
    }
}

/// The lumped-load line declared in metres, with the ids of what the scenario drives and reads.
pub struct LumpedLoadGeometry {
    pub scene: ContinuousScene,
    /// The `Z`-directed launch source across the substrate under the trace's start.
    pub launch: SourceId,
    /// The measurement plane between the launch and the load.
    pub port1: LinePortId,
}

pub struct LumpedLoadScenario {
    pub spec: LumpedLoadSpec,
    sources: Vec<SourceHandle>,
    pub port1: PortProbe,
    pub z0_hj: f64,
    pub f_max_hz: f64,
    pulse: Vec<f32>,
    dt: f64,
    sub_z_mid: usize,
}

impl LumpedLoadSpec {
    /// Launch plane from the board's `-x` edge.
    const LAUNCH_X_M: f64 = 0.8e-3;
    /// Measurement plane from the launch.
    const PORT_FROM_LAUNCH_M: f64 = 3.2e-3;
    /// Termination from the measurement plane.
    const LOAD_FROM_PORT_M: f64 = 4.8e-3;
    /// Board beyond the measurement plane; the board runs into the `+x` PML.
    const BOARD_PAST_PORT_M: f64 = 6.4e-3;
    /// Substrate either side of the trace; the board runs into the `y` PML.
    const SIDE_MARGIN_M: f64 = 2.0e-3;
    const AIR_BELOW_M: f64 = 0.4e-3;
    const AIR_ABOVE_M: f64 = 2.4e-3;

    fn port_x(&self) -> f64 {
        Self::LAUNCH_X_M + Self::PORT_FROM_LAUNCH_M
    }

    fn board(&self) -> [f64; 3] {
        [
            self.port_x() + Self::BOARD_PAST_PORT_M,
            self.trace_width_m + 2.0 * Self::SIDE_MARGIN_M,
            self.substrate_height_m,
        ]
    }

    /// The edges across the substrate under the trace at `x`, from the ground to the trace.
    fn gap_at(&self, x: f64) -> Aabb {
        let y0 = Self::SIDE_MARGIN_M;
        Aabb::cuboid(
            [x, y0, 0.0],
            [x, y0 + self.trace_width_m, self.substrate_height_m],
        )
    }

    /// The line in metres: a substrate on a zero-thickness PEC ground, both running to the board
    /// edges and on through the PML, a zero-thickness PEC trace from the launch to the
    /// termination (or into the `+x` PML for the infinite reference), the launch source with
    /// its matched resistor, the termination, and the measurement plane.
    pub fn geometry(&self) -> LumpedLoadGeometry {
        let [lx, ly, h] = self.board();
        let mut scene = ContinuousScene::new();
        let id = scene.add(
            substrate(self.epsilon_r),
            Shape::cuboid([0.0; 3], [lx, ly, h]),
        );
        scene.label(id, "substrate");
        let ground = scene.add(Material::pec(), Shape::sheet_xy(0.0, (0.0, lx), (0.0, ly)));
        scene.label(ground, "ground");
        let load_x = self.port_x() + Self::LOAD_FROM_PORT_M;
        let trace_end = match self.load {
            LumpedLoadKind::InfiniteCpml => lx,
            LumpedLoadKind::Resistor(_) | LumpedLoadKind::PecShort => load_x,
        };
        let y0 = Self::SIDE_MARGIN_M;
        let trace = scene.add(
            Material::pec(),
            Shape::sheet_xy(
                h,
                (Self::LAUNCH_X_M, trace_end),
                (y0, y0 + self.trace_width_m),
            ),
        );
        scene.label(trace, "trace");

        // Matched source resistor in parallel with the launch source.
        let launch_gap = self.gap_at(Self::LAUNCH_X_M);
        let launch = scene.add_source(launch_gap, Axis3D::Z);
        scene.label(launch, "port1_launch");
        let id = scene.add_resistor(launch_gap, Axis3D::Z, self.source_ohms);
        scene.label(id, "source_resistor");

        let termination = match self.load {
            LumpedLoadKind::InfiniteCpml => None,
            LumpedLoadKind::Resistor(r) => {
                Some(scene.add_resistor(self.gap_at(load_x), Axis3D::Z, r))
            }
            LumpedLoadKind::PecShort => Some(scene.add_short(self.gap_at(load_x), Axis3D::Z)),
        };
        if let Some(id) = termination {
            scene.label(id, "termination");
        }

        let port1 = scene.add_line_port(LinePort::new(Axis3D::X, self.port_x(), trace, ground));
        scene.label(port1, "port1");
        LumpedLoadGeometry {
            scene,
            launch,
            port1,
        }
    }

    /// `resolution_m` cells at the trace, the launch, and the termination and graded cells
    /// elsewhere ([`line_mesher`]), the board running into the PML in `x` and `y`, and air below
    /// and above it in `z`.
    pub fn mesher(&self) -> Mesher {
        let h = self.substrate_height_m;
        let y0 = Self::SIDE_MARGIN_M;
        let trace = [(y0, y0 + self.trace_width_m)];
        let load_x = self.port_x() + Self::LOAD_FROM_PORT_M;
        let along: &[f64] = match self.load {
            LumpedLoadKind::InfiniteCpml => &[Self::LAUNCH_X_M],
            LumpedLoadKind::Resistor(_) | LumpedLoadKind::PecShort => &[Self::LAUNCH_X_M, load_x],
        };
        let features = LineFeatures {
            stack_z: (0.0, h),
            traces_y: &trace,
            along_x: along,
            reach_m: h,
        };
        line_mesher(self.f_max_hz, self.epsilon_r, self.resolution_m, &features)
            .pml(10)
            .pml_axis(Axis3D::Z, 8)
            .padding_axis(Axis3D::Z, Self::AIR_BELOW_M, Self::AIR_ABOVE_M)
    }

    /// The geometry, meshed.
    pub fn compile(&self) -> Result<(LumpedLoadGeometry, DiscreteScene, MeshReport), String> {
        let geom = self.geometry();
        let (discrete, report) = self.mesher().mesh(&geom.scene)?;
        Ok((geom, discrete, report))
    }
}

impl LumpedLoadScenario {
    pub fn build(stream: GpuStream, spec: LumpedLoadSpec) -> Result<(Simulation, Self), String> {
        let (geom, discrete, report) = spec.compile()?;
        let sim = discrete.bake_simulation(stream)?;
        let dt = sim.dt();
        let src = sim
            .source(geom.launch)
            .ok_or("launch source was not baked")?;
        let port1 = sim
            .line_port(geom.port1)
            .ok_or("port1 was not baked")?
            .clone();

        let f_max_hz = spec.f_max_hz;
        let pulse = bipolar_gaussian_pulse_timed(dt, f_max_hz);
        let z0_hj = spec.z0_hj()?;
        let sub_z_mid = report
            .grid
            .cell_at(Vector3::new(
                spec.port_x(),
                LumpedLoadSpec::SIDE_MARGIN_M,
                0.5 * spec.substrate_height_m,
            ))?
            .z;

        Ok((
            sim,
            Self {
                spec,
                sources: vec![src],
                port1,
                z0_hj,
                f_max_hz,
                pulse,
                dt,
                sub_z_mid,
            },
        ))
    }

    pub fn pulse_waveform(&self) -> &[f32] {
        &self.pulse
    }

    /// Computes median `|Gamma|` across `0.04..0.14 f_max` referenced to a supplied discrete
    /// line impedance spectrum `z0_line` (or `self.z0_hj` if `None`).
    pub fn compute_reflection_spectrum(
        &self,
        dt: f64,
        z0_ref_spectrum: Option<&[Complex64]>,
        min_nfft: usize,
    ) -> (Vec<f64>, Vec<f64>, f64) {
        let (v, i) = self.port1.extract_vi_from_history();
        let (freqs, v_f, i_f) = compute_port_spectrum(&v, &i, dt, 1, min_nfft);
        let mut gamma_mag = Vec::with_capacity(freqs.len());
        let mut band_vals = Vec::new();
        let f_lo = 0.04 * self.f_max_hz;
        let f_hi = 0.14 * self.f_max_hz;

        for k in 0..freqs.len() {
            let z_line = z0_ref_spectrum
                .and_then(|s| s.get(k).copied())
                .unwrap_or(Complex64::new(self.z0_hj, 0.0));
            let a = v_f[k] + z_line * i_f[k];
            let b = v_f[k] - z_line * i_f[k];
            let g = if a.norm() > 1e-30 {
                (b / a).norm()
            } else {
                0.0
            };
            gamma_mag.push(g);
            if freqs[k] >= f_lo && freqs[k] <= f_hi {
                band_vals.push(g);
            }
        }
        (freqs, gamma_mag, median(&band_vals))
    }
}

impl LiveRun for LumpedLoadScenario {
    fn pulse_duration_s(&self, dt: f64) -> Option<f64> {
        Some(self.pulse.len() as f64 * dt)
    }

    fn suggested_z_slice(&self) -> usize {
        self.sub_z_mid
    }

    fn recommended_steps(&self) -> usize {
        steps_for(LumpedLoadSpec::RUN_DURATION_S, self.dt)
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![&self.port1.v_probe, &self.port1.i_probe]
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        self.pulse.get(step).copied().unwrap_or(0.0)
    }
}

// ---------------------------------------------------------------------------------------------
// The family: its variants, what it measures and expects, its plots, bench tier and UI.
// ---------------------------------------------------------------------------------------------

/// The lumped-load line, terminated in a resistor, a short or the PML.
pub struct LumpedLoad;

pub static MATCHED_50OHM: Variant<LumpedLoad> = Variant {
    slug: "lumped/load_50ohm",
    label: "Lumped Load: 50 Ω Matched",
    brief: "50 Ω lumped matched load on a 50 Ω PEC line",
    spec: LumpedLoadSpec::matched_50ohm,
};

pub static MISMATCHED_150OHM: Variant<LumpedLoad> = Variant {
    slug: "lumped/load_150ohm",
    label: "Lumped Load: 150 Ω Mismatched",
    brief: "150 Ω lumped mismatched load",
    spec: LumpedLoadSpec::mismatched_150ohm,
};

pub static PEC_SHORT: Variant<LumpedLoad> = Variant {
    slug: "lumped/load_pec_short",
    label: "Lumped Load: PEC Short",
    brief: "PEC short termination",
    spec: LumpedLoadSpec::pec_short,
};

/// Probe samples needed before the load's reflection has come back to the port.
const MIN_SAMPLES: usize = 300;

/// What a lumped-load run measured at port 1.
#[derive(Clone, Debug)]
pub struct LumpedLoadMeasured {
    /// Median `|Γ|` over `0.04..0.14 f_max`, referenced to Hammerstad-Jensen's `Z0`.
    pub gamma_median: f64,
    /// `[GHz, |Γ|]` over `0.04..0.25 f_max`.
    pub gamma_f: Vec<[f64; 2]>,
    pub samples: usize,
}

impl LumpedLoadSpec {
    /// The line's Hammerstad-Jensen `Z0` for a zero-thickness trace.
    pub fn z0_hj(&self) -> Result<f64, String> {
        Ok(microstrip_hammerstad_jensen(
            self.trace_width_m,
            self.substrate_height_m,
            self.epsilon_r as f64,
            0.0,
        )?
        .z0_ohms)
    }

    /// `|Γ|` the load should reflect on the Hammerstad-Jensen line.
    pub fn expected_gamma(&self) -> f64 {
        self.load
            .expected_gamma_mag(self.z0_hj().unwrap_or(f64::NAN))
    }
}

impl ScenarioFamily for LumpedLoad {
    type Spec = LumpedLoadSpec;
    type Run = LumpedLoadScenario;
    type Measured = LumpedLoadMeasured;

    const NAMESPACE: &'static str = "lumped";
    const CATEGORY: &'static str = "5. Lumped Elements & Loads";
    const DESCRIPTION: &'static str = "Zero-thickness 50 Ω PEC microstrip driven from a 50 Ω lumped source port and terminated in a lumped resistor or PEC short.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<LumpedLoad>; 3] = [&MATCHED_50OHM, &MISMATCHED_150OHM, &PEC_SHORT];
        &VARIANTS
    }

    fn title(spec: &LumpedLoadSpec) -> String {
        format!("Lumped Termination: {}", spec.load.label())
    }

    fn compile_scene(spec: &LumpedLoadSpec) -> Option<Result<CompiledScene, String>> {
        Some(
            spec.compile()
                .map(|(geom, discrete, report)| (geom.scene, discrete, report)),
        )
    }

    fn build(
        spec: &LumpedLoadSpec,
        stream: GpuStream,
    ) -> Result<(Simulation, LumpedLoadScenario), String> {
        LumpedLoadScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, run) = (cx.spec, cx.run);
        vec![
            InfoRow::new(
                "Source port",
                format!("{:.0} Ω lumped Norton port", spec.source_ohms),
            ),
            InfoRow::new("Termination", spec.load.label()),
            InfoRow::new("Line Z0 (HJ t=0)", format!("{:.2} Ω", run.z0_hj)),
            InfoRow::new("Expected |Γ|", format!("{:.3}", spec.expected_gamma())),
        ]
    }

    fn expectations(spec: &LumpedLoadSpec) -> Vec<Expect<LumpedLoadMeasured>> {
        const NAME: &str = "Reflection |Γ| (band median)";
        let gamma = |m: &LumpedLoadMeasured| m.gamma_median;
        let expected = spec.expected_gamma();
        let check = match spec.load {
            LumpedLoadKind::InfiniteCpml => Expect::below(NAME, gamma, 0.15),
            LumpedLoadKind::Resistor(r) if (r - 50.0).abs() < 1.0 => {
                Expect::below(NAME, gamma, 0.15)
            }
            LumpedLoadKind::PecShort => Expect::above(NAME, gamma, 0.90),
            LumpedLoadKind::Resistor(_) => Expect::near(NAME, gamma, expected, 0.08),
        };
        vec![check.reference(expected)]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<LumpedLoadMeasured, Pending> {
        let (run, dt) = (cx.run, cx.dt);
        let samples = run.port1.extract_vi_from_history().0.len();
        if samples < MIN_SAMPLES {
            return Err(Pending(format!(
                "Waiting for load reflection ({samples} / {MIN_SAMPLES} steps)..."
            )));
        }
        let (freqs, gamma_mag, gamma_median) = run.compute_reflection_spectrum(dt, None, 4096);
        let (f_lo, f_hi) = (0.04 * run.f_max_hz, 0.25 * run.f_max_hz);
        let gamma_f = freqs
            .iter()
            .zip(&gamma_mag)
            .filter(|&(&f, _)| f >= f_lo && f <= f_hi)
            .map(|(&f, &g)| [f * 1e-9, g])
            .collect();
        Ok(LumpedLoadMeasured {
            gamma_median,
            gamma_f,
            samples,
        })
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&LumpedLoadMeasured>) -> Vec<PlotData> {
        let (spec, run, dt) = (cx.spec, cx.run, cx.dt);
        let (v, i) = run.port1.extract_vi_from_history();
        let t_ps = |t: usize| (t as f64) * dt * 1e12;
        let mut plots = vec![PlotData {
            title: "Port 1 Incident + Reflected Waveforms".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Volts (V1, I1·Z0)".to_owned(),
            series: vec![
                PlotSeries::solid(
                    "V1(t)",
                    v.iter().enumerate().map(|(t, &x)| [t_ps(t), x]).collect(),
                ),
                PlotSeries::dashed(
                    "I1(t)·Z0",
                    i.iter()
                        .enumerate()
                        .map(|(t, &x)| [t_ps(t), x * run.z0_hj])
                        .collect(),
                ),
            ],
        }];
        if let Some(m) = measured {
            let expected = spec.expected_gamma();
            plots.push(PlotData {
                title: "Port 1 Reflection Coefficient |Γ(f)|".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "|Γ|".to_owned(),
                series: vec![
                    PlotSeries::solid("FDTD |Γ(f)|", m.gamma_f.clone()),
                    PlotSeries::dashed(
                        "Analytical |(Z_L-Z0)/(Z_L+Z0)|",
                        m.gamma_f.iter().map(|&[f, _]| [f, expected]).collect(),
                    ),
                ],
            });
        }
        plots
    }

    fn summary(cx: Cx<'_, Self>, m: &LumpedLoadMeasured) -> String {
        format!(
            "{}: |Γ|={:.3} vs {:.3} ({} steps)",
            cx.spec.load.label(),
            m.gamma_median,
            cx.spec.expected_gamma(),
            m.samples
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut LumpedLoadSpec, ui: &mut egui::Ui) {
        view::edit(spec, ui);
    }

    #[cfg(feature = "ui")]
    const TAB: Option<&'static str> = Some("Load reflection");

    #[cfg(feature = "ui")]
    fn tab_ui(cx: TabCx<'_, Self>, ui: &mut egui::Ui) {
        view::tab(cx, ui);
    }
}

#[cfg(feature = "ui")]
mod view {
    use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints, Points};

    use super::{LumpedLoad, LumpedLoadKind, LumpedLoadSpec};
    use crate::family::TabCx;

    /// The termination presets the editor offers.
    const PRESETS: [(&str, LumpedLoadKind); 4] = [
        ("50 Ω Matched", LumpedLoadKind::Resistor(50.0)),
        ("150 Ω Mismatched", LumpedLoadKind::Resistor(150.0)),
        ("PEC Short", LumpedLoadKind::PecShort),
        ("Infinite CPML Ref", LumpedLoadKind::InfiniteCpml),
    ];

    /// Largest load the reflection chart spans (Ω).
    const CHART_MAX_OHMS: f64 = 500.0;

    pub(super) fn edit(spec: &mut LumpedLoadSpec, ui: &mut egui::Ui) {
        egui::Grid::new("cfg:lumped_load")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Load type");
                egui::ComboBox::from_id_salt("cfg:lumped_load:kind")
                    .selected_text(spec.load.label())
                    .show_ui(ui, |ui| {
                        for (label, kind) in PRESETS {
                            if ui.selectable_label(spec.load == kind, label).clicked() {
                                spec.load = kind;
                            }
                        }
                    });
                ui.end_row();

                if let LumpedLoadKind::Resistor(ref mut r) = spec.load {
                    ui.label("Load R (Ω)");
                    ui.add(egui::DragValue::new(r).speed(1.0).range(1.0..=5000.0));
                    ui.end_row();
                }

                ui.label("Source R (Ω)");
                ui.add(
                    egui::DragValue::new(&mut spec.source_ohms)
                        .speed(1.0)
                        .range(1.0..=1000.0),
                );
                ui.end_row();

                ui.label("Trace width (mm)");
                let mut w_mm = spec.trace_width_m * 1e3;
                if ui
                    .add(egui::DragValue::new(&mut w_mm).speed(0.05).range(0.4..=4.8))
                    .changed()
                {
                    spec.trace_width_m = w_mm * 1e-3;
                }
                ui.end_row();
            });
    }

    /// The load's resistance on the chart: a short is 0 Ω; the PML has none.
    fn chart_ohms(load: LumpedLoadKind) -> Option<f64> {
        match load {
            LumpedLoadKind::Resistor(r) => Some(r as f64),
            LumpedLoadKind::PecShort => Some(0.0),
            LumpedLoadKind::InfiniteCpml => None,
        }
    }

    /// `|Γ|` against load resistance on this line, the active load's theory and measurement, and
    /// the draft's load. Clicking the chart sets the draft's load resistance.
    pub(super) fn tab(cx: TabCx<'_, LumpedLoad>, ui: &mut egui::Ui) {
        let z0 = cx.run.z0_hj;
        ui.horizontal(|ui| {
            ui.strong(cx.spec.load.label());
            ui.weak(format!("on a {z0:.1} Ω line"));
            if let Some(m) = cx.measured {
                ui.separator();
                ui.label(format!(
                    "measured |Γ| = {:.3}, theory {:.3}",
                    m.gamma_median,
                    cx.spec.expected_gamma()
                ));
            }
        });
        ui.weak("Click the chart to set the draft's load resistance, then Bake & Apply.");

        let theory: Vec<[f64; 2]> = (0..=250)
            .map(|k| {
                let r = CHART_MAX_OHMS * k as f64 / 250.0;
                [r, ((r - z0) / (r + z0)).abs()]
            })
            .collect();
        let active = chart_ohms(cx.spec.load);
        let draft_r = cx.draft.as_ref().and_then(|d| chart_ohms(d.load));
        let response = Plot::new("lumped_load:gamma_vs_r")
            .legend(Legend::default())
            .x_axis_label("Load R (Ω)")
            .y_axis_label("|Γ|")
            .include_y(0.0)
            .include_y(1.0)
            .allow_drag(false)
            .show(ui, |plot| {
                plot.line(
                    Line::new("|(R−Z0)/(R+Z0)|", PlotPoints::from(theory))
                        .style(LineStyle::dashed_dense()),
                );
                if let Some(r) = active {
                    let g = cx.spec.expected_gamma();
                    plot.points(
                        Points::new("Theory (active)", PlotPoints::from(vec![[r, g]])).radius(4.0),
                    );
                    if let Some(m) = cx.measured {
                        plot.points(
                            Points::new("Measured", PlotPoints::from(vec![[r, m.gamma_median]]))
                                .radius(5.0)
                                .filled(true),
                        );
                    }
                }
                if let Some(r) = draft_r.filter(|&r| Some(r) != active) {
                    plot.points(
                        Points::new(
                            "Draft",
                            PlotPoints::from(vec![[r, ((r - z0) / (r + z0)).abs()]]),
                        )
                        .radius(4.0)
                        .filled(false),
                    );
                }
                plot.pointer_coordinate()
            });
        let name = "Reflection over load resistance";
        response.response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, name));
        if response.response.clicked()
            && let Some(pos) = response.inner
            && let Some(draft) = cx.draft
        {
            let r = pos.x.clamp(1.0, CHART_MAX_OHMS) as f32;
            draft.load = LumpedLoadKind::Resistor(r.round());
        }
    }
}
