//! Early solver verification scenarios: free-space dipole radiation, single-ended microstrip
//! mode confinement, and differential pair antisymmetry / virtual ground.

use cgmath::Vector3;
use ec_fdtd_3d::{
    DiscreteScene, MeshReport, ScaledProbe,
    cpml::PmlConfig,
    field_component::{FieldComponent, FieldVector},
    probes::{ProbeHandle, ProbeSpec, VectorProbeHandle, VectorProbeSpec},
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::GpuStream;

use crate::{
    ComparedWith, CompiledScene,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{InfoRow, PlotData, PlotSeries},
    setups::{
        DifferentialPairConfig, DipoleConfig, MicrostripBoard, MicrostripPairGeometry,
        SingleEndedPairConfig, create_dipole,
    },
    transit_steps,
};

/// Full duration of the symmetric dipole bipolar Gaussian pulse (`step = 0..=28`, centered at
/// `step = 14`, `sigma = 3.5` so `sum(I) == 0` identically with zero residual static charge).
const DIPOLE_PULSE_STEPS: usize = 29;
/// Transit margin `k` (`1 < k << 2`) applied to `max_distance_to_cpml_m / c0` so the tail of the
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
        let energy_probe = sim.add_probe(VectorProbeSpec::interior_energy(
            "v_interior_energy",
            FieldVector::Voltage,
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

impl LiveRun for DipoleScenario {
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
}

/// A dipole radiating in free space.
pub struct Dipole;

pub static DIPOLE: Variant<Dipole> = Variant {
    slug: "core/dipole",
    label: "Free-Space Dipole (CPML)",
    brief: "3D dipole radiation & full interior CPML energy absorption",
    spec: || DipoleConfig {
        size: Vector3::new(64, 64, 32),
        cell_spacing: Vector3::new(1.0, 1.0, 1.0),
        pml: PmlConfig::uniform(8),
        source_length: 8,
        ..DipoleConfig::default()
    },
};

/// What the dipole's probes read.
#[derive(Clone, Debug)]
pub struct DipoleMeasured {
    pub peak_obs_v: f64,
    pub all_finite: bool,
    /// Interior electric energy at the last sample, relative to its peak (dB).
    pub energy_db: f64,
    pub obs: Vec<[f64; 2]>,
    pub energy: Vec<[f64; 2]>,
    pub samples: usize,
}

impl ScenarioFamily for Dipole {
    type Spec = DipoleConfig;
    type Run = DipoleScenario;
    type Measured = DipoleMeasured;

    const NAMESPACE: &'static str = "core";
    const CATEGORY: &'static str = "1. Core Verification";
    const DESCRIPTION: &'static str = "Centered dipole current source in free space verifying isotropic wave propagation, stability, and full CPML absorption.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Limits;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<Dipole>; 1] = [&DIPOLE];
        &VARIANTS
    }

    fn title(_spec: &DipoleConfig) -> String {
        "Free-Space Dipole (CPML)".to_owned()
    }

    fn build(spec: &DipoleConfig, stream: GpuStream) -> Result<(Simulation, DipoleScenario), String> {
        DipoleScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (c, run) = (cx.spec, cx.run);
        vec![
            InfoRow::new("Grid", format!("{}×{}×{}", c.size.x, c.size.y, c.size.z)),
            InfoRow::new("Spacing", format!("{:.3e} m", c.cell_spacing.x)),
            InfoRow::new("dt", format!("{:.3e} s", run.dt)),
            InfoRow::new(
                "Source len",
                format!("{} cells ({:?})", c.source_length, c.source_direction),
            ),
            InfoRow::new(
                "Max dist to CPML",
                format!(
                    "{:.2} m (k={:.2}, {} steps)",
                    run.max_distance_to_cpml_m(),
                    DIPOLE_CPML_TRANSIT_MARGIN,
                    run.recommended_steps()
                ),
            ),
            InfoRow::new(
                "CPML",
                if c.pml.is_enabled() {
                    format!(
                        "({}, {}, {}) cells",
                        c.pml.thickness.x.neg, c.pml.thickness.y.neg, c.pml.thickness.z.neg
                    )
                } else {
                    "Disabled".to_owned()
                },
            ),
        ]
    }

    /// Without a CPML nothing absorbs the wave, so only the decay check is left out.
    fn expectations(spec: &DipoleConfig) -> Vec<Expect<DipoleMeasured>> {
        let mut checks = vec![
            Expect::above("Radiation reached probe", |m: &DipoleMeasured| m.peak_obs_v, 0.0)
                .scientific(3)
                .unit("V")
                .live(),
            Expect::holds("Fields finite", |m: &DipoleMeasured| m.all_finite).live(),
        ];
        if spec.pml.is_enabled() {
            checks.push(
                Expect::below("CPML energy decay", |m: &DipoleMeasured| m.energy_db, DIPOLE_CPML_DECAY_TARGET_DB)
                    .digits(1)
                    .unit("dB"),
            );
        }
        checks
    }

    fn measure(cx: Cx<'_, Self>) -> Result<DipoleMeasured, Pending> {
        let run = cx.run;
        let obs_hist = run.obs_probe.history();
        let energy_hist = run.energy_probe.history();
        let n = obs_hist.len().min(energy_hist.len());
        if n < 10 {
            return Err(Pending(format!(
                "Collecting dipole samples ({n} / {})...",
                run.recommended_steps()
            )));
        }
        let v: Vec<f64> = obs_hist[..n].iter().map(|s| s.value as f64).collect();
        let e: Vec<f64> = energy_hist[..n]
            .iter()
            .map(|s| (s.value.x as f64) + (s.value.y as f64) + (s.value.z as f64))
            .collect();
        let peak_obs_v = v.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let peak_e = e.iter().copied().fold(0.0f64, f64::max).max(1e-30);
        let energy: Vec<[f64; 2]> = e
            .iter()
            .enumerate()
            .map(|(t, &x)| [t as f64, 10.0 * (x.max(1e-30) / peak_e).log10()])
            .collect();
        Ok(DipoleMeasured {
            peak_obs_v,
            all_finite: v.iter().chain(&e).all(|x| x.is_finite()),
            energy_db: energy.last().map_or(0.0, |p| p[1]),
            obs: v.iter().enumerate().map(|(t, &x)| [t as f64, x]).collect(),
            energy,
            samples: n,
        })
    }

    /// The decay counts once the wave has had time to reach the CPML.
    fn settled(cx: Cx<'_, Self>, _m: &DipoleMeasured) -> bool {
        cx.step >= cx.run.recommended_steps()
    }

    fn plots(_cx: Cx<'_, Self>, measured: Option<&DipoleMeasured>) -> Vec<PlotData> {
        let Some(m) = measured else {
            return Vec::new();
        };
        vec![
            PlotData {
                title: "Observation Probe Voltage".to_owned(),
                x_label: "Step".to_owned(),
                y_label: "V (V)".to_owned(),
                series: vec![PlotSeries::solid("V_obs(t)", m.obs.clone())],
            },
            PlotData {
                title: "Domain Energy Decay".to_owned(),
                x_label: "Step".to_owned(),
                y_label: "Energy (dB rel. peak)".to_owned(),
                series: vec![PlotSeries::solid("10 log10(E / E_peak)", m.energy.clone())],
            },
        ]
    }

    fn summary(_cx: Cx<'_, Self>, m: &DipoleMeasured) -> String {
        format!(
            "Dipole radiation ({} samples, peak={:.2e} V, decay={:.1} dB)",
            m.samples, m.peak_obs_v, m.energy_db
        )
    }

    #[cfg(feature = "ui")]
    fn edit(cfg: &mut DipoleConfig, ui: &mut egui::Ui) {
        use gpu_common::primitives::Axis3D;

        use crate::editors::{grid_size_spacing, pml_editor};

        grid_size_spacing(ui, "dipole", &mut cfg.size, &mut cfg.cell_spacing, false);
        egui::Grid::new("cfg:dipole").num_columns(2).show(ui, |ui| {
            ui.label("Direction");
            egui::ComboBox::from_id_salt("cfg:dipole:dir")
                .selected_text(format!("{:?}", cfg.source_direction))
                .show_ui(ui, |ui| {
                    for axis in Axis3D::ALL {
                        ui.selectable_value(&mut cfg.source_direction, axis, format!("{axis:?}"));
                    }
                });
            ui.end_row();

            ui.label("Length (cells)");
            ui.add(egui::DragValue::new(&mut cfg.source_length).range(1..=128));
            ui.end_row();

            ui.label("Amplitude (A)");
            ui.add(egui::DragValue::new(&mut cfg.source_amplitude).speed(0.05));
            ui.end_row();
        });
        pml_editor(ui, "dipole", &mut cfg.pml);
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
    /// Voltage across the substrate under the trace.
    under_probe: ScaledProbe,
    /// Voltage across the substrate one cell in from the board's edge.
    off_probe: ScaledProbe,
    line: BakedLine,
}

impl SingleEndedMicrostripScenario {
    pub fn build(
        stream: GpuStream,
        config: SingleEndedPairConfig,
    ) -> Result<(Simulation, Self), String> {
        let (geom, discrete, report) = config.compile()?;
        let (sim, line, sources, probes) = BakedLine::bake(stream, &config.board, geom, discrete, report)?;
        let [under_probe, off_probe]: [ScaledProbe; 2] =
            probes.try_into().map_err(|_| "expected two probes")?;
        Ok((
            sim,
            Self {
                config,
                dt: line.dt,
                sources,
                under_probe,
                off_probe,
                line,
            },
        ))
    }
}

/// What the line scenarios read back from their meshed board.
struct BakedLine {
    dt: f64,
    grid_size: Vector3<usize>,
    /// The cell layer at mid-substrate.
    sub_z_mid: usize,
    /// The farthest a wave travels from the launch to the end of the grid (PML included).
    max_propagation_m: f64,
}

impl BakedLine {
    #[allow(clippy::type_complexity)]
    fn bake(
        stream: GpuStream,
        board: &MicrostripBoard,
        geom: MicrostripPairGeometry,
        discrete: DiscreteScene,
        report: MeshReport,
    ) -> Result<(Simulation, Self, Vec<SourceHandle>, Vec<ScaledProbe>), String> {
        let sim = discrete.bake_simulation(stream)?;
        let sources = geom
            .launches
            .iter()
            .map(|&id| sim.source(id).ok_or("a launch was not baked"))
            .collect::<Result<Vec<_>, _>>()?;
        let probes = geom
            .probes
            .iter()
            .map(|&id| sim.probe(id).cloned().ok_or("a probe was not baked"))
            .collect::<Result<Vec<_>, _>>()?;
        let grid = &report.grid;
        let lines_x = &grid.lines.x;
        let x = board.launch_x_m;
        let line = Self {
            dt: sim.dt(),
            grid_size: grid.size,
            sub_z_mid: grid
                .cell_at(Vector3::new(x, 0.5 * board.width_m, 0.5 * board.substrate_height_m))?
                .z,
            max_propagation_m: (x - lines_x[0]).max(lines_x[lines_x.len() - 1] - x),
        };
        Ok((sim, line, sources, probes))
    }

    fn info(&self, board: &MicrostripBoard, dt: f64) -> [InfoRow; 2] {
        let n = self.grid_size;
        [
            InfoRow::new("Grid", format!("{}×{}×{}", n.x, n.y, n.z)),
            InfoRow::new(
                "Cell size",
                format!(
                    "{:.3} mm in the substrate (dt={:.2} ps)",
                    board.resolution_m * 1e3,
                    dt * 1e12
                ),
            ),
        ]
    }
}


impl BakedLine {
    fn recommended_steps(&self, board: &MicrostripBoard) -> usize {
        let eps_eff = 0.5 * (board.substrate_epsilon_r as f64 + 1.0);
        transit_steps(
            self.max_propagation_m,
            eps_eff.max(1.0),
            LINE_CPML_TRANSIT_MARGIN,
            (LINE_PULSE_STEPS as f64) * self.dt,
            self.dt,
        )
    }
}

/// The zero-DC bipolar pulse driving the basic lines.
fn line_pulse(step: usize, amplitude: f32) -> f32 {
    if step >= LINE_PULSE_STEPS {
        return 0.0;
    }
    let arg = (step as f32 - 90.0) / 18.0;
    amplitude * (-arg * (-0.5 * arg * arg).exp())
}

/// The basic lines' boards: shorter and narrower than the default, with 8 PML cells.
fn basic_board(width_m: f64) -> MicrostripBoard {
    MicrostripBoard {
        length_m: 12.8e-3,
        width_m,
        air_above_m: 0.8e-3,
        pml_cells: [8; 3],
        ..MicrostripBoard::default()
    }
}

/// A voltage history as `[ps, V]`.
fn trace_ps(hist: &[(f64, f64)]) -> Vec<[f64; 2]> {
    hist.iter().map(|&(t, v)| [t * 1e12, v]).collect()
}

impl LiveRun for SingleEndedMicrostripScenario {
    fn suggested_z_slice(&self) -> usize {
        self.line.sub_z_mid
    }

    fn recommended_steps(&self) -> usize {
        self.line.recommended_steps(&self.config.board)
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![&self.under_probe.handle, &self.off_probe.handle]
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        line_pulse(step, self.config.source_amplitude)
    }
}

/// One microstrip trace, its guided wave confined under it.
pub struct SingleEndedMicrostrip;

pub static SINGLE_ENDED: Variant<SingleEndedMicrostrip> = Variant {
    slug: "core/single_ended_microstrip",
    label: "Single-Ended Microstrip",
    brief: "Guided wave confinement under copper trace",
    spec: || SingleEndedPairConfig {
        board: basic_board(6.4e-3),
        ..SingleEndedPairConfig::default()
    },
};

/// The substrate voltage under the trace against one cell in from the board's edge.
#[derive(Clone, Debug)]
pub struct SingleEndedMeasured {
    pub all_finite: bool,
    pub peak_under_v: f64,
    pub peak_off_v: f64,
    /// `peak_under / peak_off`.
    pub confinement: f64,
    pub under: Vec<[f64; 2]>,
    pub off: Vec<[f64; 2]>,
    pub samples: usize,
}

/// The wave has reached the probes once the trace voltage passes this (V).
const ARRIVED_V: f64 = 1e-9;

impl ScenarioFamily for SingleEndedMicrostrip {
    type Spec = SingleEndedPairConfig;
    type Run = SingleEndedMicrostripScenario;
    type Measured = SingleEndedMeasured;

    const NAMESPACE: &'static str = "core";
    const CATEGORY: &'static str = "1. Core Verification";
    const DESCRIPTION: &'static str = "Single-ended copper microstrip over FR-4 substrate verifying guided quasi-TEM mode confinement under the trace.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Limits;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<SingleEndedMicrostrip>; 1] = [&SINGLE_ENDED];
        &VARIANTS
    }

    fn title(_spec: &SingleEndedPairConfig) -> String {
        "Single-Ended Microstrip (Confinement)".to_owned()
    }

    fn compile_scene(spec: &SingleEndedPairConfig) -> Option<Result<CompiledScene, String>> {
        Some(spec.compile().map(|(g, d, r)| (g.scene, d, r)))
    }

    fn build(
        spec: &SingleEndedPairConfig,
        stream: GpuStream,
    ) -> Result<(Simulation, SingleEndedMicrostripScenario), String> {
        SingleEndedMicrostripScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let board = &cx.spec.board;
        let [grid, cell] = cx.run.line.info(board, cx.run.dt);
        vec![
            grid,
            cell,
            InfoRow::new(
                "Trace W / h",
                format!(
                    "{:.2} mm / {:.2} mm",
                    cx.spec.trace_width_m * 1e3,
                    board.substrate_height_m * 1e3
                ),
            ),
            InfoRow::new("Substrate eps_r", format!("{:.2}", board.substrate_epsilon_r)),
        ]
    }

    fn expectations(_spec: &SingleEndedPairConfig) -> Vec<Expect<SingleEndedMeasured>> {
        vec![
            Expect::holds("Fields finite", |m: &SingleEndedMeasured| m.all_finite).live(),
            Expect::above("Guided wave amplitude", |m: &SingleEndedMeasured| m.peak_under_v, ARRIVED_V)
                .scientific(3)
                .unit("V")
                .live(),
            Expect::above("Confinement ratio (under/off)", |m: &SingleEndedMeasured| m.confinement, 3.0)
                .digits(2)
                .unit("×"),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<SingleEndedMeasured, Pending> {
        let under = cx.run.under_probe.history();
        let off = cx.run.off_probe.history();
        let n = under.len().min(off.len());
        if n < 20 {
            return Err(Pending(format!("Propagating pulse along trace ({n} samples)...")));
        }
        let (under, off) = (&under[..n], &off[..n]);
        let peak = |h: &[(f64, f64)]| h.iter().fold(0.0f64, |a, &(_, v)| a.max(v.abs()));
        let (peak_under_v, peak_off_v) = (peak(under), peak(off));
        let confinement = if peak_off_v > 0.0 {
            peak_under_v / peak_off_v
        } else if peak_under_v > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        Ok(SingleEndedMeasured {
            all_finite: under.iter().chain(off).all(|&(_, v)| v.is_finite()),
            peak_under_v,
            peak_off_v,
            confinement,
            under: trace_ps(under),
            off: trace_ps(off),
            samples: n,
        })
    }

    /// Confinement counts once the wave has reached the probes.
    fn settled(_cx: Cx<'_, Self>, m: &SingleEndedMeasured) -> bool {
        m.peak_under_v > ARRIVED_V
    }

    fn plots(_cx: Cx<'_, Self>, measured: Option<&SingleEndedMeasured>) -> Vec<PlotData> {
        let Some(m) = measured else {
            return Vec::new();
        };
        vec![PlotData {
            title: "Substrate Vz: Under Trace vs Off Trace".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Vz (V)".to_owned(),
            series: vec![
                PlotSeries::solid("Under trace", m.under.clone()),
                PlotSeries::dashed("Off trace (far Y)", m.off.clone()),
            ],
        }]
    }

    fn summary(_cx: Cx<'_, Self>, m: &SingleEndedMeasured) -> String {
        format!(
            "Single-ended microstrip ({} steps, confinement={:.1}×, off={:.2e} V)",
            m.samples, m.confinement, m.peak_off_v
        )
    }

    #[cfg(feature = "ui")]
    fn edit(cfg: &mut SingleEndedPairConfig, ui: &mut egui::Ui) {
        use crate::editors::{board_rows, mm_row};

        egui::Grid::new("cfg:se").num_columns(2).show(ui, |ui| {
            mm_row(ui, "Trace width (mm)", &mut cfg.trace_width_m, 0.05..=10.0);
            board_rows(ui, &mut cfg.board);
        });
    }
}

/// Coupled differential microstrip pair validating exact odd-mode antisymmetry (`V+ == -V-`) and
/// virtual ground (`V_mid == 0`) along the symmetry midplane.
pub struct DifferentialPairScenario {
    config: DifferentialPairConfig,
    dt: f64,
    sources: Vec<SourceHandle>,
    /// Voltages across the substrate under each trace and on the symmetry plane.
    pos_probe: ScaledProbe,
    neg_probe: ScaledProbe,
    mid_probe: ScaledProbe,
    line: BakedLine,
}

impl DifferentialPairScenario {
    pub fn build(
        stream: GpuStream,
        config: DifferentialPairConfig,
    ) -> Result<(Simulation, Self), String> {
        let (geom, discrete, report) = config.compile()?;
        let (sim, line, sources, probes) = BakedLine::bake(stream, &config.board, geom, discrete, report)?;
        let [pos_probe, neg_probe, mid_probe]: [ScaledProbe; 3] =
            probes.try_into().map_err(|_| "expected three probes")?;
        Ok((
            sim,
            Self {
                config,
                dt: line.dt,
                sources,
                pos_probe,
                neg_probe,
                mid_probe,
                line,
            },
        ))
    }
}

impl LiveRun for DifferentialPairScenario {
    fn suggested_z_slice(&self) -> usize {
        self.line.sub_z_mid
    }

    fn recommended_steps(&self) -> usize {
        self.line.recommended_steps(&self.config.board)
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![
            &self.pos_probe.handle,
            &self.neg_probe.handle,
            &self.mid_probe.handle,
        ]
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        let pulse = line_pulse(step, self.config.source_amplitude);
        if source_idx == 0 { pulse } else { -pulse }
    }
}

/// A coupled pair driven out of phase.
pub struct DifferentialPair;

pub static DIFFERENTIAL: Variant<DifferentialPair> = Variant {
    slug: "core/differential_pair",
    label: "Differential Microstrip Pair",
    brief: "Anti-symmetric +/- pair & midplane virtual ground",
    spec: || DifferentialPairConfig {
        board: basic_board(8.0e-3),
        ..DifferentialPairConfig::default()
    },
};

/// How antisymmetric the pair's substrate voltages are.
#[derive(Clone, Debug)]
pub struct DifferentialMeasured {
    pub peak_pos_v: f64,
    /// `max |V+ + V-|` and `max |V_mid|`, each relative to `max |V+|` (1 before the wave
    /// arrives).
    pub antisymmetry: f64,
    pub virtual_ground: f64,
    pub max_antisym_v: f64,
    pub max_mid_v: f64,
    pub pos: Vec<[f64; 2]>,
    pub neg: Vec<[f64; 2]>,
    pub mid: Vec<[f64; 2]>,
    pub samples: usize,
}

impl ScenarioFamily for DifferentialPair {
    type Spec = DifferentialPairConfig;
    type Run = DifferentialPairScenario;
    type Measured = DifferentialMeasured;

    const NAMESPACE: &'static str = "core";
    const CATEGORY: &'static str = "1. Core Verification";
    const DESCRIPTION: &'static str = "Coupled differential pair driven out-of-phase verifying odd-mode antisymmetry (V+ = -V-) and virtual ground on the midplane.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Limits;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<DifferentialPair>; 1] = [&DIFFERENTIAL];
        &VARIANTS
    }

    fn title(_spec: &DifferentialPairConfig) -> String {
        "Differential Microstrip Pair (Odd Mode)".to_owned()
    }

    fn compile_scene(spec: &DifferentialPairConfig) -> Option<Result<CompiledScene, String>> {
        Some(spec.compile().map(|(g, d, r)| (g.scene, d, r)))
    }

    fn build(
        spec: &DifferentialPairConfig,
        stream: GpuStream,
    ) -> Result<(Simulation, DifferentialPairScenario), String> {
        DifferentialPairScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let board = &cx.spec.board;
        let [grid, cell] = cx.run.line.info(board, cx.run.dt);
        vec![
            grid,
            cell,
            InfoRow::new(
                "W / Gap / h",
                format!(
                    "{:.2} / {:.2} / {:.2} mm",
                    cx.spec.trace_width_m * 1e3,
                    cx.spec.trace_gap_m * 1e3,
                    board.substrate_height_m * 1e3
                ),
            ),
            InfoRow::new("Substrate eps_r", format!("{:.2}", board.substrate_epsilon_r)),
        ]
    }

    fn expectations(_spec: &DifferentialPairConfig) -> Vec<Expect<DifferentialMeasured>> {
        vec![
            Expect::below("Antisymmetry |V+ + V-| / |V+|", |m: &DifferentialMeasured| m.antisymmetry, 1e-4)
                .scientific(2),
            Expect::below("Virtual ground |V_mid| / |V+|", |m: &DifferentialMeasured| m.virtual_ground, 1e-4)
                .scientific(2),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<DifferentialMeasured, Pending> {
        let (pos, neg, mid) = (
            cx.run.pos_probe.history(),
            cx.run.neg_probe.history(),
            cx.run.mid_probe.history(),
        );
        let n = pos.len().min(neg.len()).min(mid.len());
        if n < 20 {
            return Err(Pending(format!("Propagating differential pulse ({n} samples)...")));
        }
        let (pos, neg, mid) = (&pos[..n], &neg[..n], &mid[..n]);
        let peak_pos_v = pos.iter().fold(0.0f64, |a, &(_, v)| a.max(v.abs()));
        let max_antisym_v = pos
            .iter()
            .zip(neg)
            .fold(0.0f64, |a, (&(_, p), &(_, q))| a.max((p + q).abs()));
        let max_mid_v = mid.iter().fold(0.0f64, |a, &(_, v)| a.max(v.abs()));
        let arrived = peak_pos_v > ARRIVED_V;
        let relative = |v: f64| if arrived { v / peak_pos_v } else { 1.0 };
        Ok(DifferentialMeasured {
            peak_pos_v,
            antisymmetry: relative(max_antisym_v),
            virtual_ground: relative(max_mid_v),
            max_antisym_v,
            max_mid_v,
            pos: trace_ps(pos),
            neg: trace_ps(neg),
            mid: trace_ps(mid),
            samples: n,
        })
    }

    /// The symmetry counts once the wave has reached the probes.
    fn settled(_cx: Cx<'_, Self>, m: &DifferentialMeasured) -> bool {
        m.peak_pos_v > ARRIVED_V
    }

    fn plots(_cx: Cx<'_, Self>, measured: Option<&DifferentialMeasured>) -> Vec<PlotData> {
        let Some(m) = measured else {
            return Vec::new();
        };
        vec![PlotData {
            title: "Differential Pair Substrate Voltages".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Vz (V)".to_owned(),
            series: vec![
                PlotSeries::solid("V+ (pos trace)", m.pos.clone()),
                PlotSeries::solid("V- (neg trace)", m.neg.clone()),
                PlotSeries::dashed("V_mid (virtual gnd)", m.mid.clone()),
            ],
        }]
    }

    fn summary(_cx: Cx<'_, Self>, m: &DifferentialMeasured) -> String {
        format!(
            "Differential pair ({} steps, antisym={:.1e}, mid={:.1e}; max diff={:.2e} V, max mid={:.2e} V)",
            m.samples, m.antisymmetry, m.virtual_ground, m.max_antisym_v, m.max_mid_v
        )
    }

    #[cfg(feature = "ui")]
    fn edit(cfg: &mut DifferentialPairConfig, ui: &mut egui::Ui) {
        use crate::editors::{board_rows, mm_row};

        egui::Grid::new("cfg:diff").num_columns(2).show(ui, |ui| {
            mm_row(ui, "Trace width (mm)", &mut cfg.trace_width_m, 0.05..=10.0);
            mm_row(ui, "Trace gap (mm)", &mut cfg.trace_gap_m, 0.05..=10.0);
            board_rows(ui, &mut cfg.board);
        });
    }
}
