//! A coaxial via: a 50 Ω microstrip on the top layer of a 4-layer FR-4 board drops through a
//! via to a 50 Ω microstrip on the bottom layer. Through the core, a ring of ground stitching
//! vias between the two inner ground planes turns the via into a coaxial line of controlled
//! impedance. Both microstrips end in 50 Ω lumped ports; port 1 drives the line.
//!
//! Geometry, meshing, simulation excitation, and post-processing (TDR, two-plane `Z0(f)`, and
//! 2-port S-parameters) all live in the shared [`via_3d`] crate; this module wraps the fixed
//! 4-layer coaxial via sweep as a [`ScenarioFamily`] for the validation suite and benchmarks.

use std::sync::Mutex;

use ec_fdtd_3d::{
    ContinuousScene, MeshReport, PulsedRun, ShapeId,
    probes::ProbeHandle,
    runner::{DiscreteScene, SourceHandle},
    simulation::Simulation,
};
use gpu_common::GpuStream;
use rf_math::MicrostripAnalytics;
use via_3d::{ViaConfig, ViaProbeSet, ViaSimulation};

use crate::{
    CompiledScene,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{InfoRow, MetricCheck, PlotData, PlotSeries},
};

pub use via_3d::VOLTAGE_PATHS;

/// One mesh of the fixed coaxial-via board: `resolution_m` cells at the via, the traces and the
/// ports. Delegates all geometry, meshing, and analytical formulas to [`ViaConfig`].
#[derive(Clone, Debug, PartialEq)]
pub struct CoaxViaSpec {
    /// Largest cell across the via, the traces and the ports (in `x` and `y`), and through the
    /// outer layers (in `z`, but no finer than [`ViaConfig::min_z_step_m`]).
    pub resolution_m: f64,
}

impl Default for CoaxViaSpec {
    fn default() -> Self {
        Self::new(Self::SWEEP_M[2])
    }
}

/// The declared board and pad shape ids (resolved from the [`ContinuousScene`] labels).
pub struct CoaxViaGeometry {
    pub scene: ContinuousScene,
    /// The round pads on the top and bottom layers.
    pub pads: [ShapeId; 2],
}

impl CoaxViaSpec {
    /// The resolutions the "9. Coaxial Via" scenarios run: 2, 4, 8 and 16 cells across the
    /// barrel.
    pub const SWEEP_M: [f64; 4] = ViaConfig::SWEEP_M;

    pub fn new(resolution_m: f64) -> Self {
        Self { resolution_m }
    }

    pub fn to_via_config(&self) -> ViaConfig {
        ViaConfig::coax_4layer(self.resolution_m)
    }

    pub fn label(&self) -> String {
        self.to_via_config().label()
    }

    pub fn cells_across_barrel(&self) -> f64 {
        self.to_via_config().cells_across_barrel()
    }

    pub fn pad_thickness_m(&self) -> f64 {
        self.to_via_config().effective_pad_thickness_m()
    }

    pub fn layers_z() -> [f64; 4] {
        ViaConfig::coax_4layer_default().layers_z()
    }

    pub fn coax_planes_z() -> [f64; 2] {
        ViaConfig::coax_4layer_default().coax_planes_z()
    }

    pub fn via_centre() -> (f64, f64) {
        ViaConfig::coax_4layer_default().via_centre()
    }

    pub fn core_cutoff_hz() -> f64 {
        ViaConfig::coax_4layer_default().core_cutoff_hz()
    }

    pub fn trace_width_m() -> f64 {
        ViaConfig::coax_4layer_default()
            .resolved_trace_width_m()
            .expect("50 ohm is reachable on the prepreg")
    }

    pub fn microstrip() -> MicrostripAnalytics {
        ViaConfig::coax_4layer_default()
            .microstrip_analytics()
            .expect("valid microstrip")
    }

    pub fn coax_z0_2d() -> f64 {
        ViaConfig::coax_4layer_default()
            .coax_z0_2d()
            .expect("coax cage configured")
            .expect("valid cage")
    }

    pub fn coax_z0_closed_form() -> f64 {
        ViaConfig::coax_4layer_default()
            .coax_z0_closed_form()
            .expect("coax cage configured")
            .expect("valid cage")
    }

    pub fn coax_z0_tolerance(&self) -> f64 {
        self.to_via_config().coax_z0_tolerance()
    }

    pub fn microstrip_tolerance(&self) -> f64 {
        self.to_via_config().microstrip_tolerance()
    }

    /// The geometry, meshed via [`ViaConfig::mesh`].
    pub fn compile(&self) -> Result<(CoaxViaGeometry, DiscreteScene, MeshReport), String> {
        let (scene, discrete, report) = self.to_via_config().mesh()?;
        let find_shape = |label: &str| {
            scene
                .shape_ids()
                .find(|&id| scene.label_of(id) == Some(label))
                .ok_or_else(|| format!("missing shape '{label}'"))
        };
        let pads = [find_shape("pad_top")?, find_shape("pad_bottom")?];
        Ok((CoaxViaGeometry { scene, pads }, discrete, report))
    }
}

/// What one mesh of the coaxial via measured, for comparing meshes.
#[derive(Clone, Debug, PartialEq)]
pub struct CoaxViaPoint {
    pub spec: CoaxViaSpec,
    pub cells: usize,
    pub min_cell_m: f64,
    pub max_cell_m: f64,
    /// The coaxial section's impedance by the 2D solve and by the closed form.
    pub coax_z0_2d: f64,
    pub coax_z0_closed_form: f64,
    /// Median two-plane impedance of the coaxial section over the measured band.
    pub coax_z0: Option<f64>,
    /// The TDR level along the top microstrip.
    pub microstrip_tdr_ohms: Option<f64>,
    /// The TDR trace from port 1, as (ps, ohm).
    pub tdr: Vec<[f64; 2]>,
}

impl CoaxViaPoint {
    /// Signed relative error of the via's impedance against the 2D solve.
    pub fn coax_error(&self) -> Option<f64> {
        self.coax_z0.map(|z| z / self.coax_z0_2d - 1.0)
    }
}

/// First-order Richardson extrapolation of the two finest measured meshes to zero cell size.
pub fn extrapolated_coax_z0(points: &[CoaxViaPoint]) -> Option<f64> {
    let mut measured: Vec<(f64, f64)> = points
        .iter()
        .filter_map(|p| Some((p.spec.resolution_m, p.coax_z0?)))
        .collect();
    measured.sort_by(|a, b| a.0.total_cmp(&b.0));
    let [(r1, z1), (r2, z2), ..] = measured[..] else {
        return None;
    };
    Some(z1 + (z1 - z2) * r1 / (r2 - r1))
}

/// Compares the meshes of the via: refining must close in on the 2D solve, and the extrapolated
/// impedance must land on it. Checks whose meshes have not been measured yet are pending.
pub fn coax_via_checks(points: &[CoaxViaPoint]) -> Vec<MetricCheck> {
    let theory = CoaxViaSpec::coax_z0_2d();
    let mut sweep: Vec<&CoaxViaPoint> = points.iter().collect();
    sweep.sort_by(|a, b| b.spec.resolution_m.total_cmp(&a.spec.resolution_m));
    let errors: Option<Vec<f64>> = sweep.iter().map(|p| Some(p.coax_error()?.abs())).collect();
    let mut checks = Vec::new();

    let name = "Via error shrinks as the cells halve";
    checks.push(match &errors {
        Some(e) if e.len() >= 3 => {
            let measured = e
                .iter()
                .map(|e| format!("{:.1}%", 100.0 * e))
                .collect::<Vec<_>>()
                .join(" → ");
            let cells = sweep
                .iter()
                .map(|p| format!("{:.3}", p.spec.resolution_m * 1e3))
                .collect::<Vec<_>>()
                .join(" → ");
            let closing_in = e.windows(2).all(|w| w[1] < w[0]);
            MetricCheck::evaluated(
                name,
                measured,
                "decreasing",
                format!("{cells} mm"),
                closing_in,
            )
        }
        _ => MetricCheck::pending(name, "decreasing"),
    });

    let name = "Via Z0 extrapolated to zero cell size";
    checks.push(match extrapolated_coax_z0(points) {
        Some(z) if errors.is_some() => {
            let err = z / theory - 1.0;
            MetricCheck::evaluated(
                name,
                format!("{z:.2} Ω"),
                format!("{theory:.2} Ω 2D solve (±2.5%)"),
                format!("{:+.2}%", 100.0 * err),
                err.abs() < 0.025,
            )
        }
        _ => MetricCheck::pending(name, "within 2.5% of the 2D solve"),
    });
    checks
}

/// What the last evaluation measured.
#[derive(Clone, Debug, Default)]
struct Measurement {
    coax_z0: Option<f64>,
    microstrip_tdr_ohms: Option<f64>,
    tdr: Vec<[f64; 2]>,
}

pub struct CoaxViaScenario {
    spec: CoaxViaSpec,
    handles: ViaProbeSet,
    microstrip: MicrostripAnalytics,
    coax_z0_2d: f64,
    coax_z0_closed_form: f64,
    measurement: Mutex<Measurement>,
}

impl CoaxViaScenario {
    pub fn build(stream: GpuStream, spec: CoaxViaSpec) -> Result<(Simulation, Self), String> {
        let cfg = spec.to_via_config();
        let (runner, _, _, _) = ViaSimulation::from_config(stream, cfg.clone())?;
        let (sim, handles) = runner.into_parts();
        let microstrip = cfg.microstrip_analytics()?;
        let coax_z0_2d = cfg
            .coax_z0_2d()
            .ok_or("coax cage not configured")??;
        let coax_z0_closed_form = cfg
            .coax_z0_closed_form()
            .ok_or("coax cage not configured")??;

        Ok((
            sim,
            Self {
                spec,
                handles,
                microstrip,
                coax_z0_2d,
                coax_z0_closed_form,
                measurement: Mutex::new(Measurement::default()),
            },
        ))
    }

    fn measurement(&self) -> std::sync::MutexGuard<'_, Measurement> {
        self.measurement.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Largest port voltage over the run's last tenth, as a share of the peak.
const RING_DOWN_FRACTION: f64 = 0.02;

impl LiveRun for CoaxViaScenario {
    fn suggested_z_slice(&self) -> usize {
        self.handles.core_z_mid
    }

    fn recommended_steps(&self) -> usize {
        self.handles.total_steps()
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.handles.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.handles.probes()
    }

    fn on_reset(&self) {
        *self.measurement() = Measurement::default();
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        self.handles.source_sample(step, source_idx)
    }

    fn coax_via(&self) -> Option<CoaxViaPoint> {
        let m = self.measurement().clone();
        let mesh = &self.handles.mesh;
        Some(CoaxViaPoint {
            spec: self.spec.clone(),
            cells: mesh.cells,
            min_cell_m: mesh.min_cell_m,
            max_cell_m: mesh.max_cell_m,
            coax_z0_2d: self.coax_z0_2d,
            coax_z0_closed_form: self.coax_z0_closed_form,
            coax_z0: m.coax_z0,
            microstrip_tdr_ohms: m.microstrip_tdr_ohms,
            tdr: m.tdr,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// The family: the via on several meshes, what each measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// The L1→L4 via caged into a coaxial section, meshed at the sweep's resolutions.
pub struct CoaxVia;

macro_rules! via_variant {
    ($name:ident, $slug:literal, $label:literal, $brief:literal, $k:literal) => {
        pub static $name: Variant<CoaxVia> = Variant {
            slug: $slug,
            label: $label,
            brief: $brief,
            spec: || CoaxViaSpec::new(CoaxViaSpec::SWEEP_M[$k]),
        };
    };
}

via_variant!(
    CELLS_200UM,
    "coax_via/cells_200um",
    "Coaxial Via: 0.2 mm cells (2 across the barrel)",
    "L1→L4 caged via, 0.2 mm cells: via Z0, TDR & S-params",
    0
);
via_variant!(
    CELLS_100UM,
    "coax_via/cells_100um",
    "Coaxial Via: 0.1 mm cells (4 across the barrel)",
    "L1→L4 caged via, 0.1 mm cells: via Z0, TDR & S-params",
    1
);
via_variant!(
    CELLS_50UM,
    "coax_via/cells_50um",
    "Coaxial Via: 0.05 mm cells (8 across the barrel)",
    "L1→L4 caged via, 0.05 mm cells: via Z0, TDR & S-params",
    2
);
via_variant!(
    CELLS_25UM,
    "coax_via/cells_25um",
    "Coaxial Via: 0.025 mm cells (16 across the barrel)",
    "L1→L4 caged via, 0.025 mm cells: via Z0, TDR & S-params",
    3
);

/// The via's two-plane `Z0`, the reflectometer's section levels, and the traces they came from.
/// A value that could not be read is NaN, which fails its check.
#[derive(Clone, Debug)]
pub struct CoaxViaMeasured {
    pub coax_z0: f64,
    pub top_microstrip_tdr: f64,
    pub coax_tdr: f64,
    pub bottom_microstrip_tdr: f64,
    pub tail_pct_of_peak: f64,
    pub tdr: Vec<[f64; 2]>,
    pub ideal_tdr: Vec<[f64; 2]>,
    pub transitions: Vec<(&'static str, f64)>,
    pub coax_curve: Vec<[f64; 2]>,
    pub s11: Vec<[f64; 2]>,
    pub s21: Vec<[f64; 2]>,
}

impl ScenarioFamily for CoaxVia {
    type Spec = CoaxViaSpec;
    type Run = CoaxViaScenario;
    type Measured = CoaxViaMeasured;

    const NAMESPACE: &'static str = "coax_via";
    const CATEGORY: &'static str = "9. Coaxial Via";
    const DESCRIPTION: &'static str = "50 Ω microstrip on L1 through a via, caged by 8 stitching vias between the L2/L3 grounds into a coaxial section, to a 50 Ω microstrip on L4. The via's Z0 from two planes in the core against a 2D solve, and a TDR trace from port 1 locating each mismatch.";

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<CoaxVia>; 4] =
            [&CELLS_200UM, &CELLS_100UM, &CELLS_50UM, &CELLS_25UM];
        &VARIANTS
    }

    fn title(spec: &CoaxViaSpec) -> String {
        format!("Coaxial Via: {}", spec.label())
    }

    fn compile_scene(spec: &CoaxViaSpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.to_via_config().mesh())
    }

    fn build(spec: &CoaxViaSpec, stream: GpuStream) -> Result<(Simulation, CoaxViaScenario), String> {
        CoaxViaScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, run) = (cx.spec, cx.run);
        let cfg = &run.handles.config;
        let mesh = &run.handles.mesh;
        let ms = run.microstrip;
        let cage = cfg.stitching.unwrap_or_default();
        vec![
            InfoRow::new("Mesh", spec.label()),
            InfoRow::new(
                "Cells",
                format!(
                    "{} ({:.0}-{:.0} µm)",
                    mesh.cells,
                    mesh.min_cell_m * 1e6,
                    mesh.max_cell_m * 1e6
                ),
            ),
            InfoRow::new(
                "Stack",
                format!(
                    "FR-4 εr {:.1}: {:.1} mm prepreg / {:.1} mm core / {:.1} mm prepreg",
                    cfg.prepreg_er(),
                    cfg.prepreg_thickness_m() * 1e3,
                    cfg.core_thickness_m() * 1e3,
                    cfg.prepreg_thickness_m() * 1e3
                ),
            ),
            InfoRow::new(
                "Via",
                format!(
                    "Ø{:.2} mm barrel, Ø{:.2} mm antipads, {} × Ø{:.2} mm stitching vias on Ø{:.2} mm",
                    2e3 * cfg.barrel_radius_m,
                    2e3 * cfg.antipad_radius_m,
                    cage.count,
                    2e3 * cage.rod_radius_m,
                    2e3 * cage.cage_radius_m
                ),
            ),
            InfoRow::new(
                "Pads",
                format!(
                    "Ø{:.2} mm round, {:.0} µm thick",
                    cfg.pad_diameter_m * 1e3,
                    cfg.effective_pad_thickness_m() * 1e6
                ),
            ),
            InfoRow::new(
                "Via Z0 (2D solve / closed form)",
                format!("{:.2} Ω / {:.2} Ω", run.coax_z0_2d, run.coax_z0_closed_form),
            ),
            InfoRow::new(
                "Core parallel-plate cutoff",
                format!(
                    "{:.1} GHz (via Z0 read below {:.1} GHz)",
                    cfg.core_cutoff_hz() * 1e-9,
                    0.85 * cfg.core_cutoff_hz() * 1e-9
                ),
            ),
            InfoRow::new(
                "Microstrips (Hammerstad-Jensen)",
                format!(
                    "{:.3} mm wide: {:.2} Ω, εeff {:.3}",
                    cfg.resolved_trace_width_m().unwrap_or(0.0) * 1e3,
                    ms.z0_ohms,
                    ms.eps_eff
                ),
            ),
        ]
    }

    fn expectations(spec: &CoaxViaSpec) -> Vec<Expect<CoaxViaMeasured>> {
        type M = CoaxViaMeasured;
        let (coax, ms) = (CoaxViaSpec::coax_z0_2d(), CoaxViaSpec::microstrip().z0_ohms);
        let (coax_tol, ms_tol) = (spec.coax_z0_tolerance(), spec.microstrip_tolerance());
        let ohms = |name: &str, value: fn(&M) -> f64, target: f64, tol: f64| {
            Expect::near(name, value, target, tol * target).digits(2).unit("Ω")
        };
        vec![
            ohms("Via Z0 vs 2D solve", |m| m.coax_z0, coax, coax_tol),
            ohms("Top microstrip TDR level", |m| m.top_microstrip_tdr, ms, ms_tol),
            ohms("Bottom microstrip TDR level", |m| m.bottom_microstrip_tdr, ms, ms_tol),
            Expect::near(
                "TDR coaxial level vs two-plane Z0",
                |m: &M| 100.0 * (m.coax_tdr / m.coax_z0 - 1.0),
                0.0,
                2.0,
            )
            .digits(2)
            .unit("%"),
            Expect::below(
                "Board rang down",
                |m: &CoaxViaMeasured| m.tail_pct_of_peak,
                100.0 * RING_DOWN_FRACTION,
            )
            .digits(2)
            .unit("% of peak"),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<CoaxViaMeasured, Pending> {
        let run = cx.run;
        let res = run.handles.results(cx.step);
        if !res.complete {
            *run.measurement() = Measurement::default();
            return Err(Pending(format!(
                "{}: running the pulse through the via ({} / {} steps)...",
                cx.spec.label(),
                res.port_voltages.v1.len(),
                res.total_steps
            )));
        }

        let tdr = res.tdr.expect("completed via run has TDR");
        let via_z = res
            .via_impedance
            .expect("coax via run has two-plane impedance");
        let sp = res.sparams.expect("completed via run has S-parameters");

        *run.measurement() = Measurement {
            coax_z0: via_z.median_z0_ohms,
            microstrip_tdr_ohms: tdr.top_microstrip_ohms,
            tdr: tdr.by_time_ps.clone(),
        };

        let nan = |z: Option<f64>| z.unwrap_or(f64::NAN);
        Ok(CoaxViaMeasured {
            coax_z0: nan(via_z.median_z0_ohms),
            top_microstrip_tdr: nan(tdr.top_microstrip_ohms),
            coax_tdr: nan(tdr.coax_section_ohms),
            bottom_microstrip_tdr: nan(tdr.bottom_microstrip_ohms),
            tail_pct_of_peak: res.tail_pct_of_peak.unwrap_or(f64::NAN),
            tdr: tdr.by_time_ps,
            ideal_tdr: tdr.ideal_profile,
            transitions: tdr
                .transitions
                .into_iter()
                .map(|m| (m.name, m.round_trip_s))
                .collect(),
            coax_curve: via_z.curve_ghz_ohms,
            s11: sp.s11_db(),
            s21: sp.s21_db(),
        })
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&CoaxViaMeasured>) -> Vec<PlotData> {
        let run = cx.run;
        let res = run.handles.results(cx.step);
        let mut plots = vec![PlotData {
            title: "Port voltages".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "V".to_owned(),
            series: vec![
                PlotSeries::solid("V1(t)", res.port_voltages.v1_trace()),
                PlotSeries::solid("V2(t)", res.port_voltages.v2_trace()),
            ],
        }];
        let Some(m) = measured else {
            return plots;
        };

        let (z_lo, z_hi) = m.tdr.iter().fold((40.0f64, 60.0f64), |(lo, hi), p| {
            (lo.min(p[1]), hi.max(p[1]))
        });
        let (z_lo, z_hi) = (z_lo - 2.0, z_hi + 2.0);
        let mut tdr_series = vec![
            PlotSeries::solid("FDTD Z(t)", m.tdr.clone()),
            PlotSeries::dashed("Ideal sections", m.ideal_tdr.clone()),
        ];
        for &(name, t) in &m.transitions {
            let t = t * 1e12;
            tdr_series.push(PlotSeries::dashed(name, vec![[t, z_lo], [t, z_hi]]));
        }
        plots.push(PlotData {
            title: "Reflectometer (TDR) from port 1".to_owned(),
            x_label: "Round-trip time (ps)".to_owned(),
            y_label: "Z (Ω)".to_owned(),
            series: tdr_series,
        });

        let flat = |z: f64| m.coax_curve.iter().map(|p| [p[0], z]).collect::<Vec<_>>();
        plots.push(PlotData {
            title: "Via impedance Z0(f), two planes in the core".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "Z0 (Ω)".to_owned(),
            series: vec![
                PlotSeries::solid("FDTD (two-plane)", m.coax_curve.clone()),
                PlotSeries::dashed("2D solve", flat(run.coax_z0_2d)),
                PlotSeries::dashed("Closed form", flat(run.coax_z0_closed_form)),
            ],
        });

        let cutoff_ghz = CoaxViaSpec::core_cutoff_hz() * 1e-9;
        plots.push(PlotData {
            title: "S-parameters (50 Ω ports)".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "dB".to_owned(),
            series: vec![
                PlotSeries::solid("|S11|", m.s11.clone()),
                PlotSeries::solid("|S21|", m.s21.clone()),
                PlotSeries::dashed(
                    "Core parallel-plate cutoff",
                    vec![[cutoff_ghz, -40.0], [cutoff_ghz, 0.0]],
                ),
            ],
        });
        plots
    }

    fn summary(cx: Cx<'_, Self>, m: &CoaxViaMeasured) -> String {
        let fmt = |z: f64| {
            if z.is_finite() {
                format!("{z:.2} Ω")
            } else {
                "—".to_owned()
            }
        };
        format!(
            "{}: via Z0 {} (2D solve {:.2} Ω), TDR microstrip {} / coax {} / microstrip {}",
            cx.spec.label(),
            fmt(m.coax_z0),
            cx.run.coax_z0_2d,
            fmt(m.top_microstrip_tdr),
            fmt(m.coax_tdr),
            fmt(m.bottom_microstrip_tdr),
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut CoaxViaSpec, ui: &mut egui::Ui) {
        editor::render_coax_via_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    use super::*;

    pub(super) fn render_coax_via_editor(ui: &mut egui::Ui, spec: &mut CoaxViaSpec) {
        egui::Grid::new("cfg:coax_via").num_columns(2).show(ui, |ui| {
            ui.label("Resolution (mm)");
            let mut r_mm = spec.resolution_m * 1e3;
            if ui
                .add(
                    egui::DragValue::new(&mut r_mm)
                        .speed(0.005)
                        .range(0.02..=0.4),
                )
                .changed()
            {
                spec.resolution_m = r_mm * 1e-3;
            }
            ui.end_row();
        });
        let cfg = spec.to_via_config();
        ui.weak(format!(
            "Cells at the via, traces and ports: {:.1} across the Ø{:.1} mm barrel. Allowed via Z0 error at this resolution: ±{:.0}%.",
            cfg.cells_across_barrel(),
            2e3 * cfg.barrel_radius_m,
            100.0 * cfg.coax_z0_tolerance()
        ));
    }
}
