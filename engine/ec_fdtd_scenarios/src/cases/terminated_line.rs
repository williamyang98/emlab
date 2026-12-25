//! Mesh convergence of microstrip characteristic impedance: one FR-4 line, terminated in 50 ohm
//! at both ends, declared once in metres and driven by one pulse, meshed several ways (the
//! scenarios' graded mesh, finer, coarser, more aggressively graded, and uniform).
//!
//! The terminations are not matched to the line, so `V/I` at one plane mixes forward and
//! reflected waves. `Z0` is read from two planes on the uniform section between the ends: for a
//! symmetric reciprocal line, `V1 = V2 cosh(gl) + Z0 I2 sinh(gl)` and
//! `I1 = V2 sinh(gl) / Z0 + I2 cosh(gl)`, so `Z0^2 = (V1^2 - V2^2) / (I1^2 - I2^2)` whatever
//! the terminations.
//!
//! Each mesh is its own scenario; [`mesh_convergence_checks`] compares them.

use std::sync::Mutex;

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, LinePort, LinePortId, Material, MeshReport, Mesher, Shape, SourceId,
    cpml::PmlConfig,
    probes::{PortProbe, ProbeHandle},
    runner::{DiscreteScene, SourceHandle},
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::{
    ComparedWith, CompiledScene, Tier,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    line_mesh::{LineFeatures, line_mesher},
    materials::substrate,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries},
    rf_math::{
        C0_SI, Complex64, compute_port_spectrum, median, microstrip_hammerstad_jensen,
        recommended_gaussian_pulse,
    },
};

/// How the line is meshed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineMeshKind {
    /// The scenarios' graded line mesh ([`line_mesher`]).
    Graded,
    /// The graded mesh with neighbouring cells allowed to double and only 10 cells per
    /// wavelength away from the conductors.
    Aggressive,
    /// One cell size everywhere the pulse needs it ([`Mesher::resolution`]).
    Uniform,
}

impl LineMeshKind {
    pub const ALL: [Self; 3] = [Self::Graded, Self::Aggressive, Self::Uniform];

    pub fn label(self) -> &'static str {
        match self {
            Self::Graded => "Graded",
            Self::Aggressive => "Aggressive grading",
            Self::Uniform => "Uniform",
        }
    }
}

/// One mesh of the fixed terminated line.
#[derive(Clone, Debug, PartialEq)]
pub struct TerminatedLineSpec {
    pub mesh: LineMeshKind,
    /// Cell size at the trace, through the substrate and at both ends (everywhere, for
    /// [`LineMeshKind::Uniform`]).
    pub resolution_m: f64,
}

impl Default for TerminatedLineSpec {
    fn default() -> Self {
        Self::scenarios_mesh()
    }
}

/// The declared line and the handles of its source and measurement planes.
pub struct TerminatedLineGeometry {
    pub scene: ContinuousScene,
    pub launch: SourceId,
    pub ports: [LinePortId; 2],
}

impl TerminatedLineSpec {
    pub const EPSILON_R: f32 = 4.4;
    pub const SUBSTRATE_HEIGHT_M: f64 = 0.8e-3;
    pub const TRACE_WIDTH_M: f64 = 1.6e-3;
    pub const SIDE_MARGIN_M: f64 = 4.0e-3;
    pub const LAUNCH_X_M: f64 = 1.6e-3;
    pub const PORT1_X_M: f64 = Self::LAUNCH_X_M + 4.0e-3;
    /// Port separation: the measured band sits where it is a quarter to three quarters of a
    /// half wavelength, so the two planes see clearly different voltages.
    pub const PORT_SEPARATION_M: f64 = 8.0e-3;
    pub const PORT2_X_M: f64 = Self::PORT1_X_M + Self::PORT_SEPARATION_M;
    pub const LOAD_X_M: f64 = Self::PORT2_X_M + 4.0e-3;
    pub const BOARD_X_M: f64 = Self::LOAD_X_M + 2.0e-3;
    pub const AIR_BELOW_M: f64 = 0.4e-3;
    pub const AIR_ABOVE_M: f64 = 3.2e-3;
    pub const TERMINATION_OHMS: f32 = 50.0;
    /// The pulse every mesh is driven with.
    pub const F_MAX_HZ: f64 = 20e9;
    /// Simulated time, long enough for the terminated line to ring down.
    pub const DURATION_S: f64 = 1.2e-9;
    /// Cell size of the scenarios' meshes, the reference the other meshes are compared with.
    pub const SCENARIOS_RESOLUTION_M: f64 = 0.2e-3;

    pub fn scenarios_mesh() -> Self {
        Self {
            mesh: LineMeshKind::Graded,
            resolution_m: Self::SCENARIOS_RESOLUTION_M,
        }
    }

    pub fn finer() -> Self {
        Self {
            resolution_m: 0.5 * Self::SCENARIOS_RESOLUTION_M,
            ..Self::scenarios_mesh()
        }
    }

    pub fn coarser() -> Self {
        Self {
            resolution_m: 2.0 * Self::SCENARIOS_RESOLUTION_M,
            ..Self::scenarios_mesh()
        }
    }

    pub fn aggressive() -> Self {
        Self {
            mesh: LineMeshKind::Aggressive,
            ..Self::scenarios_mesh()
        }
    }

    pub fn uniform() -> Self {
        Self {
            mesh: LineMeshKind::Uniform,
            ..Self::scenarios_mesh()
        }
    }

    /// e.g. "Graded 0.20 mm".
    pub fn label(&self) -> String {
        format!("{} {:.2} mm", self.mesh.label(), self.resolution_m * 1e3)
    }

    /// Allowed `Z0` error against Hammerstad-Jensen at this resolution: the fringing fields
    /// need a few cells across the substrate.
    pub fn z0_tolerance(&self) -> f64 {
        let cells_across = Self::SUBSTRATE_HEIGHT_M / self.resolution_m;
        if cells_across >= 8.0 {
            0.025
        } else if cells_across >= 4.0 {
            0.05
        } else {
            0.10
        }
    }

    pub fn geometry(&self) -> TerminatedLineGeometry {
        let (h, w, side) = (
            Self::SUBSTRATE_HEIGHT_M,
            Self::TRACE_WIDTH_M,
            Self::SIDE_MARGIN_M,
        );
        let ly = 2.0 * side + w;
        let (y0, y1) = (side, side + w);
        let mut scene = ContinuousScene::new();
        scene.add(
            substrate(Self::EPSILON_R),
            Shape::cuboid([0.0; 3], [Self::BOARD_X_M, ly, h]),
        );
        let ground = scene.add(
            Material::pec(),
            Shape::sheet_xy(0.0, (0.0, Self::BOARD_X_M), (0.0, ly)),
        );
        let trace = scene.add(
            Material::pec(),
            Shape::sheet_xy(h, (Self::LAUNCH_X_M, Self::LOAD_X_M), (y0, y1)),
        );
        let gap = |x: f64| Aabb::cuboid([x, y0, 0.0], [x, y1, h]);
        let launch = scene.add_source(gap(Self::LAUNCH_X_M), Axis3D::Z);
        scene.add_resistor(gap(Self::LAUNCH_X_M), Axis3D::Z, Self::TERMINATION_OHMS);
        scene.add_resistor(gap(Self::LOAD_X_M), Axis3D::Z, Self::TERMINATION_OHMS);
        let ports = [Self::PORT1_X_M, Self::PORT2_X_M]
            .map(|x| scene.add_line_port(LinePort::new(Axis3D::X, x, trace, ground)));
        TerminatedLineGeometry {
            scene,
            launch,
            ports,
        }
    }

    pub fn mesher(&self) -> Mesher {
        let r = self.resolution_m;
        let trace = [(
            Self::SIDE_MARGIN_M,
            Self::SIDE_MARGIN_M + Self::TRACE_WIDTH_M,
        )];
        let features = LineFeatures {
            stack_z: (0.0, Self::SUBSTRATE_HEIGHT_M),
            traces_y: &trace,
            along_x: &[Self::LAUNCH_X_M, Self::LOAD_X_M],
            reach_m: Self::SUBSTRATE_HEIGHT_M,
        };
        let graded = || line_mesher(Self::F_MAX_HZ, Self::EPSILON_R, r, &features);
        let mesher = match self.mesh {
            LineMeshKind::Graded => graded(),
            LineMeshKind::Aggressive => graded().max_ratio(2.0).cells_per_wavelength(10.0),
            // The same thirds rule and through faces as `line_mesher`.
            LineMeshKind::Uniform => Mesher::new(Self::F_MAX_HZ)
                .resolution(r)
                .thirds_rule(true)
                .pml_through_axis(Axis3D::X, true, true)
                .pml_through_axis(Axis3D::Y, true, true),
        };
        mesher
            .pml(10)
            .pml_axis(Axis3D::Z, 8)
            .padding_axis(Axis3D::Z, Self::AIR_BELOW_M, Self::AIR_ABOVE_M)
            .pml_settings(PmlConfig {
                epsilon_r_eff: 0.5 * (Self::EPSILON_R + 1.0),
                ..PmlConfig::default()
            })
    }

    /// The geometry, meshed.
    pub fn compile(&self) -> Result<(TerminatedLineGeometry, DiscreteScene, MeshReport), String> {
        let geom = self.geometry();
        let (discrete, report) = self.mesher().mesh(&geom.scene)?;
        Ok((geom, discrete, report))
    }
}

/// What one mesh of the line measured, for comparing meshes.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshConvergencePoint {
    pub spec: TerminatedLineSpec,
    pub cells: usize,
    pub min_cell_m: f64,
    pub max_cell_m: f64,
    /// Hammerstad-Jensen `Z0` of the line.
    pub theory_ohms: f64,
    /// Median `Z0` over the measured band, once the run has finished.
    pub measured_ohms: Option<f64>,
    /// `Z0(f)` over the measured band, as (GHz, ohm).
    pub z0_curve: Vec<[f64; 2]>,
}

impl MeshConvergencePoint {
    /// Signed relative error against Hammerstad-Jensen.
    pub fn error_vs_theory(&self) -> Option<f64> {
        self.measured_ohms.map(|z| z / self.theory_ohms - 1.0)
    }
}

/// First-order Richardson extrapolation of the two finest graded meshes to zero cell size.
pub fn extrapolated_z0(points: &[MeshConvergencePoint]) -> Option<f64> {
    let mut graded: Vec<(f64, f64)> = points
        .iter()
        .filter(|p| p.spec.mesh == LineMeshKind::Graded)
        .filter_map(|p| Some((p.spec.resolution_m, p.measured_ohms?)))
        .collect();
    graded.sort_by(|a, b| a.0.total_cmp(&b.0));
    let [(r1, z1), (r2, z2), ..] = graded[..] else {
        return None;
    };
    Some(z1 + (z1 - z2) * r1 / (r2 - r1))
}

/// Compares the meshes of the line: grading at the scenarios' resolution must not change `Z0`,
/// and refining the graded mesh must converge on Hammerstad-Jensen. Checks whose meshes have
/// not been measured yet are pending.
pub fn mesh_convergence_checks(points: &[MeshConvergencePoint]) -> Vec<MetricCheck> {
    let measured = |spec: &TerminatedLineSpec| {
        points
            .iter()
            .find(|p| p.spec == *spec)
            .and_then(|p| p.measured_ohms)
    };
    let theory = points.first().map(|p| p.theory_ohms);
    let reference = measured(&TerminatedLineSpec::scenarios_mesh());
    let mut checks = Vec::new();

    for spec in [
        TerminatedLineSpec::aggressive(),
        TerminatedLineSpec::uniform(),
    ] {
        let name = format!(
            "{} vs {}",
            spec.label(),
            TerminatedLineSpec::scenarios_mesh().label()
        );
        checks.push(match (measured(&spec), reference) {
            (Some(z), Some(z_ref)) => {
                let spread = z / z_ref - 1.0;
                MetricCheck::evaluated(
                    name,
                    format!("{z:.2} Ω"),
                    format!("{z_ref:.2} Ω (±1%)"),
                    format!("{:+.2}%", 100.0 * spread),
                    spread.abs() < 0.01,
                )
            }
            _ => MetricCheck::pending(name, "within 1%"),
        });
    }

    let sweep = [
        TerminatedLineSpec::coarser(),
        TerminatedLineSpec::scenarios_mesh(),
        TerminatedLineSpec::finer(),
    ];
    // Self-convergence: each halving of the cells must change Z0 less than the one before. The
    // error against Hammerstad-Jensen is no measure once it is within the formula's own accuracy
    // (about 1%): a converging sequence may cross the formula's value. The extrapolation below
    // checks agreement with theory.
    let z: Option<Vec<f64>> = sweep.iter().map(measured).collect();
    let errors: Option<Vec<f64>> = z
        .as_ref()
        .map(|z| vec![(z[1] / z[0] - 1.0).abs(), (z[2] / z[1] - 1.0).abs()]);
    let name = "Change shrinks as the cells halve";
    checks.push(match &errors {
        Some(d) => MetricCheck::evaluated(
            name,
            format!("{:.2}% → {:.2}%", 100.0 * d[0], 100.0 * d[1]),
            "decreasing",
            "0.4 → 0.2 → 0.1 mm",
            d[0] > d[1],
        ),
        None => MetricCheck::pending(name, "decreasing"),
    });

    let name = "Extrapolated to zero cell size";
    checks.push(match (extrapolated_z0(points), theory) {
        (Some(z), Some(z_hj)) if errors.is_some() => {
            let err = z / z_hj - 1.0;
            MetricCheck::evaluated(
                name,
                format!("{z:.2} Ω"),
                format!("{z_hj:.2} Ω (±2.5%)"),
                format!("{:+.2}%", 100.0 * err),
                err.abs() < 0.025,
            )
        }
        _ => MetricCheck::pending(name, "within 2.5% of Hammerstad-Jensen"),
    });
    checks
}

/// What the last evaluation measured.
#[derive(Clone, Debug, Default)]
struct Measurement {
    z0_ohms: Option<f64>,
    z0_curve: Vec<[f64; 2]>,
}

pub struct TerminatedLineScenario {
    spec: TerminatedLineSpec,
    sources: Vec<SourceHandle>,
    ports: [PortProbe; 2],
    pulse: Vec<f32>,
    z0_hj: f64,
    eps_eff: f64,
    cells: usize,
    min_cell_m: f64,
    max_cell_m: f64,
    sub_z_mid: usize,
    measurement: Mutex<Measurement>,
}

impl TerminatedLineScenario {
    pub fn build(
        stream: GpuStream,
        spec: TerminatedLineSpec,
    ) -> Result<(Simulation, Self), String> {
        let (geom, discrete, report) = spec.compile()?;
        let sim = discrete.bake_simulation(stream)?;
        let dt = sim.dt();
        let launch = sim
            .source(geom.launch)
            .ok_or("launch source was not baked")?;
        let ports = [
            sim.line_port(geom.ports[0])
                .ok_or("port 1 was not baked")?
                .clone(),
            sim.line_port(geom.ports[1])
                .ok_or("port 2 was not baked")?
                .clone(),
        ];
        let steps = (TerminatedLineSpec::DURATION_S / dt).ceil() as usize;
        let pulse =
            recommended_gaussian_pulse(dt, TerminatedLineSpec::F_MAX_HZ, steps, 1.0, 20.0, 5.0);
        let theory = microstrip_hammerstad_jensen(
            TerminatedLineSpec::TRACE_WIDTH_M,
            TerminatedLineSpec::SUBSTRATE_HEIGHT_M,
            f64::from(TerminatedLineSpec::EPSILON_R),
            0.0,
        )?;
        let spacing = &report.grid.spacing;
        let (min_cell_m, max_cell_m) = spacing
            .x
            .iter()
            .chain(&spacing.y)
            .chain(&spacing.z)
            .fold((f64::INFINITY, 0.0f64), |(lo, hi), &d| {
                (lo.min(d), hi.max(d))
            });
        let size = report.grid.size;
        let sub_z_mid = report
            .grid
            .cell_at(Vector3::new(
                TerminatedLineSpec::PORT1_X_M,
                TerminatedLineSpec::SIDE_MARGIN_M,
                0.5 * TerminatedLineSpec::SUBSTRATE_HEIGHT_M,
            ))?
            .z;

        Ok((
            sim,
            Self {
                spec,
                sources: vec![launch],
                ports,
                pulse,
                z0_hj: theory.z0_ohms,
                eps_eff: theory.eps_eff,
                cells: size.x * size.y * size.z,
                min_cell_m,
                max_cell_m,
                sub_z_mid,
                measurement: Mutex::new(Measurement::default()),
            },
        ))
    }

    fn measurement(&self) -> std::sync::MutexGuard<'_, Measurement> {
        self.measurement.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl LiveRun for TerminatedLineScenario {
    fn suggested_z_slice(&self) -> usize {
        self.sub_z_mid
    }

    fn recommended_steps(&self) -> usize {
        self.pulse.len()
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.ports
            .iter()
            .flat_map(|p| [&p.v_probe, &p.i_probe])
            .collect()
    }

    fn on_reset(&self) {
        *self.measurement() = Measurement::default();
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        self.pulse.get(step).copied().unwrap_or(0.0)
    }

    fn mesh_convergence(&self) -> Option<MeshConvergencePoint> {
        let m = self.measurement().clone();
        Some(MeshConvergencePoint {
            spec: self.spec.clone(),
            cells: self.cells,
            min_cell_m: self.min_cell_m,
            max_cell_m: self.max_cell_m,
            theory_ohms: self.z0_hj,
            measured_ohms: m.z0_ohms,
            z0_curve: m.z0_curve,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// The family: one line on several meshes, what each measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// The 50 Ω-terminated FR-4 line, meshed several ways.
pub struct MeshConvergence;

macro_rules! mesh_variant {
    ($name:ident, $slug:literal, $label:literal, $brief:literal, $spec:path) => {
        pub static $name: Variant<MeshConvergence> = Variant {
            slug: $slug,
            label: $label,
            brief: $brief,
            spec: $spec,
        };
    };
}

mesh_variant!(
    GRADED,
    "mesh_convergence/graded",
    "Mesh Convergence: Graded 0.2 mm (scenarios)",
    "The scenarios' graded mesh: 50 Ω-terminated line, Z0 vs Hammerstad-Jensen",
    TerminatedLineSpec::scenarios_mesh
);
mesh_variant!(
    FINER,
    "mesh_convergence/finer",
    "Mesh Convergence: Graded 0.1 mm (finer)",
    "Graded at 0.1 mm: Z0 against Hammerstad-Jensen",
    TerminatedLineSpec::finer
);
mesh_variant!(
    COARSER,
    "mesh_convergence/coarser",
    "Mesh Convergence: Graded 0.4 mm (coarser)",
    "Graded at 0.4 mm, two cells across the substrate",
    TerminatedLineSpec::coarser
);
mesh_variant!(
    AGGRESSIVE,
    "mesh_convergence/aggressive",
    "Mesh Convergence: Aggressive grading 0.2 mm",
    "Ratio-2 grading, 10 cells/λ: same Z0 as the scenarios' mesh with fewer cells",
    TerminatedLineSpec::aggressive
);
mesh_variant!(
    UNIFORM,
    "mesh_convergence/uniform",
    "Mesh Convergence: Uniform 0.2 mm",
    "Uniform 0.2 mm: same Z0 as the scenarios' mesh",
    TerminatedLineSpec::uniform
);

/// The line's two-plane `Z0` and how far it rang down.
#[derive(Clone, Debug)]
pub struct MeshConvergenceMeasured {
    /// Median over the usable bins; NaN with fewer than 8 of them.
    pub z0_ohms: f64,
    pub usable_bins: usize,
    /// Largest `|V1|` over the last 10% of the run, as % of its peak.
    pub tail_pct_of_peak: f64,
}

impl ScenarioFamily for MeshConvergence {
    type Spec = TerminatedLineSpec;
    type Run = TerminatedLineScenario;
    type Measured = MeshConvergenceMeasured;

    const NAMESPACE: &'static str = "mesh_convergence";
    const CATEGORY: &'static str = "8. Mesh Convergence";
    const DESCRIPTION: &'static str = "FR-4 microstrip terminated in 50 Ω at both ends; Z0 read from two planes on the line, compared with Hammerstad-Jensen and with the same line on other meshes.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<MeshConvergence>; 5] =
            [&GRADED, &FINER, &COARSER, &AGGRESSIVE, &UNIFORM];
        &VARIANTS
    }

    fn tier(spec: &TerminatedLineSpec) -> Tier {
        if spec.resolution_m < TerminatedLineSpec::SCENARIOS_RESOLUTION_M { Tier::Standard } else { Tier::Quick }
    }

    fn title(spec: &TerminatedLineSpec) -> String {
        format!("Mesh Convergence: {}", spec.label())
    }

    fn compile_scene(spec: &TerminatedLineSpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.compile().map(|(g, d, r)| (g.scene, d, r)))
    }

    fn build(
        spec: &TerminatedLineSpec,
        stream: GpuStream,
    ) -> Result<(Simulation, TerminatedLineScenario), String> {
        TerminatedLineScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let run = cx.run;
        vec![
            InfoRow::new("Mesh", cx.spec.label()),
            InfoRow::new(
                "Cells",
                format!(
                    "{} ({:.0}-{:.0} µm)",
                    run.cells,
                    run.min_cell_m * 1e6,
                    run.max_cell_m * 1e6
                ),
            ),
            InfoRow::new("Terminations", "50 Ω source, 50 Ω load"),
            InfoRow::new(
                "Z0 (Hammerstad-Jensen)",
                format!("{:.2} Ω, εeff {:.3}", run.z0_hj, run.eps_eff),
            ),
        ]
    }

    /// `Z0` within the resolution's tolerance of Hammerstad-Jensen (2.5% with 8+ cells across
    /// the substrate, 5% with 4+, else 10%), and a line that rang down.
    fn expectations(spec: &TerminatedLineSpec) -> Vec<Expect<MeshConvergenceMeasured>> {
        let Ok(hj) = microstrip_hammerstad_jensen(
            TerminatedLineSpec::TRACE_WIDTH_M,
            TerminatedLineSpec::SUBSTRATE_HEIGHT_M,
            f64::from(TerminatedLineSpec::EPSILON_R),
            0.0,
        ) else {
            return Vec::new();
        };
        vec![
            Expect::near(
                "Z0 vs Hammerstad-Jensen",
                |m: &MeshConvergenceMeasured| m.z0_ohms,
                hj.z0_ohms,
                spec.z0_tolerance() * hj.z0_ohms,
            )
            .digits(2)
            .unit("Ω"),
            Expect::below("Line rang down", |m: &MeshConvergenceMeasured| m.tail_pct_of_peak, 1.0)
                .digits(2)
                .unit("% of peak"),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<MeshConvergenceMeasured, Pending> {
        let (run, dt) = (cx.run, cx.dt);
        let [(v1, i1), (v2, i2)] = [0, 1].map(|k| run.ports[k].extract_vi_from_history());
        let n = v1.len().min(v2.len());
        if n < run.pulse.len() {
            *run.measurement() = Measurement::default();
            return Err(Pending(format!(
                "{}: running the line down ({n} / {} steps)...",
                cx.spec.label(),
                run.pulse.len()
            )));
        }

        let peak = v1.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let tail = v1[n * 9 / 10..n].iter().fold(0.0f64, |m, v| m.max(v.abs()));

        let (freqs, v1f, i1f) = compute_port_spectrum(&v1[..n], &i1[..n], dt, 1, 1 << 14);
        let (_, v2f, i2f) = compute_port_spectrum(&v2[..n], &i2[..n], dt, 1, 1 << 14);
        let f_max = TerminatedLineSpec::F_MAX_HZ;
        let beta_l = |f: f64| {
            2.0 * std::f64::consts::PI
                * f
                * run.eps_eff.sqrt()
                * TerminatedLineSpec::PORT_SEPARATION_M
                / C0_SI
        };
        let sq = |c: Complex64| c * c;
        let curve: Vec<[f64; 2]> = (0..freqs.len())
            .filter(|&k| {
                (0.05 * f_max..=0.4 * f_max).contains(&freqs[k])
                    && beta_l(freqs[k]).sin().abs() >= 0.7
            })
            .map(|k| {
                let z0 = ((sq(v1f[k]) - sq(v2f[k])) / (sq(i1f[k]) - sq(i2f[k])))
                    .sqrt()
                    .re;
                [freqs[k] * 1e-9, z0]
            })
            .collect();
        let values: Vec<f64> = curve.iter().map(|p| p[1]).collect();
        let z0 = (values.len() >= 8).then(|| median(&values));
        *run.measurement() = Measurement {
            z0_ohms: z0,
            z0_curve: curve,
        };
        Ok(MeshConvergenceMeasured {
            z0_ohms: z0.unwrap_or(f64::NAN),
            usable_bins: values.len(),
            tail_pct_of_peak: 100.0 * tail / peak.max(f64::MIN_POSITIVE),
        })
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&MeshConvergenceMeasured>) -> Vec<PlotData> {
        let (run, dt) = (cx.run, cx.dt);
        let to_ps = |t: usize| t as f64 * dt * 1e12;
        let trace = |k: usize| -> Vec<[f64; 2]> {
            let (v, _) = run.ports[k].extract_vi_from_history();
            v.iter().enumerate().map(|(t, &v)| [to_ps(t), v]).collect()
        };
        let mut plots = vec![PlotData {
            title: "Port voltages".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "V".to_owned(),
            series: vec![
                PlotSeries::solid("V1(t)", trace(0)),
                PlotSeries::solid("V2(t)", trace(1)),
            ],
        }];
        if measured.is_some() {
            let curve = run.measurement().z0_curve.clone();
            let theory = curve.iter().map(|p| [p[0], run.z0_hj]).collect();
            plots.push(PlotData {
                title: "Line impedance Z0(f)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Z0 (Ω)".to_owned(),
                series: vec![
                    PlotSeries::solid("FDTD (two-plane)", curve),
                    PlotSeries::dashed("Hammerstad-Jensen", theory),
                ],
            });
        }
        plots
    }

    fn summary(cx: Cx<'_, Self>, m: &MeshConvergenceMeasured) -> String {
        let z0_hj = cx.run.z0_hj;
        if m.z0_ohms.is_finite() {
            format!(
                "{}: Z0 = {:.2} Ω vs {z0_hj:.2} Ω Hammerstad-Jensen ({:+.1}%)",
                cx.spec.label(),
                m.z0_ohms,
                100.0 * (m.z0_ohms / z0_hj - 1.0)
            )
        } else {
            format!(
                "{}: Z0 could not be measured ({} usable bins)",
                cx.spec.label(),
                m.usable_bins
            )
        }
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut TerminatedLineSpec, ui: &mut egui::Ui) {
        editor::render_terminated_line_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    #![allow(unused_imports)]
    use gpu_common::primitives::Axis3D;

    use super::*;
    use crate::editors::*;

    pub(super) fn render_terminated_line_editor(ui: &mut egui::Ui, spec: &mut TerminatedLineSpec) {
        egui::Grid::new("cfg:terminated_line")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Mesh");
                egui::ComboBox::from_id_salt("cfg:terminated_line:mesh")
                    .selected_text(spec.mesh.label())
                    .show_ui(ui, |ui| {
                        for kind in LineMeshKind::ALL {
                            ui.selectable_value(&mut spec.mesh, kind, kind.label());
                        }
                    });
                ui.end_row();

                ui.label("Resolution (mm)");
                let mut r_mm = spec.resolution_m * 1e3;
                if ui
                    .add(
                        egui::DragValue::new(&mut r_mm)
                            .speed(0.01)
                            .range(0.05..=0.8),
                    )
                    .changed()
                {
                    spec.resolution_m = r_mm * 1e-3;
                }
                ui.end_row();
            });
        ui.weak(format!(
            "FR-4 line, {:.1} mm trace on {:.1} mm substrate, 50 Ω at both ends. Allowed Z0 error at this resolution: ±{:.1}%.",
            TerminatedLineSpec::TRACE_WIDTH_M * 1e3,
            TerminatedLineSpec::SUBSTRATE_HEIGHT_M * 1e3,
            100.0 * spec.z0_tolerance()
        ));
    }
}
