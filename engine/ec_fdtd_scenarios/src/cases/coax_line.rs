//! A coaxial line, round and square: both have an exact impedance. The square one follows the cells. The round one, and
//! a square one that is turned by 45°, test cells that are partly copper.
//!
//! The line runs into the absorber at both ends. The launch is four sources around the inner conductor, as one alone
//! would also start waves that go round it.
//!
//! One filled with FR-4 has the loss of its dielectric, and some are made of steel, which loses 6 times what copper does.
//! Both losses are exact too.

use std::f64::consts::{PI, SQRT_2};

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, Material, Measure, Mesher, ScaledProbe, Shape, SourceId, scene::Profile2d, cpml::PmlConfig, features::ProbeId,
    probes::ProbeHandle, runner::SourceHandle, simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::{
    ComparedWith, CompiledScene, Tier,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{InfoRow, PlotData, PlotSeries},
    rf_math::{
        C0_SI, Complex64, CopperSurface, MU_0_SI, extract_two_port_network, median, permittivity_with_loss,
        recommended_gaussian_pulse, round_coax_z0, square_coax_z0,
    },
};

/// As a part of the loss. The cells slow the wave down by 1 %, so it also loses 1 % more on the way.
const LOSS_TOLERANCE: f64 = 0.02;
/// Of steel conductors.
const STEEL_LOSS_TOLERANCE: f64 = 0.06;
/// Stainless steel.
const STEEL_S_M: f64 = 1.4e6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoaxShape {
    Round,
    Square,
    /// By 45°, so that none of its sides follows the grid.
    TurnedSquare,
}

impl CoaxShape {
    /// From the axis to the inner and the outer conductor, at right angles to its sides.
    fn radii_m(self) -> [f64; 2] {
        match self {
            Self::Round => [0.5e-3, 1.75e-3],
            Self::Square => [0.5e-3, 1.0e-3],
            // The upright loop for the current has to fit between the two. The formula is still good to about 0.06 %.
            Self::TurnedSquare => [0.5e-3, 1.2e-3],
        }
    }

    /// The same along Y and Z.
    fn reach_m(self) -> [f64; 2] {
        let to_corner = if self == Self::TurnedSquare { SQRT_2 } else { 1.0 };
        self.radii_m().map(|r| r * to_corner)
    }

    /// Exact.
    fn z0_ohms(self, [inner, outer]: [f64; 2], epsilon_r: f64) -> f64 {
        match self {
            Self::Round => round_coax_z0(inner, outer, epsilon_r),
            Self::Square | Self::TurnedSquare => square_coax_z0(2.0 * inner, 2.0 * outer, epsilon_r),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Round => "Round",
            Self::Square => "Square",
            Self::TurnedSquare => "Turned square",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoaxLineSpec {
    pub shape: CoaxShape,
    /// Cells across the cross-section.
    pub cell_m: f64,
    /// Of the filling, at 10 GHz.
    pub epsilon_r: f32,
    pub loss_tangent: f32,
    /// Whether both conductors are of steel, and not perfect.
    pub is_steel: bool,
}

impl Default for CoaxLineSpec {
    fn default() -> Self {
        round(Self::CELL_M)
    }
}

struct CoaxFeatures {
    /// Outwards along +Y, +Z, -Y and -Z.
    launch: [SourceId; 4],
    /// Voltage and current at the first and the second plane.
    planes: [[ProbeId; 2]; 2],
}

impl CoaxLineSpec {
    /// PTFE, as in most cables.
    pub const PTFE_EPSILON_R: f32 = 2.1;
    /// 8 across the inner conductor.
    pub const CELL_M: f64 = 0.125e-3;
    const LAUNCH_X_M: f64 = 2.0e-3;
    /// More than the diameter from the launch, where the field of a single source has become that of the line.
    const PLANES_X_M: [f64; 2] = [6.0e-3, 11.0e-3];
    const LENGTH_M: f64 = 13.0e-3;
    const F_MAX_HZ: f64 = 20e9;
    const PML_CELLS: usize = 10;
    /// Where the loss is compared.
    const LOSS_AT_HZ: [f64; 3] = [5e9, 10e9, 20e9];

    pub fn fr4() -> Self {
        Self { epsilon_r: 4.4, loss_tangent: 0.02, ..Self::default() }
    }

    fn filling(&self) -> &'static str {
        if self.epsilon_r == Self::PTFE_EPSILON_R { "PTFE" } else { "Filling" }
    }

    /// How much slower the filling makes waves at `freq_hz` than at 10 GHz. Without loss it is 1.
    fn filling_ratio(&self, freq_hz: f64) -> Complex64 {
        permittivity_with_loss(1.0, self.loss_tangent.into(), freq_hz).sqrt()
    }

    /// How much slower waves are than at 10 GHz with perfect conductors.
    fn index_ratio(&self, freq_hz: f64) -> Complex64 {
        self.filling_ratio(freq_hz) * self.conductor_ratio(freq_hz)
    }

    /// How much higher the impedance is than at 10 GHz with perfect conductors.
    fn z0_ratio(&self, freq_hz: f64) -> f64 {
        (self.conductor_ratio(freq_hz) / self.filling_ratio(freq_hz)).norm()
    }

    fn surface(&self) -> Option<CopperSurface> {
        self.is_steel.then_some(CopperSurface { conductivity_s_m: STEEL_S_M, roughness_m: 0.0 })
    }

    /// What the conductors make of both the impedance and the index: they go with the root of the impedance along the
    /// line.
    fn conductor_ratio(&self, freq_hz: f64) -> Complex64 {
        let Some(surface) = self.surface() else { return Complex64::ONE };
        // The inductance of a metre over that of free space, and how it grows when both surfaces recede
        let inductance = |by: f64| {
            let [inner, outer] = self.shape.radii_m();
            self.shape.z0_ohms([inner - by, outer + by], 1.0) / (MU_0_SI * C0_SI)
        };
        let step = 1e-7;
        let squares_per_m = (inductance(step) - inductance(-step)) / (2.0 * step);
        let own = Complex64::new(0.0, 2.0 * PI * freq_hz * MU_0_SI * inductance(0.0));
        (1.0 + surface.impedance_ohms(freq_hz) * squares_per_m / own).sqrt()
    }

    fn has_loss(&self) -> bool {
        self.loss_tangent > 0.0 || self.is_steel
    }

    fn loss_tolerance(&self) -> f64 {
        if self.is_steel { STEEL_LOSS_TOLERANCE } else { LOSS_TOLERANCE }
    }

    /// From the first plane to the second, exact.
    fn loss_db(&self, freq_hz: f64) -> f64 {
        let [x1, x2] = Self::PLANES_X_M;
        let index = f64::from(self.epsilon_r).sqrt() * self.index_ratio(freq_hz);
        let nepers = -2.0 * PI * freq_hz / C0_SI * index.im * (x2 - x1);
        20.0 * nepers * std::f64::consts::LOG10_E
    }

    /// Exact, at 10 GHz.
    pub fn z0_ohms(&self) -> f64 {
        self.shape.z0_ohms(self.shape.radii_m(), self.epsilon_r.into())
    }

    pub fn cells_across_inner(&self) -> f64 {
        2.0 * self.shape.radii_m()[0] / self.cell_m
    }

    /// Just above what the impedance and the permittivity are off by now, as a part of them. It falls with the size of
    /// the cells, so a result that doesn't get closer with smaller ones fails.
    ///
    /// Round copper cuts cells, and those with little left get a bit too much inductance to stay stable. This also slows
    /// down the wave, and gets less with finer cells more slowly than what the square line is off by.
    fn tolerances(&self) -> [f64; 2] {
        let finer = self.cell_m / Self::CELL_M;
        match self.shape {
            CoaxShape::Round => [0.014, 0.023].map(|with_8_cells| with_8_cells * finer.powf(2.0 / 3.0)),
            CoaxShape::Square => [0.03 * finer, 0.002],
            CoaxShape::TurnedSquare => [0.015 * finer, 0.002],
        }
    }

    fn geometry(&self) -> (ContinuousScene, CoaxFeatures) {
        let ([inner, outer], length) = (self.shape.reach_m(), Self::LENGTH_M);
        let square = |r: f64| Shape::cuboid([0.0, -r, -r], [length, r, r]);
        let conductor = |r: f64| match self.shape {
            CoaxShape::Round => Shape::cylinder(Axis3D::X, [0.5 * length, 0.0, 0.0], r, length),
            CoaxShape::Square => square(r),
            CoaxShape::TurnedSquare => {
                let profile = Profile2d::Polygon { vertices: vec![[r, 0.0], [0.0, r], [-r, 0.0], [0.0, -r]] };
                Shape::Extruded2d { axis: Axis3D::X, range: (0.0, length), profile }
            }
        };
        let mut scene = ContinuousScene::new();
        scene.copper_surface = self.surface();
        scene.add(Material::pec(), square(outer + 2.0 * self.cell_m));
        scene.add(
            Material::dielectric(self.filling(), self.epsilon_r, 0.0, 1.0, [0.9, 0.9, 0.85, 0.3])
                .with_loss_tangent(self.loss_tangent),
            conductor(outer),
        );
        scene.add(Material::pec(), conductor(inner));

        let x = Self::LAUNCH_X_M;
        let launch = [
            scene.add_source(Aabb::cuboid([x, inner, 0.0], [x, outer, 0.0]), Axis3D::Y),
            scene.add_source(Aabb::cuboid([x, 0.0, inner], [x, 0.0, outer]), Axis3D::Z),
            scene.add_source(Aabb::cuboid([x, -outer, 0.0], [x, -inner, 0.0]), Axis3D::Y),
            scene.add_source(Aabb::cuboid([x, 0.0, -outer], [x, 0.0, -inner]), Axis3D::Z),
        ];
        // The loop around the inner conductor may be anywhere between the two, with its corners too
        let to_corner = if self.shape == CoaxShape::TurnedSquare { 0.5 * outer } else { outer };
        let ring = ((0.5 * (inner + to_corner)) / self.cell_m).round() * self.cell_m;
        let planes = Self::PLANES_X_M.map(|x| {
            // From the axis, as a conductor may end a cell before or after its radius. There is no field in it.
            let gap = Aabb::cuboid([x, 0.0, 0.0], [x, 0.0, outer + self.cell_m]);
            let around = Aabb::cuboid([x, -ring, -ring], [x, ring, ring]);
            [
                scene.add_probe(gap, Measure::Voltage(Axis3D::Z)),
                scene.add_probe(around, Measure::Current(Axis3D::X)),
            ]
        });
        (scene, CoaxFeatures { launch, planes })
    }

    fn mesh_of(&self, scene: &ContinuousScene) -> Result<CompiledScene, String> {
        let r = self.shape.reach_m()[1] + 2.0 * self.cell_m;
        let everywhere = Aabb::cuboid([0.0, -r, -r], [Self::LENGTH_M, r, r]);
        let (discrete, report) = Mesher::new(Self::F_MAX_HZ)
            .max_step(everywhere, Axis3D::X, self.cell_m.max(0.5 * Self::CELL_M))
            .max_step(everywhere, Axis3D::Y, self.cell_m)
            .max_step(everywhere, Axis3D::Z, self.cell_m)
            .pml_axis(Axis3D::X, Self::PML_CELLS)
            .pml_through_axis(Axis3D::X, true, true)
            .pml_settings(PmlConfig { epsilon_r_eff: self.epsilon_r, ..PmlConfig::default() })
            .mesh(scene)?;
        Ok((scene.clone(), discrete, report))
    }
}

pub struct CoaxLineRun {
    launch: [SourceHandle; 4],
    planes: [[ScaledProbe; 2]; 2],
    pulse: Vec<f32>,
    cells: usize,
    z_mid: usize,
}

impl LiveRun for CoaxLineRun {
    fn sources(&self) -> &[SourceHandle] {
        &self.launch
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.planes.iter().flatten().map(|probe| &probe.handle).collect()
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        let outwards = if source_idx < 2 { 1.0 } else { -1.0 };
        outwards * self.pulse.get(step).copied().unwrap_or(0.0)
    }

    fn recommended_steps(&self) -> usize {
        self.pulse.len()
    }

    fn suggested_z_slice(&self) -> usize {
        self.z_mid
    }
}

/// A coaxial line.
pub struct CoaxLine;

const fn steel(line: CoaxLineSpec) -> CoaxLineSpec {
    CoaxLineSpec { is_steel: true, ..line }
}

const fn turned(cell_m: f64) -> CoaxLineSpec {
    CoaxLineSpec { shape: CoaxShape::TurnedSquare, ..round(cell_m) }
}

const fn round(cell_m: f64) -> CoaxLineSpec {
    CoaxLineSpec { shape: CoaxShape::Round, cell_m, epsilon_r: CoaxLineSpec::PTFE_EPSILON_R, loss_tangent: 0.0, is_steel: false }
}

const fn square(cell_m: f64) -> CoaxLineSpec {
    CoaxLineSpec { shape: CoaxShape::Square, ..round(cell_m) }
}

pub static ROUND_8: Variant<CoaxLine> = Variant {
    slug: "coax_line/round_8_cells",
    label: "Coax: Round, 8 Cells Across",
    brief: "Impedance of a round coax, exact, in coarse cells",
    spec: || round(CoaxLineSpec::CELL_M),
};
pub static ROUND_16: Variant<CoaxLine> = Variant {
    slug: "coax_line/round_16_cells",
    label: "Coax: Round, 16 Cells Across",
    brief: "Same round coax in half the cell size",
    spec: || round(0.5 * CoaxLineSpec::CELL_M),
};
pub static ROUND_32: Variant<CoaxLine> = Variant {
    slug: "coax_line/round_32_cells",
    label: "Coax: Round, 32 Cells Across",
    brief: "Same round coax in a quarter of the cell size",
    spec: || round(0.25 * CoaxLineSpec::CELL_M),
};
pub static SQUARE_8: Variant<CoaxLine> = Variant {
    slug: "coax_line/square_8_cells",
    label: "Coax: Square, 8 Cells Across",
    brief: "Impedance of a square coax, exact, in coarse cells",
    spec: || square(CoaxLineSpec::CELL_M),
};
pub static SQUARE_16: Variant<CoaxLine> = Variant {
    slug: "coax_line/square_16_cells",
    label: "Coax: Square, 16 Cells Across",
    brief: "Same square coax in half the cell size",
    spec: || square(0.5 * CoaxLineSpec::CELL_M),
};
pub static SQUARE_32: Variant<CoaxLine> = Variant {
    slug: "coax_line/square_32_cells",
    label: "Coax: Square, 32 Cells Across",
    brief: "Same square coax in a quarter of the cell size",
    spec: || square(0.25 * CoaxLineSpec::CELL_M),
};
pub static TURNED_8: Variant<CoaxLine> = Variant {
    slug: "coax_line/turned_8_cells",
    label: "Coax: Square at 45°, 8 Cells Across",
    brief: "Impedance of a square coax turned by 45°, exact, in coarse cells",
    spec: || turned(CoaxLineSpec::CELL_M),
};
pub static TURNED_16: Variant<CoaxLine> = Variant {
    slug: "coax_line/turned_16_cells",
    label: "Coax: Square at 45°, 16 Cells Across",
    brief: "Same turned coax in half the cell size",
    spec: || turned(0.5 * CoaxLineSpec::CELL_M),
};
pub static ROUND_FR4: Variant<CoaxLine> = Variant {
    slug: "coax_line/round_fr4",
    label: "Coax: Round, Filled with FR-4",
    brief: "Loss of a coax in a dielectric with a loss tangent, exact",
    spec: CoaxLineSpec::fr4,
};
pub static ROUND_STEEL: Variant<CoaxLine> = Variant {
    slug: "coax_line/round_steel",
    label: "Coax: Round, of Steel",
    brief: "Loss of round conductors, exact",
    spec: || steel(round(CoaxLineSpec::CELL_M)),
};
pub static SQUARE_STEEL: Variant<CoaxLine> = Variant {
    slug: "coax_line/square_steel",
    label: "Coax: Square, of Steel",
    brief: "Loss of conductors with corners, exact",
    spec: || steel(square(CoaxLineSpec::CELL_M)),
};
pub static TURNED_STEEL: Variant<CoaxLine> = Variant {
    slug: "coax_line/turned_steel",
    label: "Coax: Square at 45°, of Steel",
    brief: "Loss of conductors with corners between the cells, exact",
    spec: || steel(turned(CoaxLineSpec::CELL_M)),
};

#[derive(Clone, Debug)]
pub struct CoaxLineMeasured {
    pub z0_ohms: f64,
    pub eps_eff: f64,
    /// `[GHz, Ω]`.
    pub z0_curve: Vec<[f64; 2]>,
    /// `[GHz, dB]` from the first plane to the second.
    pub loss_curve: Vec<[f64; 2]>,
    /// At `LOSS_AT_HZ`.
    pub loss_db: [f64; 3],
}

impl ScenarioFamily for CoaxLine {
    type Spec = CoaxLineSpec;
    type Run = CoaxLineRun;
    type Measured = CoaxLineMeasured;

    const NAMESPACE: &'static str = "coax_line";
    const CATEGORY: &'static str = "12. Coaxial Line";
    const DESCRIPTION: &'static str = "Round or square coaxial line, also turned by 45°, comparing its impedance and effective \
                                       permittivity with exact formulas.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<CoaxLine>; 12] = [
            &ROUND_8, &ROUND_16, &ROUND_32, &SQUARE_8, &SQUARE_16, &SQUARE_32, &TURNED_8, &TURNED_16, &ROUND_FR4,
            &ROUND_STEEL, &SQUARE_STEEL, &TURNED_STEEL,
        ];
        &VARIANTS
    }

    fn title(spec: &CoaxLineSpec) -> String {
        format!("{} coax, {:.0} cells across the inner conductor", spec.shape.name(), spec.cells_across_inner())
    }

    fn tier(spec: &CoaxLineSpec) -> Tier {
        if spec.cell_m < 0.4 * CoaxLineSpec::CELL_M { Tier::Standard } else { Tier::Quick }
    }

    fn compile_scene(spec: &CoaxLineSpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.mesh_of(&spec.geometry().0))
    }

    fn build(spec: &CoaxLineSpec, stream: GpuStream) -> Result<(Simulation, CoaxLineRun), String> {
        let (scene, features) = spec.geometry();
        let (_, discrete, report) = spec.mesh_of(&scene)?;
        let sim = discrete.bake_simulation(stream)?;
        let dt = sim.dt();
        let source = |id| sim.source(id).ok_or("a source was not baked");
        let probe = |id| sim.probe(id).cloned().ok_or("a probe was not baked");
        let [a, b, c, d] = features.launch;
        let [[v1, i1], [v2, i2]] = features.planes;

        // The pulse, and the way to the far end and a half more. The small loss at low frequencies needs a longer record.
        let transits = if spec.has_loss() { 6.0 } else { 1.5 };
        let (sigmas, attenuation_db) = (5.0, 20.0);
        let sigma_s = (attenuation_db / 10.0 * 10f64.ln()).sqrt() / (2.0 * PI * CoaxLineSpec::F_MAX_HZ);
        let transit_s = CoaxLineSpec::LENGTH_M * f64::from(spec.epsilon_r).sqrt() / C0_SI;
        let steps = ((2.0 * sigmas * sigma_s + transits * transit_s) / dt).ceil() as usize;
        let size = report.grid.size;
        let run = CoaxLineRun {
            launch: [source(a)?, source(b)?, source(c)?, source(d)?],
            planes: [[probe(v1)?, probe(i1)?], [probe(v2)?, probe(i2)?]],
            pulse: recommended_gaussian_pulse(dt, CoaxLineSpec::F_MAX_HZ, steps, 1.0, attenuation_db, sigmas),
            cells: size.x * size.y * size.z,
            z_mid: report.grid.cell_at(Vector3::new(CoaxLineSpec::LAUNCH_X_M, 0.0, 0.5 * spec.cell_m))?.z,
        };
        Ok((sim, run))
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let [inner, outer] = cx.spec.shape.radii_m().map(|r| 2e3 * r);
        vec![
            InfoRow::new("Cells", format!("{} ({:.0} µm)", cx.run.cells, cx.spec.cell_m * 1e6)),
            InfoRow::new("Across", format!("{inner:.2} mm in {outer:.2} mm, {}", cx.spec.filling())),
            InfoRow::new("Exact", format!("{:.2} Ω, eps_eff = {:.3}", cx.spec.z0_ohms(), cx.spec.epsilon_r)),
        ]
    }

    fn expectations(spec: &CoaxLineSpec) -> Vec<Expect<CoaxLineMeasured>> {
        let (z0_ohms, er) = (spec.z0_ohms(), f64::from(spec.epsilon_r));
        let [z0_tolerance, er_tolerance] = spec.tolerances();
        let mut checks = vec![
            Expect::near("Z0", |m: &CoaxLineMeasured| m.z0_ohms, z0_ohms, z0_tolerance * z0_ohms)
                .digits(2)
                .unit("Ω"),
            Expect::near("eps_eff", |m: &CoaxLineMeasured| m.eps_eff, er, er_tolerance * er),
        ];
        if spec.has_loss() {
            let read: [fn(&CoaxLineMeasured) -> f64; 3] = [|m| m.loss_db[0], |m| m.loss_db[1], |m| m.loss_db[2]];
            for (freq_hz, read) in CoaxLineSpec::LOSS_AT_HZ.into_iter().zip(read) {
                let exact = spec.loss_db(freq_hz);
                let label = format!("Loss at {:.0} GHz", freq_hz * 1e-9);
                checks.push(Expect::near(label, read, exact, spec.loss_tolerance() * exact).digits(4).unit("dB"));
            }
        }
        checks
    }

    fn measure(cx: Cx<'_, Self>) -> Result<CoaxLineMeasured, Pending> {
        let run = cx.run;
        let samples = cx.run.planes.each_ref().map(|plane| {
            plane.each_ref().map(|probe| probe.history().into_iter().map(|(_, v)| v).collect::<Vec<_>>())
        });
        let len = samples.iter().flatten().map(Vec::len).min().unwrap_or(0);
        if len < run.pulse.len() {
            return Err(Pending(format!("Propagating pulse ({len} / {} steps)...", run.pulse.len())));
        }
        // Lines with resistance keep a small voltage that fades slowly. The record cuts it off, and that step would be in
        // all of the spectrum. The change from sample to sample has none, and it is the same factor for all four.
        let samples = samples.map(|plane| {
            plane.map(|samples| samples.windows(2).map(|pair| pair[1] - pair[0]).collect::<Vec<_>>())
        });
        let [[v1, i1], [v2, i2]] = &samples;
        let [x1, x2] = CoaxLineSpec::PLANES_X_M;
        let net = extract_two_port_network(v1, i1, v2, i2, cx.dt, x2 - x1, Some(cx.spec.z0_ohms()), 1, 8192);
        let band = |f: f64| (2e9..=15e9).contains(&f);
        let bins: Vec<usize> = (0..net.freqs_hz.len()).filter(|&k| band(net.freqs_hz[k])).collect();
        // Without its phase, as the current is measured half a cell and half a step away from the voltage
        let z0_curve: Vec<[f64; 2]> =
            bins.iter().map(|&k| [net.freqs_hz[k] * 1e-9, net.z0_port1[k].norm()]).collect();
        // Materials with loss change with the frequency, so each is brought to 10 GHz and perfect conductors
        let index_ratio = |k: usize| cx.spec.index_ratio(net.freqs_hz[k]);
        let z0_ohms: Vec<f64> = bins.iter().zip(&z0_curve).map(|(&k, p)| p[1] / cx.spec.z0_ratio(net.freqs_hz[k])).collect();
        let eps_eff: Vec<f64> = bins.iter().map(|&k| net.eps_eff[k] / index_ratio(k).re.powi(2)).collect();
        // With the currents too, a small echo from the absorber doesn't matter
        let loss = |k: usize| {
            let [v1, i1, v2, i2] = [&net.v1_f, &net.i1_f, &net.v2_f, &net.i2_f].map(|spectrum| spectrum[k]);
            let cosh = (v1 * i1 + v2 * i2) / (v1 * i2 + v2 * i1);
            20.0 * cosh.acosh().re.abs() * std::f64::consts::LOG10_E
        };
        let bin_hz = net.freqs_hz[1];
        let loss_db = CoaxLineSpec::LOSS_AT_HZ.map(|f| {
            let (k, part) = ((f / bin_hz) as usize, (f / bin_hz).fract());
            loss(k) * (1.0 - part) + loss(k + 1) * part
        });
        Ok(CoaxLineMeasured {
            z0_ohms: median(&z0_ohms),
            eps_eff: median(&eps_eff),
            z0_curve,
            loss_curve: bins.iter().map(|&k| [net.freqs_hz[k] * 1e-9, loss(k)]).collect(),
            loss_db,
        })
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&CoaxLineMeasured>) -> Vec<PlotData> {
        let trace = |probe: &ScaledProbe| {
            let ps = |k: usize| k as f64 * cx.dt * 1e12;
            probe.history().into_iter().enumerate().map(|(k, (_, v))| [ps(k), v]).collect()
        };
        let mut plots = vec![PlotData {
            title: "Voltages".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "V".to_owned(),
            series: vec![
                PlotSeries::solid("First plane", trace(&cx.run.planes[0][0])),
                PlotSeries::solid("Second plane", trace(&cx.run.planes[1][0])),
            ],
        }];
        if let Some(m) = measured {
            let exact = m.z0_curve.iter().map(|&[f, _]| [f, cx.spec.z0_ohms() * cx.spec.z0_ratio(f * 1e9)]);
            plots.push(PlotData {
                title: "Z0(f)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Z0 (Ω)".to_owned(),
                series: vec![PlotSeries::solid("FDTD", m.z0_curve.clone()), PlotSeries::dashed("Exact", exact.collect())],
            });
            if cx.spec.has_loss() {
                let exact = m.loss_curve.iter().map(|&[f, _]| [f, cx.spec.loss_db(f * 1e9)]);
                plots.push(PlotData {
                    title: "Loss between the planes".to_owned(),
                    x_label: "Frequency (GHz)".to_owned(),
                    y_label: "Loss (dB)".to_owned(),
                    series: vec![
                        PlotSeries::solid("FDTD", m.loss_curve.clone()),
                        PlotSeries::dashed("Exact", exact.collect()),
                    ],
                });
            }
        }
        plots
    }

    fn summary(cx: Cx<'_, Self>, m: &CoaxLineMeasured) -> String {
        let exact = cx.spec.z0_ohms();
        let error = 100.0 * (m.z0_ohms / exact - 1.0);
        format!("{}: {:.2} Ω vs {exact:.2} Ω ({error:+.2} %)", Self::title(cx.spec), m.z0_ohms)
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut CoaxLineSpec, ui: &mut egui::Ui) {
        egui::Grid::new("cfg:coax_line").num_columns(2).show(ui, |ui| {
            ui.label("Shape");
            ui.horizontal(|ui| {
                for shape in [CoaxShape::Round, CoaxShape::Square, CoaxShape::TurnedSquare] {
                    ui.selectable_value(&mut spec.shape, shape, shape.name());
                }
            });
            ui.end_row();
            crate::editors::mm_row(ui, "Cells (mm)", &mut spec.cell_m, 0.03..=0.25);
            for (label, value, range) in [
                ("Filling εr", &mut spec.epsilon_r, 1.0..=5.0),
                ("Loss tangent", &mut spec.loss_tangent, 0.0..=0.1),
            ] {
                ui.label(label);
                ui.add(egui::DragValue::new(value).speed(0.005).range(range));
                ui.end_row();
            }
            ui.label("Conductors");
            ui.checkbox(&mut spec.is_steel, "Of steel");
            ui.end_row();
        });
    }
}
