//! A coaxial line, round and square: both have an exact impedance. The square one follows the cells, and the round one
//! tests cells that are partly copper.
//!
//! The line runs into the absorber at both ends. The launch is four sources around the inner conductor, as one alone
//! would also start waves that go round it.

use std::f64::consts::PI;

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, Material, Measure, Mesher, ScaledProbe, Shape, SourceId, cpml::PmlConfig, features::ProbeId,
    probes::ProbeHandle, runner::SourceHandle, simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::{
    ComparedWith, CompiledScene, Tier,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{InfoRow, PlotData, PlotSeries},
    rf_math::{
        C0_SI, extract_two_port_network, median, recommended_gaussian_pulse, round_coax_z0, square_coax_z0,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoaxShape {
    Round,
    Square,
}

impl CoaxShape {
    /// From the axis to the inner and the outer conductor, along Y and Z.
    fn radii_m(self) -> [f64; 2] {
        match self {
            Self::Round => [0.5e-3, 1.75e-3],
            Self::Square => [0.5e-3, 1.0e-3],
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Round => "Round",
            Self::Square => "Square",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoaxLineSpec {
    pub shape: CoaxShape,
    /// Cells across the cross-section.
    pub cell_m: f64,
}

impl Default for CoaxLineSpec {
    fn default() -> Self {
        Self { shape: CoaxShape::Round, cell_m: Self::CELL_M }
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
    pub const EPSILON_R: f32 = 2.1;
    /// 8 across the inner conductor.
    pub const CELL_M: f64 = 0.125e-3;
    const LAUNCH_X_M: f64 = 2.0e-3;
    /// More than the diameter from the launch, where the field of a single source has become that of the line.
    const PLANES_X_M: [f64; 2] = [6.0e-3, 11.0e-3];
    const LENGTH_M: f64 = 13.0e-3;
    const F_MAX_HZ: f64 = 20e9;
    const PML_CELLS: usize = 10;

    /// Exact.
    pub fn z0_ohms(&self) -> f64 {
        let ([inner, outer], er) = (self.shape.radii_m(), f64::from(Self::EPSILON_R));
        match self.shape {
            CoaxShape::Round => round_coax_z0(inner, outer, er),
            CoaxShape::Square => square_coax_z0(2.0 * inner, 2.0 * outer, er),
        }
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
        }
    }

    fn geometry(&self) -> (ContinuousScene, CoaxFeatures) {
        let ([inner, outer], length) = (self.shape.radii_m(), Self::LENGTH_M);
        let square = |r: f64| Shape::cuboid([0.0, -r, -r], [length, r, r]);
        let conductor = |r: f64| match self.shape {
            CoaxShape::Round => Shape::cylinder(Axis3D::X, [0.5 * length, 0.0, 0.0], r, length),
            CoaxShape::Square => square(r),
        };
        let mut scene = ContinuousScene::new();
        scene.add(Material::pec(), square(outer + 2.0 * self.cell_m));
        scene.add(
            Material::dielectric("PTFE", Self::EPSILON_R, 0.0, 1.0, [0.9, 0.9, 0.85, 0.3]),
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
        // The loop around the inner conductor may be anywhere between the two
        let ring = ((0.5 * (inner + outer)) / self.cell_m).round() * self.cell_m;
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
        let r = self.shape.radii_m()[1] + 2.0 * self.cell_m;
        let everywhere = Aabb::cuboid([0.0, -r, -r], [Self::LENGTH_M, r, r]);
        let (discrete, report) = Mesher::new(Self::F_MAX_HZ)
            .max_step(everywhere, Axis3D::X, self.cell_m.max(0.5 * Self::CELL_M))
            .max_step(everywhere, Axis3D::Y, self.cell_m)
            .max_step(everywhere, Axis3D::Z, self.cell_m)
            .pml_axis(Axis3D::X, Self::PML_CELLS)
            .pml_through_axis(Axis3D::X, true, true)
            .pml_settings(PmlConfig { epsilon_r_eff: Self::EPSILON_R, ..PmlConfig::default() })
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

const fn round(cell_m: f64) -> CoaxLineSpec {
    CoaxLineSpec { shape: CoaxShape::Round, cell_m }
}

const fn square(cell_m: f64) -> CoaxLineSpec {
    CoaxLineSpec { shape: CoaxShape::Square, cell_m }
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

#[derive(Clone, Debug)]
pub struct CoaxLineMeasured {
    pub z0_ohms: f64,
    pub eps_eff: f64,
    /// `[GHz, Ω]`.
    pub z0_curve: Vec<[f64; 2]>,
}

impl ScenarioFamily for CoaxLine {
    type Spec = CoaxLineSpec;
    type Run = CoaxLineRun;
    type Measured = CoaxLineMeasured;

    const NAMESPACE: &'static str = "coax_line";
    const CATEGORY: &'static str = "12. Coaxial Line";
    const DESCRIPTION: &'static str = "Round or square coaxial line, comparing its impedance and effective \
                                       permittivity with exact formulas.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<CoaxLine>; 6] =
            [&ROUND_8, &ROUND_16, &ROUND_32, &SQUARE_8, &SQUARE_16, &SQUARE_32];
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

        // The pulse, and the way to the far end and a half more
        let (sigmas, attenuation_db) = (5.0, 20.0);
        let sigma_s = (attenuation_db / 10.0 * 10f64.ln()).sqrt() / (2.0 * PI * CoaxLineSpec::F_MAX_HZ);
        let transit_s = CoaxLineSpec::LENGTH_M * f64::from(CoaxLineSpec::EPSILON_R).sqrt() / C0_SI;
        let steps = ((2.0 * sigmas * sigma_s + 1.5 * transit_s) / dt).ceil() as usize;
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
            InfoRow::new("Across", format!("{inner:.2} mm in {outer:.2} mm, PTFE")),
            InfoRow::new("Exact", format!("{:.2} Ω, eps_eff = {:.3}", cx.spec.z0_ohms(), CoaxLineSpec::EPSILON_R)),
        ]
    }

    fn expectations(spec: &CoaxLineSpec) -> Vec<Expect<CoaxLineMeasured>> {
        let (z0_ohms, er) = (spec.z0_ohms(), f64::from(CoaxLineSpec::EPSILON_R));
        let [z0_tolerance, er_tolerance] = spec.tolerances();
        vec![
            Expect::near("Z0", |m: &CoaxLineMeasured| m.z0_ohms, z0_ohms, z0_tolerance * z0_ohms)
                .digits(2)
                .unit("Ω"),
            Expect::near("eps_eff", |m: &CoaxLineMeasured| m.eps_eff, er, er_tolerance * er),
        ]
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
        let [[v1, i1], [v2, i2]] = &samples;
        let [x1, x2] = CoaxLineSpec::PLANES_X_M;
        let net = extract_two_port_network(v1, i1, v2, i2, cx.dt, x2 - x1, Some(cx.spec.z0_ohms()), 1, 8192);
        let band = |f: f64| (2e9..=15e9).contains(&f);
        let bins: Vec<usize> = (0..net.freqs_hz.len()).filter(|&k| band(net.freqs_hz[k])).collect();
        // Without its phase, as the current is measured half a cell and half a step away from the voltage
        let z0_curve: Vec<[f64; 2]> =
            bins.iter().map(|&k| [net.freqs_hz[k] * 1e-9, net.z0_port1[k].norm()]).collect();
        Ok(CoaxLineMeasured {
            z0_ohms: median(&z0_curve.iter().map(|p| p[1]).collect::<Vec<_>>()),
            eps_eff: median(&bins.iter().map(|&k| net.eps_eff[k]).collect::<Vec<_>>()),
            z0_curve,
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
            let exact = m.z0_curve.iter().map(|&[f, _]| [f, cx.spec.z0_ohms()]).collect();
            plots.push(PlotData {
                title: "Z0(f)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Z0 (Ω)".to_owned(),
                series: vec![PlotSeries::solid("FDTD", m.z0_curve.clone()), PlotSeries::dashed("Exact", exact)],
            });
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
                for shape in [CoaxShape::Round, CoaxShape::Square] {
                    ui.selectable_value(&mut spec.shape, shape, shape.name());
                }
            });
            ui.end_row();
            crate::editors::mm_row(ui, "Cells (mm)", &mut spec.cell_m, 0.03..=0.25);
        });
    }
}
