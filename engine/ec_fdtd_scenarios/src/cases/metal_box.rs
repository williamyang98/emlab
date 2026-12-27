//! A closed metal box that rings at its resonances: exact, with and without losses.
//!
//! A current across the middle of the box, along one axis, only starts resonances whose field is along that axis. So
//! three of them, along X, Y and Z, start three resonances that don't disturb each other. After the pulse, each voltage
//! across the box is one wave that fades, whose frequency and decay are compared with the formula.

use std::f64::consts::PI;

use ec_fdtd_3d::{
    Aabb, ContinuousScene, Material, Measure, Mesher, ScaledProbe, Shape, SourceId, cpml::EPSILON_0, features::ProbeId,
    probes::ProbeHandle, runner::SourceHandle, simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::{
    ComparedWith, CompiledScene,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{InfoRow, PlotData, PlotSeries},
    rf_math::{Complex64, box_resonance_hz, permittivity_with_loss, recommended_gaussian_pulse},
};

/// Half waves along each axis of the resonance whose field is along X, Y and Z.
const MODES: [[u32; 3]; 3] = [[0, 1, 1], [1, 0, 1], [1, 1, 0]];
/// The pulse is centred this many standard deviations after the start, and over as long after that.
const PULSE_SIGMAS: f64 = 5.0;
/// Time of the ringing that is measured, in periods of the lowest resonance.
const PERIODS: f64 = 40.0;
const DECAY_TOLERANCE: f64 = 1e-3;
/// What a box without losses may still lose (1/s).
const NO_DECAY: f64 = 1e5;

#[derive(Clone, Debug, PartialEq)]
pub struct MetalBoxSpec {
    pub epsilon_r: f32,
    pub mu_r: f32,
    /// Conductivity of what is in the box (S/m).
    pub sigma: f32,
    /// At 10 GHz, as `epsilon_r`.
    pub loss_tangent: f32,
    /// Largest cell.
    pub cell_m: f64,
    /// With cells of half the size in one corner.
    pub is_uneven: bool,
}

impl Default for MetalBoxSpec {
    fn default() -> Self {
        Self::air()
    }
}

/// What a wave that fades is: `exp(-decay t) cos(2 pi f t)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ringing {
    pub frequency_hz: f64,
    pub decay_per_s: f64,
}

impl MetalBoxSpec {
    pub const SIZE_M: [f64; 3] = [30e-3, 20e-3, 12e-3];
    pub const CELL_M: f64 = 1e-3;

    pub fn air() -> Self {
        Self {
            epsilon_r: 1.0,
            mu_r: 1.0,
            sigma: 0.0,
            loss_tangent: 0.0,
            cell_m: Self::CELL_M,
            is_uneven: false,
        }
    }

    pub fn fine() -> Self {
        Self { cell_m: 0.5 * Self::CELL_M, ..Self::air() }
    }

    pub fn uneven() -> Self {
        Self { is_uneven: true, ..Self::air() }
    }

    /// As much loss as FR-4 at the lowest resonance, but as a conductivity.
    pub fn conductive() -> Self {
        Self { epsilon_r: 4.4, sigma: 0.02, ..Self::air() }
    }

    pub fn fr4() -> Self {
        Self { epsilon_r: 4.4, loss_tangent: 0.02, ..Self::air() }
    }

    pub fn magnetic() -> Self {
        Self { mu_r: 2.0, ..Self::air() }
    }

    /// The exact ringing with the field along `axis`.
    pub fn exact(&self, axis: Axis3D) -> Ringing {
        let mode = MODES[axis as usize];
        let without_loss = box_resonance_hz(Self::SIZE_M, mode, self.epsilon_r.into(), self.mu_r.into());
        let (epsilon_r, loss_tangent) = (f64::from(self.epsilon_r), f64::from(self.loss_tangent));
        let jw = |f: Complex64| 2.0 * PI * Complex64::i() * f;
        // The material changes with the frequency, which a wave that fades makes complex
        let mut f = Complex64::from(without_loss);
        for _ in 0..50 {
            let epsilon = permittivity_with_loss(epsilon_r, loss_tangent, f)
                + f64::from(self.sigma) / (jw(f) * f64::from(EPSILON_0));
            f = without_loss / (epsilon / epsilon_r).sqrt();
        }
        Ringing { frequency_hz: f.re, decay_per_s: 2.0 * PI * f.im }
    }

    fn exact_of_all(&self) -> [Ringing; 3] {
        Axis3D::ALL.map(|axis| self.exact(axis))
    }

    /// What cells of this size are off by in theory, as a part of the frequency: waves in a grid are a little slow.
    /// With half the cell size it is a quarter. Smaller cells in a corner and longer time steps only make it less.
    fn frequency_tolerance(&self, axis: Axis3D) -> f64 {
        let waves_per_m = Self::SIZE_M.iter().zip(MODES[axis as usize]).map(|(size, n)| PI * f64::from(n) / size);
        let (squares, fourths) = waves_per_m.fold((0.0, 0.0), |(a, b), k| (a + k.powi(2), b + k.powi(4)));
        self.cell_m.powi(2) * fourths / (24.0 * squares)
    }

    /// Reaches the highest of the three resonances.
    fn f_max_hz(&self) -> f64 {
        1.1 * self.exact_of_all().iter().map(|exact| exact.frequency_hz).fold(0.0, f64::max)
    }

    fn geometry(&self) -> (ContinuousScene, [(SourceId, ProbeId); 3]) {
        let (size, wall) = (Self::SIZE_M, 2.0 * self.cell_m);
        let mut scene = ContinuousScene::new();
        scene.add(Material::pec(), Shape::cuboid([-wall; 3], size.map(|s| s + wall)));
        let filling = Material::dielectric("Filling", self.epsilon_r, self.sigma, self.mu_r, [0.4, 0.6, 0.9, 0.3])
            .with_loss_tangent(self.loss_tangent);
        scene.add(filling, Shape::cuboid([0.0; 3], size));
        let features = Axis3D::ALL.map(|axis| {
            // From wall to wall through the middle
            let (mut lo, mut hi) = (size.map(|s| 0.5 * s), size.map(|s| 0.5 * s));
            (lo[axis as usize], hi[axis as usize]) = (0.0, size[axis as usize]);
            let across = Aabb::cuboid(lo, hi);
            (scene.add_source(across, axis), scene.add_probe(across, Measure::Voltage(axis)))
        });
        (scene, features)
    }

    fn mesh_of(&self, scene: &ContinuousScene) -> Result<CompiledScene, String> {
        let mut mesher = Mesher::new(self.f_max_hz()).resolution(self.cell_m).max_cell(self.cell_m);
        if self.is_uneven {
            let corner = Aabb::cuboid([0.0; 3], Self::SIZE_M.map(|s| s / 3.0));
            mesher = mesher.refine(corner, 0.5 * self.cell_m);
        }
        let (discrete, report) = mesher.mesh(scene)?;
        Ok((scene.clone(), discrete, report))
    }
}

pub struct MetalBoxRun {
    sources: Vec<SourceHandle>,
    /// The voltages across the box along X, Y and Z.
    voltages: [ScaledProbe; 3],
    pulse: Vec<f32>,
    pulse_end_s: f64,
    total_steps: usize,
    cells: usize,
    z_mid: usize,
}

impl LiveRun for MetalBoxRun {
    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.voltages.iter().map(|v| &v.handle).collect()
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        self.pulse.get(step).copied().unwrap_or(0.0)
    }

    fn recommended_steps(&self) -> usize {
        self.total_steps
    }

    fn suggested_z_slice(&self) -> usize {
        self.z_mid
    }

    fn pulse_duration_s(&self, _dt: f64) -> Option<f64> {
        Some(self.pulse_end_s)
    }
}

/// How much of a wave of `frequency_hz` is in `samples`, with its phase at the first one. Other frequencies are kept
/// out by a window without steps.
fn part_at(samples: &[f64], frequency_hz: f64, dt: f64) -> Complex64 {
    let n = samples.len() as f64;
    let weighted = samples.iter().enumerate().map(|(k, v)| {
        let window = 1.0 - (2.0 * PI * (k as f64 + 0.5) / n).cos();
        Complex64::cis(-2.0 * PI * frequency_hz * k as f64 * dt).scale(window * v)
    });
    weighted.sum()
}

/// The wave near `expected_hz` in `samples`. From one half of them to the other, its phase gives the frequency and its
/// size the decay.
fn fit_ringing(samples: &[f64], expected_hz: f64, dt: f64) -> Option<Ringing> {
    // The longer they are, the more exact, but a phase can't be told from one that is a whole turn further. So first
    // with a few periods.
    let first = (12.0 / (expected_hz * dt)) as usize;
    if samples.len() < first {
        return None;
    }
    let mut fit = Ringing { frequency_hz: expected_hz, decay_per_s: 0.0 };
    for len in [first, samples.len().min(3 * first), samples.len()] {
        let half = len / 2;
        let half_s = half as f64 * dt;
        let [early, late] = [&samples[..half], &samples[half..2 * half]].map(|s| part_at(s, fit.frequency_hz, dt));
        // `part_at` counts the time from the start of its samples
        let turned = late / early * Complex64::cis(-2.0 * PI * fit.frequency_hz * half_s);
        fit = Ringing {
            frequency_hz: fit.frequency_hz + turned.arg() / (2.0 * PI * half_s),
            decay_per_s: -turned.norm().ln() / half_s,
        };
    }
    Some(fit)
}

/// A box of metal.
pub struct MetalBox;

pub static AIR: Variant<MetalBox> = Variant {
    slug: "metal_box/air",
    label: "Metal Box: Air",
    brief: "Resonances of a closed metal box, exact",
    spec: MetalBoxSpec::air,
};
pub static AIR_FINE: Variant<MetalBox> = Variant {
    slug: "metal_box/air_fine",
    label: "Metal Box: Air, Fine Cells",
    brief: "Same box with half the cell size: a quarter of the error",
    spec: MetalBoxSpec::fine,
};
pub static UNEVEN: Variant<MetalBox> = Variant {
    slug: "metal_box/uneven",
    label: "Metal Box: Uneven Cells",
    brief: "Same box with smaller cells in one corner",
    spec: MetalBoxSpec::uneven,
};
pub static LOSSY: Variant<MetalBox> = Variant {
    slug: "metal_box/lossy",
    label: "Metal Box: Conductive Filling",
    brief: "How fast a conductive filling makes the ringing fade, exact",
    spec: MetalBoxSpec::conductive,
};
pub static FR4: Variant<MetalBox> = Variant {
    slug: "metal_box/fr4",
    label: "Metal Box: FR-4 with Loss Tangent",
    brief: "How fast the loss tangent of FR-4 makes the ringing fade, exact",
    spec: MetalBoxSpec::fr4,
};
pub static MAGNETIC: Variant<MetalBox> = Variant {
    slug: "metal_box/magnetic",
    label: "Metal Box: Magnetic Filling",
    brief: "Resonances with a filling of μr 2, exact",
    spec: MetalBoxSpec::magnetic,
};

#[derive(Clone, Debug)]
pub struct MetalBoxMeasured {
    /// With the field along X, Y and Z.
    pub ringing: [Ringing; 3],
}

impl ScenarioFamily for MetalBox {
    type Spec = MetalBoxSpec;
    type Run = MetalBoxRun;
    type Measured = MetalBoxMeasured;

    const NAMESPACE: &'static str = "metal_box";
    const CATEGORY: &'static str = "11. Metal Box";
    const DESCRIPTION: &'static str = "Closed metal box that rings at three resonances, with the field along X, Y and \
                                       Z. Compares their frequency and decay with exact formulas.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<MetalBox>; 6] = [&AIR, &AIR_FINE, &UNEVEN, &LOSSY, &FR4, &MAGNETIC];
        &VARIANTS
    }

    fn title(spec: &MetalBoxSpec) -> String {
        let [x, y, z] = MetalBoxSpec::SIZE_M.map(|s| s * 1e3);
        format!("Metal box of {x:.0} × {y:.0} × {z:.0} mm, cells of {:.2} mm", spec.cell_m * 1e3)
    }

    fn compile_scene(spec: &MetalBoxSpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.mesh_of(&spec.geometry().0))
    }

    fn build(spec: &MetalBoxSpec, stream: GpuStream) -> Result<(Simulation, MetalBoxRun), String> {
        let (scene, features) = spec.geometry();
        let (_, discrete, report) = spec.mesh_of(&scene)?;
        let sim = discrete.bake_simulation(stream)?;
        let dt = sim.dt();
        let mut sources = Vec::new();
        let mut voltages = Vec::new();
        for (source, voltage) in features {
            sources.push(sim.source(source).ok_or("a source was not baked")?);
            voltages.push(sim.probe(voltage).ok_or("a probe was not baked")?.clone());
        }
        let voltages = <[ScaledProbe; 3]>::try_from(voltages).map_err(|_| "expected three voltages")?;

        let attenuation_db = 20.0;
        let sigma_s = (attenuation_db / 10.0 * 10f64.ln()).sqrt() / (2.0 * PI * spec.f_max_hz());
        let pulse_end_s = 2.0 * PULSE_SIGMAS * sigma_s;
        let pulse_steps = (pulse_end_s / dt).ceil() as usize;
        let pulse =
            recommended_gaussian_pulse(dt, spec.f_max_hz(), pulse_steps, 1.0, attenuation_db, PULSE_SIGMAS);
        let lowest_hz = spec.exact(Axis3D::Z).frequency_hz;
        let size = report.grid.size;
        let run = MetalBoxRun {
            sources,
            voltages,
            pulse,
            pulse_end_s,
            total_steps: pulse_steps + (PERIODS / (lowest_hz * dt)).ceil() as usize,
            cells: size.x * size.y * size.z,
            z_mid: size.z / 2,
        };
        Ok((sim, run))
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let mut rows = vec![InfoRow::new("Cells", format!("{}", cx.run.cells))];
        for (axis, exact) in Axis3D::ALL.into_iter().zip(cx.spec.exact_of_all()) {
            let fades = match exact.decay_per_s {
                0.0 => String::new(),
                decay => format!(", fades to 37 % in {:.2} ns", 1e9 / decay),
            };
            let text = format!("{:.3} GHz{fades}", exact.frequency_hz * 1e-9);
            rows.push(InfoRow::new(format!("Exact, field along {}", axis.label()), text));
        }
        rows
    }

    fn expectations(spec: &MetalBoxSpec) -> Vec<Expect<MetalBoxMeasured>> {
        type Read = fn(&MetalBoxMeasured) -> f64;
        let read: [(Read, Read); 3] = [
            (|m| m.ringing[0].frequency_hz * 1e-9, |m| m.ringing[0].decay_per_s * 1e-9),
            (|m| m.ringing[1].frequency_hz * 1e-9, |m| m.ringing[1].decay_per_s * 1e-9),
            (|m| m.ringing[2].frequency_hz * 1e-9, |m| m.ringing[2].decay_per_s * 1e-9),
        ];
        let mut checks = Vec::new();
        for (axis, (frequency, decay)) in Axis3D::ALL.into_iter().zip(read) {
            let (exact, label) = (spec.exact(axis), axis.label());
            let ghz = exact.frequency_hz * 1e-9;
            checks.push(
                Expect::near(format!("Resonance along {label}"), frequency, ghz, spec.frequency_tolerance(axis) * ghz)
                    .digits(4)
                    .unit("GHz"),
            );
            // A loss tangent takes the same part of each period, so a lower frequency in the grid also means less of it
            let from_frequency = if spec.loss_tangent > 0.0 { spec.frequency_tolerance(axis) } else { 0.0 };
            let tolerance = ((DECAY_TOLERANCE + from_frequency) * exact.decay_per_s).max(NO_DECAY) * 1e-9;
            checks.push(
                Expect::near(format!("Decay along {label}"), decay, exact.decay_per_s * 1e-9, tolerance)
                    .digits(5)
                    .unit("1/ns"),
            );
        }
        checks
    }

    fn measure(cx: Cx<'_, Self>) -> Result<MetalBoxMeasured, Pending> {
        let start = cx.run.pulse.len();
        let mut ringing = Vec::new();
        for (axis, voltage) in Axis3D::ALL.into_iter().zip(&cx.run.voltages) {
            let samples: Vec<f64> = voltage.history().into_iter().skip(start).map(|(_, v)| v).collect();
            let fit = fit_ringing(&samples, cx.spec.exact(axis).frequency_hz, cx.dt);
            ringing.push(fit.ok_or_else(|| Pending("Waiting for a few periods after the pulse...".to_owned()))?);
        }
        Ok(MetalBoxMeasured { ringing: [ringing[0], ringing[1], ringing[2]] })
    }

    fn settled(cx: Cx<'_, Self>, _m: &MetalBoxMeasured) -> bool {
        cx.run.voltages.iter().all(|v| v.history().len() >= cx.run.total_steps)
    }

    fn plots(cx: Cx<'_, Self>, _measured: Option<&MetalBoxMeasured>) -> Vec<PlotData> {
        let plot = |(axis, voltage): (Axis3D, &ScaledProbe)| {
            let history: Vec<f64> = voltage.history().into_iter().map(|(_, v)| v).collect();
            let ns = |k: usize| k as f64 * cx.dt * 1e9;
            let start = cx.run.pulse.len();
            let ringing = history.get(start..).unwrap_or_default();
            let exact = cx.spec.exact(axis);
            // From its size in the first period
            let period = (1.0 / (exact.frequency_hz * cx.dt)) as usize;
            let peak = ringing.iter().take(period).fold(0.0, |peak: f64, v| peak.max(v.abs()));
            let envelope =
                (0..ringing.len()).map(|k| [ns(start + k), peak * (-exact.decay_per_s * k as f64 * cx.dt).exp()]);
            PlotData {
                title: format!("Voltage along {}", axis.label()),
                x_label: "Time (ns)".to_owned(),
                y_label: "V".to_owned(),
                series: vec![
                    PlotSeries::solid("FDTD", history.iter().enumerate().map(|(k, &v)| [ns(k), v]).collect()),
                    PlotSeries::dashed("Exact decay", envelope.collect()),
                ],
            }
        };
        Axis3D::ALL.into_iter().zip(&cx.run.voltages).map(plot).collect()
    }

    fn summary(cx: Cx<'_, Self>, m: &MetalBoxMeasured) -> String {
        let errors = Axis3D::ALL.into_iter().zip(&m.ringing).map(|(axis, ringing)| {
            let error = ringing.frequency_hz / cx.spec.exact(axis).frequency_hz - 1.0;
            format!("{} {:+.3} %", axis.label(), 100.0 * error)
        });
        format!("Resonances against the exact ones: {}", errors.collect::<Vec<_>>().join(", "))
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut MetalBoxSpec, ui: &mut egui::Ui) {
        egui::Grid::new("cfg:metal_box").num_columns(2).show(ui, |ui| {
            for (label, value, range) in [
                ("Filling εr", &mut spec.epsilon_r, 1.0..=20.0),
                ("Filling μr", &mut spec.mu_r, 1.0..=20.0),
                ("Conductivity (S/m)", &mut spec.sigma, 0.0..=0.1),
                ("Loss tangent", &mut spec.loss_tangent, 0.0..=0.1),
            ] {
                ui.label(label);
                ui.add(egui::DragValue::new(value).speed(0.01).range(range));
                ui.end_row();
            }
            crate::editors::mm_row(ui, "Cells (mm)", &mut spec.cell_m, 0.25..=2.0);
            ui.label("Smaller cells in a corner");
            ui.checkbox(&mut spec.is_uneven, "");
            ui.end_row();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wave_that_fades_is_measured_exactly() {
        let (dt, exact) = (1e-12, Ringing { frequency_hz: 9.03e9, decay_per_s: 2.5e8 });
        let wave = |k: usize, wave: Ringing| {
            let t = k as f64 * dt;
            (-wave.decay_per_s * t).exp() * (2.0 * PI * wave.frequency_hz * t + 0.4).cos()
        };
        // A little of the next resonance is in it too
        let other = Ringing { frequency_hz: 16.8e9, decay_per_s: 2.5e8 };
        let samples: Vec<f64> = (0..4000).map(|k| wave(k, exact) + 0.1 * wave(k, other)).collect();
        let fit = fit_ringing(&samples, 9.2e9, dt).unwrap();
        assert!((fit.frequency_hz / exact.frequency_hz - 1.0).abs() < 1e-5, "{fit:?}");
        assert!((fit.decay_per_s / exact.decay_per_s - 1.0).abs() < 1e-3, "{fit:?}");
        assert!(fit_ringing(&samples[..100], 9.2e9, dt).is_none());
    }

    #[test]
    fn the_exact_ringing_agrees_with_the_formulas_for_one_kind_of_loss() {
        let spec = MetalBoxSpec::conductive();
        let without_loss = box_resonance_hz(MetalBoxSpec::SIZE_M, MODES[2], 4.4, 1.0);
        let decay = f64::from(spec.sigma) / (2.0 * f64::from(spec.epsilon_r) * f64::from(EPSILON_0));
        let ringing = spec.exact(Axis3D::Z);
        assert!((ringing.decay_per_s / decay - 1.0).abs() < 1e-9, "{ringing:?}");
        let slowed = (without_loss.powi(2) - (decay / (2.0 * PI)).powi(2)).sqrt();
        assert!((ringing.frequency_hz / slowed - 1.0).abs() < 1e-7, "{ringing:?}");

        // A small loss tangent takes half of itself times the frequency, up to its square
        let ringing = MetalBoxSpec::fr4().exact(Axis3D::Z);
        let epsilon = permittivity_with_loss(4.4, 0.02, ringing.frequency_hz);
        let decay = PI * ringing.frequency_hz * -epsilon.im / epsilon.re;
        assert!((ringing.decay_per_s / decay - 1.0).abs() < 0.01, "{ringing:?}, {decay}");
    }
}
