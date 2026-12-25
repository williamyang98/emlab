//! Single-ended FR-4 microstrip CPML absorption & rebound regression scenario along any
//! Cartesian axis (`X`, `Y`, or `Z`).
//!
//! Verifies that energy launched onto a transmission line extending into both `-` and `+` CPML
//! boundaries decays cleanly to zero rather than lingering inside the CPML slabs and shooting
//! back into the simulation interior.

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::{DEFAULT_CPML_ALPHA_FACTOR, PmlConfig},
    field_component::FieldVector,
    grid::FR4_EPSILON_R,
    lumped::PecSheet,
    probes::{ProbeHandle, VectorProbeHandle, VectorProbeSpec},
    runner::{DiscreteScene, SourceHandle, SourceSpec},
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};
use ndarray::s;

use crate::{
    ComparedWith,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    reflection_steps,
    report::{InfoRow, PlotData, PlotSeries},
};

const CPML_LINE_PULSE_STEPS: usize = 181;

/// Excitation waveform for [`CpmlLineScenario`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpmlLinePulse {
    /// DC-coupled Gaussian pulse (stricter test for CFS-CPML low-frequency / DC slow-wave rebound).
    GaussianDc,
    /// Zero-DC-mean differentiated Gaussian pulse (tests deep CPML attenuation down to < -80 dB).
    BipolarZeroDc,
}

impl CpmlLinePulse {
    pub fn label(self) -> &'static str {
        match self {
            Self::GaussianDc => "Gaussian (DC-coupled)",
            Self::BipolarZeroDc => "Bipolar (Zero-DC)",
        }
    }
}

/// Editable specification for the X/Y/Z transmission-line CPML absorption regression scenario.
#[derive(Clone, Debug, PartialEq)]
pub struct CpmlLineSpec {
    pub axis: Axis3D,
    pub pml_cells: usize,
    pub cell_size_m: f32,
    pub epsilon_r: f32,
    /// CFS pole-shift ratio `alpha_max / sigma_max` (defaults to [`DEFAULT_CPML_ALPHA_FACTOR`]).
    pub alpha_factor: f32,
    pub pulse: CpmlLinePulse,
    /// Number of full round-trip line reflections simulated after the pulse completes.
    pub max_reflections: f64,
    /// Spatial subsampling stride `(s, s, s)` applied to interior/domain energy probes (`1` = full).
    pub probe_spatial_stride: u32,
    /// Temporal subsampling stride applied to interior/domain energy probes (`1` = every step).
    pub probe_sample_stride: u32,
}

impl Default for CpmlLineSpec {
    fn default() -> Self {
        Self::along_axis(Axis3D::X)
    }
}

impl CpmlLineSpec {
    pub fn along_axis(axis: Axis3D) -> Self {
        Self {
            axis,
            pml_cells: 8,
            cell_size_m: 0.2e-3,
            epsilon_r: FR4_EPSILON_R,
            alpha_factor: DEFAULT_CPML_ALPHA_FACTOR,
            pulse: CpmlLinePulse::GaussianDc,
            max_reflections: 3.5,
            probe_spatial_stride: 2,
            probe_sample_stride: 4,
        }
    }

    pub fn grid_size(&self) -> Vector3<usize> {
        match self.axis {
            Axis3D::X => Vector3::new(64, 36, 28),
            Axis3D::Y => Vector3::new(36, 64, 28),
            Axis3D::Z => Vector3::new(28, 36, 64),
        }
    }

    pub fn line_length_m(&self) -> f64 {
        let len_cells = match self.axis {
            Axis3D::X => self.grid_size().x,
            Axis3D::Y => self.grid_size().y,
            Axis3D::Z => self.grid_size().z,
        };
        // Distance from centered launch source to the outer CPML wall on either side.
        ((len_cells / 2) as f64) * (self.cell_size_m as f64)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.pml_cells < 2 || self.pml_cells > 10 {
            return Err(format!(
                "pml_cells must be in 2..=10 for this geometry (got {})",
                self.pml_cells
            ));
        }
        if !self.cell_size_m.is_finite() || self.cell_size_m <= 0.0 {
            return Err("cell_size_m must be finite and > 0".to_owned());
        }
        if !self.epsilon_r.is_finite() || self.epsilon_r < 1.0 {
            return Err("epsilon_r must be finite and >= 1.0".to_owned());
        }
        if !self.alpha_factor.is_finite() || self.alpha_factor < 0.0 {
            return Err("alpha_factor must be finite and >= 0.0".to_owned());
        }
        if !self.max_reflections.is_finite() || self.max_reflections <= 0.0 {
            return Err("max_reflections must be finite and > 0".to_owned());
        }
        if self.probe_spatial_stride == 0 || self.probe_sample_stride == 0 {
            return Err("probe strides must be >= 1".to_owned());
        }
        Ok(())
    }
}

/// Transmission-line CPML absorption & anti-rebound regression scenario along X, Y, or Z.
pub struct CpmlLineScenario {
    spec: CpmlLineSpec,
    dt: f64,
    sources: Vec<SourceHandle>,
    int_v: VectorProbeHandle,
    int_i: VectorProbeHandle,
    all_v: VectorProbeHandle,
}

impl CpmlLineScenario {
    pub fn build(stream: GpuStream, spec: CpmlLineSpec) -> Result<(Simulation, Self), String> {
        spec.validate()?;
        let size = spec.grid_size();

        let (gnd_sheet, trace_sheet, src_off, src_sz, src_dir) = match spec.axis {
            Axis3D::X => (
                PecSheet::xy(11, 0..size.x, 0..size.y),
                PecSheet::xy(15, 0..size.x, 16..20),
                Vector3::new((size.x / 2) as u32, 16, 11),
                Vector3::new(1u32, 5, 4),
                Axis3D::Z,
            ),
            Axis3D::Y => (
                PecSheet::xy(11, 0..size.x, 0..size.y),
                PecSheet::xy(15, 16..20, 0..size.y),
                Vector3::new(16u32, (size.y / 2) as u32, 11),
                Vector3::new(5u32, 1, 4),
                Axis3D::Z,
            ),
            Axis3D::Z => (
                PecSheet::yz(11, 0..size.y, 0..size.z),
                PecSheet::yz(15, 16..20, 0..size.z),
                Vector3::new(11u32, 16, (size.z / 2) as u32),
                Vector3::new(4u32, 5, 1),
                Axis3D::X,
            ),
        };

        let mut pml = PmlConfig::uniform(spec.pml_cells);
        pml.alpha_factor = spec.alpha_factor;
        pml.epsilon_r_eff = (0.5 * (spec.epsilon_r + 1.0)).max(1.0);

        let mut setup = DiscreteScene::uniform(
            size,
            Vector3::new(spec.cell_size_m, spec.cell_size_m, spec.cell_size_m),
        )?;
        setup.pml = pml;
        match spec.axis {
            Axis3D::X | Axis3D::Y => {
                setup
                    .epsilon_r
                    .slice_mut(s![11..15, .., ..])
                    .fill(spec.epsilon_r);
            }
            Axis3D::Z => {
                setup
                    .epsilon_r
                    .slice_mut(s![.., .., 11..15])
                    .fill(spec.epsilon_r);
            }
        }
        setup.add_pec_sheet(gnd_sheet)?;
        setup.add_pec_sheet(trace_sheet)?;

        let mut sim = setup.bake_simulation(stream)?;
        let dt = sim.dt();

        let src = sim.add_source(SourceSpec::new(
            "cpml_line_src",
            src_off,
            src_sz,
            src_dir,
            0.0,
        ))?;

        let int_v = sim.add_probe(
            VectorProbeSpec::interior_energy("int_v", FieldVector::Voltage)
                .with_uniform_stride(spec.probe_spatial_stride),
        )?;
        let int_i = sim.add_probe(
            VectorProbeSpec::interior_energy("int_i", FieldVector::Current)
                .with_uniform_stride(spec.probe_spatial_stride),
        )?;
        let all_v = sim.add_probe(
            VectorProbeSpec::domain_energy("all_v", FieldVector::Voltage)
                .with_uniform_stride(spec.probe_spatial_stride),
        )?;

        Ok((
            sim,
            Self {
                spec,
                dt,
                sources: vec![src],
                int_v,
                int_i,
                all_v,
            },
        ))
    }
}

impl LiveRun for CpmlLineScenario {
    fn suggested_z_slice(&self) -> usize {
        match self.spec.axis {
            Axis3D::X | Axis3D::Y => 13,
            Axis3D::Z => self.spec.grid_size().z / 2,
        }
    }

    fn recommended_steps(&self) -> usize {
        let eps_eff = (0.5 * (self.spec.epsilon_r as f64 + 1.0)).max(1.0);
        reflection_steps(
            self.spec.line_length_m(),
            eps_eff,
            self.spec.max_reflections,
            (CPML_LINE_PULSE_STEPS as f64) * self.dt,
            self.dt,
        )
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![
            &self.int_v.x,
            &self.int_v.y,
            &self.int_v.z,
            &self.int_i.x,
            &self.int_i.y,
            &self.int_i.z,
            &self.all_v.x,
            &self.all_v.y,
            &self.all_v.z,
        ]
    }

    fn sample_stride(&self) -> usize {
        self.spec.probe_sample_stride as usize
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        if step >= CPML_LINE_PULSE_STEPS {
            return 0.0;
        }
        let arg = (step as f32 - 90.0) / 18.0;
        match self.spec.pulse {
            CpmlLinePulse::GaussianDc => (-0.5 * arg * arg).exp(),
            CpmlLinePulse::BipolarZeroDc => -arg * (-0.5 * arg * arg).exp(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The family: its variants, what it measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// A microstrip running into the CPML at both ends, along one axis.
pub struct CpmlLine;

pub static ALONG_X: Variant<CpmlLine> = Variant {
    slug: "core/cpml_line_x",
    label: "CPML Decay: X-Axis Line",
    brief: "FR-4 microstrip into ±X CPML: full E/H decay & zero rebound",
    spec: || CpmlLineSpec::along_axis(Axis3D::X),
};

pub static ALONG_Y: Variant<CpmlLine> = Variant {
    slug: "core/cpml_line_y",
    label: "CPML Decay: Y-Axis Line",
    brief: "FR-4 microstrip into ±Y CPML: full E/H decay & zero rebound",
    spec: || CpmlLineSpec::along_axis(Axis3D::Y),
};

pub static ALONG_Z: Variant<CpmlLine> = Variant {
    slug: "core/cpml_line_z",
    label: "CPML Decay: Z-Axis Line",
    brief: "FR-4 microstrip into ±Z CPML: full E/H decay & zero rebound",
    spec: || CpmlLineSpec::along_axis(Axis3D::Z),
};

/// Energy samples needed before the decay can be read.
const MIN_SAMPLES: usize = 5;

/// The line's energy decay, each in dB relative to its peak.
#[derive(Clone, Debug)]
pub struct CpmlLineMeasured {
    pub all_finite: bool,
    /// Interior `E` and `H` energy at the last sample.
    pub interior_e_db: f64,
    pub interior_h_db: f64,
    /// The largest interior `E` energy over the last quarter of the run: a CPML rebound.
    pub late_max_db: f64,
    /// `E` energy over the whole domain, CPML included, at the last sample.
    pub domain_e_db: f64,
    /// `[step, dB]` curves.
    pub interior_e: Vec<[f64; 2]>,
    pub interior_h: Vec<[f64; 2]>,
    pub domain_e: Vec<[f64; 2]>,
}

impl CpmlLineSpec {
    /// How far the interior energy must decay, the most a late rebound may reach, and how far
    /// the whole domain's energy must decay (dB). A zero-DC pulse leaves no slow tail in the
    /// CPML, so it is held to much deeper decay.
    fn decay_limits_db(&self) -> (f64, f64, f64) {
        match self.pulse {
            CpmlLinePulse::GaussianDc => (-50.0, -45.0, -38.0),
            CpmlLinePulse::BipolarZeroDc => (-80.0, -65.0, -70.0),
        }
    }
}

impl ScenarioFamily for CpmlLine {
    type Spec = CpmlLineSpec;
    type Run = CpmlLineScenario;
    type Measured = CpmlLineMeasured;

    const NAMESPACE: &'static str = "core";
    const CATEGORY: &'static str = "1. Core Verification";
    const DESCRIPTION: &'static str = "Single-ended FR-4 microstrip extending into both CPML ends along X, Y, or Z to verify full energy absorption with zero boundary lingering or rebound.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Limits;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<CpmlLine>; 3] = [&ALONG_X, &ALONG_Y, &ALONG_Z];
        &VARIANTS
    }

    fn title(spec: &CpmlLineSpec) -> String {
        format!("CPML Decay: {:?}-Axis Line", spec.axis)
    }

    fn build(spec: &CpmlLineSpec, stream: GpuStream) -> Result<(Simulation, CpmlLineScenario), String> {
        CpmlLineScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let spec = cx.spec;
        let size = spec.grid_size();
        vec![
            InfoRow::new("Axis", format!("{:?}-axis propagation", spec.axis)),
            InfoRow::new("Grid", format!("{}×{}×{}", size.x, size.y, size.z)),
            InfoRow::new("Pulse", spec.pulse.label().to_owned()),
            InfoRow::new(
                "CPML",
                format!(
                    "{} cells, alpha_factor={:.4}",
                    spec.pml_cells, spec.alpha_factor
                ),
            ),
            InfoRow::new(
                "Probe Stride",
                format!(
                    "spatial {}³, temporal every {} step(s)",
                    spec.probe_spatial_stride, spec.probe_sample_stride
                ),
            ),
        ]
    }

    fn expectations(spec: &CpmlLineSpec) -> Vec<Expect<CpmlLineMeasured>> {
        let (interior, late, domain) = spec.decay_limits_db();
        let db = |e: Expect<CpmlLineMeasured>| e.digits(1).unit("dB");
        vec![
            Expect::holds("Fields finite", |m: &CpmlLineMeasured| m.all_finite).live(),
            db(Expect::below("Interior E decay", |m| m.interior_e_db, interior)),
            db(Expect::below("Interior H decay", |m| m.interior_h_db, interior)),
            db(Expect::below("No late CPML rebound", |m| m.late_max_db, late)),
            db(Expect::below("Full-domain E decay", |m| m.domain_e_db, domain)),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<CpmlLineMeasured, Pending> {
        let run = cx.run;
        let (int_v, int_i, all_v) = (run.int_v.history(), run.int_i.history(), run.all_v.history());
        let n = int_v.len().min(int_i.len()).min(all_v.len());
        if n < MIN_SAMPLES {
            return Err(Pending(format!(
                "Launching pulse along {:?}-axis ({}/{})...",
                cx.spec.axis,
                cx.step,
                run.recommended_steps()
            )));
        }

        let total = |v: cgmath::Vector3<f32>| (v.x as f64) + (v.y as f64) + (v.z as f64);
        let int_e: Vec<f64> = int_v[..n].iter().map(|s| total(s.value)).collect();
        let int_h: Vec<f64> = int_i[..n].iter().map(|s| total(s.value)).collect();
        let dom_e: Vec<f64> = all_v[..n].iter().map(|s| total(s.value)).collect();
        let steps: Vec<f64> = int_v[..n].iter().map(|s| (s.time / cx.dt).round()).collect();
        let all_finite = [&int_e, &int_h, &dom_e]
            .iter()
            .all(|curve| curve.iter().all(|v| v.is_finite()));

        let peak = |curve: &[f64]| curve.iter().copied().fold(1e-30f64, f64::max);
        let to_db = |v: f64, pk: f64| 10.0 * (v.max(1e-30) / pk).log10();
        let in_db = |curve: &[f64]| -> Vec<[f64; 2]> {
            let pk = peak(curve);
            steps
                .iter()
                .zip(curve)
                .map(|(&s, &v)| [s, to_db(v, pk)])
                .collect()
        };
        let (interior_e, interior_h, domain_e) = (in_db(&int_e), in_db(&int_h), in_db(&dom_e));
        let last = |curve: &[[f64; 2]]| curve.last().map_or(0.0, |p| p[1]);
        let late_max_db = to_db(peak(&int_e[(n * 3) / 4..]), peak(&int_e));

        Ok(CpmlLineMeasured {
            all_finite,
            interior_e_db: last(&interior_e),
            interior_h_db: last(&interior_h),
            late_max_db,
            domain_e_db: last(&domain_e),
            interior_e,
            interior_h,
            domain_e,
        })
    }

    /// The decay counts once the pulse and its reflections have had their recommended run.
    fn settled(cx: Cx<'_, Self>, _m: &CpmlLineMeasured) -> bool {
        cx.step >= cx.run.recommended_steps()
    }

    fn plots(_cx: Cx<'_, Self>, measured: Option<&CpmlLineMeasured>) -> Vec<PlotData> {
        let Some(m) = measured else {
            return Vec::new();
        };
        let energy_plot = |title: &str, series| PlotData {
            title: title.to_owned(),
            x_label: "Step".to_owned(),
            y_label: "Energy (dB rel. peak)".to_owned(),
            series,
        };
        vec![
            energy_plot(
                "Interior E & H Energy Decay (dB)",
                vec![
                    PlotSeries::solid("Interior E (Vx²+Vy²+Vz²)", m.interior_e.clone()),
                    PlotSeries::dashed("Interior H (Ix²+Iy²+Iz²)", m.interior_h.clone()),
                ],
            ),
            energy_plot(
                "Interior vs Full-Domain E Energy (dB)",
                vec![
                    PlotSeries::solid("Interior E", m.interior_e.clone()),
                    PlotSeries::dashed("Full Domain E (incl. CPML)", m.domain_e.clone()),
                ],
            ),
        ]
    }

    fn summary(cx: Cx<'_, Self>, m: &CpmlLineMeasured) -> String {
        format!(
            "{:?}-axis CPML decay ({}/{} steps, E_int={:.1} dB, H_int={:.1} dB, E_all={:.1} dB)",
            cx.spec.axis,
            cx.step,
            cx.run.recommended_steps(),
            m.interior_e_db,
            m.interior_h_db,
            m.domain_e_db
        )
    }

    #[cfg(feature = "ui")]
    fn edit(cfg: &mut CpmlLineSpec, ui: &mut egui::Ui) {
        egui::Grid::new("cfg:cpml_line")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Propagation Axis");
                egui::ComboBox::from_id_salt("cfg:cpml_line:axis")
                    .selected_text(format!("{:?}", cfg.axis))
                    .show_ui(ui, |ui| {
                        for axis in Axis3D::ALL {
                            ui.selectable_value(&mut cfg.axis, axis, format!("{axis:?}"));
                        }
                    });
                ui.end_row();

                ui.label("Excitation Pulse");
                egui::ComboBox::from_id_salt("cfg:cpml_line:pulse")
                    .selected_text(cfg.pulse.label())
                    .show_ui(ui, |ui| {
                        for pulse in [CpmlLinePulse::GaussianDc, CpmlLinePulse::BipolarZeroDc] {
                            ui.selectable_value(&mut cfg.pulse, pulse, pulse.label());
                        }
                    });
                ui.end_row();

                ui.label("CPML Thickness (cells)");
                ui.add(egui::DragValue::new(&mut cfg.pml_cells).range(2..=10));
                ui.end_row();

                ui.label("CPML alpha_factor");
                ui.add(
                    egui::DragValue::new(&mut cfg.alpha_factor)
                        .speed(0.0001)
                        .fixed_decimals(4)
                        .range(0.0..=0.1),
                );
                ui.end_row();

                ui.label("Substrate eps_r");
                ui.add(
                    egui::DragValue::new(&mut cfg.epsilon_r)
                        .speed(0.1)
                        .range(1.0..=16.0),
                );
                ui.end_row();

                ui.label("Stop Reflections");
                ui.add(
                    egui::DragValue::new(&mut cfg.max_reflections)
                        .speed(0.25)
                        .range(0.5..=20.0),
                );
                ui.end_row();

                ui.label("Energy Spatial Stride");
                ui.add(egui::DragValue::new(&mut cfg.probe_spatial_stride).range(1..=4));
                ui.end_row();

                ui.label("Energy Sample Stride");
                ui.add(egui::DragValue::new(&mut cfg.probe_sample_stride).range(1..=32));
                ui.end_row();
            });
    }
}
