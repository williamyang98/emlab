//! Zero-thickness 2D PEC microstrip terminated by a lumped resistor (50 Ω matched, 150 Ω
//! mismatched) or PEC short, driven from a matched 50 Ω lumped source port.

use cgmath::Vector3;
use ec_fdtd_3d::{
    LumpedKind, Material,
    cpml::{PmlConfig, PmlFaceThickness},
    grid::FR4_EPSILON_R,
    probes::{MicrostripPortSpec, PortProbe, ProbeHandle},
    runner::{SourceHandle, SourceSpec},
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::uniform_scene::{UniformScene, substrate};
use crate::{
    Scenario,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries, ScenarioReport},
    rf_math::{
        C0_SI, Complex64, bipolar_gaussian_pulse, compute_port_spectrum, median,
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
    pub trace_width_cells: usize,
    pub substrate_height_cells: usize,
    pub cell_size_m: f32,
    pub epsilon_r: f32,
    pub source_ohms: f32,
    pub load: LumpedLoadKind,
}

impl LumpedLoadSpec {
    pub fn matched_50ohm() -> Self {
        Self {
            trace_width_cells: 8,
            substrate_height_cells: 4,
            cell_size_m: 0.2e-3,
            epsilon_r: FR4_EPSILON_R,
            source_ohms: 50.0,
            load: LumpedLoadKind::Resistor(50.0),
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

pub struct LumpedLoadScenario {
    pub spec: LumpedLoadSpec,
    sources: Vec<SourceHandle>,
    pub port1: PortProbe,
    pub z0_hj: f64,
    pub f_max_hz: f64,
    pulse: Vec<f32>,
    sub_z_mid: usize,
}

/// Cell indices of the lumped-load line, derived from the spec.
struct Layout {
    size: Vector3<usize>,
    gnd_z: usize,
    trace_z: usize,
    y0: usize,
    y1: usize,
    source_x: usize,
    port1_x: usize,
    load_x: usize,
}

impl LumpedLoadSpec {
    const PML: [usize; 3] = [10, 10, 8];

    fn layout(&self) -> Layout {
        let [pml_x, pml_y, pml_z] = Self::PML;
        let bottom_air = 2usize;
        let top_air = 12usize;
        let side_margin = 10usize;
        let source_margin_x = 4usize;
        let port1_from_source = 16usize;
        let port_sep = 20usize;
        let port2_to_pml = 12usize;

        let nx = pml_x + source_margin_x + port1_from_source + port_sep + port2_to_pml + pml_x;
        let ny = 2 * pml_y + 2 * side_margin + self.trace_width_cells;
        let nz = pml_z + bottom_air + self.substrate_height_cells + top_air + pml_z;
        let gnd_z = pml_z + bottom_air;
        let y0 = (ny - self.trace_width_cells) / 2;
        let source_x = pml_x + source_margin_x;
        let port1_x = source_x + port1_from_source;
        Layout {
            size: Vector3::new(nx, ny, nz),
            gnd_z,
            trace_z: gnd_z + self.substrate_height_cells,
            y0,
            y1: y0 + self.trace_width_cells,
            source_x,
            port1_x,
            load_x: port1_x + port_sep + 4,
        }
    }

    /// Where the launch port (and its matched source resistor) sits: the edges across the
    /// substrate under the trace, `trace_width + 1` nodes wide.
    fn port_edges(&self, l: &Layout, x: usize) -> ([usize; 3], [usize; 3]) {
        (
            [x, l.y0, l.gnd_z],
            [1, self.trace_width_cells + 1, self.substrate_height_cells],
        )
    }

    /// The line as a [`UniformScene`]: a full-width substrate, zero-thickness PEC ground and
    /// trace, the matched source resistor and the far-end termination.
    pub fn scene(&self) -> Result<UniformScene, String> {
        let l = self.layout();
        let n = l.size;
        let [pml_x, pml_y, pml_z] = Self::PML;
        let mut pml = PmlConfig::uniform(pml_x);
        pml.thickness.x = PmlFaceThickness::uniform(pml_x);
        pml.thickness.y = PmlFaceThickness::uniform(pml_y);
        pml.thickness.z = PmlFaceThickness::uniform(pml_z);
        let mut u = UniformScene::cubic(n, self.cell_size_m, pml)?;

        let sub = u.cells(0..n.x, 0..n.y, l.gnd_z..l.trace_z);
        let id = u.scene.add(substrate(self.epsilon_r), sub);
        u.scene.label(id, "substrate");
        let ground = u.sheet_xy(l.gnd_z, 0..n.x, 0..n.y);
        let id = u.scene.add(Material::pec(), ground);
        u.scene.label(id, "ground");
        let trace_end_x = match self.load {
            LumpedLoadKind::InfiniteCpml => n.x,
            LumpedLoadKind::Resistor(_) | LumpedLoadKind::PecShort => l.load_x,
        };
        let trace = u.sheet_xy(l.trace_z, l.source_x..trace_end_x, l.y0..l.y1);
        let id = u.scene.add(Material::pec(), trace);
        u.scene.label(id, "trace");

        // Matched lumped source resistor in parallel with the launch source.
        let (offset, size) = self.port_edges(&l, l.source_x);
        let region = u.edge_region(Axis3D::Z, offset, size)?;
        let id = u
            .scene
            .add_load(region, Axis3D::Z, LumpedKind::Resistor(self.source_ohms));
        u.scene.label(id, "source_resistor");

        // Far-end lumped termination.
        let termination = match self.load {
            LumpedLoadKind::InfiniteCpml => None,
            LumpedLoadKind::Resistor(r_ohms) => Some(LumpedKind::Resistor(r_ohms)),
            LumpedLoadKind::PecShort => Some(LumpedKind::Pec),
        };
        if let Some(kind) = termination {
            let (offset, size) = self.port_edges(&l, l.load_x);
            let region = u.edge_region(Axis3D::Z, offset, size)?;
            let id = u.scene.add_load(region, Axis3D::Z, kind);
            u.scene.label(id, "termination");
        }
        Ok(u)
    }
}

impl LumpedLoadScenario {
    pub fn build(stream: GpuStream, spec: LumpedLoadSpec) -> Result<(Simulation, Self), String> {
        let l = spec.layout();
        let Layout {
            gnd_z,
            trace_z,
            y0,
            y1,
            source_x,
            port1_x,
            ..
        } = l;
        let dx = spec.cell_size_m;
        let port_box_size = Vector3::new(
            1,
            (spec.trace_width_cells + 1) as u32,
            spec.substrate_height_cells as u32,
        );

        let (setup, _) = spec.scene()?.mesh()?;
        let mut sim = setup.bake_simulation(stream)?;
        let dt = sim.dt();
        let src = sim.add_source(SourceSpec::new(
            "lumped_port1",
            Vector3::new(source_x as u32, y0 as u32, gnd_z as u32),
            port_box_size,
            Axis3D::Z,
            1.0,
        ))?;

        let f_max_hz = C0_SI / (10.0 * (dx as f64) * (spec.epsilon_r as f64).sqrt());
        let pulse = bipolar_gaussian_pulse(dt, f_max_hz, 260);

        let p1_spec = MicrostripPortSpec::new("port1", port1_x, y0..y1, gnd_z..trace_z, trace_z);
        let port1 = sim.add_probe(p1_spec)?;

        let z0_hj = microstrip_hammerstad_jensen(
            (spec.trace_width_cells as f64) * (dx as f64),
            (spec.substrate_height_cells as f64) * (dx as f64),
            spec.epsilon_r as f64,
            0.0,
        )?
        .z0_ohms;

        Ok((
            sim,
            Self {
                spec,
                sources: vec![src],
                port1,
                z0_hj,
                f_max_hz,
                pulse,
                sub_z_mid: (gnd_z + trace_z) / 2,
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

impl Scenario for LumpedLoadScenario {
    fn title(&self) -> String {
        format!("Lumped Termination: {}", self.spec.load.label())
    }

    fn description(&self) -> &'static str {
        "Zero-thickness 50 Ω PEC microstrip driven from a 50 Ω lumped source port and terminated in a lumped resistor or PEC short."
    }

    fn suggested_z_slice(&self) -> usize {
        self.sub_z_mid
    }

    fn recommended_steps(&self) -> usize {
        1600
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

    fn evaluate(&self, _current_step: usize, dt: f64) -> ScenarioReport {
        let (v, i) = self.port1.extract_vi_from_history();
        let n = v.len();
        let expected_gamma = self.spec.load.expected_gamma_mag(self.z0_hj);
        let info = vec![
            InfoRow::new(
                "Source port",
                format!("{:.0} Ω lumped Norton port", self.spec.source_ohms),
            ),
            InfoRow::new("Termination", self.spec.load.label()),
            InfoRow::new("Line Z0 (HJ t=0)", format!("{:.2} Ω", self.z0_hj)),
            InfoRow::new("Expected |Γ|", format!("{expected_gamma:.3}")),
        ];

        let v_pts: Vec<[f64; 2]> = v
            .iter()
            .enumerate()
            .map(|(t, &val)| [(t as f64) * dt * 1e12, val])
            .collect();
        let iz_pts: Vec<[f64; 2]> = i
            .iter()
            .enumerate()
            .map(|(t, &val)| [(t as f64) * dt * 1e12, val * self.z0_hj])
            .collect();

        let mut plots = vec![PlotData {
            title: "Port 1 Incident + Reflected Waveforms".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Volts (V1, I1·Z0)".to_owned(),
            series: vec![
                PlotSeries::solid("V1(t)", v_pts),
                PlotSeries::dashed("I1(t)·Z0", iz_pts),
            ],
        }];

        if n < 300 {
            return ScenarioReport {
                summary: format!("Waiting for load reflection ({n} / 300 steps)..."),
                info,
                metrics: vec![MetricCheck::pending(
                    "Reflection |Γ|",
                    format!("{expected_gamma:.3}"),
                )],
                plots,
            };
        }

        let (freqs, gamma_mag, med_gamma) = self.compute_reflection_spectrum(dt, None, 4096);

        let f_lo = 0.04 * self.f_max_hz;
        let f_hi = 0.25 * self.f_max_hz;
        let mut g_pts = Vec::new();
        let mut g_ref_pts = Vec::new();
        for k in 0..freqs.len() {
            if freqs[k] >= f_lo && freqs[k] <= f_hi {
                let fg = freqs[k] * 1e-9;
                g_pts.push([fg, gamma_mag[k]]);
                g_ref_pts.push([fg, expected_gamma]);
            }
        }
        plots.push(PlotData {
            title: "Port 1 Reflection Coefficient |Γ(f)|".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "|Γ|".to_owned(),
            series: vec![
                PlotSeries::solid("FDTD |Γ(f)|", g_pts),
                PlotSeries::dashed("Analytical |(Z_L-Z0)/(Z_L+Z0)|", g_ref_pts),
            ],
        });

        let (expected_str, passed) = match self.spec.load {
            LumpedLoadKind::InfiniteCpml => ("< 0.150".to_owned(), med_gamma < 0.15),
            LumpedLoadKind::Resistor(r) if (r - 50.0).abs() < 1.0 => {
                ("< 0.150".to_owned(), med_gamma < 0.15)
            }
            LumpedLoadKind::PecShort => ("> 0.900".to_owned(), med_gamma > 0.90),
            LumpedLoadKind::Resistor(_) => (
                format!("{expected_gamma:.3} (±0.08)"),
                (med_gamma - expected_gamma).abs() < 0.08,
            ),
        };

        let metrics = vec![MetricCheck::evaluated(
            "Reflection |Γ| (band median)",
            format!("{med_gamma:.3}"),
            expected_str,
            format!("Δ = {:+.3}", med_gamma - expected_gamma),
            passed,
        )];

        ScenarioReport {
            summary: format!(
                "{}: |Γ|={med_gamma:.3} vs {expected_gamma:.3} ({n} steps)",
                self.spec.load.label()
            ),
            info,
            metrics,
            plots,
        }
    }
}
