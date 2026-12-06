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
    runner::{Setup, SourceHandle, SourceSpec},
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};
use ndarray::s;

use crate::{
    Scenario, reflection_steps,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries, ScenarioReport},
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

        let mut setup = Setup::uniform(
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
        let field_data = sim.field_data();

        let src = sim.add_source(SourceSpec::new(
            "cpml_line_src",
            src_off,
            src_sz,
            src_dir,
            0.0,
        ))?;

        let int_v = sim.add_vector_probe(
            VectorProbeSpec::interior_energy("int_v", FieldVector::Voltage, &field_data)
                .with_uniform_stride(spec.probe_spatial_stride),
        )?;
        let int_i = sim.add_vector_probe(
            VectorProbeSpec::interior_energy("int_i", FieldVector::Current, &field_data)
                .with_uniform_stride(spec.probe_spatial_stride),
        )?;
        let all_v = sim.add_vector_probe(
            VectorProbeSpec::domain_energy("all_v", FieldVector::Voltage, &field_data)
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

impl Scenario for CpmlLineScenario {
    fn title(&self) -> String {
        format!("CPML Decay: {:?}-Axis Line", self.spec.axis)
    }

    fn description(&self) -> &'static str {
        "Single-ended FR-4 microstrip extending into both CPML ends along X, Y, or Z to verify full energy absorption with zero boundary lingering or rebound."
    }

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

    fn evaluate(&self, current_step: usize, dt: f64) -> ScenarioReport {
        let int_v_hist = self.int_v.history();
        let int_i_hist = self.int_i.history();
        let all_v_hist = self.all_v.history();
        let n = int_v_hist.len().min(int_i_hist.len()).min(all_v_hist.len());
        let size = self.spec.grid_size();
        let target_steps = self.recommended_steps();

        let (min_int_db, min_late_db, min_all_db) = match self.spec.pulse {
            CpmlLinePulse::GaussianDc => (-50.0, -45.0, -38.0),
            CpmlLinePulse::BipolarZeroDc => (-80.0, -65.0, -70.0),
        };

        let info = vec![
            InfoRow::new("Axis", format!("{:?}-axis propagation", self.spec.axis)),
            InfoRow::new("Grid", format!("{}×{}×{}", size.x, size.y, size.z)),
            InfoRow::new("Pulse", self.spec.pulse.label().to_owned()),
            InfoRow::new(
                "CPML",
                format!(
                    "{} cells, alpha_factor={:.4}",
                    self.spec.pml_cells, self.spec.alpha_factor
                ),
            ),
            InfoRow::new(
                "Probe Stride",
                format!(
                    "spatial {}³, temporal every {} step(s)",
                    self.spec.probe_spatial_stride, self.spec.probe_sample_stride
                ),
            ),
        ];

        if n < 5 {
            return ScenarioReport {
                summary: format!(
                    "Launching pulse along {:?}-axis ({current_step}/{target_steps})...",
                    self.spec.axis
                ),
                info,
                metrics: vec![
                    MetricCheck::pending("Fields finite", "All finite"),
                    MetricCheck::pending("Interior E decay", format!("< {min_int_db:.0} dB")),
                    MetricCheck::pending("Interior H decay", format!("< {min_int_db:.0} dB")),
                    MetricCheck::pending("No late CPML rebound", format!("< {min_late_db:.0} dB")),
                ],
                plots: Vec::new(),
            };
        }

        let mut all_finite = true;
        let mut int_v = Vec::with_capacity(n);
        let mut int_i = Vec::with_capacity(n);
        let mut all_v = Vec::with_capacity(n);
        let mut steps_axis = Vec::with_capacity(n);
        let mut pk_int_v = 1e-30f64;
        let mut pk_int_i = 1e-30f64;
        let mut pk_all_v = 1e-30f64;

        for r in 0..n {
            let v_vec = int_v_hist[r].value;
            let i_vec = int_i_hist[r].value;
            let a_vec = all_v_hist[r].value;
            let ev = (v_vec.x as f64) + (v_vec.y as f64) + (v_vec.z as f64);
            let ei = (i_vec.x as f64) + (i_vec.y as f64) + (i_vec.z as f64);
            let av = (a_vec.x as f64) + (a_vec.y as f64) + (a_vec.z as f64);
            if !ev.is_finite() || !ei.is_finite() || !av.is_finite() {
                all_finite = false;
            }
            pk_int_v = pk_int_v.max(ev);
            pk_int_i = pk_int_i.max(ei);
            pk_all_v = pk_all_v.max(av);
            int_v.push(ev);
            int_i.push(ei);
            all_v.push(av);
            steps_axis.push((int_v_hist[r].time / dt).round());
        }

        let to_db = |val: f64, pk: f64| 10.0 * (val.max(1e-30) / pk).log10();
        let int_v_pts: Vec<[f64; 2]> = int_v
            .iter()
            .zip(steps_axis.iter())
            .map(|(&v, &s)| [s, to_db(v, pk_int_v)])
            .collect();
        let int_i_pts: Vec<[f64; 2]> = int_i
            .iter()
            .zip(steps_axis.iter())
            .map(|(&v, &s)| [s, to_db(v, pk_int_i)])
            .collect();
        let all_v_pts: Vec<[f64; 2]> = all_v
            .iter()
            .zip(steps_axis.iter())
            .map(|(&v, &s)| [s, to_db(v, pk_all_v)])
            .collect();

        let final_int_v_db = int_v_pts.last().map_or(0.0, |p| p[1]);
        let final_int_i_db = int_i_pts.last().map_or(0.0, |p| p[1]);
        let final_all_v_db = all_v_pts.last().map_or(0.0, |p| p[1]);

        let late_start = (n * 3) / 4;
        let late_max_int_v = int_v[late_start..]
            .iter()
            .copied()
            .fold(1e-30f64, f64::max);
        let late_max_db = to_db(late_max_int_v, pk_int_v);

        let done = current_step >= target_steps;
        let eval_or_wait = |name: &str, val_db: f64, thresh_db: f64| -> MetricCheck {
            if !done {
                MetricCheck::pending(
                    name,
                    format!(
                        "< {thresh_db:.0} dB (now {val_db:.1} dB at {current_step}/{target_steps})"
                    ),
                )
            } else {
                MetricCheck::evaluated(
                    name,
                    format!("{val_db:.1} dB"),
                    format!("< {thresh_db:.0} dB"),
                    format!("{:+.1} dB margin", thresh_db - val_db),
                    val_db < thresh_db,
                )
            }
        };

        let metrics = vec![
            MetricCheck::evaluated(
                "Fields finite",
                if all_finite { "Yes" } else { "NaN/Inf" },
                "All finite",
                if all_finite {
                    "0 non-finite"
                } else {
                    "diverged"
                },
                all_finite,
            ),
            eval_or_wait("Interior E decay", final_int_v_db, min_int_db),
            eval_or_wait("Interior H decay", final_int_i_db, min_int_db),
            eval_or_wait("No late CPML rebound", late_max_db, min_late_db),
            eval_or_wait("Full-domain E decay", final_all_v_db, min_all_db),
        ];

        let plots = vec![
            PlotData {
                title: "Interior E & H Energy Decay (dB)".to_owned(),
                x_label: "Step".to_owned(),
                y_label: "Energy (dB rel. peak)".to_owned(),
                series: vec![
                    PlotSeries::solid("Interior E (Vx²+Vy²+Vz²)", int_v_pts.clone()),
                    PlotSeries::dashed("Interior H (Ix²+Iy²+Iz²)", int_i_pts),
                ],
            },
            PlotData {
                title: "Interior vs Full-Domain E Energy (dB)".to_owned(),
                x_label: "Step".to_owned(),
                y_label: "Energy (dB rel. peak)".to_owned(),
                series: vec![
                    PlotSeries::solid("Interior E", int_v_pts),
                    PlotSeries::dashed("Full Domain E (incl. CPML)", all_v_pts),
                ],
            },
        ];

        ScenarioReport {
            summary: format!(
                "{:?}-axis CPML decay ({current_step}/{target_steps} steps, E_int={final_int_v_db:.1} dB, H_int={final_int_i_db:.1} dB, E_all={final_all_v_db:.1} dB)",
                self.spec.axis
            ),
            info,
            metrics,
            plots,
        }
    }
}
