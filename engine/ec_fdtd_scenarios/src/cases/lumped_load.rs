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

use crate::line_mesh::{LineFeatures, line_mesher};
use crate::materials::substrate;
use crate::{
    Scenario, steps_for,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries, Report},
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
        let z0_hj = microstrip_hammerstad_jensen(
            spec.trace_width_m,
            spec.substrate_height_m,
            spec.epsilon_r as f64,
            0.0,
        )?
        .z0_ohms;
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

impl Scenario for LumpedLoadScenario {
    fn pulse_duration_s(&self, dt: f64) -> Option<f64> {
        Some(self.pulse.len() as f64 * dt)
    }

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

    fn evaluate(&self, _current_step: usize, dt: f64) -> Report {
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
            return Report {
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

        Report {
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
