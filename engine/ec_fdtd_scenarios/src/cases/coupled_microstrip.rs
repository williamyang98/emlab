//! Edge-coupled differential microstrip pair validation scenarios.
//!
//! Validates even-mode impedance (`Z0e`), odd-mode impedance (`Z0o`), differential impedance
//! (`Z_diff = 2 * Z0o`), common-mode impedance (`Z_comm = Z0e / 2`), voltage coupling coefficient
//! (`k = (Z0e - Z0o) / (Z0e + Z0o)`), modal effective permittivities (`eps_eff_e`, `eps_eff_o`),
//! modal velocity skew, and mode-balance symmetry against the Kirschning & Jansen (1984)
//! theoretical coupled-microstrip model.

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, LinePort, LinePortId, Material, MeshReport, Mesher,
    Shape, SourceId,
    cpml::PmlConfig,
    grid::{COPPER_SIGMA, FR4_EPSILON_R},
    probes::{PortProbe, ProbeHandle},
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};
use ndarray::Array2;

use crate::line_mesh::{LineFeatures, line_mesher};
use crate::materials::{conductor, substrate};
use crate::{
    CompiledScene,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    reflection_steps,
    report::{InfoRow, PlotData, PlotSeries},
    rf_math::{
        C0_SI, CoupledMicrostripAnalytics, TwoPortNetworkResult,
        coupled_microstrip_kirschning_jensen, extract_two_port_network, median,
        recommended_gaussian_pulse,
    },
};

/// Excitation mode for a symmetric edge-coupled microstrip pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoupledExcitationMode {
    /// Drives Trace A only (`+I(t)` on A, `0` on B). By symmetry & superposition, modal
    /// decomposition of `(V_A ± V_B, I_A ± I_B)` extracts BOTH even and odd modes, `Z_diff`,
    /// `Z_comm`, coupling coefficient `k`, and modal velocity skew in a single FDTD run.
    SingleEndedModal,
    /// Drives Trace A (`+I(t)`) and Trace B (`-I(t)`) out of phase to excite the pure odd
    /// (differential) mode directly and verify common-mode balance symmetry.
    OddDifferential,
    /// Drives Trace A (`+I(t)`) and Trace B (`+I(t)`) in phase to excite the pure even
    /// (common) mode directly and verify differential-mode balance symmetry.
    EvenCommon,
}

impl CoupledExcitationMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::SingleEndedModal => "Single-Ended Modal Decomposition (Even + Odd)",
            Self::OddDifferential => "Pure Odd / Differential (+I / -I)",
            Self::EvenCommon => "Pure Even / Common (+I / +I)",
        }
    }
}

/// A symmetric edge-coupled microstrip pair, in metres. The board (ground, substrate and,
/// along `x`, both traces) runs into the PML on the `x` and `y` faces; `z` has air above and
/// below.
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledMicrostripSpec {
    pub label: String,
    pub trace_width_m: f64,
    pub trace_gap_m: f64,
    pub substrate_height_m: f64,
    /// Copper thickness of the traces and ground. `0` draws them as zero-thickness PEC sheets.
    pub metal_thickness_m: f64,
    pub epsilon_r: f32,
    pub conductor_sigma: f32,
    pub excitation_mode: CoupledExcitationMode,
    /// Highest frequency the launch pulse excites. The checks read fractions of it.
    pub f_max_hz: f64,
    /// Cell width at the traces and through the substrate under them; elsewhere the cells are
    /// graded coarser (see [`crate::line_mesh`]).
    pub resolution_m: f64,
    /// PML cells on the `x`, `y` and `z` faces.
    pub pml_cells: [usize; 3],
    pub air_below_m: f64,
    pub air_above_m: f64,
    /// Substrate outside the pair on each side.
    pub side_margin_m: f64,
    /// Launch plane from the board's `-x` edge.
    pub launch_x_m: f64,
    pub port1_from_launch_m: f64,
    pub port_separation_m: f64,
    /// Board beyond port 2.
    pub board_past_port2_m: f64,
    /// Current-loop margin above the traces.
    pub loop_margin_above_m: f64,
    /// Number of full round-trip line reflections (`2 * max_reflections` one-way transits) to
    /// simulate after the excitation pulse completes.
    pub max_reflections: f64,
}

impl Default for CoupledMicrostripSpec {
    fn default() -> Self {
        Self::fr4_100ohm_modal()
    }
}

impl CoupledMicrostripSpec {
    /// A PEC-sheet pair meshed with `resolution_m` cells in the substrate. The pulse reaches the
    /// frequency with 20 cells per wavelength there, and the layout distances are multiples of
    /// `resolution_m`.
    pub fn new(
        label: impl Into<String>,
        trace_width_m: f64,
        trace_gap_m: f64,
        substrate_height_m: f64,
        epsilon_r: f32,
        excitation_mode: CoupledExcitationMode,
        resolution_m: f64,
    ) -> Self {
        let r = resolution_m;
        Self {
            label: label.into(),
            trace_width_m,
            trace_gap_m,
            substrate_height_m,
            metal_thickness_m: 0.0,
            epsilon_r,
            conductor_sigma: COPPER_SIGMA,
            excitation_mode,
            f_max_hz: C0_SI / (20.0 * f64::from(epsilon_r).sqrt() * r),
            resolution_m: r,
            pml_cells: [10, 10, 8],
            air_below_m: 2.0 * r,
            air_above_m: 12.0 * r,
            side_margin_m: 10.0 * r,
            launch_x_m: 4.0 * r,
            port1_from_launch_m: 14.0 * r,
            port_separation_m: 20.0 * r,
            board_past_port2_m: 12.0 * r,
            loop_margin_above_m: 2.0 * r,
            max_reflections: 2.0,
        }
    }

    /// Standard ~100 Ω FR-4 differential pair (`W/h = 1.33`, `S/h = 1.0`, `eps_r = 4.4`, modal).
    pub fn fr4_100ohm_modal() -> Self {
        Self::new(
            "FR-4 ~100 Ω Diff Pair (Modal)",
            1.2e-3,
            0.9e-3,
            0.9e-3,
            FR4_EPSILON_R,
            CoupledExcitationMode::SingleEndedModal,
            0.15e-3,
        )
    }

    /// Tightly coupled ~85 Ω FR-4 differential pair (`W/h = 1.67`, `S/h = 0.67`, stronger coupling `k`).
    pub fn fr4_85ohm_tight_modal() -> Self {
        Self::new(
            "FR-4 ~85 Ω Tight Coupled (Modal)",
            1.5e-3,
            0.6e-3,
            0.9e-3,
            FR4_EPSILON_R,
            CoupledExcitationMode::SingleEndedModal,
            0.15e-3,
        )
    }

    /// Loosely coupled ~120 Ω FR-4 differential pair (`W/h = 1.0`, `S/h = 1.67`, weak coupling `k`).
    pub fn fr4_120ohm_loose_modal() -> Self {
        Self::new(
            "FR-4 ~120 Ω Loose Coupled (Modal)",
            0.9e-3,
            1.5e-3,
            0.9e-3,
            FR4_EPSILON_R,
            CoupledExcitationMode::SingleEndedModal,
            0.15e-3,
        )
    }

    /// Pure odd-mode (`+I / -I`) differential excitation on the ~100 Ω FR-4 pair.
    pub fn fr4_100ohm_odd_mode() -> Self {
        Self::new(
            "FR-4 ~100 Ω Pure Odd Mode (+I/-I)",
            1.2e-3,
            0.9e-3,
            0.9e-3,
            FR4_EPSILON_R,
            CoupledExcitationMode::OddDifferential,
            0.15e-3,
        )
    }

    pub fn uses_pec_sheets(&self) -> bool {
        self.metal_thickness_m == 0.0
    }

    /// Switches between PEC sheets and copper one `resolution_m` thick.
    pub fn set_pec_sheets(&mut self, on: bool) {
        self.metal_thickness_m = if on { 0.0 } else { self.resolution_m };
    }

    /// Physical propagation length from launch source through Port 2 to the far-end CPML boundary.
    pub fn line_length_m(&self) -> f64 {
        self.port1_from_launch_m + self.port_separation_m + self.board_past_port2_m
    }

    pub fn port_x_m(&self) -> [f64; 2] {
        let p1 = self.launch_x_m + self.port1_from_launch_m;
        [p1, p1 + self.port_separation_m]
    }

    /// `y` extents of traces A and B.
    pub fn trace_y_m(&self) -> [(f64, f64); 2] {
        let a0 = self.side_margin_m;
        let b0 = a0 + self.trace_width_m + self.trace_gap_m;
        [(a0, a0 + self.trace_width_m), (b0, b0 + self.trace_width_m)]
    }

    /// Current-loop margin beside each trace: half the gap, so the A and B loops meet at the
    /// symmetry plane without overlapping, and at most two cells.
    pub fn loop_margin_across_m(&self) -> f64 {
        (0.5 * self.trace_gap_m).min(2.0 * self.resolution_m)
    }

    pub fn expected_analytics(&self) -> Result<CoupledMicrostripAnalytics, String> {
        coupled_microstrip_kirschning_jensen(
            self.trace_width_m,
            self.trace_gap_m,
            self.substrate_height_m,
            self.epsilon_r as f64,
            self.metal_thickness_m,
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("trace_width_m", self.trace_width_m),
            ("substrate_height_m", self.substrate_height_m),
            ("f_max_hz", self.f_max_hz),
            ("resolution_m", self.resolution_m),
            ("port_separation_m", self.port_separation_m),
        ];
        for (name, v) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be finite and positive (got {v})"));
            }
        }
        if !self.metal_thickness_m.is_finite() || self.metal_thickness_m < 0.0 {
            return Err("metal_thickness_m must be finite and >= 0".to_owned());
        }
        if !self.trace_gap_m.is_finite()
            || self.trace_gap_m < 2.0 * self.resolution_m * (1.0 - 1e-9)
        {
            return Err(
                "trace_gap_m must span at least two cells so port Ampère loops stay separated"
                    .to_owned(),
            );
        }
        if !self.epsilon_r.is_finite() || self.epsilon_r < 1.0 {
            return Err("epsilon_r must be finite and >= 1.0".to_owned());
        }
        let _ = self.expected_analytics()?;
        Ok(())
    }
}

/// The coupled pair declared in metres, with the ids of its launches and ports.
pub struct CoupledMicrostripGeometry {
    pub scene: ContinuousScene,
    /// `Z`-directed launch sources under traces A and B.
    pub launches: [SourceId; 2],
    /// Ports `[A1, B1, A2, B2]`.
    pub ports: [LinePortId; 4],
}

/// Extracted passband summary for a coupled microstrip differential pair.
#[derive(Clone, Debug)]
pub struct CoupledExtractionSummary {
    pub z0_even_ohms: Option<f64>,
    pub z0_odd_ohms: Option<f64>,
    pub z_diff_ohms: Option<f64>,
    pub z_common_ohms: Option<f64>,
    pub coupling_k: Option<f64>,
    pub eps_eff_even: Option<f64>,
    pub eps_eff_odd: Option<f64>,
    pub modal_velocity_skew: Option<f64>,
    pub balance_ratio: Option<f64>,
    pub victim_peak_ratio: Option<f64>,
    pub even_net: Option<TwoPortNetworkResult>,
    pub odd_net: Option<TwoPortNetworkResult>,
}

/// Edge-coupled differential microstrip scenario with live modal impedance, coupling, and
/// permittivity curves compared against Kirschning & Jansen (1984).
pub struct CoupledMicrostripScenario {
    spec: CoupledMicrostripSpec,
    expected: CoupledMicrostripAnalytics,
    sources: Vec<SourceHandle>,
    port_a1: PortProbe,
    port_b1: PortProbe,
    port_a2: PortProbe,
    port_b2: PortProbe,
    dt: f64,
    f_max_hz: f64,
    pulse: Vec<f32>,
    grid_size: Vector3<usize>,
    sub_z_mid: usize,
}

impl CoupledMicrostripSpec {
    /// The pair in metres: the ground on `z <= 0`, the substrate on `0..h`, both traces on top,
    /// all running the length of the board; a launch source under each trace; and the four
    /// measurement planes.
    pub fn geometry(&self) -> Result<CoupledMicrostripGeometry, String> {
        self.validate()?;
        let (h, t) = (self.substrate_height_m, self.metal_thickness_m);
        let lx = self.port_x_m()[1] + self.board_past_port2_m;
        let ly = 2.0 * (self.side_margin_m + self.trace_width_m) + self.trace_gap_m;
        let traces_y = self.trace_y_m();

        let mut scene = ContinuousScene::new();
        let id = scene.add(
            substrate(self.epsilon_r),
            Shape::cuboid([0.0; 3], [lx, ly, h]),
        );
        scene.label(id, "substrate");
        let metal = |y: (f64, f64), z: f64| {
            if self.uses_pec_sheets() {
                Shape::sheet_xy(z, (0.0, lx), y)
            } else {
                Shape::cuboid([0.0, y.0, z], [lx, y.1, z + t])
            }
        };
        let material = if self.uses_pec_sheets() {
            Material::pec()
        } else {
            conductor(self.conductor_sigma)
        };
        let ground = scene.add(
            material.clone(),
            if self.uses_pec_sheets() {
                Shape::sheet_xy(0.0, (0.0, lx), (0.0, ly))
            } else {
                Shape::cuboid([0.0, 0.0, -t], [lx, ly, 0.0])
            },
        );
        scene.label(ground, "ground");
        let traces = traces_y.map(|y| scene.add(material.clone(), metal(y, h)));
        scene
            .label(traces[0], "trace_a")
            .label(traces[1], "trace_b");

        let x = self.launch_x_m;
        let launches = traces_y
            .map(|(y0, y1)| scene.add_source(Aabb::cuboid([x, y0, 0.0], [x, y1, h]), Axis3D::Z));
        scene
            .label(launches[0], "trace_a_launch")
            .label(launches[1], "trace_b_launch");

        let [x1, x2] = self.port_x_m();
        let ports = [(x1, 0, "A1"), (x1, 1, "B1"), (x2, 0, "A2"), (x2, 1, "B2")].map(
            |(x, trace, label)| {
                let id = scene.add_line_port(
                    LinePort::new(Axis3D::X, x, traces[trace], ground)
                        .margins(self.loop_margin_across_m(), self.loop_margin_above_m),
                );
                scene.label(id, label);
                id
            },
        );
        Ok(CoupledMicrostripGeometry {
            scene,
            launches,
            ports,
        })
    }

    /// `resolution_m` cells at the traces and graded cells elsewhere ([`line_mesher`]), PML on
    /// every face (absorbing for the line's effective permittivity), and air padding only in
    /// `z`.
    pub fn mesher(&self) -> Mesher {
        let [px, py, pz] = self.pml_cells;
        let (h, t) = (self.substrate_height_m, self.metal_thickness_m);
        let traces = self.trace_y_m();
        let features = LineFeatures {
            stack_z: (-t, h + t),
            traces_y: &traces,
            along_x: &[self.launch_x_m],
            reach_m: h,
        };
        line_mesher(self.f_max_hz, self.epsilon_r, self.resolution_m, &features)
            .pml_axis(Axis3D::X, px)
            .pml_axis(Axis3D::Y, py)
            .pml_axis(Axis3D::Z, pz)
            .padding_axis(Axis3D::Z, self.air_below_m, self.air_above_m)
            .pml_settings(PmlConfig {
                epsilon_r_eff: (0.5 * (self.epsilon_r + 1.0)).max(1.0),
                ..PmlConfig::default()
            })
    }

    /// The geometry, meshed.
    pub fn compile(
        &self,
    ) -> Result<(CoupledMicrostripGeometry, DiscreteScene, MeshReport), String> {
        let geom = self.geometry()?;
        let (discrete, report) = self.mesher().mesh(&geom.scene)?;
        Ok((geom, discrete, report))
    }
}

impl CoupledMicrostripScenario {
    pub fn build(
        stream: GpuStream,
        spec: CoupledMicrostripSpec,
    ) -> Result<(Simulation, Self), String> {
        let expected = spec.expected_analytics()?;
        let (geom, discrete, report) = spec.compile()?;
        let sim = discrete.bake_simulation(stream)?;
        let dt = sim.dt();

        // Source 0 on Trace A, Source 1 on Trace B (used for Odd/Even modes; kept 0 in SingleEndedModal).
        let [src_a, src_b] = geom.launches.map(|id| sim.source(id));
        let src_a = src_a.ok_or("trace A launch was not baked")?;
        let src_b = src_b.ok_or("trace B launch was not baked")?;
        let [a1, b1, a2, b2] = geom.ports.map(|id| sim.line_port(id).cloned());
        let missing = || "a port was not baked".to_owned();
        let (port_a1, port_b1) = (a1.ok_or_else(missing)?, b1.ok_or_else(missing)?);
        let (port_a2, port_b2) = (a2.ok_or_else(missing)?, b2.ok_or_else(missing)?);
        let sub_z_mid = report
            .grid
            .cell_at(Vector3::new(
                spec.port_x_m()[0],
                spec.trace_y_m()[0].0,
                0.5 * spec.substrate_height_m,
            ))?
            .z;

        let f_max_hz = spec.f_max_hz;
        let sigma_t = (2.0 * 10.0_f64.ln()).sqrt() / (2.0 * std::f64::consts::PI * f_max_hz);
        let pulse_steps = ((10.0 * sigma_t / dt).ceil() as usize).max(260);
        let pulse = recommended_gaussian_pulse(dt, f_max_hz, pulse_steps, 1.0, 20.0, 5.0);

        Ok((
            sim,
            Self {
                spec,
                expected,
                sources: vec![src_a, src_b],
                port_a1,
                port_b1,
                port_a2,
                port_b2,
                dt,
                f_max_hz,
                pulse,
                grid_size: report.grid.size,
                sub_z_mid,
            },
        ))
    }

    pub fn spec(&self) -> &CoupledMicrostripSpec {
        &self.spec
    }

    pub fn expected(&self) -> &CoupledMicrostripAnalytics {
        &self.expected
    }

    /// Builds the `(2, total_steps)` waveform matrix for Sources A and B.
    pub fn waveform_matrix(&self, total_steps: usize) -> Array2<f32> {
        let mut wf = Array2::<f32>::zeros((2, total_steps));
        for step in 0..total_steps {
            wf[[0, step]] = self.source_sample(step, 0);
            wf[[1, step]] = self.source_sample(step, 1);
        }
        wf
    }

    fn valid_bin(net: &TwoPortNetworkResult, k: usize, peak_v1: f64) -> bool {
        peak_v1 > 1e-12
            && net.v1_f[k].norm() >= 0.05 * peak_v1
            && net.z0_port1[k].re.is_finite()
            && net.eps_eff[k].is_finite()
            && net.eps_eff[k] > 0.5
    }

    fn peak_v1_mag(net: &TwoPortNetworkResult) -> f64 {
        net.v1_f.iter().fold(0.0_f64, |acc, c| acc.max(c.norm()))
    }

    fn passband_indices(&self, net: &TwoPortNetworkResult) -> Vec<usize> {
        let f_lo = 0.03 * self.f_max_hz;
        let f_hi = 0.12 * self.f_max_hz;
        let peak = Self::peak_v1_mag(net);
        net.freqs_hz
            .iter()
            .enumerate()
            .filter(|&(k, &f)| f >= f_lo && f <= f_hi && Self::valid_bin(net, k, peak))
            .map(|(k, _)| k)
            .collect()
    }

    /// Extracts modal networks and passband medians (`Z0e`, `Z0o`, `Z_diff`, `Z_comm`, `k`,
    /// `eps_eff_e`, `eps_eff_o`, velocity skew, and mode-balance symmetry) from port histories.
    pub fn extract_summary(&self, dt: f64, min_nfft: usize) -> CoupledExtractionSummary {
        let (va1, ia1) = self.port_a1.extract_vi_from_history();
        let (vb1, ib1) = self.port_b1.extract_vi_from_history();
        let (va2, ia2) = self.port_a2.extract_vi_from_history();
        let (vb2, ib2) = self.port_b2.extract_vi_from_history();

        let add = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
        };
        let sub = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
        };

        let v_even1 = add(&va1, &vb1);
        let i_even1 = add(&ia1, &ib1);
        let v_even2 = add(&va2, &vb2);
        let i_even2 = add(&ia2, &ib2);

        let v_odd1 = sub(&va1, &vb1);
        let i_odd1 = sub(&ia1, &ib1);
        let v_odd2 = sub(&va2, &vb2);
        let i_odd2 = sub(&ia2, &ib2);

        let peak_va1 = va1.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let peak_vb1 = vb1.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let rms_even =
            (v_even1.iter().map(|v| v * v).sum::<f64>() / (v_even1.len().max(1) as f64)).sqrt();
        let rms_odd =
            (v_odd1.iter().map(|v| v * v).sum::<f64>() / (v_odd1.len().max(1) as f64)).sqrt();

        let (even_net, odd_net, balance_ratio, victim_peak_ratio) = match self.spec.excitation_mode
        {
            CoupledExcitationMode::SingleEndedModal => {
                let even = extract_two_port_network(
                    &v_even1,
                    &i_even1,
                    &v_even2,
                    &i_even2,
                    dt,
                    self.spec.port_separation_m,
                    Some(self.expected.z0_even_ohms),
                    1,
                    min_nfft,
                );
                let odd = extract_two_port_network(
                    &v_odd1,
                    &i_odd1,
                    &v_odd2,
                    &i_odd2,
                    dt,
                    self.spec.port_separation_m,
                    Some(self.expected.z0_odd_ohms),
                    1,
                    min_nfft,
                );
                let victim = (peak_va1 > 1e-12).then_some(peak_vb1 / peak_va1);
                (Some(even), Some(odd), None, victim)
            }
            CoupledExcitationMode::OddDifferential => {
                let odd = extract_two_port_network(
                    &v_odd1,
                    &i_odd1,
                    &v_odd2,
                    &i_odd2,
                    dt,
                    self.spec.port_separation_m,
                    Some(self.expected.z0_odd_ohms),
                    1,
                    min_nfft,
                );
                let bal = (rms_odd > 1e-12).then_some(rms_even / rms_odd);
                (None, Some(odd), bal, None)
            }
            CoupledExcitationMode::EvenCommon => {
                let even = extract_two_port_network(
                    &v_even1,
                    &i_even1,
                    &v_even2,
                    &i_even2,
                    dt,
                    self.spec.port_separation_m,
                    Some(self.expected.z0_even_ohms),
                    1,
                    min_nfft,
                );
                let bal = (rms_even > 1e-12).then_some(rms_odd / rms_even);
                (Some(even), None, bal, None)
            }
        };

        let z0_even_ohms = even_net.as_ref().and_then(|net| {
            let idx = self.passband_indices(net);
            let vals: Vec<f64> = idx.iter().map(|&k| net.z0_port1[k].re).collect();
            (!vals.is_empty()).then(|| median(&vals))
        });
        let eps_eff_even = even_net.as_ref().and_then(|net| {
            let idx = self.passband_indices(net);
            let vals: Vec<f64> = idx.iter().map(|&k| net.eps_eff[k]).collect();
            (!vals.is_empty()).then(|| median(&vals))
        });

        let z0_odd_ohms = odd_net.as_ref().and_then(|net| {
            let idx = self.passband_indices(net);
            let vals: Vec<f64> = idx.iter().map(|&k| net.z0_port1[k].re).collect();
            (!vals.is_empty()).then(|| median(&vals))
        });
        let eps_eff_odd = odd_net.as_ref().and_then(|net| {
            let idx = self.passband_indices(net);
            let vals: Vec<f64> = idx.iter().map(|&k| net.eps_eff[k]).collect();
            (!vals.is_empty()).then(|| median(&vals))
        });

        let z_diff_ohms = z0_odd_ohms.map(|zo| 2.0 * zo);
        let z_common_ohms = z0_even_ohms.map(|ze| 0.5 * ze);
        let coupling_k = match (z0_even_ohms, z0_odd_ohms) {
            (Some(ze), Some(zo)) if (ze + zo).abs() > 1e-9 => Some((ze - zo) / (ze + zo)),
            _ => None,
        };
        let modal_velocity_skew = match (eps_eff_even, eps_eff_odd) {
            (Some(ee), Some(eo)) if ee > 0.0 && eo > 0.0 => Some((ee / eo).sqrt() - 1.0),
            _ => None,
        };

        CoupledExtractionSummary {
            z0_even_ohms,
            z0_odd_ohms,
            z_diff_ohms,
            z_common_ohms,
            coupling_k,
            eps_eff_even,
            eps_eff_odd,
            modal_velocity_skew,
            balance_ratio,
            victim_peak_ratio,
            even_net,
            odd_net,
        }
    }
}

impl LiveRun for CoupledMicrostripScenario {
    fn suggested_z_slice(&self) -> usize {
        self.sub_z_mid
    }

    fn recommended_steps(&self) -> usize {
        let pulse_duration_s = (self.pulse.len() as f64) * self.dt;
        reflection_steps(
            self.spec.line_length_m(),
            self.expected.eps_eff_even,
            self.spec.max_reflections,
            pulse_duration_s,
            self.dt,
        )
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![
            &self.port_a1.v_probe,
            &self.port_a1.i_probe,
            &self.port_b1.v_probe,
            &self.port_b1.i_probe,
            &self.port_a2.v_probe,
            &self.port_a2.i_probe,
            &self.port_b2.v_probe,
            &self.port_b2.i_probe,
        ]
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        let base = self.pulse.get(step).copied().unwrap_or(0.0);
        match (self.spec.excitation_mode, source_idx) {
            (CoupledExcitationMode::SingleEndedModal, 0) => base,
            (CoupledExcitationMode::SingleEndedModal, _) => 0.0,
            (CoupledExcitationMode::OddDifferential, 0) => base,
            (CoupledExcitationMode::OddDifferential, 1) => -base,
            (CoupledExcitationMode::EvenCommon, 0 | 1) => base,
            _ => 0.0,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The family: its variants, what it measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// An edge-coupled pair, its modes read against Kirschning & Jansen.
pub struct CoupledMicrostrip;

pub static FR4_100OHM: Variant<CoupledMicrostrip> = Variant {
    slug: "diff_pair/fr4_100ohm",
    label: "Diff Pair: 100 Ω FR-4 (Even/Odd)",
    brief: "100 Ω FR-4 coupled pair: Z0e/Z0o, Zdiff, k & skew vs Kirschning-Jansen",
    spec: CoupledMicrostripSpec::fr4_100ohm_modal,
};

pub static FR4_85OHM_TIGHT: Variant<CoupledMicrostrip> = Variant {
    slug: "diff_pair/fr4_85ohm_tight",
    label: "Diff Pair: 85 Ω Tight Coupled",
    brief: "Tightly coupled ~85 Ω FR-4 pair: strong coupling k & Z0e/Z0o split",
    spec: CoupledMicrostripSpec::fr4_85ohm_tight_modal,
};

pub static FR4_120OHM_LOOSE: Variant<CoupledMicrostrip> = Variant {
    slug: "diff_pair/fr4_120ohm_loose",
    label: "Diff Pair: 120 Ω Loose Coupled",
    brief: "Loosely coupled ~120 Ω FR-4 pair: weak coupling k & Z0e≈Z0o",
    spec: CoupledMicrostripSpec::fr4_120ohm_loose_modal,
};

pub static FR4_100OHM_ODD_MODE: Variant<CoupledMicrostrip> = Variant {
    slug: "diff_pair/fr4_100ohm_odd_mode",
    label: "Diff Pair: 100 Ω Pure Odd Mode",
    brief: "Pure odd-mode (+I/-I) 100 Ω pair: Zdiff, eps_eff_o & mode balance",
    spec: CoupledMicrostripSpec::fr4_100ohm_odd_mode,
};

/// Probe samples needed before the modal spectra can be read.
const MIN_SAMPLES: usize = 180;

/// The pair's modal extraction. A value its excitation does not excite is `None`.
#[derive(Clone, Debug)]
pub struct CoupledMicrostripMeasured {
    pub summary: CoupledExtractionSummary,
    pub samples: usize,
}

/// `v`, or NaN (which fails every check) when the passband held nothing to read.
fn or_nan(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

impl ScenarioFamily for CoupledMicrostrip {
    type Spec = CoupledMicrostripSpec;
    type Run = CoupledMicrostripScenario;
    type Measured = CoupledMicrostripMeasured;

    const NAMESPACE: &'static str = "diff_pair";
    const CATEGORY: &'static str = "3. Differential Pairs";
    const DESCRIPTION: &'static str = "Edge-coupled differential microstrip pair validating Z0e, Z0o, Z_diff, Z_comm, coupling coefficient k, and modal eps_eff against Kirschning & Jansen (1984).";

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<CoupledMicrostrip>; 4] = [
            &FR4_100OHM,
            &FR4_85OHM_TIGHT,
            &FR4_120OHM_LOOSE,
            &FR4_100OHM_ODD_MODE,
        ];
        &VARIANTS
    }

    fn title(spec: &CoupledMicrostripSpec) -> String {
        format!("Differential Pair: {}", spec.label)
    }

    fn compile_scene(spec: &CoupledMicrostripSpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.compile().map(|(g, d, r)| (g.scene, d, r)))
    }

    fn build(
        spec: &CoupledMicrostripSpec,
        stream: GpuStream,
    ) -> Result<(Simulation, CoupledMicrostripScenario), String> {
        CoupledMicrostripScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, run) = (cx.spec, cx.run);
        let (size, exp) = (run.grid_size, &run.expected);
        vec![
            InfoRow::new("Grid", format!("{}×{}×{}", size.x, size.y, size.z)),
            InfoRow::new("Excitation", spec.excitation_mode.label().to_owned()),
            InfoRow::new(
                "Geometry",
                format!(
                    "W={:.2} mm, S={:.2} mm, h={:.2} mm (W/h={:.2}, S/h={:.2})",
                    spec.trace_width_m * 1e3,
                    spec.trace_gap_m * 1e3,
                    spec.substrate_height_m * 1e3,
                    exp.width_over_height,
                    exp.gap_over_height,
                ),
            ),
            InfoRow::new("Substrate", format!("eps_r = {:.2}", spec.epsilon_r)),
            InfoRow::new(
                "KJ Expected Z",
                format!(
                    "Z0e={:.1} Ω, Z0o={:.1} Ω, Zdiff={:.1} Ω, Zcomm={:.1} Ω",
                    exp.z0_even_ohms, exp.z0_odd_ohms, exp.z_diff_ohms, exp.z_common_ohms
                ),
            ),
            InfoRow::new(
                "KJ Expected k & eps",
                format!(
                    "k={:.3} ({:.1} dB), eps_e={:.3}, eps_o={:.3}, skew={:+.2}%",
                    exp.coupling_k,
                    exp.coupling_db,
                    exp.eps_eff_even,
                    exp.eps_eff_odd,
                    exp.modal_velocity_skew * 100.0,
                ),
            ),
        ]
    }

    /// Each mode the excitation drives, within 8% (impedances) and 12% (`eps_eff`) of
    /// Kirschning & Jansen. Driving one trace reads both modes, their coupling `k` and skew;
    /// driving a pure mode reads that mode and how little of the other leaks in.
    fn expectations(spec: &CoupledMicrostripSpec) -> Vec<Expect<CoupledMicrostripMeasured>> {
        type M = CoupledMicrostripMeasured;
        let Ok(exp) = spec.expected_analytics() else {
            return Vec::new();
        };
        let z = |name: &str, value: fn(&M) -> f64, target: f64| {
            Expect::near(name, value, target, 0.08 * target).digits(2).unit("Ω")
        };
        let eps = |name: &str, value: fn(&M) -> f64, target: f64| {
            Expect::near(name, value, target, 0.12 * target)
        };
        let even = [
            z("Z0e (even)", |m| or_nan(m.summary.z0_even_ohms), exp.z0_even_ohms),
            z("Z_comm (Z0e/2)", |m| or_nan(m.summary.z_common_ohms), exp.z_common_ohms),
            eps("eps_eff (even)", |m| or_nan(m.summary.eps_eff_even), exp.eps_eff_even),
        ];
        let odd = [
            z("Z0o (odd)", |m| or_nan(m.summary.z0_odd_ohms), exp.z0_odd_ohms),
            z("Z_diff (2*Z0o)", |m| or_nan(m.summary.z_diff_ohms), exp.z_diff_ohms),
            eps("eps_eff (odd)", |m| or_nan(m.summary.eps_eff_odd), exp.eps_eff_odd),
        ];
        let balance = || {
            Expect::below("Mode Balance", |m: &M| or_nan(m.summary.balance_ratio), 1e-3)
                .scientific(2)
        };
        match spec.excitation_mode {
            CoupledExcitationMode::SingleEndedModal => {
                let k_tol = (0.20 * exp.coupling_k).max(0.025);
                let mut checks: Vec<Expect<M>> = even.into_iter().chain(odd).collect();
                checks.push(
                    Expect::within(
                        "Coupling k",
                        |m: &CoupledMicrostripMeasured| or_nan(m.summary.coupling_k),
                        (exp.coupling_k - k_tol).max(f64::MIN_POSITIVE),
                        exp.coupling_k + k_tol,
                    )
                    .reference(exp.coupling_k)
                    .digits(4),
                );
                if spec.epsilon_r > 1.05 {
                    checks.push(
                        Expect::above(
                            "Modal skew (vp_o > vp_e)",
                            |m: &CoupledMicrostripMeasured| 100.0 * or_nan(m.summary.modal_velocity_skew),
                            0.0,
                        )
                        .reference(100.0 * exp.modal_velocity_skew)
                        .digits(2)
                        .unit("%"),
                    );
                }
                checks
            }
            CoupledExcitationMode::OddDifferential => odd.into_iter().chain([balance()]).collect(),
            CoupledExcitationMode::EvenCommon => even.into_iter().chain([balance()]).collect(),
        }
    }

    fn measure(cx: Cx<'_, Self>) -> Result<CoupledMicrostripMeasured, Pending> {
        let run = cx.run;
        let n = [&run.port_a1, &run.port_b1, &run.port_a2, &run.port_b2]
            .iter()
            .map(|p| p.extract_vi_from_history().0.len())
            .min()
            .unwrap_or(0);
        if n < MIN_SAMPLES {
            return Err(Pending(format!(
                "Collecting coupled-line waveforms ({n}/{} steps)...",
                run.recommended_steps()
            )));
        }
        Ok(CoupledMicrostripMeasured {
            summary: run.extract_summary(cx.dt, 4096),
            samples: n,
        })
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&CoupledMicrostripMeasured>) -> Vec<PlotData> {
        let (run, dt) = (cx.run, cx.dt);
        let exp = &run.expected;
        let to_pts = |arr: &[f64]| -> Vec<[f64; 2]> {
            arr.iter()
                .enumerate()
                .map(|(k, &v)| [(k as f64) * dt * 1e9, v])
                .collect()
        };
        let v = |p: &PortProbe| p.extract_vi_from_history().0;
        let mut plots = vec![PlotData {
            title: "Port Voltages V(t)".to_owned(),
            x_label: "Time (ns)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![
                PlotSeries::solid("V_A1 (port 1)", to_pts(&v(&run.port_a1))),
                PlotSeries::solid("V_B1 (port 1)", to_pts(&v(&run.port_b1))),
                PlotSeries::dashed("V_A2 (port 2)", to_pts(&v(&run.port_a2))),
                PlotSeries::dashed("V_B2 (port 2)", to_pts(&v(&run.port_b2))),
            ],
        }];
        let Some(m) = measured else {
            return plots;
        };

        let f_lo = 0.05 * run.f_max_hz;
        let f_hi = 0.70 * run.f_max_hz;
        let mut z_series = Vec::new();
        let mut k_series = Vec::new();
        let mut eps_series = Vec::new();

        if let Some(even) = &m.summary.even_net {
            let peak_e = CoupledMicrostripScenario::peak_v1_mag(even);
            let pts_ze: Vec<[f64; 2]> = even
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(k, &f)| f >= f_lo && f <= f_hi && CoupledMicrostripScenario::valid_bin(even, k, peak_e))
                .map(|(k, &f)| [f * 1e-9, even.z0_port1[k].re])
                .collect();
            let pts_ee: Vec<[f64; 2]> = even
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(k, &f)| f >= f_lo && f <= f_hi && CoupledMicrostripScenario::valid_bin(even, k, peak_e))
                .map(|(k, &f)| [f * 1e-9, even.eps_eff[k]])
                .collect();
            if !pts_ze.is_empty() {
                let x0 = pts_ze[0][0];
                let x1 = pts_ze[pts_ze.len() - 1][0];
                z_series.push(PlotSeries::solid("FDTD Z0e(f)", pts_ze));
                z_series.push(PlotSeries::dashed(
                    "KJ Z0e",
                    vec![[x0, exp.z0_even_ohms], [x1, exp.z0_even_ohms]],
                ));
            }
            if !pts_ee.is_empty() {
                let x0 = pts_ee[0][0];
                let x1 = pts_ee[pts_ee.len() - 1][0];
                eps_series.push(PlotSeries::solid("FDTD eps_eff_e(f)", pts_ee));
                eps_series.push(PlotSeries::dashed(
                    "KJ eps_eff_e",
                    vec![[x0, exp.eps_eff_even], [x1, exp.eps_eff_even]],
                ));
            }
        }

        if let Some(odd) = &m.summary.odd_net {
            let peak_o = CoupledMicrostripScenario::peak_v1_mag(odd);
            let pts_zo: Vec<[f64; 2]> = odd
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(k, &f)| f >= f_lo && f <= f_hi && CoupledMicrostripScenario::valid_bin(odd, k, peak_o))
                .map(|(k, &f)| [f * 1e-9, odd.z0_port1[k].re])
                .collect();
            let pts_zd: Vec<[f64; 2]> = pts_zo.iter().map(|&[f, z]| [f, 2.0 * z]).collect();
            let pts_eo: Vec<[f64; 2]> = odd
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(k, &f)| f >= f_lo && f <= f_hi && CoupledMicrostripScenario::valid_bin(odd, k, peak_o))
                .map(|(k, &f)| [f * 1e-9, odd.eps_eff[k]])
                .collect();
            if !pts_zo.is_empty() {
                let x0 = pts_zo[0][0];
                let x1 = pts_zo[pts_zo.len() - 1][0];
                z_series.push(PlotSeries::solid("FDTD Z0o(f)", pts_zo));
                z_series.push(PlotSeries::dashed(
                    "KJ Z0o",
                    vec![[x0, exp.z0_odd_ohms], [x1, exp.z0_odd_ohms]],
                ));
                z_series.push(PlotSeries::solid("FDTD Z_diff(f)", pts_zd));
                z_series.push(PlotSeries::dashed(
                    "KJ Z_diff",
                    vec![[x0, exp.z_diff_ohms], [x1, exp.z_diff_ohms]],
                ));
            }
            if !pts_eo.is_empty() {
                let x0 = pts_eo[0][0];
                let x1 = pts_eo[pts_eo.len() - 1][0];
                eps_series.push(PlotSeries::solid("FDTD eps_eff_o(f)", pts_eo));
                eps_series.push(PlotSeries::dashed(
                    "KJ eps_eff_o",
                    vec![[x0, exp.eps_eff_odd], [x1, exp.eps_eff_odd]],
                ));
            }
        }

        if let (Some(even), Some(odd)) = (&m.summary.even_net, &m.summary.odd_net) {
            let peak_e = CoupledMicrostripScenario::peak_v1_mag(even);
            let peak_o = CoupledMicrostripScenario::peak_v1_mag(odd);
            let pts_k: Vec<[f64; 2]> = even
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(k, &f)| {
                    f >= f_lo
                        && f <= f_hi
                        && CoupledMicrostripScenario::valid_bin(even, k, peak_e)
                        && CoupledMicrostripScenario::valid_bin(odd, k, peak_o)
                })
                .filter_map(|(k, &f)| {
                    let ze = even.z0_port1[k].re;
                    let zo = odd.z0_port1[k].re;
                    ((ze + zo).abs() > 1e-6).then_some([f * 1e-9, (ze - zo) / (ze + zo)])
                })
                .collect();
            if !pts_k.is_empty() {
                let x0 = pts_k[0][0];
                let x1 = pts_k[pts_k.len() - 1][0];
                k_series.push(PlotSeries::solid("FDTD k(f)", pts_k));
                k_series.push(PlotSeries::dashed(
                    "KJ k",
                    vec![[x0, exp.coupling_k], [x1, exp.coupling_k]],
                ));
            }
        }

        if !z_series.is_empty() {
            plots.push(PlotData {
                title: "Modal & Diff Impedance Z(f)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Impedance (Ω)".to_owned(),
                series: z_series,
            });
        }
        if !k_series.is_empty() {
            plots.push(PlotData {
                title: "Coupling Coefficient k(f)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Coupling k".to_owned(),
                series: k_series,
            });
        }
        if !eps_series.is_empty() {
            plots.push(PlotData {
                title: "Modal Effective Permittivity".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "eps_eff".to_owned(),
                series: eps_series,
            });
        }

        plots
    }

    fn summary(cx: Cx<'_, Self>, m: &CoupledMicrostripMeasured) -> String {
        let exp = &cx.run.expected;
        let s = &m.summary;
        match (s.z0_even_ohms, s.z0_odd_ohms, s.coupling_k) {
            (Some(ze), Some(zo), Some(k)) => format!(
                "Z0e={ze:.1} Ω (KJ {:.1}), Z0o={zo:.1} Ω (KJ {:.1}), Zdiff={:.1} Ω, k={k:.3} (KJ {:.3})",
                exp.z0_even_ohms,
                exp.z0_odd_ohms,
                2.0 * zo,
                exp.coupling_k,
            ),
            (None, Some(zo), _) => format!(
                "Pure odd mode: Z0o={zo:.1} Ω (KJ {:.1}), Zdiff={:.1} Ω (KJ {:.1})",
                exp.z0_odd_ohms,
                2.0 * zo,
                exp.z_diff_ohms,
            ),
            (Some(ze), None, _) => format!(
                "Pure even mode: Z0e={ze:.1} Ω (KJ {:.1}), Zcomm={:.1} Ω (KJ {:.1})",
                exp.z0_even_ohms,
                0.5 * ze,
                exp.z_common_ohms,
            ),
            _ => "Awaiting sufficient spectral energy in passband...".to_owned(),
        }
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut CoupledMicrostripSpec, ui: &mut egui::Ui) {
        editor::render_coupled_microstrip_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    #![allow(unused_imports)]
    use gpu_common::primitives::Axis3D;

    use super::*;
    use crate::editors::*;

    pub(super) fn render_coupled_microstrip_editor(ui: &mut egui::Ui, cfg: &mut CoupledMicrostripSpec) {
        egui::Grid::new("cfg:coupled_microstrip")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Excitation Mode");
                egui::ComboBox::from_id_salt("cfg:coupled:mode")
                    .selected_text(cfg.excitation_mode.label())
                    .show_ui(ui, |ui| {
                        for mode in [
                            CoupledExcitationMode::SingleEndedModal,
                            CoupledExcitationMode::OddDifferential,
                            CoupledExcitationMode::EvenCommon,
                        ] {
                            ui.selectable_value(&mut cfg.excitation_mode, mode, mode.label());
                        }
                    });
                ui.end_row();

                let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
                    ui.label(label);
                    let mut v = *m * 1e3;
                    if ui
                        .add(egui::DragValue::new(&mut v).speed(0.01).range(range))
                        .changed()
                    {
                        *m = v * 1e-3;
                    }
                    ui.end_row();
                };
                mm(ui, "Trace Width (mm)", &mut cfg.trace_width_m, 0.05..=5.0);
                mm(ui, "Trace Gap S (mm)", &mut cfg.trace_gap_m, 0.05..=5.0);
                mm(
                    ui,
                    "Substrate Height h (mm)",
                    &mut cfg.substrate_height_m,
                    0.05..=5.0,
                );
                mm(ui, "Resolution (mm)", &mut cfg.resolution_m, 0.02..=2.0);

                ui.label("Substrate eps_r");
                ui.add(
                    egui::DragValue::new(&mut cfg.epsilon_r)
                        .speed(0.05)
                        .range(1.0..=16.0),
                );
                ui.end_row();

                ui.label("2D PEC Sheets (t = 0)");
                let mut pec = cfg.uses_pec_sheets();
                if ui.checkbox(&mut pec, "").changed() {
                    cfg.set_pec_sheets(pec);
                }
                ui.end_row();

                ui.label("Stop Reflections");
                ui.add(
                    egui::DragValue::new(&mut cfg.max_reflections)
                        .speed(0.1)
                        .range(0.5..=20.0),
                );
                ui.end_row();
            });
    }
}
