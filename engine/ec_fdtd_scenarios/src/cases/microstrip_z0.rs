//! Uniform microstrip transmission-line characteristic impedance, effective permittivity, and
//! matched 2-port S-parameter validation scenarios (supporting both volumetric copper and
//! zero-thickness 2D PEC sheets).

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, LinePort, LinePortId, Material, MeshReport, Mesher,
    Shape, ShapeId, SourceId,
    grid::{COPPER_SIGMA, FR4_EPSILON_R},
    probes::{PortProbe, ProbeHandle},
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::line_mesh::{LineFeatures, line_mesher};
use crate::{
    CompiledScene, StopRule,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    transit_steps,
    report::{InfoRow, PlotData, PlotSeries},
    rf_math::{
        C0_SI, MicrostripAnalytics, TwoPortNetworkResult, bipolar_gaussian_pulse_timed,
        extract_two_port_network, gaussian_pulse_steps, median, microstrip_hammerstad_jensen,
        microstrip_wheeler, recommended_gaussian_pulse,
    },
};

/// A uniform microstrip line, in metres. The board (ground, substrate and, along `x`, the
/// trace) runs into the PML on the `x` and `y` faces; `z` has air above and below.
#[derive(Clone, Debug, PartialEq)]
pub struct MicrostripSpec {
    pub label: String,
    pub trace_width_m: f64,
    pub substrate_height_m: f64,
    /// Copper thickness of the trace and ground. `0` draws both as zero-thickness PEC sheets.
    pub metal_thickness_m: f64,
    pub epsilon_r: f32,
    pub conductor_sigma: f32,
    /// Highest frequency the launch pulse excites. The checks read fractions of it.
    pub f_max_hz: f64,
    /// Cell width at the traces and through the substrate under them; elsewhere the cells are
    /// graded coarser (see [`crate::line_mesh`]).
    pub resolution_m: f64,
    /// PML cells on the `x`, `y` and `z` faces.
    pub pml_cells: [usize; 3],
    pub air_below_m: f64,
    pub air_above_m: f64,
    /// Substrate either side of the trace.
    pub side_margin_m: f64,
    /// Launch plane from the board's `-x` edge.
    pub launch_x_m: f64,
    pub port1_from_launch_m: f64,
    pub port_separation_m: f64,
    /// Board beyond port 2.
    pub board_past_port2_m: f64,
    /// Current-loop margins beside and above the trace.
    pub loop_margin_across_m: f64,
    pub loop_margin_above_m: f64,
}

impl Default for MicrostripSpec {
    fn default() -> Self {
        Self::fr4_standard_50ohm()
    }
}

impl MicrostripSpec {
    /// A copper line one `resolution_m` thick, meshed with `resolution_m` cells in the substrate.
    /// The pulse reaches the frequency with 20 cells per wavelength there, and the layout
    /// distances are multiples of `resolution_m`.
    pub fn volumetric(
        label: impl Into<String>,
        trace_width_m: f64,
        substrate_height_m: f64,
        epsilon_r: f32,
        resolution_m: f64,
    ) -> Self {
        let cpw = 20.0;
        let r = resolution_m;
        Self {
            label: label.into(),
            trace_width_m,
            substrate_height_m,
            metal_thickness_m: r,
            epsilon_r,
            conductor_sigma: COPPER_SIGMA,
            f_max_hz: C0_SI / (cpw * f64::from(epsilon_r).sqrt() * r),
            resolution_m: r,
            pml_cells: [10, 10, 8],
            air_below_m: 2.0 * r,
            air_above_m: 12.0 * r,
            side_margin_m: 10.0 * r,
            launch_x_m: 4.0 * r,
            port1_from_launch_m: 16.0 * r,
            port_separation_m: 20.0 * r,
            board_past_port2_m: 10.0 * r,
            loop_margin_across_m: 2.0 * r,
            loop_margin_above_m: 2.0 * r,
        }
    }

    /// Zero-thickness PEC sheets, meshed with `resolution_m` cells in the substrate. The pulse
    /// reaches the frequency with 10 cells per wavelength there, and the layout distances are
    /// multiples of `resolution_m`.
    pub fn pec_sheet(
        label: impl Into<String>,
        trace_width_m: f64,
        substrate_height_m: f64,
        epsilon_r: f32,
        resolution_m: f64,
    ) -> Self {
        let cpw = 10.0;
        Self {
            metal_thickness_m: 0.0,
            f_max_hz: C0_SI / (cpw * f64::from(epsilon_r).sqrt() * resolution_m),
            board_past_port2_m: 12.0 * resolution_m,
            ..Self::volumetric(
                label,
                trace_width_m,
                substrate_height_m,
                epsilon_r,
                resolution_m,
            )
        }
    }

    pub fn fr4_low_z_33ohm() -> Self {
        Self::volumetric("FR-4 Low-Z (~33 Ω)", 2.8e-3, 0.8e-3, FR4_EPSILON_R, 0.2e-3)
    }

    pub fn fr4_standard_50ohm() -> Self {
        Self::volumetric(
            "FR-4 Standard (~50 Ω)",
            1.4e-3,
            0.8e-3,
            FR4_EPSILON_R,
            0.2e-3,
        )
    }

    pub fn fr4_high_z_80ohm() -> Self {
        Self::volumetric(
            "FR-4 High-Z (~80 Ω)",
            0.6e-3,
            0.9e-3,
            FR4_EPSILON_R,
            0.15e-3,
        )
    }

    pub fn rogers_50ohm_fine_scale() -> Self {
        Self::volumetric("Rogers 50 Ω (0.1 mm)", 1.0e-3, 0.5e-3, 3.48, 0.1e-3)
    }

    pub fn air_microstrip_coarse_scale() -> Self {
        Self::volumetric("Air Microstrip (0.5 mm)", 4.0e-3, 2.0e-3, 1.0, 0.5e-3)
    }

    pub fn pec_sheet_50ohm_fr4() -> Self {
        Self::pec_sheet(
            "2D PEC Sheet 50 Ω FR-4",
            1.6e-3,
            0.8e-3,
            FR4_EPSILON_R,
            0.2e-3,
        )
    }

    pub fn pec_sheet_high_z_85ohm_fr4() -> Self {
        Self::pec_sheet(
            "2D PEC Sheet 85 Ω FR-4",
            0.6e-3,
            0.9e-3,
            FR4_EPSILON_R,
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

    pub fn port_x_m(&self) -> [f64; 2] {
        let p1 = self.launch_x_m + self.port1_from_launch_m;
        [p1, p1 + self.port_separation_m]
    }

    pub fn hammerstad_jensen(&self) -> Result<MicrostripAnalytics, String> {
        microstrip_hammerstad_jensen(
            self.trace_width_m,
            self.substrate_height_m,
            self.epsilon_r as f64,
            self.metal_thickness_m,
        )
    }

    pub fn wheeler(&self) -> Result<MicrostripAnalytics, String> {
        microstrip_wheeler(
            self.trace_width_m,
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
        let non_negative = [
            ("metal_thickness_m", self.metal_thickness_m),
            ("air_below_m", self.air_below_m),
            ("air_above_m", self.air_above_m),
            ("side_margin_m", self.side_margin_m),
            ("launch_x_m", self.launch_x_m),
            ("port1_from_launch_m", self.port1_from_launch_m),
            ("board_past_port2_m", self.board_past_port2_m),
            ("loop_margin_across_m", self.loop_margin_across_m),
            ("loop_margin_above_m", self.loop_margin_above_m),
        ];
        for (name, v) in non_negative {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("{name} must be finite and >= 0 (got {v})"));
            }
        }
        if !self.epsilon_r.is_finite() || self.epsilon_r < 1.0 {
            return Err("epsilon_r must be finite and >= 1.0".to_owned());
        }
        Ok(())
    }
}

/// The microstrip declared in metres, with the ids of its parts, its launch and its ports.
pub struct MicrostripGeometry {
    pub scene: ContinuousScene,
    pub ground: ShapeId,
    pub substrate: ShapeId,
    pub trace: ShapeId,
    /// The `Z`-directed launch source across the substrate under the trace.
    pub launch: SourceId,
    pub ports: [LinePortId; 2],
}

impl MicrostripSpec {
    /// The line in metres: the ground on `z <= 0`, the substrate on `0..h`, the trace on top,
    /// all running the length of the board; the launch source at `launch_x_m`; and the two
    /// measurement planes.
    pub fn geometry(&self) -> Result<MicrostripGeometry, String> {
        self.validate()?;
        let (w, h, t) = (
            self.trace_width_m,
            self.substrate_height_m,
            self.metal_thickness_m,
        );
        let [_, port2_x] = self.port_x_m();
        let lx = port2_x + self.board_past_port2_m;
        let ly = w + 2.0 * self.side_margin_m;
        let (y0, y1) = (self.side_margin_m, self.side_margin_m + w);

        let mut scene = ContinuousScene::new();
        let (ground, trace) = if self.uses_pec_sheets() {
            let ground = scene.add(Material::pec(), Shape::sheet_xy(0.0, (0.0, lx), (0.0, ly)));
            let trace = scene.add(Material::pec(), Shape::sheet_xy(h, (0.0, lx), (y0, y1)));
            (ground, trace)
        } else {
            let copper = Material::dielectric(
                "Copper",
                1.0,
                self.conductor_sigma,
                1.0,
                [0.85, 0.55, 0.2, 1.0],
            );
            let ground = scene.add(copper.clone(), Shape::cuboid([0.0, 0.0, -t], [lx, ly, 0.0]));
            let trace = scene.add(copper, Shape::cuboid([0.0, y0, h], [lx, y1, h + t]));
            (ground, trace)
        };
        let substrate = scene.add(
            Material::dielectric(
                "Substrate",
                self.epsilon_r,
                0.0,
                1.0,
                [0.16, 0.45, 0.24, 0.45],
            ),
            Shape::cuboid([0.0; 3], [lx, ly, h]),
        );
        let x = self.launch_x_m;
        let launch = scene.add_source(Aabb::cuboid([x, y0, 0.0], [x, y1, h]), Axis3D::Z);
        scene
            .label(ground, "ground")
            .label(trace, "trace")
            .label(substrate, "substrate")
            .label(launch, "port1_launch");

        let ports = self.port_x_m().map(|x| {
            scene.add_line_port(
                LinePort::new(Axis3D::X, x, trace, ground)
                    .margins(self.loop_margin_across_m, self.loop_margin_above_m),
            )
        });
        scene.label(ports[0], "port1").label(ports[1], "port2");
        Ok(MicrostripGeometry {
            scene,
            ground,
            substrate,
            trace,
            launch,
            ports,
        })
    }

    /// `resolution_m` cells at the trace and graded cells elsewhere ([`line_mesher`]), PML on
    /// every face, and air padding only in `z`.
    pub fn mesher(&self) -> Mesher {
        let [px, py, pz] = self.pml_cells;
        let (h, t) = (self.substrate_height_m, self.metal_thickness_m);
        let trace = [(self.side_margin_m, self.side_margin_m + self.trace_width_m)];
        let features = LineFeatures {
            stack_z: (-t, h + t),
            traces_y: &trace,
            along_x: &[self.launch_x_m],
            reach_m: h,
        };
        line_mesher(self.f_max_hz, self.epsilon_r, self.resolution_m, &features)
            .pml_axis(Axis3D::X, px)
            .pml_axis(Axis3D::Y, py)
            .pml_axis(Axis3D::Z, pz)
            .padding_axis(Axis3D::Z, self.air_below_m, self.air_above_m)
    }

    /// The geometry, meshed.
    pub fn compile(&self) -> Result<(MicrostripGeometry, DiscreteScene, MeshReport), String> {
        let geom = self.geometry()?;
        let (discrete, report) = self.mesher().mesh(&geom.scene)?;
        Ok((geom, discrete, report))
    }
}

/// Uniform microstrip impedance, dispersion, and matched 2-port S-parameter scenario.
pub struct MicrostripZ0Scenario {
    pub spec: MicrostripSpec,
    pub expected: MicrostripAnalytics,
    sources: Vec<SourceHandle>,
    pub port1: PortProbe,
    pub port2: PortProbe,
    pub f_max_hz: f64,
    pulse: Vec<f32>,
    dt: f64,
    grid_size: Vector3<usize>,
    sub_z_mid: usize,
}

impl MicrostripZ0Scenario {
    pub fn build(stream: GpuStream, spec: MicrostripSpec) -> Result<(Simulation, Self), String> {
        spec.validate()?;
        let expected = spec.hammerstad_jensen()?;
        let (geom, discrete, report) = spec.compile()?;
        let sim = discrete.bake_simulation(stream)?;
        let dt = sim.dt();
        let src = sim
            .source(geom.launch)
            .ok_or("launch source was not baked")?;
        let [port1, port2] = geom.ports.map(|id| sim.line_port(id).cloned());
        let port1 = port1.ok_or("port1 was not baked")?;
        let port2 = port2.ok_or("port2 was not baked")?;
        let sub_z_mid = report
            .grid
            .cell_at(Vector3::new(
                geom.scene
                    .bounds_of(geom.substrate)
                    .ok_or("no substrate")?
                    .center()
                    .x,
                spec.side_margin_m + 0.5 * spec.trace_width_m,
                0.5 * spec.substrate_height_m,
            ))?
            .z;

        let f_max_hz = spec.f_max_hz;
        let pulse = if spec.uses_pec_sheets() {
            bipolar_gaussian_pulse_timed(dt, f_max_hz)
        } else {
            let n = gaussian_pulse_steps(dt, f_max_hz, 20.0, 5.0);
            recommended_gaussian_pulse(dt, f_max_hz, n, 1.0, 20.0, 5.0)
        };

        Ok((
            sim,
            Self {
                spec,
                expected,
                sources: vec![src],
                port1,
                port2,
                f_max_hz,
                pulse,
                dt,
                grid_size: report.grid.size,
                sub_z_mid,
            },
        ))
    }

    pub fn pulse_waveform(&self) -> &[f32] {
        &self.pulse
    }

    pub fn extract_network(&self, dt: f64, min_nfft: usize) -> TwoPortNetworkResult {
        let (v1, i1) = self.port1.extract_vi_from_history();
        let (v2, i2) = self.port2.extract_vi_from_history();
        extract_two_port_network(
            &v1,
            &i1,
            &v2,
            &i2,
            dt,
            self.spec.port_separation_m,
            Some(self.expected.z0_ohms),
            1,
            min_nfft,
        )
    }
}

impl LiveRun for MicrostripZ0Scenario {
    fn pulse_duration_s(&self, dt: f64) -> Option<f64> {
        Some(self.pulse.len() as f64 * dt)
    }

    fn suggested_z_slice(&self) -> usize {
        self.sub_z_mid
    }

    /// The pulse, then three transits of the board: in simulated time, whatever the mesh.
    fn recommended_steps(&self) -> usize {
        let board_m = self.spec.port_x_m()[1] + self.spec.board_past_port2_m;
        let pulse_s = self.pulse.len() as f64 * self.dt;
        transit_steps(board_m, self.expected.eps_eff, 3.0, pulse_s, self.dt)
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        vec![
            &self.port1.v_probe,
            &self.port1.i_probe,
            &self.port2.v_probe,
            &self.port2.i_probe,
        ]
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        self.pulse.get(step).copied().unwrap_or(0.0)
    }
}

// ---------------------------------------------------------------------------------------------
// The family: its variants, what it measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// A uniform microstrip between two ports, read against Hammerstad-Jensen.
pub struct MicrostripZ0;

macro_rules! microstrip_variant {
    ($name:ident, $slug:literal, $label:literal, $brief:literal, $spec:path) => {
        pub static $name: Variant<MicrostripZ0> = Variant {
            slug: $slug,
            label: $label,
            brief: $brief,
            spec: $spec,
        };
    };
}

microstrip_variant!(
    FR4_50OHM,
    "microstrip/fr4_50ohm",
    "Microstrip Z0: 50 Ω FR-4",
    "Volumetric 50 Ω FR-4 line: Z0, eps_eff & matched S-params",
    MicrostripSpec::fr4_standard_50ohm
);
microstrip_variant!(
    FR4_33OHM,
    "microstrip/fr4_33ohm",
    "Microstrip Z0: 33 Ω FR-4",
    "Wide low-Z (~33 Ω) FR-4 line vs Hammerstad-Jensen",
    MicrostripSpec::fr4_low_z_33ohm
);
microstrip_variant!(
    FR4_80OHM,
    "microstrip/fr4_80ohm",
    "Microstrip Z0: 80 Ω FR-4",
    "Narrow high-Z (~80 Ω) FR-4 line vs Hammerstad-Jensen",
    MicrostripSpec::fr4_high_z_80ohm
);
microstrip_variant!(
    ROGERS_50OHM,
    "microstrip/rogers_50ohm",
    "Microstrip Z0: 50 Ω Rogers",
    "Fine-scale Rogers 50 Ω line (eps_r=3.48) vs Hammerstad-Jensen",
    MicrostripSpec::rogers_50ohm_fine_scale
);
microstrip_variant!(
    AIR,
    "microstrip/air",
    "Microstrip Z0: Air Line",
    "Coarse-scale air microstrip (eps_r=1.0) vs Hammerstad-Jensen",
    MicrostripSpec::air_microstrip_coarse_scale
);
microstrip_variant!(
    PEC_SHEET_50OHM,
    "microstrip/pec_sheet_50ohm",
    "2D PEC Sheet: 50 Ω FR-4",
    "Zero-thickness 2D PEC 50 Ω FR-4 trace vs Hammerstad-Jensen t=0",
    MicrostripSpec::pec_sheet_50ohm_fr4
);
microstrip_variant!(
    PEC_SHEET_85OHM,
    "microstrip/pec_sheet_85ohm",
    "2D PEC Sheet: 85 Ω FR-4",
    "Zero-thickness 2D PEC 85 Ω FR-4 trace vs Hammerstad-Jensen t=0",
    MicrostripSpec::pec_sheet_high_z_85ohm_fr4
);

/// Probe samples needed before the ports' spectra can be read.
const MIN_FFT_SAMPLES: usize = 200;

/// Medians over `0.04..0.18 f_max` of the line's extracted 2-port network.
#[derive(Clone, Debug)]
pub struct MicrostripZ0Measured {
    pub z0_ohms: f64,
    /// `|Im(Z0)| / |Re(Z0)|`.
    pub z0_imag_ratio: f64,
    pub eps_eff: f64,
    pub s11: f64,
    pub s21: f64,
    /// `|S11|² + |S21|²`.
    pub power: f64,
    /// `[GHz, value]` over `0.04..0.35 f_max`.
    pub z0_curve: Vec<[f64; 2]>,
    pub s11_curve: Vec<[f64; 2]>,
    pub s21_curve: Vec<[f64; 2]>,
    pub samples: usize,
}

impl MicrostripSpec {
    /// How far the measured `Z0` may be from Hammerstad-Jensen's (relative).
    fn z0_tolerance(&self) -> f64 {
        if self.uses_pec_sheets() { 0.06 } else { 0.08 }
    }
}

impl ScenarioFamily for MicrostripZ0 {
    type Spec = MicrostripSpec;
    type Run = MicrostripZ0Scenario;
    type Measured = MicrostripZ0Measured;

    const NAMESPACE: &'static str = "microstrip";
    const CATEGORY: &'static str = "2. Microstrip Impedance";
    const DESCRIPTION: &'static str = "Uniform microstrip line comparing extracted Z0(f), eps_eff(f), S11(f), and S21(f) against Hammerstad & Jensen (1980).";

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<MicrostripZ0>; 7] = [
            &FR4_50OHM,
            &FR4_33OHM,
            &FR4_80OHM,
            &ROGERS_50OHM,
            &AIR,
            &PEC_SHEET_50OHM,
            &PEC_SHEET_85OHM,
        ];
        &VARIANTS
    }

    fn title(spec: &MicrostripSpec) -> String {
        format!("Microstrip Z0: {}", spec.label)
    }

    fn stop_rule(_spec: &MicrostripSpec) -> StopRule {
        StopRule::EnergyDecay {
            decay_db: -50.0,
            max_time_s: 2.0e-9,
        }
    }

    fn compile_scene(spec: &MicrostripSpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.compile().map(|(g, d, r)| (g.scene, d, r)))
    }

    fn build(
        spec: &MicrostripSpec,
        stream: GpuStream,
    ) -> Result<(Simulation, MicrostripZ0Scenario), String> {
        MicrostripZ0Scenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, run) = (cx.spec, cx.run);
        let size = run.grid_size;
        vec![
            InfoRow::new("Grid", format!("{}×{}×{}", size.x, size.y, size.z)),
            InfoRow::new(
                "Conductor",
                if spec.uses_pec_sheets() {
                    "Zero-thickness 2D PEC sheet (t = 0)".to_owned()
                } else {
                    format!(
                        "Volumetric copper (t = {:.2} mm)",
                        spec.metal_thickness_m * 1e3
                    )
                },
            ),
            InfoRow::new(
                "Geometry",
                format!(
                    "W={:.2} mm, h={:.2} mm, W/h={:.2}",
                    spec.trace_width_m * 1e3,
                    spec.substrate_height_m * 1e3,
                    run.expected.width_over_height
                ),
            ),
            InfoRow::new("Substrate", format!("eps_r = {:.2}", spec.epsilon_r)),
            InfoRow::new(
                "HJ Expected",
                format!(
                    "Z0 = {:.2} Ω, eps_eff = {:.3}",
                    run.expected.z0_ohms, run.expected.eps_eff
                ),
            ),
        ]
    }

    /// `Z0` within 8% of Hammerstad-Jensen (6% for PEC sheets), `eps_eff` within 10% (not for
    /// sheets, whose zero thickness HJ's `eps_eff` does not model), and a matched line's S-params.
    fn expectations(spec: &MicrostripSpec) -> Vec<Expect<MicrostripZ0Measured>> {
        let Ok(hj) = spec.hammerstad_jensen() else {
            return Vec::new();
        };
        let mut checks = vec![
            Expect::near(
                "Z0 vs Hammerstad-Jensen",
                |m: &MicrostripZ0Measured| m.z0_ohms,
                hj.z0_ohms,
                spec.z0_tolerance() * hj.z0_ohms,
            )
            .digits(2)
            .unit("Ω"),
            Expect::below("Im(Z0) / Re(Z0)", |m| m.z0_imag_ratio, 0.08),
        ];
        if !spec.uses_pec_sheets() {
            checks.push(Expect::near("eps_eff vs HJ", |m| m.eps_eff, hj.eps_eff, 0.10 * hj.eps_eff));
        }
        checks.extend([
            Expect::below("Matched |S11|", |m: &MicrostripZ0Measured| m.s11, 0.10),
            Expect::within("Matched |S21|", |m| m.s21, 0.94, 1.05),
            Expect::within("Power |S11|^2+|S21|^2", |m| m.power, 0.90, 1.10),
        ]);
        checks
    }

    fn measure(cx: Cx<'_, Self>) -> Result<MicrostripZ0Measured, Pending> {
        let (run, dt) = (cx.run, cx.dt);
        let (v1, _) = run.port1.extract_vi_from_history();
        let (v2, _) = run.port2.extract_vi_from_history();
        let n = v1.len().min(v2.len());
        if n < MIN_FFT_SAMPLES {
            return Err(Pending(format!(
                "Propagating pulse ({n} / {MIN_FFT_SAMPLES} steps before FFT)..."
            )));
        }
        let net = run.extract_network(dt, 4096);
        let (f_lo, f_hi, f_plot_hi) = (0.04 * run.f_max_hz, 0.18 * run.f_max_hz, 0.35 * run.f_max_hz);

        let (mut z_re, mut imag_ratio, mut eps, mut s11, mut s21, mut power) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut z0_curve, mut s11_curve, mut s21_curve) = (Vec::new(), Vec::new(), Vec::new());
        for (k, &f) in net.freqs_hz.iter().enumerate() {
            let (z, s11_k, s21_k) = (net.z0_port1[k], net.s11[k].norm(), net.s21[k].norm());
            if f >= f_lo && f <= f_plot_hi {
                let f_ghz = f * 1e-9;
                z0_curve.push([f_ghz, z.re]);
                s11_curve.push([f_ghz, s11_k]);
                s21_curve.push([f_ghz, s21_k]);
            }
            if f >= f_lo && f <= f_hi {
                z_re.push(z.re);
                imag_ratio.push(z.im.abs() / z.re.abs().max(1e-6));
                eps.push(net.eps_eff[k]);
                s11.push(s11_k);
                s21.push(s21_k);
                power.push(s11_k * s11_k + s21_k * s21_k);
            }
        }
        Ok(MicrostripZ0Measured {
            z0_ohms: median(&z_re),
            z0_imag_ratio: median(&imag_ratio),
            eps_eff: median(&eps),
            s11: median(&s11),
            s21: median(&s21),
            power: median(&power),
            z0_curve,
            s11_curve,
            s21_curve,
            samples: n,
        })
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&MicrostripZ0Measured>) -> Vec<PlotData> {
        let (run, dt) = (cx.run, cx.dt);
        let (v1, _) = run.port1.extract_vi_from_history();
        let (v2, _) = run.port2.extract_vi_from_history();
        let ps = |v: &[f64]| -> Vec<[f64; 2]> {
            v.iter()
                .enumerate()
                .map(|(t, &x)| [(t as f64) * dt * 1e12, x])
                .collect()
        };
        let mut plots = vec![PlotData {
            title: "Port Voltages V1(t), V2(t)".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![
                PlotSeries::solid("V1(t) [Port 1]", ps(&v1)),
                PlotSeries::solid("V2(t) [Port 2]", ps(&v2)),
            ],
        }];
        if let Some(m) = measured {
            let z0_hj = run.expected.z0_ohms;
            plots.push(PlotData {
                title: "Characteristic Impedance Re(Z0(f))".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Z0 (Ω)".to_owned(),
                series: vec![
                    PlotSeries::solid("FDTD Z0(f)", m.z0_curve.clone()),
                    PlotSeries::dashed(
                        "Hammerstad-Jensen",
                        m.z0_curve.iter().map(|&[f, _]| [f, z0_hj]).collect(),
                    ),
                ],
            });
            plots.push(PlotData {
                title: "Matched 2-Port |S11|, |S21|".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Magnitude".to_owned(),
                series: vec![
                    PlotSeries::solid("|S11|", m.s11_curve.clone()),
                    PlotSeries::solid("|S21|", m.s21_curve.clone()),
                ],
            });
        }
        plots
    }

    fn summary(cx: Cx<'_, Self>, m: &MicrostripZ0Measured) -> String {
        let z0_hj = cx.run.expected.z0_ohms;
        format!(
            "{}: Z0={:.2} Ω vs {z0_hj:.2} Ω ({:.2}% err) at {} steps",
            cx.spec.label,
            m.z0_ohms,
            100.0 * (m.z0_ohms - z0_hj).abs() / z0_hj,
            m.samples
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut MicrostripSpec, ui: &mut egui::Ui) {
        editor::render_microstrip_spec_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    #![allow(unused_imports)]
    use gpu_common::primitives::Axis3D;

    use super::*;
    use crate::editors::*;

    pub(super) fn render_microstrip_spec_editor(ui: &mut egui::Ui, spec: &mut MicrostripSpec) {
        egui::Grid::new("cfg:microstrip")
            .num_columns(2)
            .show(ui, |ui| {
                let mm = |ui: &mut egui::Ui, label: &str, metres: &mut f64, max_mm: f64| {
                    ui.label(label);
                    let mut v = *metres * 1e3;
                    if ui
                        .add(
                            egui::DragValue::new(&mut v)
                                .speed(0.01)
                                .range(0.02..=max_mm),
                        )
                        .changed()
                    {
                        *metres = v * 1e-3;
                    }
                    ui.end_row();
                };
                mm(ui, "Trace width (mm)", &mut spec.trace_width_m, 20.0);
                mm(ui, "Sub height (mm)", &mut spec.substrate_height_m, 10.0);
                mm(ui, "Resolution (mm)", &mut spec.resolution_m, 5.0);

                ui.label("f_max (GHz)");
                let mut ghz = spec.f_max_hz * 1e-9;
                if ui
                    .add(egui::DragValue::new(&mut ghz).speed(0.5).range(1.0..=200.0))
                    .changed()
                {
                    spec.f_max_hz = ghz * 1e9;
                }
                ui.end_row();

                ui.label("Substrate eps_r");
                ui.add(
                    egui::DragValue::new(&mut spec.epsilon_r)
                        .speed(0.1)
                        .range(1.0..=30.0),
                );
                ui.end_row();

                ui.label("2D PEC sheet (t=0)");
                let mut sheets = spec.uses_pec_sheets();
                if ui.checkbox(&mut sheets, "").changed() {
                    spec.set_pec_sheets(sheets);
                }
                ui.end_row();

                mm(ui, "Port spacing (mm)", &mut spec.port_separation_m, 40.0);
            });
    }
}
