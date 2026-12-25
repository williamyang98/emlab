//! Stepped-impedance 2-port microstrip S-parameter validation scenario comparing FDTD
//! `|S11(f)|` and `|S21(f)|` directly against the analytical lossless 2-port ABCD formula.

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, LinePort, LinePortId, MeshReport, Mesher, Shape,
    SourceId,
    grid::{COPPER_SIGMA, FR4_EPSILON_R},
    probes::{PortProbe, ProbeHandle},
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::line_mesh::{LineFeatures, line_mesher};
use crate::materials::{conductor, substrate};
use crate::{
    ComparedWith, CompiledScene, StopRule,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    steps_for,
    report::{InfoRow, PlotData, PlotSeries},
    rf_math::{
        MicrostripAnalytics, TwoPortNetworkResult, cascaded_line_sparams,
        extract_two_port_network, gaussian_pulse_steps, microstrip_hammerstad_jensen,
        recommended_gaussian_pulse,
    },
};

/// A 2-port stepped-impedance microstrip (`feed Z1 -> section Z2 -> feed Z1`), in metres.
/// Copper ground and traces; the board runs into the PML on the `x` and `y` faces, and the
/// line is centred across it.
#[derive(Clone, Debug, PartialEq)]
pub struct SteppedMicrostripSpec {
    pub feed_width_m: f64,
    pub section_width_m: f64,
    pub section_length_m: f64,
    pub substrate_height_m: f64,
    pub metal_thickness_m: f64,
    pub epsilon_r: f32,
    pub conductor_sigma: f32,
    /// Highest frequency the launch pulse excites.
    pub f_max_hz: f64,
    /// Cell width at the traces and through the substrate under them; elsewhere the cells are
    /// graded coarser (see [`crate::line_mesh`]).
    pub resolution_m: f64,
    /// PML cells on the `x`, `y` and `z` faces.
    pub pml_cells: [usize; 3],
    pub air_below_m: f64,
    pub air_above_m: f64,
    /// Substrate outside the widest trace on each side.
    pub side_margin_m: f64,
    /// Launch plane from the board's `-x` edge.
    pub launch_x_m: f64,
    pub port1_from_launch_m: f64,
    pub port1_to_step_m: f64,
    pub step_to_port2_m: f64,
    /// Board beyond port 2.
    pub board_past_port2_m: f64,
    pub loop_margin_across_m: f64,
    pub loop_margin_above_m: f64,
}

impl Default for SteppedMicrostripSpec {
    fn default() -> Self {
        Self {
            feed_width_m: 1.4e-3,
            section_width_m: 3.6e-3,
            section_length_m: 6.4e-3,
            substrate_height_m: 0.8e-3,
            metal_thickness_m: 0.2e-3,
            epsilon_r: FR4_EPSILON_R,
            conductor_sigma: COPPER_SIGMA,
            f_max_hz: 15.0e9,
            resolution_m: 0.2e-3,
            pml_cells: [10, 10, 8],
            air_below_m: 0.4e-3,
            air_above_m: 2.4e-3,
            side_margin_m: 2.0e-3,
            launch_x_m: 0.8e-3,
            port1_from_launch_m: 3.2e-3,
            port1_to_step_m: 2.0e-3,
            step_to_port2_m: 2.0e-3,
            board_past_port2_m: 2.0e-3,
            loop_margin_across_m: 0.4e-3,
            loop_margin_above_m: 0.4e-3,
        }
    }
}

impl SteppedMicrostripSpec {
    /// Simulated time the workbench runs (seconds), whatever the mesh's time step.
    pub const RUN_DURATION_S: f64 = 0.37e-9;

    /// The matching uniform thru line: the same board and ports with the section at the feed
    /// width. Build it with [`SteppedMicrostripScenario::build_thru`] to share the DUT's grid.
    pub fn thru_reference(&self) -> Self {
        let mut thru = self.clone();
        thru.section_width_m = self.feed_width_m;
        // Keep the board, so the feed stays where it is.
        thru.side_margin_m += 0.5 * (self.max_width_m() - self.feed_width_m);
        thru
    }

    pub fn max_width_m(&self) -> f64 {
        self.feed_width_m.max(self.section_width_m)
    }

    pub fn port_x_m(&self) -> [f64; 2] {
        let p1 = self.launch_x_m + self.port1_from_launch_m;
        [p1, p1 + self.port_separation_m()]
    }

    /// Where the section starts and ends along `x`.
    pub fn step_x_m(&self) -> (f64, f64) {
        let x0 = self.port_x_m()[0] + self.port1_to_step_m;
        (x0, x0 + self.section_length_m)
    }

    pub fn port_separation_m(&self) -> f64 {
        self.port1_to_step_m + self.section_length_m + self.step_to_port2_m
    }

    pub fn feed_length_between_ports_m(&self) -> f64 {
        self.port1_to_step_m + self.step_to_port2_m
    }

    pub fn feed_analytics(&self) -> Result<MicrostripAnalytics, String> {
        microstrip_hammerstad_jensen(
            self.feed_width_m,
            self.substrate_height_m,
            self.epsilon_r as f64,
            self.metal_thickness_m,
        )
    }

    pub fn section_analytics(&self) -> Result<MicrostripAnalytics, String> {
        microstrip_hammerstad_jensen(
            self.section_width_m,
            self.substrate_height_m,
            self.epsilon_r as f64,
            self.metal_thickness_m,
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("feed_width_m", self.feed_width_m),
            ("section_width_m", self.section_width_m),
            ("section_length_m", self.section_length_m),
            ("substrate_height_m", self.substrate_height_m),
            ("metal_thickness_m", self.metal_thickness_m),
            ("f_max_hz", self.f_max_hz),
            ("resolution_m", self.resolution_m),
        ];
        for (name, v) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be finite and positive (got {v})"));
            }
        }
        if !self.epsilon_r.is_finite() || self.epsilon_r < 1.0 {
            return Err("epsilon_r must be finite and >= 1.0".to_owned());
        }
        Ok(())
    }

    /// The stepped line in metres: a copper ground below `z = 0`, the substrate on `0..h`, and the
    /// feed -> section -> feed trace on top, centred across the board; the launch and both
    /// measurement planes on the feed.
    pub fn geometry(&self) -> Result<SteppedMicrostripGeometry, String> {
        self.validate()?;
        let (h, t) = (self.substrate_height_m, self.metal_thickness_m);
        let lx = self.port_x_m()[1] + self.board_past_port2_m;
        let ly = 2.0 * self.side_margin_m + self.max_width_m();
        let across = |w: f64| (0.5 * (ly - w), 0.5 * (ly + w));
        let feed_y = across(self.feed_width_m);
        let section_y = across(self.section_width_m);
        let (s0, s1) = self.step_x_m();
        let metal = conductor(self.conductor_sigma);
        let trace = |x: (f64, f64), y: (f64, f64)| Shape::cuboid([x.0, y.0, h], [x.1, y.1, h + t]);

        let mut scene = ContinuousScene::new();
        let ground = scene.add(metal.clone(), Shape::cuboid([0.0, 0.0, -t], [lx, ly, 0.0]));
        let sub = scene.add(substrate(self.epsilon_r), Shape::cuboid([0.0; 3], [lx, ly, h]));
        let feed_in = scene.add(metal.clone(), trace((0.0, s0), feed_y));
        let section = scene.add(metal.clone(), trace((s0, s1), section_y));
        let feed_out = scene.add(metal, trace((s1, lx), feed_y));
        scene
            .label(ground, "ground")
            .label(sub, "substrate")
            .label(feed_in, "feed_in")
            .label(section, "section")
            .label(feed_out, "feed_out");

        let x = self.launch_x_m;
        let launch = scene.add_source(
            Aabb::cuboid([x, feed_y.0, 0.0], [x, feed_y.1, h]),
            Axis3D::Z,
        );
        scene.label(launch, "port1_launch");
        let [x1, x2] = self.port_x_m();
        let ports = [(x1, feed_in, "port1"), (x2, feed_out, "port2")].map(|(x, signal, label)| {
            let id = scene.add_line_port(
                LinePort::new(Axis3D::X, x, signal, ground)
                    .margins(self.loop_margin_across_m, self.loop_margin_above_m),
            );
            scene.label(id, label);
            id
        });
        Ok(SteppedMicrostripGeometry {
            scene,
            launch,
            ports,
        })
    }

    /// `resolution_m` cells at the traces and both steps and graded cells elsewhere
    /// ([`line_mesher`]), PML on every face, and air padding only in `z`.
    pub fn mesher(&self) -> Mesher {
        let [px, py, pz] = self.pml_cells;
        let (h, t) = (self.substrate_height_m, self.metal_thickness_m);
        let ly = 2.0 * self.side_margin_m + self.max_width_m();
        let across = |w: f64| (0.5 * (ly - w), 0.5 * (ly + w));
        let traces = [across(self.feed_width_m), across(self.section_width_m)];
        let (s0, s1) = self.step_x_m();
        let features = LineFeatures {
            stack_z: (-t, h + t),
            traces_y: &traces,
            along_x: &[self.launch_x_m, s0, s1],
            reach_m: h,
        };
        line_mesher(self.f_max_hz, self.epsilon_r, self.resolution_m, &features)
            .pml_axis(Axis3D::X, px)
            .pml_axis(Axis3D::Y, py)
            .pml_axis(Axis3D::Z, pz)
            .padding_axis(Axis3D::Z, self.air_below_m, self.air_above_m)
    }

    /// The geometry, meshed.
    pub fn compile(
        &self,
    ) -> Result<(SteppedMicrostripGeometry, DiscreteScene, MeshReport), String> {
        let geom = self.geometry()?;
        let (discrete, report) = self.mesher().mesh(&geom.scene)?;
        Ok((geom, discrete, report))
    }
}

/// The stepped line declared in metres, with the ids of its launch and ports.
pub struct SteppedMicrostripGeometry {
    pub scene: ContinuousScene,
    pub launch: SourceId,
    pub ports: [LinePortId; 2],
}

/// Stepped-impedance 2-port microstrip filter scenario.
pub struct SteppedMicrostripScenario {
    pub spec: SteppedMicrostripSpec,
    pub feed_hj: MicrostripAnalytics,
    pub section_hj: MicrostripAnalytics,
    sources: Vec<SourceHandle>,
    pub port1: PortProbe,
    pub port2: PortProbe,
    pub f_max_hz: f64,
    pulse: Vec<f32>,
    dt: f64,
    grid_size: Vector3<usize>,
    sub_z_mid: usize,
}

impl SteppedMicrostripScenario {
    pub fn build(
        stream: GpuStream,
        spec: SteppedMicrostripSpec,
    ) -> Result<(Simulation, Self), String> {
        let (geom, discrete, report) = spec.compile()?;
        Self::bake(stream, spec, geom, discrete, report)
    }

    /// The thru reference for `dut`, meshed onto the DUT's own grid so the two runs share every
    /// cell, the time step and the port planes, and de-embed cleanly.
    pub fn build_thru(
        stream: GpuStream,
        dut: &SteppedMicrostripSpec,
    ) -> Result<(Simulation, Self), String> {
        let grid = dut.mesher().grid(&dut.geometry()?.scene)?;
        let thru = dut.thru_reference();
        let geom = thru.geometry()?;
        let (discrete, report) = thru.mesher().mesh_onto(&geom.scene, grid)?;
        Self::bake(stream, thru, geom, discrete, report)
    }

    fn bake(
        stream: GpuStream,
        spec: SteppedMicrostripSpec,
        geom: SteppedMicrostripGeometry,
        discrete: DiscreteScene,
        report: MeshReport,
    ) -> Result<(Simulation, Self), String> {
        let feed_hj = spec.feed_analytics()?;
        let section_hj = spec.section_analytics()?;
        let sim = discrete.bake_simulation(stream)?;
        let dt = sim.dt();
        let src = sim.source(geom.launch).ok_or("launch was not baked")?;
        let [port1, port2] = geom.ports.map(|id| sim.line_port(id).cloned());
        let port1 = port1.ok_or("port1 was not baked")?;
        let port2 = port2.ok_or("port2 was not baked")?;
        let sub_z_mid = report
            .grid
            .cell_at(Vector3::new(
                spec.port_x_m()[0],
                spec.side_margin_m,
                0.5 * spec.substrate_height_m,
            ))?
            .z;

        let f_max_hz = spec.f_max_hz;
        let n = gaussian_pulse_steps(dt, f_max_hz, 20.0, 5.0);
        let pulse = recommended_gaussian_pulse(dt, f_max_hz, n, 1.0, 20.0, 5.0);

        Ok((
            sim,
            Self {
                spec,
                feed_hj,
                section_hj,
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

    pub fn extract_network(
        &self,
        dt: f64,
        z_ref_ohms: Option<f64>,
        min_nfft: usize,
    ) -> TwoPortNetworkResult {
        let (v1, i1) = self.port1.extract_vi_from_history();
        let (v2, i2) = self.port2.extract_vi_from_history();
        extract_two_port_network(
            &v1,
            &i1,
            &v2,
            &i2,
            dt,
            self.spec.port_separation_m(),
            z_ref_ohms,
            1,
            min_nfft,
        )
    }
}

impl LiveRun for SteppedMicrostripScenario {
    fn pulse_duration_s(&self, dt: f64) -> Option<f64> {
        Some(self.pulse.len() as f64 * dt)
    }

    fn suggested_z_slice(&self) -> usize {
        self.sub_z_mid
    }

    fn recommended_steps(&self) -> usize {
        steps_for(SteppedMicrostripSpec::RUN_DURATION_S, self.dt)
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
// The family: its variant, what it measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// A feed, a wide section and a feed again, read against the cascaded lines' ABCD.
pub struct SteppedMicrostrip;

pub static STEPPED_IMPEDANCE: Variant<SteppedMicrostrip> = Variant {
    slug: "sparams/stepped_impedance",
    label: "Stepped-Impedance S11/S21",
    brief: "Stepped-impedance |S11|/|S21| vs analytical ABCD",
    spec: SteppedMicrostripSpec::default,
};

/// Probe samples needed before the S-parameters can be read.
const MIN_SAMPLES: usize = 300;
/// Largest distance between the points of the spectrum.
const SPECTRUM_BIN_HZ: f64 = 50e6;

/// The 2-port's S-parameters against the analytical cascade.
#[derive(Clone, Debug)]
pub struct SteppedMicrostripMeasured {
    /// Largest `| |S| FDTD - |S| ABCD |` over 1–7 GHz.
    pub max_s11_error: f64,
    pub max_s21_error: f64,
    /// Largest `|S11|` over 4.5–7 GHz (the quarter-wave section's peak).
    pub quarter_wave_peak: f64,
    /// Smallest `|S11|` over 9.5–12.5 GHz (the half-wave section's dip).
    pub half_wave_dip: f64,
    /// Smallest and largest `|S11|² + |S21|²` over 1–7 GHz.
    pub min_power: f64,
    pub max_power: f64,
    /// `[GHz, |S|]` over 0.5–14 GHz.
    pub s11: Vec<[f64; 2]>,
    pub s21: Vec<[f64; 2]>,
    pub s11_abcd: Vec<[f64; 2]>,
    pub s21_abcd: Vec<[f64; 2]>,
    pub samples: usize,
}

impl ScenarioFamily for SteppedMicrostrip {
    type Spec = SteppedMicrostripSpec;
    type Run = SteppedMicrostripScenario;
    type Measured = SteppedMicrostripMeasured;

    const NAMESPACE: &'static str = "sparams";
    const CATEGORY: &'static str = "4. 2-Port S-Parameters";
    const DESCRIPTION: &'static str = "50 Ω feed -> ~28 Ω wide section -> 50 Ω exit microstrip validating |S11(f)| and |S21(f)| against analytical 2-port ABCD.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<SteppedMicrostrip>; 1] = [&STEPPED_IMPEDANCE];
        &VARIANTS
    }

    fn title(_spec: &SteppedMicrostripSpec) -> String {
        "Stepped-Impedance 2-Port S-Params".to_owned()
    }

    /// The DC-coupled pulse's low-frequency tail lingers in the CPML well below -50 dB.
    fn stop_rule(_spec: &SteppedMicrostripSpec) -> StopRule {
        StopRule::EnergyDecay {
            decay_db: -40.0,
            max_time_s: 2.0e-9,
        }
    }

    fn compile_scene(spec: &SteppedMicrostripSpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.compile().map(|(g, d, r)| (g.scene, d, r)))
    }

    fn build(
        spec: &SteppedMicrostripSpec,
        stream: GpuStream,
    ) -> Result<(Simulation, SteppedMicrostripScenario), String> {
        SteppedMicrostripScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, run) = (cx.spec, cx.run);
        let size = run.grid_size;
        vec![
            InfoRow::new("Grid", format!("{}×{}×{}", size.x, size.y, size.z)),
            InfoRow::new(
                "Feed line",
                format!(
                    "W={:.2} mm, Z0 ≈ {:.1} Ω",
                    spec.feed_width_m * 1e3,
                    run.feed_hj.z0_ohms
                ),
            ),
            InfoRow::new(
                "Step section",
                format!(
                    "W={:.2} mm, L={:.2} mm, Z0 ≈ {:.1} Ω",
                    spec.section_width_m * 1e3,
                    spec.section_length_m * 1e3,
                    run.section_hj.z0_ohms
                ),
            ),
            InfoRow::new("Substrate", format!("eps_r = {:.2}", spec.epsilon_r)),
        ]
    }

    fn expectations(_spec: &SteppedMicrostripSpec) -> Vec<Expect<SteppedMicrostripMeasured>> {
        type M = SteppedMicrostripMeasured;
        vec![
            Expect::below("Max |S11| err vs ABCD (1-7 GHz)", |m: &M| m.max_s11_error, 0.07)
                .digits(4),
            Expect::below("Max |S21| err vs ABCD (1-7 GHz)", |m: &SteppedMicrostripMeasured| m.max_s21_error, 0.07).digits(4),
            Expect::above("Quarter-wave |S11| peak (4.5-7 GHz)", |m| m.quarter_wave_peak, 0.48),
            Expect::below("Half-wave |S11| dip (9.5-12.5 GHz)", |m| m.half_wave_dip, 0.15),
            Expect::above("Min power |S11|^2+|S21|^2", |m| m.min_power, 0.92),
            Expect::below("Max power |S11|^2+|S21|^2", |m| m.max_power, 1.09),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<SteppedMicrostripMeasured, Pending> {
        let (spec, run) = (cx.spec, cx.run);
        let (v1, _) = run.port1.extract_vi_from_history();
        let (v2, _) = run.port2.extract_vi_from_history();
        let n = v1.len().min(v2.len());
        if n < MIN_SAMPLES {
            return Err(Pending(format!(
                "Stepped-impedance ringdown ({n} / {MIN_SAMPLES} steps before S-params)..."
            )));
        }
        // The largest error is that of one of the points, so their distance is set in Hz and not by the timestep
        let min_nfft = (1.0 / (cx.dt * SPECTRUM_BIN_HZ)).ceil() as usize;
        let net = run.extract_network(cx.dt, Some(run.feed_hj.z0_ohms), min_nfft);
        let (s11_th, s21_th) = cascaded_line_sparams(
            &net.freqs_hz,
            run.feed_hj.z0_ohms,
            run.section_hj.z0_ohms,
            run.section_hj.eps_eff,
            spec.section_length_m,
            spec.feed_length_between_ports_m(),
            Some(run.feed_hj.eps_eff),
        );

        let mut m = SteppedMicrostripMeasured {
            max_s11_error: 0.0,
            max_s21_error: 0.0,
            quarter_wave_peak: 0.0,
            half_wave_dip: f64::INFINITY,
            min_power: f64::INFINITY,
            max_power: 0.0,
            s11: Vec::new(),
            s21: Vec::new(),
            s11_abcd: Vec::new(),
            s21_abcd: Vec::new(),
            samples: n,
        };
        for (k, &f) in net.freqs_hz.iter().enumerate() {
            let (s11, s21) = (net.s11[k].norm(), net.s21[k].norm());
            let (s11_t, s21_t) = (s11_th[k].norm(), s21_th[k].norm());
            if (0.5e9..=14.0e9).contains(&f) {
                let f_ghz = f * 1e-9;
                m.s11.push([f_ghz, s11]);
                m.s21.push([f_ghz, s21]);
                m.s11_abcd.push([f_ghz, s11_t]);
                m.s21_abcd.push([f_ghz, s21_t]);
            }
            if (1.0e9..=7.0e9).contains(&f) {
                m.max_s11_error = m.max_s11_error.max((s11 - s11_t).abs());
                m.max_s21_error = m.max_s21_error.max((s21 - s21_t).abs());
                let p = s11 * s11 + s21 * s21;
                m.min_power = m.min_power.min(p);
                m.max_power = m.max_power.max(p);
            }
            if (4.5e9..=7.0e9).contains(&f) {
                m.quarter_wave_peak = m.quarter_wave_peak.max(s11);
            }
            if (9.5e9..=12.5e9).contains(&f) {
                m.half_wave_dip = m.half_wave_dip.min(s11);
            }
        }
        Ok(m)
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&SteppedMicrostripMeasured>) -> Vec<PlotData> {
        let (run, dt) = (cx.run, cx.dt);
        let ps = |v: &[f64]| -> Vec<[f64; 2]> {
            v.iter()
                .enumerate()
                .map(|(t, &x)| [(t as f64) * dt * 1e12, x])
                .collect()
        };
        let mut plots = vec![PlotData {
            title: "Port 1 & Port 2 Time Waveforms".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![
                PlotSeries::solid("V1(t)", ps(&run.port1.extract_vi_from_history().0)),
                PlotSeries::solid("V2(t)", ps(&run.port2.extract_vi_from_history().0)),
            ],
        }];
        if let Some(m) = measured {
            plots.push(PlotData {
                title: "2-Port S-Parameters: FDTD vs Analytical ABCD".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "|S| Magnitude".to_owned(),
                series: vec![
                    PlotSeries::solid("|S11| FDTD", m.s11.clone()),
                    PlotSeries::dashed("|S11| ABCD", m.s11_abcd.clone()),
                    PlotSeries::solid("|S21| FDTD", m.s21.clone()),
                    PlotSeries::dashed("|S21| ABCD", m.s21_abcd.clone()),
                ],
            });
        }
        plots
    }

    fn summary(_cx: Cx<'_, Self>, m: &SteppedMicrostripMeasured) -> String {
        format!(
            "Stepped microstrip ({} steps, max |S11| err={:.3}, max |S21| err={:.3})",
            m.samples, m.max_s11_error, m.max_s21_error
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut SteppedMicrostripSpec, ui: &mut egui::Ui) {
        editor::render_stepped_spec_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    #![allow(unused_imports)]
    use gpu_common::primitives::Axis3D;

    use super::*;
    use crate::editors::*;

    pub(super) fn render_stepped_spec_editor(ui: &mut egui::Ui, spec: &mut SteppedMicrostripSpec) {
        egui::Grid::new("cfg:stepped")
            .num_columns(2)
            .show(ui, |ui| {
                let mm = |ui: &mut egui::Ui, label: &str, m: &mut f64, range| {
                    ui.label(label);
                    let mut v = *m * 1e3;
                    if ui
                        .add(egui::DragValue::new(&mut v).speed(0.05).range(range))
                        .changed()
                    {
                        *m = v * 1e-3;
                    }
                    ui.end_row();
                };
                mm(ui, "Feed width (mm)", &mut spec.feed_width_m, 0.2..=5.0);
                mm(
                    ui,
                    "Section width (mm)",
                    &mut spec.section_width_m,
                    0.2..=8.0,
                );
                mm(
                    ui,
                    "Section length (mm)",
                    &mut spec.section_length_m,
                    1.0..=20.0,
                );
                mm(
                    ui,
                    "Sub height (mm)",
                    &mut spec.substrate_height_m,
                    0.2..=4.0,
                );
                mm(ui, "Resolution (mm)", &mut spec.resolution_m, 0.05..=1.0);

                ui.label("Substrate eps_r");
                ui.add(
                    egui::DragValue::new(&mut spec.epsilon_r)
                        .speed(0.1)
                        .range(1.0..=30.0),
                );
                ui.end_row();
            });
    }
}
