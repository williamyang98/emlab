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
    Scenario, steps_for,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries, Report},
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

impl Scenario for SteppedMicrostripScenario {
    fn pulse_duration_s(&self, dt: f64) -> Option<f64> {
        Some(self.pulse.len() as f64 * dt)
    }

    fn title(&self) -> String {
        "Stepped-Impedance 2-Port S-Params".to_owned()
    }

    fn description(&self) -> &'static str {
        "50 Ω feed -> ~28 Ω wide section -> 50 Ω exit microstrip validating |S11(f)| and |S21(f)| against analytical 2-port ABCD."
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

    fn evaluate(&self, _current_step: usize, dt: f64) -> Report {
        let (v1, i1) = self.port1.extract_vi_from_history();
        let (v2, i2) = self.port2.extract_vi_from_history();
        let n = v1.len().min(v2.len());
        let size = self.grid_size;
        let info = vec![
            InfoRow::new("Grid", format!("{}×{}×{}", size.x, size.y, size.z)),
            InfoRow::new(
                "Feed line",
                format!(
                    "W={:.2} mm, Z0 ≈ {:.1} Ω",
                    self.spec.feed_width_m * 1e3,
                    self.feed_hj.z0_ohms
                ),
            ),
            InfoRow::new(
                "Step section",
                format!(
                    "W={:.2} mm, L={:.2} mm, Z0 ≈ {:.1} Ω",
                    self.spec.section_width_m * 1e3,
                    self.spec.section_length_m * 1e3,
                    self.section_hj.z0_ohms
                ),
            ),
            InfoRow::new("Substrate", format!("eps_r = {:.2}", self.spec.epsilon_r)),
        ];

        let v1_pts: Vec<[f64; 2]> = v1
            .iter()
            .enumerate()
            .map(|(t, &v)| [(t as f64) * dt * 1e12, v])
            .collect();
        let v2_pts: Vec<[f64; 2]> = v2
            .iter()
            .enumerate()
            .map(|(t, &v)| [(t as f64) * dt * 1e12, v])
            .collect();

        let mut plots = vec![PlotData {
            title: "Port 1 & Port 2 Time Waveforms".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![
                PlotSeries::solid("V1(t)", v1_pts),
                PlotSeries::solid("V2(t)", v2_pts),
            ],
        }];

        if n < 300 {
            return Report {
                summary: format!(
                    "Stepped-impedance ringdown ({n} / 300 steps before S-params)..."
                ),
                info,
                metrics: vec![
                    MetricCheck::pending("Max |S11| error vs ABCD (1-7 GHz)", "< 0.06"),
                    MetricCheck::pending("Max |S21| error vs ABCD (1-7 GHz)", "< 0.06"),
                    MetricCheck::pending("Quarter-wave |S11| peak (4.5-7 GHz)", "> 0.48"),
                    MetricCheck::pending("Half-wave |S11| dip (9.5-12.5 GHz)", "< 0.15"),
                    MetricCheck::pending("Power |S11|^2+|S21|^2", "0.92..1.09"),
                ],
                plots,
            };
        }

        let net = extract_two_port_network(
            &v1,
            &i1,
            &v2,
            &i2,
            dt,
            self.spec.port_separation_m(),
            Some(self.feed_hj.z0_ohms),
            1,
            4096,
        );
        let (s11_th, s21_th) = cascaded_line_sparams(
            &net.freqs_hz,
            self.feed_hj.z0_ohms,
            self.section_hj.z0_ohms,
            self.section_hj.eps_eff,
            self.spec.section_length_m,
            self.spec.feed_length_between_ports_m(),
            Some(self.feed_hj.eps_eff),
        );

        let mut s11_sim_pts = Vec::new();
        let mut s21_sim_pts = Vec::new();
        let mut s11_th_pts = Vec::new();
        let mut s21_th_pts = Vec::new();

        let mut max_s11_err = 0.0f64;
        let mut max_s21_err = 0.0f64;
        let mut qtr_peak = 0.0f64;
        let mut half_dip = f64::INFINITY;
        let mut min_pow = f64::INFINITY;
        let mut max_pow = 0.0f64;

        for k in 0..net.freqs_hz.len() {
            let f = net.freqs_hz[k];
            let s11_m = net.s11[k].norm();
            let s21_m = net.s21[k].norm();
            let s11_t = s11_th[k].norm();
            let s21_t = s21_th[k].norm();

            if (0.5e9..=14.0e9).contains(&f) {
                let f_ghz = f * 1e-9;
                s11_sim_pts.push([f_ghz, s11_m]);
                s21_sim_pts.push([f_ghz, s21_m]);
                s11_th_pts.push([f_ghz, s11_t]);
                s21_th_pts.push([f_ghz, s21_t]);
            }
            if (1.0e9..=7.0e9).contains(&f) {
                max_s11_err = max_s11_err.max((s11_m - s11_t).abs());
                max_s21_err = max_s21_err.max((s21_m - s21_t).abs());
                let p = s11_m * s11_m + s21_m * s21_m;
                min_pow = min_pow.min(p);
                max_pow = max_pow.max(p);
            }
            if (4.5e9..=7.0e9).contains(&f) {
                qtr_peak = qtr_peak.max(s11_m);
            }
            if (9.5e9..=12.5e9).contains(&f) {
                half_dip = half_dip.min(s11_m);
            }
        }

        plots.push(PlotData {
            title: "2-Port S-Parameters: FDTD vs Analytical ABCD".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "|S| Magnitude".to_owned(),
            series: vec![
                PlotSeries::solid("|S11| FDTD", s11_sim_pts),
                PlotSeries::dashed("|S11| ABCD", s11_th_pts),
                PlotSeries::solid("|S21| FDTD", s21_sim_pts),
                PlotSeries::dashed("|S21| ABCD", s21_th_pts),
            ],
        });

        let metrics = vec![
            MetricCheck::evaluated(
                "Max |S11| err vs ABCD (1-7 GHz)",
                format!("{max_s11_err:.4}"),
                "< 0.070",
                format!("{:.1}% FS", max_s11_err * 100.0),
                max_s11_err < 0.07,
            ),
            MetricCheck::evaluated(
                "Max |S21| err vs ABCD (1-7 GHz)",
                format!("{max_s21_err:.4}"),
                "< 0.070",
                format!("{:.1}% FS", max_s21_err * 100.0),
                max_s21_err < 0.07,
            ),
            MetricCheck::evaluated(
                "Quarter-wave |S11| peak",
                format!("{qtr_peak:.3}"),
                "> 0.480",
                "4.5-7.0 GHz",
                qtr_peak > 0.48,
            ),
            MetricCheck::evaluated(
                "Half-wave |S11| dip",
                format!("{half_dip:.3}"),
                "< 0.150",
                "9.5-12.5 GHz",
                half_dip < 0.15,
            ),
            MetricCheck::evaluated(
                "Power |S11|^2+|S21|^2",
                format!("{min_pow:.3}..{max_pow:.3}"),
                "0.92..1.09",
                "passivity",
                min_pow > 0.92 && max_pow < 1.09,
            ),
        ];

        Report {
            summary: format!(
                "Stepped microstrip ({n} steps, max |S11| err={max_s11_err:.3}, max |S21| err={max_s21_err:.3})"
            ),
            info,
            metrics,
            plots,
        }
    }
}
