//! Stepped-impedance 2-port microstrip S-parameter validation scenario comparing FDTD
//! `|S11(f)|` and `|S21(f)|` directly against the analytical lossless 2-port ABCD formula.

use std::ops::Range;

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::{PmlConfig, PmlFaceThickness},
    grid::{COPPER_SIGMA, FR4_EPSILON_R},
    probes::{MicrostripPortSpec, PortProbe, ProbeHandle},
    runner::{SourceHandle, SourceSpec},
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::uniform_scene::{UniformScene, conductor, substrate};
use crate::{
    Scenario,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries, ScenarioReport},
    rf_math::{
        MicrostripAnalytics, TwoPortNetworkResult, cascaded_line_sparams,
        extract_two_port_network, microstrip_hammerstad_jensen, recommended_gaussian_pulse,
    },
};

/// Specification for a 2-port stepped-impedance microstrip (`feed Z1 -> section Z2 -> feed Z1`).
#[derive(Clone, Debug, PartialEq)]
pub struct SteppedMicrostripSpec {
    pub feed_width_cells: usize,
    pub section_width_cells: usize,
    pub section_length_cells: usize,
    pub substrate_height_cells: usize,
    pub cell_size_m: f32,
    pub metal_thickness_cells: usize,
    pub epsilon_r: f32,
    pub conductor_sigma: f32,
    pub pml_x_cells: usize,
    pub pml_y_cells: usize,
    pub pml_z_cells: usize,
    pub bottom_air_cells: usize,
    pub top_air_cells: usize,
    pub side_margin_cells: usize,
    pub source_margin_x: usize,
    pub port1_from_source_cells: usize,
    pub port1_to_step_cells: usize,
    pub step_to_port2_cells: usize,
    pub port2_to_pml_cells: usize,
    pub loop_margin_y: usize,
    pub loop_margin_z: usize,
}

impl Default for SteppedMicrostripSpec {
    fn default() -> Self {
        Self {
            feed_width_cells: 7,
            section_width_cells: 18,
            section_length_cells: 32,
            substrate_height_cells: 4,
            cell_size_m: 0.2e-3,
            metal_thickness_cells: 1,
            epsilon_r: FR4_EPSILON_R,
            conductor_sigma: COPPER_SIGMA,
            pml_x_cells: 10,
            pml_y_cells: 10,
            pml_z_cells: 8,
            bottom_air_cells: 2,
            top_air_cells: 12,
            side_margin_cells: 10,
            source_margin_x: 4,
            port1_from_source_cells: 16,
            port1_to_step_cells: 10,
            step_to_port2_cells: 10,
            port2_to_pml_cells: 10,
            loop_margin_y: 2,
            loop_margin_z: 2,
        }
    }
}

impl SteppedMicrostripSpec {
    /// Returns the matching uniform thru-line spec (same grid, ports, and feed width).
    pub fn thru_reference(&self) -> Self {
        let mut thru = self.clone();
        thru.section_width_cells = self.feed_width_cells;
        thru
    }

    pub fn max_width_cells(&self) -> usize {
        self.feed_width_cells.max(self.section_width_cells)
    }

    pub fn grid_size(&self) -> Vector3<usize> {
        let nx = self.pml_x_cells
            + self.source_margin_x
            + self.port1_from_source_cells
            + self.port1_to_step_cells
            + self.section_length_cells
            + self.step_to_port2_cells
            + self.port2_to_pml_cells
            + self.pml_x_cells;
        let ny = 2 * self.pml_y_cells + 2 * self.side_margin_cells + self.max_width_cells();
        let nz = self.pml_z_cells
            + self.bottom_air_cells
            + self.metal_thickness_cells
            + self.substrate_height_cells
            + self.metal_thickness_cells
            + self.top_air_cells
            + self.pml_z_cells;
        Vector3::new(nx, ny, nz)
    }

    pub fn ground_z_range(&self) -> Range<usize> {
        let z0 = self.pml_z_cells + self.bottom_air_cells;
        z0..(z0 + self.metal_thickness_cells)
    }

    pub fn substrate_z_range(&self) -> Range<usize> {
        let z0 = self.ground_z_range().end;
        z0..(z0 + self.substrate_height_cells)
    }

    pub fn trace_z_range(&self) -> Range<usize> {
        let z0 = self.substrate_z_range().end;
        z0..(z0 + self.metal_thickness_cells)
    }

    pub fn feed_y_range(&self) -> Range<usize> {
        let ny = self.grid_size().y;
        let y0 = (ny - self.feed_width_cells) / 2;
        y0..(y0 + self.feed_width_cells)
    }

    pub fn section_y_range(&self) -> Range<usize> {
        let ny = self.grid_size().y;
        let y0 = (ny - self.section_width_cells) / 2;
        y0..(y0 + self.section_width_cells)
    }

    pub fn source_x(&self) -> usize {
        self.pml_x_cells + self.source_margin_x
    }

    pub fn port1_x(&self) -> usize {
        self.source_x() + self.port1_from_source_cells
    }

    pub fn step_x_range(&self) -> Range<usize> {
        let x0 = self.port1_x() + self.port1_to_step_cells;
        x0..(x0 + self.section_length_cells)
    }

    pub fn port2_x(&self) -> usize {
        self.step_x_range().end + self.step_to_port2_cells
    }

    pub fn port_separation_m(&self) -> f64 {
        ((self.port2_x() - self.port1_x()) as f64) * (self.cell_size_m as f64)
    }

    pub fn section_length_m(&self) -> f64 {
        (self.section_length_cells as f64) * (self.cell_size_m as f64)
    }

    pub fn feed_length_between_ports_m(&self) -> f64 {
        ((self.port1_to_step_cells + self.step_to_port2_cells) as f64) * (self.cell_size_m as f64)
    }

    pub fn feed_analytics(&self) -> Result<MicrostripAnalytics, String> {
        microstrip_hammerstad_jensen(
            (self.feed_width_cells as f64) * (self.cell_size_m as f64),
            (self.substrate_height_cells as f64) * (self.cell_size_m as f64),
            self.epsilon_r as f64,
            (self.metal_thickness_cells as f64) * (self.cell_size_m as f64),
        )
    }

    pub fn section_analytics(&self) -> Result<MicrostripAnalytics, String> {
        microstrip_hammerstad_jensen(
            (self.section_width_cells as f64) * (self.cell_size_m as f64),
            (self.substrate_height_cells as f64) * (self.cell_size_m as f64),
            self.epsilon_r as f64,
            (self.metal_thickness_cells as f64) * (self.cell_size_m as f64),
        )
    }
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
}

impl SteppedMicrostripSpec {
    /// The stepped line as a [`UniformScene`]: a volumetric ground, a full-width substrate and a
    /// volumetric feed -> mismatched section -> feed trace.
    pub fn scene(&self) -> Result<UniformScene, String> {
        let n = self.grid_size();
        let mut pml = PmlConfig::uniform(self.pml_x_cells);
        pml.thickness.x = PmlFaceThickness::uniform(self.pml_x_cells);
        pml.thickness.y = PmlFaceThickness::uniform(self.pml_y_cells);
        pml.thickness.z = PmlFaceThickness::uniform(self.pml_z_cells);
        let mut u = UniformScene::cubic(n, self.cell_size_m, pml)?;
        let metal = conductor(self.conductor_sigma);
        let tr_z = self.trace_z_range();
        let feed_y = self.feed_y_range();
        let step_x = self.step_x_range();

        let parts = [
            (
                "ground",
                metal.clone(),
                u.cells(0..n.x, 0..n.y, self.ground_z_range()),
            ),
            (
                "substrate",
                substrate(self.epsilon_r),
                u.cells(0..n.x, 0..n.y, self.substrate_z_range()),
            ),
            (
                "feed_in",
                metal.clone(),
                u.cells(0..step_x.start, feed_y.clone(), tr_z.clone()),
            ),
            (
                "section",
                metal.clone(),
                u.cells(step_x.clone(), self.section_y_range(), tr_z.clone()),
            ),
            ("feed_out", metal, u.cells(step_x.end..n.x, feed_y, tr_z)),
        ];
        for (label, material, shape) in parts {
            let id = u.scene.add(material, shape);
            u.scene.label(id, label);
        }
        Ok(u)
    }
}

impl SteppedMicrostripScenario {
    pub fn build(
        stream: GpuStream,
        spec: SteppedMicrostripSpec,
    ) -> Result<(Simulation, Self), String> {
        let feed_hj = spec.feed_analytics()?;
        let section_hj = spec.section_analytics()?;
        let sub_z = spec.substrate_z_range();
        let tr_z = spec.trace_z_range();
        let feed_y = spec.feed_y_range();

        let (setup, _) = spec.scene()?.mesh()?;
        let mut sim = setup.bake_simulation(stream)?;
        let dt = sim.dt();
        let src = sim.add_source(SourceSpec::new(
            "port1_launch",
            Vector3::new(
                spec.source_x() as u32,
                feed_y.start as u32,
                sub_z.start as u32,
            ),
            Vector3::new(
                1,
                (spec.feed_width_cells + 1) as u32,
                spec.substrate_height_cells as u32,
            ),
            Axis3D::Z,
            1.0,
        ))?;

        let mut p1_spec = MicrostripPortSpec::new(
            "port1",
            spec.port1_x(),
            feed_y.clone(),
            sub_z.clone(),
            tr_z.end,
        );
        p1_spec.loop_margin_y = spec.loop_margin_y;
        p1_spec.loop_margin_z = spec.loop_margin_z;
        let port1 = sim.add_probe(p1_spec)?;

        let mut p2_spec =
            MicrostripPortSpec::new("port2", spec.port2_x(), feed_y, sub_z, tr_z.end);
        p2_spec.loop_margin_y = spec.loop_margin_y;
        p2_spec.loop_margin_z = spec.loop_margin_z;
        let port2 = sim.add_probe(p2_spec)?;

        let f_max_hz = 15.0e9;
        let pulse = recommended_gaussian_pulse(dt, f_max_hz, 2000, 1.0, 20.0, 5.0);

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
    fn title(&self) -> String {
        "Stepped-Impedance 2-Port S-Params".to_owned()
    }

    fn description(&self) -> &'static str {
        "50 Ω feed -> ~28 Ω wide section -> 50 Ω exit microstrip validating |S11(f)| and |S21(f)| against analytical 2-port ABCD."
    }

    fn suggested_z_slice(&self) -> usize {
        let sub = self.spec.substrate_z_range();
        (sub.start + sub.end) / 2
    }

    fn recommended_steps(&self) -> usize {
        2000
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

    fn evaluate(&self, _current_step: usize, dt: f64) -> ScenarioReport {
        let (v1, i1) = self.port1.extract_vi_from_history();
        let (v2, i2) = self.port2.extract_vi_from_history();
        let n = v1.len().min(v2.len());
        let size = self.spec.grid_size();
        let info = vec![
            InfoRow::new("Grid", format!("{}×{}×{}", size.x, size.y, size.z)),
            InfoRow::new(
                "Feed line",
                format!(
                    "W={} cells, Z0 ≈ {:.1} Ω",
                    self.spec.feed_width_cells, self.feed_hj.z0_ohms
                ),
            ),
            InfoRow::new(
                "Step section",
                format!(
                    "W={} cells, L={:.2} mm, Z0 ≈ {:.1} Ω",
                    self.spec.section_width_cells,
                    self.spec.section_length_m() * 1e3,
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
            return ScenarioReport {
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
            self.spec.section_length_m(),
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

        ScenarioReport {
            summary: format!(
                "Stepped microstrip ({n} steps, max |S11| err={max_s11_err:.3}, max |S21| err={max_s21_err:.3})"
            ),
            info,
            metrics,
            plots,
        }
    }
}
