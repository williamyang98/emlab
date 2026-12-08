//! Uniform microstrip transmission-line characteristic impedance, effective permittivity, and
//! matched 2-port S-parameter validation scenarios (supporting both volumetric copper and
//! zero-thickness 2D PEC sheets).

use std::ops::Range;

use cgmath::Vector3;
use ec_fdtd_3d::{
    grid::{COPPER_SIGMA, FR4_EPSILON_R},
    probes::{MicrostripPortSpec, PortProbe, ProbeHandle},
    runner::SourceHandle,
    simulation::Simulation,
};
use ec_fdtd_geom::{CompileConfig, CompiledScene, RasteriseConfig, RasterisedScene, pml_config};
use em_geom::{
    Coord, Excitation, ExcitationHandle, Extent, FaceSpec, GeometryScene, GradedGrid3D, Locus,
    Material, OpHandle, Primitive, Round, Side, Snap,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::{
    Scenario,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries, ScenarioReport},
    rf_math::{
        C0_SI, MicrostripAnalytics, TwoPortNetworkResult, bipolar_gaussian_pulse,
        extract_two_port_network, median, microstrip_hammerstad_jensen, microstrip_wheeler,
        recommended_gaussian_pulse,
    },
};

/// Geometric and material specification for a uniform microstrip transmission line.
#[derive(Clone, Debug, PartialEq)]
pub struct MicrostripSpec {
    pub label: String,
    pub trace_width_cells: usize,
    pub substrate_height_cells: usize,
    pub cell_size_m: f32,
    /// When `true`, uses zero-thickness 2D [`PecSheet`]s (`t = 0`) for ground & trace.
    /// When `false`, fills volumetric `metal_thickness_cells` copper cells.
    pub use_pec_sheets: bool,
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
    pub port_separation_cells: usize,
    pub port2_to_pml_cells: usize,
    pub loop_margin_y: usize,
    pub loop_margin_z: usize,
}

impl Default for MicrostripSpec {
    fn default() -> Self {
        Self::fr4_standard_50ohm()
    }
}

impl MicrostripSpec {
    pub fn volumetric(
        label: impl Into<String>,
        trace_width_cells: usize,
        substrate_height_cells: usize,
        cell_size_m: f32,
        epsilon_r: f32,
    ) -> Self {
        Self {
            label: label.into(),
            trace_width_cells,
            substrate_height_cells,
            cell_size_m,
            use_pec_sheets: false,
            metal_thickness_cells: 1,
            epsilon_r,
            conductor_sigma: COPPER_SIGMA,
            pml_x_cells: 10,
            pml_y_cells: 10,
            pml_z_cells: 8,
            bottom_air_cells: 2,
            top_air_cells: 12,
            side_margin_cells: 10,
            source_margin_x: 4,
            port1_from_source_cells: 16,
            port_separation_cells: 20,
            port2_to_pml_cells: 10,
            loop_margin_y: 2,
            loop_margin_z: 2,
        }
    }

    pub fn pec_sheet(
        label: impl Into<String>,
        trace_width_cells: usize,
        substrate_height_cells: usize,
        cell_size_m: f32,
        epsilon_r: f32,
    ) -> Self {
        let mut s = Self::volumetric(
            label,
            trace_width_cells,
            substrate_height_cells,
            cell_size_m,
            epsilon_r,
        );
        s.use_pec_sheets = true;
        s.metal_thickness_cells = 0;
        s.port2_to_pml_cells = 12;
        s
    }

    pub fn fr4_low_z_33ohm() -> Self {
        Self::volumetric("FR-4 Low-Z (~33 Ω)", 14, 4, 0.2e-3, FR4_EPSILON_R)
    }

    pub fn fr4_standard_50ohm() -> Self {
        Self::volumetric("FR-4 Standard (~50 Ω)", 7, 4, 0.2e-3, FR4_EPSILON_R)
    }

    pub fn fr4_high_z_80ohm() -> Self {
        Self::volumetric("FR-4 High-Z (~80 Ω)", 4, 6, 0.15e-3, FR4_EPSILON_R)
    }

    pub fn rogers_50ohm_fine_scale() -> Self {
        Self::volumetric("Rogers 50 Ω (0.1 mm)", 10, 5, 0.1e-3, 3.48)
    }

    pub fn air_microstrip_coarse_scale() -> Self {
        Self::volumetric("Air Microstrip (0.5 mm)", 8, 4, 0.5e-3, 1.0)
    }

    pub fn pec_sheet_50ohm_fr4() -> Self {
        Self::pec_sheet("2D PEC Sheet 50 Ω FR-4", 8, 4, 0.2e-3, FR4_EPSILON_R)
    }

    pub fn pec_sheet_high_z_85ohm_fr4() -> Self {
        Self::pec_sheet("2D PEC Sheet 85 Ω FR-4", 4, 6, 0.15e-3, FR4_EPSILON_R)
    }

    pub fn width_m(&self) -> f64 {
        (self.trace_width_cells as f64) * (self.cell_size_m as f64)
    }

    pub fn height_m(&self) -> f64 {
        (self.substrate_height_cells as f64) * (self.cell_size_m as f64)
    }

    pub fn thickness_m(&self) -> f64 {
        if self.use_pec_sheets {
            0.0
        } else {
            (self.metal_thickness_cells as f64) * (self.cell_size_m as f64)
        }
    }

    pub fn port_separation_m(&self) -> f64 {
        (self.port_separation_cells as f64) * (self.cell_size_m as f64)
    }

    pub fn grid_size(&self) -> Vector3<usize> {
        let nx = self.pml_x_cells
            + self.source_margin_x
            + self.port1_from_source_cells
            + self.port_separation_cells
            + self.port2_to_pml_cells
            + self.pml_x_cells;
        let ny = 2 * self.pml_y_cells + 2 * self.side_margin_cells + self.trace_width_cells;
        let metal_layers = if self.use_pec_sheets {
            0
        } else {
            2 * self.metal_thickness_cells
        };
        let nz = self.pml_z_cells
            + self.bottom_air_cells
            + metal_layers
            + self.substrate_height_cells
            + self.top_air_cells
            + self.pml_z_cells;
        Vector3::new(nx, ny, nz)
    }

    pub fn ground_z_range(&self) -> Range<usize> {
        let z0 = self.pml_z_cells + self.bottom_air_cells;
        let t = if self.use_pec_sheets {
            0
        } else {
            self.metal_thickness_cells
        };
        z0..(z0 + t)
    }

    pub fn substrate_z_range(&self) -> Range<usize> {
        let z0 = self.ground_z_range().end;
        z0..(z0 + self.substrate_height_cells)
    }

    pub fn trace_z_range(&self) -> Range<usize> {
        let z0 = self.substrate_z_range().end;
        let t = if self.use_pec_sheets {
            0
        } else {
            self.metal_thickness_cells
        };
        z0..(z0 + t)
    }

    pub fn trace_y_range(&self) -> Range<usize> {
        let ny = self.grid_size().y;
        let y0 = (ny - self.trace_width_cells) / 2;
        y0..(y0 + self.trace_width_cells)
    }

    pub fn source_x(&self) -> usize {
        self.pml_x_cells + self.source_margin_x
    }

    pub fn port1_x(&self) -> usize {
        self.source_x() + self.port1_from_source_cells
    }

    pub fn port2_x(&self) -> usize {
        self.port1_x() + self.port_separation_cells
    }

    pub fn quasi_static_fmax_hz(&self) -> f64 {
        let cells_per_wl = if self.use_pec_sheets { 10.0 } else { 20.0 };
        C0_SI / (cells_per_wl * (self.epsilon_r as f64).sqrt() * (self.cell_size_m as f64))
    }

    pub fn hammerstad_jensen(&self) -> Result<MicrostripAnalytics, String> {
        microstrip_hammerstad_jensen(
            self.width_m(),
            self.height_m(),
            self.epsilon_r as f64,
            self.thickness_m(),
        )
    }

    pub fn wheeler(&self) -> Result<MicrostripAnalytics, String> {
        microstrip_wheeler(
            self.width_m(),
            self.height_m(),
            self.epsilon_r as f64,
            self.thickness_m(),
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.trace_width_cells == 0 || self.substrate_height_cells == 0 {
            return Err("trace_width_cells and substrate_height_cells must be >= 1".to_owned());
        }
        if !self.cell_size_m.is_finite() || self.cell_size_m <= 0.0 {
            return Err("cell_size_m must be finite and positive".to_owned());
        }
        if !self.epsilon_r.is_finite() || self.epsilon_r < 1.0 {
            return Err("epsilon_r must be finite and >= 1.0".to_owned());
        }
        if !self.use_pec_sheets && self.metal_thickness_cells == 0 {
            return Err("volumetric copper requires metal_thickness_cells >= 1".to_owned());
        }
        Ok(())
    }
}

/// A [`MicrostripSpec`] described as CSG geometry on its uniform grid.
///
/// Physical coordinates are `index * cell_size_m` from a grid origin at `0`, so every op face
/// lands exactly on the grid line the hand-indexed ranges ([`MicrostripSpec::substrate_z_range`]
/// etc.) refer to.
pub struct MicrostripGeometry {
    pub scene: GeometryScene,
    pub grid: GradedGrid3D,
    pub pml_cells: FaceSpec<usize>,
    pub ground: OpHandle,
    pub substrate: OpHandle,
    pub trace: OpHandle,
    /// The `Z`-directed launch source across the substrate under the trace.
    pub launch: ExcitationHandle,
    /// Reference-plane `x` coordinates of ports 1 and 2, in metres.
    pub port_x_m: [f64; 2],
}

impl MicrostripSpec {
    /// The microstrip as a [`GeometryScene`]: ground, substrate and trace spanning the whole grid
    /// in `x` (PML included), plus the launch excitation.
    pub fn geometry(&self) -> Result<MicrostripGeometry, String> {
        self.validate()?;
        let size = self.grid_size();
        let dx = self.cell_size_m as f64;
        let at = |i: usize| i as f64 * dx;
        let (x_end, y_end) = (at(size.x), at(size.y));
        let (gnd_z, sub_z, tr_z, tr_y) = (
            self.ground_z_range(),
            self.substrate_z_range(),
            self.trace_z_range(),
            self.trace_y_range(),
        );
        let err = |e: em_geom::GeomError| e.to_string();

        let mut scene = GeometryScene::new();
        let substrate_mat = scene
            .add_material(Material::dielectric(
                "Substrate",
                self.epsilon_r,
                0.0,
                1.0,
                [0.16, 0.45, 0.24, 0.45],
            ))
            .map_err(err)?;
        let (ground, trace) = if self.use_pec_sheets {
            let pec = scene.add_material(Material::pec()).map_err(err)?;
            let ground = scene.add_labeled(
                "ground",
                Primitive::sheet_xy(at(sub_z.start), (0.0, x_end), (0.0, y_end)),
                pec,
                None,
            );
            let trace = scene.add_labeled(
                "trace",
                Primitive::sheet_xy(at(sub_z.end), (0.0, x_end), (at(tr_y.start), at(tr_y.end))),
                pec,
                None,
            );
            (ground, trace)
        } else {
            let copper = scene
                .add_material(Material::dielectric(
                    "Copper",
                    1.0,
                    self.conductor_sigma,
                    1.0,
                    [0.85, 0.55, 0.2, 1.0],
                ))
                .map_err(err)?;
            let ground = scene.add_labeled(
                "ground",
                Primitive::cuboid([0.0, 0.0, at(gnd_z.start)], [x_end, y_end, at(gnd_z.end)]),
                copper,
                None,
            );
            let trace = scene.add_labeled(
                "trace",
                Primitive::cuboid(
                    [0.0, at(tr_y.start), at(tr_z.start)],
                    [x_end, at(tr_y.end), at(tr_z.end)],
                ),
                copper,
                None,
            );
            (ground, trace)
        };
        let substrate = scene.add_labeled(
            "substrate",
            Primitive::cuboid([0.0, 0.0, at(sub_z.start)], [x_end, y_end, at(sub_z.end)]),
            substrate_mat,
            None,
        );
        let launch = scene.add_feature(Excitation::new(
            "port1_launch",
            Locus::new(
                Extent::At(Coord::Abs(at(self.source_x()))),
                Extent::Op(trace),
                Extent::Between(
                    Coord::face(substrate, Side::Neg),
                    Coord::face(substrate, Side::Pos),
                ),
            ),
            Axis3D::Z,
        ));

        let pml = Vector3::new(self.pml_x_cells, self.pml_y_cells, self.pml_z_cells);
        let pml_cells = FaceSpec::new(pml, pml);
        let grid = GradedGrid3D::uniform(
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(dx, dx, dx),
            size,
            pml_cells,
        )
        .map_err(err)?;
        Ok(MicrostripGeometry {
            scene,
            grid,
            pml_cells,
            ground,
            substrate,
            trace,
            launch,
            port_x_m: [at(self.port1_x()), at(self.port2_x())],
        })
    }

    /// Rasterises and compiles [`geometry`](Self::geometry) into an `ec_fdtd_3d` setup.
    pub fn compile(&self) -> Result<(MicrostripGeometry, CompiledScene), String> {
        let geom = self.geometry()?;
        let raster = RasterisedScene::rasterise_onto(
            &geom.scene,
            geom.grid.clone(),
            pml_config(geom.pml_cells),
            &RasteriseConfig::default(),
        )
        .map_err(|e| e.to_string())?;
        let compiled = CompiledScene::from_raster(&geom.scene, raster, &CompileConfig::default())
            .map_err(|e| e.to_string())?;
        Ok((geom, compiled))
    }

    /// The two `(V, I)` port probes, located from the geometry: the reference planes at
    /// `port_x_m`, the trace's `y` cells, the substrate's `z` cells, and the trace's top.
    pub fn port_specs(
        &self,
        geom: &MicrostripGeometry,
    ) -> Result<(MicrostripPortSpec, MicrostripPortSpec), String> {
        let map = geom.grid.map();
        let err = |e: em_geom::GeomError| e.to_string();
        let trace = map.op_box(&geom.scene, geom.trace, Snap::Exact).map_err(err)?;
        let sub = map
            .op_box(&geom.scene, geom.substrate, Snap::Exact)
            .map_err(err)?;
        let port = |label: &str, x_m: f64| -> Result<MicrostripPortSpec, String> {
            let x = map.node(Axis3D::X, x_m, Round::Exact).map_err(err)?;
            let mut p = MicrostripPortSpec::new(
                label,
                x,
                trace.cell_range(Axis3D::Y),
                sub.cell_range(Axis3D::Z),
                trace.hi.z,
            );
            p.loop_margin_y = self.loop_margin_y;
            p.loop_margin_z = self.loop_margin_z;
            Ok(p)
        };
        Ok((port("port1", geom.port_x_m[0])?, port("port2", geom.port_x_m[1])?))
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
}

impl MicrostripZ0Scenario {
    pub fn build(stream: GpuStream, spec: MicrostripSpec) -> Result<(Simulation, Self), String> {
        spec.validate()?;
        let expected = spec.hammerstad_jensen()?;
        let (geom, compiled) = spec.compile()?;
        let mut sim = compiled.setup.bake_simulation(stream)?;
        let dt = sim.dt();
        let attached = compiled.attach(&mut sim).map_err(|e| e.to_string())?;
        let src = attached
            .excitation(geom.launch)
            .ok_or("launch excitation was not attached")?
            .source;

        let f_max_hz = spec.quasi_static_fmax_hz();
        let (p1_spec, p2_spec) = spec.port_specs(&geom)?;
        let port1 = sim.add_probe(p1_spec)?;
        let port2 = sim.add_probe(p2_spec)?;

        let pulse = if spec.use_pec_sheets {
            bipolar_gaussian_pulse(dt, f_max_hz, 260)
        } else {
            recommended_gaussian_pulse(dt, f_max_hz, 900, 1.0, 20.0, 5.0)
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
            self.spec.port_separation_m(),
            Some(self.expected.z0_ohms),
            1,
            min_nfft,
        )
    }
}

impl Scenario for MicrostripZ0Scenario {
    fn title(&self) -> String {
        format!("Microstrip Z0: {}", self.spec.label)
    }

    fn description(&self) -> &'static str {
        "Uniform microstrip line comparing extracted Z0(f), eps_eff(f), S11(f), and S21(f) against Hammerstad & Jensen (1980)."
    }

    fn suggested_z_slice(&self) -> usize {
        let sub = self.spec.substrate_z_range();
        (sub.start + sub.end) / 2
    }

    fn recommended_steps(&self) -> usize {
        if self.spec.use_pec_sheets { 1200 } else { 900 }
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
                "Conductor",
                if self.spec.use_pec_sheets {
                    "Zero-thickness 2D PEC sheet (t = 0)".to_owned()
                } else {
                    format!(
                        "Volumetric copper (t = {:.2} mm)",
                        self.spec.thickness_m() * 1e3
                    )
                },
            ),
            InfoRow::new(
                "Geometry",
                format!(
                    "W={:.2} mm, h={:.2} mm, W/h={:.2}",
                    self.spec.width_m() * 1e3,
                    self.spec.height_m() * 1e3,
                    self.expected.width_over_height
                ),
            ),
            InfoRow::new("Substrate", format!("eps_r = {:.2}", self.spec.epsilon_r)),
            InfoRow::new(
                "HJ Expected",
                format!(
                    "Z0 = {:.2} Ω, eps_eff = {:.3}",
                    self.expected.z0_ohms, self.expected.eps_eff
                ),
            ),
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
            title: "Port Voltages V1(t), V2(t)".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "Voltage (V)".to_owned(),
            series: vec![
                PlotSeries::solid("V1(t) [Port 1]", v1_pts),
                PlotSeries::solid("V2(t) [Port 2]", v2_pts),
            ],
        }];

        let min_steps_for_fft = 200;
        if n < min_steps_for_fft {
            return ScenarioReport {
                summary: format!(
                    "Propagating pulse ({n} / {min_steps_for_fft} steps before FFT)..."
                ),
                info,
                metrics: vec![
                    MetricCheck::pending(
                        "Z0 vs Hammerstad-Jensen",
                        format!("{:.2} Ω", self.expected.z0_ohms),
                    ),
                    MetricCheck::pending("Im(Z0) / Re(Z0)", "< 8%"),
                    MetricCheck::pending("eps_eff vs HJ", format!("{:.3}", self.expected.eps_eff)),
                    MetricCheck::pending("Matched |S11|", "< 0.10"),
                    MetricCheck::pending("Matched |S21|", "0.94..1.05"),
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
            Some(self.expected.z0_ohms),
            1,
            4096,
        );

        let f_lo = 0.04 * self.f_max_hz;
        let f_hi = 0.18 * self.f_max_hz;
        let f_plot_hi = 0.35 * self.f_max_hz;

        let mut z_re_band = Vec::new();
        let mut imag_ratio_band = Vec::new();
        let mut eps_band = Vec::new();
        let mut s11_band = Vec::new();
        let mut s21_band = Vec::new();
        let mut power_band = Vec::new();

        let mut z0_curve = Vec::new();
        let mut z0_ref_curve = Vec::new();
        let mut s11_curve = Vec::new();
        let mut s21_curve = Vec::new();

        for k in 0..net.freqs_hz.len() {
            let f = net.freqs_hz[k];
            if f >= f_lo && f <= f_plot_hi {
                let f_ghz = f * 1e-9;
                z0_curve.push([f_ghz, net.z0_port1[k].re]);
                z0_ref_curve.push([f_ghz, self.expected.z0_ohms]);
                s11_curve.push([f_ghz, net.s11[k].norm()]);
                s21_curve.push([f_ghz, net.s21[k].norm()]);
            }
            if f >= f_lo && f <= f_hi {
                let zr = net.z0_port1[k].re;
                let zi = net.z0_port1[k].im;
                z_re_band.push(zr);
                imag_ratio_band.push(zi.abs() / zr.abs().max(1e-6));
                eps_band.push(net.eps_eff[k]);
                let s11_m = net.s11[k].norm();
                let s21_m = net.s21[k].norm();
                s11_band.push(s11_m);
                s21_band.push(s21_m);
                power_band.push(s11_m * s11_m + s21_m * s21_m);
            }
        }

        plots.push(PlotData {
            title: "Characteristic Impedance Re(Z0(f))".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "Z0 (Ω)".to_owned(),
            series: vec![
                PlotSeries::solid("FDTD Z0(f)", z0_curve),
                PlotSeries::dashed("Hammerstad-Jensen", z0_ref_curve),
            ],
        });
        plots.push(PlotData {
            title: "Matched 2-Port |S11|, |S21|".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "Magnitude".to_owned(),
            series: vec![
                PlotSeries::solid("|S11|", s11_curve),
                PlotSeries::solid("|S21|", s21_curve),
            ],
        });

        let z_sim = median(&z_re_band);
        let imag_ratio = median(&imag_ratio_band);
        let eps_sim = median(&eps_band);
        let s11_mag = median(&s11_band);
        let s21_mag = median(&s21_band);
        let total_power = median(&power_band);

        let z_tol = if self.spec.use_pec_sheets { 0.06 } else { 0.08 };
        let rel_z_err = (z_sim - self.expected.z0_ohms).abs() / self.expected.z0_ohms;
        let rel_eps_err = (eps_sim - self.expected.eps_eff).abs() / self.expected.eps_eff;

        let mut metrics = vec![
            MetricCheck::evaluated(
                "Z0 vs Hammerstad-Jensen",
                format!("{z_sim:.2} Ω"),
                format!("{:.2} Ω (±{:.0}%)", self.expected.z0_ohms, z_tol * 100.0),
                format!("{:.2}%", rel_z_err * 100.0),
                rel_z_err < z_tol,
            ),
            MetricCheck::evaluated(
                "Im(Z0) / Re(Z0)",
                format!("{imag_ratio:.3}"),
                "< 0.080",
                format!("{:.1}%", imag_ratio * 100.0),
                imag_ratio < 0.08,
            ),
        ];
        if !self.spec.use_pec_sheets {
            metrics.push(MetricCheck::evaluated(
                "eps_eff vs HJ",
                format!("{eps_sim:.3}"),
                format!("{:.3} (±10%)", self.expected.eps_eff),
                format!("{:.2}%", rel_eps_err * 100.0),
                rel_eps_err < 0.10,
            ));
        }
        metrics.push(MetricCheck::evaluated(
            "Matched |S11|",
            format!("{s11_mag:.3}"),
            "< 0.100",
            format!("{:.1} dB", 20.0 * s11_mag.max(1e-12).log10()),
            s11_mag < 0.10,
        ));
        metrics.push(MetricCheck::evaluated(
            "Matched |S21|",
            format!("{s21_mag:.3}"),
            "0.94..1.05",
            format!("{:+.2} dB", 20.0 * s21_mag.max(1e-12).log10()),
            (0.94..=1.05).contains(&s21_mag),
        ));
        metrics.push(MetricCheck::evaluated(
            "Power |S11|^2+|S21|^2",
            format!("{total_power:.3}"),
            "0.90..1.10",
            format!("{:+.1}%", (total_power - 1.0) * 100.0),
            (0.90..=1.10).contains(&total_power),
        ));

        ScenarioReport {
            summary: format!(
                "{}: Z0={z_sim:.2} Ω vs {:.2} Ω ({:.2}% err) at {n} steps",
                self.spec.label,
                self.expected.z0_ohms,
                rel_z_err * 100.0
            ),
            info,
            metrics,
            plots,
        }
    }
}
