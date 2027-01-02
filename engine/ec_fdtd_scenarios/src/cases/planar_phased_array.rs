//! 2D Planar Microstrip Patch Phased Array (`M × N`) validation scenario with finite ground plane,
//! Rogers RO4350B dielectric substrate, coaxial probe feeds, near-field wavefront probes, and
//! full-GPU NTFF 3D sphere + elevation (`phi_cut`) + azimuth (`theta_cut`) far-field validation.
//!
//! Geometry, meshing, simulation excitation, and Balanis radiation-pattern evaluation live in the
//! shared [`phased_array_3d`] and [`rf_math`] crates; this module wraps the broadside and steered
//! 4×4 benchmarks as a [`ScenarioFamily`] for the validation suite.

use std::{f64::consts::PI, sync::Mutex};

use ec_fdtd_3d::{
    FarFieldResult, FarFieldTicket, NtffProbeHandle,
    probes::ProbeHandle,
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::GpuStream;
use ndarray::Array2;
use phased_array_3d::{
    DEFAULT_RAMP_CYCLES, DEFAULT_TOTAL_CYCLES, MAX_RMS_ERROR_DB, PhasedArrayConfig, PhasedArrayProbeSet,
    PhasedArrayResults, PhasedArraySimulation,
};
#[cfg(feature = "ui")]
use rf_math::ArrayTaper;

use crate::{
    ComparedWith, CompiledScene, Tier,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    report::{
        InfoRow, PlotData, PlotSeries, PolarPlotData, PolarPlotSeries, RadiationPattern3D,
    },
};

const PLANAR_CUT_SAMPLES: usize = 181;
const PLANAR_SPHERE_N_THETA: usize = 49;
const PLANAR_SPHERE_N_PHI: usize = 97;

/// Editable specification for a 2D `M × N` planar microstrip patch phased array.
pub type PlanarPhasedArraySpec = PhasedArrayConfig;

/// Live 2D planar microstrip patch phased array validation scenario.
pub struct PlanarPhasedArrayScenario {
    handles: PhasedArrayProbeSet,
    cached_results: Mutex<Option<PhasedArrayResults>>,
    total_steps: usize,
    waveforms: Array2<f32>,
}

impl PlanarPhasedArrayScenario {
    pub fn build(
        stream: GpuStream,
        spec: PlanarPhasedArraySpec,
    ) -> Result<(Simulation, Self), String> {
        let (runner, _, _, _) = PhasedArraySimulation::from_config(stream, spec)?;
        let (sim, handles) = runner.into_parts();
        let total_steps = handles.total_steps(DEFAULT_TOTAL_CYCLES);

        let drive = handles.drive(DEFAULT_RAMP_CYCLES);
        let waveforms = Array2::from_shape_fn((handles.feeds.len(), total_steps), |(idx, step)| {
            drive.sample(step, idx)
        });

        Ok((
            sim,
            Self {
                handles,
                cached_results: Mutex::new(None),
                total_steps,
                waveforms,
            },
        ))
    }

    pub fn spec(&self) -> &PlanarPhasedArraySpec {
        &self.handles.config
    }

    pub(crate) fn polar_plots_now(&self) -> Vec<PolarPlotData> {
        let guard = self
            .cached_results
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(ref res) = *guard else {
            return Vec::new();
        };

        let n_half = PLANAR_CUT_SAMPLES;
        let mut elev_pts = Vec::with_capacity(res.elev_cut.directivity_dbi.len());
        for (i, &d) in res.elev_cut.directivity_dbi.iter().enumerate() {
            let th_deg = res.elev_cut.theta_rad[i].to_degrees();
            let ang = if i < n_half { th_deg } else { 360.0 - th_deg };
            elev_pts.push([ang, d]);
        }

        let az_pts: Vec<[f64; 2]> = res
            .azim_cut
            .phi_rad
            .iter()
            .zip(res.azim_cut.directivity_dbi.iter())
            .map(|(&p, &d)| [p.to_degrees(), d])
            .collect();

        vec![
            PolarPlotData {
                title: format!(
                    "Elevation Polar Cut (φ = {:.0}°, 0° = +Z)",
                    self.handles.config.steer_phi_deg
                ),
                unit_label: "dBi".to_owned(),
                floor_db: -30.0,
                ceil_db: None,
                series: vec![PolarPlotSeries::solid("FDTD NTFF (Elevation)", elev_pts)],
            },
            PolarPlotData {
                title: format!(
                    "Azimuth Cone Polar Cut (θ = {:.0}°, 0° = +X)",
                    self.handles.config.azimuth_cut_theta_deg()
                ),
                unit_label: "dBi".to_owned(),
                floor_db: -30.0,
                ceil_db: None,
                series: vec![PolarPlotSeries::solid("FDTD NTFF (Azimuth)", az_pts)],
            },
        ]
    }

    pub(crate) fn radiation_pattern_3d_now(&self) -> Option<RadiationPattern3D> {
        let guard = self
            .cached_results
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let res = guard.as_ref()?;
        let na = PLANAR_SPHERE_N_THETA * PLANAR_SPHERE_N_PHI;
        if res.sphere.directivity_dbi.len() < na {
            return None;
        }
        let theta_rad: Vec<f64> = (0..PLANAR_SPHERE_N_THETA)
            .map(|it| PI * (it as f64) / ((PLANAR_SPHERE_N_THETA - 1) as f64))
            .collect();
        let phi_rad: Vec<f64> = (0..PLANAR_SPHERE_N_PHI)
            .map(|ip| 2.0 * PI * (ip as f64) / ((PLANAR_SPHERE_N_PHI - 1) as f64))
            .collect();
        Some(RadiationPattern3D {
            title: format!(
                "{} — 3D Lobe @ {:.1} GHz",
                self.handles.config.label,
                self.handles.config.freq_hz * 1e-9
            ),
            freq_hz: self.handles.config.freq_hz,
            n_theta: PLANAR_SPHERE_N_THETA,
            n_phi: PLANAR_SPHERE_N_PHI,
            theta_rad,
            phi_rad,
            directivity_dbi: res.sphere.directivity_dbi[..na].to_vec(),
            radiated_power_w: res.sphere.radiated_power.first().copied().unwrap_or(0.0),
            origin: Some(self.handles.ntff_probe.center_cells()),
        })
    }
}

impl LiveRun for PlanarPhasedArrayScenario {
    fn suggested_z_slice(&self) -> usize {
        self.handles.z_patch + 2
    }

    fn recommended_steps(&self) -> usize {
        self.total_steps
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.handles.source_handles
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.handles.probes()
    }

    fn ntff_probes(&self) -> Vec<&NtffProbeHandle> {
        vec![&self.handles.ntff_probe]
    }

    fn enqueue_ntff_eval(&self, sim: &mut Simulation) -> Vec<FarFieldTicket> {
        self.handles.enqueue_ntff_eval(
            sim,
            PLANAR_CUT_SAMPLES,
            PLANAR_SPHERE_N_THETA,
            PLANAR_SPHERE_N_PHI,
        )
    }

    fn on_ntff_eval_ready(&self, results: Vec<FarFieldResult>) {
        if results.len() >= 3 {
            let mut it = results.into_iter();
            let elev_cut = it.next().unwrap();
            let azim_cut = it.next().unwrap();
            let sphere = it.next().unwrap();
            let evaluated = PhasedArrayResults::from_ntff(
                &self.handles.config,
                elev_cut,
                azim_cut,
                sphere,
                PLANAR_SPHERE_N_THETA,
                PLANAR_SPHERE_N_PHI,
            );
            *self
                .cached_results
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(evaluated);
        }
    }

    fn on_reset(&self) {
        *self
            .cached_results
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        if source_idx < self.waveforms.nrows() && step < self.waveforms.ncols() {
            self.waveforms[[source_idx, step]]
        } else {
            0.0
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The family: its variants, what it measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// A 4×4 patch array over a ground plane, its NTFF cuts read against Balanis' planar AF×EF.
pub struct PlanarPhasedArray;

pub static LINEAR_BROADSIDE: Variant<PlanarPhasedArray> = Variant {
    slug: "phased_array/broadside",
    label: "1D Linear Patch Array: Broadside (4×1)",
    brief: "4×1 linear microstrip patch strip on Rogers RO4350B + ground plane: broadside +Z beam",
    spec: PlanarPhasedArraySpec::linear_broadside_4x1,
};

pub static LINEAR_STEERED_30: Variant<PlanarPhasedArray> = Variant {
    slug: "phased_array/steered_30",
    label: "1D Linear Patch Array: Steered (4×1, θ₀ = 30°)",
    brief: "4×1 linear microstrip patch strip on Rogers RO4350B + ground plane: steered θ₀ = 30°",
    spec: PlanarPhasedArraySpec::linear_steered_30_4x1,
};

pub static LINEAR_BINOMIAL: Variant<PlanarPhasedArray> = Variant {
    slug: "phased_array/binomial",
    label: "1D Linear Patch Array: Binomial Taper (4×1)",
    brief: "4×1 linear microstrip patch strip with [1, 3, 3, 1] binomial amplitude taper",
    spec: PlanarPhasedArraySpec::linear_binomial_4x1,
};

pub static LINEAR_GRATING_LOBE: Variant<PlanarPhasedArray> = Variant {
    slug: "phased_array/grating_lobe",
    label: "1D Linear Patch Array: Grating Lobe (3×1, d = λ)",
    brief: "3×1 sparse microstrip patch strip (d = λ, θ₀ = 20°) exhibiting a grating lobe",
    spec: PlanarPhasedArraySpec::linear_grating_lobe_3x1,
};

pub static PLANAR_BROADSIDE: Variant<PlanarPhasedArray> = Variant {
    slug: "phased_array/planar_broadside",
    label: "2D Planar Patch Array: Broadside (4×4)",
    brief: "4×4 horizontal microstrip patch array on Rogers RO4350B + ground plane: broadside +Z pencil beam",
    spec: PlanarPhasedArraySpec::broadside_4x4,
};

pub static PLANAR_STEERED_30X45: Variant<PlanarPhasedArray> = Variant {
    slug: "phased_array/planar_steered_30x45",
    label: "2D Planar Patch Array: Steered (30°, 45°)",
    brief: "4×4 horizontal microstrip patch array on Rogers RO4350B + ground plane: 2D steered (θ₀=30°, φ₀=45°)",
    spec: PlanarPhasedArraySpec::steered_30_45_4x4,
};

/// The array's NTFF cuts and the beam read off them.
#[derive(Clone, Debug)]
pub struct PlanarPhasedArrayMeasured {
    pub theta_peak_deg: f64,
    pub phi_peak_deg: f64,
    pub phi_peak_error_deg: f64,
    pub d_max_dbi: f64,
    pub front_to_back_db: f64,
    pub elevation_corr: f64,
    pub elevation_rms_error_db: f64,
    pub elevation_deg: Vec<f64>,
    pub elevation_dbi: Vec<f64>,
    pub elevation_ref_dbi: Vec<f64>,
    pub azimuth_deg: Vec<f64>,
    pub azimuth_dbi: Vec<f64>,
    pub azimuth_ref_dbi: Vec<f64>,
}

fn directivity_band_dbi(spec: &PlanarPhasedArraySpec) -> (f64, f64) {
    let n_el = (spec.nx_elements * spec.ny_elements) as f64;
    (
        (10.0 * n_el.log10() + 1.0).max(5.5),
        10.0 * n_el.log10() + 9.5,
    )
}

impl ScenarioFamily for PlanarPhasedArray {
    type Spec = PlanarPhasedArraySpec;
    type Run = PlanarPhasedArrayScenario;
    type Measured = PlanarPhasedArrayMeasured;

    const NAMESPACE: &'static str = "phased_array";
    const CATEGORY: &'static str = "6. Phased Array Antennas";
    const DESCRIPTION: &'static str = "2D planar M×N microstrip patch array on Rogers RO4350B over a finite ground plane, with coaxial probe feeds and full-GPU NTFF 3D sphere + elevation/azimuth cuts validated against Balanis planar AF×EF.";
    const COMPARED_WITH: ComparedWith = ComparedWith::Formula;

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<PlanarPhasedArray>; 6] = [
            &LINEAR_BROADSIDE,
            &LINEAR_STEERED_30,
            &LINEAR_BINOMIAL,
            &LINEAR_GRATING_LOBE,
            &PLANAR_BROADSIDE,
            &PLANAR_STEERED_30X45,
        ];
        &VARIANTS
    }

    fn tier(spec: &PlanarPhasedArraySpec) -> Tier {
        if spec.nx_elements.min(spec.ny_elements) > 1 { Tier::Standard } else { Tier::Quick }
    }

    fn title(spec: &PlanarPhasedArraySpec) -> String {
        spec.label.clone()
    }

    fn compile_scene(spec: &PlanarPhasedArraySpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.mesh())
    }

    fn build(
        spec: &PlanarPhasedArraySpec,
        stream: GpuStream,
    ) -> Result<(Simulation, PlanarPhasedArrayScenario), String> {
        PlanarPhasedArrayScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, run) = (cx.spec, cx.run);
        let (bx, by) = spec.progressive_phases_rad();
        let gs = run.handles.grid_size;
        vec![
            InfoRow::new(
                "Array",
                format!(
                    "{}×{} patches, d = {:.2} λ ({:.2} mm), {:?}",
                    spec.nx_elements,
                    spec.ny_elements,
                    spec.spacing_wavelengths,
                    spec.spacing_m() * 1e3,
                    spec.taper
                ),
            ),
            InfoRow::new(
                "Steer",
                format!(
                    "θ₀ = {:.1}°, φ₀ = {:.1}°  (βx = {:+.1}°, βy = {:+.1}°)",
                    spec.steer_theta_deg,
                    spec.steer_phi_deg,
                    bx.to_degrees(),
                    by.to_degrees()
                ),
            ),
            InfoRow::new(
                "Substrate",
                format!(
                    "εr = {:.2}, h = {:.2} mm, patch {:.2}×{:.2} mm @ {:.1} GHz",
                    spec.epsilon_r,
                    spec.substrate_height_m * 1e3,
                    spec.patch_length_m * 1e3,
                    spec.patch_width_m * 1e3,
                    spec.freq_hz * 1e-9
                ),
            ),
            InfoRow::new(
                "Grid",
                format!(
                    "{}×{}×{} (dx_sub = {:.2} mm)",
                    gs.x,
                    gs.y,
                    gs.z,
                    spec.resolution_m * 1e3
                ),
            ),
        ]
    }

    fn expectations(spec: &PlanarPhasedArraySpec) -> Vec<Expect<PlanarPhasedArrayMeasured>> {
        type M = PlanarPhasedArrayMeasured;
        let is_2d = spec.nx_elements >= 2 && spec.ny_elements >= 2;
        let (d_lo, d_hi) = directivity_band_dbi(spec);
        // A 1D E-plane patch strip has a wider array factor, so the patch's cos(theta) element
        // factor pulls the steered peak ~3-4° toward broadside (element-factor squint).
        let theta_tol_deg = if is_2d { 4.0 } else { 5.0 };
        let mut checks = vec![
            Expect::near(
                "Elevation Peak θ_peak",
                |m: &M| m.theta_peak_deg,
                spec.steer_theta_deg,
                theta_tol_deg,
            )
            .unit("°"),
        ];
        if is_2d && spec.steer_theta_deg >= 8.0 {
            checks.push(
                Expect::below(
                    "Azimuth Peak φ_peak error",
                    |m: &PlanarPhasedArrayMeasured| m.phi_peak_error_deg,
                    5.0,
                )
                .unit("°"),
            );
        }
        let corr_min = if spec.nx_elements >= 2 && spec.ny_elements >= 2 {
            0.94
        } else {
            0.90
        };
        checks.extend([
            Expect::within("Peak Directivity D_max", |m: &M| m.d_max_dbi, d_lo, d_hi)
                .digits(2)
                .unit("dBi"),
            Expect::above(
                "Front-to-Back Ratio",
                |m: &PlanarPhasedArrayMeasured| m.front_to_back_db,
                10.0,
            )
            .unit("dB"),
            Expect::above(
                "Elevation Pattern Corr",
                |m: &PlanarPhasedArrayMeasured| m.elevation_corr,
                corr_min,
            )
            .digits(4),
            Expect::below("Elevation Pattern RMS Error", |m: &M| m.elevation_rms_error_db, MAX_RMS_ERROR_DB)
                .digits(2)
                .unit("dB"),
        ]);
        checks
    }

    fn measure(cx: Cx<'_, Self>) -> Result<PlanarPhasedArrayMeasured, Pending> {
        let run = cx.run;
        let guard = run
            .cached_results
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(ref res) = *guard else {
            return Err(Pending(format!(
                "Stepping {}/{} (accumulating GPU NTFF 3D/cut phasors)…",
                cx.step, run.total_steps
            )));
        };
        Ok(PlanarPhasedArrayMeasured {
            theta_peak_deg: res.theta_peak_deg,
            phi_peak_deg: res.phi_peak_deg,
            phi_peak_error_deg: res.phi_peak_error_deg,
            d_max_dbi: res.d_max_dbi,
            front_to_back_db: res.front_to_back_db,
            elevation_corr: res.elevation_corr,
            elevation_rms_error_db: res.elevation_rms_error_db,
            elevation_deg: res.elevation_deg.clone(),
            elevation_dbi: res.elevation_dbi.clone(),
            elevation_ref_dbi: res.elevation_ref_dbi.clone(),
            azimuth_deg: res.azimuth_deg.clone(),
            azimuth_dbi: res.azimuth_dbi.clone(),
            azimuth_ref_dbi: res.azimuth_ref_dbi.clone(),
        })
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&PlanarPhasedArrayMeasured>) -> Vec<PlotData> {
        let (spec, run, dt) = (cx.spec, cx.run, cx.dt);
        let zip = |x: &[f64], y: &[f64]| -> Vec<[f64; 2]> {
            x.iter()
                .copied()
                .zip(y.iter().copied())
                .map(|(a, d)| [a, d])
                .collect()
        };
        let mut plots = Vec::new();
        if let Some(m) = measured {
            plots.push(PlotData {
                title: format!(
                    "Elevation Cut (φ = {:.0}°, +Z Hemisphere)",
                    spec.steer_phi_deg
                ),
                x_label: "Elevation θ (deg)".to_owned(),
                y_label: "Directivity (dBi)".to_owned(),
                series: vec![
                    PlotSeries::solid("FDTD NTFF (GPU)", zip(&m.elevation_deg, &m.elevation_dbi)),
                    PlotSeries::dashed(
                        "Balanis Planar AF×EF",
                        zip(&m.elevation_deg, &m.elevation_ref_dbi),
                    ),
                ],
            });
            plots.push(PlotData {
                title: format!("Azimuth Cone Cut (θ = {:.0}°)", spec.azimuth_cut_theta_deg()),
                x_label: "Azimuth φ (deg)".to_owned(),
                y_label: "Directivity (dBi)".to_owned(),
                series: vec![
                    PlotSeries::solid("FDTD NTFF (GPU)", zip(&m.azimuth_deg, &m.azimuth_dbi)),
                    PlotSeries::dashed(
                        "Balanis Planar AF×EF",
                        zip(&m.azimuth_deg, &m.azimuth_ref_dbi),
                    ),
                ],
            });
        }
        let wave_labels = ["Center", "+X", "-X", "+Y", "-Y"];
        let wave_series: Vec<PlotSeries> = run
            .handles
            .nf_probes
            .iter()
            .zip(wave_labels.iter())
            .filter_map(|(p, &lbl)| {
                let hist = p.history();
                (hist.len() >= 2).then(|| {
                    PlotSeries::solid(
                        lbl,
                        hist.iter()
                            .enumerate()
                            .map(|(k, &(_, v))| [(k as f64) * dt * 1e9, v])
                            .collect(),
                    )
                })
            })
            .collect();
        if !wave_series.is_empty() {
            plots.push(PlotData {
                title: "Near-Field Wavefront Probes Ex(t) Above Array".to_owned(),
                x_label: "Time (ns)".to_owned(),
                y_label: "Ex (V/m)".to_owned(),
                series: wave_series,
            });
        }
        plots
    }

    fn polar_plots(cx: Cx<'_, Self>) -> Vec<PolarPlotData> {
        cx.run.polar_plots_now()
    }

    fn radiation_pattern_3d(cx: Cx<'_, Self>) -> Option<RadiationPattern3D> {
        cx.run.radiation_pattern_3d_now()
    }

    fn summary(cx: Cx<'_, Self>, m: &PlanarPhasedArrayMeasured) -> String {
        format!(
            "{} ({} steps | θ_peak={:+.1}°, φ_peak={:.1}°, D_max={:.2} dBi, FBR={:.1} dB)",
            cx.spec.label,
            cx.step,
            m.theta_peak_deg,
            m.phi_peak_deg,
            m.d_max_dbi,
            m.front_to_back_db
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut PlanarPhasedArraySpec, ui: &mut egui::Ui) {
        editor::render_planar_phased_array_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    use super::*;

    pub(super) fn render_planar_phased_array_editor(
        ui: &mut egui::Ui,
        spec: &mut PlanarPhasedArraySpec,
    ) {
        egui::Grid::new("cfg:planar_array")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Array (Nx × Ny)");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::DragValue::new(&mut spec.nx_elements)
                            .range(1..=6)
                            .prefix("x:"),
                    );
                    ui.add(
                        egui::DragValue::new(&mut spec.ny_elements)
                            .range(1..=6)
                            .prefix("y:"),
                    );
                });
                ui.end_row();

                ui.label("Steer θ₀ (deg)");
                ui.add(egui::Slider::new(&mut spec.steer_theta_deg, 0.0..=55.0).fixed_decimals(1));
                ui.end_row();

                ui.label("Steer φ₀ (deg)");
                ui.add(
                    egui::Slider::new(&mut spec.steer_phi_deg, -180.0..=180.0).fixed_decimals(1),
                );
                ui.end_row();

                ui.label("Pitch d (λ)");
                ui.add(
                    egui::DragValue::new(&mut spec.spacing_wavelengths)
                        .speed(0.05)
                        .range(0.35..=1.0),
                );
                ui.end_row();

                ui.label("Dielectric ε_r");
                ui.add(
                    egui::DragValue::new(&mut spec.epsilon_r)
                        .speed(0.05)
                        .range(1.0..=12.0),
                );
                ui.end_row();

                ui.label("Taper");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut spec.taper, ArrayTaper::Uniform, "Uniform");
                    ui.selectable_value(&mut spec.taper, ArrayTaper::Binomial, "Binomial");
                });
                ui.end_row();
            });
    }
}
