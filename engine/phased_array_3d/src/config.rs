//! [`PhasedArrayConfig`]: pure-data descriptor for an `M × N` planar microstrip patch phased
//! array, owning validation, analytical array helpers, [`ContinuousScene`] construction, and
//! [`Mesher`] setup.

use std::f64::consts::PI;

use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, FarFieldRegion, Material, Measure, MeshReport, Mesher,
    ProbeReduction, Shape,
};
use gpu_common::primitives::Axis3D;
use rf_math::{ArrayTaper, C0_SI, array_taper_weights, planar_array_progressive_phases};

/// Default cosine ramp duration in RF cycles for CW excitation.
pub const DEFAULT_RAMP_CYCLES: f64 = 2.0;
/// Default total CW simulation length in RF cycles for headless/scenario runs.
pub const DEFAULT_TOTAL_CYCLES: f64 = 14.0;

fn substrate_material(epsilon_r: f32) -> Material {
    Material::dielectric("Substrate", epsilon_r, 0.0, 1.0, [0.16, 0.45, 0.24, 0.45])
}

/// Editable specification for a 2D `M × N` planar microstrip patch phased array in the XY plane,
/// in metres: probe-fed patches on a finite grounded substrate, centred in air.
#[derive(Clone, Debug, PartialEq)]
pub struct PhasedArrayConfig {
    pub label: String,
    pub freq_hz: f64,
    /// Cell width in the substrate; the air is graded coarser.
    pub resolution_m: f64,
    pub epsilon_r: f64,
    pub substrate_height_m: f64,
    pub patch_length_m: f64,
    pub patch_width_m: f64,
    /// Probe feed position from each patch's `-x` edge, on its centreline.
    pub feed_inset_m: f64,
    pub nx_elements: usize,
    pub ny_elements: usize,
    pub spacing_wavelengths: f64,
    pub taper: ArrayTaper,
    /// Target elevation steering angle from `+Z` in degrees (`[0, 60]`).
    pub steer_theta_deg: f64,
    /// Target azimuth steering angle from `+X` toward `+Y` in degrees (`[-180, 180]`).
    pub steer_phi_deg: f64,
    /// Ground and substrate beyond the outer patches.
    pub gnd_margin_m: f64,
    /// Air between the board and the PML in `x` and `y`.
    pub air_side_m: f64,
    pub air_below_m: f64,
    pub air_above_m: f64,
    pub pml_cells: usize,
    /// Cells between the PML and the far-field box.
    pub ntff_pml_margin: usize,
    /// Optional leaky NTFF DFT decay time in RF cycles (`None` for a plain running DFT, `Some(3.0)`
    /// for real-time interactive beam steering).
    pub ntff_decay_cycles: Option<f64>,
}

impl Default for PhasedArrayConfig {
    fn default() -> Self {
        Self::broadside_4x4()
    }
}

impl PhasedArrayConfig {
    pub fn broadside_4x4() -> Self {
        Self {
            label: "4×4 Planar Patch Array — Broadside (θ₀ = 0°)".to_owned(),
            freq_hz: 10.0e9,
            resolution_m: 0.75e-3,
            epsilon_r: 3.55,
            substrate_height_m: 1.5e-3,
            patch_length_m: 7.5e-3,
            patch_width_m: 9.0e-3,
            feed_inset_m: 1.5e-3,
            nx_elements: 4,
            ny_elements: 4,
            spacing_wavelengths: 0.5,
            taper: ArrayTaper::Uniform,
            steer_theta_deg: 0.0,
            steer_phi_deg: 0.0,
            gnd_margin_m: 6.0e-3,
            air_side_m: 4.5e-3,
            air_below_m: 4.5e-3,
            air_above_m: 10.5e-3,
            pml_cells: 8,
            ntff_pml_margin: 2,
            ntff_decay_cycles: None,
        }
    }

    pub fn steered_30_45_4x4() -> Self {
        Self {
            label: "4×4 Planar Patch Array — 2D Steered (θ₀ = 30°, φ₀ = 45°)".to_owned(),
            steer_theta_deg: 30.0,
            steer_phi_deg: 45.0,
            ..Self::broadside_4x4()
        }
    }

    pub fn linear_broadside_4x1() -> Self {
        Self {
            label: "4×1 Linear Patch Array — Broadside (θ₀ = 0°)".to_owned(),
            nx_elements: 4,
            ny_elements: 1,
            ..Self::broadside_4x4()
        }
    }

    pub fn linear_steered_30_4x1() -> Self {
        Self {
            label: "4×1 Linear Patch Array — Steered (θ₀ = 30°)".to_owned(),
            nx_elements: 4,
            ny_elements: 1,
            steer_theta_deg: 30.0,
            steer_phi_deg: 0.0,
            ..Self::broadside_4x4()
        }
    }

    pub fn linear_binomial_4x1() -> Self {
        Self {
            label: "4×1 Linear Patch Array — Binomial Taper (θ₀ = 0°)".to_owned(),
            nx_elements: 4,
            ny_elements: 1,
            taper: ArrayTaper::Binomial,
            ..Self::broadside_4x4()
        }
    }

    pub fn linear_grating_lobe_3x1() -> Self {
        Self {
            label: "3×1 Linear Patch Array — Sparse Grating Lobe (d = λ, θ₀ = 20°)".to_owned(),
            nx_elements: 3,
            ny_elements: 1,
            spacing_wavelengths: 1.0,
            steer_theta_deg: 20.0,
            steer_phi_deg: 0.0,
            ..Self::broadside_4x4()
        }
    }

    pub fn with_ntff_decay_cycles(mut self, cycles: Option<f64>) -> Self {
        self.ntff_decay_cycles = cycles;
        self
    }

    pub fn wavelength_m(&self) -> f64 {
        C0_SI / self.freq_hz
    }

    /// Element pitch on both axes: `spacing_wavelengths` free-space wavelengths, but at least
    /// two cells wider than a patch.
    pub fn spacing_m(&self) -> f64 {
        (self.spacing_wavelengths * self.wavelength_m())
            .max(self.patch_length_m.max(self.patch_width_m) + 2.0 * self.resolution_m)
    }

    /// Progressive phase shifts `(beta_x, beta_y)` in radians for steering to
    /// `(steer_theta_deg, steer_phi_deg)` (Balanis 4e, Ch. 6.10.1, Eq. 6-88).
    pub fn progressive_phases_rad(&self) -> (f64, f64) {
        let k0 = 2.0 * PI / self.wavelength_m();
        let d_m = self.spacing_m();
        planar_array_progressive_phases(
            k0,
            d_m,
            d_m,
            self.steer_theta_deg.to_radians(),
            self.steer_phi_deg.to_radians(),
        )
    }

    pub fn axis_weights(&self, n: usize) -> Vec<f64> {
        array_taper_weights(n, self.taper)
    }

    /// Ground (and substrate) extent along `x` and `y`.
    pub fn ground_size_m(&self) -> (f64, f64) {
        let d = self.spacing_m();
        let span = |n: usize, size: f64| ((n - 1) as f64) * d + size + 2.0 * self.gnd_margin_m;
        (
            span(self.nx_elements, self.patch_length_m),
            span(self.ny_elements, self.patch_width_m),
        )
    }

    pub fn azimuth_cut_theta_deg(&self) -> f64 {
        if self.steer_theta_deg >= 8.0 {
            self.steer_theta_deg
        } else {
            25.0
        }
    }

    /// Directivity range (dBi) expected for this array's aperture: element gain + array factor
    /// with scan roll-off.
    pub fn directivity_band_dbi(&self) -> (f64, f64) {
        let n_total = (self.nx_elements * self.ny_elements) as f64;
        let scan_cos = self.steer_theta_deg.to_radians().cos().max(0.2);
        let lo = (5.0 + 10.0 * (n_total * scan_cos).log10() - 4.0).max(5.0);
        let hi = 7.0 + 10.0 * n_total.log10() + 4.0;
        (lo, hi)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.freq_hz.is_finite() || self.freq_hz <= 0.0 {
            return Err("freq_hz must be finite and > 0".to_owned());
        }
        let positive = [
            ("resolution_m", self.resolution_m),
            ("substrate_height_m", self.substrate_height_m),
            ("patch_length_m", self.patch_length_m),
            ("patch_width_m", self.patch_width_m),
            ("spacing_wavelengths", self.spacing_wavelengths),
        ];
        for (name, v) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be finite and positive (got {v})"));
            }
        }
        if !self.gnd_margin_m.is_finite() || self.gnd_margin_m < 0.0 {
            return Err("gnd_margin_m must be finite and >= 0".to_owned());
        }
        if let Some(cycles) = self.ntff_decay_cycles
            && (!cycles.is_finite() || cycles <= 0.0)
        {
            return Err("ntff_decay_cycles must be finite and > 0".to_owned());
        }
        if !(0.0..self.patch_length_m).contains(&self.feed_inset_m) {
            return Err("feed_inset_m must be in 0..patch_length_m".to_owned());
        }
        if self.nx_elements < 1
            || self.nx_elements > 6
            || self.ny_elements < 1
            || self.ny_elements > 6
            || self.nx_elements * self.ny_elements < 2
        {
            return Err("nx_elements and ny_elements must be in 1..=6 with at least 2 elements".to_owned());
        }
        let requested_d = self.spacing_wavelengths * self.wavelength_m();
        if self.nx_elements > 1 && requested_d <= self.patch_length_m {
            return Err(format!(
                "adjacent patches overlap along X (spacing {:.2} mm <= patch_length {:.2} mm)",
                requested_d * 1e3,
                self.patch_length_m * 1e3
            ));
        }
        if self.ny_elements > 1 && requested_d <= self.patch_width_m {
            return Err(format!(
                "adjacent patches overlap along Y (spacing {:.2} mm <= patch_width {:.2} mm)",
                requested_d * 1e3,
                self.patch_width_m * 1e3
            ));
        }
        if !self.steer_theta_deg.is_finite() || !(0.0..=60.0).contains(&self.steer_theta_deg) {
            return Err("steer_theta_deg must be in [0, 60]".to_owned());
        }
        if !self.steer_phi_deg.is_finite() || !(-180.0..=180.0).contains(&self.steer_phi_deg) {
            return Err("steer_phi_deg must be in [-180, 180]".to_owned());
        }
        if self.epsilon_r < 1.0 {
            return Err("epsilon_r must be >= 1.0".to_owned());
        }
        Ok(())
    }

    /// Validates this configuration and builds the physical [`ContinuousScene`] in metres.
    ///
    /// Feature labels are stable so downstream stages resolve handles without extra wrappers:
    /// - Sources: `"patch_{mx}_{my}"`
    /// - Near-field probes: `"nf_center"`, `"nf_pos_x"`, `"nf_neg_x"`, `"nf_pos_y"`, `"nf_neg_y"`
    /// - Far-field box: `"planar_array_ntff"`
    pub fn build(&self) -> Result<ContinuousScene, String> {
        gpu_common::profile_scope!("PhasedArrayConfig::build");
        self.validate()?;
        let h = self.substrate_height_m;
        let d = self.spacing_m();
        let (gx, gy) = self.ground_size_m();
        let m = self.gnd_margin_m;

        let mut scene = ContinuousScene::new();
        let id = scene.add(
            substrate_material(self.epsilon_r as f32),
            Shape::cuboid([0.0; 3], [gx, gy, h]),
        );
        scene.label(id, "substrate");
        let id = scene.add(Material::pec(), Shape::sheet_xy(0.0, (0.0, gx), (0.0, gy)));
        scene.label(id, "ground");

        for my in 0..self.ny_elements {
            for mx in 0..self.nx_elements {
                let x0 = m + (mx as f64) * d;
                let y0 = m + (my as f64) * d;
                let patch = Shape::sheet_xy(
                    h,
                    (x0, x0 + self.patch_length_m),
                    (y0, y0 + self.patch_width_m),
                );
                let id = scene.add(Material::pec(), patch);
                scene.label(id, format!("patch_{mx}_{my}"));
                let (fx, fy) = (x0 + self.feed_inset_m, y0 + 0.5 * self.patch_width_m);
                let probe = Aabb::cuboid([fx, fy, 0.0], [fx, fy, h]);
                let id = scene.add_resistor(probe, Axis3D::Z, 50.0);
                scene.label(id, format!("feed_{mx}_{my}"));
                let src = scene.add_source(probe, Axis3D::Z);
                scene.label(src, format!("patch_{mx}_{my}"));
            }
        }

        // Distributed near-field co-pol (Ex) probes in the radiating +Z air region above the array
        let r = self.resolution_m;
        let z = (h + 8.0 * r).min(h + self.air_above_m - 3.0 * r);
        let (xc, yc) = (0.5 * gx, 0.5 * gy);
        let span_x = (0.5 * ((self.nx_elements - 1) as f64) * d).max(4.0 * r);
        let span_y = (0.5 * ((self.ny_elements - 1) as f64) * d).max(4.0 * r);
        let probes = [
            ("nf_center", xc, yc),
            ("nf_pos_x", (xc + span_x).min(gx - 2.0 * r), yc),
            ("nf_neg_x", (xc - span_x).max(2.0 * r), yc),
            ("nf_pos_y", xc, (yc + span_y).min(gy - 2.0 * r)),
            ("nf_neg_y", xc, (yc - span_y).max(2.0 * r)),
        ];
        for (label, x, y) in probes {
            let id = scene.add_probe(
                Aabb::cuboid([x, y, z], [x, y, z]),
                Measure::Electric(Axis3D::X, ProbeReduction::Mean),
            );
            scene.label(id, label);
        }

        let far_field = scene.add_far_field(
            FarFieldRegion::Inset(self.ntff_pml_margin),
            vec![self.freq_hz],
        );
        scene.label(far_field, "planar_array_ntff");
        if let Some(decay_cycles) = self.ntff_decay_cycles {
            let tau_s = decay_cycles.max(0.5) / self.freq_hz;
            scene.far_field_decay_time(far_field, tau_s);
        }

        Ok(scene)
    }

    /// `resolution_m` cells in the substrate, air graded coarser around the board, and PML on
    /// every face.
    pub fn mesher(&self) -> Mesher {
        Mesher::new(self.freq_hz)
            .min_frequency(self.freq_hz)
            .resolution(self.resolution_m)
            .pml(self.pml_cells)
            .padding(self.air_side_m)
            .padding_axis(Axis3D::Z, self.air_below_m, self.air_above_m)
            .quarter_wave_padding(true)
            .thirds_rule(true)
    }

    /// Convenience helper: `build()` followed by `mesher().mesh(&scene)`.
    pub fn mesh(&self) -> Result<(ContinuousScene, DiscreteScene, MeshReport), String> {
        gpu_common::profile_scope!("PhasedArrayConfig::mesh");
        let scene = self.build()?;
        let (discrete, report) = self.mesher().mesh(&scene)?;
        Ok((scene, discrete, report))
    }
}
