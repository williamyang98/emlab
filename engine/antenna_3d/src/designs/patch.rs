//! [`PatchConfig`]: a rectangular patch that a microstrip feeds.

use ec_fdtd_3d::{Aabb, ContinuousScene, FarFieldRegion, LinePort, Material, Mesher, Shape};
use gpu_common::primitives::Axis3D;
use rf_math::{microstrip_hammerstad_jensen, rectangular_patch_efficiency, rectangular_patch_resonance_hz};

use super::evenly_spaced;
use crate::{
    AntennaDesign, AntennaRunSettings, FAR_FIELD_LABEL, PORT_LABEL, SOURCE_LABEL,
    checks::{all_positive, copper_surface, valid_board},
};

/// A patch over a ground plane, in metres. Its feed reaches into it between two notches, which sets the impedance.
///
/// The board lies from `z = 0`, its ground plane, up to the patch. The feed comes along `x`.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchConfig {
    /// What the antenna is meant for, to compare the results with. A run doesn't depend on it.
    pub target_hz: f64,
    /// Cell width in the substrate; the air around is graded coarser.
    pub resolution_m: f64,
    pub epsilon_r: f64,
    pub loss_tangent: f64,
    /// Roughness of the copper (metres): Rz, as in data sheets of foils. 0 is smooth copper, which still has a loss from its
    /// skin effect. `None` is copper without any loss.
    pub copper_roughness_m: Option<f64>,
    pub substrate_height_m: f64,
    /// Along the feed. It sets the resonance.
    pub patch_length_m: f64,
    pub patch_width_m: f64,
    pub feed_width_m: f64,
    /// How far the feed reaches into the patch.
    pub inset_length_m: f64,
    /// Clearance either side of the feed inside the inset notch.
    pub inset_gap_m: f64,
    /// Feed length from the launch to the patch edge.
    pub feed_length_m: f64,
    /// Ground and substrate behind the launch.
    pub gnd_margin_x_neg_m: f64,
    /// Ground and substrate past the patch's radiating edge.
    pub gnd_margin_x_pos_m: f64,
    /// Ground and substrate either side of the patch.
    pub gnd_margin_y_m: f64,
    /// Air between the board and the PML, either side in `x` and `y`. At least a quarter wavelength is used.
    pub air_side_m: f64,
    pub air_below_m: f64,
    pub air_above_m: f64,
    pub pml_cells: usize,
    /// Cells between the PML and the far-field box.
    pub ntff_pml_margin: usize,
    /// Resistance of the source, and what S11 refers to.
    pub z_ref_ohms: f64,
    pub f_max_hz: f64,
    /// Simulated time a run covers (seconds), whatever the mesh's time step. If it is too short, the antenna still
    /// rings at the end, and S11 looks wider than it is.
    pub run_duration_s: f64,
}

impl Default for PatchConfig {
    fn default() -> Self {
        Self::rogers_10ghz()
    }
}

impl PatchConfig {
    /// 10 GHz inset-fed patch (`L = 9.0 mm`, `W = 11.4 mm`) on 0.9 mm RT/duroid 5880 (`eps_r = 2.2`)
    /// with a 50 Ω feed, meshed at 0.3 mm in the substrate.
    pub fn rogers_10ghz() -> Self {
        Self {
            target_hz: 10.7e9,
            resolution_m: 0.3e-3,
            epsilon_r: 2.2,
            loss_tangent: 0.0009,
            copper_roughness_m: Some(0.0),
            substrate_height_m: 0.9e-3,
            patch_length_m: 9.0e-3,
            patch_width_m: 11.4e-3,
            feed_width_m: 2.7e-3,
            inset_length_m: 2.7e-3,
            inset_gap_m: 0.6e-3,
            feed_length_m: 4.8e-3,
            gnd_margin_x_neg_m: 1.2e-3,
            gnd_margin_x_pos_m: 3.0e-3,
            gnd_margin_y_m: 3.0e-3,
            air_side_m: 2.4e-3,
            air_below_m: 2.4e-3,
            air_above_m: 4.8e-3,
            pml_cells: 8,
            ntff_pml_margin: 2,
            z_ref_ohms: 50.0,
            f_max_hz: 16.0e9,
            run_duration_s: 2.4e-9,
        }
    }

    /// Ground (and substrate) extent along `x` and `y`.
    pub fn ground_size_m(&self) -> (f64, f64) {
        (
            self.gnd_margin_x_neg_m + self.feed_length_m + self.patch_length_m + self.gnd_margin_x_pos_m,
            self.patch_width_m + 2.0 * self.gnd_margin_y_m,
        )
    }

    /// The launch plane along `x`.
    pub fn launch_x_m(&self) -> f64 {
        self.gnd_margin_x_neg_m
    }

    /// The port plane, halfway along the feed.
    pub fn port_x_m(&self) -> f64 {
        self.launch_x_m() + 0.5 * self.feed_length_m
    }

    /// The middle of the port, halfway up the board.
    pub fn port_center_m(&self) -> [f64; 3] {
        [self.port_x_m(), 0.5 * self.ground_size_m().1, 0.5 * self.substrate_height_m]
    }

    /// Where it should resonate, by the formulas of Balanis.
    pub fn estimated_resonance_hz(&self) -> f64 {
        rectangular_patch_resonance_hz(
            self.patch_length_m,
            self.patch_width_m,
            self.substrate_height_m,
            self.epsilon_r,
        )
    }

    /// How much of its power the patch should radiate, by the formulas of Jackson. Without its feed, which has losses too.
    pub fn estimated_efficiency(&self) -> f64 {
        let freq_hz = self.estimated_resonance_hz();
        let surface = copper_surface(self.copper_roughness_m).ok().flatten();
        let surface_ohms = surface.map_or(0.0, |copper| copper.impedance_ohms(freq_hz).re);
        let size_m = [self.patch_length_m, self.patch_width_m, self.substrate_height_m];
        rectangular_patch_efficiency(size_m, self.epsilon_r, self.loss_tangent, surface_ohms, freq_hz)
    }

    /// The frequencies S11 is given for.
    pub fn band_hz(&self) -> (f64, f64) {
        let estimate = self.estimated_resonance_hz();
        ((0.55 * estimate).max(0.5e9), 1.45 * estimate)
    }

    /// 17 far-field frequencies spanning +/- 25% around [`Self::estimated_resonance_hz`].
    pub fn far_field_freqs_hz(&self) -> Vec<f64> {
        let f_center = self.estimated_resonance_hz();
        let f_lo = (0.75 * f_center).max(1.0e9);
        let f_hi = 1.25 * f_center;
        evenly_spaced(f_lo, f_hi, 17)
    }

    pub fn feed_z0_ohms(&self) -> f64 {
        microstrip_hammerstad_jensen(self.feed_width_m, self.substrate_height_m, self.epsilon_r, 0.0)
            .map(|a| a.z0_ohms)
            .unwrap_or(50.0)
    }

    /// Raises the highest frequency if the patch that resonates at the target needs it, as the band of S11 is around the
    /// resonance and not the target.
    pub(crate) fn make_room_for_target(&mut self) {
        if self.f_max_hz < 1.47 * self.target_hz {
            self.f_max_hz = 1.6 * self.target_hz;
        }
    }

    /// The length that sets the resonance.
    pub(crate) fn length_mut(&mut self) -> Option<&mut f64> {
        Some(&mut self.patch_length_m)
    }

    pub(crate) fn growth_per_m(&self) -> Option<f64> {
        Some(1.0 / self.patch_length_m)
    }
}

impl AntennaDesign for PatchConfig {
    fn validate(&self) -> Result<(), String> {
        all_positive(&[
            ("The target frequency", self.target_hz),
            ("The cell size", self.resolution_m),
            ("The thickness of the board", self.substrate_height_m),
            ("The length of the patch", self.patch_length_m),
            ("The width of the patch", self.patch_width_m),
            ("The width of the feed", self.feed_width_m),
            ("The length of the feed", self.feed_length_m),
            ("The highest frequency", self.f_max_hz),
            ("The port impedance", self.z_ref_ohms),
            ("The run time", self.run_duration_s),
        ])?;
        if !(0.0..self.patch_length_m).contains(&self.inset_length_m) {
            return Err("The feed has to end inside the patch: make its inset shorter than the patch".to_owned());
        }
        if self.feed_width_m > self.patch_width_m {
            return Err("The feed is wider than the patch".to_owned());
        }
        valid_board(self.epsilon_r, self.loss_tangent)?;
        copper_surface(self.copper_roughness_m)?;
        if self.band_hz().1 > self.f_max_hz {
            return Err(format!(
                "The patch resonates near {:.2} GHz, so the highest frequency must be {:.1} GHz or more",
                1e-9 * self.estimated_resonance_hz(),
                1e-9 * self.band_hz().1,
            ));
        }
        Ok(())
    }

    /// The antenna in metres, centred across `y`: a finite ground sheet at `z = 0` under a
    /// substrate of the same footprint, the feed and inset patch (up to four sheets) on top, the
    /// matched launch (a resistor and a source sharing the feed's edges), the measurement plane
    /// halfway along the feed, and a far-field box just inside the PML.
    ///
    /// Its labels are in [`AntennaDesign::build`].
    fn build(&self) -> Result<ContinuousScene, String> {
        gpu_common::profile_scope!("PatchConfig::build");
        self.validate()?;
        let h = self.substrate_height_m;
        let (gx, gy) = self.ground_size_m();
        let yc = 0.5 * gy;
        let half = |w: f64| (yc - 0.5 * w, yc + 0.5 * w);
        let feed_y = half(self.feed_width_m);
        let patch_y = half(self.patch_width_m);
        let x0 = self.launch_x_m();
        let px = (x0 + self.feed_length_m, x0 + self.feed_length_m + self.patch_length_m);
        let inset_x = px.0 + self.inset_length_m;

        let mut scene = ContinuousScene::new();
        scene.copper_surface = copper_surface(self.copper_roughness_m)?;
        let substrate = Material::dielectric("Substrate", self.epsilon_r as f32, 0.0, 1.0, [0.16, 0.45, 0.24, 0.45])
            .with_loss_tangent(self.loss_tangent as f32);
        let id = scene.add(substrate, Shape::cuboid([0.0; 3], [gx, gy, h]));
        scene.label(id, "substrate");
        let ground = scene.add(Material::pec(), Shape::sheet_xy(0.0, (0.0, gx), (0.0, gy)));
        scene.label(ground, "ground");
        let sheet = |x, y| Shape::sheet_xy(h, x, y);
        let feed = scene.add(Material::pec(), sheet((x0, inset_x), feed_y));
        let patch = scene.add(Material::pec(), sheet((inset_x, px.1), patch_y));
        scene.label(feed, "feed").label(patch, "patch");
        if self.inset_length_m > 0.0 {
            let flanks = [
                ("patch_flank_neg", (patch_y.0, feed_y.0 - self.inset_gap_m)),
                ("patch_flank_pos", (feed_y.1 + self.inset_gap_m, patch_y.1)),
            ];
            for (label, y) in flanks {
                if y.1 > y.0 {
                    let id = scene.add(Material::pec(), sheet((px.0, inset_x), y));
                    scene.label(id, label);
                }
            }
        }

        // A matched launch: what comes back ends in the resistor of the port
        let launch_gap = Aabb::cuboid([x0, feed_y.0, 0.0], [x0, feed_y.1, h]);
        let launch = scene.add_port(launch_gap, Axis3D::Z, self.z_ref_ohms);
        scene.label(launch, SOURCE_LABEL);
        let port = scene.add_line_port(LinePort::new(Axis3D::X, self.port_x_m(), feed, ground));
        scene.label(port, PORT_LABEL);

        let far_field = scene.add_far_field(FarFieldRegion::Inset(self.ntff_pml_margin), self.far_field_freqs_hz());
        scene.label(far_field, FAR_FIELD_LABEL);
        Ok(scene)
    }

    /// `resolution_m` cells in the substrate, air graded coarser around the board, and PML on
    /// every face. The air is at least a quarter wavelength deep at the lowest far-field
    /// frequency, and the patch's edges get straddling cells by the thirds rule
    /// (@pitfall(PIT-007)).
    fn mesher(&self) -> Mesher {
        Mesher::new(self.f_max_hz)
            .min_frequency(self.far_field_freqs_hz()[0])
            .resolution(self.resolution_m)
            .pml(self.pml_cells)
            .padding(self.air_side_m)
            .padding_axis(Axis3D::Z, self.air_below_m, self.air_above_m)
            .quarter_wave_padding(true)
            .thirds_rule(true)
    }

    fn run_settings(&self) -> AntennaRunSettings {
        let estimate = self.estimated_resonance_hz();
        AntennaRunSettings {
            f_max_hz: self.f_max_hz,
            run_duration_s: self.run_duration_s,
            band_hz: self.band_hz(),
            // The formula is good enough to leave out other modes, such as the ones across the width, which can be
            // matched better
            resonance_range_hz: (0.8 * estimate, 1.2 * estimate),
            expected_resonance_hz: estimate,
        }
    }

    fn plane_names(&self) -> [&'static str; 2] {
        ["E-Plane (XZ, φ=0°/180°)", "H-Plane (YZ, φ=90°/270°)"]
    }
}
