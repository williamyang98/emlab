//! A slot antenna: a narrow slot in a ground plane, about half a wavelength long. It radiates to both sides.
//!
//! ```text
//!  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓  ground below the board
//!  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓┌─┐▓▓▓▓▓▓
//!  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓│ │▓▓▓▓▓▓  stub, with an open end
//!  ▓▓▓▓░░░░░░░░░░░░░░░░░░│ │░░▓▓▓▓  slot
//!  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓│ │▓▓▓▓▓▓  feed, on top of the board
//!  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓│ │▓▓▓▓▓▓
//! ```

use ec_fdtd_3d::{Aabb, ContinuousScene, FarFieldRegion, LinePort, Material, Mesher, Shape};
use gpu_common::primitives::Axis3D;
use rf_math::{C0_SI, ETA_0_SI, MicrostripAnalytics, microstrip_hammerstad_jensen};

use super::evenly_spaced;
use crate::{
    AntennaDesign, AntennaRunSettings, FAR_FIELD_LABEL, PORT_LABEL, SOURCE_LABEL,
    checks::{all_positive, copper_surface, valid_board},
};

const MM: f64 = 1e-3;

/// From the side of the board to the source of the feed.
const LAUNCH_M: f64 = 1.0 * MM;
/// The shortest feed between the source and the slot. The port is in its middle.
const MIN_FEED_M: f64 = 2.0 * MM;
/// The resistance (Ω) of a thin dipole that is half a wavelength long.
const HALF_WAVE_DIPOLE_OHMS: f64 = 73.13;

/// How power gets into the slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SlotFeed {
    /// From one side of the slot to the other in its middle. The ground is then a bare plate in air, so that the antenna can be
    /// compared with a formula.
    Direct,
    /// By a trace that crosses the slot.
    Microstrip(SlotMicrostrip),
}

/// A board with the slot in its ground below, and a trace on top that crosses the slot and ends open behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlotMicrostrip {
    pub epsilon_r: f64,
    pub loss_tangent: f64,
    pub board_thickness_m: f64,
    pub feed_width_m: f64,
    /// From the middle of the slot to the feed. The impedance is highest in the middle, and falls towards the ends.
    pub feed_offset_m: f64,
    /// From the middle of the slot's width to the open end of the trace. It is about a quarter of a wavelength, and
    /// cancels the reactance.
    pub stub_length_m: f64,
}

impl SlotMicrostrip {
    /// For Bluetooth, on FR4 that is 1.6 mm thick.
    pub fn bluetooth() -> Self {
        Self {
            epsilon_r: 4.4,
            loss_tangent: 0.02,
            board_thickness_m: 1.6 * MM,
            feed_width_m: 3.0 * MM,
            feed_offset_m: 17.0 * MM,
            stub_length_m: 17.0 * MM,
        }
    }

    /// The feed as a line over its ground, by formula.
    pub fn feed_line(&self) -> Result<MicrostripAnalytics, String> {
        microstrip_hammerstad_jensen(self.feed_width_m, self.board_thickness_m, self.epsilon_r, 0.0)
    }

    fn validate(&self, slot: &SlotConfig) -> Result<(), String> {
        all_positive(&[
            ("The thickness of the board", self.board_thickness_m),
            ("The width of the feed", self.feed_width_m),
            ("The length of the stub", self.stub_length_m),
        ])?;
        valid_board(self.epsilon_r, self.loss_tangent)?;
        if !self.feed_offset_m.is_finite() || self.feed_offset_m.abs() + 0.5 * self.feed_width_m > 0.5 * slot.slot_length_m {
            return Err("The feed misses the slot: move it closer to the middle".to_owned());
        }
        if self.stub_length_m < 0.5 * slot.slot_width_m {
            return Err("The feed ends before it has crossed the slot: make the stub longer".to_owned());
        }
        if self.stub_length_m > 0.5 * slot.slot_width_m + slot.ground_beside_m {
            return Err("The stub is longer than the ground beside the slot".to_owned());
        }
        if slot.ground_beside_m < LAUNCH_M + MIN_FEED_M {
            return Err(format!(
                "The ground beside the slot must be {} mm or more, for the feed",
                (LAUNCH_M + MIN_FEED_M) / MM
            ));
        }
        Ok(())
    }
}

/// A slot in the middle of a ground plane, and how it is simulated. The slot lies along `x`, and the ground at `z = 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotConfig {
    /// What the antenna is meant for. S11 is given around it, and the far field is recorded near it.
    pub target_hz: f64,
    /// It sets the resonance: a longer slot resonates lower.
    pub slot_length_m: f64,
    pub slot_width_m: f64,
    pub feed: SlotFeed,
    /// Ground past each end of the slot.
    pub ground_past_ends_m: f64,
    /// Ground on both sides of the slot.
    pub ground_beside_m: f64,
    /// Roughness of the copper (metres): Rz, as in data sheets of foils. 0 is smooth copper, which still has a loss from its
    /// skin effect. `None` is copper without any loss.
    pub copper_roughness_m: Option<f64>,

    /// Largest cells in the board, or around a bare plate.
    pub resolution_m: f64,
    pub pml_cells: usize,
    /// Cells between the absorbing layer and the far-field box.
    pub ntff_pml_margin: usize,
    pub z_ref_ohms: f64,
    pub f_max_hz: f64,
    /// Simulated time a run covers (seconds). If it is too short, the antenna still rings at the end.
    pub run_duration_s: f64,
}

impl Default for SlotConfig {
    fn default() -> Self {
        Self::bluetooth()
    }
}

impl SlotConfig {
    /// For Bluetooth, in the ground of a board of FR4.
    pub fn bluetooth() -> Self {
        Self {
            target_hz: 2.44e9,
            slot_length_m: 45.5 * MM,
            slot_width_m: 2.0 * MM,
            feed: SlotFeed::Microstrip(SlotMicrostrip::bluetooth()),
            ground_past_ends_m: 10.0 * MM,
            ground_beside_m: 24.0 * MM,
            copper_roughness_m: Some(5.0e-6),
            resolution_m: 0.8 * MM,
            pml_cells: 8,
            ntff_pml_margin: 2,
            z_ref_ohms: 50.0,
            f_max_hz: 4.0e9,
            run_duration_s: 4.0e-9,
        }
    }

    /// Half a wavelength at 10 GHz in a bare plate of 27 × 18.5 mm, which has a formula.
    pub fn bare_plate_10ghz() -> Self {
        Self {
            target_hz: 10.0e9,
            slot_length_m: 15.0 * MM,
            slot_width_m: 0.5 * MM,
            feed: SlotFeed::Direct,
            ground_past_ends_m: 6.0 * MM,
            ground_beside_m: 9.0 * MM,
            copper_roughness_m: None,
            resolution_m: 0.5 * MM,
            pml_cells: 8,
            ntff_pml_margin: 2,
            z_ref_ohms: 500.0,
            f_max_hz: 16.0e9,
            run_duration_s: 1.0e-9,
        }
    }

    /// Changes the target, and with it the highest frequency and the time of a run, which so keep their number of periods.
    /// The antenna stays as it is.
    pub fn set_target_hz(&mut self, target_hz: f64) {
        let ratio = target_hz / self.target_hz;
        self.target_hz = target_hz;
        self.f_max_hz *= ratio;
        self.run_duration_s /= ratio;
    }

    /// Where the slot would resonate in an endless, thin plate in air, by half a wavelength. A board lowers it.
    pub fn half_wave_hz(&self) -> f64 {
        C0_SI / (2.0 * self.slot_length_m)
    }

    /// What a thin slot has in its middle at the resonance, in an endless plate in air.
    ///
    /// Reference: H. G. Booker, "Slot aerials and their relation to complementary wire aerials (Babinet's principle)",
    /// *Journal of the IEE*, 1946.
    pub fn booker_resistance_ohms() -> f64 {
        ETA_0_SI * ETA_0_SI / (4.0 * HALF_WAVE_DIPOLE_OHMS)
    }

    /// The ground along `x` and `y`. A board is as large.
    pub fn ground_size_m(&self) -> (f64, f64) {
        (self.slot_length_m + 2.0 * self.ground_past_ends_m, self.slot_width_m + 2.0 * self.ground_beside_m)
    }

    /// The middle of the slot along `x` and `y`.
    pub fn slot_center_m(&self) -> [f64; 2] {
        let (x, y) = self.ground_size_m();
        [0.5 * x, 0.5 * y]
    }

    /// The frequencies S11 is given for.
    pub fn band_hz(&self) -> (f64, f64) {
        (0.6 * self.target_hz, 1.4 * self.target_hz)
    }

    /// 17 far-field frequencies within 25 % of [`Self::target_hz`].
    pub fn far_field_freqs_hz(&self) -> Vec<f64> {
        evenly_spaced(0.75 * self.target_hz, 1.25 * self.target_hz, 17)
    }

    /// The middle of the port: in the slot, or halfway along the trace up to it, in the middle of the board.
    pub fn port_center_m(&self) -> [f64; 3] {
        let [x, y] = self.slot_center_m();
        match &self.feed {
            SlotFeed::Direct => [x, y, 0.0],
            SlotFeed::Microstrip(line) => {
                [x + line.feed_offset_m, 0.5 * (LAUNCH_M + self.ground_beside_m), 0.5 * line.board_thickness_m]
            }
        }
    }

    /// The length that sets the resonance.
    pub(crate) fn length_mut(&mut self) -> Option<&mut f64> {
        Some(&mut self.slot_length_m)
    }

    pub(crate) fn growth_per_m(&self) -> Option<f64> {
        Some(1.0 / self.slot_length_m)
    }
}

impl AntennaDesign for SlotConfig {
    fn validate(&self) -> Result<(), String> {
        all_positive(&[
            ("The target frequency", self.target_hz),
            ("The length of the slot", self.slot_length_m),
            ("The width of the slot", self.slot_width_m),
            ("The ground past the ends of the slot", self.ground_past_ends_m),
            ("The ground beside the slot", self.ground_beside_m),
            ("The cell size", self.resolution_m),
            ("The port impedance", self.z_ref_ohms),
            ("The highest frequency", self.f_max_hz),
            ("The run time", self.run_duration_s),
        ])?;
        copper_surface(self.copper_roughness_m)?;
        if self.slot_width_m >= self.slot_length_m {
            return Err("The slot is wider than it is long".to_owned());
        }
        if let SlotFeed::Microstrip(line) = &self.feed {
            line.validate(self)?;
        }
        if self.band_hz().1 > self.f_max_hz {
            return Err(format!("The highest frequency must be {:.1} GHz or more for this target", 1e-9 * self.band_hz().1));
        }
        Ok(())
    }

    /// The antenna in metres. The ground is a sheet with the slot cut out of it. Either a port in the slot drives it, or a
    /// trace on top of a board that has a matched source at its start, and the port halfway to the slot.
    ///
    /// Its labels are in [`AntennaDesign::build`].
    fn build(&self) -> Result<ContinuousScene, String> {
        gpu_common::profile_scope!("SlotConfig::build");
        self.validate()?;
        let (width, height) = self.ground_size_m();
        let [xc, yc] = self.slot_center_m();
        let around = |middle: f64, size: f64| (middle - 0.5 * size, middle + 0.5 * size);
        let (slot_x, slot_y) = (around(xc, self.slot_length_m), around(yc, self.slot_width_m));

        let mut scene = ContinuousScene::new();
        scene.copper_surface = copper_surface(self.copper_roughness_m)?;
        if let SlotFeed::Microstrip(line) = &self.feed {
            let board = Material::dielectric("Board", line.epsilon_r as f32, 0.0, 1.0, [0.16, 0.45, 0.24, 0.45])
                .with_loss_tangent(line.loss_tangent as f32);
            let id = scene.add(board, Shape::cuboid([0.0; 3], [width, height, line.board_thickness_m]));
            scene.label(id, "substrate");
        }
        let ground = scene.add(Material::pec(), Shape::sheet_xy(0.0, (0.0, width), (0.0, height)));
        let slot = scene.remove_from(Material::pec(), Shape::sheet_xy(0.0, slot_x, slot_y));
        scene.label(ground, "ground").label(slot, "slot");

        match &self.feed {
            SlotFeed::Direct => {
                let gap = Aabb::cuboid([xc, slot_y.0, 0.0], [xc, slot_y.1, 0.0]);
                let port = scene.add_port(gap, Axis3D::Y, self.z_ref_ohms);
                scene.label(port, PORT_LABEL);
            }
            SlotFeed::Microstrip(line) => {
                let (h, x) = (line.board_thickness_m, around(xc + line.feed_offset_m, line.feed_width_m));
                let trace = Shape::sheet_xy(h, x, (LAUNCH_M, yc + line.stub_length_m));
                let feed = scene.add(Material::pec(), trace);
                scene.label(feed, "feed");
                // What comes back ends in the resistor of the port
                let launch = Aabb::cuboid([x.0, LAUNCH_M, 0.0], [x.1, LAUNCH_M, h]);
                let source = scene.add_port(launch, Axis3D::Z, self.z_ref_ohms);
                scene.label(source, SOURCE_LABEL);
                let port = scene.add_line_port(LinePort::new(Axis3D::Y, self.port_center_m()[1], feed, ground));
                scene.label(port, PORT_LABEL);
            }
        }
        let far_field = scene.add_far_field(FarFieldRegion::Inset(self.ntff_pml_margin), self.far_field_freqs_hz());
        scene.label(far_field, FAR_FIELD_LABEL);
        Ok(scene)
    }

    /// Cells of `resolution_m` or less in the board, and air around it that is at least a quarter wavelength deep at the
    /// lowest far-field frequency. The edges of the copper get cells by the thirds rule (@pitfall(PIT-007)).
    fn mesher(&self) -> Mesher {
        Mesher::new(self.f_max_hz)
            .min_frequency(self.far_field_freqs_hz()[0])
            .resolution(self.resolution_m)
            .pml(self.pml_cells)
            .quarter_wave_padding(true)
            .thirds_rule(true)
    }

    fn run_settings(&self) -> AntennaRunSettings {
        AntennaRunSettings {
            f_max_hz: self.f_max_hz,
            run_duration_s: self.run_duration_s,
            band_hz: self.band_hz(),
            resonance_range_hz: self.band_hz(),
            expected_resonance_hz: self.target_hz,
        }
    }

    fn plane_names(&self) -> [&'static str; 2] {
        ["Along the slot, H-Plane (XZ, φ=0°/180°)", "Across the slot, E-Plane (YZ, φ=90°/270°)"]
    }
}
