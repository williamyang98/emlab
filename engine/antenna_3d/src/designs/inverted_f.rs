//! An inverted-F antenna at the end of a board: an arm along the edge of the ground, which one leg connects to the ground
//! and another feeds.
//!
//! ```text
//!  end of the board ──────────────────────────────────
//!   ┌──────────────────────────────────────┐
//!   │  ┌───────┐ ┌─────────────────────────┘   arm
//!   │  │       │ │
//!   │  │       │ │ ◄─ feed, over a gap in the ground on top
//!  ▓▓▓▓▓▓▓▓▓▓░░└─┘░░▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓  ground
//!   ▲ leg to the ground
//! ```
//!
//! The arm can also be folded, which takes less of the board: see [`MeanderedArm`].

use ec_fdtd_3d::{Aabb, ContinuousScene, FarFieldRegion, Material, Mesher, Shape};
use gpu_common::primitives::Axis3D;

use super::evenly_spaced;
use crate::{
    AntennaDesign, AntennaRunSettings, FAR_FIELD_LABEL, PORT_LABEL,
    checks::{all_positive, copper_surface, valid_board},
};

const MM: f64 = 1e-3;

/// How far the legs reach over the edge of the ground. The port is there, between the feed and the ground below it.
const OVERLAP_M: f64 = 1.0 * MM;
/// How far the gap for the feed cuts into the ground on top.
const FEED_GAP_DEPTH_M: f64 = 4.0 * MM;
/// More folds than any board has room for.
pub const MAX_FOLDS: usize = 20;

/// A rectangle of copper on top of the board: along the edge of the ground from the outer side of the leg that is
/// connected to it, and away from that edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopperRect {
    pub label: &'static str,
    pub along_m: (f64, f64),
    pub away_m: (f64, f64),
}

/// The copper of the antenna.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InvertedFShape {
    /// With a straight arm and straight legs, to be given any size.
    Straight(StraightArm),
    /// With an arm that is folded up and down, so that it takes less of the board. To be given any size.
    Meandered(MeanderedArm),
    /// The one that Texas Instruments published and measured, for 2.4 GHz on a board of 1 mm. Its sizes are fixed.
    TiSwru120,
}

/// A straight arm with two straight legs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StraightArm {
    /// From the outer side of the leg to the ground to the open end. A longer arm resonates lower.
    pub arm_length_m: f64,
    pub arm_width_m: f64,
    /// From the edge of the ground to the far side of the arm. Higher is a wider band.
    pub height_m: f64,
    pub ground_leg_width_m: f64,
    /// Between the two legs. It sets the impedance.
    pub leg_gap_m: f64,
    pub feed_width_m: f64,
    /// Between the feed and the ground on top, on both sides.
    pub feed_clearance_m: f64,
}

impl StraightArm {
    /// For Bluetooth, on the board of [`InvertedFConfig::bluetooth`].
    pub fn bluetooth() -> Self {
        Self {
            arm_length_m: 21.0 * MM,
            arm_width_m: 1.5 * MM,
            height_m: 7.0 * MM,
            ground_leg_width_m: 1.5 * MM,
            leg_gap_m: 3.5 * MM,
            feed_width_m: 1.0 * MM,
            feed_clearance_m: 0.5 * MM,
        }
    }

    /// The sides of the feed, from the outer side of the other leg.
    fn feed_m(&self) -> (f64, f64) {
        let start = self.ground_leg_width_m + self.leg_gap_m;
        (start, start + self.feed_width_m)
    }
}

/// An arm that is folded towards the ground and back, with two straight legs.
///
/// ```text
///   ┌──────────┐    ┌─────┐    ┌─────┐
///   │ ┌───┐ ┌┐ │    │ ┌─┐ │    │ ┌─┐ │
///   │ │   │ ││ └────┘ │ │ └────┘ │ │ │   two folds
///   │ │   │ │                        │ │   tip
///  ▓▓▓▓▓▓░└─┘░▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓   ground
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanderedArm {
    /// Of the trace, in all parts of the arm.
    pub arm_width_m: f64,
    /// From the edge of the ground to the far side of the arm. Higher is a wider band.
    pub height_m: f64,
    pub ground_leg_width_m: f64,
    /// Between the two legs. It sets the impedance.
    pub leg_gap_m: f64,
    pub feed_width_m: f64,
    /// Between the feed and the ground on top, on both sides.
    pub feed_clearance_m: f64,
    /// From the outer side of the leg to the ground to the far side of the trace that goes down into the first fold.
    pub first_run_m: f64,
    pub folds: usize,
    /// How far a fold goes down, from the underside of the arm. Deeper folds make the arm longer, so it resonates lower.
    pub fold_depth_m: f64,
    /// Between the trace that goes down and the one that comes up again.
    pub fold_gap_m: f64,
    /// Of each run at the far side after a fold, with the traces at its ends.
    pub top_run_m: f64,
    /// The open end, which goes down from the last run. From the underside of the arm.
    pub tip_length_m: f64,
}

impl MeanderedArm {
    /// For Bluetooth, on the board of [`InvertedFConfig::meandered_bluetooth`].
    pub fn bluetooth() -> Self {
        Self {
            arm_width_m: 0.5 * MM,
            height_m: 6.0 * MM,
            ground_leg_width_m: 1.0 * MM,
            leg_gap_m: 1.3 * MM,
            feed_width_m: 0.5 * MM,
            feed_clearance_m: 0.3 * MM,
            first_run_m: 4.8 * MM,
            folds: 2,
            fold_depth_m: 3.0 * MM,
            fold_gap_m: 1.5 * MM,
            top_run_m: 2.0 * MM,
            tip_length_m: 4.5 * MM,
        }
    }

    /// The one that Texas Instruments published and measured on a USB stick: Table 1 of application note AN043
    /// (SWRA117D), "Small Size 2.4 GHz PCB antenna". The names of the sizes in the comments are theirs.
    pub fn ti_an043() -> Self {
        Self {
            arm_width_m: 0.5 * MM, // W2
            height_m: 4.9 * MM, // L6 - D4 + W2
            ground_leg_width_m: 0.9 * MM, // W1
            leg_gap_m: 1.4 * MM, // D5
            feed_width_m: 0.5 * MM, // W2
            feed_clearance_m: 0.3 * MM,
            first_run_m: 5.0 * MM, // L3
            folds: 2,
            fold_depth_m: 2.64 * MM, // L4
            fold_gap_m: 2.0 * MM, // L5
            top_run_m: 2.7 * MM, // L2
            tip_length_m: 3.94 * MM, // L1
        }
    }

    fn feed_m(&self) -> (f64, f64) {
        let start = self.ground_leg_width_m + self.leg_gap_m;
        (start, start + self.feed_width_m)
    }

    fn length_m(&self) -> f64 {
        self.first_run_m + self.folds as f64 * (self.fold_gap_m + self.top_run_m)
    }

    fn copper(&self) -> Vec<CopperRect> {
        let (width, top) = (self.arm_width_m, self.height_m);
        let underside = top - width;
        let bottom = underside - self.fold_depth_m;
        let rect = |label, along_m, away_m| CopperRect { label, along_m, away_m };
        let mut copper = vec![
            rect("arm", (0.0, self.first_run_m), (underside, top)),
            rect("ground_leg", (0.0, self.ground_leg_width_m), (-OVERLAP_M, underside)),
            rect("feed", self.feed_m(), (-OVERLAP_M, underside)),
        ];
        let mut end = self.first_run_m;
        for _ in 0..self.folds {
            let up = end + self.fold_gap_m;
            copper.extend([
                rect("fold_down", (end - width, end), (bottom, underside)),
                rect("fold", (end, up), (bottom, bottom + width)),
                rect("fold_up", (up, up + width), (bottom, underside)),
                rect("run", (up, up + self.top_run_m), (underside, top)),
            ]);
            end = up + self.top_run_m;
        }
        copper.push(rect("tip", (end - width, end), (underside - self.tip_length_m, underside)));
        copper
    }

    fn validate(&self) -> Result<(), String> {
        all_positive(&[
            ("The width of the arm", self.arm_width_m),
            ("The height of the antenna", self.height_m),
            ("The width of the ground leg", self.ground_leg_width_m),
            ("The gap between the legs", self.leg_gap_m),
            ("The width of the feed", self.feed_width_m),
            ("The clearance of the feed", self.feed_clearance_m),
            ("The first run", self.first_run_m),
            ("The depth of the folds", self.fold_depth_m),
            ("The gap of the folds", self.fold_gap_m),
            ("The runs after the folds", self.top_run_m),
            ("The length of the tip", self.tip_length_m),
        ])?;
        valid_feed(self.feed_clearance_m, self.leg_gap_m)?;
        if !(1..=MAX_FOLDS).contains(&self.folds) {
            return Err(format!("The arm must have 1 to {MAX_FOLDS} folds"));
        }
        if self.feed_m().1 >= self.first_run_m - self.arm_width_m {
            return Err("The first fold starts before the feed".to_owned());
        }
        if self.fold_depth_m <= self.arm_width_m {
            return Err("The folds are less deep than the arm is wide".to_owned());
        }
        if self.top_run_m <= 2.0 * self.arm_width_m {
            return Err("The runs after the folds are too short for the traces at their ends".to_owned());
        }
        if self.arm_width_m + self.fold_depth_m.max(self.tip_length_m) >= self.height_m {
            return Err("The arm reaches down to the ground".to_owned());
        }
        Ok(())
    }
}

/// A leg to the ground needs ground next to the gap for the feed.
fn valid_feed(clearance_m: f64, leg_gap_m: f64) -> Result<(), String> {
    if clearance_m > leg_gap_m {
        return Err("The clearance of the feed is larger than the gap between the legs, so the ground leg has no ground to connect to".to_owned());
    }
    Ok(())
}

impl InvertedFShape {
    /// How long the trace of the arm is if it is unfolded.
    pub fn arm_length_m(&self) -> f64 {
        match self {
            Self::Meandered(arm) => arm.length_m() + 2.0 * arm.folds as f64 * arm.fold_depth_m + arm.tip_length_m,
            Self::Straight(_) | Self::TiSwru120 => self.length_m(),
        }
    }

    /// From the outer side of the leg to the ground to the open end of the arm.
    pub fn length_m(&self) -> f64 {
        match self {
            Self::Straight(arm) => arm.arm_length_m,
            Self::Meandered(arm) => arm.length_m(),
            Self::TiSwru120 => 25.58 * MM,
        }
    }

    /// From the edge of the ground to the far side of the arm.
    pub fn height_m(&self) -> f64 {
        match self {
            Self::Straight(arm) => arm.height_m,
            Self::Meandered(arm) => arm.height_m,
            Self::TiSwru120 => 6.91 * MM,
        }
    }

    /// The sides of the feed where it crosses the edge of the ground.
    pub fn feed_m(&self) -> (f64, f64) {
        match self {
            Self::Straight(arm) => arm.feed_m(),
            Self::Meandered(arm) => arm.feed_m(),
            Self::TiSwru120 => (10.63 * MM, 11.09 * MM),
        }
    }

    /// The sides of the gap in the ground on top, for the feed.
    pub fn ground_gap_m(&self) -> (f64, f64) {
        let clearance_m = match self {
            Self::Straight(arm) => arm.feed_clearance_m,
            Self::Meandered(arm) => arm.feed_clearance_m,
            Self::TiSwru120 => return (10.18 * MM, 12.03 * MM),
        };
        let (left, right) = self.feed_m();
        (left - clearance_m, right + clearance_m)
    }

    /// All copper of the antenna. The legs reach over the edge of the ground.
    pub fn copper(&self) -> Vec<CopperRect> {
        match self {
            Self::Straight(arm) => {
                let underside = arm.height_m - arm.arm_width_m;
                let rect = |label, along_m, away_m| CopperRect { label, along_m, away_m };
                vec![
                    rect("arm", (0.0, arm.arm_length_m), (underside, arm.height_m)),
                    rect("ground_leg", (0.0, arm.ground_leg_width_m), (-OVERLAP_M, underside)),
                    rect("feed", arm.feed_m(), (-OVERLAP_M, underside)),
                ]
            }
            Self::Meandered(arm) => arm.copper(),
            Self::TiSwru120 => ti_swru120(),
        }
    }

    fn validate(&self) -> Result<(), String> {
        let arm = match self {
            Self::Straight(arm) => arm,
            Self::Meandered(arm) => return arm.validate(),
            Self::TiSwru120 => return Ok(()),
        };
        all_positive(&[
            ("The length of the arm", arm.arm_length_m),
            ("The width of the arm", arm.arm_width_m),
            ("The height of the antenna", arm.height_m),
            ("The width of the ground leg", arm.ground_leg_width_m),
            ("The gap between the legs", arm.leg_gap_m),
            ("The width of the feed", arm.feed_width_m),
            ("The clearance of the feed", arm.feed_clearance_m),
        ])?;
        if arm.arm_width_m >= arm.height_m {
            return Err("The arm is wider than the antenna is high".to_owned());
        }
        valid_feed(arm.feed_clearance_m, arm.leg_gap_m)?;
        if arm.feed_m().1 > arm.arm_length_m {
            return Err("The arm ends before the feed".to_owned());
        }
        Ok(())
    }
}

/// Table 1-1 and Figure 1-1 of Texas Instruments' application report SWRU120D, "2.4-GHz Inverted F Antenna". The names of
/// the sizes are theirs.
fn ti_swru120() -> Vec<CopperRect> {
    let (h1, h2, h3, h4, h5, h6, h7) = (5.70, 0.74, 1.29, 2.21, 0.66, 1.21, 0.80);
    let (l1, l2, l3, l4, l5, l7, l8, w1, w2) = (25.58, 16.40, 2.18, 4.80, 1.00, 3.20, 0.45, 1.21, 0.46);
    let top = h1 + w1;
    // The bar along the ground, the block that the feed ends in, and the stub between that and the arm
    let bar = (h2, h2 + h3);
    let block = (bar.1 + h5, bar.1 + h5 + h6);
    let (block_left, block_right) = (l3 + l4, l3 + l4 + l7);
    let feed = (block_right + l8, block_right + l8 + w2);
    let rect = |label, along: (f64, f64), away: (f64, f64)| CopperRect {
        label,
        along_m: (along.0 * MM, along.1 * MM),
        away_m: (away.0 * MM, away.1 * MM),
    };
    vec![
        rect("arm", (0.0, l1), (h1, top)),
        rect("arm_start", (0.0, l1 - l2), (top - h4, h1)),
        rect("side", (0.0, l3), (bar.1, top - h4)),
        rect("bar", (0.0, block_right), bar),
        rect("stub", (l3 + l4 + l5, l1 - l2), (block.1, block.1 + h7)),
        rect("feed_block", (block_left, block_right), block),
        // The original has a slanted piece instead of this corner, whose size isn't in the table
        rect("feed_bend", (block_right, feed.1), (block.0, block.0 + w2)),
        rect("feed", feed, (-OVERLAP_M / MM, block.0)),
        // In the original two tabs with 0.8 mm between them, whose sizes aren't in the table either
        rect("ground_leg", (block_left, block_right), (-OVERLAP_M / MM, h2)),
    ]
}

/// An inverted-F at the end of a board that has ground on both sides, and how it is simulated. The antenna needs its
/// ground: a board of another size changes the match and the resonance.
#[derive(Clone, Debug, PartialEq)]
pub struct InvertedFConfig {
    pub shape: InvertedFShape,
    /// What the antenna is meant for. S11 is given around it, and the far field is recorded near it.
    pub target_hz: f64,

    /// Of the board.
    pub epsilon_r: f64,
    pub loss_tangent: f64,
    /// Roughness of the copper (metres): Rz, as in data sheets of foils. 0 is smooth copper, which still has a loss from its
    /// skin effect. `None` is copper without any loss.
    pub copper_roughness_m: Option<f64>,
    pub board_thickness_m: f64,
    /// Along the arm.
    pub board_width_m: f64,
    /// The rest of the board up to the antenna. The ground fills all of it.
    pub ground_length_m: f64,
    /// Between the side of the board and the leg to the ground.
    pub side_gap_m: f64,
    /// Between the arm and the end of the board.
    pub end_gap_m: f64,

    /// Largest cells on the board.
    pub resolution_m: f64,
    /// Width of the cells that hold an edge of the copper. Narrow copper and narrow gaps get smaller ones. The
    /// smallest cells set the time step.
    pub edge_cell_m: f64,
    pub pml_cells: usize,
    /// Cells between the absorbing layer and the far-field box.
    pub ntff_pml_margin: usize,
    pub z_ref_ohms: f64,
    pub f_max_hz: f64,
    /// Simulated time a run covers (seconds). If it is too short, the antenna still rings at the end.
    pub run_duration_s: f64,
}

impl Default for InvertedFConfig {
    fn default() -> Self {
        Self::bluetooth()
    }
}

impl InvertedFConfig {
    /// A straight one for Bluetooth, on a board of FR4 that is 1.6 mm thick and 35 mm wide.
    pub fn bluetooth() -> Self {
        Self {
            shape: InvertedFShape::Straight(StraightArm::bluetooth()),
            target_hz: 2.44e9,
            epsilon_r: 4.4,
            loss_tangent: 0.02,
            copper_roughness_m: Some(5.0e-6),
            board_thickness_m: 1.6 * MM,
            board_width_m: 35.0 * MM,
            ground_length_m: 50.0 * MM,
            side_gap_m: 2.0 * MM,
            end_gap_m: 1.0 * MM,
            resolution_m: 0.8 * MM,
            edge_cell_m: 0.2 * MM,
            pml_cells: 8,
            ntff_pml_margin: 2,
            z_ref_ohms: 50.0,
            f_max_hz: 4.0e9,
            run_duration_s: 3.0e-9,
        }
    }

    /// A meandered one for Bluetooth, on a board of FR4 that is 1.6 mm thick and 20 mm wide. It takes about half the
    /// space of [`Self::bluetooth`], has a narrower band and turns more of its power into heat.
    pub fn meandered_bluetooth() -> Self {
        Self {
            shape: InvertedFShape::Meandered(MeanderedArm::bluetooth()),
            board_width_m: 20.0 * MM,
            side_gap_m: 1.0 * MM,
            run_duration_s: 4.0e-9,
            ..Self::bluetooth()
        }
    }

    /// The published antenna on the board it was measured on. What is known about that board is in
    /// `data/measured/ti_inverted_f`.
    pub fn ti_cc2430db() -> Self {
        Self {
            shape: InvertedFShape::TiSwru120,
            board_thickness_m: 1.0 * MM,
            board_width_m: 47.8 * MM,
            ground_length_m: 89.8 * MM,
            side_gap_m: 2.6 * MM,
            end_gap_m: 0.61 * MM,
            ..Self::bluetooth()
        }
    }

    /// The meandered antenna of TI on its USB stick, as it was measured. What is known about that board is in
    /// `data/measured/ti_meandered_inverted_f`.
    pub fn ti_cc2511_dongle() -> Self {
        Self {
            shape: InvertedFShape::Meandered(MeanderedArm::ti_an043()),
            board_thickness_m: 1.0 * MM,
            board_width_m: 15.2 * MM,
            ground_length_m: 49.8 * MM,
            side_gap_m: 0.5 * MM,
            end_gap_m: 0.3 * MM,
            run_duration_s: 5.0e-9,
            ..Self::bluetooth()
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

    /// From the ground's far end to the end of the board with the antenna.
    pub fn board_length_m(&self) -> f64 {
        self.ground_length_m + self.shape.height_m() + self.end_gap_m
    }

    /// The frequencies S11 is given for.
    pub fn band_hz(&self) -> (f64, f64) {
        (0.7 * self.target_hz, 1.4 * self.target_hz)
    }

    /// 17 far-field frequencies within 20 % of [`Self::target_hz`].
    pub fn far_field_freqs_hz(&self) -> Vec<f64> {
        evenly_spaced(0.8 * self.target_hz, 1.2 * self.target_hz, 17)
    }

    /// The middle of the port, halfway up the board.
    pub fn port_center_m(&self) -> [f64; 3] {
        let (left, right) = self.shape.feed_m();
        [
            self.side_gap_m + 0.5 * (left + right),
            self.ground_length_m - OVERLAP_M,
            0.5 * self.board_thickness_m,
        ]
    }

    /// The length that sets the resonance. An arm with folds gets longer by deeper ones.
    pub(crate) fn length_mut(&mut self) -> Option<&mut f64> {
        match &mut self.shape {
            InvertedFShape::Straight(arm) => Some(&mut arm.arm_length_m),
            InvertedFShape::Meandered(arm) => Some(&mut arm.fold_depth_m),
            InvertedFShape::TiSwru120 => None,
        }
    }

    pub(crate) fn growth_per_m(&self) -> Option<f64> {
        match &self.shape {
            InvertedFShape::Straight(arm) => Some(1.0 / arm.arm_length_m),
            // A fold that is deeper is longer on the way down and on the way up
            InvertedFShape::Meandered(arm) => Some(2.0 * arm.folds as f64 / self.shape.arm_length_m()),
            InvertedFShape::TiSwru120 => None,
        }
    }
}

impl AntennaDesign for InvertedFConfig {
    fn validate(&self) -> Result<(), String> {
        all_positive(&[
            ("The target frequency", self.target_hz),
            ("The thickness of the board", self.board_thickness_m),
            ("The width of the board", self.board_width_m),
            ("The length of the ground", self.ground_length_m),
            ("The gap at the side of the board", self.side_gap_m),
            ("The gap at the end of the board", self.end_gap_m),
            ("The cell size", self.resolution_m),
            ("The cell size at edges", self.edge_cell_m),
            ("The port impedance", self.z_ref_ohms),
            ("The highest frequency", self.f_max_hz),
            ("The run time", self.run_duration_s),
        ])?;
        self.shape.validate()?;
        valid_board(self.epsilon_r, self.loss_tangent)?;
        copper_surface(self.copper_roughness_m)?;
        if self.band_hz().1 > self.f_max_hz {
            return Err(format!("The highest frequency must be {:.1} GHz or more for this target", 1e-9 * self.band_hz().1));
        }
        if self.side_gap_m + self.shape.length_m() > self.board_width_m {
            return Err("The antenna is longer than the board is wide".to_owned());
        }
        if self.ground_length_m <= FEED_GAP_DEPTH_M {
            return Err(format!("The ground must be longer than {} mm, for the gap of the feed", FEED_GAP_DEPTH_M / MM));
        }
        Ok(())
    }

    /// The antenna in metres, with the arm along `x` and its end of the board at the largest `y`. The ground is a sheet
    /// below the board at `z = 0` and one on top, connected along their edge near the antenna. A port between the feed
    /// and the ground below drives the antenna, 1 mm into the ground.
    ///
    /// Its labels are in [`AntennaDesign::build`].
    fn build(&self) -> Result<ContinuousScene, String> {
        gpu_common::profile_scope!("InvertedFConfig::build");
        self.validate()?;
        let (width, edge, h) = (self.board_width_m, self.ground_length_m, self.board_thickness_m);
        let on_board = |(from, to): (f64, f64)| (self.side_gap_m + from, self.side_gap_m + to);
        let (gap_left, gap_right) = on_board(self.shape.ground_gap_m());

        let mut scene = ContinuousScene::new();
        scene.copper_surface = copper_surface(self.copper_roughness_m)?;
        let board = Material::dielectric("Board", self.epsilon_r as f32, 0.0, 1.0, [0.16, 0.45, 0.24, 0.45])
            .with_loss_tangent(self.loss_tangent as f32);
        let id = scene.add(board, Shape::cuboid([0.0; 3], [width, self.board_length_m(), h]));
        scene.label(id, "substrate");
        let id = scene.add(Material::pec(), Shape::sheet_xy(0.0, (0.0, width), (0.0, edge)));
        scene.label(id, "ground");

        let gap_end = edge - FEED_GAP_DEPTH_M;
        for (label, x, end) in [
            ("ground_top_left", (0.0, gap_left), edge),
            ("ground_top_feed", (gap_left, gap_right), gap_end),
            ("ground_top_right", (gap_right, width), edge),
        ] {
            let id = scene.add(Material::pec(), Shape::sheet_xy(h, x, (0.0, end)));
            scene.label(id, label);
            let vias = scene.add_short(Aabb::cuboid([x.0, end, 0.0], [x.1, end, h]), Axis3D::Z);
            scene.label(vias, format!("{label}_vias"));
        }
        for rect in self.shape.copper() {
            let away = (edge + rect.away_m.0, edge + rect.away_m.1);
            let id = scene.add(Material::pec(), Shape::sheet_xy(h, on_board(rect.along_m), away));
            scene.label(id, rect.label);
        }

        let (left, right) = on_board(self.shape.feed_m());
        let at = edge - OVERLAP_M;
        let port = scene.add_port(Aabb::cuboid([left, at, 0.0], [right, at, h]), Axis3D::Z, self.z_ref_ohms);
        scene.label(port, PORT_LABEL);
        let far_field = scene.add_far_field(FarFieldRegion::Inset(self.ntff_pml_margin), self.far_field_freqs_hz());
        scene.label(far_field, FAR_FIELD_LABEL);
        Ok(scene)
    }

    /// Cells of `resolution_m` or less on the board, and air around it that is at least a quarter wavelength deep at the
    /// lowest far-field frequency. The edges of the copper get cells by the thirds rule (@pitfall(PIT-007)).
    fn mesher(&self) -> Mesher {
        Mesher::new(self.f_max_hz)
            .min_frequency(self.far_field_freqs_hz()[0])
            .resolution(self.resolution_m)
            .min_cell(0.1 * self.edge_cell_m)
            .pml(self.pml_cells)
            .quarter_wave_padding(true)
            .thirds_rule(true)
            .thirds_edge(self.edge_cell_m)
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
        ["Along the arm (XZ, φ=0°/180°)", "Along the board (YZ, φ=90°/270°)"]
    }
}
