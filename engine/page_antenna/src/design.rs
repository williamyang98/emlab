//! What the page edits: one antenna of each kind, and which of them is shown.

use antenna_3d::{AntennaConfig, AntennaDesign as _, InvertedFConfig, InvertedFShape, MeanderedArm, PatchConfig, SlotConfig, SlotFeed, SlotMicrostrip, StraightArm};
use pcb_stackup::LengthUnit;
use phased_array_3d::{ArrayTaper, PhasedArrayConfig};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AntennaKind {
    Patch,
    #[default]
    InvertedF,
    Slot,
    Array,
}

impl AntennaKind {
    pub fn of(config: &AntennaConfig) -> Self {
        match config {
            AntennaConfig::Patch(_) => Self::Patch,
            AntennaConfig::InvertedF(_) => Self::InvertedF,
            AntennaConfig::Slot(_) => Self::Slot,
        }
    }

    pub const ALL: [Self; 4] = [Self::InvertedF, Self::Patch, Self::Slot, Self::Array];

    pub fn name(self) -> &'static str {
        match self {
            Self::Patch => "Patch",
            Self::InvertedF => "Inverted-F",
            Self::Slot => "Slot",
            Self::Array => "Phased array",
        }
    }

    pub fn about(self) -> &'static str {
        match self {
            Self::Patch => "A rectangle over a ground plane. It radiates away from the board, in a narrow band",
            Self::InvertedF => "A trace at the end of a board, such as for Bluetooth. It is small, and radiates all around",
            Self::Slot => "A slot in the ground of a board, which a trace on the other side crosses. It radiates to both sides",
            Self::Array => "A grid of patches, whose beam is steered by the phase of each",
        }
    }
}

/// An antenna of each kind, so that picking another kind loses nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct AntennaDesign {
    pub kind: AntennaKind,
    pub patch: PatchConfig,
    pub inverted_f: InvertedFConfig,
    /// The sizes of the straight inverted-F while another shape is picked.
    pub straight_arm: StraightArm,
    pub meandered_arm: MeanderedArm,
    pub slot: SlotConfig,
    pub array: PhasedArrayConfig,
}

impl Default for AntennaDesign {
    fn default() -> Self {
        Self {
            kind: AntennaKind::default(),
            patch: PatchConfig::rogers_10ghz(),
            inverted_f: InvertedFConfig::bluetooth(),
            straight_arm: StraightArm::bluetooth(),
            meandered_arm: MeanderedArm::bluetooth(),
            slot: SlotConfig::bluetooth(),
            array: PhasedArrayConfig::broadside_4x4(),
        }
    }
}

impl AntennaDesign {
    /// The antenna that is shown, unless it is the array.
    pub fn single(&self) -> Option<AntennaConfig> {
        self.single_of(self.kind)
    }

    /// The antenna of `kind`, also while another one is shown. `None` for the array.
    pub fn single_of(&self, kind: AntennaKind) -> Option<AntennaConfig> {
        match kind {
            AntennaKind::Patch => Some(self.patch.clone().into()),
            AntennaKind::InvertedF => Some(self.inverted_f.clone().into()),
            AntennaKind::Slot => Some(self.slot.clone().into()),
            AntennaKind::Array => None,
        }
    }

    /// Shows `config`, in place of the antenna of its kind.
    pub fn set_single(&mut self, config: AntennaConfig) {
        match config {
            AntennaConfig::Patch(config) => (self.kind, self.patch) = (AntennaKind::Patch, config),
            AntennaConfig::InvertedF(config) => {
                self.set_shape(config.shape);
                (self.kind, self.inverted_f) = (AntennaKind::InvertedF, config);
            }
            AntennaConfig::Slot(config) => (self.kind, self.slot) = (AntennaKind::Slot, config),
        }
    }

    pub fn set_array(&mut self, config: PhasedArrayConfig) {
        (self.kind, self.array) = (AntennaKind::Array, config);
    }

    /// Gives the inverted-F another shape, and keeps the sizes of the one it had.
    pub fn set_shape(&mut self, shape: InvertedFShape) {
        for shape in [self.inverted_f.shape, shape] {
            match shape {
                InvertedFShape::Straight(arm) => self.straight_arm = arm,
                InvertedFShape::Meandered(arm) => self.meandered_arm = arm,
                InvertedFShape::TiSwru120 => {}
            }
        }
        self.inverted_f.shape = shape;
    }

    pub fn validate(&self) -> Result<(), String> {
        match self.single() {
            Some(config) => config.validate(),
            None => self.array.validate(),
        }
    }

    /// What the antenna is meant for. The array is driven at it.
    pub fn target_hz(&self) -> f64 {
        self.single().map_or(self.array.freq_hz, |config| config.target_hz())
    }

    pub fn set_target_hz(&mut self, target_hz: f64) {
        match self.kind {
            AntennaKind::Patch => self.patch.target_hz = target_hz,
            AntennaKind::InvertedF => self.inverted_f.set_target_hz(target_hz),
            AntennaKind::Slot => self.slot.set_target_hz(target_hz),
            AntennaKind::Array => self.array.freq_hz = target_hz,
        }
    }

    /// Simulates twice the time.
    pub fn double_run_time(&mut self) {
        match self.kind {
            AntennaKind::Patch => self.patch.run_duration_s *= 2.0,
            AntennaKind::InvertedF => self.inverted_f.run_duration_s *= 2.0,
            AntennaKind::Slot => self.slot.run_duration_s *= 2.0,
            AntennaKind::Array => {}
        }
    }
}

/// A design to start from.
pub struct Setup {
    pub name: &'static str,
    pub design: AntennaDesign,
}

impl Setup {
    pub fn all() -> Vec<Self> {
        let single = |name, config: AntennaConfig| {
            let mut design = AntennaDesign::default();
            design.set_single(config);
            Self { name, design }
        };
        let array = |name, config| {
            let mut design = AntennaDesign::default();
            design.set_array(config);
            Self { name, design }
        };
        vec![
            single("Inverted-F for Bluetooth", InvertedFConfig::bluetooth().into()),
            single("Meandered inverted-F for Bluetooth", InvertedFConfig::meandered_bluetooth().into()),
            single("Inverted-F of TI, SWRU120", InvertedFConfig::ti_cc2430db().into()),
            single("Meandered inverted-F of TI, AN043", InvertedFConfig::ti_cc2511_dongle().into()),
            single("Slot for Bluetooth", SlotConfig::bluetooth().into()),
            single("Patch for 10.7 GHz", PatchConfig::rogers_10ghz().into()),
            array("Array of 4 × 4, straight up", PhasedArrayConfig::broadside_4x4()),
            array("Array of 4 × 4, steered", PhasedArrayConfig::steered_30_45_4x4()),
            array("Array of 4 × 1, straight up", PhasedArrayConfig::linear_broadside_4x1()),
            array("Array of 4 × 1, steered", PhasedArrayConfig::linear_steered_30_4x1()),
            array("Array of 4 × 1, binomial taper", PhasedArrayConfig::linear_binomial_4x1()),
            array("Array of 3 × 1, grating lobes", PhasedArrayConfig::linear_grating_lobe_3x1()),
        ]
    }

    /// Whether the antenna that `design` shows is still this one.
    pub fn is_of(&self, design: &AntennaDesign) -> bool {
        let is_same = match design.kind {
            AntennaKind::Array => self.design.array == design.array,
            _ => self.design.single() == design.single(),
        };
        self.design.kind == design.kind && is_same
    }

    /// Takes only the antenna that it is of into `design`.
    pub fn apply_to(self, design: &mut AntennaDesign) {
        match self.design.single() {
            Some(config) => design.set_single(config),
            None => design.set_array(self.design.array),
        }
    }
}

/// A length of a design, as the forms show it.
pub struct Size<C: 'static> {
    pub label: &'static str,
    /// The one in the drawings, if it is in one.
    pub symbol: &'static str,
    pub help: &'static str,
    pub range_m: (f64, f64),
    pub of: fn(&mut C) -> &mut f64,
}

const MM: f64 = 1e-3;

pub const PATCH_SIZES: &[Size<PatchConfig>] = &[
    Size { label: "Length", symbol: "L", help: "Of the patch, along the feed. A longer patch resonates lower.", range_m: (1.0 * MM, 120.0 * MM), of: |c| &mut c.patch_length_m },
    Size { label: "Width", symbol: "W", help: "Of the patch, across the feed. Wider radiates better, and has a lower impedance.", range_m: (1.0 * MM, 150.0 * MM), of: |c| &mut c.patch_width_m },
    Size { label: "Feed inset", symbol: "Li", help: "How far the feed reaches into the patch. Deeper lowers the impedance at the resonance.", range_m: (0.0, 60.0 * MM), of: |c| &mut c.inset_length_m },
    Size { label: "Feed width", symbol: "Wf", help: "It sets the impedance of the feed line.", range_m: (0.1 * MM, 15.0 * MM), of: |c| &mut c.feed_width_m },
    Size { label: "Notch gap", symbol: "G", help: "Between the feed and the patch, on both sides of the inset.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.inset_gap_m },
    Size { label: "Feed length", symbol: "Lf", help: "From the source to the edge of the patch. S11 is measured halfway.", range_m: (1.0 * MM, 60.0 * MM), of: |c| &mut c.feed_length_m },
];

pub const PATCH_BOARD_SIZES: &[Size<PatchConfig>] = &[
    Size { label: "Thickness", symbol: "h", help: "Of the board, between the patch and its ground. Thicker is a wider band.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.substrate_height_m },
    Size { label: "Ground at sides", symbol: "Gs", help: "Board and ground past the patch, across the feed.", range_m: (0.0, 60.0 * MM), of: |c| &mut c.gnd_margin_y_m },
    Size { label: "Ground ahead", symbol: "Ga", help: "Board and ground past the end of the patch.", range_m: (0.0, 60.0 * MM), of: |c| &mut c.gnd_margin_x_pos_m },
    Size { label: "Ground behind", symbol: "Gb", help: "Board and ground behind the source.", range_m: (0.0, 60.0 * MM), of: |c| &mut c.gnd_margin_x_neg_m },
];

pub const ARM_SIZES: &[Size<StraightArm>] = &[
    Size { label: "Arm length", symbol: "L", help: "From the ground leg to the open end. A longer arm resonates lower.", range_m: (2.0 * MM, 150.0 * MM), of: |c| &mut c.arm_length_m },
    Size { label: "Height", symbol: "H", help: "From the edge of the ground to the far side of the arm. Higher is a wider band.", range_m: (1.0 * MM, 50.0 * MM), of: |c| &mut c.height_m },
    Size { label: "Arm width", symbol: "W", help: "Of the trace that the arm is made of.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.arm_width_m },
    Size { label: "Leg gap", symbol: "S", help: "Between the ground leg and the feed. A wider gap raises the impedance.", range_m: (0.1 * MM, 40.0 * MM), of: |c| &mut c.leg_gap_m },
    Size { label: "Ground leg width", symbol: "Wg", help: "Of the leg that connects the arm to the ground.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.ground_leg_width_m },
    Size { label: "Feed width", symbol: "Wf", help: "Of the leg that feeds the arm.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.feed_width_m },
    Size { label: "Feed clearance", symbol: "C", help: "Between the feed and the ground on top, on both sides.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.feed_clearance_m },
];

pub const MEANDER_SIZES: &[Size<MeanderedArm>] = &[
    Size { label: "Fold depth", symbol: "D", help: "How far the folds go down, from the underside of the arm. Deeper folds make the arm longer, so it resonates lower.", range_m: (0.2 * MM, 50.0 * MM), of: |c| &mut c.fold_depth_m },
    Size { label: "Height", symbol: "H", help: "From the edge of the ground to the far side of the arm. Higher is a wider band.", range_m: (1.0 * MM, 50.0 * MM), of: |c| &mut c.height_m },
    Size { label: "Arm width", symbol: "W", help: "Of the trace that the arm is made of.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.arm_width_m },
    Size { label: "First run", symbol: "F", help: "From the ground leg to the far side of the trace that goes down into the first fold.", range_m: (1.0 * MM, 100.0 * MM), of: |c| &mut c.first_run_m },
    Size { label: "Fold gap", symbol: "Gf", help: "Between the two sides of a fold.", range_m: (0.1 * MM, 20.0 * MM), of: |c| &mut c.fold_gap_m },
    Size { label: "Top run", symbol: "T", help: "Of each run at the top after a fold, with the traces at its ends.", range_m: (0.3 * MM, 50.0 * MM), of: |c| &mut c.top_run_m },
    Size { label: "Tip length", symbol: "Lt", help: "Of the open end, which goes down from the last run. Made too long, it can be cut on the real board to tune it.", range_m: (0.1 * MM, 50.0 * MM), of: |c| &mut c.tip_length_m },
    Size { label: "Leg gap", symbol: "S", help: "Between the ground leg and the feed. It sets the impedance.", range_m: (0.1 * MM, 40.0 * MM), of: |c| &mut c.leg_gap_m },
    Size { label: "Ground leg width", symbol: "Wg", help: "Of the leg that connects the arm to the ground.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.ground_leg_width_m },
    Size { label: "Feed width", symbol: "Wf", help: "Of the leg that feeds the arm.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.feed_width_m },
    Size { label: "Feed clearance", symbol: "C", help: "Between the feed and the ground on top, on both sides.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.feed_clearance_m },
];

/// The size that "Tune length" changes, as the forms name it.
pub fn tuned_symbol(config: &AntennaConfig) -> &'static str {
    match config {
        AntennaConfig::InvertedF(InvertedFConfig { shape: InvertedFShape::Meandered(_), .. }) => "D",
        _ => "L",
    }
}

pub const INVERTED_F_BOARD_SIZES: &[Size<InvertedFConfig>] = &[
    Size { label: "Thickness", symbol: "h", help: "Of the board.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.board_thickness_m },
    Size { label: "Board width", symbol: "Wb", help: "Along the arm. The ground is part of the antenna, so its size changes the match.", range_m: (5.0 * MM, 300.0 * MM), of: |c| &mut c.board_width_m },
    Size { label: "Ground length", symbol: "Lg", help: "The board up to the antenna, with ground on both sides. It is part of the antenna, so it changes the match.", range_m: (5.0 * MM, 300.0 * MM), of: |c| &mut c.ground_length_m },
    Size { label: "Gap at the side", symbol: "Gs", help: "Between the ground leg and the side of the board.", range_m: (0.1 * MM, 100.0 * MM), of: |c| &mut c.side_gap_m },
    Size { label: "Gap at the end", symbol: "Ge", help: "Between the arm and the end of the board.", range_m: (0.1 * MM, 50.0 * MM), of: |c| &mut c.end_gap_m },
];

pub const SLOT_SIZES: &[Size<SlotConfig>] = &[
    Size { label: "Length", symbol: "L", help: "Of the slot, across the feed. A longer slot resonates lower.", range_m: (2.0 * MM, 300.0 * MM), of: |c| &mut c.slot_length_m },
    Size { label: "Width", symbol: "W", help: "Of the slot, along the feed. Wider is a wider band.", range_m: (0.1 * MM, 30.0 * MM), of: |c| &mut c.slot_width_m },
];

pub const SLOT_FEED_SIZES: &[Size<SlotMicrostrip>] = &[
    Size { label: "Feed offset", symbol: "O", help: "From the middle of the slot to the feed. Further out lowers the impedance at the resonance.", range_m: (0.0, 150.0 * MM), of: |c| &mut c.feed_offset_m },
    Size { label: "Stub length", symbol: "Ls", help: "From the middle of the slot to the open end of the feed. About a quarter of a wavelength cancels the reactance.", range_m: (0.1 * MM, 150.0 * MM), of: |c| &mut c.stub_length_m },
    Size { label: "Feed width", symbol: "Wf", help: "It sets the impedance of the feed line.", range_m: (0.1 * MM, 15.0 * MM), of: |c| &mut c.feed_width_m },
];

pub const SLOT_LAYER_SIZES: &[Size<SlotMicrostrip>] = &[
    Size { label: "Thickness", symbol: "h", help: "Of the board, between the feed and the ground with the slot.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.board_thickness_m },
];

pub const SLOT_BOARD_SIZES: &[Size<SlotConfig>] = &[
    Size { label: "Ground past ends", symbol: "Ge", help: "Board and ground past each end of the slot.", range_m: (0.5 * MM, 150.0 * MM), of: |c| &mut c.ground_past_ends_m },
    Size { label: "Ground beside", symbol: "Gb", help: "Board and ground on both sides of the slot. The feed and its stub must fit on it.", range_m: (1.0 * MM, 150.0 * MM), of: |c| &mut c.ground_beside_m },
];

pub const ARRAY_PATCH_SIZES: &[Size<PhasedArrayConfig>] = &[
    Size { label: "Length", symbol: "L", help: "Of each patch, along x. It sets where the patches resonate.", range_m: (1.0 * MM, 60.0 * MM), of: |c| &mut c.patch_length_m },
    Size { label: "Width", symbol: "W", help: "Of each patch, along y.", range_m: (1.0 * MM, 60.0 * MM), of: |c| &mut c.patch_width_m },
    Size { label: "Feed inset", symbol: "Li", help: "From the edge of each patch to where it is fed from below.", range_m: (0.0, 30.0 * MM), of: |c| &mut c.feed_inset_m },
];

pub const ARRAY_BOARD_SIZES: &[Size<PhasedArrayConfig>] = &[
    Size { label: "Thickness", symbol: "h", help: "Of the board, between the patches and their ground.", range_m: (0.1 * MM, 10.0 * MM), of: |c| &mut c.substrate_height_m },
    Size { label: "Ground margin", symbol: "Gm", help: "Board and ground past the outer patches.", range_m: (0.0, 30.0 * MM), of: |c| &mut c.gnd_margin_m },
];

/// The differences between two designs, in words.
struct Changes {
    unit: LengthUnit,
    found: Vec<String>,
}

impl Changes {
    fn number(&mut self, name: &str, from: f64, to: f64, format: impl Fn(f64) -> String) {
        if from == to {
            return;
        }
        let (from, to) = (format(from), format(to));
        // The unit once, unless the numbers look the same without more digits
        let short = from.rsplit_once(' ').filter(|(_, unit)| to.ends_with(unit)).map_or(&*from, |(number, _)| number);
        self.found.push(if from == to { format!("{name} slightly") } else { format!("{name} {short} → {to}") });
    }

    fn sizes<C: Clone>(&mut self, sizes: &[Size<C>], from: &C, to: &C) {
        let (mut from, mut to, unit) = (from.clone(), to.clone(), self.unit);
        for size in sizes {
            self.number(size.symbol, *(size.of)(&mut from), *(size.of)(&mut to), |m| unit.format(m));
        }
    }

    fn board(&mut self, (from_er, from_loss): (f64, f64), (to_er, to_loss): (f64, f64)) {
        self.number("εr", from_er, to_er, plain);
        self.number("tan δ", from_loss, to_loss, |v| format!("{v:.4}"));
    }

    /// How rough the copper is, if it has losses.
    fn copper(&mut self, from: &AntennaConfig, to: &AntennaConfig) {
        match (from.copper_roughness_m(), to.copper_roughness_m()) {
            (Some(from), Some(to)) => self.number("Rz", from, to, |m| format!("{:.1} µm", m * 1e6)),
            (None, Some(_)) => self.found.push("with copper loss".to_owned()),
            (Some(_), None) => self.found.push("without copper loss".to_owned()),
            (None, None) => {}
        }
    }

    fn signal(&mut self, from: &AntennaConfig, to: &AntennaConfig) {
        self.number("port", from.z_ref_ohms(), to.z_ref_ohms(), ohms);
        // They follow the target, but not that of a patch
        if from.target_hz() == to.target_hz() || matches!(from, AntennaConfig::Patch(_)) {
            let (from, to) = (from.run_settings(), to.run_settings());
            self.number("max frequency", from.f_max_hz, to.f_max_hz, ghz);
            self.number("run time", from.run_duration_s, to.run_duration_s, ns);
        }
    }

    /// Or else what the forms have below the sizes.
    fn done(self, is_same: bool) -> Vec<String> {
        if self.found.is_empty() && !is_same { vec!["the settings of 3D".to_owned()] } else { self.found }
    }
}

fn plain(value: f64) -> String {
    format!("{value:.2}")
}

fn ghz(hz: f64) -> String {
    format!("{:.2} GHz", hz * 1e-9)
}

fn ns(seconds: f64) -> String {
    format!("{:.2} ns", seconds * 1e9)
}

fn ohms(value: f64) -> String {
    format!("{value:.1} Ω")
}

/// What was changed from `from` to `to` that matters in 3D, such as "L 21.00 → 20.50 mm".
pub fn single_changes(from: &AntennaConfig, to: &AntennaConfig, unit: LengthUnit) -> Vec<String> {
    let mut changes = Changes { unit, found: Vec::new() };
    match (from, to) {
        (AntennaConfig::Patch(a), AntennaConfig::Patch(b)) => {
            changes.sizes(PATCH_SIZES, a, b);
            changes.board((a.epsilon_r, a.loss_tangent), (b.epsilon_r, b.loss_tangent));
            changes.sizes(PATCH_BOARD_SIZES, a, b);
        }
        (AntennaConfig::InvertedF(a), AntennaConfig::InvertedF(b)) => {
            match (a.shape, b.shape) {
                (InvertedFShape::Straight(a), InvertedFShape::Straight(b)) => changes.sizes(ARM_SIZES, &a, &b),
                (InvertedFShape::Meandered(a), InvertedFShape::Meandered(b)) => {
                    if a.folds != b.folds {
                        changes.found.push(format!("{} → {} folds", a.folds, b.folds));
                    }
                    changes.sizes(MEANDER_SIZES, &a, &b);
                }
                (a, b) if a != b => changes.found.push("another shape".to_owned()),
                _ => {}
            }
            changes.number("target", a.target_hz, b.target_hz, ghz);
            changes.board((a.epsilon_r, a.loss_tangent), (b.epsilon_r, b.loss_tangent));
            changes.sizes(INVERTED_F_BOARD_SIZES, a, b);
        }
        (AntennaConfig::Slot(a), AntennaConfig::Slot(b)) => {
            changes.sizes(SLOT_SIZES, a, b);
            changes.number("target", a.target_hz, b.target_hz, ghz);
            match (&a.feed, &b.feed) {
                (SlotFeed::Microstrip(a), SlotFeed::Microstrip(b)) => {
                    changes.sizes(SLOT_FEED_SIZES, a, b);
                    changes.board((a.epsilon_r, a.loss_tangent), (b.epsilon_r, b.loss_tangent));
                    changes.sizes(SLOT_LAYER_SIZES, a, b);
                }
                (a, b) if a != b => changes.found.push("another feed".to_owned()),
                _ => {}
            }
            changes.sizes(SLOT_BOARD_SIZES, a, b);
        }
        _ => return vec!["another kind of antenna".to_owned()],
    }
    changes.copper(from, to);
    changes.signal(from, to);
    changes.done(from.gives_the_same(to))
}

/// The array without what is steered while it runs, and without its name.
pub fn unsteered(config: &PhasedArrayConfig) -> PhasedArrayConfig {
    PhasedArrayConfig {
        label: String::new(),
        taper: ArrayTaper::Uniform,
        steer_theta_deg: 0.0,
        steer_phi_deg: 0.0,
        ntff_decay_cycles: None,
        ..config.clone()
    }
}

/// What was changed from `from` to `to` that needs another run. An array is steered without one.
pub fn array_changes(from: &PhasedArrayConfig, to: &PhasedArrayConfig, unit: LengthUnit) -> Vec<String> {
    let mut changes = Changes { unit, found: Vec::new() };
    if (from.nx_elements, from.ny_elements) != (to.nx_elements, to.ny_elements) {
        let size = |c: &PhasedArrayConfig| format!("{} × {}", c.nx_elements, c.ny_elements);
        changes.found.push(format!("{} → {} patches", size(from), size(to)));
    }
    changes.number("frequency", from.freq_hz, to.freq_hz, ghz);
    changes.number("spacing", from.spacing_wavelengths, to.spacing_wavelengths, |v| format!("{v:.2} λ"));
    changes.sizes(ARRAY_PATCH_SIZES, from, to);
    changes.number("εr", from.epsilon_r, to.epsilon_r, plain);
    changes.sizes(ARRAY_BOARD_SIZES, from, to);
    changes.done(unsteered(from) == unsteered(to))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setup_can_be_simulated_and_leaves_the_other_antennas_alone() {
        for setup in Setup::all() {
            setup.design.validate().unwrap();
            let mut design = AntennaDesign::default();
            design.patch.patch_length_m = 8.0 * MM;
            design.array.nx_elements = 2;
            let (name, kind, before) = (setup.name, setup.design.kind, design.clone());
            assert!(!setup.is_of(&design) || kind == AntennaKind::InvertedF, "{name}");
            setup.apply_to(&mut design);
            assert_eq!(design.kind, kind, "{name}");
            assert_eq!(design.patch != before.patch, kind == AntennaKind::Patch, "{name}");
            assert_eq!(design.array != before.array, kind == AntennaKind::Array, "{name}");
            assert!(Setup::all().iter().any(|setup| setup.name == name && setup.is_of(&design)), "{name}");
        }
    }

    #[test]
    fn the_sizes_of_an_arm_come_back() {
        let mut design = AntennaDesign::default();
        let arm = StraightArm { arm_length_m: 19.0 * MM, ..StraightArm::bluetooth() };
        design.inverted_f.shape = InvertedFShape::Straight(arm);
        design.set_shape(InvertedFShape::TiSwru120);
        assert_eq!(design.straight_arm, arm);
        design.set_shape(InvertedFShape::Straight(design.straight_arm));
        assert_eq!(design.inverted_f.shape, InvertedFShape::Straight(arm));

        let meandered = MeanderedArm { folds: 3, ..MeanderedArm::bluetooth() };
        design.set_shape(InvertedFShape::Meandered(meandered));
        design.set_shape(InvertedFShape::TiSwru120);
        assert_eq!((design.straight_arm, design.meandered_arm), (arm, meandered));
    }

    #[test]
    fn changes_name_the_symbols_of_the_drawing() {
        let mm = LengthUnit::Mm;
        let patch = PatchConfig::rogers_10ghz();
        let longer = PatchConfig { patch_length_m: 9.5 * MM, target_hz: 9.0e9, ..patch.clone() };
        assert_eq!(single_changes(&patch.clone().into(), &longer.into(), mm), ["L 9.00 → 9.50 mm"]);
        let finer = PatchConfig { resolution_m: 0.2 * MM, ..patch.clone() };
        assert_eq!(single_changes(&patch.clone().into(), &finer.into(), mm), ["the settings of 3D"]);
        let rough = PatchConfig { copper_roughness_m: Some(2.0e-6), loss_tangent: 0.002, ..patch.clone() };
        let changes = single_changes(&patch.clone().into(), &rough.clone().into(), mm);
        assert_eq!(changes, ["tan δ 0.0009 → 0.0020", "Rz 0.0 → 2.0 µm"]);
        let perfect = PatchConfig { copper_roughness_m: None, ..rough.clone() };
        assert_eq!(single_changes(&rough.into(), &perfect.into(), mm), ["without copper loss"]);
        let mut inverted_f = InvertedFConfig::bluetooth();
        let before = AntennaConfig::from(inverted_f.clone());
        assert_eq!(single_changes(&patch.into(), &before, mm), ["another kind of antenna"]);
        let meandered = |arm| AntennaConfig::from(InvertedFConfig { shape: InvertedFShape::Meandered(arm), ..InvertedFConfig::bluetooth() });
        let arm = MeanderedArm::ti_an043();
        let other = MeanderedArm { folds: 3, fold_depth_m: 2.0 * MM, ..arm };
        assert_eq!(single_changes(&before, &meandered(arm), mm), ["another shape"]);
        assert_eq!(single_changes(&meandered(arm), &meandered(other), mm), ["2 → 3 folds", "D 2.64 → 2.00 mm"]);
        inverted_f.set_target_hz(2.5e9);
        assert_eq!(single_changes(&before, &inverted_f.into(), mm), ["target 2.44 → 2.50 GHz"]);

        let array = PhasedArrayConfig::broadside_4x4();
        assert!(array_changes(&array, &PhasedArrayConfig::steered_30_45_4x4(), mm).is_empty());
        let other = PhasedArrayConfig::linear_grating_lobe_3x1();
        assert_eq!(array_changes(&array, &other, mm), ["4 × 4 → 3 × 1 patches", "spacing 0.50 → 1.00 λ"]);
    }
}
