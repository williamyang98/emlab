//! [`ViaPreview`]: the board as an ordered list of tagged solids and cuts, with the layers stretched
//! so thin ones stay visible, and anchors for labels. Pure data, for any renderer: the page's 3D
//! preview, a test, or a mesh exported from Python.
//!
//! It is read from the board [`ViaConfig::build`] makes (the same ordered CSG steps, by their
//! labels), so it can't drift from what is simulated. It doesn't validate, so a design with a
//! return via on a trace still draws, with that via flagged.
//!
//! The steps are painted in order: a solid adds its part, and a cut takes away from the solids
//! before it (only copper ones for an antipad or a pour clearance; everything for a backdrill).
//! [`ViaPreview::cuts_of`] lists the cuts that reach a solid.

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, Shape,
    scene::{CsgOp, MaterialId, MaterialKind},
};
use gpu_common::primitives::Axis3D;
use pcb_stackup::{DielectricKind, StackupLayerKind};

use crate::config::{BoardSide, FeedEnd, ViaConfig};

/// How much to stretch the board's height for drawing it. Real boards are thin beside their traces,
/// and a 20 µm solder mask next to a 1.2 mm core vanishes at true scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZStretch {
    /// The drawn board is at least this tall for its width across the traces.
    pub height_per_width: f64,
    /// Every dielectric gets at least this share of the drawn height (a solder mask half of it, a
    /// copper layer with thickness a sixth).
    pub min_layer_share: f64,
}

impl Default for ZStretch {
    fn default() -> Self {
        Self {
            height_per_width: 0.6,
            min_layer_share: 0.12,
        }
    }
}

/// Real heights to drawn ones: linear within each layer, and scaled by the board's overall
/// stretch outside it (pads standing proud of the surface). The identity at true scale.
#[derive(Clone, Debug, PartialEq)]
pub struct ZMap {
    /// Layer boundaries, bottom up, and where each is drawn.
    real: Vec<f64>,
    shown: Vec<f64>,
    /// Drawn height per real height above and below the board.
    outside: f64,
}

impl ZMap {
    pub fn identity() -> Self {
        Self {
            real: Vec::new(),
            shown: Vec::new(),
            outside: 1.0,
        }
    }

    /// Where a real height is drawn.
    pub fn map(&self, z: f64) -> f64 {
        let (Some(&lo), Some(&hi)) = (self.real.first(), self.real.last()) else {
            return z;
        };
        if z <= lo {
            return self.shown[0] + (z - lo) * self.outside;
        }
        if z >= hi {
            return self.shown[self.shown.len() - 1] + (z - hi) * self.outside;
        }
        let k = self.real.partition_point(|&r| r <= z).clamp(1, self.real.len() - 1);
        let (r0, r1) = (self.real[k - 1], self.real[k]);
        let (s0, s1) = (self.shown[k - 1], self.shown[k]);
        if r1 - r0 <= 0.0 {
            s0
        } else {
            s0 + (z - r0) / (r1 - r0) * (s1 - s0)
        }
    }
}

/// Which features of the design something belongs to, as a bit mask: the preview's solids,
/// dimensions and labels each carry one, and a view shows, focuses on or zooms to those whose
/// mask meets its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Features(u8);

impl Features {
    pub const NONE: Self = Self(0);
    /// The dielectrics and the layers' heights.
    pub const STACKUP: Self = Self(1 << 0);
    /// The traces and the signal copper layers.
    pub const SIGNAL: Self = Self(1 << 1);
    /// The planes, the pour and the ground copper layers.
    pub const GROUND: Self = Self(1 << 2);
    /// The signal via: barrel, stubs, pads, antipads and backdrills.
    pub const SIGNAL_VIA: Self = Self(1 << 3);
    /// The stitching fence.
    pub const FENCE: Self = Self(1 << 4);
    pub const RETURN_VIAS: Self = Self(1 << 5);
    /// The signal via and its return vias.
    pub const VIAS: Self = Self(Self::SIGNAL_VIA.0 | Self::RETURN_VIAS.0);
    pub const ALL: Self = Self(0b11_1111);
    /// Each single feature, in bit order.
    pub const EACH: [Self; 6] = [
        Self::STACKUP,
        Self::SIGNAL,
        Self::GROUND,
        Self::SIGNAL_VIA,
        Self::FENCE,
        Self::RETURN_VIAS,
    ];

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The single feature's bit number, `None` for any other mask.
    pub fn bit(self) -> Option<u32> {
        (self.0.count_ones() == 1).then(|| self.0.trailing_zeros())
    }
}

impl std::ops::BitOr for Features {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::ops::BitOrAssign for Features {
    fn bitor_assign(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

impl std::ops::BitAnd for Features {
    type Output = Self;
    fn bitand(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

/// What a step of the preview is.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    /// A dielectric or solder mask layer, by its index in the stackup.
    Dielectric { layer: usize, solder_mask: bool },
    /// A ground plane, by its index in the stackup.
    Plane { layer: usize },
    /// Ground pour on a signal layer, by its index in the stackup.
    Pour { layer: usize },
    /// A trace, with its elbow and dogbone, and its layer's index in the stackup.
    Trace { end: FeedEnd, layer: usize },
    /// A pad on a copper layer; `functional` is false for a non-functional pad.
    Pad { layer: usize, functional: bool },
    /// The barrel between the feed layers.
    Barrel,
    /// The barrel past a feed layer.
    Stub { side: BoardSide },
    /// A return via, in the order of [`ViaConfig::return_via_positions`], with what is wrong with
    /// it (see [`ViaConfig::return_via_problems`]).
    ReturnVia { index: usize, problem: Option<String> },
    /// A stitching fence via.
    FenceVia { index: usize },
    /// Cut: the clearance round the drill in a plane.
    Antipad { layer: usize },
    /// Cut: the clearance round a trace or pad in the pour.
    PourClearance { layer: usize },
    /// Cut: a backdrilled hole, from that face of the board.
    Backdrill { side: BoardSide },
    /// A step this module doesn't know, by its label.
    Other(String),
}

impl Part {
    /// The feature it belongs to; a cut belongs to what it carves.
    pub fn features(&self) -> Features {
        match self {
            Self::Dielectric { .. } | Self::Other(_) => Features::STACKUP,
            Self::Plane { .. } | Self::Pour { .. } | Self::PourClearance { .. } => Features::GROUND,
            Self::Trace { .. } => Features::SIGNAL,
            Self::Pad { .. }
            | Self::Barrel
            | Self::Stub { .. }
            | Self::Antipad { .. }
            | Self::Backdrill { .. } => Features::SIGNAL_VIA,
            Self::ReturnVia { .. } => Features::RETURN_VIAS,
            Self::FenceVia { .. } => Features::FENCE,
        }
    }

    /// The one layer it is on, by its index in the stackup.
    pub fn layer(&self) -> Option<usize> {
        match *self {
            Self::Dielectric { layer, .. }
            | Self::Plane { layer }
            | Self::Pour { layer }
            | Self::Trace { layer, .. }
            | Self::Pad { layer, .. }
            | Self::Antipad { layer }
            | Self::PourClearance { layer } => Some(layer),
            _ => None,
        }
    }
}

/// One painter's step of the preview.
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewSolid {
    pub part: Part,
    /// Stretched by the preview's [`ZMap`].
    pub shape: Shape,
    pub step: Step,
}

/// What a step does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Adds copper or a dielectric.
    Add { copper: bool },
    /// Cuts back to air: only copper painted before it when `copper_only`, else everything.
    Cut { copper_only: bool },
}

/// What a label says. Lengths are real, not stretched.
#[derive(Clone, Debug, PartialEq)]
pub enum Annotation {
    /// A copper layer, by its index in the stackup and its name.
    CopperLayer { layer: usize, name: String },
    /// A dielectric, by its index in the stackup.
    Dielectric { layer: usize, height_m: f64, epsilon_r: f64 },
    /// Port 1 (entry) or 2 (exit).
    Port { number: u8 },
    Stub { side: BoardSide, length_m: f64, quarter_wave_hz: f64 },
    Backdrill { side: BoardSide },
    /// The return vias, and how many have a problem.
    ReturnVias { count: usize, problems: usize },
    /// The stitching fence.
    Fence { count: usize, pitch_m: f64 },
}

/// A label and the point it belongs to, in drawn (stretched) coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewLabel {
    pub annotation: Annotation,
    pub anchor: Vector3<f64>,
    pub features: Features,
}

/// What a dimension measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dimension {
    BarrelDiameter,
    PadDiameter,
    AntipadDiameter,
    /// Of one copper layer, by its index in the stackup.
    LayerAntipad { layer: usize },
    /// Of one copper layer, by its index in the stackup.
    LayerPad { layer: usize },
    /// Of the circle the return vias sit on.
    RingDiameter,
    ReturnViaDiameter,
    /// From the edge of a trace to the pour on its layer.
    PourGap { layer: usize },
    /// From the via's copper on a layer, which is its pad or the barrel, to the ground there.
    PadGap { layer: usize },
    /// Of the trace at one port, by the index of its layer in the stackup.
    TraceWidth { end: FeedEnd, layer: usize },
    /// Between the traces of a pair on one layer.
    TraceGap { layer: usize },
    /// Between the barrels of a pair.
    ViaPitch,
    /// Between neighbouring fence vias.
    FencePitch,
    /// A dielectric, by its index in the stackup.
    DielectricHeight { layer: usize },
    /// A copper layer, by its index in the stackup.
    CopperThickness { layer: usize },
    StubLength { side: BoardSide },
    /// From the face of the board to the end of the barrel.
    BackdrillDepth { side: BoardSide },
}

impl Dimension {
    /// The symbol the page's parameter fields and the 3D preview use for it. What belongs to one
    /// layer takes the number of its row in the stackup.
    pub fn symbol(&self) -> String {
        match self {
            Self::BarrelDiameter => "Dd".to_owned(),
            Self::PadDiameter => "Dp".to_owned(),
            Self::AntipadDiameter => "Da".to_owned(),
            Self::LayerAntipad { layer } => format!("Da L{layer}"),
            Self::LayerPad { layer } => format!("Dp L{layer}"),
            Self::RingDiameter => "2Rc".to_owned(),
            Self::TraceWidth { layer, .. } => format!("W{layer}"),
            Self::ReturnViaDiameter => "Dr".to_owned(),
            Self::PourGap { layer } => format!("G{layer}"),
            Self::PadGap { layer } => format!("Gap L{layer}"),
            Self::TraceGap { layer } => format!("S{layer}"),
            Self::ViaPitch => "P".to_owned(),
            Self::FencePitch => "Pf".to_owned(),
            Self::DielectricHeight { layer } => format!("H{layer}"),
            Self::CopperThickness { layer } => format!("T{layer}"),
            Self::StubLength { .. } => "Ls".to_owned(),
            Self::BackdrillDepth { .. } => "Db".to_owned(),
        }
    }

    /// Too small to show unless it is the one being edited.
    pub fn is_detail(&self) -> bool {
        matches!(
            self,
            Self::ReturnViaDiameter
                | Self::PourGap { .. }
                | Self::PadGap { .. }
                | Self::LayerAntipad { .. }
                | Self::LayerPad { .. }
        )
    }

    /// Part of the stackup's height, rather than of the via.
    pub fn is_stackup(&self) -> bool {
        matches!(self, Self::DielectricHeight { .. } | Self::CopperThickness { .. })
    }
}

/// An axis of the board: `x` along the traces, `y` across them, `z` up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub fn index(self) -> usize {
        self as usize
    }
}

/// How a dimension is measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Measure {
    /// Along an axis, between `from` and `to`.
    Along(Axis),
    /// Across a circle in the board's plane, centred halfway between `from` and `to` (which
    /// lie across it in `x`): any view looking along the board shows it.
    Diameter,
}

/// A dimension: what it measures, between which drawn points, and the real length it stands for.
///
/// A copper sheet drawn without thickness has `from == to`: the drawing decides how thick it
/// shows.
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewDimension {
    pub dimension: Dimension,
    pub features: Features,
    pub measure: Measure,
    pub from: Vector3<f64>,
    pub to: Vector3<f64>,
    pub value_m: f64,
}

/// The board ready to draw. See the module docs.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaPreview {
    pub solids: Vec<PreviewSolid>,
    pub labels: Vec<PreviewLabel>,
    pub dimensions: Vec<PreviewDimension>,
    pub z_map: ZMap,
    /// Everything added, drawn.
    pub bounds: Aabb,
}

impl ViaPreview {
    /// The cuts that take away from solid `index`: later cuts, of copper only when it is copper.
    pub fn cuts_of(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        let copper = matches!(self.solids.get(index).map(|s| s.step), Some(Step::Add { copper: true }));
        self.solids
            .iter()
            .enumerate()
            .skip(index + 1)
            .filter(move |(_, s)| match s.step {
                Step::Cut { copper_only } => copper || !copper_only,
                Step::Add { .. } => false,
            })
            .map(|(j, _)| j)
    }

    /// The solids that are `part`s matching `pred`.
    pub fn parts(&self, pred: impl Fn(&Part) -> bool) -> impl Iterator<Item = &PreviewSolid> {
        self.solids.iter().filter(move |s| pred(&s.part))
    }
}

impl ViaConfig {
    /// The board ready to draw in 3D, stretched by `stretch` (true scale with `None`). See
    /// [`ViaPreview`].
    pub fn preview(&self, stretch: Option<ZStretch>) -> Result<ViaPreview, String> {
        let scene = self.preview_scene()?;
        let z_map = match stretch {
            Some(s) => self.z_map(s)?,
            None => ZMap::identity(),
        };
        let mut solids = Vec::new();
        let problems = self.return_via_problems();
        for (id, op) in scene.shapes() {
            let label = scene.label_of(id).unwrap_or_default();
            let step = match op {
                CsgOp::Add { material, .. } => Step::Add {
                    copper: is_copper(&scene, Some(*material)),
                },
                CsgOp::Remove { target, .. } => Step::Cut {
                    copper_only: target.is_some() && is_copper(&scene, *target),
                },
            };
            let part = self.part_of(label, &problems);
            if part == Part::Barrel {
                self.split_barrel(op.shape(), &z_map, &mut solids);
                continue;
            }
            solids.push(PreviewSolid {
                part,
                shape: stretch_shape(op.shape(), &z_map),
                step,
            });
        }
        let bounds = solids
            .iter()
            .filter(|s| matches!(s.step, Step::Add { .. }))
            .map(|s| s.shape.aabb())
            .reduce(|a, b| {
                Aabb::new(
                    Vector3::new(a.min.x.min(b.min.x), a.min.y.min(b.min.y), a.min.z.min(b.min.z)),
                    Vector3::new(a.max.x.max(b.max.x), a.max.y.max(b.max.y), a.max.z.max(b.max.z)),
                )
            })
            .ok_or("the board has nothing to draw")?;
        let mut labels = self.preview_labels(&z_map, &problems);
        let mut dimensions = self.preview_dimensions(&z_map);
        // A copper layer is signal or ground by its role.
        let copper = |layer: usize| {
            if self.stackup.layers.get(layer).is_some_and(|l| l.is_plane()) {
                Features::GROUND
            } else {
                Features::SIGNAL
            }
        };
        for d in &mut dimensions {
            d.features = match d.dimension {
                Dimension::DielectricHeight { .. } => Features::STACKUP,
                Dimension::CopperThickness { layer } => copper(layer),
                Dimension::TraceWidth { .. } | Dimension::TraceGap { .. } => Features::SIGNAL,
                Dimension::FencePitch => Features::FENCE,
                Dimension::BarrelDiameter
                | Dimension::PadDiameter
                | Dimension::AntipadDiameter
                | Dimension::LayerAntipad { .. }
                | Dimension::LayerPad { .. }
                | Dimension::ViaPitch
                | Dimension::StubLength { .. }
                | Dimension::BackdrillDepth { .. } => Features::SIGNAL_VIA,
                Dimension::RingDiameter | Dimension::ReturnViaDiameter => Features::RETURN_VIAS,
                Dimension::PourGap { .. } | Dimension::PadGap { .. } => Features::GROUND,
            };
        }
        for l in &mut labels {
            l.features = match l.annotation {
                Annotation::CopperLayer { layer, .. } => copper(layer),
                Annotation::Dielectric { .. } => Features::STACKUP,
                Annotation::Port { .. } => Features::SIGNAL,
                Annotation::Stub { .. } | Annotation::Backdrill { .. } => Features::SIGNAL_VIA,
                Annotation::ReturnVias { .. } => Features::RETURN_VIAS,
                Annotation::Fence { .. } => Features::FENCE,
            };
        }
        Ok(ViaPreview {
            solids,
            labels,
            dimensions,
            z_map,
            bounds,
        })
    }

    /// The stretch for drawing this board. See [`ZStretch`].
    fn z_map(&self, stretch: ZStretch) -> Result<ZMap, String> {
        let spans = self.layer_z_spans().ok_or("invalid stackup for via_3d")?;
        // Layers bottom up, with the share of the drawn height each is due.
        let mut layers: Vec<(f64, f64, f64)> = self
            .stackup
            .layers
            .iter()
            .zip(&spans)
            .filter(|(_, (z0, z1))| z1 > z0)
            .map(|(layer, &(z0, z1))| {
                let floor = stretch.min_layer_share
                    * match layer.kind {
                        StackupLayerKind::Dielectric { kind: DielectricKind::Dielectric, .. } => 1.0,
                        StackupLayerKind::Dielectric { kind: DielectricKind::SolderMask, .. } => 0.5,
                        StackupLayerKind::Copper { .. } => 1.0 / 6.0,
                    };
                (z0, z1, floor)
            })
            .collect();
        if layers.is_empty() {
            return Ok(ZMap::identity());
        }
        layers.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = layers.iter().map(|(z0, z1, _)| z1 - z0).sum();
        let height = total.max(stretch.height_per_width * self.board_width_m);
        let shares: Vec<f64> = layers
            .iter()
            .map(|&(z0, z1, floor)| ((z1 - z0) / total).max(floor))
            .collect();
        let sum: f64 = shares.iter().sum();
        let (mut real, mut shown) = (vec![layers[0].0], vec![layers[0].0]);
        for (&(_, z1, _), share) in layers.iter().zip(shares) {
            real.push(z1);
            shown.push(shown[shown.len() - 1] + share / sum * height);
        }
        Ok(ZMap {
            real,
            shown,
            outside: height / total,
        })
    }

    /// The part a scene step is, from its label.
    fn part_of(&self, label: &str, problems: &[Option<String>]) -> Part {
        let digits = |s: &str| -> String { s.chars().take_while(char::is_ascii_digit).collect() };
        let side = |s: &str| {
            if s.starts_with("top") {
                BoardSide::Top
            } else {
                BoardSide::Bottom
            }
        };
        let feed_layer = |end| self.feed(end).map_or(0, |f| f.layer_idx);
        let other = || Part::Other(label.to_owned());
        if let Some(rest) = label.strip_prefix("diel_L") {
            let Ok(layer) = digits(rest).parse() else { return other() };
            let solder_mask = matches!(
                self.stackup.layers.get(layer).map(|l: &pcb_stackup::StackupLayer| &l.kind),
                Some(StackupLayerKind::Dielectric { kind: DielectricKind::SolderMask, .. })
            );
            return Part::Dielectric { layer, solder_mask };
        }
        if let Some(rest) = label.strip_prefix("antipad_ground_L") {
            return digits(rest).parse().map_or_else(|_| other(), |layer| Part::Antipad { layer });
        }
        if let Some(rest) = label.strip_prefix("ground_L") {
            return digits(rest).parse().map_or_else(|_| other(), |layer| Part::Plane { layer });
        }
        if let Some(rest) = label.strip_prefix("pour_clear_L") {
            return digits(rest).parse().map_or_else(|_| other(), |layer| Part::PourClearance { layer });
        }
        if let Some(rest) = label.strip_prefix("pour_L") {
            return digits(rest).parse().map_or_else(|_| other(), |layer| Part::Pour { layer });
        }
        for (prefix, end) in [
            ("trace_top", FeedEnd::Entry),
            ("elbow_top", FeedEnd::Entry),
            ("dogbone_top", FeedEnd::Entry),
            ("trace_bottom", FeedEnd::Exit),
            ("elbow_bottom", FeedEnd::Exit),
            ("dogbone_bottom", FeedEnd::Exit),
        ] {
            if label.starts_with(prefix) {
                return Part::Trace { end, layer: feed_layer(end) };
            }
        }
        if label.starts_with("pad_top") {
            return Part::Pad { layer: feed_layer(FeedEnd::Entry), functional: true };
        }
        if label.starts_with("pad_bottom") {
            return Part::Pad { layer: feed_layer(FeedEnd::Exit), functional: true };
        }
        if let Some(rest) = label.strip_prefix("pad_L") {
            return digits(rest).parse().map_or_else(|_| other(), |layer| Part::Pad { layer, functional: true });
        }
        if let Some(rest) = label.strip_prefix("nfp_L") {
            return digits(rest).parse().map_or_else(|_| other(), |layer| Part::Pad { layer, functional: false });
        }
        if label.starts_with("barrel") {
            return Part::Barrel;
        }
        if let Some(rest) = label.strip_prefix("backdrill_") {
            return Part::Backdrill { side: side(rest) };
        }
        if let Some(rest) = label.strip_prefix("return_via_") {
            let Ok(index) = rest.parse() else { return other() };
            let problem = problems.get(index).cloned().flatten();
            return Part::ReturnVia { index, problem };
        }
        if let Some(rest) = label.strip_prefix("fence_via_") {
            return rest.parse().map_or_else(|_| other(), |index| Part::FenceVia { index });
        }
        other()
    }

    /// The barrel as [`Part::Barrel`] between the feed layers and [`Part::Stub`] past them.
    fn split_barrel(&self, shape: &Shape, z_map: &ZMap, out: &mut Vec<PreviewSolid>) {
        let copper = Step::Add { copper: true };
        let Shape::Cylinder { axis: Axis3D::Z, center, radius, height } = *shape else {
            out.push(PreviewSolid { part: Part::Barrel, shape: stretch_shape(shape, z_map), step: copper });
            return;
        };
        let (lo, hi) = (center.z - 0.5 * height, center.z + 0.5 * height);
        let (f_lo, f_hi) = self.feed_faces_z().unwrap_or((lo, hi));
        let (f_lo, f_hi) = (f_lo.clamp(lo, hi), f_hi.clamp(lo, hi));
        for (part, z0, z1) in [
            (Part::Stub { side: BoardSide::Bottom }, lo, f_lo),
            (Part::Barrel, f_lo, f_hi),
            (Part::Stub { side: BoardSide::Top }, f_hi, hi),
        ] {
            if z1 - z0 <= 1e-9 {
                continue;
            }
            let (s0, s1) = (z_map.map(z0), z_map.map(z1));
            out.push(PreviewSolid {
                part,
                shape: Shape::cylinder(Axis3D::Z, [center.x, center.y, 0.5 * (s0 + s1)], radius, s1 - s0),
                step: copper,
            });
        }
    }

    fn preview_dimensions(&self, z_map: &ZMap) -> Vec<PreviewDimension> {
        let mut dims = Vec::new();
        let mut push = |dimension, measure, from: [f64; 3], to: [f64; 3], value_m: f64| {
            let drawn = |p: [f64; 3]| Vector3::new(p[0], p[1], z_map.map(p[2]));
            dims.push(PreviewDimension {
                dimension,
                features: Features::NONE,
                measure,
                from: drawn(from),
                to: drawn(to),
                value_m,
            });
        };
        let Some(spans) = self.layer_z_spans() else {
            return dims;
        };
        let barrels = self.barrel_centres();
        let (cx, cy) = barrels.first().copied().unwrap_or(self.via_centre());
        let mut diameter = |dimension, d: f64, z: f64| {
            push(dimension, Measure::Diameter, [cx - 0.5 * d, cy, z], [cx + 0.5 * d, cy, z], d);
        };

        // Round the via, on the top of the drill.
        if let Some((lo, hi)) = self.barrel_z_range() {
            diameter(Dimension::BarrelDiameter, self.drill_diameter_m, hi);
            // On the first pad with the size that most have, or else on the first one
            let pads = self.pad_layers();
            let shared = pads.iter().find(|&&i| !self.has_own_pad_size(i));
            if let Some(&layer) = shared.or(pads.first()) {
                diameter(Dimension::PadDiameter, self.pad_diameter_at(layer), spans[layer].1);
            }
            for layer in pads {
                diameter(Dimension::LayerPad { layer }, self.pad_diameter_at(layer), spans[layer].1);
            }
            let drilled = |i: usize| self.copper_z(i).is_some_and(|z| z >= lo - 1e-12 && z <= hi + 1e-12);
            // On a plane with the size that most have, or else on the first one
            let planes = (0..self.stackup.layers.len()).filter(|&i| self.stackup.layers[i].is_plane() && drilled(i));
            let antipads = planes.filter_map(|i| Some((self.antipad_diameter_at(i), self.copper_z(i)?)));
            let antipads: Vec<_> = antipads.collect();
            let shared = antipads.iter().find(|(d, _)| *d == self.antipad_diameter_m);
            if let Some(&(d, z)) = shared.or(antipads.first()) {
                diameter(Dimension::AntipadDiameter, d, z);
            }
            for layer in self.antipad_layers() {
                diameter(Dimension::LayerAntipad { layer }, self.antipad_diameter_at(layer), spans[layer].1);
            }
            if let Some((a, _)) = self.return_via_span_indices() {
                diameter(Dimension::RingDiameter, 2.0 * self.return_vias.distance_m, spans[a].1);
            }
            // The stubs and backdrilled holes, beside the barrel.
            let x = cx + self.barrel_radius_m();
            let along_z = Measure::Along(Axis::Z);
            for stub in self.stubs() {
                let (z0, z1) = match stub.side {
                    BoardSide::Top => (hi - stub.length_m, hi),
                    BoardSide::Bottom => (lo, lo + stub.length_m),
                };
                push(Dimension::StubLength { side: stub.side }, along_z, [x, cy, z0], [x, cy, z1], stub.length_m);
            }
            let top = spans.iter().map(|s| s.1).fold(f64::NEG_INFINITY, f64::max);
            let bottom = spans.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
            for (backdrill, side, face, end) in [
                (self.backdrill_top, BoardSide::Top, top, hi),
                (self.backdrill_bottom, BoardSide::Bottom, bottom, lo),
            ] {
                if let Some(bd) = backdrill {
                    let x = cx + bd.radius_m();
                    push(Dimension::BackdrillDepth { side }, along_z, [x, cy, face], [x, cy, end], (face - end).abs());
                }
            }
            if let [(x0, y0), (x1, y1)] = barrels[..] {
                let axis = if (x1 - x0).abs() >= (y1 - y0).abs() { Axis::X } else { Axis::Y };
                push(Dimension::ViaPitch, Measure::Along(axis), [x0, y0, hi], [x1, y1, hi], (x1 - x0).hypot(y1 - y0));
            }
        }

        // Halfway along the traces of each port: across one, between a pair, and to the pour on their layer.
        for (end, port_x) in [(FeedEnd::Entry, self.port1_x_m()), (FeedEnd::Exit, self.port2_x_m())] {
            let (Some(feed), Ok(w), Ok(mut ys)) =
                (self.feed(end), self.trace_width_at(end), self.trace_centres_y_at(end))
            else {
                continue;
            };
            ys.sort_by(f64::total_cmp);
            let x = 0.5 * (port_x + self.via_centre().0);
            let z = spans[feed.layer_idx].1;
            let along_y = Measure::Along(Axis::Y);
            let layer = feed.layer_idx;
            push(Dimension::TraceWidth { end, layer }, along_y, [x, ys[0] - 0.5 * w, z], [x, ys[0] + 0.5 * w, z], w);
            if let [y0, y1] = ys[..] {
                let (g0, g1) = (y0 + 0.5 * w, y1 - 0.5 * w);
                push(Dimension::TraceGap { layer }, along_y, [x, g0, z], [x, g1, z], g1 - g0);
            }
            if let (Some(g), Some(y)) = (self.coplanar_gap_at(end), ys.last()) {
                let edge = y + 0.5 * w;
                push(Dimension::PourGap { layer }, along_y, [x, edge, z], [x, edge + g, z], g);
            }
        }

        // Across the first return via.
        if let (Some((a, _)), Some(&(x, y))) =
            (self.return_via_span_indices(), self.return_via_positions().first())
        {
            let (rr, z) = (self.return_vias.via.radius_m(), spans[a].1);
            push(Dimension::ReturnViaDiameter, Measure::Diameter, [x - rr, y, z], [x + rr, y, z], 2.0 * rr);
        }

        // From the via to the ground on each layer.
        for layer in self.antipad_layers() {
            if let (Some(copper), Some(g)) = (self.copper_radius_at(layer), self.antipad_gap_at(layer)) {
                let y = barrels.iter().map(|b| b.1).fold(cy, f64::max) + copper;
                let z = spans[layer].1;
                push(Dimension::PadGap { layer }, Measure::Along(Axis::Y), [cx, y, z], [cx, y + g, z], g);
            }
        }

        // Between the first two fence vias of a row.
        if let (Ok(Some(layout)), Some(fence)) = (self.fence_layout(), self.fence())
            && let Some(row) = layout.rows.iter().find(|r| r.len() >= 2)
            && let Some((a, _)) = self.span_indices(fence.via.span)
        {
            let z = spans[a].1;
            let ((x0, y0), (x1, y1)) = (row[0], row[1]);
            let axis = if (x1 - x0).abs() >= (y1 - y0).abs() { Axis::X } else { Axis::Y };
            push(Dimension::FencePitch, Measure::Along(axis), [x0, y0, z], [x1, y1, z], layout.pitch_m);
        }

        // The stackup, top down: each dielectric, and each copper layer at the thickness it has
        // in the stackup, which a coarse mesh may round up.
        for (layer, &(z0, z1)) in spans.iter().enumerate() {
            let along_z = Measure::Along(Axis::Z);
            if self.stackup.layers[layer].is_dielectric() {
                if z1 > z0 {
                    push(Dimension::DielectricHeight { layer }, along_z, [0.0, 0.0, z0], [0.0, 0.0, z1], z1 - z0);
                }
            } else {
                let value = self.stackup.layer_thickness_m(layer).unwrap_or(0.0);
                let (a, b) = if z1 > z0 {
                    (z0, z1)
                } else {
                    let z = self.copper_z(layer).unwrap_or(z0);
                    (z, z)
                };
                push(Dimension::CopperThickness { layer }, along_z, [0.0, 0.0, a], [0.0, 0.0, b], value);
            }
        }
        dims
    }

    fn preview_labels(&self, z_map: &ZMap, problems: &[Option<String>]) -> Vec<PreviewLabel> {
        let mut labels = Vec::new();
        let mut push = |annotation, x: f64, y: f64, z: f64| {
            labels.push(PreviewLabel {
                annotation,
                anchor: Vector3::new(x, y, z_map.map(z)),
                features: Features::NONE,
            });
        };
        let Some(spans) = self.layer_z_spans() else {
            return labels;
        };
        // Layers along the board's back-left corner edge.
        for (layer, (l, &(z0, z1))) in self.stackup.layers.iter().zip(&spans).enumerate() {
            match l.kind {
                StackupLayerKind::Copper { .. } => {
                    push(Annotation::CopperLayer { layer, name: l.name.clone() }, 0.0, 0.0, z0);
                }
                StackupLayerKind::Dielectric { epsilon_r, .. } if z1 > z0 => push(
                    Annotation::Dielectric {
                        layer,
                        height_m: z1 - z0,
                        // The shortest decimal that reads back as the stored f32: 4.4, not 4.4000001.
                        epsilon_r: epsilon_r.to_string().parse().unwrap_or(f64::from(epsilon_r)),
                    },
                    0.0,
                    0.0,
                    0.5 * (z0 + z1),
                ),
                StackupLayerKind::Dielectric { .. } => {}
            }
        }
        let (_, yc) = self.via_centre();
        for (number, end, x) in [(1, FeedEnd::Entry, self.port1_x_m()), (2, FeedEnd::Exit, self.port2_x_m())] {
            if let Some(feed) = self.feed(end) {
                push(Annotation::Port { number }, x, yc, feed.z_m);
            }
        }
        let barrels = self.barrel_centres();
        let (bx, by) = barrels.first().copied().unwrap_or(self.via_centre());
        if let Some((lo, hi)) = self.barrel_z_range() {
            for stub in self.stubs() {
                let z = match stub.side {
                    BoardSide::Top => hi - 0.5 * stub.length_m,
                    BoardSide::Bottom => lo + 0.5 * stub.length_m,
                };
                push(
                    Annotation::Stub {
                        side: stub.side,
                        length_m: stub.length_m,
                        quarter_wave_hz: stub.quarter_wave_hz,
                    },
                    bx + self.barrel_radius_m(),
                    by,
                    z,
                );
            }
        }
        let face = |side| {
            let (lo, hi) = (spans.iter().map(|s| s.0).fold(f64::INFINITY, f64::min), spans.iter().map(|s| s.1).fold(f64::NEG_INFINITY, f64::max));
            if side == BoardSide::Top { hi } else { lo }
        };
        for (backdrill, side) in [(self.backdrill_top, BoardSide::Top), (self.backdrill_bottom, BoardSide::Bottom)] {
            if let Some(bd) = backdrill {
                push(Annotation::Backdrill { side }, bx + bd.radius_m(), by, face(side));
            }
        }
        let ring = self.return_via_positions();
        if let (Some(&(x, y)), Some((a, _))) = (ring.first(), self.return_via_span_indices()) {
            let problems = problems.iter().filter(|p| p.is_some()).count();
            push(Annotation::ReturnVias { count: ring.len(), problems }, x, y, spans[a].1);
        }
        if let (Ok(Some(layout)), Some(fence)) = (self.fence_layout(), self.fence()) {
            let first = layout.vias().next();
            if let (Some((x, y)), Some((a, _))) = (first, self.span_indices(fence.via.span)) {
                push(Annotation::Fence { count: layout.vias().count(), pitch_m: layout.pitch_m }, x, y, spans[a].1);
            }
        }
        labels
    }
}

fn is_copper(scene: &ContinuousScene, material: Option<MaterialId>) -> bool {
    material
        .and_then(|m| scene.material(m))
        .is_some_and(|m| m.kind == MaterialKind::Pec)
}

/// `shape` with its heights drawn by `z_map`. Exact for the shapes a via is built from: boxes,
/// sheets across `z`, upright cylinders and boxes turned about `z`. Others keep their size and
/// move to their drawn height.
fn stretch_shape(shape: &Shape, z_map: &ZMap) -> Shape {
    let range = |z0: f64, z1: f64| (z_map.map(z0), z_map.map(z1));
    match shape {
        Shape::Box { min, max } => {
            let (z0, z1) = range(min.z, max.z);
            Shape::Box {
                min: Vector3::new(min.x, min.y, z0),
                max: Vector3::new(max.x, max.y, z1),
            }
        }
        Shape::Sheet { normal: Axis3D::Z, coord, u_range, v_range } => Shape::Sheet {
            normal: Axis3D::Z,
            coord: z_map.map(*coord),
            u_range: *u_range,
            v_range: *v_range,
        },
        Shape::Sheet2d { normal: Axis3D::Z, coord, profile } => Shape::Sheet2d {
            normal: Axis3D::Z,
            coord: z_map.map(*coord),
            profile: profile.clone(),
        },
        Shape::Cylinder { axis: Axis3D::Z, center, radius, height } => {
            let (z0, z1) = range(center.z - 0.5 * height, center.z + 0.5 * height);
            Shape::Cylinder {
                axis: Axis3D::Z,
                center: Vector3::new(center.x, center.y, 0.5 * (z0 + z1)),
                radius: *radius,
                height: z1 - z0,
            }
        }
        Shape::Transformed { inner, translation, rotation } => match inner.as_ref() {
            Shape::Box { min, max } => {
                let (z0, z1) = range(translation.z + min.z, translation.z + max.z);
                let half = 0.5 * (z1 - z0);
                Shape::Transformed {
                    inner: Box::new(Shape::Box {
                        min: Vector3::new(min.x, min.y, -half),
                        max: Vector3::new(max.x, max.y, half),
                    }),
                    translation: Vector3::new(translation.x, translation.y, 0.5 * (z0 + z1)),
                    rotation: *rotation,
                }
            }
            _ => Shape::Transformed {
                inner: inner.clone(),
                translation: Vector3::new(translation.x, translation.y, z_map.map(translation.z)),
                rotation: *rotation,
            },
        },
        other => {
            let aabb = other.aabb();
            let c = 0.5 * (aabb.min.z + aabb.max.z);
            let dz = z_map.map(c) - c;
            other.clone().transformed([0.0, 0.0, dz], cgmath::Quaternion::new(1.0, 0.0, 0.0, 0.0))
        }
    }
}
