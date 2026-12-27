//! What a preview draws, as plain data: the board as an ordered list of tagged solids and cuts, with the layers
//! stretched so thin ones stay visible, anchors for labels, and dimensions. For any renderer: the 3D widget, a test, or
//! a mesh exported from Python.
//!
//! The steps are painted in order: a solid adds its part, and a cut takes away from the solids before it, only from
//! copper ones or from everything. [`Preview::cuts_of`] lists the cuts that reach a solid.

use std::fmt::Debug;

use cgmath::Vector3;
use ec_fdtd_3d::{Aabb, Profile2d, Shape};
use gpu_common::primitives::Axis3D;
use pcb_stackup::{DielectricKind, LengthUnit, PcbStackup, StackupLayerKind};

/// How much to stretch the board's height for drawing it. Real boards are thin beside their traces,
/// and a 20 µm solder mask next to a 1.2 mm core vanishes at true scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZStretch {
    /// The drawn board is at least this tall for its width across the traces.
    pub height_per_width: f64,
    /// Every dielectric gets at least this share of the drawn height, and a solder mask half of it.
    pub min_layer_share: f64,
    /// Every copper layer with thickness gets at least this share.
    pub min_copper_share: f64,
}

impl Default for ZStretch {
    fn default() -> Self {
        Self {
            height_per_width: 0.6,
            min_layer_share: 0.12,
            min_copper_share: 0.02,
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

    /// The stretch for drawing `stackup`, whose layers reach over `spans`, on a board `width_m` wide.
    pub fn of_stackup(stackup: &PcbStackup, spans: &[(f64, f64)], width_m: f64, stretch: ZStretch) -> Self {
        // Layers bottom up, with the share of the drawn height each is due.
        let mut layers: Vec<(f64, f64, f64)> = stackup
            .layers
            .iter()
            .zip(spans)
            .filter(|(_, (z0, z1))| z1 > z0)
            .map(|(layer, &(z0, z1))| {
                let floor = match layer.kind {
                    StackupLayerKind::Dielectric { kind: DielectricKind::Dielectric, .. } => stretch.min_layer_share,
                    StackupLayerKind::Dielectric { kind: DielectricKind::SolderMask, .. } => {
                        0.5 * stretch.min_layer_share
                    }
                    StackupLayerKind::Copper { .. } => stretch.min_copper_share,
                };
                (z0, z1, floor)
            })
            .collect();
        if layers.is_empty() {
            return Self::identity();
        }
        layers.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = layers.iter().map(|(z0, z1, _)| z1 - z0).sum();
        let height = total.max(stretch.height_per_width * width_m);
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
        Self {
            real,
            shown,
            outside: height / total,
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
    /// The stitching fence of a via, or the guards of a line with their vias.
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

/// How a part is drawn: its colour, and whether it can be seen through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    Dielectric,
    SolderMask,
    /// A ground plane. One that `hides` what the drawing is about can be seen through, unless that is switched off.
    Plane {
        hides: bool,
    },
    /// Ground copper on a signal layer, which `hides` things as a plane does.
    Pour {
        hides: bool,
    },
    Trace,
    Pad {
        functional: bool,
    },
    Via,
    /// Copper that is in the way, such as a stub.
    Unwanted,
    /// Something that can't be made as it is.
    Problem,
    /// What a cut takes away.
    Cut,
    Other,
}

/// What a step of a preview is.
pub trait Part: Clone + Debug + PartialEq {
    fn look(&self) -> Look;

    /// The single feature it belongs to; a cut belongs to what it carves.
    fn features(&self) -> Features;

    /// The one layer it is on, by its index in the stackup.
    fn layer(&self) -> Option<usize>;
}

/// The place of a size in the height of the board.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackRole {
    Dielectric,
    Copper,
}

/// What a dimension measures.
pub trait Size: Copy + Debug + PartialEq {
    /// The symbol that the page's parameter fields and the preview use for it. What belongs to one layer has the number
    /// of its row in the stackup.
    fn symbol(&self) -> String;

    /// Too small to show unless it is the one being edited.
    fn is_detail(&self) -> bool {
        false
    }

    /// For the height of a layer, which is part of the chain of them all.
    fn stack_role(&self) -> Option<StackRole> {
        None
    }
}

/// What a label says of a layer. The height is real, not stretched.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LayerName<'a> {
    Copper { layer: usize, name: &'a str },
    Dielectric { layer: usize, height_m: f64, epsilon_r: f64 },
}

impl LayerName<'_> {
    pub fn layer(&self) -> usize {
        match *self {
            Self::Copper { layer, .. } | Self::Dielectric { layer, .. } => layer,
        }
    }
}

/// The colour of a label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoteTone {
    Strong,
    Normal,
    Warn,
    Error,
}

/// Where a label goes from the point that it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotePlace {
    Above,
    Right,
    AboveRight,
}

/// A label that isn't the name of a layer.
#[derive(Clone, Debug, PartialEq)]
pub struct NoteText {
    pub text: String,
    pub tone: NoteTone,
    pub place: NotePlace,
    /// Those with a lower rank get their room first.
    pub rank: u8,
}

/// What a label says.
pub trait Note: Clone + Debug + PartialEq {
    /// For the name of a layer.
    fn layer_name(&self) -> Option<LayerName<'_>>;

    /// For every other label.
    fn text(&self, unit: LengthUnit) -> Option<NoteText>;
}

/// The size being edited or pointed at, and how to look at it.
pub trait Edited: Copy + Debug + PartialEq {
    type Size: Size;

    /// The view that shows it best.
    fn view(self) -> PreviewView;

    /// The features it belongs to, of one layer only with [`Self::layer`].
    fn features(self) -> Features;

    fn layer(self) -> Option<usize>;

    /// What to fit in the view: enough round the part to see it change.
    fn framed(self) -> Features;

    /// Small enough to look at from close by, rather than with the rest of its parts.
    fn is_close_up(self) -> bool;

    /// Whether `size` is what it changes.
    fn shows(self, size: &Self::Size) -> bool;
}

/// Puts together what is particular to one kind of design.
pub trait DesignKind: 'static {
    type Part: Part;
    type Size: Size;
    type Note: Note;
    type Edited: Edited<Size = Self::Size>;

    /// The views that have a button.
    const VIEWS: &'static [PreviewView];
    /// The features that have a button to focus on them, with their names.
    const FOCUSES: &'static [(Features, &'static str)];
    /// How much more opaque solder mask is than the dielectrics.
    const MASK_OPACITY: f32 = 1.6;
}

/// A standard direction to look from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewView {
    /// From above the front left corner.
    Iso,
    /// Straight down.
    Top,
    /// From the front, across the traces.
    Front,
    /// From the port 1 end, along the traces.
    Side,
    /// Along the traces from their far end, where `y` goes to the right as in a cross-section.
    End,
}

impl PreviewView {
    pub fn label(self) -> &'static str {
        match self {
            Self::Iso => "Iso",
            Self::Top => "Top",
            Self::Front => "Front",
            Self::Side => "Side",
            Self::End => "End",
        }
    }

    /// Round `z` from `+x`, and above the plane of the board (radians).
    pub fn angles(self) -> (f32, f32) {
        let deg = f32::to_radians;
        match self {
            Self::Iso => (deg(-115.0), deg(28.0)),
            Self::Top => (deg(-90.0), deg(89.5)),
            Self::Front => (deg(-90.0), 0.0),
            Self::Side => (deg(180.0), 0.0),
            Self::End => (0.0, 0.0),
        }
    }
}

/// One painter's step of a preview.
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewSolid<P> {
    pub part: P,
    /// Stretched by the preview's [`ZMap`].
    pub shape: Shape,
    pub step: Step,
}

/// What a step does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// Adds copper or a dielectric.
    Add { copper: bool },
    /// Cuts back to air: only copper painted before it when `copper_only`, else everything.
    Cut { copper_only: bool },
    /// Cuts the holes of a grid into the copper painted before it, all over the height of the shape.
    CutGrid(HoleGrid),
}

/// Square holes with bars between them, as in a hatched plane. It goes on without end, so that it costs the same however
/// fine it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoleGrid {
    /// Where the middles of two bars cross (metres).
    pub crossing: [f64; 2],
    /// From the middle of one bar to that of the next (metres).
    pub pitch_m: f64,
    /// The side of a hole (metres).
    pub hole_m: f64,
    /// Of the bars to `x`, anticlockwise (radians).
    pub angle: f64,
}

impl HoleGrid {
    /// The point `along` one set of bars and `across` it from the crossing, in metres.
    pub fn at(&self, along: f64, across: f64) -> [f64; 2] {
        let (sin, cos) = self.angle.sin_cos();
        [self.crossing[0] + cos * along - sin * across, self.crossing[1] + sin * along + cos * across]
    }

    pub fn is_hole(&self, x: f64, y: f64) -> bool {
        let (sin, cos) = self.angle.sin_cos();
        let (dx, dy) = (x - self.crossing[0], y - self.crossing[1]);
        let from_middle = |d: f64| (d.rem_euclid(self.pitch_m) - 0.5 * self.pitch_m).abs();
        let half = 0.5 * self.hole_m;
        from_middle(cos * dx + sin * dy) < half && from_middle(cos * dy - sin * dx) < half
    }
}

/// A label and the point it belongs to, in drawn (stretched) coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewLabel<N> {
    pub annotation: N,
    pub anchor: Vector3<f64>,
    pub features: Features,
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
    /// Between `from` and `to` in any direction. It is marked where it is, not beside the picture.
    Straight,
}

/// A dimension: what it measures, between which drawn points, and the real length it stands for.
///
/// A copper sheet drawn without thickness has `from == to`: the drawing decides how thick it
/// shows.
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewDimension<S> {
    pub dimension: S,
    pub features: Features,
    pub measure: Measure,
    pub from: Vector3<f64>,
    pub to: Vector3<f64>,
    pub value_m: f64,
}

/// A line on the board that says what a dimension is the size of, such as the circle that vias are on. It is there
/// while the dimension is.
#[derive(Clone, Debug, PartialEq)]
pub struct Outline<S> {
    pub dimension: S,
    /// Drawn points, in order. The first one again at the end closes it.
    pub points: Vec<Vector3<f64>>,
}

/// The board ready to draw. See the module docs.
#[derive(Clone, Debug, PartialEq)]
pub struct Preview<P, S, N> {
    pub solids: Vec<PreviewSolid<P>>,
    pub labels: Vec<PreviewLabel<N>>,
    pub dimensions: Vec<PreviewDimension<S>>,
    pub outlines: Vec<Outline<S>>,
    pub z_map: ZMap,
    /// Everything added, drawn.
    pub bounds: Aabb,
}

impl<P, S, N> Preview<P, S, N> {
    /// The cuts that take away from solid `index`: later cuts, of copper only when it is copper.
    pub fn cuts_of(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        let copper = matches!(self.solids.get(index).map(|s| s.step), Some(Step::Add { copper: true }));
        self.solids
            .iter()
            .enumerate()
            .skip(index + 1)
            .filter(move |(_, s)| match s.step {
                Step::Cut { copper_only } => copper || !copper_only,
                Step::CutGrid(_) => copper,
                Step::Add { .. } => false,
            })
            .map(|(j, _)| j)
    }

    /// The solids that are `part`s matching `pred`.
    pub fn parts(&self, pred: impl Fn(&P) -> bool) -> impl Iterator<Item = &PreviewSolid<P>> {
        self.solids.iter().filter(move |s| pred(&s.part))
    }

    /// What everything that `solids` add takes up.
    pub fn bounds_of(solids: &[PreviewSolid<P>]) -> Option<Aabb> {
        let added = solids.iter().filter(|s| matches!(s.step, Step::Add { .. })).map(|s| s.shape.aabb());
        added.reduce(|a, b| {
            Aabb::new(
                Vector3::new(a.min.x.min(b.min.x), a.min.y.min(b.min.y), a.min.z.min(b.min.z)),
                Vector3::new(a.max.x.max(b.max.x), a.max.y.max(b.max.y), a.max.z.max(b.max.z)),
            )
        })
    }
}

/// `shape` with its heights drawn by `z_map`. Exact for the shapes that vias and lines are built from: boxes,
/// sheets across `z`, upright cylinders and prisms, polygons along `x` and boxes turned about `z`. Others keep their size and
/// move to their drawn height.
pub fn stretch_shape(shape: &Shape, z_map: &ZMap) -> Shape {
    let range = |z0: f64, z1: f64| (z_map.map(z0), z_map.map(z1));
    match shape {
        // Along the board, with its heights in the profile
        Shape::Extruded2d { axis: Axis3D::X, range, profile: Profile2d::Polygon { vertices } } => {
            let vertices = vertices.iter().map(|&[y, z]| [y, z_map.map(z)]).collect();
            Shape::Extruded2d { axis: Axis3D::X, range: *range, profile: Profile2d::Polygon { vertices } }
        }
        Shape::Extruded2d { axis: Axis3D::Z, range: (z0, z1), profile } => {
            Shape::Extruded2d { axis: Axis3D::Z, range: range(*z0, *z1), profile: profile.clone() }
        }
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
