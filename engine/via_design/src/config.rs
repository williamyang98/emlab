//! [`ViaConfig`]: the pure-data descriptor for a 3D PCB via transition, owning validation,
//! analytical reference formulas, [`ContinuousScene`] construction, and [`Mesher`] setup.

use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    f64::consts::{PI, TAU},
};

use cgmath::{Quaternion, Rad, Rotation3};
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, Material, Measure, MeshGrid, MeshReport, Mesher,
    Profile2d, Shape, cpml::PmlConfig,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};
use pcb_stackup::{
    CopperContent, CopperWeight, DielectricKind, DielectricSummary, LayerEdit, PcbStackup, StackupLayer,
    StackupLayerKind,
};
use rf_math::{
    C0_SI, CopperSurface, CoupledMicrostripAnalytics, DiffCoaxAnalytics, MicrostripAnalytics, coax_cage_impedance,
    coax_rods_impedance_2d, coupled_microstrip_kirschning_jensen,
    coupled_microstrip_width_for_zdiff, coupled_stripline_cohn, diff_coax_cage_impedance_2d,
    grounded_cpw_z0, max_loss_tangent, microstrip_hammerstad_jensen, stripline_cohn, TdrSection,
    microstrip_width_for_z0,
};

use crate::{ViaSearchParam, feed2d::KnownFeeds, kept::Kept};

/// Cells per wavelength at the pulse's highest frequency, away from the conductors.
pub const LINE_CELLS_PER_WAVELENGTH: f64 = 15.0;

/// The four barrel-to-return-via voltage paths on each measurement plane: along `axis`, out
/// from the barrel (`+1`) or in towards it (`-1`, so the probe reads the voltage negated). The
/// microstrips feed the via from one side, so near the ground planes the field round the barrel
/// is lopsided; the four-way average cancels the first three azimuthal harmonics of that.
pub const VOLTAGE_PATHS: [(Axis3D, f64); 4] = [
    (Axis3D::X, 1.0),
    (Axis3D::Y, 1.0),
    (Axis3D::X, -1.0),
    (Axis3D::Y, -1.0),
];

// These solves take up to 20 ms, and pages show their results in every frame.
static CORES: Kept<Result<f64, String>> = Kept::new();
static PAIR_CORES: Kept<Result<DiffCoaxAnalytics, String>> = Kept::new();

pub(crate) fn forget_cores() {
    CORES.clear();
    PAIR_CORES.clear();
}

/// One axis-aligned leg of a core voltage path ([`ViaConfig::core_voltage_paths`]), from `from`
/// to `to` relative to the via centre. A probe along it reads the voltage from its low end to its
/// high end; `sign` turns that into the voltage from `from` to `to`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoreVoltageLeg {
    pub axis: Axis3D,
    pub sign: f64,
    pub from: (f64, f64),
    pub to: (f64, f64),
}

/// Single-ended via or edge-coupled differential via pair with independent trace gap and 45°
/// dogbone fanout.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ViaTopology {
    /// Single signal barrel with single-ended entry/exit microstrips.
    SingleEnded,
    /// Symmetric `+` / `−` differential via pair separated by `via_pitch_m` along `Y`, fed by
    /// parallel coupled microstrips with edge-to-edge spacing `trace_gap_m` and 45° dogbone
    /// fanouts into the via pads.
    Differential {
        /// Centre-to-centre spacing between the `+` and `−` signal via barrels along `Y` (metres).
        via_pitch_m: f64,
        /// Edge-to-edge gap between the traces (metres). Those of the exit can have
        /// [one of their own](ViaConfig::exit_trace_gap_m).
        trace_gap_m: f64,
    },
}

/// How the width of a feed trace is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TraceWidth {
    /// The width that gives this impedance (`Z0`, or `Z_diff` for a pair) on the trace's own
    /// layer, from the 2D solver.
    AutoTargetOhms(f64),
    /// Explicit physical trace width in metres.
    FixedM(f64),
    /// Exit trace only: as wide as the entry trace, whatever impedance that gives on its layer.
    SameAsEntry,
}

/// Ground copper poured over a signal layer around its traces and pads, as on a grounded
/// coplanar (GCPW) board. Round the via it leaves the layer's antipad open.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoplanarPour {
    /// Clearance from a trace's edge (or a pair's outer edges) to the pour (metres).
    pub trace_gap_m: f64,
    /// That of the exit trace, or `None` for the same as the entry's.
    #[serde(default)]
    pub exit_trace_gap_m: Option<f64>,
    /// Ground vias along the pour's edges beside the traces, tying it to the other ground.
    pub fence: Option<StitchingFence>,
}

impl Default for CoplanarPour {
    fn default() -> Self {
        Self {
            trace_gap_m: 0.25e-3,
            exit_trace_gap_m: None,
            fence: None,
        }
    }
}

impl CoplanarPour {
    /// Clearance from the trace at `end` to pour on its layer (metres).
    pub fn trace_gap_at(&self, end: FeedEnd) -> f64 {
        let own = self.exit_trace_gap_m.filter(|_| end == FeedEnd::Exit);
        own.unwrap_or(self.trace_gap_m)
    }
}

/// Rows of ground vias along both sides of the pour's channel round a trace (or a pair), tying
/// the pour to the planes so it can't carry a mode of its own. Each row is evenly spaced at the
/// fence's pitch, starting at the port and running in towards the via until it meets the via's
/// clearances or return vias, so as little of each trace as possible goes unfenced. Spots that
/// would meet signal copper or a return via are left empty rather than moving the rest.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StitchingFence {
    /// Centre-to-centre spacing along a row.
    pub pitch: FencePitch,
    /// Copper left between the pour's edge (the gap round the trace) and a via's edge (metres).
    pub edge_offset_m: f64,
    /// Via size, shape and drill span; the span must join the pour to a plane.
    pub via: GroundViaSpec,
    pub meshing: FenceMeshing,
}

impl Default for StitchingFence {
    /// Square through-hole vias 0.3 mm across, 0.15 mm in from the pour's edge, at λ/20 for
    /// 10 GHz (an RF fence).
    fn default() -> Self {
        Self {
            pitch: FencePitch::PerWavelength {
                per_wavelength: FencePitch::RF_PER_WAVELENGTH,
                freq_hz: 10e9,
            },
            edge_offset_m: 0.15e-3,
            via: GroundViaSpec {
                diameter_m: 0.3e-3 * 2.0 * SQUARE_VIA_EQUIVALENT_RADIUS,
                shape: ViaShape::Square,
                span: ViaSpan::Through,
            },
            meshing: FenceMeshing::Exact,
        }
    }
}

/// How a [`StitchingFence`]'s pitch is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum FencePitch {
    /// A set centre-to-centre spacing (metres).
    Fixed(f64),
    /// The largest spacing no more than `λ / per_wavelength` at `freq_hz`, the highest frequency
    /// the fence must hold, with `λ = c / (f √εr)` in the most permittive dielectric the fence
    /// passes through (a conservative stand-in for the effective permittivity).
    PerWavelength { per_wavelength: f64, freq_hz: f64 },
}

impl FencePitch {
    /// `λ / 20`: an RF fence, keeping the pour from resonating up to the frequency.
    pub const RF_PER_WAVELENGTH: f64 = 20.0;
    /// `λ / 10`: an edge or EMI fence (`λ / 8` to `λ / 10` are usual).
    pub const EMI_PER_WAVELENGTH: f64 = 10.0;
}

/// How a [`StitchingFence`] meets the mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FenceMeshing {
    /// The vias where the layout puts them, evenly spaced. Their faces become grid lines like
    /// any other shape's; square vias keep that to a few lines per via.
    Exact,
    /// Each via's edges snapped onto grid lines the rest of the board already needs, adding no
    /// lines or cells. A via comes out at least one cell across and moves by up to half a
    /// cell, so the spacing is only as even as the grid.
    Snapped,
}

/// Where a [`StitchingFence`]'s vias go, from [`ViaConfig::fence_layout`].
#[derive(Clone, Debug, PartialEq)]
pub struct FenceLayout {
    /// The resolved centre-to-centre spacing (metres).
    pub pitch_m: f64,
    /// The permittivity the pitch was worked out in, for [`FencePitch::PerWavelength`].
    pub epsilon_r: f64,
    /// Each row's via centres (world `(x, y)`), from the port end in towards the via. Empty
    /// spots, where a via would meet something, are left out.
    pub rows: Vec<Vec<(f64, f64)>>,
}

impl FenceLayout {
    /// Every via centre, row after row.
    pub fn vias(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.rows.iter().flatten().copied()
    }
}

/// A face of the board.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoardSide {
    Top,
    Bottom,
}

impl BoardSide {
    pub fn label(self) -> &'static str {
        match self {
            Self::Top => "top",
            Self::Bottom => "bottom",
        }
    }
}

/// One end of the signal path: the entry trace (port 1) or the exit trace (port 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeedEnd {
    Entry,
    Exit,
}

impl FeedEnd {
    pub const ALL: [Self; 2] = [Self::Entry, Self::Exit];

    /// The number of the port at this end.
    pub fn port(self) -> usize {
        match self {
            Self::Entry => 1,
            Self::Exit => 2,
        }
    }
}

/// Copper layers a via is drilled between, by their index in the stackup: the number that the page shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ViaSpan {
    /// Drilled through the whole board, from the top copper layer to the bottom one.
    Through,
    /// Drilled from copper layer `top` down to copper layer `bottom`, both included. Blind when
    /// one end is on a surface layer, buried when neither is.
    Layers { top: usize, bottom: usize },
}

/// How a drilled span sits in the board, which decides what a fab charges for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaKind {
    /// From the top copper layer to the bottom one: every fab makes these.
    Through,
    /// From one surface layer to an inner layer.
    Blind,
    /// Between two inner layers, out of sight from both faces.
    Buried,
}

impl ViaKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Through => "through-hole",
            Self::Blind => "blind",
            Self::Buried => "buried",
        }
    }
}

/// Drilling the plating back out of the unused end of a via from one face of the board, to
/// shorten its stub.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Backdrill {
    /// Barrel the fab leaves past the feed layer so it never cuts into it (metres).
    pub residual_stub_m: f64,
    /// Diameter of the backdrill, larger than the via's own drill (metres).
    pub diameter_m: f64,
}

impl Backdrill {
    /// Barrel that fabs commonly leave past the feed layer (metres).
    pub const COMMON_RESIDUAL_STUB_M: f64 = 0.15e-3;

    /// A common fab spec for a via drilled `drill_diameter_m` wide: 0.15 mm left past the layer,
    /// drilled 0.2 mm over the hole size.
    pub fn for_drill(drill_diameter_m: f64) -> Self {
        Self {
            residual_stub_m: Self::COMMON_RESIDUAL_STUB_M,
            diameter_m: drill_diameter_m + 0.2e-3,
        }
    }

    pub fn radius_m(&self) -> f64 {
        0.5 * self.diameter_m
    }
}

/// Barrel left past a feed layer. It hangs off the signal path as an open-ended stub.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViaStub {
    pub side: BoardSide,
    pub length_m: f64,
    /// Thickness-weighted permittivity of the dielectrics the stub runs through.
    pub epsilon_r_eff: f64,
    /// First quarter-wave resonance, `c / (4 L sqrt(εr))`, where the stub notches S21. The pads'
    /// capacitance pulls the real notch somewhat lower.
    pub quarter_wave_hz: f64,
}

/// The transmission line a feed trace forms with its reference plane or planes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FeedLine {
    /// A plane on one side of the trace only.
    Microstrip { height_m: f64, epsilon_r: f64 },
    /// Planes on both sides of the trace.
    Stripline {
        height_below_m: f64,
        er_below: f64,
        height_above_m: f64,
        er_above: f64,
    },
}

/// Where a feed trace sits in the stackup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feed {
    /// Index in `stackup.layers` of the trace's copper layer.
    pub layer_idx: usize,
    /// Index in `stackup.layers` of the nearest plane, which the port is driven against.
    pub ref_plane_idx: usize,
    /// `z` of the trace's face towards its reference plane.
    pub z_m: f64,
    /// `z` of the reference plane's face towards the trace.
    pub ref_z_m: f64,
    pub line: FeedLine,
}

impl Feed {
    /// Dielectric between the trace and its reference plane.
    pub fn height_m(&self) -> f64 {
        (self.z_m - self.ref_z_m).abs()
    }
}

/// A lumped port at `x` across a trace of width `w` centred on `y`, from the trace down (or up)
/// to its reference plane.
fn port_box(x: f64, y: f64, w: f64, feed: &Feed) -> Aabb {
    let (z0, z1) = (feed.z_m.min(feed.ref_z_m), feed.z_m.max(feed.ref_z_m));
    Aabb::cuboid([x, y - 0.5 * w, z0], [x, y + 0.5 * w, z1])
}

/// Return via angles from auto placement, or why there is no room.
type PlacedAngles = Result<Vec<f64>, String>;

/// One feed trace as a ground via sees it: the straight run as a box, the dogbones as segments
/// of half-width `half_w`, and the gap to keep.
#[derive(Clone, Debug)]
struct TraceKeepOut {
    message: String,
    gap: f64,
    half_w: f64,
    lo: (f64, f64),
    hi: (f64, f64),
    dogbones: Vec<((f64, f64), (f64, f64))>,
}

/// What a ground via of one size and span must keep clear of on a [`ViaConfig`], from
/// [`ViaConfig::ground_via_obstacles`].
#[derive(Clone, Debug)]
pub struct GroundViaObstacles {
    reach: f64,
    x_range: (f64, f64),
    y_range: (f64, f64),
    barrels: Vec<(f64, f64)>,
    /// Antipad or backdrill radius, whichever is larger.
    antipad_r: f64,
    /// Half the width of the slot between the barrels of a pair.
    slot_r: Option<f64>,
    /// Keep-out radius round each barrel, per drilled signal layer, with its message.
    pads: Vec<(f64, String)>,
    traces: Vec<TraceKeepOut>,
    error: Option<String>,
}

impl GroundViaObstacles {
    /// Why a via centred at world `p` can't go there, or `None`.
    pub fn conflict(&self, (x, y): (f64, f64)) -> Option<String> {
        if let Some(e) = &self.error {
            return Some(e.clone());
        }
        let r = self.reach;
        if x <= self.x_range.0 || x >= self.x_range.1 || y <= self.y_range.0 || y >= self.y_range.1
        {
            return Some("runs off the board or into a port".to_owned());
        }
        for &(cx, cy) in &self.barrels {
            let d = (x - cx).hypot(y - cy) - r;
            if d <= self.antipad_r {
                return Some("reaches into a signal antipad".to_owned());
            }
            if let Some((_, why)) = self.pads.iter().find(|(keep, _)| d <= *keep) {
                return Some(why.clone());
            }
        }
        if let (Some(slot_r), &[a, b]) = (self.slot_r, self.barrels.as_slice())
            && distance_to_segment((x, y), a, b) - r <= slot_r
        {
            return Some("reaches into the slot between the signal vias".to_owned());
        }
        for t in &self.traces {
            if distance_to_box((x, y), t.lo, t.hi) <= r + t.gap
                || t.dogbones
                    .iter()
                    .any(|&(a, b)| distance_to_segment((x, y), a, b) - t.half_w <= r + t.gap)
            {
                return Some(t.message.clone());
            }
        }
        None
    }
}

/// `n` angles spread evenly over the total length of `arcs` (`(start, end)` in radians), at the
/// middle of `n` equal shares. `None` when there is no room.
fn spread_over_arcs(arcs: &[(f64, f64)], n: usize) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let total: f64 = arcs.iter().map(|(a, b)| b - a).sum();
    if total <= 1e-12 {
        // Single free angles only: one via on each, if there are enough.
        return (arcs.len() >= n).then(|| arcs.iter().take(n).map(|a| a.0).collect());
    }
    let share = total / n as f64;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let mut at = (k as f64 + 0.5) * share;
        for &(a, b) in arcs {
            if at <= b - a {
                out.push(a + at);
                break;
            }
            at -= b - a;
        }
    }
    (out.len() == n).then_some(out)
}

/// Distance from `p` to the axis-aligned box with corners `lo` and `hi` (`0` inside).
fn distance_to_box(p: (f64, f64), lo: (f64, f64), hi: (f64, f64)) -> f64 {
    let dx = (lo.0 - p.0).max(p.0 - hi.0).max(0.0);
    let dy = (lo.1 - p.1).max(p.1 - hi.1).max(0.0);
    dx.hypot(dy)
}

/// Distance from `p` to the segment from `a` to `b`.
fn distance_to_segment(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p.0 - (a.0 + t * dx)).hypot(p.1 - (a.1 + t * dy))
}

fn no_feed_message(end: FeedEnd) -> String {
    let which = match end {
        FeedEnd::Entry => "entry",
        FeedEnd::Exit => "exit",
    };
    format!("the {which} layer must be a signal layer with a ground plane to reference")
}

/// Bisects for the width where `z_of_width` (falling with width) hits `target_ohms`, over
/// `0.01..50` times `scale_m`.
fn width_for_ohms(
    target_ohms: f64,
    scale_m: f64,
    z_of_width: impl Fn(f64) -> Result<f64, String>,
) -> Result<f64, String> {
    let (mut lo, mut hi) = (0.01 * scale_m, 50.0 * scale_m);
    if !(z_of_width(hi)?..=z_of_width(lo)?).contains(&target_ohms) {
        return Err(format!("{target_ohms} Ω is out of reach for this feed layer"));
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if z_of_width(mid)? > target_ohms {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// From a pad to the pour in the antipads that [`ViaConfig::with_poured_feeds`] makes (metres).
pub const POUR_PAD_GAP_M: f64 = 0.25e-3;

/// Smallest copper-to-copper clearance kept between a return via and a trace or pad on a layer
/// without pour (metres). On a poured layer the pour's own gaps apply.
pub const MIN_COPPER_CLEARANCE_M: f64 = 0.1e-3;

/// Equivalent radius of a square conductor of side `s` is `0.5902 s` (its capacitance matches a
/// round one of that radius), so a square via of the same equivalent radius as a drill of
/// radius `r` has side `r / 0.5902`.
pub const SQUARE_VIA_EQUIVALENT_RADIUS: f64 = 0.5902;

/// Cross-section of a ground via.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ViaShape {
    Round,
    /// A square of the same equivalent radius, which ends on grid lines and so cuts no cells.
    Square,
}

/// The openings of a pair in the planes and the pour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AntipadShape {
    /// A circle round each barrel. They overlap if they are wider than the pitch.
    #[default]
    Round,
    /// One slot round both barrels, as wide as the circles would be.
    Slot,
}

impl AntipadShape {
    pub const ALL: [Self; 2] = [Self::Round, Self::Slot];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Round => "round",
            Self::Slot => "slot",
        }
    }
}

/// Size, shape and drill span of a ground via.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroundViaSpec {
    /// Drill diameter (metres). A square via stands in for a round one of this diameter: its side is
    /// `0.5 * diameter_m / SQUARE_VIA_EQUIVALENT_RADIUS`.
    pub diameter_m: f64,
    pub shape: ViaShape,
    /// Copper layers the via is drilled between (through-hole for a cheap fab).
    pub span: ViaSpan,
}

impl GroundViaSpec {
    /// Radius of the drill.
    pub fn radius_m(&self) -> f64 {
        0.5 * self.diameter_m
    }

    /// Half the side of a square via, or the radius of a round one.
    pub fn half_width_m(&self) -> f64 {
        match self.shape {
            ViaShape::Round => self.radius_m(),
            ViaShape::Square => 0.5 * self.radius_m() / SQUARE_VIA_EQUIVALENT_RADIUS,
        }
    }

    /// Radius of the circle the via fits in: what clearances are measured from.
    pub fn reach_m(&self) -> f64 {
        match self.shape {
            ViaShape::Round => self.radius_m(),
            ViaShape::Square => self.half_width_m() * 2f64.sqrt(),
        }
    }
}

/// Where the return vias sit round each signal barrel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RingAngles {
    /// `count` vias per barrel, spread evenly over the arcs of the ring where a via is allowed:
    /// clear of the traces, pads and pour gaps on every layer it is drilled through, and of the
    /// antipads. With [`ReturnViaRing::mirror`], a single via's ring is symmetric about the
    /// trace axis.
    Auto { count: usize },
    /// Angles in degrees from `+X`, counter-clockwise, round the barrel (the `+` barrel of a
    /// pair): set by hand, or by dragging the vias in the 3D preview.
    Explicit(Vec<f64>),
    /// Centres of all return vias relative to [`ViaConfig::via_centre`] (metres), as on an existing
    /// board: at any distance, and for a pair not mirrored. The traces of the board may go other ways
    /// than those here, so the vias only have to be clear of the barrels and of each other.
    Placed(Vec<(f64, f64)>),
}

impl RingAngles {
    /// Number of vias round each barrel, or of all that are [`Self::Placed`].
    pub fn count(&self) -> usize {
        match self {
            Self::Auto { count, .. } => *count,
            Self::Explicit(deg) => deg.len(),
            Self::Placed(at) => at.len(),
        }
    }
}

/// Ground vias on a ring round each signal barrel, returning its current between the planes. A
/// differential pair has a ring round each barrel, the `−` one the mirror image of the `+` one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReturnViaRing {
    /// Distance from the signal barrel's centre to each return via's centre (metres).
    pub distance_m: f64,
    pub via: GroundViaSpec,
    pub angles: RingAngles,
    /// Keep a single via's ring symmetric about the trace axis: auto placement spreads half the
    /// vias over the upper half and mirrors them, and dragging a via moves its mirror image too.
    /// A pair's `−` ring always mirrors the `+` one, whatever this says.
    pub mirror: bool,
}

impl ReturnViaRing {
    /// Distance from the barrel to the far side of the vias.
    pub fn outer_radius_m(&self) -> f64 {
        self.distance_m + self.via.reach_m()
    }

    /// Distance from the barrel to the near side of the vias.
    pub fn inner_radius_m(&self) -> f64 {
        self.distance_m - self.via.reach_m()
    }
}

impl Default for ReturnViaRing {
    /// Six through-hole vias, 1.15 mm out, on the free arcs beside the traces.
    fn default() -> Self {
        Self {
            distance_m: 1.15e-3,
            via: GroundViaSpec {
                diameter_m: 0.3e-3,
                shape: ViaShape::Round,
                span: ViaSpan::Through,
            },
            angles: RingAngles::Auto { count: 6 },
            mirror: true,
        }
    }
}

/// What one copper layer has of its own. A `None` follows [`ViaConfig::antipad_diameter_m`],
/// [`ViaConfig::antipad_shape`], [`ViaConfig::unused_pads`] or [`ViaConfig::pad_diameter_m`], as all other layers do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ViaLayer {
    /// Diameter of the opening in the plane or pour round each barrel (metres).
    pub antipad_diameter_m: Option<f64>,
    /// Shape of that opening. Has no effect on a single via.
    #[serde(default)]
    pub antipad_shape: Option<AntipadShape>,
    /// Whether the barrel has a pad here. Where a trace joins it, or where it ends on a signal layer, it
    /// always has one.
    pub pad: Option<bool>,
    /// Diameter of the pad, if the barrel has one here (metres).
    pub pad_diameter_m: Option<f64>,
}

/// Predicted discontinuity along the signal path from port 1 to port 2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransitionMarker {
    pub name: &'static str,
    /// Predicted round-trip time from port 1 (seconds), measured from the pulse peak.
    pub round_trip_s: f64,
    /// Cumulative physical distance along the signal path from port 1 (metres).
    pub distance_m: f64,
}

fn substrate_material(layer: &StackupLayer, epsilon_r: f32, kind: DielectricKind, stripe_idx: usize) -> Material {
    let color = match kind {
        DielectricKind::Dielectric if stripe_idx.is_multiple_of(2) => [0.16, 0.45, 0.24, 0.45],
        DielectricKind::Dielectric => [0.22, 0.54, 0.30, 0.42],
        DielectricKind::SolderMask => [0.08, 0.48, 0.20, 0.40],
    };
    Material::dielectric(&layer.name, epsilon_r, 0.0, 1.0, color)
        .with_loss_tangent(layer.loss_tangent().unwrap_or(0.0))
}

/// Complete physical and solver descriptor for a 3D multi-layer microstrip-to-via-to-microstrip
/// transition backed by [`PcbStackup`] (top entry microstrip → via through inner ground plane(s) →
/// bottom exit microstrip).
///
/// Designed as the stable front-end of the pipeline:
/// `ViaConfig::validate()` + `ViaConfig::build()` → [`ContinuousScene`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaConfig {
    /// Single-ended or differential via pair topology.
    pub topology: ViaTopology,
    /// Ordered top-to-bottom PCB stackup (`Copper: Signal/Ground`, `Dielectric`, surface `SolderMask`).
    /// A copper layer's thickness is that of everything on it: traces, dogbones, pads, pour or
    /// plane. At 0 they are thin sheets; see [`Self::meshed_copper_thickness_m`].
    pub stackup: PcbStackup,

    /// Layer of the entry trace and port 1, by its index in the stackup: the number that the page
    /// shows. A `Signal` layer above `exit_layer`.
    pub entry_layer: usize,
    /// Layer of the exit trace and port 2 (`Signal`, below `entry_layer`).
    pub exit_layer: usize,
    /// Copper layers the signal via is drilled between. It must reach both feed layers; the
    /// barrel left past either of them is a stub.
    pub drill: ViaSpan,
    /// Backdrill from the top face, shortening the stub above the entry layer.
    pub backdrill_top: Option<Backdrill>,
    /// Backdrill from the bottom face, shortening the stub below the exit layer.
    pub backdrill_bottom: Option<Backdrill>,
    /// Pads on the layers that the via passes without a trace, inside the antipads of planes and pour.
    /// CAD tools often draw them and fabs often remove them. They load the barrel with extra
    /// capacitance. A layer can have a choice of its own in `layers`.
    pub unused_pads: bool,
    /// What single copper layers have of their own, by their index in the stackup. See [`Self::edit_layer`].
    pub layers: BTreeMap<usize, ViaLayer>,
    /// Ground pour on the signal layers, cleared around the traces and pads. It is not tied to
    /// the planes yet, and an auto trace width does not account for it.
    pub pour: CoplanarPour,

    /// Diameter of the signal via's drill, which is that of its barrel (metres).
    pub drill_diameter_m: f64,
    /// Diameter of the via's round pads (metres). A layer can have one of its own in `layers`.
    pub pad_diameter_m: f64,
    /// Diameter of the antipads, the openings round each barrel in the planes and the pour that it
    /// passes (metres). A layer can have one of its own in `layers`.
    pub antipad_diameter_m: f64,
    /// Shape of the antipads of a pair. A layer can have one of its own in `layers`. Has no effect on a single via, see
    /// [`Self::has_slot_at`].
    #[serde(default)]
    pub antipad_shape: AntipadShape,
    /// Roughness of the copper of the traces and the ground beside them (metres): Rz, as in data sheets of foils. 0 is
    /// smooth copper, which still has a loss from its skin effect. `None` is copper without any loss. Only 2.5D has
    /// this loss: in 3D, all copper is perfect.
    #[serde(default)]
    pub copper_roughness_m: Option<f64>,
    /// Ground vias on a ring round each signal barrel, returning its current between the planes.
    /// Every via has them: without, the current spreads between the planes and is lost there.
    pub return_vias: ReturnViaRing,

    /// Reference impedance of ports 1 and 2 (ohms).
    pub port_ohms: f64,
    /// Width of the entry trace (port 1).
    pub trace_width: TraceWidth,
    /// Width of the exit trace (port 2), or `None` to choose it as `trace_width` does: the
    /// same width, or the same target impedance, which can need another width on its layer.
    pub exit_trace_width: Option<TraceWidth>,
    /// Edge-to-edge gap between a pair's exit traces (metres), or `None` for the same as the
    /// entry's. Has no effect on a single trace.
    #[serde(default)]
    pub exit_trace_gap_m: Option<f64>,
    /// Length of the entry trace from port 1 to the via centre (metres).
    pub entry_length_m: f64,
    /// Length of the exit trace from the via centre to port 2 (metres).
    pub exit_length_m: f64,
    /// Board margin past each port along `x` (metres).
    pub port_margin_m: f64,
    /// Total board width along `y` (metres).
    pub board_width_m: f64,
    /// Air padding above `L1` and below `L4` (metres).
    pub air_padding_m: f64,

    /// Target cell size at the via, traces, and ports in `x`/`y` (and `z`, clamped by
    /// `min_z_step_m`), in metres.
    pub resolution_m: f64,
    /// Finest `z` step in the outer prepreg / pad regions (metres).
    pub min_z_step_m: f64,
    /// Highest excited frequency of the Gaussian port pulse (Hz).
    pub f_max_hz: f64,
    /// Total simulated physical duration (seconds).
    pub duration_s: f64,
}

impl Default for ViaConfig {
    fn default() -> Self {
        Self::coax_4layer_default()
    }
}

impl ViaConfig {
    /// Standard 4-layer FR-4 coaxial via resolutions: 2, 4, 8, and 16 cells across the barrel.
    pub const SWEEP_M: [f64; 4] = [0.2e-3, 0.1e-3, 0.05e-3, 0.025e-3];

    /// More than any copper foil has.
    pub const MAX_COPPER_ROUGHNESS_M: f64 = 20e-6;

    /// The surface of the copper that the trace at `end` has. `None` if it has no loss.
    pub fn copper_surface(&self, end: FeedEnd) -> Option<CopperSurface> {
        let layer = self.stackup.layers.get(self.feed_idx(end)?)?;
        let conductivity_s_m = f64::from(layer.conductivity_s_m()?);
        self.copper_roughness_m.map(|roughness_m| CopperSurface { conductivity_s_m, roughness_m })
    }

    /// The baseline 4-layer FR-4 coaxial via at a chosen cell resolution (metres).
    pub fn coax_4layer(resolution_m: f64) -> Self {
        Self {
            topology: ViaTopology::SingleEnded,
            stackup: PcbStackup::standard_4layer(0.4e-3, 4.4, 3.2e-3, 4.4, 0.0),
            entry_layer: 0,
            exit_layer: 6,
            drill: ViaSpan::Through,
            backdrill_top: None,
            backdrill_bottom: None,
            unused_pads: false,
            antipad_shape: AntipadShape::Round,
            copper_roughness_m: None,
            layers: BTreeMap::new(),
            pour: CoplanarPour::default(),
            drill_diameter_m: 0.4e-3,
            pad_diameter_m: 0.8e-3,
            antipad_diameter_m: 1.4e-3,
            // The validation case: eight buried vias between the planes, evenly round the barrel
            // (with vias on both axes, where the core probes measure).
            return_vias: ReturnViaRing {
                distance_m: 1.15e-3,
                via: GroundViaSpec {
                    diameter_m: 0.3e-3,
                    shape: ViaShape::Round,
                    span: ViaSpan::Layers { top: 2, bottom: 4 },
                },
                angles: RingAngles::Explicit((0..8).map(|k| 45.0 * f64::from(k)).collect()),
                mirror: true,
            },
            port_ohms: 50.0,
            trace_width: TraceWidth::AutoTargetOhms(50.0),
            exit_trace_width: None,
            exit_trace_gap_m: None,
            entry_length_m: 7.0e-3,
            exit_length_m: 7.0e-3,
            port_margin_m: 1.0e-3,
            board_width_m: 7.0e-3,
            air_padding_m: 2.0e-3,
            resolution_m,
            min_z_step_m: 0.05e-3,
            f_max_hz: 40e9,
            duration_s: 0.8e-9,
        }
    }

    /// Default 4-layer coaxial via at 0.05 mm resolution (8 cells across the barrel).
    pub fn coax_4layer_default() -> Self {
        Self::coax_4layer(Self::SWEEP_M[2])
    }

    /// What a cheap fab can build on the same 4-layer board: plain through-hole drills only. Six
    /// return vias placed round the barrel clear of the traces, ground pour on both signal
    /// layers, and an RF fence (λ/20 at 10 GHz) of square vias tying the pour to the planes.
    pub fn through_hole_4layer(resolution_m: f64) -> Self {
        Self {
            pour: CoplanarPour {
                fence: Some(StitchingFence::default()),
                ..CoplanarPour::default()
            },
            return_vias: ReturnViaRing::default(),
            ..Self::coax_4layer(resolution_m)
        }
        .with_poured_feeds()
    }

    /// Gives each poured layer an antipad [`POUR_PAD_GAP_M`] wider than the pad all round, unless it has
    /// one of its own.
    fn open_pour(&mut self) {
        for idx in self.pour_layer_indices() {
            // Doubled last, so that the radius is exactly the pad's and the gap
            let diameter_m = 2.0 * (self.pad_radius_at(idx) + POUR_PAD_GAP_M);
            self.edit_layer(idx, |layer| {
                layer.antipad_diameter_m.get_or_insert(diameter_m);
            });
        }
    }

    /// Changes what `layer` has of its own, and forgets the layer once that is nothing.
    pub fn edit_layer(&mut self, layer: usize, edit: impl FnOnce(&mut ViaLayer)) {
        let own = self.layers.entry(layer).or_default();
        edit(own);
        if *own == ViaLayer::default() {
            self.layers.remove(&layer);
        }
    }

    /// The same design with ground poured round the traces on every signal layer.
    pub fn with_poured_signal_layers(mut self) -> Self {
        let mut active = None;
        for idx in self.stackup.signal_layer_indices() {
            self.stackup.set_copper_content(idx, CopperContent::SIGNAL_AND_GROUND, &mut active);
        }
        self.open_pour();
        self
    }

    /// The same design with ground poured round the traces on the entry and exit layers.
    pub fn with_poured_feeds(mut self) -> Self {
        let mut active = None;
        for idx in [self.entry_signal_idx(), self.exit_signal_idx()].into_iter().flatten() {
            self.stackup.set_copper_content(idx, CopperContent::SIGNAL_AND_GROUND, &mut active);
        }
        self.open_pour();
        self
    }

    /// [`Self::through_hole_4layer`] at 0.05 mm resolution.
    pub fn through_hole_4layer_default() -> Self {
        Self::through_hole_4layer(Self::SWEEP_M[2])
    }

    /// A through-hole via as a cheap fab builds it, on `stackup` from layer `entry` to
    /// `exit`, by their index in it: a 0.3 mm drill with a 0.6 mm pad and 1.0 mm plane
    /// clearance (both larger where a trace is wider than that pad, so the pad always covers the
    /// trace), and a ring of through-hole return vias placed clear of the traces (two, one
    /// mirroring the other; for a `pair`, one beside each barrel). When `poured`, the feed
    /// layers are flooded with ground round the traces and stitched by an RF fence. Every copper
    /// layer is 1 oz, 35 µm thick.
    pub fn fab_through_hole(
        stackup: PcbStackup,
        entry: usize,
        exit: usize,
        pair: bool,
        poured: bool,
        resolution_m: f64,
    ) -> Self {
        let ohms = if pair { 100.0 } else { 50.0 };
        let mut stackup = stackup;
        stackup.set_all_copper_thickness_m(CopperWeight::OneOz.thickness_m());
        let config = Self {
            topology: if pair {
                ViaTopology::Differential { via_pitch_m: 1.0e-3, trace_gap_m: 0.2e-3 }
            } else {
                ViaTopology::SingleEnded
            },
            stackup,
            entry_layer: entry,
            exit_layer: exit,
            drill: ViaSpan::Through,
            backdrill_top: None,
            backdrill_bottom: None,
            unused_pads: false,
            antipad_shape: AntipadShape::Round,
            copper_roughness_m: None,
            layers: BTreeMap::new(),
            pour: CoplanarPour {
                fence: Some(StitchingFence::default()),
                ..CoplanarPour::default()
            },
            drill_diameter_m: 0.3e-3,
            pad_diameter_m: 0.6e-3,
            antipad_diameter_m: 1.0e-3,
            return_vias: ReturnViaRing {
                distance_m: 1.0e-3,
                via: GroundViaSpec { diameter_m: 0.3e-3, shape: ViaShape::Round, span: ViaSpan::Through },
                angles: RingAngles::Auto { count: if pair { 1 } else { 2 } },
                mirror: true,
            },
            port_ohms: ohms,
            trace_width: TraceWidth::AutoTargetOhms(ohms),
            exit_trace_width: None,
            exit_trace_gap_m: None,
            board_width_m: if pair { 10.0e-3 } else { 8.0e-3 },
            ..Self::coax_4layer(resolution_m)
        };
        let mut config = if poured { config.with_poured_feeds() } else { config };
        // A pair's traces stay narrower than the pad: the gap between them does part of the work.
        if pair {
            return config;
        }
        // A wide trace (a 2-layer board's, over a thick core) gets a pad at least as wide. The 2D
        // solve may come out a little wider than the formula: leave 5 % for it.
        let w = [FeedEnd::Entry, FeedEnd::Exit]
            .into_iter()
            .filter_map(|end| config.formula_trace_width_at(end).ok())
            .fold(0.0, f64::max);
        let pad = (1.05 * w / 0.05e-3).ceil() * 0.05e-3;
        if pad > config.pad_diameter_m {
            config.pad_diameter_m = pad;
            config.antipad_diameter_m = config.antipad_diameter_m.max(pad + 0.4e-3);
            config.layers.clear();
            config.open_pour();
        }
        // Push the ring beside the barrel out past the clearance of the trace and the pad.
        let ring = &mut config.return_vias;
        let gap = if poured { config.pour.trace_gap_m } else { MIN_COPPER_CLEARANCE_M };
        let clear = 0.5 * w.max(config.pad_diameter_m) + gap + ring.via.radius_m() + 0.1e-3;
        ring.distance_m = ring.distance_m.max((clear * 1e4).ceil() / 1e4);
        config
    }

    /// A 1.6 mm two-layer FR-4 board: top and bottom copper.
    pub fn board_2layer() -> PcbStackup {
        PcbStackup {
            layers: vec![
                StackupLayer::signal("Top", 0.0),
                StackupLayer::dielectric("Core", "FR-4", 1.6e-3, 4.4, DielectricKind::Dielectric),
                StackupLayer::signal("Bottom", 0.0),
            ],
        }
    }

    /// A 1.6 mm four-layer FR-4 board, signal / ground / ground / signal.
    pub fn board_4layer() -> PcbStackup {
        PcbStackup::standard_4layer(0.2e-3, 4.4, 1.2e-3, 4.4, 0.0)
    }

    /// A 1.6 mm four-layer FR-4 board, signal / ground / signal / ground: an inner stripline on
    /// L4 between the planes.
    pub fn board_4layer_inner() -> PcbStackup {
        let diel = |name: &str, h: f64| StackupLayer::dielectric(name, "FR-4", h, 4.4, DielectricKind::Dielectric);
        PcbStackup {
            layers: vec![
                StackupLayer::signal("Top Signal", 0.0),
                diel("Top Prepreg", 0.2e-3),
                StackupLayer::plane("GND", 0.0),
                diel("Core", 1.2e-3),
                StackupLayer::signal("Inner Signal", 0.0),
                diel("Bottom Prepreg", 0.2e-3),
                StackupLayer::plane("Bot GND", 0.0),
            ],
        }
    }

    /// A 1.6 mm six-layer FR-4 board, S G S S G S: two inner striplines (L4, L6) with a thick
    /// core between them, each referenced to its own plane.
    pub fn board_6layer_striplines() -> PcbStackup {
        let diel = |name: &str, h: f64| StackupLayer::dielectric(name, "FR-4", h, 4.4, DielectricKind::Dielectric);
        PcbStackup {
            layers: vec![
                StackupLayer::signal("Top Signal", 0.0),
                diel("Prepreg 1", 0.2e-3),
                StackupLayer::plane("GND", 0.0),
                diel("Core 1", 0.3e-3),
                StackupLayer::signal("Inner Signal", 0.0),
                diel("Prepreg 2", 0.6e-3),
                StackupLayer::signal("Inner Signal", 0.0),
                diel("Core 2", 0.3e-3),
                StackupLayer::plane("GND", 0.0),
                diel("Prepreg 3", 0.2e-3),
                StackupLayer::signal("Bottom Signal", 0.0),
            ],
        }
    }

    /// Baseline 4-layer FR-4 differential 100 Ω coaxial via pair with a ring of four
    /// return vias round each barrel and 45° dogbone fanout.
    pub fn diff_coax_4layer(resolution_m: f64) -> Self {
        Self {
            topology: ViaTopology::Differential {
                via_pitch_m: 1.0e-3,
                trace_gap_m: 0.25e-3,
            },
            stackup: PcbStackup::standard_4layer(0.4e-3, 4.4, 3.2e-3, 4.4, 0.0),
            entry_layer: 0,
            exit_layer: 6,
            drill: ViaSpan::Through,
            backdrill_top: None,
            backdrill_bottom: None,
            unused_pads: false,
            antipad_shape: AntipadShape::Round,
            copper_roughness_m: None,
            layers: BTreeMap::new(),
            pour: CoplanarPour::default(),
            drill_diameter_m: 0.4e-3,
            pad_diameter_m: 0.7e-3,
            antipad_diameter_m: 1.3e-3,
            // Four buried vias per barrel, spread over its outer arc (the part of its ring
            // outside the other barrel's), the validation case for the twin-lead core.
            return_vias: ReturnViaRing {
                distance_m: 1.05e-3,
                via: GroundViaSpec {
                    diameter_m: 0.3e-3,
                    shape: ViaShape::Round,
                    span: ViaSpan::Layers { top: 2, bottom: 4 },
                },
                angles: RingAngles::Explicit({
                    let alpha = (0.5f64 / 1.05).asin().to_degrees();
                    let span = 180.0 + 2.0 * alpha;
                    (0..4).map(|k| -alpha + (f64::from(k) + 0.5) / 4.0 * span).collect()
                }),
                mirror: true,
            },
            port_ohms: 100.0,
            trace_width: TraceWidth::AutoTargetOhms(100.0),
            exit_trace_width: None,
            exit_trace_gap_m: None,
            entry_length_m: 7.0e-3,
            exit_length_m: 7.0e-3,
            port_margin_m: 1.0e-3,
            board_width_m: 8.0e-3,
            air_padding_m: 2.0e-3,
            resolution_m,
            min_z_step_m: 0.05e-3,
            f_max_hz: 40e9,
            duration_s: 0.8e-9,
        }
    }

    /// Default 4-layer differential 100 Ω coaxial via at 0.05 mm resolution.
    pub fn diff_coax_4layer_default() -> Self {
        Self::diff_coax_4layer(Self::SWEEP_M[2])
    }

    /// A 2 mm, 6-layer FR-4 board (S G S G G S) with a through-hole via from the top microstrip
    /// to the upper stripline. The 1.6 mm of barrel below it is a stub that notches S21 near 22 GHz.
    pub fn stub_6layer(resolution_m: f64) -> Self {
        let diel = |name: &str, h: f64| {
            StackupLayer::dielectric(name, "FR-4", h, 4.4, DielectricKind::Dielectric)
        };
        Self {
            topology: ViaTopology::SingleEnded,
            stackup: PcbStackup {
                layers: vec![
                    StackupLayer::signal("Top Signal", 0.0),
                    diel("Prepreg 1", 0.2e-3),
                    StackupLayer::plane("GND", 0.0),
                    diel("Core 1", 0.2e-3),
                    StackupLayer::signal("Inner Signal", 0.0),
                    diel("Prepreg 2", 0.2e-3),
                    StackupLayer::plane("GND", 0.0),
                    diel("Core 2", 1.2e-3),
                    StackupLayer::plane("GND", 0.0),
                    diel("Prepreg 3", 0.2e-3),
                    StackupLayer::signal("Bottom Signal", 0.0),
                ],
            },
            entry_layer: 0,
            exit_layer: 4,
            drill: ViaSpan::Through,
            backdrill_top: None,
            backdrill_bottom: None,
            unused_pads: false,
            antipad_shape: AntipadShape::Round,
            copper_roughness_m: None,
            layers: BTreeMap::new(),
            pour: CoplanarPour::default(),
            return_vias: ReturnViaRing::default(),
            duration_s: 1.2e-9,
            ..Self::coax_4layer(resolution_m)
        }
    }

    /// [`Self::stub_6layer`] at 0.05 mm resolution.
    pub fn stub_6layer_default() -> Self {
        Self::stub_6layer(Self::SWEEP_M[2])
    }

    /// [`Self::stub_6layer`] backdrilled from the bottom face, leaving 0.15 mm of stub below L4.
    pub fn backdrilled_6layer_default() -> Self {
        let stub = Self::stub_6layer_default();
        Self {
            backdrill_bottom: Some(Backdrill::for_drill(stub.drill_diameter_m)),
            ..stub
        }
    }

    /// [`Self::stub_6layer`] with a blind via drilled only down to the stripline: no stub at all.
    pub fn blind_6layer_default() -> Self {
        Self {
            drill: ViaSpan::Layers { top: 0, bottom: 4 },
            ..Self::stub_6layer_default()
        }
    }

    /// This design as a differential `pair` or a single-ended via, or itself if it is that already.
    ///
    /// The board, the layers, the drilling and the return vias stay. The traces, pads and impedance
    /// start from [`Self::fab_through_hole`], as those of the other kind don't suit it.
    pub fn with_differential(&self, pair: bool) -> Self {
        if pair == self.is_differential() {
            return self.clone();
        }
        let next = Self::fab_through_hole(
            self.stackup.clone(),
            self.entry_layer,
            self.exit_layer,
            pair,
            !self.pour_layer_indices().is_empty(),
            self.resolution_m,
        );
        let mut layers = next.layers.clone();
        for (&idx, own) in self.layers.iter().filter(|(_, own)| own.pad.is_some() || own.antipad_shape.is_some()) {
            let layer = layers.entry(idx).or_default();
            (layer.pad, layer.antipad_shape) = (own.pad, own.antipad_shape);
        }
        Self {
            stackup: self.stackup.clone(),
            drill: self.drill,
            backdrill_top: self.backdrill_top,
            backdrill_bottom: self.backdrill_bottom,
            unused_pads: self.unused_pads,
            antipad_shape: self.antipad_shape,
            copper_roughness_m: self.copper_roughness_m,
            layers,
            pour: self.pour,
            drill_diameter_m: self.drill_diameter_m,
            // The ring keeps its size and span, unless a wider trace needs a larger one. A pair's
            // angles differ from a single via's.
            return_vias: ReturnViaRing {
                distance_m: self.return_vias.distance_m.max(next.return_vias.distance_m),
                angles: next.return_vias.angles.clone(),
                ..self.return_vias.clone()
            },
            f_max_hz: self.f_max_hz,
            ..next
        }
    }

    pub fn is_differential(&self) -> bool {
        matches!(self.topology, ViaTopology::Differential { .. })
    }

    pub fn via_pitch_m(&self) -> Option<f64> {
        match self.topology {
            ViaTopology::SingleEnded => None,
            ViaTopology::Differential { via_pitch_m, .. } => Some(via_pitch_m),
        }
    }

    /// Edge-to-edge gap between a pair's entry traces (metres).
    pub fn trace_gap_m(&self) -> Option<f64> {
        self.trace_gap_at(FeedEnd::Entry)
    }

    /// Edge-to-edge gap between a pair's traces at `end` (metres), or `None` for a single trace.
    pub fn trace_gap_at(&self, end: FeedEnd) -> Option<f64> {
        let own = self.exit_trace_gap_m.filter(|_| end == FeedEnd::Exit);
        match self.topology {
            ViaTopology::SingleEnded => None,
            ViaTopology::Differential { trace_gap_m, .. } => Some(own.unwrap_or(trace_gap_m)),
        }
    }

    /// Signal barrel centres in world `(x, y)` coordinates: `[center]` for single-ended or
    /// `[plus, minus]` (`+Y`, `-Y`) for differential.
    pub fn barrel_centres(&self) -> Vec<(f64, f64)> {
        let (vx, yc) = self.via_centre();
        match self.topology {
            ViaTopology::SingleEnded => vec![(vx, yc)],
            ViaTopology::Differential { via_pitch_m, .. } => {
                let half = 0.5 * via_pitch_m;
                vec![(vx, yc + half), (vx, yc - half)]
            }
        }
    }

    /// Straight entry trace centre `y` coordinates: `[yc]` for single-ended or
    /// `[y_plus, y_minus]` for differential. See [`Self::trace_centres_y_at`].
    pub fn trace_centres_y(&self) -> Result<Vec<f64>, String> {
        self.trace_centres_y_at(FeedEnd::Entry)
    }

    /// Straight trace centre `y` coordinates at one end of the path.
    pub fn trace_centres_y_at(&self, end: FeedEnd) -> Result<Vec<f64>, String> {
        let (_, yc) = self.via_centre();
        match self.trace_gap_at(end) {
            None => Ok(vec![yc]),
            Some(trace_gap_m) => {
                let w = self.trace_width_at(end)?;
                let half = 0.5 * (w + trace_gap_m);
                Ok(vec![yc + half, yc - half])
            }
        }
    }

    /// The entry side's dogbone run; see [`Self::dogbone_dx_at`].
    pub fn dogbone_dx_m(&self) -> Result<f64, String> {
        self.dogbone_dx_at(FeedEnd::Entry)
    }

    /// Horizontal (`X`) run of each 45° dogbone fanout segment between the parallel coupled
    /// traces at `end` and the differential via pads (metres). Returns `0.0` in single-ended
    /// mode, or when the trace runs straight into the via pad with its whole width on the pad.
    pub fn dogbone_dx_at(&self, end: FeedEnd) -> Result<f64, String> {
        match (self.via_pitch_m(), self.trace_gap_at(end)) {
            (Some(via_pitch_m), Some(trace_gap_m)) => {
                let w = self.trace_width_at(end)?;
                let dy = (0.5 * via_pitch_m - 0.5 * (w + trace_gap_m)).abs();
                // The trace ends square at the via's centre: its further edge must be on the pad.
                let on_pad = dy + 0.5 * w <= self.pad_radius_beside(end) + 1e-9;
                // With the centres in line there is no offset for a dogbone to bridge.
                Ok(if on_pad || dy < 1e-6 { 0.0 } else { dy })
            }
            _ => Ok(0.0),
        }
    }

    /// Signal copper and clearances that a ground via `via` must keep clear of, worked out once
    /// so that trying many positions (auto placement, dragging) costs only distance checks.
    pub fn ground_via_obstacles(&self, via: &GroundViaSpec) -> GroundViaObstacles {
        let reach = via.reach_m();
        let mut out = GroundViaObstacles {
            reach,
            x_range: (self.port1_x_m() + reach, self.port2_x_m() - reach),
            y_range: (reach, self.board_width_m - reach),
            barrels: self.barrel_centres(),
            antipad_r: self.max_antipad_radius_m(),
            slot_r: None,
            pads: Vec::new(),
            traces: Vec::new(),
            error: None,
        };
        let Some((top, bottom)) = self.span_indices(via.span) else {
            out.error = Some("is drilled between copper layers the stackup doesn't have".to_owned());
            return out;
        };
        let pierced = |idx: usize| (top..=bottom).contains(&idx);
        let name = |idx: usize| format!("L{idx}");
        let poured = self.pour_layer_indices();
        // Signal copper keeps the pour's own clearance where there is pour.
        let is_poured = |idx: usize| poured.contains(&idx);
        out.antipad_r = [self.backdrill_top, self.backdrill_bottom]
            .iter()
            .flatten()
            .map(Backdrill::radius_m)
            .fold(self.max_antipad_radius_m(), f64::max);
        let slotted = self.slot_layers().into_iter().filter(|&i| pierced(i) || self.stackup.layers[i].is_plane());
        out.slot_r = slotted.map(|i| self.antipad_radius_at(i)).reduce(f64::max);
        let drilled = self.drill_indices();
        out.pads = (top..=bottom)
            .filter(|&i| {
                self.stackup.layers[i].is_signal()
                    && drilled.is_some_and(|(a, b)| (a..=b).contains(&i))
            })
            .map(|i| {
                let bare = self.pad_radius_at(i) + MIN_COPPER_CLEARANCE_M;
                let keep = if is_poured(i) { self.antipad_radius_at(i) } else { bare };
                (keep, format!("is too close to the signal pad on {}", name(i)))
            })
            .collect();

        let (vx, _) = self.via_centre();
        for end in [FeedEnd::Entry, FeedEnd::Exit] {
            let Some(feed_idx) = self.feed_idx(end).filter(|&i| pierced(i)) else {
                continue;
            };
            let (Ok((lo, hi)), Ok(dogbone), Ok(w), Ok(ys)) = (
                self.trace_span_y_at(end),
                self.dogbone_dx_at(end),
                self.trace_width_at(end),
                self.trace_centres_y_at(end),
            ) else {
                continue;
            };
            let (x0, x1) = match end {
                FeedEnd::Entry => (0.0, vx - dogbone),
                FeedEnd::Exit => (vx + dogbone, self.board_length_m()),
            };
            let x_elbow = if end == FeedEnd::Entry { x1 } else { x0 };
            let which = if end == FeedEnd::Entry { "entry" } else { "exit" };
            out.traces.push(TraceKeepOut {
                message: format!("is too close to the {which} trace on {}", name(feed_idx)),
                gap: self.coplanar_gap_at(end).unwrap_or(MIN_COPPER_CLEARANCE_M),
                half_w: 0.5 * w,
                lo: (x0, lo),
                hi: (x1, hi),
                dogbones: if dogbone > 0.0 {
                    self.barrel_centres()
                        .iter()
                        .zip(&ys)
                        .map(|(&c, &ty)| ((x_elbow, ty), c))
                        .collect()
                } else {
                    Vec::new()
                },
            });
        }
        out
    }

    /// Why a ground via `via` centred at world `(x, y)` cannot go there, or `None`. It must stay
    /// on the board between the ports, out of every signal antipad and backdrilled hole, and clear
    /// of the signal pads, traces and pour gaps on each layer it is drilled through.
    pub fn ground_via_conflict(&self, via: &GroundViaSpec, p: (f64, f64)) -> Option<String> {
        self.ground_via_obstacles(via).conflict(p)
    }

    /// Angles (radians from `+X`) of the return vias round the `+` barrel, or the only one.
    /// Auto placement is remembered for the last few configurations, so it runs again only when
    /// the configuration changes, not every time it is drawn.
    fn ring_angles(&self, ring: &ReturnViaRing) -> Result<Vec<f64>, String> {
        let count = match &ring.angles {
            RingAngles::Explicit(deg) => {
                if deg.is_empty() || deg.iter().any(|d| !d.is_finite()) {
                    return Err("explicit return via angles must be finite, and at least one"
                        .to_owned());
                }
                return Ok(deg.iter().map(|d| d.to_radians()).collect());
            }
            RingAngles::Placed(at) => {
                let ((vx, yc), (bx, by)) = (self.via_centre(), self.barrel_centres()[0]);
                return Ok(at.iter().map(|(x, y)| (yc + y - by).atan2(vx + x - bx)).collect());
            }
            &RingAngles::Auto { count } => count,
        };
        // Keyed by the trace widths in use too: a 2D solve landing changes them without
        // changing the config.
        type Key = (ViaConfig, [Option<f64>; 2]);
        thread_local! {
            static PLACED: RefCell<Vec<(Key, PlacedAngles)>> = const { RefCell::new(Vec::new()) };
        }
        let widths = [FeedEnd::Entry, FeedEnd::Exit].map(|end| self.trace_width_at(end).ok());
        let hit = PLACED.with(|c| {
            c.borrow()
                .iter()
                .find(|((config, w), _)| config == self && *w == widths)
                .map(|(_, placed)| placed.clone())
        });
        if let Some(placed) = hit {
            return placed;
        }
        let placed = self.auto_ring_angles(ring, count);
        PLACED.with(|c| {
            let mut c = c.borrow_mut();
            if c.len() >= 4 {
                c.drain(..1);
            }
            c.push(((self.clone(), widths), placed.clone()));
        });
        placed
    }

    /// `count` angles spread evenly over the free arcs of the ring (see [`RingAngles::Auto`]).
    fn auto_ring_angles(&self, ring: &ReturnViaRing, count: usize) -> Result<Vec<f64>, String> {
        if count == 0 {
            return Err("the return via count must be at least 1".to_owned());
        }
        let obstacles = self.ground_via_obstacles(&ring.via);
        let (cx, cy) = self.barrel_centres()[0];
        // A pair's `−` ring mirrors the `+` one, so the `+` vias stay on their side of the
        // midline, far enough out that a via and its mirror image don't touch.
        let yc = self.via_centre().1;
        let free = |a: f64| {
            let p = (cx + ring.distance_m * a.cos(), cy + ring.distance_m * a.sin());
            (!self.is_differential() || p.1 - yc > ring.via.reach_m())
                && obstacles.conflict(p).is_none()
        };
        let mirror = ring.mirror;
        const SAMPLES: usize = 720;
        let step = TAU / SAMPLES as f64;
        let ok: Vec<bool> = (0..SAMPLES).map(|k| free(k as f64 * step)).collect();
        if ok.iter().all(|&b| b) {
            return Ok((0..count).map(|k| TAU * k as f64 / count as f64).collect());
        }
        // Runs of free samples, as `(start, end)` with `end` past `TAU` when a run wraps.
        let first_blocked = ok.iter().position(|&b| !b).unwrap_or(0);
        let mut arcs: Vec<(f64, f64)> = Vec::new();
        let mut run: Option<usize> = None;
        for i in 0..=SAMPLES {
            let k = first_blocked + i;
            let is_free = i < SAMPLES && ok[k % SAMPLES];
            match (is_free, run) {
                (true, None) => run = Some(k),
                (false, Some(s)) => {
                    arcs.push((s as f64 * step, (k - 1) as f64 * step));
                    run = None;
                }
                _ => {}
            }
        }
        let arcs: Vec<(f64, f64)> = arcs
            .into_iter()
            .map(|(a, b)| if a >= TAU { (a - TAU, b - TAU) } else { (a, b) })
            .collect();
        let no_room = || {
            "no room on the ring for a return via: every angle meets a trace, pad, pour gap \
             or antipad"
                .to_owned()
        };
        if arcs.is_empty() {
            return Err(no_room());
        }
        if !mirror || self.is_differential() {
            return spread_over_arcs(&arcs, count).ok_or_else(no_room);
        }
        // Mirrored about the trace axis: spread half over the upper half of the ring.
        let mut upper: Vec<(f64, f64)> = Vec::new();
        for (a, b) in arcs {
            for (lo, hi) in [(a, b), (a - TAU, b - TAU), (a + TAU, b + TAU)] {
                let (lo, hi) = (lo.max(0.0), hi.min(PI));
                if hi > lo + 1e-12 {
                    upper.push((lo, hi));
                }
            }
        }
        let half = if upper.is_empty() {
            Vec::new()
        } else {
            spread_over_arcs(&upper, count / 2).ok_or_else(no_room)?
        };
        if half.len() < count / 2 {
            return Err(no_room());
        }
        let mut angles: Vec<f64> = half.iter().flat_map(|&a| [a, TAU - a]).collect();
        if count % 2 == 1 {
            let axis = [0.0, PI].into_iter().find(|&a| free(a)).ok_or_else(|| {
                "an odd return via count needs room on the trace axis to stay mirrored".to_owned()
            })?;
            angles.push(axis);
        }
        Ok(angles)
    }

    /// Angles, in degrees from `+X`, of the return vias round the `+` barrel (or the only one),
    /// or why they can't be placed.
    pub fn return_via_angles_deg(&self) -> Result<Vec<f64>, String> {
        Ok(self.ring_angles(&self.return_vias)?.into_iter().map(|a| a.to_degrees().rem_euclid(360.0)).collect())
    }

    /// What is wrong with each return via, in the order of [`Self::return_via_positions_rel`]:
    /// it meets signal copper or a clearance, overlaps another return via, or (for a pair) sits
    /// on the wrong side of the midline. Empty when the ring can't be placed at all.
    pub fn return_via_problems(&self) -> Vec<Option<String>> {
        let ring = &self.return_vias;
        let Ok(positions) = self.try_return_via_positions_rel() else {
            return Vec::new();
        };
        let obstacles = self.ground_via_obstacles(&ring.via);
        let (vx, yc) = self.via_centre();
        let reach = ring.via.reach_m();
        let is_placed = matches!(ring.angles, RingAngles::Placed(_));
        let barrels = self.barrel_centres();
        let n_plus = if self.is_differential() { positions.len() / 2 } else { positions.len() };
        positions
            .iter()
            .enumerate()
            .map(|(i, &(dx, dy))| {
                if is_placed {
                    let to_barrel = |b: &(f64, f64)| (vx + dx - b.0).hypot(yc + dy - b.1);
                    if barrels.iter().any(|b| to_barrel(b) <= self.barrel_radius_m() + reach) {
                        return Some("meets the signal via".to_owned());
                    }
                } else if self.is_differential() && (if i < n_plus { dy } else { -dy }) <= reach {
                    return Some("crosses to the other barrel's side of the pair".to_owned());
                } else if let Some(why) = obstacles.conflict((vx + dx, yc + dy)) {
                    return Some(why);
                }
                positions
                    .iter()
                    .enumerate()
                    .any(|(j, q)| j != i && (dx - q.0).hypot(dy - q.1) <= 2.0 * reach)
                    .then(|| "overlaps another return via".to_owned())
            })
            .collect()
    }

    /// Return via centres relative to [`Self::via_centre`]: the `+` barrel's ring (or the only
    /// one), then for a pair the `−` barrel's, its mirror image.
    pub fn return_via_positions_rel(&self) -> Vec<(f64, f64)> {
        self.try_return_via_positions_rel().unwrap_or_default()
    }

    fn try_return_via_positions_rel(&self) -> Result<Vec<(f64, f64)>, String> {
        let ring = &self.return_vias;
        if let RingAngles::Placed(at) = &ring.angles {
            if at.is_empty() || at.iter().any(|(x, y)| !(x.is_finite() && y.is_finite())) {
                return Err("placed return vias must have finite positions, and be at least one".to_owned());
            }
            return Ok(at.clone());
        }
        let angles = self.ring_angles(ring)?;
        let (vx, yc) = self.via_centre();
        let (bx, by) = self.barrel_centres()[0];
        let plus: Vec<(f64, f64)> = angles
            .iter()
            .map(|a| (bx - vx + ring.distance_m * a.cos(), by - yc + ring.distance_m * a.sin()))
            .collect();
        let mut out = plus.clone();
        if self.is_differential() {
            out.extend(plus.iter().map(|&(x, y)| (x, -y)));
        }
        Ok(out)
    }

    /// Return via centres in world `(x, y)` coordinates.
    pub fn return_via_positions(&self) -> Vec<(f64, f64)> {
        let (vx, yc) = self.via_centre();
        self.return_via_positions_rel()
            .into_iter()
            .map(|(dx, dy)| (vx + dx, yc + dy))
            .collect()
    }

    /// Indices in `self.stackup.layers` of the return vias' top and bottom copper layers.
    pub fn return_via_span_indices(&self) -> Option<(usize, usize)> {
        self.span_indices(self.return_vias.via.span)
    }

    /// The top and bottom layers of `span`, or `None` if one isn't a copper layer of the stackup.
    pub fn span_indices(&self, span: ViaSpan) -> Option<(usize, usize)> {
        match span {
            ViaSpan::Through => {
                let copper = self.copper_indices();
                Some((*copper.first()?, *copper.last()?))
            }
            ViaSpan::Layers { top, bottom } => {
                let is_copper = |i: usize| self.stackup.layers.get(i).is_some_and(|l| l.is_copper());
                (is_copper(top) && is_copper(bottom)).then_some((top, bottom))
            }
        }
    }

    /// Radius round each barrel inside which the fence stops: the clearances and the return
    /// via ring, which ground the pour there.
    fn fence_keepout_radius_m(&self) -> f64 {
        let pour_clear = self.pour_pad_reach_m();
        self.max_antipad_radius_m()
            .max(pour_clear)
            .max(self.return_vias.outer_radius_m())
    }

    /// Relative permittivity a fence's wavelength is worked out in: the most permittive
    /// dielectric between its top and bottom copper layers.
    pub fn fence_epsilon_r(&self, fence: &StitchingFence) -> f64 {
        let Some((a, b)) = self.span_indices(fence.via.span) else {
            return 1.0;
        };
        (a..=b)
            .filter_map(|i| self.stackup.layer_epsilon_r(i))
            .fold(1.0, f64::max)
    }

    /// The fence's centre-to-centre spacing, or why it has none: a wavelength rule needs a
    /// positive frequency and divisor, and the spacing must leave room between vias.
    pub fn fence_pitch_m(&self, fence: &StitchingFence) -> Result<f64, String> {
        let pitch = match fence.pitch {
            FencePitch::Fixed(p) => p,
            FencePitch::PerWavelength {
                per_wavelength,
                freq_hz,
            } => {
                if !(freq_hz.is_finite() && freq_hz > 0.0) {
                    return Err(format!("the fence frequency must be positive (got {freq_hz})"));
                }
                if !(per_wavelength.is_finite() && per_wavelength > 0.0) {
                    return Err(format!(
                        "the fence's vias per wavelength must be positive (got {per_wavelength})"
                    ));
                }
                C0_SI / (freq_hz * self.fence_epsilon_r(fence).sqrt()) / per_wavelength
            }
        };
        if !(pitch.is_finite() && pitch > 0.0) {
            return Err(format!("the fence pitch must be positive (got {pitch})"));
        }
        let width = 2.0 * fence.via.half_width_m();
        if pitch <= width {
            return Err(format!(
                "a fence pitch of {:.3} mm leaves no room between {:.3} mm vias: lower the \
                 frequency or the vias per wavelength, or use smaller vias",
                pitch * 1e3,
                width * 1e3
            ));
        }
        Ok(pitch)
    }

    /// Where the stitching fence's vias go (see [`StitchingFence`]): a row a fixed copper width
    /// outside each side of each trace channel's gap, evenly spaced from the port end inwards.
    /// `Ok(None)` without a fence; `Err` when its settings can't make one.
    pub fn fence_layout(&self) -> Result<Option<FenceLayout>, String> {
        let (pour, Some(fence)) = (self.pour, self.fence()) else {
            return Ok(None);
        };
        let pitch = self.fence_pitch_m(&fence)?;
        if !fence.edge_offset_m.is_finite() || fence.edge_offset_m < 0.0 {
            return Err("the fence's offset from the pour edge must be 0 or more".to_owned());
        }
        let obstacles = self.ground_via_obstacles(&fence.via);
        let s = fence.via.half_width_m();
        let reach = fence.via.reach_m();
        let ring = self.return_via_positions();
        let ring_reach = self.return_vias.via.reach_m();
        let (vx, _) = self.via_centre();
        // Rows stop where the via's clearances and return vias take over grounding the pour.
        let keep = self.fence_keepout_radius_m() + reach;
        // A hair inside the ports, so the first via is as near the port as it may go.
        let inset = reach + 1e-9;
        let mut rows = Vec::new();
        for end in [FeedEnd::Entry, FeedEnd::Exit] {
            let (lo, hi) = self.trace_span_y_at(end)?;
            let (x_port, dir, x_stop) = match end {
                FeedEnd::Entry => (self.port1_x_m() + inset, 1.0, vx - keep),
                FeedEnd::Exit => (self.port2_x_m() - inset, -1.0, vx + keep),
            };
            let away = pour.trace_gap_at(end) + fence.edge_offset_m + s;
            for y in [hi + away, lo - away] {
                let mut row = Vec::new();
                for k in 0.. {
                    let x = x_port + dir * pitch * f64::from(k);
                    if dir * (x - x_stop) > 0.0 {
                        break;
                    }
                    let clear_of_ring = ring
                        .iter()
                        .all(|&(rx, ry)| (rx - x).hypot(ry - y) > reach + ring_reach);
                    if clear_of_ring && obstacles.conflict((x, y)).is_none() {
                        row.push((x, y));
                    }
                }
                rows.push(row);
            }
        }
        Ok(Some(FenceLayout {
            pitch_m: pitch,
            epsilon_r: self.fence_epsilon_r(&fence),
            rows,
        }))
    }

    /// Every fence via centre (world `(x, y)`), or none without a fence or when its settings
    /// fail (see [`Self::fence_layout`]).
    pub fn fence_positions(&self) -> Vec<(f64, f64)> {
        self.fence_layout()
            .ok()
            .flatten()
            .map(|l| l.vias().collect())
            .unwrap_or_default()
    }

    /// The fence's vias snapped onto `grid`: each via's box runs between the grid lines nearest
    /// its edges (at least one cell across), so it adds no grid lines. Vias that end up meeting
    /// signal copper or another via are dropped. Returned as world `(lo, hi)` corners.
    pub fn snapped_fence(&self, grid: &MeshGrid) -> Vec<((f64, f64), (f64, f64))> {
        let Some(fence) = self.fence() else {
            return Vec::new();
        };
        let s = fence.via.half_width_m();
        let snap = |axis: Axis3D, c: f64| -> Option<(f64, f64)> {
            let lines = grid.lines.get_axis(axis);
            let nearest = |v: f64| {
                (0..lines.len()).min_by(|&a, &b| (lines[a] - v).abs().total_cmp(&(lines[b] - v).abs()))
            };
            let (a, b) = (nearest(c - s)?, nearest(c + s)?);
            let (a, b) = if b > a { (a, b) } else { (a, a + 1) };
            Some((*lines.get(a)?, *lines.get(b)?))
        };
        let ring = self.return_via_positions();
        let ring_reach = self.return_vias.via.reach_m();
        let mut out: Vec<((f64, f64), (f64, f64))> = Vec::new();
        for (x, y) in self.fence_positions() {
            let (Some((x0, x1)), Some((y0, y1))) = (snap(Axis3D::X, x), snap(Axis3D::Y, y)) else {
                continue;
            };
            // Recheck at the snapped size: a square of these half-sides.
            let half = 0.5 * (x1 - x0).max(y1 - y0);
            let spec = GroundViaSpec {
                diameter_m: 4.0 * half * SQUARE_VIA_EQUIVALENT_RADIUS,
                shape: ViaShape::Square,
                span: fence.via.span,
            };
            let c = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
            let reach = spec.reach_m();
            let clear_of_ring = ring
                .iter()
                .all(|&(rx, ry)| (rx - c.0).hypot(ry - c.1) > reach + ring_reach);
            let clear_of_fence = out.iter().all(|&((a0, b0), (a1, b1))| {
                x1 <= a0 || x0 >= a1 || y1 <= b0 || y0 >= b1
            });
            if clear_of_ring
                && clear_of_fence
                && self.ground_via_conflict(&spec, c).is_none()
            {
                out.push(((x0, y0), (x1, y1)));
            }
        }
        out
    }

    /// Human-readable resolution label, e.g. `"0.050 mm (8 cells across the barrel)"`.
    pub fn label(&self) -> String {
        format!(
            "{:.3} mm ({:.0} cells across the barrel)",
            self.resolution_m * 1e3,
            self.cells_across_barrel()
        )
    }

    pub fn cells_across_barrel(&self) -> f64 {
        self.drill_diameter_m / self.resolution_m
    }

    pub fn z_step_m(&self) -> f64 {
        self.resolution_m.max(self.min_z_step_m)
    }

    /// Thickness the copper layer at `layer_idx` is simulated with: its own, or half of
    /// `min_z_step_m` for thinner copper, so a thin foil doesn't force tiny time steps. The board
    /// grows by the difference, which keeps every dielectric's height exact.
    pub fn meshed_copper_thickness_m(&self, layer_idx: usize) -> f64 {
        let t = self.stackup.layer_thickness_m(layer_idx).unwrap_or(0.0);
        if t <= 1e-12 { 0.0 } else { t.max(0.5 * self.min_z_step_m) }
    }

    /// Indices in `self.stackup.layers` of the copper layers, top to bottom.
    pub fn copper_indices(&self) -> Vec<usize> {
        self.stackup
            .layers
            .iter()
            .enumerate()
            .filter(|(_, l)| l.is_copper())
            .map(|(i, _)| i)
            .collect()
    }

    fn signal_idx(&self, layer: usize) -> Option<usize> {
        self.stackup.layers.get(layer).is_some_and(|l| l.is_signal()).then_some(layer)
    }

    /// `entry_layer`, when it is a `Signal` layer of the stackup.
    pub fn entry_signal_idx(&self) -> Option<usize> {
        self.signal_idx(self.entry_layer)
    }

    /// `exit_layer`, when it is a `Signal` layer of the stackup.
    pub fn exit_signal_idx(&self) -> Option<usize> {
        self.signal_idx(self.exit_layer)
    }

    /// Index in `self.stackup.layers` of the signal layer at `end`.
    pub fn feed_idx(&self, end: FeedEnd) -> Option<usize> {
        match end {
            FeedEnd::Entry => self.entry_signal_idx(),
            FeedEnd::Exit => self.exit_signal_idx(),
        }
    }

    /// Keeps the via on the same layers after `edit` changed their order in the stackup. What was on a
    /// removed layer goes to the nearest one, see [`Self::fit_layers_to_stackup`].
    pub fn follow_layers(&mut self, edit: LayerEdit) {
        let follow = |layer: &mut usize| *layer = edit.moved(*layer).unwrap_or(*layer);
        follow(&mut self.entry_layer);
        follow(&mut self.exit_layer);
        let layers = std::mem::take(&mut self.layers);
        self.layers = layers.into_iter().filter_map(|(i, own)| Some((edit.moved(i)?, own))).collect();
        let fence = self.pour.fence.as_mut().map(|fence| &mut fence.via.span);
        for span in [&mut self.drill, &mut self.return_vias.via.span].into_iter().chain(fence) {
            if let ViaSpan::Layers { top, bottom } = span {
                follow(top);
                follow(bottom);
            }
        }
        self.fit_layers_to_stackup();
    }

    /// Moves the feed layers and drill spans back onto the stackup after its layers changed: each
    /// feed to the nearest signal layer, the exit below the entry, the drill over both.
    pub fn fit_layers_to_stackup(&mut self) {
        let copper = self.copper_indices();
        let signals = self.stackup.signal_layer_indices();
        if signals.len() < 2 {
            return;
        }
        let nearest = |want: usize, options: &[usize]| {
            options
                .iter()
                .copied()
                .min_by_key(|&i| i.abs_diff(want))
                .unwrap_or(want)
        };
        self.entry_layer = nearest(self.entry_layer, &signals[..signals.len() - 1]);
        let below: Vec<usize> = signals.iter().copied().filter(|&i| i > self.entry_layer).collect();
        self.exit_layer = nearest(self.exit_layer, &below);
        let fence = self.pour.fence.as_mut().map(|fence| &mut fence.via.span);
        for span in [&mut self.drill, &mut self.return_vias.via.span].into_iter().chain(fence) {
            if let ViaSpan::Layers { top, bottom } = span {
                (*top, *bottom) = (nearest(*top, &copper), nearest(*bottom, &copper));
            }
        }
        if let ViaSpan::Layers { top, bottom } = &mut self.drill {
            *top = (*top).min(self.entry_layer);
            *bottom = (*bottom).max(self.exit_layer);
        }
        // Buried return vias whose planes are gone go right through instead.
        let joins_grounds = |(a, b): (usize, usize)| {
            (a..=b).filter(|&i| self.stackup.layers[i].is_ground()).count() >= 2
        };
        if !self.return_via_span_indices().is_some_and(joins_grounds) {
            self.return_vias.via.span = ViaSpan::Through;
        }
    }

    /// The traces that can be on signal layer `layer`: the entry has a signal layer below it, and the exit one above.
    pub fn feeds_possible_on(&self, layer: usize) -> Vec<FeedEnd> {
        let signals = self.stackup.signal_layer_indices();
        let mut ends = Vec::new();
        if signals.contains(&layer) {
            ends.extend(signals.iter().any(|&i| i > layer).then_some(FeedEnd::Entry));
            ends.extend(signals.iter().any(|&i| i < layer).then_some(FeedEnd::Exit));
        }
        ends
    }

    /// Moves the trace at `end` to signal layer `layer`. If the exit wouldn't be below the entry any more, the other trace
    /// goes to the next signal layer. A drill that is too short gets longer.
    pub fn set_feed_layer(&mut self, end: FeedEnd, layer: usize) {
        if !self.feeds_possible_on(layer).contains(&end) {
            return;
        }
        match end {
            FeedEnd::Entry => self.entry_layer = layer,
            FeedEnd::Exit => {
                self.exit_layer = layer;
                let signals = self.stackup.signal_layer_indices();
                let above = signals.into_iter().rfind(|&i| i < layer);
                self.entry_layer = above.map_or(self.entry_layer, |above| self.entry_layer.min(above));
            }
        }
        self.fit_layers_to_stackup();
    }

    /// The sizes of the via that can't be made together, each with the reason. [`Self::validate`] refuses them too, one
    /// at a time.
    pub fn size_problems(&self) -> Vec<(ViaSearchParam, &'static str)> {
        use ViaSearchParam as Size;
        let own_antipad = |i: &usize| self.layers.get(i).and_then(|own| own.antipad_diameter_m);
        let own_pad = |own: &ViaLayer| own.pad_diameter_m.is_some_and(|d| d < self.drill_diameter_m);
        let mut problems = Vec::new();
        let mut clash = |sizes: [Size; 2], why| problems.extend(sizes.map(|size| (size, why)));
        let wider = "The drill is wider than the pad";
        if self.drill_diameter_m > self.pad_diameter_m {
            clash([Size::DrillDiameter, Size::PadDiameter], wider);
        }
        for (&i, _) in self.layers.iter().filter(|(_, own)| own_pad(own)) {
            clash([Size::DrillDiameter, Size::LayerPad(i)], wider);
        }
        let fills = "The drill is as wide as the antipad or wider";
        if self.drill_diameter_m >= self.antipad_diameter_m {
            clash([Size::DrillDiameter, Size::AntipadDiameter], fills);
        }
        for (&i, _) in self.layers.iter().filter(|(i, _)| own_antipad(i).is_some_and(|d| d <= self.drill_diameter_m)) {
            clash([Size::DrillDiameter, Size::LayerAntipad(i)], fills);
        }
        for i in self.drilled_pour() {
            if self.needs_pad(i) && self.antipad_diameter_at(i) <= self.pad_diameter_at(i) {
                let antipad = if own_antipad(&i).is_some() { Size::LayerAntipad(i) } else { Size::AntipadDiameter };
                clash([self.pad_size_on(i), antipad], "The pad touches the pour: the antipad has to be wider");
            }
        }
        if let Some(pitch_m) = self.via_pitch_m() {
            if pitch_m <= self.drill_diameter_m {
                clash([Size::DrillDiameter, Size::ViaPitch], "The two vias of the pair overlap");
            } else if let Some(i) = self.pad_layers().into_iter().find(|&i| pitch_m <= self.pad_diameter_at(i)) {
                clash([self.pad_size_on(i), Size::ViaPitch], "The pads of the pair overlap");
            }
        }
        problems
    }

    /// The copper layers that the drill can start on (`Top`) or stop on (`Bottom`), so that it joins both traces.
    pub fn drill_end_layers(&self, side: BoardSide) -> Vec<usize> {
        let joins = |&i: &usize| match side {
            BoardSide::Top => i <= self.entry_layer,
            BoardSide::Bottom => i >= self.exit_layer,
        };
        self.copper_indices().into_iter().filter(joins).collect()
    }

    /// Moves one end of the drill to copper layer `layer`, if it can end there. From the top layer to the bottom one it is
    /// a through-hole.
    pub fn set_drill_end(&mut self, side: BoardSide, layer: usize) {
        let Some((mut top, mut bottom)) = self.drill_indices() else {
            return;
        };
        if !self.drill_end_layers(side).contains(&layer) {
            return;
        }
        match side {
            BoardSide::Top => top = layer,
            BoardSide::Bottom => bottom = layer,
        }
        let is_through = self.span_indices(ViaSpan::Through) == Some((top, bottom));
        self.drill = if is_through { ViaSpan::Through } else { ViaSpan::Layers { top, bottom } };
    }

    /// All `Ground` (`Plane`) copper layer indices strictly between the entry and exit layers,
    /// top to bottom: the planes the signal path crosses.
    pub fn inner_plane_indices(&self) -> Vec<usize> {
        let (Some(entry), Some(exit)) = (self.entry_signal_idx(), self.exit_signal_idx()) else {
            return Vec::new();
        };
        ((entry + 1)..exit)
            .filter(|&i| self.stackup.layers[i].is_plane())
            .collect()
    }

    /// The first and last planes the signal path crosses, between which the two-plane measurement
    /// and the 2D model describe the via's core. `None` when it crosses fewer than two.
    pub fn core_planes(&self) -> Option<(usize, usize)> {
        let planes = self.inner_plane_indices();
        (planes.len() >= 2).then(|| (planes[0], planes[planes.len() - 1]))
    }

    /// Whether `layer` is a copper layer that the drill passes or stops on.
    fn is_drilled(&self, layer: usize) -> bool {
        self.drill_indices().is_some_and(|(top, bottom)| (top..=bottom).contains(&layer))
            && self.stackup.layers.get(layer).is_some_and(|l| l.is_copper())
    }

    /// Whether the barrel is on `layer`: drilled, and not backdrilled.
    pub fn has_barrel(&self, layer: usize) -> bool {
        let (Some((lo, hi)), Some(spans)) = (self.barrel_z_range(), self.layer_z_spans()) else {
            return false;
        };
        self.is_drilled(layer) && spans[layer].1 >= lo - 1e-12 && spans[layer].0 <= hi + 1e-12
    }

    /// Whether the barrel can't do without its pad on `layer`: a trace joins it, or it ends on a signal layer.
    pub fn needs_pad(&self, layer: usize) -> bool {
        if [self.entry_layer, self.exit_layer].contains(&layer) {
            return true;
        }
        let (Some((lo, hi)), Some(spans)) = (self.barrel_z_range(), self.layer_z_spans()) else {
            return false;
        };
        let ends = |(z0, z1): (f64, f64)| (z0 - lo).abs() <= 1e-12 || (z1 - hi).abs() <= 1e-12;
        self.has_barrel(layer) && self.stackup.layers[layer].is_signal() && ends(spans[layer])
    }

    /// Whether the barrel has a pad on `layer`. An unused one that would touch the ground there is left out.
    pub fn has_pad(&self, layer: usize) -> bool {
        if !self.has_barrel(layer) {
            return false;
        }
        let is_kept = self.keeps_unused_pad(layer);
        let is_clear = !self.stackup.layers[layer].is_ground()
            || self.pad_radius_at(layer) < self.antipad_radius_at(layer);
        self.needs_pad(layer) || is_kept && is_clear
    }

    /// Whether an unused pad on `layer` is to be kept: the layer's own choice, or that for all of them.
    pub fn keeps_unused_pad(&self, layer: usize) -> bool {
        self.layers.get(&layer).and_then(|own| own.pad).unwrap_or(self.unused_pads)
    }

    /// The copper layers on which the barrel has a pad, top to bottom.
    pub fn pad_layers(&self) -> Vec<usize> {
        self.copper_indices().into_iter().filter(|&i| self.has_pad(i)).collect()
    }

    /// Diameter that a pad on `layer` has (metres), also if there is none now.
    pub fn pad_diameter_at(&self, layer: usize) -> f64 {
        self.layers.get(&layer).and_then(|own| own.pad_diameter_m).unwrap_or(self.pad_diameter_m)
    }

    /// Radius that a pad on `layer` has (metres).
    pub fn pad_radius_at(&self, layer: usize) -> f64 {
        0.5 * self.pad_diameter_at(layer)
    }

    /// Radius of the pad that the trace at `end` runs into (metres).
    pub fn pad_radius_beside(&self, end: FeedEnd) -> f64 {
        self.pad_radius_at(if end == FeedEnd::Entry { self.entry_layer } else { self.exit_layer })
    }

    /// The smallest and largest diameter of the pads that there are (metres).
    pub fn pad_diameter_range_m(&self) -> (f64, f64) {
        let diameters = self.pad_layers().into_iter().map(|i| self.pad_diameter_at(i));
        let range = diameters.map(|d| (d, d)).reduce(|(lo, hi), (d, _)| (lo.min(d), hi.max(d)));
        range.unwrap_or((self.pad_diameter_m, self.pad_diameter_m))
    }

    /// Radius of the largest pad, for clearances (metres).
    pub fn max_pad_radius_m(&self) -> f64 {
        0.5 * self.pad_diameter_range_m().1
    }

    /// Whether the antipad on `layer` has a diameter of its own.
    pub fn has_own_antipad(&self, layer: usize) -> bool {
        self.layers.get(&layer).is_some_and(|own| own.antipad_diameter_m.is_some())
    }

    /// Whether the pad on `layer` has a diameter of its own.
    pub fn has_own_pad_size(&self, layer: usize) -> bool {
        self.layers.get(&layer).is_some_and(|own| own.pad_diameter_m.is_some())
    }

    /// The size that sets the diameter of the pad on `layer`: its own, or that of all others.
    pub fn pad_size_on(&self, layer: usize) -> ViaSearchParam {
        if self.has_own_pad_size(layer) { ViaSearchParam::LayerPad(layer) } else { ViaSearchParam::PadDiameter }
    }

    /// Radius of the signal via's copper on `layer` (metres): of its pad, or of the barrel without one. `None` where
    /// there is no barrel.
    pub fn copper_radius_at(&self, layer: usize) -> Option<f64> {
        let diameter_m = if self.has_pad(layer) { self.pad_diameter_at(layer) } else { self.drill_diameter_m };
        self.has_barrel(layer).then_some(0.5 * diameter_m)
    }

    /// From the via's copper to the edge of the antipad on `layer` (metres), where there are both.
    pub fn antipad_gap_at(&self, layer: usize) -> Option<f64> {
        let copper_m = self.copper_radius_at(layer).filter(|_| self.antipad_layers().contains(&layer))?;
        Some(self.antipad_radius_at(layer) - copper_m)
    }

    /// Gives `layer` the antipad that is `gap_m` wider all round than the via's copper there now. The diameter is what
    /// is kept, so it stays when the pad changes.
    pub fn set_antipad_gap(&mut self, layer: usize, gap_m: f64) {
        if let Some(copper_m) = self.copper_radius_at(layer) {
            self.edit_layer(layer, |own| own.antipad_diameter_m = Some(2.0 * (copper_m + gap_m)));
        }
    }

    /// The planes that the drill passes, top to bottom.
    fn drilled_planes(&self) -> impl Iterator<Item = usize> {
        let span = self.drill_indices().map_or(0..0, |(top, bottom)| top..bottom + 1);
        span.filter(|&i| self.stackup.layers[i].is_plane())
    }

    /// Whether the drill passes a ground plane, and so has an antipad.
    pub fn has_antipad(&self) -> bool {
        self.drilled_planes().next().is_some()
    }

    /// The copper layers with an antipad: the planes and poured layers that the drill passes, top to bottom.
    pub fn antipad_layers(&self) -> Vec<usize> {
        let mut layers: Vec<usize> = self.drilled_planes().chain(self.drilled_pour()).collect();
        layers.sort_unstable();
        layers
    }

    /// Whether a pierced ground plane at `plane_idx` belongs to the exit side (closer in `z` to
    /// the exit signal layer than to the entry signal layer).
    pub fn is_exit_antipad_plane(&self, plane_idx: usize) -> bool {
        let (Some(entry_idx), Some(exit_idx)) = (self.entry_signal_idx(), self.exit_signal_idx())
        else {
            return false;
        };
        let (Some(z_p), Some(z_in), Some(z_out)) = (
            self.copper_z(plane_idx),
            self.copper_z(entry_idx),
            self.copper_z(exit_idx),
        ) else {
            return plane_idx > entry_idx && (plane_idx as isize - exit_idx as isize).abs() < (plane_idx as isize - entry_idx as isize).abs();
        };
        (z_p - z_out).abs() < (z_p - z_in).abs() - 1e-12
    }

    /// The planes that the drill passes nearer to the exit than to the entry, top to bottom.
    pub fn exit_planes(&self) -> Vec<usize> {
        self.drilled_planes().filter(|&i| self.is_exit_antipad_plane(i)).collect()
    }

    /// Whether the drill passes planes on the side of the entry and on that of the exit, so that their
    /// antipads can differ.
    pub fn has_exit_antipad(&self) -> bool {
        let exit = self.exit_planes().len();
        exit > 0 && exit < self.drilled_planes().count()
    }

    /// Whether a plane on the side of the exit has an antipad of its own.
    pub fn has_own_exit_antipad(&self) -> bool {
        self.exit_planes().into_iter().any(|i| self.has_own_antipad(i))
    }

    /// Gives every plane on the side of the exit an antipad of its own, or none.
    pub fn set_exit_antipads(&mut self, diameter_m: Option<f64>) {
        for i in self.exit_planes() {
            self.edit_layer(i, |own| own.antipad_diameter_m = diameter_m);
        }
    }

    /// Radius of the signal via's barrel.
    pub fn barrel_radius_m(&self) -> f64 {
        0.5 * self.drill_diameter_m
    }

    /// Shape of the antipad on `layer`. A single via has none but round ones, see [`Self::has_slot_at`].
    pub fn antipad_shape_at(&self, layer: usize) -> AntipadShape {
        self.layers.get(&layer).and_then(|own| own.antipad_shape).unwrap_or(self.antipad_shape)
    }

    /// Whether the antipad on `layer` is one slot round both barrels, instead of a circle round each.
    pub fn has_slot_at(&self, layer: usize) -> bool {
        self.is_differential() && self.antipad_shape_at(layer) == AntipadShape::Slot
    }

    /// The copper layers with a slot, top to bottom.
    pub fn slot_layers(&self) -> Vec<usize> {
        self.antipad_layers().into_iter().filter(|&i| self.has_slot_at(i)).collect()
    }

    /// Whether any layer has a slot.
    pub fn has_slots(&self) -> bool {
        !self.slot_layers().is_empty()
    }

    /// Makes all antipads round.
    pub fn clear_slots(&mut self) {
        self.antipad_shape = AntipadShape::Round;
        for i in self.layers.keys().copied().collect::<Vec<_>>() {
            self.edit_layer(i, |own| own.antipad_shape = None);
        }
    }

    /// Radius of the antipads without a diameter of their own.
    pub fn antipad_radius_m(&self) -> f64 {
        0.5 * self.antipad_diameter_m
    }

    /// Diameter of the antipad on `layer` (metres).
    pub fn antipad_diameter_at(&self, layer: usize) -> f64 {
        self.layers.get(&layer).and_then(|own| own.antipad_diameter_m).unwrap_or(self.antipad_diameter_m)
    }

    /// Radius of the antipad on `layer` (metres).
    pub fn antipad_radius_at(&self, layer: usize) -> f64 {
        0.5 * self.antipad_diameter_at(layer)
    }

    /// The nearest plane that the drill passes on the side of the trace at `end`.
    pub fn plane_beside(&self, end: FeedEnd) -> Option<usize> {
        let on_exit_side = end == FeedEnd::Exit;
        let feed = if on_exit_side { self.exit_layer } else { self.entry_layer };
        self.drilled_planes()
            .filter(|&i| self.is_exit_antipad_plane(i) == on_exit_side)
            .min_by_key(|&i| i.abs_diff(feed))
    }

    /// Radius of the antipad beside the trace at `end`, in the nearest plane on its side of the via.
    pub fn antipad_radius_beside(&self, end: FeedEnd) -> f64 {
        self.plane_beside(end).map_or(self.antipad_radius_m(), |i| self.antipad_radius_at(i))
    }

    /// Whether that antipad is a slot.
    pub fn has_slot_beside(&self, end: FeedEnd) -> bool {
        self.plane_beside(end).is_some_and(|i| self.has_slot_at(i))
    }

    /// Largest antipad radius in the planes that the drill passes, for clearances.
    pub fn max_antipad_radius_m(&self) -> f64 {
        self.drilled_planes()
            .map(|i| self.antipad_radius_at(i))
            .reduce(f64::max)
            .unwrap_or(self.antipad_radius_m())
    }

    /// Indices in `self.stackup.layers` of the drill's top and bottom copper layers.
    pub fn drill_indices(&self) -> Option<(usize, usize)> {
        self.span_indices(self.drill)
    }

    /// Whether the drill is through-hole, blind or buried.
    pub fn via_kind(&self) -> ViaKind {
        let copper = self.copper_indices();
        let Some((top, bottom)) = self.drill_indices() else {
            return ViaKind::Through;
        };
        match (copper.first() == Some(&top), copper.last() == Some(&bottom)) {
            (true, true) => ViaKind::Through,
            (false, false) => ViaKind::Buried,
            _ => ViaKind::Blind,
        }
    }

    /// Shifted `z` spans `(z_lo, z_hi)` for every layer in `self.stackup.layers` as simulated (see
    /// [`Self::meshed_copper_thickness_m`]), with the bottom of the bottom-most copper layer at
    /// `z = 0.0`.
    pub fn layer_z_spans(&self) -> Option<Vec<(f64, f64)>> {
        let copper = self.copper_indices();
        let bottom = *copper.last()?;
        let mut meshed = self.stackup.clone();
        for &i in &copper {
            meshed.set_layer_thickness_m(i, self.meshed_copper_thickness_m(i));
        }
        let raw = meshed.z_spans_from_bottom();
        let z_ref = raw[bottom].0;
        Some(raw.into_iter().map(|(a, b)| (a - z_ref, b - z_ref)).collect())
    }

    /// The outer face of a surface copper layer, the middle of an inner one.
    pub fn copper_z(&self, layer_idx: usize) -> Option<f64> {
        let spans = self.layer_z_spans()?;
        let copper = self.copper_indices();
        let (lo, hi) = *spans.get(layer_idx)?;
        Some(if copper.first() == Some(&layer_idx) {
            hi
        } else if copper.last() == Some(&layer_idx) {
            lo
        } else {
            0.5 * (lo + hi)
        })
    }

    /// Where the trace at `end` sits and the line it forms. Its reference is the nearest copper
    /// carrying ground above or below it (a plane, or a poured signal layer: solid ground beside
    /// the other layer's traces), the one towards the via on a tie.
    pub fn feed(&self, end: FeedEnd) -> Option<Feed> {
        let idx = self.feed_idx(end)?;
        let spans = self.layer_z_spans()?;
        let above = self.stackup.nearest_ground_above(idx);
        let below = self.stackup.nearest_ground_below(idx);
        // The face of a plane towards the trace.
        let face = |p: usize| if p > idx { spans[p].1 } else { spans[p].0 };
        // The trace's face towards a plane.
        let near = |p: usize| if p > idx { spans[idx].0 } else { spans[idx].1 };
        let gap = |p: usize| self.stackup.dielectric_between(p.min(idx), p.max(idx));
        let ref_plane = match (above, below) {
            (Some(a), Some(b)) => {
                let (da, db) = ((face(a) - near(a)).abs(), (near(b) - face(b)).abs());
                if (da - db).abs() <= 1e-12 {
                    if end == FeedEnd::Entry { b } else { a }
                } else if da < db {
                    a
                } else {
                    b
                }
            }
            (Some(p), None) | (None, Some(p)) => p,
            (None, None) => return None,
        };
        let line = match (above, below) {
            (Some(a), Some(b)) => {
                let (ga, gb) = (gap(a)?, gap(b)?);
                FeedLine::Stripline {
                    height_below_m: gb.total_thickness_m,
                    er_below: gb.effective_er,
                    height_above_m: ga.total_thickness_m,
                    er_above: ga.effective_er,
                }
            }
            _ => {
                let g = gap(ref_plane)?;
                FeedLine::Microstrip {
                    height_m: g.total_thickness_m,
                    epsilon_r: g.effective_er,
                }
            }
        };
        Some(Feed {
            layer_idx: idx,
            ref_plane_idx: ref_plane,
            z_m: near(ref_plane),
            ref_z_m: face(ref_plane),
            line,
        })
    }

    /// Indices in `self.stackup.layers` of the signal layers poured with ground: those the
    /// stackup marks as carrying signal and ground.
    pub fn pour_layer_indices(&self) -> Vec<usize> {
        (0..self.stackup.layers.len())
            .filter(|&i| self.stackup.layers[i].is_poured_signal())
            .collect()
    }

    /// The stitching fence, when there is pour for it to stitch.
    pub fn fence(&self) -> Option<StitchingFence> {
        self.pour.fence.filter(|_| !self.pour_layer_indices().is_empty())
    }

    /// The poured layers that the drill passes, top to bottom.
    pub fn drilled_pour(&self) -> impl Iterator<Item = usize> {
        self.pour_layer_indices().into_iter().filter(|&i| self.is_drilled(i))
    }

    /// Largest antipad radius in the pour, or 0 without pour.
    pub fn pour_pad_reach_m(&self) -> f64 {
        self.drilled_pour().map(|i| self.antipad_radius_at(i)).fold(0.0, f64::max)
    }

    /// `y` span of the traces at `end`, from the lowest outer edge to the highest.
    pub fn trace_span_y_at(&self, end: FeedEnd) -> Result<(f64, f64), String> {
        let half_w = 0.5 * self.trace_width_at(end)?;
        let ys = self.trace_centres_y_at(end)?;
        let lo = ys.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Ok((lo - half_w, hi + half_w))
    }

    /// Height of a box that cuts the copper sheet at `layer_idx` without reaching the copper
    /// layers either side: the thinner neighbouring layer, or `fallback` with none.
    fn sheet_carve_height(&self, layer_idx: usize, fallback: f64) -> f64 {
        let h = [layer_idx.checked_sub(1), Some(layer_idx + 1)]
            .into_iter()
            .flatten()
            .filter_map(|i| self.stackup.layers.get(i))
            .map(|l| l.thickness_m)
            .filter(|&h| h > 0.0)
            .fold(f64::INFINITY, f64::min);
        if h.is_finite() { h } else { fallback }
    }

    /// `z` range of the plated barrel: the drill span, less any backdrilled length.
    pub fn barrel_z_range(&self) -> Option<(f64, f64)> {
        let (top, bottom) = self.drill_indices()?;
        let spans = self.layer_z_spans()?;
        let (mut lo, mut hi) = (spans[bottom].0, spans[top].1);
        if let Some(bd) = self.backdrill_top {
            hi = hi.min(spans[self.entry_signal_idx()?].1 + bd.residual_stub_m);
        }
        if let Some(bd) = self.backdrill_bottom {
            lo = lo.max(spans[self.exit_signal_idx()?].0 - bd.residual_stub_m);
        }
        Some((lo, hi))
    }

    /// The exit trace's lower face and the entry trace's upper one, which the barrel carries the
    /// signal between. Any barrel past them is a stub.
    pub fn feed_faces_z(&self) -> Option<(f64, f64)> {
        let spans = self.layer_z_spans()?;
        Some((spans[self.exit_signal_idx()?].0, spans[self.entry_signal_idx()?].1))
    }

    /// Thickness-weighted permittivity of the board between `z_lo` and `z_hi`.
    fn mean_er_between(&self, z_lo: f64, z_hi: f64) -> f64 {
        let Some(spans) = self.layer_z_spans() else {
            return 1.0;
        };
        let (mut sum, mut total) = (0.0, 0.0);
        for (layer, &(a, b)) in self.stackup.layers.iter().zip(&spans) {
            let Some(er) = layer.epsilon_r() else {
                continue;
            };
            let overlap = (b.min(z_hi) - a.max(z_lo)).max(0.0);
            sum += overlap * f64::from(er);
            total += overlap;
        }
        if total > 0.0 { sum / total } else { 1.0 }
    }

    /// The barrel left above the entry layer and below the exit layer, with their quarter-wave
    /// resonances. Empty when the drill stops at both feed layers.
    pub fn stubs(&self) -> Vec<ViaStub> {
        let (Some((lo, hi)), Some((exit, entry))) = (self.barrel_z_range(), self.feed_faces_z()) else {
            return Vec::new();
        };
        [(BoardSide::Top, entry, hi), (BoardSide::Bottom, lo, exit)]
            .into_iter()
            .filter(|&(_, a, b)| b - a > 1e-9)
            .map(|(side, a, b)| {
                let length_m = b - a;
                let epsilon_r_eff = self.mean_er_between(a, b);
                ViaStub {
                    side,
                    length_m,
                    epsilon_r_eff,
                    quarter_wave_hz: C0_SI / (4.0 * length_m * epsilon_r_eff.sqrt()),
                }
            })
            .collect()
    }

    /// Dielectric between the entry trace and its reference plane.
    pub fn top_prepreg_summary(&self) -> Option<DielectricSummary> {
        let f = self.feed(FeedEnd::Entry)?;
        self.stackup.dielectric_between(
            f.layer_idx.min(f.ref_plane_idx),
            f.layer_idx.max(f.ref_plane_idx),
        )
    }

    /// Dielectric across the core, between the first and last planes the signal path crosses.
    pub fn core_summary(&self) -> Option<DielectricSummary> {
        let (top, bottom) = self.core_planes()?;
        self.stackup.dielectric_between(top, bottom)
    }

    /// Dielectric thickness between the entry trace and its reference plane.
    pub fn prepreg_thickness_m(&self) -> f64 {
        self.top_prepreg_summary()
            .map_or(0.4e-3, |d| d.total_thickness_m)
    }

    /// Effective outer prepreg relative permittivity.
    pub fn prepreg_er(&self) -> f32 {
        self.top_prepreg_summary()
            .map_or(4.4, |d| d.effective_er as f32)
    }

    /// Total core dielectric thickness between top-most and bottom-most inner ground planes.
    pub fn core_thickness_m(&self) -> f64 {
        self.core_summary()
            .map_or(3.2e-3, |d| d.total_thickness_m)
    }

    /// Effective core relative permittivity between top-most and bottom-most inner ground planes.
    pub fn core_er(&self) -> f32 {
        self.core_summary().map_or(4.4, |d| d.effective_er as f32)
    }

    /// `z` of `[exit trace's lower face, lowest crossed plane's bottom face, highest crossed
    /// plane's top face, entry trace's upper face]`, bottom to top. With no plane crossed, both
    /// middle entries sit halfway between the traces.
    pub fn layers_z(&self) -> [f64; 4] {
        let (exit, entry) = self.feed_faces_z().unwrap_or((0.0, 0.0));
        let planes = self.inner_plane_indices();
        match (self.layer_z_spans(), planes.first(), planes.last()) {
            (Some(spans), Some(&top), Some(&bottom)) => {
                [exit, spans[bottom].0, spans[top].1, entry]
            }
            _ => {
                let mid = 0.5 * (entry + exit);
                [exit, mid, mid, entry]
            }
        }
    }

    /// The coaxial section's two measurement planes, a quarter of the core in from each ground.
    pub fn coax_planes_z(&self) -> [f64; 2] {
        let [_, l3, l2, _] = self.layers_z();
        let c = (l2 - l3).max(1e-9);
        [l3 + 0.25 * c, l3 + 0.75 * c]
    }

    pub fn port1_x_m(&self) -> f64 {
        self.port_margin_m
    }

    pub fn via_x_m(&self) -> f64 {
        self.port_margin_m + self.entry_length_m
    }

    pub fn port2_x_m(&self) -> f64 {
        self.port_margin_m + self.entry_length_m + self.exit_length_m
    }

    pub fn board_length_m(&self) -> f64 {
        self.port2_x_m() + self.port_margin_m
    }

    pub fn via_centre(&self) -> (f64, f64) {
        (self.via_x_m(), 0.5 * self.board_width_m)
    }

    /// Lowest cutoff of the first higher parallel-plate mode, `c / (2 h sqrt(εr))`, over the pairs
    /// of neighbouring planes the drill passes. Infinite when it passes fewer than two planes.
    pub fn core_cutoff_hz(&self) -> f64 {
        let Some((top, bottom)) = self.drill_indices() else {
            return f64::INFINITY;
        };
        let planes: Vec<usize> = (top..=bottom)
            .filter(|&i| self.stackup.layers[i].is_ground())
            .collect();
        planes
            .windows(2)
            .filter_map(|p| self.stackup.dielectric_between(p[0], p[1]))
            .map(|d| C0_SI / (2.0 * d.total_thickness_m * d.effective_er.sqrt()))
            .fold(f64::INFINITY, f64::min)
    }

    /// The symbol of the trace width at `end`, numbered by its layer's row in the stackup: `W0`.
    pub fn trace_width_symbol(&self, end: FeedEnd) -> String {
        self.feed_idx(end).map_or_else(|| "W".to_owned(), |layer| format!("W{layer}"))
    }

    /// The symbol of the gap between a pair's traces at `end`, like [`Self::trace_width_symbol`]: `S0`.
    pub fn trace_gap_symbol(&self, end: FeedEnd) -> String {
        self.feed_idx(end).map_or_else(|| "S".to_owned(), |layer| format!("S{layer}"))
    }

    /// How the width of the trace at `end` is chosen. An exit trace that is the
    /// [same as the entry's](TraceWidth::SameAsEntry) is fixed at the entry's width.
    pub fn trace_width_setting(&self, end: FeedEnd) -> TraceWidth {
        match (end, self.exit_trace_width) {
            (FeedEnd::Exit, Some(TraceWidth::SameAsEntry)) => self
                .trace_width_at(FeedEnd::Entry)
                .map_or(self.trace_width, TraceWidth::FixedM),
            (FeedEnd::Exit, Some(width)) => width,
            _ => self.trace_width,
        }
    }

    /// Sets the impedance wanted along the whole path: at the ports, and of every trace whose width
    /// is solved for a target.
    pub fn set_target_ohms(&mut self, ohms: f64) {
        self.port_ohms = ohms;
        for width in [Some(&mut self.trace_width), self.exit_trace_width.as_mut()] {
            if let Some(TraceWidth::AutoTargetOhms(z)) = width {
                *z = ohms;
            }
        }
    }

    /// Whether the width of the trace at `end` is solved for a target impedance.
    pub fn has_auto_width(&self, end: FeedEnd) -> bool {
        matches!(self.trace_width_setting(end), TraceWidth::AutoTargetOhms(_))
    }

    /// Whether the traces are the same line at both ends: same width, gaps, copper, dielectric and pour.
    pub fn feeds_match(&self) -> bool {
        // Two traces for the same target are compared by the formula's widths, as the 2D solve may have
        // done only one of them yet.
        let is_same_ask = self.trace_width_setting(FeedEnd::Entry) == self.trace_width_setting(FeedEnd::Exit);
        let line = |end| {
            let width_m = if is_same_ask { self.formula_trace_width_at(end) } else { self.trace_width_at(end) }.ok()?;
            let (z, v) = self.line_analytics(end, width_m).ok()?;
            let gaps = [self.trace_gap_at(end), self.coplanar_gap_at(end)].map(|gap| gap.unwrap_or(0.0));
            Some([z, v, width_m, self.feed_thickness_m(end), gaps[0], gaps[1]])
        };
        match (line(FeedEnd::Entry), line(FeedEnd::Exit)) {
            (Some(a), Some(b)) => a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 2e-3 * b),
            _ => false,
        }
    }

    /// Whether the traces would be the same line if they had the same width, and a pair the same gap.
    pub fn feeds_are_alike(&self) -> bool {
        let same_size = Self { exit_trace_width: None, exit_trace_gap_m: None, ..self.clone() };
        same_size.feeds_match()
    }

    /// Width of the entry trace (metres); see [`Self::trace_width_at`].
    pub fn resolved_trace_width_m(&self) -> Result<f64, String> {
        self.trace_width_at(FeedEnd::Entry)
    }

    /// Width of the trace at `end` (metres): fixed, or solved for the target impedance on the
    /// line that layer forms (microstrip or stripline, single or coupled).
    pub fn trace_width_at(&self, end: FeedEnd) -> Result<f64, String> {
        if self.has_auto_width(end)
            && let Some(Ok(solved)) = self.solved_feed(end)
        {
            return Ok(solved.width_m);
        }
        self.formula_trace_width_at(end)
    }

    /// The trace width at `end` from the textbook formulas: the set width, or the width the
    /// formula gives for the target (microstrip, grounded coplanar where a single trace's layer is
    /// poured, or stripline). The
    /// starting point of the 2D solve, and the stand-in until it is done.
    pub fn formula_trace_width_at(&self, end: FeedEnd) -> Result<f64, String> {
        let z_target = match self.trace_width_setting(end) {
            TraceWidth::FixedM(w) if w.is_finite() && w > 0.0 => return Ok(w),
            TraceWidth::FixedM(_) => {
                return Err("trace width must be finite and positive".to_owned());
            }
            TraceWidth::AutoTargetOhms(z) => z,
            TraceWidth::SameAsEntry => {
                return Err("the entry trace needs a width of its own".to_owned());
            }
        };
        let feed = self.feed(end).ok_or_else(|| no_feed_message(end))?;
        let t = self.feed_thickness_m(end);
        let ohms = |w| self.line_analytics(end, w).map(|(z, _)| z);
        match (feed.line, self.trace_gap_at(end)) {
            (FeedLine::Microstrip { height_m, .. }, None) if self.coplanar_gap_at(end).is_some() => {
                width_for_ohms(z_target, height_m, ohms)
            }
            (FeedLine::Microstrip { height_m, epsilon_r }, None) => {
                microstrip_width_for_z0(z_target, height_m, epsilon_r, t)
            }
            (FeedLine::Microstrip { height_m, epsilon_r }, Some(gap_m)) => {
                coupled_microstrip_width_for_zdiff(z_target, gap_m, height_m, epsilon_r, t)
            }
            (FeedLine::Stripline { height_below_m, height_above_m, .. }, _) => {
                width_for_ohms(z_target, height_below_m.min(height_above_m), ohms)
            }
        }
    }

    /// Copper thickness of the trace at `end` (metres).
    fn feed_thickness_m(&self, end: FeedEnd) -> f64 {
        self.feed_idx(end).and_then(|i| self.stackup.layer_thickness_m(i)).unwrap_or(0.0)
    }

    /// The gap from the trace at `end` to coplanar ground round it, when its layer is poured.
    pub fn coplanar_gap_at(&self, end: FeedEnd) -> Option<f64> {
        let idx = self.feed_idx(end)?;
        self.pour_layer_indices().contains(&idx).then_some(self.pour.trace_gap_at(end))
    }

    /// Analytical impedance (`Z0`, or `Z_diff` for a pair) and phase velocity (odd mode for a
    /// pair) of the trace at `end` if it were `w` wide. A single microstrip with coplanar ground is
    /// a grounded coplanar waveguide, whose formula takes the copper as thin; the other lines leave
    /// the pour out.
    fn line_analytics(&self, end: FeedEnd, w: f64) -> Result<(f64, f64), String> {
        let line = self.feed(end).ok_or_else(|| no_feed_message(end))?.line;
        let t = self.feed_thickness_m(end);
        match (line, self.trace_gap_at(end)) {
            (FeedLine::Microstrip { height_m, epsilon_r }, None)
                if let Some(s) = self.coplanar_gap_at(end) =>
            {
                let (z0, e_eff) = grounded_cpw_z0(w, s, height_m, epsilon_r)?;
                Ok((z0, C0_SI / e_eff.sqrt()))
            }
            (FeedLine::Microstrip { height_m, epsilon_r }, None) => {
                let a = microstrip_hammerstad_jensen(w, height_m, epsilon_r, t)?;
                Ok((a.z0_ohms, a.phase_velocity_m_s))
            }
            (FeedLine::Microstrip { height_m, epsilon_r }, Some(trace_gap_m)) => {
                let a = coupled_microstrip_kirschning_jensen(w, trace_gap_m, height_m, epsilon_r, t)?;
                Ok((a.z_diff_ohms, a.vp_odd_m_s))
            }
            (
                FeedLine::Stripline {
                    height_below_m,
                    er_below,
                    height_above_m,
                    er_above,
                },
                None,
            ) => {
                let a = stripline_cohn(w, height_below_m, er_below, height_above_m, er_above, t)?;
                Ok((a.z0_ohms, a.phase_velocity_m_s))
            }
            (
                FeedLine::Stripline {
                    height_below_m,
                    er_below,
                    height_above_m,
                    er_above,
                },
                Some(trace_gap_m),
            ) => {
                // Cohn's coupled stripline is centred in one dielectric: use the whole plate
                // spacing and its thickness-weighted permittivity.
                let h = height_below_m + height_above_m;
                let er = (er_below * height_below_m + er_above * height_above_m) / h;
                let a = coupled_stripline_cohn(w, trace_gap_m, h + t, er, t)?;
                Ok((a.z_diff_ohms, a.phase_velocity_m_s))
            }
        }
    }

    /// Analytical impedance (`Z0`, or `Z_diff` for a pair) and phase velocity of the trace at
    /// `end`.
    pub fn feed_line_analytics(&self, end: FeedEnd) -> Result<(f64, f64), String> {
        if let Some(Ok(solved)) = self.solved_feed(end) {
            return Ok((solved.z_ohms, solved.phase_velocity_m_s()));
        }
        self.line_analytics(end, self.trace_width_at(end)?)
    }

    /// The feed's impedance and phase velocity from the textbook formula alone, at the width
    /// in use.
    pub fn formula_feed_line_analytics(&self, end: FeedEnd) -> Result<(f64, f64), String> {
        self.line_analytics(end, self.trace_width_at(end)?)
    }

    /// Hammerstad–Jensen analytical parameters of the outer microstrips (single-ended).
    pub fn microstrip_analytics(&self) -> Result<MicrostripAnalytics, String> {
        let w = self.resolved_trace_width_m()?;
        microstrip_hammerstad_jensen(
            w,
            self.prepreg_thickness_m(),
            f64::from(self.prepreg_er()),
            self.feed_thickness_m(FeedEnd::Entry),
        )
    }

    /// Kirschning–Jensen analytical parameters of the outer edge-coupled differential microstrips
    /// (returns `None` in single-ended mode).
    pub fn coupled_microstrip_analytics(&self) -> Option<Result<CoupledMicrostripAnalytics, String>> {
        let trace_gap_m = self.trace_gap_m()?;
        let w = match self.resolved_trace_width_m() {
            Ok(w) => w,
            Err(e) => return Some(Err(e)),
        };
        Some(coupled_microstrip_kirschning_jensen(
            w,
            trace_gap_m,
            self.prepreg_thickness_m(),
            f64::from(self.prepreg_er()),
            self.feed_thickness_m(FeedEnd::Entry),
        ))
    }

    /// Analytical impedance of the entry trace (`Z0` for single-ended, `Z_diff` for
    /// differential).
    pub fn feed_impedance_ohms(&self) -> Result<f64, String> {
        Ok(self.feed_line_analytics(FeedEnd::Entry)?.0)
    }

    /// Analytical impedance of the exit trace (`Z0` for single-ended, `Z_diff` for
    /// differential).
    pub fn exit_feed_impedance_ohms(&self) -> Result<f64, String> {
        Ok(self.feed_line_analytics(FeedEnd::Exit)?.0)
    }

    /// Return via centres, relative to [`Self::via_centre`], that run through the whole core
    /// (between the outermost planes the signal drill crosses), with their equivalent radius.
    /// Empty without a core, or when the ring's vias stop short of either core plane.
    pub fn core_return_vias_rel(&self) -> (Vec<(f64, f64)>, f64) {
        let (Some((top, bottom)), Some((a, b))) =
            (self.core_planes(), self.return_via_span_indices())
        else {
            return (Vec::new(), 0.0);
        };
        if a > top || b < bottom {
            return (Vec::new(), 0.0);
        }
        (self.return_via_positions_rel(), self.return_vias.via.radius_m())
    }

    /// Coaxial section impedance from the 2D quasi-static cross-section solve:
    /// - Single-ended: `Z0` against the return vias that run through the core.
    /// - Differential: `Z_diff` (with or without return vias through the core).
    pub fn coax_z0_2d(&self) -> Option<Result<f64, String>> {
        match self.topology {
            ViaTopology::SingleEnded => {
                let (rods, rod_r) = self.core_return_vias_rel();
                if rods.is_empty() {
                    return None;
                }
                let (barrel_r, er) = (self.barrel_radius_m(), f64::from(self.core_er()));
                Some(CORES.get_or_solve(format!("{barrel_r:?} {rods:?} {rod_r:?} {er:?}"), || {
                    gpu_common::profile_scope!("coax_rods_impedance_2d");
                    coax_rods_impedance_2d(barrel_r, &rods, rod_r, er, 64)
                }))
            }
            ViaTopology::Differential { .. } => {
                self.diff_coax_2d().map(|r| r.map(|a| a.z_diff_ohms))
            }
        }
    }

    /// Full 2D quasi-static modal analysis (`Z_diff`, `Z_comm`, `Z0_odd`, `Z0_even`, `k`) for a
    /// differential via pair (returns `None` in single-ended mode).
    pub fn diff_coax_2d(&self) -> Option<Result<DiffCoaxAnalytics, String>> {
        let ViaTopology::Differential { via_pitch_m, .. } = self.topology else {
            return None;
        };
        let (rods, rod_r) = self.core_return_vias_rel();
        let (barrel_r, er) = (self.barrel_radius_m(), f64::from(self.core_er()));
        Some(PAIR_CORES.get_or_solve(format!("{barrel_r:?} {via_pitch_m:?} {rods:?} {rod_r:?} {er:?}"), || {
            gpu_common::profile_scope!("diff_coax_cage_impedance_2d");
            diff_coax_cage_impedance_2d(barrel_r, via_pitch_m, &rods, rod_r, er, 32)
        }))
    }

    /// Coaxial section impedance from the closed-form approximation: single-ended only, and only
    /// for an evenly spaced ring through the core, which is what the formula assumes.
    pub fn coax_z0_closed_form(&self) -> Option<Result<f64, String>> {
        if self.is_differential() {
            return None;
        }
        let (rods, rod_r) = self.core_return_vias_rel();
        let n = rods.len();
        if n == 0 || matches!(self.return_vias.angles, RingAngles::Placed(_)) {
            return None;
        }
        let mut angles: Vec<f64> = rods.iter().map(|&(x, y)| y.atan2(x).rem_euclid(TAU)).collect();
        angles.sort_by(f64::total_cmp);
        let even = (0..n).all(|k| {
            let next = if k + 1 < n { angles[k + 1] } else { angles[0] + TAU };
            (next - angles[k] - TAU / n as f64).abs() < 1e-6
        });
        even.then(|| {
            coax_cage_impedance(
                self.barrel_radius_m(),
                self.return_vias.distance_m,
                rod_r,
                n,
                f64::from(self.core_er()),
            )
        })
    }

    /// Whether the core has a return via on each of `+X`, `+Y`, `-X` and `-Y` at the ring's
    /// radius: the single-ended core probes measure the voltage along those four paths, which
    /// must end on ground.
    pub fn has_axis_return_vias(&self) -> bool {
        let (rods, _) = self.core_return_vias_rel();
        let rc = self.return_vias.distance_m;
        [(rc, 0.0), (0.0, rc), (-rc, 0.0), (0.0, -rc)]
            .iter()
            .all(|&(ax, ay)| rods.iter().any(|&(x, y)| (x - ax).hypot(y - ay) < 1e-3 * rc))
    }

    /// The voltage paths of the single-ended core probes, relative to [`Self::via_centre`]: each
    /// runs from the barrel to a return via in the core, as axis-aligned legs.
    ///
    /// With a return via on each axis (an even ring), the four straight paths of
    /// [`VOLTAGE_PATHS`], whose average cancels the lopsided field near the planes. Otherwise an
    /// L-shaped path to every return via in the core, along `X` and then `Y`: the voltage between
    /// two conductors doesn't depend on the path, so each gives the barrel's voltage, and their
    /// average smooths the mesh's noise. A leg shorter than a cell could snap to nothing, so it is
    /// left out where the other one ends inside the return via by itself. Empty without return
    /// vias through the core.
    pub fn core_voltage_paths(&self) -> Vec<Vec<CoreVoltageLeg>> {
        let ring = &self.return_vias;
        if self.is_differential() {
            return Vec::new();
        }
        let leg = |axis: Axis3D, from: (f64, f64), to: (f64, f64)| {
            let d = match axis {
                Axis3D::X => to.0 - from.0,
                _ => to.1 - from.1,
            };
            CoreVoltageLeg {
                axis,
                sign: d.signum(),
                from,
                to,
            }
        };
        if self.has_axis_return_vias() {
            let rc = ring.distance_m;
            return VOLTAGE_PATHS
                .iter()
                .map(|&(axis, sign)| {
                    let to = match axis {
                        Axis3D::X => (sign * rc, 0.0),
                        _ => (0.0, sign * rc),
                    };
                    vec![leg(axis, (0.0, 0.0), to)]
                })
                .collect();
        }
        let tiny = self.resolution_m.min(0.9 * ring.via.radius_m());
        self.core_return_vias_rel()
            .0
            .into_iter()
            .map(|(dx, dy)| {
                let mut legs = Vec::new();
                // A via on (or nearly on) an axis takes the one leg along it.
                let corner_x = if dx.abs() > tiny { dx } else { 0.0 };
                if dx.abs() > tiny {
                    legs.push(leg(Axis3D::X, (0.0, 0.0), (dx, 0.0)));
                }
                if dy.abs() > tiny {
                    legs.push(leg(Axis3D::Y, (corner_x, 0.0), (corner_x, dy)));
                }
                legs
            })
            .collect()
    }

    /// Allowed relative error of the via's impedance against the 2D solve at this resolution.
    pub fn coax_z0_tolerance(&self) -> f64 {
        let cells = self.cells_across_barrel();
        if cells >= 16.0 {
            0.015
        } else if cells >= 8.0 {
            0.02
        } else {
            0.04
        }
    }

    /// Allowed relative error of the microstrips' TDR level against Hammerstad–Jensen.
    pub fn microstrip_tolerance(&self) -> f64 {
        let cells = self.prepreg_thickness_m() / self.z_step_m();
        if cells >= 8.0 {
            0.05
        } else if cells >= 4.0 {
            0.08
        } else {
            0.12
        }
    }

    /// Half-side of the square current loop around each signal barrel inside the core. It only depends on the drill if
    /// that is wide, as its sides are grid lines.
    fn current_loop_half_side_m(&self) -> Option<f64> {
        let inner = self.barrel_radius_m();
        let outer = match self.topology {
            ViaTopology::SingleEnded => {
                // The loop must pass inside every return via, round or square.
                self.return_vias.inner_radius_m() / 2f64.sqrt()
            }
            ViaTopology::Differential { via_pitch_m, .. } => {
                // Keep each loop strictly on its own side of y = yc so it encloses only one barrel.
                let midplane_cap = 0.5 * via_pitch_m - 0.5 * self.resolution_m;
                let cage_cap = self.return_vias.inner_radius_m() / 2f64.sqrt();
                midplane_cap.min(cage_cap)
            }
        };
        (outer > inner).then_some((0.7 * outer).max(0.5 * (inner + outer)))
    }

    /// How much of the path at `end` is the way into the via rather than trace: from where the trace
    /// meets its pad, or leaves the pair for a dogbone, to the barrel's centre.
    fn transition_length_m(&self, end: FeedEnd) -> Result<f64, String> {
        let dogbone = self.dogbone_dx_at(end)? * 2f64.sqrt();
        Ok(dogbone.max(self.pad_radius_beside(end)))
    }

    /// The signal path from port 1 to port 2 in five sections, with analytical velocities:
    ///
    /// 1. `Entry trace`, from port 1 to the pad, or to the dogbone of a pair that needs one.
    /// 2. `Entry transition`, over that pad or dogbone to the barrel.
    /// 3. `Via core`, down the barrel from the entry layer to the exit layer, with the return vias
    ///    round it and through any planes.
    /// 4. `Exit transition` and 5. `Exit trace`, the same on the exit layer.
    ///
    /// Every via has all five. Stubs hang off the path, so they are not in it: see
    /// [`Self::stubs`].
    pub fn tdr_path(&self) -> Result<Vec<TdrSection>, String> {
        let entry = self
            .entry_signal_idx()
            .ok_or_else(|| no_feed_message(FeedEnd::Entry))?;
        let exit = self
            .exit_signal_idx()
            .ok_or_else(|| no_feed_message(FeedEnd::Exit))?;
        // The trace runs to the barrel's centre, and a dogbone's diagonal is longer than its run.
        let feed = |end, length_m: f64| -> Result<_, String> {
            let (_, velocity) = self.feed_line_analytics(end)?;
            let total = length_m + self.dogbone_dx_at(end)? * (2f64.sqrt() - 1.0);
            let transition = self.transition_length_m(end)?.min(total);
            Ok((total - transition, transition, velocity))
        };
        let (trace_in, pad_in, v_in) = feed(FeedEnd::Entry, self.entry_length_m)?;
        let (trace_out, pad_out, v_out) = feed(FeedEnd::Exit, self.exit_length_m)?;

        let (mut height, mut delay) = (0.0, 0.0);
        for layer in &self.stackup.layers[entry + 1..exit] {
            if let StackupLayerKind::Dielectric { epsilon_r, .. } = layer.kind {
                height += layer.thickness_m;
                delay += layer.thickness_m * f64::from(epsilon_r).sqrt() / C0_SI;
            }
        }
        let v_core = if delay > 0.0 { height / delay } else { C0_SI };
        Ok(vec![
            TdrSection::new("Entry trace", trace_in, v_in),
            TdrSection::new("Entry transition", pad_in, v_in),
            TdrSection::new("Via core", height, v_core),
            TdrSection::new("Exit transition", pad_out, v_out),
            TdrSection::new("Exit trace", trace_out, v_out),
        ])
    }

    /// Predicted round-trip times and cumulative path distances from port 1 to the ends of every
    /// section of [`Self::tdr_path`].
    pub fn transitions(&self) -> Result<Vec<TransitionMarker>, String> {
        const SECTION_ENDS: [&str; 5] = [
            "Trace → entry pad",
            "Entry pad → via core",
            "Via core → exit pad",
            "Exit pad → trace",
            "Trace → port 2",
        ];
        let mut marker = TransitionMarker {
            name: "Port 1 → trace",
            round_trip_s: 0.0,
            distance_m: 0.0,
        };
        let mut out = vec![marker];
        for (name, section) in SECTION_ENDS.into_iter().zip(self.tdr_path()?) {
            marker = TransitionMarker {
                name,
                round_trip_s: marker.round_trip_s + section.round_trip_s(),
                distance_m: marker.distance_m + section.length_m,
            };
            out.push(marker);
        }
        Ok(out)
    }

    /// Standard deviation of the Gaussian TDR edge (seconds): the port pulse is 20 dB down at
    /// `f_max`.
    pub fn tdr_edge_sigma_s(&self) -> f64 {
        (2.0 * 10f64.ln()).sqrt() / (2.0 * PI * self.f_max_hz)
    }

    /// How far (seconds) a step at either end of the traces smears along the TDR curve, given
    /// [`Self::transitions`]: 2.35 sigma catches 98% of the edge. Never past the middle of a trace.
    pub fn tdr_margin_s(&self, transitions: &[TransitionMarker]) -> f64 {
        let length = |k: usize| transitions[k + 1].round_trip_s - transitions[k].round_trip_s;
        (2.35 * self.tdr_edge_sigma_s())
            .min(0.5 * length(0))
            .min(0.5 * length(4))
    }

    /// Validates all physical and numerical invariants of this via configuration.
    pub fn validate(&self) -> Result<(), String> {
        self.stackup.validate()?;
        for layer in &self.stackup.layers {
            let (er, tan) = (layer.epsilon_r().map_or(1.0, f64::from), layer.loss_tangent().map_or(0.0, f64::from));
            let max = max_loss_tangent(er);
            // It may be the limit itself, rounded to an `f32`
            if tan > max * (1.0 + 1e-5) {
                let name = &layer.name;
                return Err(format!("the loss tangent of '{name}' is {tan:.4}, but at most {max:.3} fits its εr"));
            }
        }
        if let Some(rz) = self.copper_roughness_m
            && !(0.0..=Self::MAX_COPPER_ROUGHNESS_M).contains(&rz)
        {
            let (um, max) = (1e6 * rz, 1e6 * Self::MAX_COPPER_ROUGHNESS_M);
            return Err(format!("the roughness of the copper is {um:.1} µm, and has to be 0 to {max:.0} µm"));
        }
        let names = |layers: Vec<usize>| layers.iter().map(|i| format!("L{i}")).collect::<Vec<_>>().join(", ");
        for (which, layer) in [("entry", self.entry_layer), ("exit", self.exit_layer)] {
            if self.signal_idx(layer).is_none() {
                return Err(format!(
                    "the {which} layer L{layer} isn't a signal layer: those are {}",
                    names(self.stackup.signal_layer_indices())
                ));
            }
        }
        let (entry, exit) = (self.entry_layer, self.exit_layer);
        if exit <= entry {
            return Err("the exit layer must be below the entry layer".to_owned());
        }
        for end in [FeedEnd::Entry, FeedEnd::Exit] {
            if self.feed(end).is_none() {
                return Err(no_feed_message(end));
            }
        }
        let Some((drill_top, drill_bottom)) = self.drill_indices() else {
            return Err(format!(
                "the drill has to start and stop on copper layers: those are {}",
                names(self.copper_indices())
            ));
        };
        if drill_top > entry || drill_bottom < exit {
            return Err("the drill must reach both the entry and exit layers".to_owned());
        }
        for (side, backdrill, feed, end) in [
            ("top", self.backdrill_top, entry, drill_top),
            ("bottom", self.backdrill_bottom, exit, drill_bottom),
        ] {
            let Some(bd) = backdrill else {
                continue;
            };
            if !(bd.residual_stub_m.is_finite() && bd.residual_stub_m >= 0.0) {
                return Err(format!("the {side} backdrill's residual stub must be zero or more"));
            }
            if !(bd.diameter_m.is_finite() && bd.diameter_m > self.drill_diameter_m) {
                return Err(format!("the {side} backdrill must be wider than the via's drill"));
            }
            let stub = self.layer_z_spans().map_or(0.0, |z| match side {
                "top" => z[end].1 - z[feed].1,
                _ => z[feed].0 - z[end].0,
            });
            if bd.residual_stub_m >= stub {
                return Err(format!(
                    "the {side} backdrill has no stub to remove: the drill stub there is {:.3} mm",
                    stub * 1e3
                ));
            }
        }
        // Before anything is solved with them
        for (name, end) in [("trace_gap_m", FeedEnd::Entry), ("exit_trace_gap_m", FeedEnd::Exit)] {
            if let Some(gap) = self.trace_gap_at(end)
                && !(gap.is_finite() && gap > 0.0)
            {
                return Err(format!("{name} must be finite and positive (got {gap})"));
            }
        }
        if !self.pour_layer_indices().is_empty() {
            let pour = self.pour;
            for end in [FeedEnd::Entry, FeedEnd::Exit] {
                let gap = pour.trace_gap_at(end);
                if !gap.is_finite() || gap <= 0.0 {
                    return Err(format!("pour trace gap must be finite and positive (got {gap})"));
                }
                let (lo, hi) = self.trace_span_y_at(end)?;
                if lo - gap <= 0.0 || hi + gap >= self.board_width_m {
                    return Err(
                        "the pour's clearance round the traces reaches the board edge".to_owned(),
                    );
                }
            }
            if let Some(fence) = pour.fence {
                let d = fence.via.diameter_m;
                if !d.is_finite() || d <= 0.0 {
                    return Err(format!("the fence via diameter must be positive (got {d})"));
                }
                let (a, b) = self
                    .span_indices(fence.via.span)
                    .filter(|(a, b)| a < b)
                    .ok_or("the fence must be drilled from a copper layer to a lower one")?;
                let poured = self.pour_layer_indices();
                let joins_pour = (a..=b).any(|i| poured.contains(&i));
                let grounds = (a..=b).filter(|&i| self.stackup.layers[i].is_ground()).count();
                if !(joins_pour && grounds >= 2) {
                    return Err(
                        "the fence must run from a poured layer to other ground (a plane or pour)"
                            .to_owned(),
                    );
                }
                // The pitch, the offset and the rows themselves.
                self.fence_layout()?;
            }
        }

        let positive_checks = [
            ("drill_diameter_m", self.drill_diameter_m),
            ("pad_diameter_m", self.pad_diameter_m),
            ("antipad_diameter_m", self.antipad_diameter_m),
            ("port_ohms", self.port_ohms),
            ("entry_length_m", self.entry_length_m),
            ("exit_length_m", self.exit_length_m),
            ("port_margin_m", self.port_margin_m),
            ("board_width_m", self.board_width_m),
            ("air_padding_m", self.air_padding_m),
            ("resolution_m", self.resolution_m),
            ("min_z_step_m", self.min_z_step_m),
            ("f_max_hz", self.f_max_hz),
            ("duration_s", self.duration_s),
        ];
        for (name, v) in positive_checks {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be finite and positive (got {v})"));
            }
        }
        if self.antipad_diameter_m <= self.drill_diameter_m {
            return Err("antipad_diameter_m must be larger than drill_diameter_m".to_owned());
        }
        for (&i, own) in &self.layers {
            if !self.stackup.layers.get(i).is_some_and(|layer| layer.is_copper()) {
                return Err(format!(
                    "L{i} can't have an antipad or a pad of its own: the copper layers are {}",
                    names(self.copper_indices())
                ));
            }
            if let Some(d) = own.antipad_diameter_m
                && !(d.is_finite() && d > self.drill_diameter_m)
            {
                return Err(format!("the antipad on L{i} must be larger than drill_diameter_m (got {d})"));
            }
            if let Some(d) = own.pad_diameter_m
                && !(d.is_finite() && d >= self.drill_diameter_m)
            {
                return Err(format!("the pad on L{i} must be at least drill_diameter_m (got {d})"));
            }
        }
        if let Some(i) = self.drilled_pour().find(|&i| {
            self.needs_pad(i) && self.antipad_diameter_at(i) <= self.pad_diameter_at(i)
        }) {
            return Err(format!("the pad on L{i} touches the pour: its antipad must be larger than the pad"));
        }
        if self.pad_diameter_m < self.drill_diameter_m {
            return Err("pad_diameter_m must be at least drill_diameter_m".to_owned());
        }
        let w = self
            .trace_width_at(FeedEnd::Entry)?
            .max(self.trace_width_at(FeedEnd::Exit)?);
        match self.topology {
            ViaTopology::SingleEnded => {
                if w >= self.board_width_m {
                    return Err("trace width must be narrower than board_width_m".to_owned());
                }
            }
            ViaTopology::Differential { via_pitch_m, .. } => {
                if !via_pitch_m.is_finite() || via_pitch_m <= 0.0 {
                    return Err(format!(
                        "via_pitch_m must be finite and positive (got {via_pitch_m})"
                    ));
                }
                if via_pitch_m <= self.drill_diameter_m {
                    return Err(
                        "differential via barrels overlap (via_pitch_m must exceed drill_diameter_m)"
                            .to_owned(),
                    );
                }
                if via_pitch_m <= self.pad_diameter_range_m().1 {
                    return Err(
                        "differential via pads overlap (via_pitch_m must exceed pad_diameter_m)"
                            .to_owned(),
                    );
                }
                let gap = FeedEnd::ALL.into_iter().filter_map(|end| self.trace_gap_at(end)).fold(0.0, f64::max);
                if 2.0 * w + gap >= self.board_width_m {
                    return Err(
                        "differential microstrip pair extends past board_width_m".to_owned(),
                    );
                }
                for (end, length) in [
                    (FeedEnd::Entry, self.entry_length_m),
                    (FeedEnd::Exit, self.exit_length_m),
                ] {
                    let reach = self.dogbone_dx_at(end)?
                        + self.pad_radius_beside(end).max(0.5 * self.trace_width_at(end)?);
                    if reach >= length {
                        return Err("dogbone fanout overlaps port 1 or port 2".to_owned());
                    }
                }
            }
        }

        let half_p = 0.5 * self.via_pitch_m().unwrap_or(0.0);
        let single_feature_r = self
            .max_antipad_radius_m()
            .max(self.max_pad_radius_m())
            .max(self.pour_pad_reach_m())
            .max(self.return_vias.outer_radius_m());
        if half_p + single_feature_r >= 0.5 * self.board_width_m {
            return Err("the via or its return vias run past the board_width_m edge".to_owned());
        }
        if single_feature_r >= self.entry_length_m || single_feature_r >= self.exit_length_m {
            return Err("the via or its return vias overlap port 1 or port 2".to_owned());
        }

        self.validate_return_vias()
    }

    /// Checks the return via ring: its sizes and span, that every via is clear of the signal
    /// copper and clearances (see [`Self::ground_via_conflict`]) and that none overlap.
    fn validate_return_vias(&self) -> Result<(), String> {
        let ring = &self.return_vias;
        if !(ring.distance_m.is_finite() && ring.distance_m > 0.0)
            || !(ring.via.diameter_m.is_finite() && ring.via.diameter_m > 0.0)
        {
            return Err("the distance and the diameter of the return vias must be positive".to_owned());
        }
        let (a, b) = self.return_via_span_indices().filter(|(a, b)| a < b).ok_or_else(|| {
            let copper: Vec<_> = self.copper_indices().iter().map(|i| format!("L{i}")).collect();
            format!("return vias must span from a copper layer to a lower one: those are {}", copper.join(", "))
        })?;
        let grounds = (a..=b).filter(|&i| self.stackup.layers[i].is_ground()).count();
        if grounds < 2 {
            return Err(
                "return vias must connect at least two ground layers: add a plane, or pour ground \
                 on a signal layer"
                    .to_owned(),
            );
        }
        let positions = self.try_return_via_positions_rel()?;
        let problems = self.return_via_problems();
        let (vx, yc) = self.via_centre();
        if let Some((&(dx, dy), why)) =
            positions.iter().zip(&problems).find_map(|(p, why)| Some((p, why.as_ref()?)))
        {
            let (bx, by) = self.barrel_centres()[usize::from(self.is_differential() && dy < 0.0)];
            let deg = (yc + dy - by).atan2(vx + dx - bx).to_degrees().rem_euclid(360.0);
            return Err(format!("the return via at {deg:.0}° {why}"));
        }
        Ok(())
    }

    /// Validates this configuration and builds the physical [`ContinuousScene`] in metres.
    ///
    /// Feature labels are stable so downstream stages (`Mesher` → `DiscreteScene` → `Simulation`)
    /// can resolve ports and optional core probes without extra wrapper structs:
    /// - `"port1"`, `"port2"`
    /// - `"pad_top"`, `"pad_bottom"`
    /// - `"coax_v{plane}_{path}_{leg}"`, `"coax_i1"`, `"coax_i2"` (when return vias run through
    ///   the core; see [`Self::core_voltage_paths`])
    /// - `"return_via_{k}"`
    /// - `"fence_via_{k}"` (where [`Self::fence_layout`] puts them, or snapped onto the grid the
    ///   rest of the board meshes to; see [`FenceMeshing`])
    pub fn build(&self) -> Result<ContinuousScene, String> {
        gpu_common::profile_scope!("ViaConfig::build");
        self.solve_known_feeds()?.with(|| self.build_with_solved_widths())
    }

    /// The solved traces to build and mesh this with. A target impedance is met with the 2D solver's width, not the
    /// formula's.
    fn solve_known_feeds(&self) -> Result<KnownFeeds, String> {
        if FeedEnd::ALL.iter().any(|&end| self.has_auto_width(end)) {
            self.validate()?;
        }
        KnownFeeds::solve_auto(self)
    }

    fn build_with_solved_widths(&self) -> Result<ContinuousScene, String> {
        let mut scene = self.build_without_fence()?;
        let Some(fence) = self.fence() else {
            return Ok(scene);
        };
        let boxes: Vec<((f64, f64), (f64, f64))> = match fence.meshing {
            FenceMeshing::Exact => {
                let s = fence.via.half_width_m();
                self.fence_positions()
                    .into_iter()
                    .map(|(x, y)| ((x - s, y - s), (x + s, y + s)))
                    .collect()
            }
            FenceMeshing::Snapped => self.snapped_fence(&self.mesher_for(&scene)?.grid(&scene)?),
        };
        self.add_fence(&mut scene, &fence, boxes)?;
        Ok(scene)
    }

    /// Adds the fence vias, one per `(min, max)` footprint, as `fence_via_{k}`.
    fn add_fence(
        &self,
        scene: &mut ContinuousScene,
        fence: &StitchingFence,
        boxes: Vec<((f64, f64), (f64, f64))>,
    ) -> Result<(), String> {
        let spans = self
            .layer_z_spans()
            .ok_or_else(|| "invalid stackup for via_3d".to_owned())?;
        let (a, b) = self
            .span_indices(fence.via.span)
            .ok_or("the fence is drilled between copper layers the stackup doesn't have")?;
        let (z_lo, z_hi) = (spans[b].0, spans[a].1);
        for (k, ((x0, y0), (x1, y1))) in boxes.into_iter().enumerate() {
            let shape = match fence.via.shape {
                ViaShape::Square => Shape::cuboid([x0, y0, z_lo], [x1, y1, z_hi]),
                ViaShape::Round => Shape::cylinder(
                    Axis3D::Z,
                    [0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z_lo + z_hi)],
                    0.5 * (x1 - x0).min(y1 - y0),
                    z_hi - z_lo,
                ),
            };
            let id = scene.add(Material::pec(), shape);
            scene.label(id, format!("fence_via_{k}"));
            scene.set_meta(
                id,
                ec_fdtd_3d::ShapeMeta {
                    net: Some("GND".to_owned()),
                    layer: Some("Vias".to_owned()),
                    layer_index: None,
                    role: ec_fdtd_3d::ShapeRole::Via,
                    depth_priority: None,
                    color: None,
                },
            );
        }
        Ok(())
    }

    /// The board as [`Self::build`] makes it, without validating it first and with the fence
    /// where [`Self::fence_layout`] puts it, for drawing a design that may not be finished: a
    /// return via on a trace still has its place. Fails only when the board has no shape at all
    /// (no feed layer, a drill outside the stackup). Doesn't solve the feed widths.
    pub fn preview_scene(&self) -> Result<ContinuousScene, String> {
        let mut scene = self.board_scene()?;
        if let Some(fence) = self.fence() {
            let s = fence.via.half_width_m();
            let boxes = self
                .fence_positions()
                .into_iter()
                .map(|(x, y)| ((x - s, y - s), (x + s, y + s)))
                .collect();
            self.add_fence(&mut scene, &fence, boxes)?;
        }
        Ok(scene)
    }

    /// Everything [`Self::build`] makes but the stitching fence, whose vias snap to this
    /// scene's grid.
    fn build_without_fence(&self) -> Result<ContinuousScene, String> {
        self.validate()?;
        self.board_scene()
    }

    /// [`Self::build_without_fence`] without the validation.
    fn board_scene(&self) -> Result<ContinuousScene, String> {
        let spans = self
            .layer_z_spans()
            .ok_or_else(|| "invalid stackup for via_3d".to_owned())?;
        let feed_in = self
            .feed(FeedEnd::Entry)
            .ok_or_else(|| no_feed_message(FeedEnd::Entry))?;
        let feed_out = self
            .feed(FeedEnd::Exit)
            .ok_or_else(|| no_feed_message(FeedEnd::Exit))?;
        let (bx, by) = (self.board_length_m(), self.board_width_m);
        let (vx, yc) = self.via_centre();
        let w_in = self.trace_width_at(FeedEnd::Entry)?;
        let w_out = self.trace_width_at(FeedEnd::Exit)?;
        let barrels = self.barrel_centres();
        let ys_in = self.trace_centres_y_at(FeedEnd::Entry)?;
        let ys_out = self.trace_centres_y_at(FeedEnd::Exit)?;
        let dogbone_in = self.dogbone_dx_at(FeedEnd::Entry)?;
        let dogbone_out = self.dogbone_dx_at(FeedEnd::Exit)?;
        let copper = self.copper_indices();
        let (drill_top, drill_bottom) = self
            .drill_indices()
            .ok_or_else(|| "the drill names a copper layer the stackup doesn't have".to_owned())?;
        let (barrel_lo, barrel_hi) = self
            .barrel_z_range()
            .ok_or_else(|| "invalid drill span".to_owned())?;
        // Copper over a rectangle of the layer at `idx`: a slab, or a sheet without thickness.
        let copper_rect = |idx: usize, x: (f64, f64), y: (f64, f64)| match spans[idx] {
            (z0, z1) if z1 > z0 => Shape::cuboid([x.0, y.0, z0], [x.1, y.1, z1]),
            (z, _) => Shape::sheet_xy(z, x, y),
        };
        // Copper over a circular disc on the layer at `idx`: a cylinder, or a 0-thickness Sheet2d.
        let copper_disc = |idx: usize, cx: f64, cy: f64, radius: f64| match spans[idx] {
            (z0, z1) if z1 > z0 => {
                Shape::cylinder(Axis3D::Z, [cx, cy, 0.5 * (z0 + z1)], radius, z1 - z0)
            }
            (z, _) => Shape::Sheet2d {
                normal: Axis3D::Z,
                coord: z,
                profile: Profile2d::Capsule {
                    a: [cx, cy],
                    b: [cx, cy],
                    radius,
                },
            },
        };
        // `z` range of a cut through the copper of the layer at `idx`: a slab's own, so it adds no
        // grid lines, or for a sheet as far either side as no other copper layer is reached.
        let cut_z = |idx: usize| match spans[idx] {
            (z0, z1) if z1 > z0 => (z0, z1),
            (z, _) => {
                let half = 0.5 * self.sheet_carve_height(idx, self.z_step_m());
                (z - half, z + half)
            }
        };
        let mut diel_stripe = 0usize;
        let dielectrics: Vec<Option<Material>> = (self.stackup.layers.iter())
            .map(|layer| match layer.kind {
                StackupLayerKind::Dielectric { epsilon_r, kind, .. } => {
                    let stripe = diel_stripe;
                    diel_stripe += usize::from(kind == DielectricKind::Dielectric);
                    Some(substrate_material(layer, epsilon_r, kind, stripe))
                }
                StackupLayerKind::Copper { .. } => None,
            })
            .collect();
        // What flows into the holes and gaps of solid copper: a dielectric, or nothing.
        let fill = |idx: usize| self.stackup.copper_fill_index(idx).filter(|_| spans[idx].1 > spans[idx].0);
        let cut_copper = |scene: &mut ContinuousScene, idx: usize, shape: Shape| {
            match fill(idx).and_then(|i| dielectrics[i].clone()) {
                Some(filler) => scene.replace(Material::pec(), filler, shape),
                None => scene.remove_from(Material::pec(), shape),
            }
        };
        let suffix = |idx: usize| match (barrels.len(), idx) {
            (1, _) => "",
            (_, 0) => "_p",
            _ => "_n",
        };
        let mut scene = ContinuousScene::new();

        // 1. Dielectric and optional surface soldermask layers across the full stackup, each
        // filling in round the traces of a signal layer beside it.
        for (idx, material) in dielectrics.iter().enumerate() {
            let Some(material) = material else { continue };
            let (mut z0, mut z1) = spans[idx];
            for &copper_idx in copper.iter().filter(|&&i| self.stackup.layers[i].is_signal()) {
                if fill(copper_idx) == Some(idx) {
                    z0 = z0.min(spans[copper_idx].0);
                    z1 = z1.max(spans[copper_idx].1);
                }
            }
            if z1 > z0 {
                let id = scene.add(material.clone(), Shape::cuboid([0.0, 0.0, z0], [bx, by, z1]));
                scene.label(id, format!("diel_L{idx}"));
                scene.set_meta(
                    id,
                    ec_fdtd_3d::ShapeMeta {
                        net: None,
                        layer: Some(format!("L{idx}")),
                        layer_index: None,
                        role: ec_fdtd_3d::ShapeRole::Dielectric,
                        depth_priority: None,
                        color: None,
                    },
                );
            }
        }

        // What joins the round openings of a pair to a slot
        let slot_between = |layer: usize, (z0, z1): (f64, f64)| match barrels.as_slice() {
            &[(ax, ay), (_, by)] if self.has_slot_at(layer) => {
                let r = self.antipad_radius_at(layer);
                Some(Shape::cuboid([ax - r, ay.min(by), z0], [ax + r, ay.max(by), z1]))
            }
            _ => None,
        };

        // 2. Every ground plane, with antipads where the drill passes through it.
        let cu_ord = |stackup_idx: usize| -> Option<u16> {
            copper.iter().position(|&c| c == stackup_idx).map(|i| i as u16)
        };
        for plane_idx in (0..self.stackup.layers.len()).filter(|&i| self.stackup.layers[i].is_plane())
        {
            let name = format!("ground_L{plane_idx}");
            let id = scene.add(Material::pec(), copper_rect(plane_idx, (0.0, bx), (0.0, by)));
            scene.label(id, name.clone());
            scene.set_meta(
                id,
                ec_fdtd_3d::ShapeMeta {
                    net: Some("GND".to_owned()),
                    layer: Some(format!("L{plane_idx}")),
                    layer_index: cu_ord(plane_idx),
                    role: ec_fdtd_3d::ShapeRole::Pour,
                    depth_priority: None,
                    color: None,
                },
            );
            if !(drill_top..=drill_bottom).contains(&plane_idx) {
                continue;
            }
            let (z0, z1) = cut_z(plane_idx);
            let r_ap = self.antipad_radius_at(plane_idx);
            for (idx, &(cx, cy)) in barrels.iter().enumerate() {
                let centre = [cx, cy, 0.5 * (z0 + z1)];
                let hole = Shape::cylinder(Axis3D::Z, centre, r_ap, z1 - z0);
                let id = cut_copper(&mut scene, plane_idx, hole);
                scene.label(id, format!("antipad_{name}{}", suffix(idx)));
            }
            if let Some(slot) = slot_between(plane_idx, (z0, z1)) {
                let id = cut_copper(&mut scene, plane_idx, slot);
                scene.label(id, format!("antipad_{name}_slot"));
            }
        }

        // 3. Ground pour on the signal layers, cleared along the traces and round the pads.
        let x_elbow_in = vx - dogbone_in;
        let x_elbow_out = vx + dogbone_out;
        {
            let pour = self.pour;
            for layer_idx in self.pour_layer_indices() {
                let id = scene.add(Material::pec(), copper_rect(layer_idx, (0.0, bx), (0.0, by)));
                scene.label(id, format!("pour_L{layer_idx}"));
                scene.set_meta(
                    id,
                    ec_fdtd_3d::ShapeMeta {
                        net: Some("GND".to_owned()),
                        layer: Some(format!("L{layer_idx}")),
                        layer_index: cu_ord(layer_idx),
                        role: ec_fdtd_3d::ShapeRole::Pour,
                        depth_priority: None,
                        color: None,
                    },
                );
                let (z0, z1) = cut_z(layer_idx);
                let (z, h) = (0.5 * (z0 + z1), z1 - z0);

                // A channel along the trace(s) from the board edge to the elbow, and along each
                // dogbone to its pad.
                let feeds = [
                    (feed_in.layer_idx, FeedEnd::Entry, 0.0, x_elbow_in, &ys_in, w_in, dogbone_in),
                    (feed_out.layer_idx, FeedEnd::Exit, x_elbow_out, bx, &ys_out, w_out, dogbone_out),
                ];
                for (feed_layer, end, x0, x1, ys, w, dogbone) in feeds {
                    if feed_layer != layer_idx {
                        continue;
                    }
                    let g = pour.trace_gap_at(end);
                    let (lo, hi) = self.trace_span_y_at(end)?;
                    let channel = Shape::cuboid([x0, lo - g, z0], [x1, hi + g, z1]);
                    let id = cut_copper(&mut scene, layer_idx, channel);
                    let which = if end == FeedEnd::Entry { "entry" } else { "exit" };
                    scene.label(id, format!("pour_clear_L{layer_idx}_{which}"));
                    if dogbone <= 0.0 {
                        continue;
                    }
                    let x_elbow = if end == FeedEnd::Entry { x1 } else { x0 };
                    for (idx, &(cx, cy)) in barrels.iter().enumerate() {
                        let ty = ys[idx];
                        let seg_len = dogbone.hypot(cy - ty);
                        let half = 0.5 * w + g;
                        let elbow = cut_copper(
                            &mut scene,
                            layer_idx,
                            Shape::cylinder(Axis3D::Z, [x_elbow, ty, z], half, h),
                        );
                        scene.label(elbow, format!("pour_clear_L{layer_idx}_{which}_elbow{}", suffix(idx)));
                        let dog = cut_copper(
                            &mut scene,
                            layer_idx,
                            Shape::cuboid(
                                [-0.5 * seg_len, -half, -0.5 * h],
                                [0.5 * seg_len, half, 0.5 * h],
                            )
                            .transformed(
                                [0.5 * (x_elbow + cx), 0.5 * (ty + cy), z],
                                Quaternion::from_angle_z(Rad((cy - ty).atan2(cx - x_elbow))),
                            ),
                        );
                        scene.label(dog, format!("pour_clear_L{layer_idx}_{which}_dogbone{}", suffix(idx)));
                    }
                }

                // Round the pads, on any poured layer the drill passes.
                if (drill_top..=drill_bottom).contains(&layer_idx) {
                    for (idx, &(cx, cy)) in barrels.iter().enumerate() {
                        let id = cut_copper(
                            &mut scene,
                            layer_idx,
                            Shape::cylinder(
                                Axis3D::Z,
                                [cx, cy, z],
                                self.antipad_radius_at(layer_idx),
                                h,
                            ),
                        );
                        scene.label(id, format!("pour_clear_L{layer_idx}_pad{}", suffix(idx)));
                    }
                    if let Some(slot) = slot_between(layer_idx, (z0, z1)) {
                        let id = cut_copper(&mut scene, layer_idx, slot);
                        scene.label(id, format!("pour_clear_L{layer_idx}_slot"));
                    }
                }
            }
        }

        // 4. Backdrilled holes: back to air from the board face to the end of the barrel.
        let board_top = spans.iter().map(|s| s.1).fold(f64::NEG_INFINITY, f64::max);
        let board_bottom = spans.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
        for (backdrill, z0, z1, side) in [
            (self.backdrill_top, barrel_hi, board_top, "top"),
            (self.backdrill_bottom, board_bottom, barrel_lo, "bottom"),
        ] {
            let Some(bd) = backdrill else {
                continue;
            };
            if z1 <= z0 {
                continue;
            }
            let r = bd.radius_m();
            for (idx, &(cx, cy)) in barrels.iter().enumerate() {
                let id = scene.remove(Shape::cylinder(
                    Axis3D::Z,
                    [cx, cy, 0.5 * (z0 + z1)],
                    r,
                    z1 - z0,
                ));
                scene.label(id, format!("backdrill_{side}{}", suffix(idx)));
            }
        }

        // 5. Entry and exit traces, pads, 45° dogbone fanouts where a pair's traces miss its pads,
        // and barrels.
        for (idx, &(cx, cy)) in barrels.iter().enumerate() {
            let suffix = suffix(idx);
            let (ty_in, ty_out) = (ys_in[idx], ys_out[idx]);

            let sig_net = if barrels.len() == 2 {
                if idx == 0 { "SIG+" } else { "SIG-" }
            } else {
                "SIG"
            };
            let top = scene.add(
                Material::pec(),
                copper_rect(
                    feed_in.layer_idx,
                    (self.port1_x_m(), x_elbow_in),
                    (ty_in - 0.5 * w_in, ty_in + 0.5 * w_in),
                ),
            );
            scene.label(top, format!("trace_top{suffix}"));
            scene.set_meta(
                top,
                ec_fdtd_3d::ShapeMeta {
                    net: Some(sig_net.to_owned()),
                    layer: Some(format!("L{}", feed_in.layer_idx)),
                    layer_index: cu_ord(feed_in.layer_idx),
                    role: ec_fdtd_3d::ShapeRole::Trace,
                    depth_priority: None,
                    color: None,
                },
            );

            let bottom = scene.add(
                Material::pec(),
                copper_rect(
                    feed_out.layer_idx,
                    (x_elbow_out, self.port2_x_m()),
                    (ty_out - 0.5 * w_out, ty_out + 0.5 * w_out),
                ),
            );
            scene.label(bottom, format!("trace_bottom{suffix}"));
            scene.set_meta(
                bottom,
                ec_fdtd_3d::ShapeMeta {
                    net: Some(sig_net.to_owned()),
                    layer: Some(format!("L{}", feed_out.layer_idx)),
                    layer_index: cu_ord(feed_out.layer_idx),
                    role: ec_fdtd_3d::ShapeRole::Trace,
                    depth_priority: None,
                    color: None,
                },
            );

            // 6. Pads along the barrel: on the layers of the traces, where the barrel ends, and unused
            // ones in between if kept.
            for &layer_idx in copper
                .iter()
                .filter(|&&i| (drill_top..=drill_bottom).contains(&i))
            {
                if !self.has_pad(layer_idx) {
                    continue;
                }
                let name = if layer_idx == feed_in.layer_idx {
                    "pad_top".to_owned()
                } else if layer_idx == feed_out.layer_idx {
                    "pad_bottom".to_owned()
                } else if self.needs_pad(layer_idx) {
                    format!("pad_L{layer_idx}")
                } else {
                    format!("nfp_L{layer_idx}")
                };
                let id = scene.add(
                    Material::pec(),
                    copper_disc(layer_idx, cx, cy, self.pad_radius_at(layer_idx)),
                );
                scene.label(id, format!("{name}{suffix}"));
                scene.set_meta(
                    id,
                    ec_fdtd_3d::ShapeMeta {
                        net: Some(sig_net.to_owned()),
                        layer: Some(format!("L{layer_idx}")),
                        layer_index: cu_ord(layer_idx),
                        role: ec_fdtd_3d::ShapeRole::Pad,
                        depth_priority: None,
                        color: None,
                    },
                );
            }

            // The dogbones after the pads, which would otherwise paint over a short one.
            for (dogbone, x_elbow, ty, w, name, feed_layer) in [
                (dogbone_in, x_elbow_in, ty_in, w_in, "top", feed_in.layer_idx),
                (dogbone_out, x_elbow_out, ty_out, w_out, "bottom", feed_out.layer_idx),
            ] {
                if dogbone <= 0.0 {
                    continue;
                }
                let (z0, z1) = spans[feed_layer];
                let dog_shape = if z1 > z0 {
                    // For thick copper, add a cylindrical elbow disc to round the join between the
                    // trace and the rotated cuboid dogbone.
                    let elbow_shape = copper_disc(feed_layer, x_elbow, ty, 0.5 * w);
                    let elbow = scene.add(Material::pec(), elbow_shape);
                    scene.label(elbow, format!("elbow_{name}{suffix}"));
                    scene.set_meta(
                        elbow,
                        ec_fdtd_3d::ShapeMeta {
                            net: Some(sig_net.to_owned()),
                            layer: Some(format!("L{feed_layer}")),
                            layer_index: cu_ord(feed_layer),
                            role: ec_fdtd_3d::ShapeRole::Trace,
                            depth_priority: None,
                            color: None,
                        },
                    );
                    let (z, t) = (0.5 * (z0 + z1), z1 - z0);
                    let seg_len = dogbone.hypot(cy - ty);
                    let angle = (cy - ty).atan2(cx - x_elbow);
                    Shape::cuboid(
                        [-0.5 * seg_len, -0.5 * w, -0.5 * t],
                        [0.5 * seg_len, 0.5 * w, 0.5 * t],
                    )
                    .transformed(
                        [0.5 * (x_elbow + cx), 0.5 * (ty + cy), z],
                        Quaternion::from_angle_z(Rad(angle)),
                    )
                } else {
                    // For zero-thickness copper, `Profile2d::Capsule` already includes the rounded
                    // cap at `[x_elbow, ty]`, so no separate elbow disc is needed.
                    Shape::Sheet2d {
                        normal: Axis3D::Z,
                        coord: z0,
                        profile: Profile2d::Capsule {
                            a: [x_elbow, ty],
                            b: [cx, cy],
                            radius: 0.5 * w,
                        },
                    }
                };
                let dog = scene.add(Material::pec(), dog_shape);
                scene.label(dog, format!("dogbone_{name}{suffix}"));
                scene.set_meta(
                    dog,
                    ec_fdtd_3d::ShapeMeta {
                        net: Some(sig_net.to_owned()),
                        layer: Some(format!("L{feed_layer}")),
                        layer_index: cu_ord(feed_layer),
                        role: ec_fdtd_3d::ShapeRole::Trace,
                        depth_priority: None,
                        color: None,
                    },
                );
            }

            let id = scene.add(
                Material::pec(),
                Shape::cylinder(
                    Axis3D::Z,
                    [cx, cy, 0.5 * (barrel_lo + barrel_hi)],
                    self.barrel_radius_m(),
                    barrel_hi - barrel_lo,
                ),
            );
            scene.label(id, format!("barrel{suffix}"));
            scene.set_meta(
                id,
                ec_fdtd_3d::ShapeMeta {
                    net: Some(sig_net.to_owned()),
                    layer: Some("Vias".to_owned()),
                    layer_index: None,
                    role: ec_fdtd_3d::ShapeRole::Via,
                    depth_priority: None,
                    color: None,
                },
            );
        }

        // Return vias, through the full thickness of their top and bottom copper layers.
        if let Some((a, b)) = self.return_via_span_indices() {
            let ring = &self.return_vias;
            let (z_lo, z_hi) = (spans[b].0, spans[a].1);
            let (zc, h) = (0.5 * (z_lo + z_hi), z_hi - z_lo);
            for (k, (rx, ry)) in self.return_via_positions().into_iter().enumerate() {
                let shape = match ring.via.shape {
                    ViaShape::Round => Shape::cylinder(Axis3D::Z, [rx, ry, zc], ring.via.radius_m(), h),
                    ViaShape::Square => {
                        let s = ring.via.half_width_m();
                        Shape::cuboid([rx - s, ry - s, z_lo], [rx + s, ry + s, z_hi])
                    }
                };
                let id = scene.add(Material::pec(), shape);
                scene.label(id, format!("return_via_{k}"));
                scene.set_meta(
                    id,
                    ec_fdtd_3d::ShapeMeta {
                        net: Some("GND".to_owned()),
                        layer: Some("Vias".to_owned()),
                        layer_index: None,
                        role: ec_fdtd_3d::ShapeRole::Via,
                        depth_priority: None,
                        color: None,
                    },
                );
            }
        }

        // Lumped ports
        match self.topology {
            ViaTopology::SingleEnded => {
                let port1 = scene.add_port(
                    port_box(self.port1_x_m(), yc, w_in, &feed_in),
                    Axis3D::Z,
                    self.port_ohms,
                );
                scene.label(port1, "port1");
                let port2 = scene.add_passive_port(
                    port_box(self.port2_x_m(), yc, w_out, &feed_out),
                    Axis3D::Z,
                    self.port_ohms,
                );
                scene.label(port2, "port2");

                // Two-plane coaxial probes, when return vias run through the core and there is
                // room for the current loop inside them: a voltage path to each return via (see
                // `core_voltage_paths`) and a current loop round the barrel.
                let paths = self.core_voltage_paths();
                if let (false, Some(s)) = (paths.is_empty(), self.current_loop_half_side_m()) {
                    let planes = self.coax_planes_z();
                    for (k, &z) in planes.iter().enumerate() {
                        for (j, path) in paths.iter().enumerate() {
                            for (m, leg) in path.iter().enumerate() {
                                let (a, b) = (leg.from, leg.to);
                                let lo = [vx + a.0.min(b.0), yc + a.1.min(b.1), z];
                                let hi = [vx + a.0.max(b.0), yc + a.1.max(b.1), z];
                                let id = scene
                                    .add_probe(Aabb::cuboid(lo, hi), Measure::Voltage(leg.axis));
                                scene.label(id, format!("coax_v{}_{j}_{m}", k + 1));
                            }
                        }
                        let id = scene.add_probe(
                            Aabb::cuboid([vx - s, yc - s, z], [vx + s, yc + s, z]),
                            Measure::Current(Axis3D::Z),
                        );
                        scene.label(id, format!("coax_i{}", k + 1));
                    }
                }
            }
            ViaTopology::Differential { via_pitch_m, .. } => {
                // Each leg uses port_ohms / 2 so the differential port impedance is port_ohms.
                let leg_ohms = 0.5 * self.port_ohms;
                for (k, suffix) in ["_p", "_n"].into_iter().enumerate() {
                    let p1 = scene.add_port(
                        port_box(self.port1_x_m(), ys_in[k], w_in, &feed_in),
                        Axis3D::Z,
                        leg_ohms,
                    );
                    scene.label(p1, format!("port1{suffix}"));
                    let p2 = scene.add_passive_port(
                        port_box(self.port2_x_m(), ys_out[k], w_out, &feed_out),
                        Axis3D::Z,
                        leg_ohms,
                    );
                    scene.label(p2, format!("port2{suffix}"));
                }

                // Two-plane differential core probes: direct V_diff along Y between the two
                // barrels and individual current loops I+, I- around each barrel. They need a
                // core between two planes to sit in.
                if let (Some(s), Some(_)) = (self.current_loop_half_side_m(), self.core_planes()) {
                    let half_p = 0.5 * via_pitch_m;
                    let planes = self.coax_planes_z();
                    for (k, &z) in planes.iter().enumerate() {
                        let vd = scene.add_probe(
                            Aabb::cuboid([vx, yc - half_p, z], [vx, yc + half_p, z]),
                            Measure::Voltage(Axis3D::Y),
                        );
                        scene.label(vd, format!("coax_vdiff_{}", k + 1));

                        let ip = scene.add_probe(
                            Aabb::cuboid(
                                [vx - s, yc + half_p - s, z],
                                [vx + s, yc + half_p + s, z],
                            ),
                            Measure::Current(Axis3D::Z),
                        );
                        scene.label(ip, format!("coax_ip_{}", k + 1));

                        let ineg = scene.add_probe(
                            Aabb::cuboid(
                                [vx - s, yc - half_p - s, z],
                                [vx + s, yc - half_p + s, z],
                            ),
                            Measure::Current(Axis3D::Z),
                        );
                        scene.label(ineg, format!("coax_in_{}", k + 1));
                    }
                }
            }
        }

        Ok(scene)
    }

    /// [`Self::mesher`] for `scene` as [`Self::build`] made it, with some shapes left out of the grid:
    ///
    /// - The signal barrels. As round copper they cut through cells, and lines of their own would change the cells
    ///   beside the traces, so the drill would seem to change the impedance of the traces.
    /// - The vias of a snapped stitching fence. They were snapped onto the grid, so they add no cells.
    pub fn mesher_for(&self, scene: &ContinuousScene) -> Result<Mesher, String> {
        let mut mesher = self.mesher()?;
        for barrel in ["barrel", "barrel_p", "barrel_n"] {
            if let Ok(id) = scene.find_shape(barrel) {
                mesher = mesher.unanchored(id);
            }
        }
        // Its sides touch the round openings, which have grid lines there
        for layer in self.antipad_layers() {
            for slot in [format!("antipad_ground_L{layer}_slot"), format!("pour_clear_L{layer}_slot")] {
                if let Ok(id) = scene.find_shape(&slot) {
                    mesher = mesher.unanchored(id);
                }
            }
        }
        let snapped = self.fence().is_some_and(|f| f.meshing == FenceMeshing::Snapped);
        if !snapped {
            return Ok(mesher);
        }
        for k in 0.. {
            let Ok(id) = scene.find_shape(&format!("fence_via_{k}")) else {
                break;
            };
            mesher = mesher.unanchored(id);
        }
        Ok(mesher)
    }

    /// Configures a graded [`Mesher`] matched to this via's geometry and frequency band. To mesh a scene, use
    /// [`Self::mesher_for`].
    pub fn mesher(&self) -> Result<Mesher, String> {
        self.validate()?;

        let r = self.resolution_m;
        let rz = self.z_step_m();
        let max_er = f64::from(self.stackup.max_epsilon_r());
        let n = max_er.sqrt();
        let at_resolution = C0_SI / (self.f_max_hz * n * r);
        let (vx, yc) = self.via_centre();
        let reach = self.prepreg_thickness_m();
        let feeds = [
            self.feed(FeedEnd::Entry)
                .ok_or_else(|| no_feed_message(FeedEnd::Entry))?,
            self.feed(FeedEnd::Exit)
                .ok_or_else(|| no_feed_message(FeedEnd::Exit))?,
        ];
        let w = self
            .trace_width_at(FeedEnd::Entry)?
            .max(self.trace_width_at(FeedEnd::Exit)?);
        let half_w = 0.5 * w;
        let half_p = 0.5 * self.via_pitch_m().unwrap_or(0.0);
        let dogbone_dx = self
            .dogbone_dx_at(FeedEnd::Entry)?
            .max(self.dogbone_dx_at(FeedEnd::Exit)?);
        let backdrill_r = [self.backdrill_top, self.backdrill_bottom]
            .iter()
            .flatten()
            .map(Backdrill::radius_m)
            .fold(0.0, f64::max);
        let wider = |gap_at: &dyn Fn(FeedEnd) -> f64| FeedEnd::ALL.map(gap_at).into_iter().fold(0.0, f64::max);
        let is_poured = !self.pour_layer_indices().is_empty();
        let pour_gap = if is_poured { wider(&|end| self.pour.trace_gap_at(end)) } else { 0.0 };
        // Fine cells out past the clearances and the return vias.
        let cage_r = self
            .max_antipad_radius_m()
            .max(self.max_pad_radius_m())
            .max(backdrill_r)
            .max(self.pour_pad_reach_m())
            .max(self.return_vias.outer_radius_m())
            + 0.2e-3;
        let cage_x = cage_r.max(dogbone_dx + half_w + pour_gap + 0.2e-3);
        let cage_y = half_p + cage_r;
        // Out to the pour's edge when there is one.
        let trace_half_span_y = match self.topology {
            ViaTopology::SingleEnded => half_w,
            ViaTopology::Differential { .. } => w + 0.5 * wider(&|end| self.trace_gap_at(end).unwrap_or(0.0)),
        } + pour_gap;
        let span = |axis: Axis3D, lo: f64, hi: f64| {
            let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
            a[axis as usize] = lo;
            b[axis as usize] = hi;
            Aabb::cuboid(a, b)
        };

        let mut mesher = Mesher::new(self.f_max_hz)
            .cells_per_wavelength(LINE_CELLS_PER_WAVELENGTH.min(at_resolution));
        // Fine z over each feed's trace-to-plane gap, and as far again either side.
        for feed in &feeds {
            let (lo, hi) = (feed.z_m.min(feed.ref_z_m), feed.z_m.max(feed.ref_z_m));
            let h = hi - lo;
            mesher = mesher.max_step(span(Axis3D::Z, lo - h, hi + h), Axis3D::Z, rz);
        }
        // And round the open end of each stub.
        if let (Some((lo, hi)), Some((exit, entry))) = (self.barrel_z_range(), self.feed_faces_z()) {
            for z in [lo, hi] {
                if [exit, entry].iter().all(|f| (f - z).abs() > 1e-9) {
                    mesher = mesher.max_step(span(Axis3D::Z, z - reach, z + reach), Axis3D::Z, rz);
                }
            }
        }
        mesher = mesher
            .max_step(
                span(
                    Axis3D::Y,
                    yc - trace_half_span_y - reach,
                    yc + trace_half_span_y + reach,
                ),
                Axis3D::Y,
                r,
            );
        // Split at the via's centre so a grid line runs through it on both axes.
        mesher = mesher
            .max_step(span(Axis3D::X, vx - cage_x, vx), Axis3D::X, r)
            .max_step(span(Axis3D::X, vx, vx + cage_x), Axis3D::X, r)
            .max_step(span(Axis3D::Y, yc - cage_y, yc), Axis3D::Y, r)
            .max_step(span(Axis3D::Y, yc, yc + cage_y), Axis3D::Y, r);
        for x in [self.port1_x_m(), self.port2_x_m()] {
            mesher = mesher.max_step(span(Axis3D::X, x - reach, x + reach), Axis3D::X, r);
        }
        mesher.snap_tolerance = 0.4 * r;
        // Both faces of the copper stay, however coarse the cells are.
        let thinnest = (self.copper_indices().into_iter())
            .map(|i| self.meshed_copper_thickness_m(i))
            .filter(|&t| t > 0.0)
            .fold(r, f64::min);
        mesher.snap_tolerance_z = Some(0.4 * thinnest);
        let pml_er_eff = 0.5 * (self.prepreg_er() + 1.0);
        Ok(mesher
            .pml(10)
            .thirds_rule(true)
            .pml_through_axis(Axis3D::X, true, true)
            .pml_through_axis(Axis3D::Y, true, true)
            .pml_axis(Axis3D::Z, 8)
            .padding_axis(Axis3D::Z, self.air_padding_m, self.air_padding_m)
            .pml_settings(PmlConfig {
                epsilon_r_eff: pml_er_eff,
                ..PmlConfig::default()
            }))
    }

    /// Convenience helper: `build()` followed by `mesher().mesh(&scene)`.
    pub fn mesh(&self) -> Result<(ContinuousScene, DiscreteScene, MeshReport), String> {
        gpu_common::profile_scope!("ViaConfig::mesh");
        // The mesher has to use the widths of the scene
        self.solve_known_feeds()?.with(|| {
            let scene = self.build_with_solved_widths()?;
            let (discrete, report) = self.mesher_for(&scene)?.mesh(&scene)?;
            Ok((scene, discrete, report))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The page's list of layers and scripts edit the stackup like this.
    #[test]
    fn a_via_stays_on_its_layers_when_the_stackup_changes() {
        let mut via = ViaConfig {
            drill: ViaSpan::Layers { top: 0, bottom: 6 },
            pour: CoplanarPour { fence: Some(StitchingFence::default()), ..CoplanarPour::default() },
            ..ViaConfig::stub_6layer_default()
        };
        via.return_vias.via.span = ViaSpan::Layers { top: 2, bottom: 6 };
        via.pour.fence.as_mut().unwrap().via.span = ViaSpan::Layers { top: 0, bottom: 8 };
        // The numbers of the entry, exit, drill, return vias and fence
        let numbers = |via: &ViaConfig| {
            let span = |span| via.span_indices(span).unwrap();
            let (drill, ring) = (span(via.drill), span(via.return_vias.via.span));
            let fence = span(via.pour.fence.unwrap().via.span);
            [via.entry_layer, via.exit_layer, drill.0, drill.1, ring.0, ring.1, fence.0, fence.1]
        };
        assert_eq!(numbers(&via), [0, 4, 0, 6, 2, 6, 0, 8]);

        // A solder mask on top moves all of them, a dielectric below the entry layer the lower ones
        let mut active = None;
        assert!(via.stackup.insert_top_soldermask(0.025e-3, 3.5, &mut active));
        via.follow_layers(LayerEdit::Inserted { at: 0, count: 1 });
        assert_eq!(numbers(&via), [1, 5, 1, 7, 3, 7, 1, 9]);
        let extra = StackupLayer::dielectric("Extra", "FR-4", 0.1e-3, 4.2, DielectricKind::Dielectric);
        via.stackup.insert_dielectric(2, extra, &mut active);
        via.follow_layers(LayerEdit::Inserted { at: 2, count: 1 });
        assert_eq!(numbers(&via), [1, 6, 1, 8, 4, 8, 1, 10]);

        // The plane at L4 goes one up, and the return vias still start on it
        assert_eq!(via.stackup.move_up(4), 3);
        via.follow_layers(LayerEdit::Swapped { upper: 3 });
        assert_eq!(numbers(&via), [1, 6, 1, 8, 3, 8, 1, 10]);

        assert!(via.stackup.remove_layer(0, &mut active));
        via.follow_layers(LayerEdit::Removed { at: 0 });
        assert_eq!(numbers(&via), [0, 5, 0, 7, 2, 7, 0, 9]);
        via.validate().unwrap();

        // Without the exit's own layer, the via goes to the next signal layer, and its drill with it
        via.stackup.remove_layer(6, &mut active);
        via.follow_layers(LayerEdit::Removed { at: 6 });
        assert!(via.stackup.remove_layer(5, &mut active));
        via.follow_layers(LayerEdit::Removed { at: 5 });
        let signals = via.stackup.signal_layer_indices();
        assert_eq!((via.entry_layer, via.exit_layer), (0, *signals.last().unwrap()));
        assert_eq!(via.drill, ViaSpan::Layers { top: 0, bottom: via.exit_layer });
        via.validate().unwrap();

        // A drill can't stop in a dielectric, and the error says where it can
        via.drill = ViaSpan::Layers { top: 1, bottom: via.exit_layer };
        let err = via.validate().unwrap_err();
        assert!(err.contains("those are L0, L2"), "{err}");
    }

    #[test]
    fn a_moved_trace_or_drill_end_leaves_a_via_that_can_be_made() {
        let mut via = ViaConfig::stub_6layer_default();
        let copper = via.copper_indices();
        let signals = via.stackup.signal_layer_indices();
        let (first, last) = (signals[0], *signals.last().unwrap());
        assert_eq!((via.entry_layer, via.exit_layer, last), (0, 4, 10));
        assert_eq!(via.feeds_possible_on(first), [FeedEnd::Entry]);
        assert_eq!(via.feeds_possible_on(4), FeedEnd::ALL);
        assert_eq!(via.feeds_possible_on(last), [FeedEnd::Exit]);
        assert_eq!(via.feeds_possible_on(2), [], "a plane");

        // The drill ends where it reaches both traces, and nowhere else
        assert_eq!(via.drill_end_layers(BoardSide::Top), [0]);
        via.set_drill_end(BoardSide::Bottom, 6);
        assert_eq!(via.drill, ViaSpan::Layers { top: 0, bottom: 6 });
        via.set_drill_end(BoardSide::Bottom, 2);
        assert_eq!(via.drill, ViaSpan::Layers { top: 0, bottom: 6 });
        via.set_drill_end(BoardSide::Bottom, *copper.last().unwrap());
        assert_eq!(via.drill, ViaSpan::Through);

        // The entry goes past the exit, which makes way, and back
        via.set_feed_layer(FeedEnd::Entry, 4);
        assert_eq!((via.entry_layer, via.exit_layer), (4, last));
        via.set_drill_end(BoardSide::Top, 4);
        via.set_feed_layer(FeedEnd::Exit, 4);
        assert_eq!((via.entry_layer, via.exit_layer), (0, 4));
        assert_eq!(via.drill_indices(), Some((0, *copper.last().unwrap())), "the drill reaches the entry again");
        via.set_feed_layer(FeedEnd::Exit, first);
        assert_eq!((via.entry_layer, via.exit_layer), (0, 4), "nothing is above it");
        via.validate().unwrap();
    }

    /// The exit traces have the gaps of the entry's until they get their own, which nothing at the entry follows.
    #[test]
    fn the_exit_traces_can_have_gaps_of_their_own() {
        let ends = FeedEnd::ALL;
        let pair = ViaConfig::from_preset(crate::ViaPreset::FourLayerDifferential).with_poured_feeds();
        assert_eq!(ends.map(|end| pair.trace_gap_at(end)), [pair.trace_gap_m(); 2]);
        assert!(pair.feeds_match());

        let mut own = pair.clone();
        own.exit_trace_gap_m = Some(0.3e-3);
        own.pour.exit_trace_gap_m = Some(0.4e-3);
        own.validate().unwrap();
        assert_eq!(ends.map(|end| own.trace_gap_at(end)), [pair.trace_gap_m(), Some(0.3e-3)]);
        assert_eq!(ends.map(|end| own.coplanar_gap_at(end)), [Some(pair.pour.trace_gap_m), Some(0.4e-3)]);
        assert!(!own.feeds_match());

        let line = |c: &ViaConfig, end| c.feed_line_2d(end, 0.2e-3).unwrap();
        assert_eq!(line(&own, FeedEnd::Entry), line(&pair, FeedEnd::Entry));
        assert_eq!(line(&own, FeedEnd::Exit).coplanar_guard.unwrap().gap_m, 0.4e-3);
        assert_ne!(line(&own, FeedEnd::Exit).topology, line(&pair, FeedEnd::Exit).topology);

        // The traces, the pour beside them and its fence move at the exit only
        let ys = |c: &ViaConfig| ends.map(|end| c.trace_centres_y_at(end).unwrap());
        assert_eq!(ys(&own)[0], ys(&pair)[0]);
        assert_ne!(ys(&own)[1], ys(&pair)[1]);
        let rows = |c: &ViaConfig| -> Vec<f64> {
            c.fence_layout().unwrap().unwrap().rows.iter().map(|row| row[0].1).collect()
        };
        let (own_rows, rows) = (rows(&own), rows(&pair));
        assert_eq!(own_rows[..2], rows[..2]);
        assert!(own_rows[2] > rows[2] + 0.1e-3, "{own_rows:?} {rows:?}");
        let cleared = |c: &ViaConfig, label: &str| {
            let scene = c.build().unwrap();
            let id = scene.find_shape(label).unwrap();
            let bounds = scene.bounds_of(id).unwrap();
            bounds.max[1] - bounds.min[1]
        };
        for (label, is_wider) in [("pour_clear_L0_entry", false), ("pour_clear_L6_exit", true)] {
            assert_eq!(cleared(&own, label) > cleared(&pair, label) + 0.1e-3, is_wider, "{label}");
        }

        own.exit_trace_gap_m = Some(0.0);
        assert_eq!(own.validate().unwrap_err(), "exit_trace_gap_m must be finite and positive (got 0)");
        own.exit_trace_gap_m = None;
        own.pour.exit_trace_gap_m = Some(-1.0);
        assert!(own.validate().is_err());
    }

    #[test]
    fn the_scene_has_the_loss_of_each_dielectric() {
        use ec_fdtd_3d::MaterialKind;

        let mut via = ViaConfig::from_preset(crate::ViaPreset::FourLayer);
        let losses = |via: &ViaConfig| -> BTreeMap<String, f32> {
            let scene = via.build().unwrap();
            let is_layer = |name: &str| via.stackup.layers.iter().any(|layer| layer.name == name);
            let loss = |material: &Material| match material.kind {
                MaterialKind::Dielectric { loss_tangent, .. } if is_layer(&material.name) => {
                    Some((material.name.clone(), loss_tangent))
                }
                _ => None,
            };
            scene.materials().iter().filter_map(loss).collect()
        };
        assert!(losses(&via).values().all(|tan| *tan == 0.02));
        via.stackup = via.stackup.without_loss();
        assert!(losses(&via).values().all(|tan| *tan == 0.0));
        let core = via.stackup.layers[3].clone().with_loss_tangent(Some(0.02));
        let name = core.name.clone();
        via.stackup.layers[3] = core;
        let losses = losses(&via);
        assert!(losses.len() >= 3, "{losses:?}");
        assert!(losses.iter().all(|(layer, tan)| *tan == if *layer == name { 0.02 } else { 0.0 }), "{losses:?}");
    }

    #[test]
    fn the_gap_of_an_antipad_is_from_the_copper_that_is_there() {
        let mut via = ViaConfig { unused_pads: false, ..ViaConfig::stub_6layer_default() };
        let layer = via.antipad_layers()[0];
        let gap = |via: &ViaConfig| via.antipad_gap_at(layer).unwrap();
        assert_eq!(gap(&via), 0.5 * (via.antipad_diameter_m - via.drill_diameter_m));
        via.set_antipad_gap(layer, 0.4e-3);
        assert!((gap(&via) - 0.4e-3).abs() < 1e-12);
        let own_m = via.antipad_diameter_at(layer);
        assert!((own_m - via.drill_diameter_m - 0.8e-3).abs() < 1e-12);

        // A pad makes the gap smaller, not the antipad larger
        via.edit_layer(layer, |own| own.pad = Some(true));
        assert!(via.has_pad(layer));
        assert_eq!(via.antipad_diameter_at(layer), own_m);
        assert!((gap(&via) - 0.5 * (own_m - via.pad_diameter_m)).abs() < 1e-12);

        // The barrel is drilled away below the exit, and the antipad stays
        via.backdrill_bottom = Some(Backdrill::for_drill(via.drill_diameter_m));
        let last = *via.antipad_layers().last().unwrap();
        assert!(!via.has_barrel(last));
        assert_eq!(via.antipad_gap_at(last), None);
    }

    #[test]
    fn sizes_that_do_not_fit_are_named_and_refused() {
        use crate::ViaPreset;
        use ViaSearchParam as Size;
        let set_pitch = |c: &mut ViaConfig, pitch_m: f64| {
            let ViaTopology::Differential { via_pitch_m, .. } = &mut c.topology else { unreachable!("a pair") };
            *via_pitch_m = pitch_m;
        };
        let single = ViaConfig::through_hole_4layer_default();
        let pair = ViaConfig::from_preset(ViaPreset::FourLayerToInnerDifferential);
        for (name, preset) in ViaConfig::presets() {
            assert_eq!(preset.size_problems(), [], "{name}");
        }
        let plane = 2;
        let pour = single.pour_layer_indices()[0];
        type Case<'a> = (&'a ViaConfig, &'a dyn Fn(&mut ViaConfig), [Size; 2]);
        let cases: [Case<'_>; 9] = [
            (&single, &|c| c.drill_diameter_m = c.pad_diameter_m + 1e-4, [Size::DrillDiameter, Size::PadDiameter]),
            (&single, &|c| c.antipad_diameter_m = c.drill_diameter_m, [Size::DrillDiameter, Size::AntipadDiameter]),
            (
                &single,
                &|c| c.edit_layer(plane, |own| own.antipad_diameter_m = Some(1e-4)),
                [Size::DrillDiameter, Size::LayerAntipad(plane)],
            ),
            (
                &single,
                &|c| c.edit_layer(pour, |own| own.pad_diameter_m = Some(1e-4)),
                [Size::DrillDiameter, Size::LayerPad(pour)],
            ),
            (
                &single,
                &|c| c.edit_layer(pour, |own| own.pad_diameter_m = own.antipad_diameter_m),
                [Size::LayerPad(pour), Size::LayerAntipad(pour)],
            ),
            (
                &pair,
                &|c| c.edit_layer(0, |own| (own.pad_diameter_m, own.antipad_diameter_m) = (Some(2e-3), Some(3e-3))),
                [Size::LayerPad(0), Size::ViaPitch],
            ),
            (
                &single,
                &|c| c.edit_layer(pour, |own| own.antipad_diameter_m = Some(single.pad_diameter_m)),
                [Size::PadDiameter, Size::LayerAntipad(pour)],
            ),
            (&pair, &|c| set_pitch(c, 0.2e-3), [Size::DrillDiameter, Size::ViaPitch]),
            (&pair, &|c| set_pitch(c, 0.5e-3), [Size::PadDiameter, Size::ViaPitch]),
        ];
        for (start, change, sizes) in cases {
            let mut via = start.clone();
            change(&mut via);
            let problems: Vec<_> = via.size_problems().into_iter().map(|(size, _)| size).collect();
            assert_eq!(problems, sizes);
            assert!(via.validate().is_err(), "{sizes:?}");
        }
    }
}
