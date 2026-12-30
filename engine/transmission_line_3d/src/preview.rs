//! [`LinePreview`]: a short piece of a line, ready to draw in 3D with its layers stretched.
//!
//! Its board comes from the same [`Line3d::add_board`] as the one that is simulated, so the two can't drift apart. It is
//! shorter, has no ports, and doesn't end in solid copper where a plane is hatched. It isn't validated, so a line that
//! only 2D can solve is drawn too.

use cgmath::Vector3;
use design_preview::{
    Axis, DesignKind, Edited, Features, HoleGrid, LayerName, Look, Measure, Note, NotePlace, NoteText, NoteTone, Part,
    PreviewDimension, PreviewLabel, PreviewSolid, PreviewView, Size, StackRole, Step, ZMap, ZStretch, stretch_shape,
};
use ec_fdtd_3d::{
    ContinuousScene, Shape,
    scene::{CsgOp, MaterialKind},
};
use line_design::{LineConfig, LineLevels, LineTopology, PlaneHatch};
use pcb_stackup::{LengthUnit, StackupLayerKind};
use rf_math::LineParam;

use crate::{Line3d, hatch};

/// Board beside the copper, as a share of the width that the copper takes up.
const BESIDE: f64 = 0.35;
/// Length of the piece, in widths of the board.
const WIDTHS_LONG: f64 = 1.2;
/// The least length, in periods of a hatch and in distances between vias.
const PERIODS_LONG: f64 = 4.0;
const VIAS_LONG: f64 = 3.0;

/// The height of the layers for a line. Copper is thicker than for vias, so that the slope of its sides can be seen.
const STRETCH: ZStretch = ZStretch { height_per_width: 0.45, min_layer_share: 0.16, min_copper_share: 0.09 };

/// What a step of the preview is. A `layer` is its index in the stackup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinePart {
    /// A dielectric or solder mask, also where it goes over the copper.
    Dielectric { layer: usize, solder_mask: bool },
    /// `is_above` the traces, so that it hides them.
    Plane { layer: usize, is_above: bool },
    Trace { layer: usize },
    Guard { layer: usize },
    GuardVia,
    /// Cut: what a hatched plane has no copper in.
    Openings { layer: usize },
}

impl Part for LinePart {
    fn look(&self) -> Look {
        match self {
            Self::Dielectric { solder_mask: false, .. } => Look::Dielectric,
            Self::Dielectric { solder_mask: true, .. } => Look::SolderMask,
            Self::Plane { is_above, .. } => Look::Plane { hides: *is_above },
            Self::Trace { .. } => Look::Trace,
            Self::Guard { .. } => Look::Pour { hides: false },
            Self::GuardVia => Look::Via,
            Self::Openings { .. } => Look::Cut,
        }
    }

    fn features(&self) -> Features {
        match self {
            Self::Dielectric { .. } => Features::STACKUP,
            Self::Plane { .. } | Self::Openings { .. } => Features::GROUND,
            Self::Trace { .. } => Features::SIGNAL,
            Self::Guard { .. } | Self::GuardVia => Features::FENCE,
        }
    }

    fn layer(&self) -> Option<usize> {
        match *self {
            Self::Dielectric { layer, .. }
            | Self::Plane { layer, .. }
            | Self::Trace { layer }
            | Self::Guard { layer }
            | Self::Openings { layer } => Some(layer),
            Self::GuardVia => None,
        }
    }
}

/// A size of a line: what a dimension of its preview measures, and what a field changes. A `layer` is its index in the
/// stackup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineSize {
    TraceWidth,
    /// At the top of the copper. The slope of the sides changes it.
    TopWidth,
    PairGap,
    BroadsideOffset,
    GuardGap,
    GuardWidth,
    /// From one via of a guard to the next.
    ViaPitch,
    DielectricHeight { layer: usize },
    /// It has no dimension of its own, so the height of the layer is shown.
    EpsilonR { layer: usize },
    CopperThickness { layer: usize },
    HatchBar { layer: usize },
    HatchGap { layer: usize },
    HatchShift { layer: usize },
}

impl LineSize {
    /// What `param` of `line` stands for.
    pub fn of(line: &LineConfig, param: LineParam) -> Self {
        let hatched_layer = || {
            let plane = if line.hatch_below.is_some() { line.plane_below_index() } else { line.plane_above_index() };
            plane.unwrap_or(line.signal_layer_index)
        };
        match param {
            LineParam::TraceWidth => Self::TraceWidth,
            LineParam::PairGap => Self::PairGap,
            LineParam::GuardGap => Self::GuardGap,
            LineParam::BroadsideOffset => Self::BroadsideOffset,
            LineParam::HatchBar => Self::HatchBar { layer: hatched_layer() },
            LineParam::HatchGap => Self::HatchGap { layer: hatched_layer() },
            LineParam::LayerEpsilonR(layer) => Self::EpsilonR { layer },
            LineParam::LayerThickness(layer) => {
                let is_copper = line.stackup.layers.get(layer).is_some_and(|layer| !layer.is_dielectric());
                if is_copper { Self::CopperThickness { layer } } else { Self::DielectricHeight { layer } }
            }
        }
    }

    fn is_of_hatch(self) -> bool {
        matches!(self, Self::HatchBar { .. } | Self::HatchGap { .. } | Self::HatchShift { .. })
    }
}

impl Size for LineSize {
    /// The same as [`LineConfig::param_symbol`], for those that have one.
    fn symbol(&self) -> String {
        match self {
            Self::TraceWidth => "W".to_owned(),
            Self::TopWidth => "W0".to_owned(),
            Self::PairGap => "S".to_owned(),
            Self::BroadsideOffset => "BS".to_owned(),
            Self::GuardGap => "CS".to_owned(),
            Self::GuardWidth => "CW".to_owned(),
            Self::ViaPitch => "VP".to_owned(),
            Self::DielectricHeight { layer } => format!("H{layer}"),
            Self::EpsilonR { layer } => format!("ER{layer}"),
            Self::CopperThickness { layer } => format!("T{layer}"),
            Self::HatchBar { .. } => "HB".to_owned(),
            Self::HatchGap { .. } => "HG".to_owned(),
            Self::HatchShift { .. } => "HS".to_owned(),
        }
    }

    /// Those of a hatch are among its bars, below everything else.
    fn is_detail(&self) -> bool {
        self.is_of_hatch()
    }

    fn stack_role(&self) -> Option<StackRole> {
        match self {
            Self::DielectricHeight { .. } => Some(StackRole::Dielectric),
            Self::CopperThickness { .. } => Some(StackRole::Copper),
            _ => None,
        }
    }
}

impl Edited for LineSize {
    type Size = Self;

    fn view(self) -> PreviewView {
        if self == Self::ViaPitch || self.is_of_hatch() { PreviewView::Top } else { PreviewView::End }
    }

    fn features(self) -> Features {
        match self {
            Self::TraceWidth | Self::TopWidth | Self::PairGap | Self::BroadsideOffset => Features::SIGNAL,
            Self::GuardGap => Features::SIGNAL | Features::FENCE,
            Self::GuardWidth | Self::ViaPitch => Features::FENCE,
            Self::HatchBar { .. } | Self::HatchGap { .. } => Features::GROUND,
            Self::HatchShift { .. } => Features::GROUND | Features::SIGNAL,
            Self::DielectricHeight { .. } | Self::EpsilonR { .. } | Self::CopperThickness { .. } => Features::ALL,
        }
    }

    fn layer(self) -> Option<usize> {
        match self {
            Self::DielectricHeight { layer }
            | Self::EpsilonR { layer }
            | Self::CopperThickness { layer }
            | Self::HatchBar { layer }
            | Self::HatchGap { layer } => Some(layer),
            _ => None,
        }
    }

    /// The whole piece, which is not much larger than the copper.
    fn framed(self) -> Features {
        Features::ALL
    }

    fn is_close_up(self) -> bool {
        false
    }

    fn shows(self, size: &Self) -> bool {
        match self {
            Self::EpsilonR { layer } => *size == Self::DielectricHeight { layer },
            _ => *size == self,
        }
    }
}

/// What a label of the preview says. Lengths are real, not stretched.
#[derive(Clone, Debug, PartialEq)]
pub enum LineNote {
    CopperLayer { layer: usize, name: String },
    Dielectric { layer: usize, height_m: f64, epsilon_r: f64 },
    /// Which net of a differential line a trace belongs to.
    Polarity { is_positive: bool },
}

impl Note for LineNote {
    fn layer_name(&self) -> Option<LayerName<'_>> {
        match *self {
            Self::CopperLayer { layer, ref name } => Some(LayerName::Copper { layer, name }),
            Self::Dielectric { layer, height_m, epsilon_r } => {
                Some(LayerName::Dielectric { layer, height_m, epsilon_r })
            }
            Self::Polarity { .. } => None,
        }
    }

    fn text(&self, _unit: LengthUnit) -> Option<NoteText> {
        let Self::Polarity { is_positive } = self else { return None };
        let text = if *is_positive { "+" } else { "−" }.to_owned();
        Some(NoteText { text, tone: NoteTone::Strong, place: NotePlace::Above, rank: 0 })
    }
}

/// What a preview of a line is made of.
pub struct LineKind;

impl DesignKind for LineKind {
    type Part = LinePart;
    type Size = LineSize;
    type Note = LineNote;
    type Edited = LineSize;

    const VIEWS: &'static [PreviewView] = &[PreviewView::Iso, PreviewView::Top, PreviewView::End];
    const FOCUSES: &'static [(Features, &'static str)] = &[
        (Features::ALL, "All"),
        (Features::SIGNAL, "Signal"),
        (Features::GROUND, "Ground"),
        (Features::FENCE, "Guard"),
    ];
    /// Thin enough for the traces under it to keep their colour.
    const MASK_OPACITY: f32 = 0.5;
}

pub type LinePreview = design_preview::Preview<LinePart, LineSize, LineNote>;

/// The hatch of a plane, where it is.
struct Hatched {
    layer: usize,
    hatch: PlaneHatch,
    grid: HoleGrid,
    z: (f64, f64),
}

/// A via through the layers that it ends on, so that it can be seen from above. The simulated one ends at their faces.
fn through_the_copper(via: Shape, copper: &[usize], z: &LineLevels, z_map: &ZMap) -> Shape {
    let Shape::Cylinder { axis, mut center, radius, height } = via else { return via };
    let (mut z0, mut z1) = (center.z - 0.5 * height, center.z + 0.5 * height);
    let near = 1e-6 * height;
    for &(from, to) in copper.iter().map(|&layer| &z.layer_spans[layer]) {
        let (from, to) = (z_map.map(from), z_map.map(to));
        if from <= z1 + near && z1 <= to + near {
            z1 = to;
        }
        if from <= z0 + near && z0 <= to + near {
            z0 = from;
        }
    }
    let out = 0.004 * (z1 - z0);
    (z0, z1) = (z0 - out, z1 + out);
    center.z = 0.5 * (z0 + z1);
    Shape::Cylinder { axis, center, radius, height: z1 - z0 }
}

impl Line3d {
    pub(crate) fn plane_part(&self, layer: usize) -> LinePart {
        LinePart::Plane { layer, is_above: layer < self.signal_layer_index }
    }

    /// A piece of the line, ready to draw in 3D. See [`LinePreview`].
    pub fn preview(&self) -> Result<LinePreview, String> {
        let piece = self.piece()?;
        let mut scene = ContinuousScene::new();
        let board = piece.add_board(&mut scene)?;
        let z = piece.levels()?;
        let z_map = ZMap::of_stackup(&piece.stackup, &z.layer_spans, piece.signal_y_spans().1, STRETCH);
        let mut solids: Vec<PreviewSolid<LinePart>> = Vec::new();
        for ((_, op), (_, part)) in scene.shapes().zip(board.parts) {
            let CsgOp::Add { material, .. } = op else { return Err("a piece of a line has no cuts".to_owned()) };
            let copper = scene.material(*material).is_some_and(|material| material.kind == MaterialKind::Pec);
            let shape = stretch_shape(op.shape(), &z_map);
            solids.push(PreviewSolid { part, shape, step: Step::Add { copper } });
        }
        // After the openings, which would cut them too
        let (mut vias, mut solids): (Vec<_>, Vec<_>) =
            solids.into_iter().partition(|solid| solid.part == LinePart::GuardVia);
        for via in &mut vias {
            via.shape = through_the_copper(via.shape.clone(), &piece.stackup.copper_indices(), &z, &z_map);
        }
        let hatches = self.hatched_in(&piece, &z);
        // The piece itself has no hatches
        let middle_y = 0.5 * piece.signal_y_spans().1;
        let strips = self.plane_strips_m().map(|strips| strips.map(|[from, to]| (middle_y + from, middle_y + to)));
        for Hatched { layer, grid, z, .. } in &hatches {
            let (width, length) = (piece.signal_y_spans().1, piece.board_length_m());
            let plane = Shape::cuboid([0.0, 0.0, z.0], [length, width, z.1]);
            solids.push(PreviewSolid {
                part: LinePart::Openings { layer: *layer },
                shape: stretch_shape(&plane, &z_map),
                step: Step::CutGrid(*grid),
            });
            solids.extend(strips.into_iter().flatten().map(|y| PreviewSolid {
                part: self.plane_part(*layer),
                shape: stretch_shape(&hatch::strip(length, y, *z), &z_map),
                step: Step::Add { copper: true },
            }));
        }
        solids.extend(vias);
        let bounds = LinePreview::bounds_of(&solids).ok_or("the board has nothing to draw")?;
        Ok(LinePreview {
            labels: piece.labels(&z, &z_map),
            dimensions: piece.dimensions(&z, &z_map, &hatches)?,
            outlines: Vec::new(),
            solids,
            z_map,
            bounds,
        })
    }

    /// The line on a board that is just long and wide enough to show it. Without its hatches, which are cut as grids.
    fn piece(&self) -> Result<Self, String> {
        let z = self.levels()?;
        let mut piece = self.clone();
        (piece.hatch_below, piece.hatch_above) = (None, None);
        let settings = &mut piece.settings_3d;
        (settings.launch_x_m, settings.port1_from_launch_m) = (Some(0.0), Some(0.0));
        (settings.port_separation_m, settings.board_past_port2_m) = (Some(0.0), Some(0.0));
        settings.side_margin_m = Some(0.0);

        let copper_m = piece.signal_y_spans().1;
        let height_m = z.signal.0.max(z.plane_above.map_or(0.0, |above| above.0 - z.signal.1));
        let hatches = [self.hatch_below, self.hatch_above].into_iter().flatten();
        let period_m = hatches.map(|hatch| hatch.period_m()).fold(0.0, f64::max);
        let offset_m = self.broadside.map_or(0.0, |broadside| broadside.offset_m.abs());
        let mut margin_m = (BESIDE * copper_m).max(height_m).max(period_m) + offset_m;
        let vias = self.coplanar_guard.and_then(|guard| guard.stitching);
        if let Some(guard) = self.coplanar_guard.filter(|guard| guard.guard_width_m.is_none()) {
            // Enough of a flood to see that it is one, with its vias
            let vias_m = vias.map_or(0.0, |vias| 2.0 * (vias.inset_from_edge_m + vias.via_radius_m));
            margin_m = margin_m.max(1.5 * self.trace_bottom_width_m()).max(2.0 * guard.gap_m).max(vias_m);
        }
        let settings = &mut piece.settings_3d;
        settings.side_margin_m = Some(margin_m);
        let pitch_m = vias.map_or(0.0, |vias| vias.pitch_m);
        let length_m = (WIDTHS_LONG * (copper_m + 2.0 * margin_m)).max(PERIODS_LONG * period_m).max(VIAS_LONG * pitch_m);
        if !(margin_m.is_finite() && length_m.is_finite()) {
            return Err("its sizes aren't numbers".to_owned());
        }
        settings.port_separation_m = Some(length_m);
        Ok(piece)
    }

    /// The hatches of this line on `piece`, with a crossing of bars halfway along it.
    fn hatched_in(&self, piece: &Self, z: &LineLevels) -> Vec<Hatched> {
        let middle_y = 0.5 * piece.signal_y_spans().1;
        let of_plane = |layer: Option<usize>| {
            let layer = layer?;
            let hatch = self.hatch_of(layer)?;
            let grid = hatch::hole_grid(hatch, [0.5 * piece.board_length_m(), middle_y - hatch.shift_m]);
            Some(Hatched { layer, hatch, grid, z: z.layer_spans[layer] })
        };
        [z.plane_below_idx, z.plane_above_idx].into_iter().filter_map(of_plane).collect()
    }

    fn dimensions(
        &self,
        z: &LineLevels,
        z_map: &ZMap,
        hatches: &[Hatched],
    ) -> Result<Vec<PreviewDimension<LineSize>>, String> {
        let mut dims = Vec::new();
        let mut push = |dimension: LineSize, features, measure, from: [f64; 3], to: [f64; 3], value_m: f64| {
            let drawn = |p: [f64; 3]| Vector3::new(p[0], p[1], z_map.map(p[2]));
            dims.push(PreviewDimension { dimension, features, measure, from: drawn(from), to: drawn(to), value_m });
        };
        let (sig_y, board_y) = self.signal_y_spans();
        let rows = self.copper_rows(z)?;
        let (base, top) = (rows[0].base, rows[0].top);

        // Across the end that the isometric view shows
        let mut across = |size, features, (y0, y1): (f64, f64), z: f64| {
            push(size, features, Measure::Along(Axis::Y), [0.0, y0, z], [0.0, y1, z], (y1 - y0).abs());
        };
        let (left, right) = (sig_y[0], sig_y[sig_y.len() - 1]);
        across(LineSize::TraceWidth, Features::SIGNAL, left, base);
        let lean = 0.5 * (self.trace_bottom_width_m() - self.trace_top_width_m());
        // The same as the bottom unless the sides slope, so only while it is in use
        let features = if lean > 0.0 { Features::SIGNAL } else { Features::NONE };
        across(LineSize::TopWidth, features, (left.0 + lean, left.1 - lean), top);
        if let LineTopology::DifferentialPair { .. } = self.topology {
            across(LineSize::PairGap, Features::SIGNAL, (left.1, right.0), base);
        }
        if let (Some(broadside), Some(lower)) = (self.broadside, rows.get(1)) {
            let middle = 0.5 * (left.0 + left.1);
            let features = if broadside.offset_m == 0.0 { Features::NONE } else { Features::SIGNAL };
            across(LineSize::BroadsideOffset, features, (middle, middle + broadside.offset_m), lower.base);
        }
        if let (Some(guard), Some([_, guard_y])) = (self.coplanar_guard, self.guard_y_spans()) {
            across(LineSize::GuardGap, Features::FENCE, (right.1, guard_y.0), base);
            if guard.guard_width_m.is_some() {
                across(LineSize::GuardWidth, Features::FENCE, guard_y, base);
            }
            // The left and the right one take turns
            if let [_, [x0, y], _, [x1, _], ..] = self.guard_vias().0[..] {
                let along_x = Measure::Along(Axis::X);
                push(LineSize::ViaPitch, Features::FENCE, along_x, [x0, y, top], [x1, y, top], x1 - x0);
            }
        }

        for Hatched { layer, hatch, grid, z } in hatches {
            let half = 0.5 * grid.pitch_m;
            let bar = 0.5 * hatch.bar_m;
            let mut between = |size, [x0, y0]: [f64; 2], [x1, y1]: [f64; 2], value_m| {
                push(size, Features::NONE, Measure::Straight, [x0, y0, z.1], [x1, y1, z.1], value_m);
            };
            let layer = *layer;
            between(LineSize::HatchBar { layer }, grid.at(-bar, half), grid.at(bar, half), hatch.bar_m);
            between(LineSize::HatchGap { layer }, grid.at(bar, half), grid.at(bar + hatch.gap_m, half), hatch.gap_m);
            let [x, y] = grid.crossing;
            between(LineSize::HatchShift { layer }, [x, y], [x, 0.5 * board_y], hatch.shift_m);
        }

        // The chain of the layers
        for (layer, &(z0, z1)) in z.layer_spans.iter().enumerate() {
            let is_dielectric = self.stackup.layers[layer].is_dielectric();
            let size =
                if is_dielectric { LineSize::DielectricHeight { layer } } else { LineSize::CopperThickness { layer } };
            if !is_dielectric || z1 > z0 {
                let features = self.layer_features(layer);
                push(size, features, Measure::Along(Axis::Z), [0.0, 0.0, z0], [0.0, 0.0, z1], z1 - z0);
            }
        }
        Ok(dims)
    }

    fn layer_features(&self, layer: usize) -> Features {
        match &self.stackup.layers[layer] {
            layer if layer.is_dielectric() => Features::STACKUP,
            layer if layer.is_plane() => Features::GROUND,
            _ => Features::SIGNAL,
        }
    }

    fn labels(&self, z: &LineLevels, z_map: &ZMap) -> Vec<PreviewLabel<LineNote>> {
        let mut labels = Vec::new();
        let mut push = |annotation, features, y: f64, z: f64| {
            labels.push(PreviewLabel { annotation, anchor: Vector3::new(0.0, y, z_map.map(z)), features });
        };
        for (layer, (l, &(z0, z1))) in self.stackup.layers.iter().zip(&z.layer_spans).enumerate() {
            let features = self.layer_features(layer);
            match l.kind {
                StackupLayerKind::Copper { .. } => {
                    push(LineNote::CopperLayer { layer, name: l.name.clone() }, features, 0.0, z0);
                }
                StackupLayerKind::Dielectric { epsilon_r, .. } if z1 > z0 => {
                    // The shortest decimal that reads back as the stored f32: 4.4, not 4.4000001
                    let epsilon_r = epsilon_r.to_string().parse().unwrap_or(f64::from(epsilon_r));
                    let note = LineNote::Dielectric { layer, height_m: z1 - z0, epsilon_r };
                    push(note, features, 0.0, 0.5 * (z0 + z1));
                }
                StackupLayerKind::Dielectric { .. } => {}
            }
        }
        if self.is_coupled() {
            let rows = self.copper_rows(z).unwrap_or_default();
            let (sig_y, board_y) = self.signal_y_spans();
            for row in &rows {
                for (i, &y) in sig_y.iter().enumerate() {
                    let (y0, y1) = row.shifted(y, board_y);
                    let note = LineNote::Polarity { is_positive: (i == 0) != row.is_lower };
                    push(note, Features::SIGNAL, 0.5 * (y0 + y1), row.z().1);
                }
            }
        }
        labels
    }
}
