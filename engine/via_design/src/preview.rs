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

use std::f64::consts::TAU;

use cgmath::Vector3;
use design_preview::{
    Axis, Features, LayerName, Look, Measure, Note, NotePlace, NoteText, NoteTone, Outline, Size, StackRole, Step, ZMap,
    ZStretch, stretch_shape,
};
use ec_fdtd_3d::{
    ContinuousScene, Shape,
    scene::{CsgOp, MaterialId, MaterialKind},
};
use gpu_common::primitives::Axis3D;
use pcb_stackup::{DielectricKind, LengthUnit, StackupLayerKind};

use crate::config::{BoardSide, FeedEnd, ViaConfig};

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

impl design_preview::Part for Part {
    fn look(&self) -> Look {
        match self {
            Self::Dielectric { solder_mask: false, .. } => Look::Dielectric,
            Self::Dielectric { solder_mask: true, .. } => Look::SolderMask,
            Self::Plane { .. } => Look::Plane { hides: true },
            Self::Pour { .. } => Look::Pour { hides: true },
            Self::Trace { .. } => Look::Trace,
            Self::Pad { functional, .. } => Look::Pad { functional: *functional },
            Self::Barrel | Self::ReturnVia { problem: None, .. } | Self::FenceVia { .. } => Look::Via,
            Self::Stub { .. } => Look::Unwanted,
            Self::ReturnVia { problem: Some(_), .. } => Look::Problem,
            Self::Antipad { .. } | Self::PourClearance { .. } | Self::Backdrill { .. } => Look::Cut,
            Self::Other(_) => Look::Other,
        }
    }

    fn features(&self) -> Features {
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

    fn layer(&self) -> Option<usize> {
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

impl Size for Dimension {
    fn symbol(&self) -> String {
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

    fn is_detail(&self) -> bool {
        matches!(
            self,
            Self::ReturnViaDiameter
                | Self::PourGap { .. }
                | Self::PadGap { .. }
                | Self::LayerAntipad { .. }
                | Self::LayerPad { .. }
        )
    }

    fn stack_role(&self) -> Option<StackRole> {
        match self {
            Self::DielectricHeight { .. } => Some(StackRole::Dielectric),
            Self::CopperThickness { .. } => Some(StackRole::Copper),
            _ => None,
        }
    }
}

impl Note for Annotation {
    fn layer_name(&self) -> Option<LayerName<'_>> {
        match *self {
            Self::CopperLayer { layer, ref name } => Some(LayerName::Copper { layer, name }),
            Self::Dielectric { layer, height_m, epsilon_r } => {
                Some(LayerName::Dielectric { layer, height_m, epsilon_r })
            }
            _ => None,
        }
    }

    fn text(&self, unit: LengthUnit) -> Option<NoteText> {
        let (rank, text, tone, place) = match self {
            Self::CopperLayer { .. } | Self::Dielectric { .. } => return None,
            Self::Port { number } => (0, format!("P{number}"), NoteTone::Strong, NotePlace::Above),
            Self::Stub { length_m, quarter_wave_hz, .. } => {
                let text = format!("stub {} · λ/4 {:.0} GHz", unit.format(*length_m), quarter_wave_hz / 1e9);
                (1, text, NoteTone::Error, NotePlace::Right)
            }
            Self::Backdrill { side } => {
                let side = if *side == BoardSide::Top { "top" } else { "bottom" };
                (1, format!("backdrilled ({side})"), NoteTone::Normal, NotePlace::Right)
            }
            Self::ReturnVias { count, problems: 0 } => {
                (2, format!("{count} return vias"), NoteTone::Normal, NotePlace::AboveRight)
            }
            Self::ReturnVias { count, problems } => {
                let text = format!("{problems} of {count} return vias misplaced");
                (0, text, NoteTone::Warn, NotePlace::AboveRight)
            }
            Self::Fence { count, pitch_m } => {
                let text = format!("{count} fence vias at {}", unit.format(*pitch_m));
                (2, text, NoteTone::Normal, NotePlace::AboveRight)
            }
        };
        Some(NoteText { text, tone, place, rank })
    }
}

pub type PreviewSolid = design_preview::PreviewSolid<Part>;
pub type PreviewLabel = design_preview::PreviewLabel<Annotation>;
pub type PreviewDimension = design_preview::PreviewDimension<Dimension>;

/// The board ready to draw. See the module docs.
pub type ViaPreview = design_preview::Preview<Part, Dimension, Annotation>;

impl ViaConfig {
    /// The board ready to draw in 3D, stretched by `stretch` (true scale with `None`). See
    /// [`ViaPreview`].
    pub fn preview(&self, stretch: Option<ZStretch>) -> Result<ViaPreview, String> {
        let scene = self.preview_scene()?;
        let z_map = match stretch {
            Some(s) => {
                let spans = self.layer_z_spans().ok_or("invalid stackup for via_3d")?;
                ZMap::of_stackup(&self.stackup, &spans, self.board_width_m, s)
            }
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
        let bounds = ViaPreview::bounds_of(&solids).ok_or("the board has nothing to draw")?;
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
            outlines: self.ring_outlines(&dimensions),
            dimensions,
            z_map,
            bounds,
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

    /// The circle round each barrel that the return vias sit on. The vias can be anywhere on it, so its diameter alone
    /// doesn't show what it measures.
    fn ring_outlines(&self, dimensions: &[PreviewDimension]) -> Vec<Outline<Dimension>> {
        const POINTS: usize = 96;
        let Some(ring) = dimensions.iter().find(|d| d.dimension == Dimension::RingDiameter) else {
            return Vec::new();
        };
        let radius = 0.5 * ring.value_m;
        let circle = |(x, y): (f64, f64)| {
            let at = |k: usize| {
                let (sin, cos) = (TAU * k as f64 / POINTS as f64).sin_cos();
                Vector3::new(x + radius * cos, y + radius * sin, ring.from.z)
            };
            Outline { dimension: Dimension::RingDiameter, points: (0..=POINTS).map(at).collect() }
        };
        self.barrel_centres().into_iter().map(circle).collect()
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
