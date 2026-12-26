//! [`ViaJumpPlan`]: a via of a trace as measured on the board, and the model of it for the 2.5D via solver.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use pcb_stackup::{CopperContent, PcbStackup, StackupLayerKind};
use via_25d::Via25dConfig;
use via_design::{
    AntipadShape, Backdrill, GroundViaSpec, POUR_PAD_GAP_M, ReturnViaRing, RingAngles, TraceWidth, ViaConfig, ViaShape,
    ViaSpan, ViaTopology,
};

use crate::{
    board::{DrillHole, PcbBoard},
    geometry::{CutInterval, FeatureRole, hypot2, intersect_trace_cut, point_to_segment_dist},
    path::ViaJump,
    reference::ReferenceNets,
    trace_plan::{CrossSectionPlan, Tracer},
};

/// The antipad of a via is its own discontinuity up to this radius (metres). A larger opening is one
/// in the plane, which the cuts have to see.
const MAX_VIA_ZONE_M: f64 = 1.0e-3;
/// Ground vias further from a via's barrel than this don't count as its return vias (metres).
pub(crate) const MAX_RETURN_VIA_DISTANCE_M: f64 = 2.5e-3;
/// More return vias than this hardly change the result.
const MAX_RETURN_VIAS_PER_BARREL: usize = 8;
/// Size of a return via that is assumed (metres).
const DEFAULT_RETURN_VIA_RADIUS_M: f64 = 0.15e-3;
/// Ground that starts further from a via than this isn't a plane that it goes through (metres).
const MAX_ANTIPAD_RADIUS_M: f64 = 2.0e-3;
/// Closest that the via model lets the ground pour come (metres).
const MIN_POUR_GAP_M: f64 = 0.05e-3;
/// The smallest gap between the traces of a pair in the model of a via (metres).
const MIN_PAIR_GAP_M: f64 = 0.05e-3;
/// Pour further from the traces than this makes no difference, and has to fit on the board of the via model.
const MAX_POUR_GAP_M: f64 = 3.0e-3;

/// Where the 2.5D model of a via stands for the traces too.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ViaZone {
    pub center: [f64; 2],
    pub radius_m: f64,
}

/// A via of a [`crate::TracePlan`], or the two of a pair, as the 2.5D via solver gets it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaJumpPlan {
    /// Distance from port 1 (metres).
    pub distance_m: f64,
    /// Height between the two trace layers (metres).
    pub length_m: f64,
    /// Its centre, or the middle of a pair (metres).
    pub center: [f64; 2],
    /// Centre of each barrel.
    pub barrels: Vec<[f64; 2]>,
    /// Between the barrels of a pair.
    pub via_pitch_m: Option<f64>,
    /// Stackup rows where the trace enters and leaves.
    pub entry_layer: usize,
    pub exit_layer: usize,
    pub drill_diameter_m: f64,
    /// That of the entry layer. The others are in `layers`.
    pub pad_diameter_m: f64,
    /// Each copper layer of the board, from the top down.
    pub layers: Vec<ViaLayerPlan>,
    /// Middles of the ground vias that the model takes into account, closest first. Without any, the model assumes one.
    pub return_vias: Vec<[f64; 2]>,
    /// The model stands for the traces up to this far from each barrel (metres). No cuts are made there.
    pub zone_radius_m: f64,
    /// What the via solver gets. It goes from the top down, whichever way the signal goes.
    pub model: Via25dConfig,
}

/// A copper layer at a [`ViaJumpPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaLayerPlan {
    /// Stackup row.
    pub layer: usize,
    /// The hole goes through it.
    pub is_drilled: bool,
    /// Of the via's pad on this layer (metres), if it has one.
    pub pad_diameter_m: Option<f64>,
    /// The model takes it for a ground plane.
    pub is_plane: bool,
    /// How far the ground stays from the via's centre (metres): the radius of its antipad, or of the clearance beside
    /// the traces. `None` without ground around it.
    pub ground_radius_m: Option<f64>,
    /// The two vias of a pair share one opening in the ground, which is as wide between them as beside them.
    pub is_slot: bool,
}

/// A copper layer where a via goes through it or past it.
struct LayerAtVia {
    row: usize,
    /// The path leaves the via here.
    has_traces: bool,
    is_drilled: bool,
    /// How far the ground stays from the via's centre (metres). `None` without ground around it.
    ground_radius_m: Option<f64>,
    /// See [`ViaLayerPlan::is_slot`].
    is_slot: bool,
}

/// Ground that isn't around a via, but which its model gets if it has too little without. It needs two layers of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExtraGround {
    None,
    /// Layers with ground anywhere on the board.
    FarOff,
    /// Those too, and a pour on the layers where the traces are, which the board doesn't have.
    BesideTraces,
}

/// A via, or the two of a pair, and the traces that lead to it.
#[derive(Clone, Debug)]
pub(crate) struct ViaStep {
    pub jump: ViaJump,
    pub partner: Option<ViaJump>,
    pub distance_m: f64,
    pub length_m: f64,
    pub entry_width_m: Option<f64>,
    pub exit_width_m: Option<f64>,
}

impl Tracer<'_> {
    pub fn via_zone(&self, jump: &ViaJump) -> ViaZone {
        let radii = self.ground_around(jump).into_iter().filter(|layer| layer.is_drilled).filter_map(|l| l.ground_radius_m);
        let radius_m = radii.reduce(f64::max).unwrap_or_else(|| guessed_antipad_radius(self.board, jump));
        ViaZone { center: jump.center, radius_m: radius_m.min(MAX_VIA_ZONE_M) }
    }

    /// The ground around `step` on each copper layer. The two vias of a pair have the same model, so this is the mean
    /// of both. One without ground around it counts as one with the largest opening.
    fn ground_around_step(&self, step: &ViaStep) -> Vec<LayerAtVia> {
        let mut layers = self.ground_around(&step.jump);
        if let Some(partner) = &step.partner {
            for (layer, other) in layers.iter_mut().zip(self.ground_around(partner)) {
                let radii = [layer.ground_radius_m, other.ground_radius_m];
                layer.ground_radius_m = (radii != [None, None])
                    .then(|| 0.5 * radii.map(|radius_m| radius_m.unwrap_or(MAX_ANTIPAD_RADIUS_M)).iter().sum::<f64>());
                layer.is_slot = layer.is_drilled
                    && layer.ground_radius_m.is_some_and(|radius_m| {
                        self.is_slot([step.jump.center, partner.center], layer.row, radius_m)
                    });
            }
        }
        layers
    }

    /// Whether the ground on stackup row `row` has one slot round both vias of a pair rather than a circle of
    /// `radius_m` round each: which of the two its opening halfway between them is closer to.
    fn is_slot(&self, [p, n]: [[f64; 2]; 2], row: usize, radius_m: f64) -> bool {
        let nets: Vec<&str> = self.net_names.iter().map(String::as_str).collect();
        let half_pitch_m = 0.5 * hypot2(p[0] - n[0], p[1] - n[1]);
        // Circles that don't meet have copper between them
        let of_circles_m = (radius_m.powi(2) - half_pitch_m.powi(2)).max(0.0).sqrt();
        let opening_m = self.board.measure_opening_between_m([p, n], row, &nets, &self.references);
        opening_m.is_none_or(|opening_m| opening_m > 0.5 * (of_circles_m + radius_m))
    }

    /// The ground around `jump` on each copper layer.
    fn ground_around(&self, jump: &ViaJump) -> Vec<LayerAtVia> {
        let nets: Vec<&str> = self.net_names.iter().map(String::as_str).collect();
        let layers = self.board.stackup.layers.iter().enumerate();
        layers
            .filter(|(_, layer)| layer.is_copper())
            .map(|(row, _)| LayerAtVia {
                row,
                has_traces: row == jump.entry_layer || row == jump.exit_layer,
                is_drilled: (jump.drill.start_layer..=jump.drill.end_layer).contains(&row),
                ground_radius_m: self
                    .board
                    .measure_ground_radius_m(jump.center, row, &nets, &self.references)
                    .filter(|&radius_m| radius_m <= MAX_ANTIPAD_RADIUS_M),
                is_slot: false,
            })
            .collect()
    }

    /// The stackup as it is around `step`. A layer that is ground there is a plane to the via, whatever
    /// traces it has elsewhere.
    pub fn stackup_at(&self, step: &ViaStep, extra: ExtraGround) -> PcbStackup {
        let has_ground = |row: usize| {
            self.board.layer_by_row(row).is_some_and(|layer| {
                let mut pours = layer.features.iter().filter(|f| f.role == FeatureRole::Pour);
                pours.any(|f| self.references.holds_copper(f.net.as_deref(), f.role))
            })
        };
        let mut stackup = self.board.stackup.clone();
        for layer in self.ground_around_step(step) {
            let is_extra = match extra {
                ExtraGround::None => false,
                ExtraGround::FarOff => has_ground(layer.row),
                ExtraGround::BesideTraces => has_ground(layer.row) || layer.has_traces,
            };
            let is_ground = layer.ground_radius_m.is_some() || is_extra;
            if let StackupLayerKind::Copper { content, .. } = &mut stackup.layers[layer.row].kind {
                *content = match (layer.has_traces, is_ground) {
                    (true, true) => CopperContent::SIGNAL_AND_GROUND,
                    (false, true) => CopperContent::GROUND,
                    (_, false) => CopperContent::SIGNAL,
                };
            }
        }
        stackup
    }

    /// Clearance from the outer edges of the traces to the ground pour beside them in `cut` (metres), on the closer
    /// side. `None` without pour.
    fn trace_pour_gap(&self, cut: &CrossSectionPlan) -> Option<f64> {
        let layer = self.board.layer_by_row(cut.layer)?;
        let reach = self.config.half_width_m;
        let nets: Vec<&str> = self.net_names.iter().map(String::as_str).collect();
        let intervals =
            intersect_trace_cut(&layer.features, cut.pos, cut.cut_dir, reach, &nets);
        // The traces of the cut, from the outer edge of one to that of the other
        let half = 0.5 * cut.pair_gap_m.map_or(cut.trace_width_m, |gap| gap + 2.0 * cut.trace_width_m);
        let is_signal = |iv: &CutInterval| {
            iv.net.as_ref().is_some_and(|net| self.net_names.contains(net))
        };
        let gaps = intervals
            .iter()
            .filter(|iv| !is_signal(iv) && self.references.holds_copper(iv.net.as_deref(), iv.role))
            .map(|iv| iv.u0.max(-iv.u1) - half);
        gaps.filter(|&gap| gap > 0.0).min_by(f64::total_cmp)
    }
}

/// How much wider than its drill a pad is at least in the model (metres).
const MIN_PAD_RING_M: f64 = 0.10e-3;

/// The pad of a via on its entry layer, as drilled, drawn or guessed (metres).
fn pad_diameter(board: &PcbBoard, jump: &ViaJump) -> f64 {
    let drill = &jump.drill;
    let measured =
        || board.measure_pad_diameter_m(jump.center, jump.entry_layer, drill.net.as_deref());
    drill
        .pad_diameter_m
        .or_else(measured)
        .unwrap_or(drill.drill_diameter_m + 0.25e-3)
        .max(drill.drill_diameter_m + MIN_PAD_RING_M)
}

/// How far ground probably stays from the centre of a via that has none around it (metres).
fn guessed_antipad_radius(board: &PcbBoard, jump: &ViaJump) -> f64 {
    let barrel_r = 0.5 * jump.drill.drill_diameter_m;
    (0.5 * pad_diameter(board, jump) + 0.20e-3).max(barrel_r + 0.25e-3)
}

impl ViaStep {
    /// The via's centre, or the middle of a pair.
    fn center(&self) -> [f64; 2] {
        let p = self.jump.center;
        let n = self.partner.as_ref().map_or(p, |n| n.center);
        [0.5 * (p[0] + n[0]), 0.5 * (p[1] + n[1])]
    }

    fn pitch_m(&self) -> Option<f64> {
        let (p, n) = (self.jump.center, self.partner.as_ref()?.center);
        Some(hypot2(p[0] - n[0], p[1] - n[1]))
    }

    fn barrels(&self) -> Vec<[f64; 2]> {
        [Some(&self.jump), self.partner.as_ref()].into_iter().flatten().map(|b| b.center).collect()
    }

    /// The ground vias around it that the model takes into account, closest first.
    fn return_vias<'a>(
        &self,
        board: &'a PcbBoard,
        references: &ReferenceNets,
        antipad_radius_m: f64,
        has_slot: bool,
    ) -> Vec<&'a DrillHole> {
        let barrels = self.barrels();
        let is_in_slot = |via: &DrillHole| match barrels.as_slice() {
            &[p, n] if has_slot => point_to_segment_dist(via.center, p, n) < antipad_radius_m + 0.05e-3,
            _ => false,
        };
        let to_barrel = |via: &DrillHole| {
            let distances = barrels.iter().map(|b| hypot2(via.center[0] - b[0], via.center[1] - b[1]));
            distances.fold(f64::INFINITY, f64::min)
        };
        let near = antipad_radius_m + 0.05e-3..=MAX_RETURN_VIA_DISTANCE_M;
        let is_ground = |via: &DrillHole| via.net.as_deref().is_some_and(|net| references.holds(net));
        let mut vias: Vec<&DrillHole> = board
            .drills
            .iter()
            .filter(|via| via.plated && is_ground(via) && near.contains(&to_barrel(via)) && !is_in_slot(via))
            .collect();
        vias.sort_by(|a, b| to_barrel(a).total_cmp(&to_barrel(b)));
        vias.truncate(MAX_RETURN_VIAS_PER_BARREL * barrels.len());
        vias
    }

    /// The return vias of the model: `vias` where they are, relative to the via's centre and turned so
    /// that a pair is along `y`. All have the mean of their sizes. Without any, one for each barrel is
    /// assumed as far away as one still counts. An even ring would have no room for them if a trace is in the way.
    fn return_via_ring(&self, vias: &[&DrillHole], barrel_radius_m: f64) -> ReturnViaRing {
        let (center, barrels) = (self.center(), self.barrels());
        let half_pitch_m = 0.5 * self.pitch_m().unwrap_or(0.0);
        let up = match barrels.as_slice() {
            [p, _] if half_pitch_m > 0.0 => {
                [(p[0] - center[0]) / half_pitch_m, (p[1] - center[1]) / half_pitch_m]
            }
            _ => [0.0, 1.0],
        };
        let mut placed: Vec<(f64, f64)> = vias
            .iter()
            .map(|via| {
                let d = [via.center[0] - center[0], via.center[1] - center[1]];
                (d[0] * up[1] - d[1] * up[0], d[0] * up[0] + d[1] * up[1])
            })
            .collect();
        let mut via_radius_m = DEFAULT_RETURN_VIA_RADIUS_M;
        if placed.is_empty() {
            let y = half_pitch_m + MAX_RETURN_VIA_DISTANCE_M;
            placed.push((0.0, y));
            if barrels.len() > 1 {
                placed.push((0.0, -y));
            }
        } else {
            via_radius_m = vias.iter().map(|via| 0.5 * via.drill_diameter_m).sum::<f64>() / vias.len() as f64;
        }
        let to_barrel = |&(x, y): &(f64, f64)| hypot2(x, y.abs() - half_pitch_m);
        let nearest_m = placed.iter().map(to_barrel).fold(f64::INFINITY, f64::min);
        let furthest_m = placed.iter().map(to_barrel).fold(0.0, f64::max);
        // A large hole beside small ones, or close to the signal
        via_radius_m = via_radius_m.min(0.8 * (nearest_m - barrel_radius_m)).max(0.05e-3);
        let mut apart: Vec<(f64, f64)> = Vec::new();
        for at in placed {
            if apart.iter().all(|q| hypot2(at.0 - q.0, at.1 - q.1) > 2.1 * via_radius_m) {
                apart.push(at);
            }
        }
        ReturnViaRing {
            distance_m: furthest_m,
            via: GroundViaSpec { diameter_m: 2.0 * via_radius_m, shape: ViaShape::Round, span: ViaSpan::Through },
            angles: RingAngles::Placed(apart),
            mirror: false,
        }
    }
}

impl Tracer<'_> {
    /// `step` as measured on the board, and what was assumed for it. `before` is the last cut on the way to it.
    pub fn via_plan(&self, step: &ViaStep, before: Option<&CrossSectionPlan>) -> (ViaJumpPlan, Vec<String>) {
        let (model, return_vias) = self.via_config(step, before);
        let jump = &step.jump;
        let layers = self.ground_around_step(step).into_iter().map(|layer| ViaLayerPlan {
            layer: layer.row,
            is_drilled: layer.is_drilled,
            pad_diameter_m: self.pad_diameter_on(jump, &layer),
            is_plane: model.via.stackup.layers[layer.row].is_plane(),
            ground_radius_m: layer.ground_radius_m,
            is_slot: layer.is_slot,
        });
        let layers: Vec<ViaLayerPlan> = layers.collect();
        let mut caveats = Vec::new();
        let is_other = |layer: &&ViaLayerPlan| {
            layer.is_drilled && layer.is_plane && layer.ground_radius_m.is_some() && layer.is_slot != model.via.has_slots()
        };
        let others: Vec<String> = layers.iter().filter(is_other).map(|layer| format!("L{}", layer.layer)).collect();
        if !others.is_empty() {
            let (is, model) = match model.via.has_slots() {
                true => ("a round antipad for each via", "one slot round both"),
                false => ("one slot round both vias", "a round antipad for each"),
            };
            caveats.push(format!(
                "A pair of vias has {is} on {}. Its model has the same shape on all layers, which is {model}.",
                others.join(", ")
            ));
        }
        if return_vias.is_empty() {
            caveats.push(format!(
                "A via has no ground via within {:.1} mm of it. One was assumed at that distance, so \
                 its impedance is higher than shown.",
                MAX_RETURN_VIA_DISTANCE_M * 1e3
            ));
        }
        if model.via.stackup == self.stackup_at(step, ExtraGround::None) {
            // As it is on the board
        } else if model.via.stackup == self.stackup_at(step, ExtraGround::FarOff) {
            caveats.push(format!(
                "A via has ground within {:.1} mm of it on fewer layers than its model needs. The ground \
                 that is further off is taken to reach it, so its impedance is higher than shown.",
                MAX_ANTIPAD_RADIUS_M * 1e3
            ));
        } else {
            caveats.push(
                "The board has ground on fewer layers than the model of a via needs. Ground beside the traces was \
                 assumed where they meet the via, so its impedance is higher than shown."
                    .to_owned(),
            );
        }
        let plan = ViaJumpPlan {
            distance_m: step.distance_m,
            length_m: step.length_m,
            center: step.center(),
            barrels: step.barrels(),
            via_pitch_m: step.pitch_m(),
            entry_layer: jump.entry_layer,
            exit_layer: jump.exit_layer,
            drill_diameter_m: jump.drill.drill_diameter_m,
            pad_diameter_m: model.via.pad_diameter_m,
            layers,
            return_vias,
            zone_radius_m: self.via_zone(jump).radius_m,
            model,
        };
        (plan, caveats)
    }

    /// Gives the traces that leave `via` the gaps of the cut after it. Until then they have those of the cut before it.
    pub(crate) fn set_gaps_after(&self, via: &mut ViaJumpPlan, after: &CrossSectionPlan) {
        let mut config = via.model.via.clone();
        let pour_gap_m = self.trace_pour_gap(after).map(|gap_m| gap_m.clamp(MIN_POUR_GAP_M, MAX_POUR_GAP_M));
        let is_other = |new: f64, old: f64| (new - old).abs() > 1e-6;
        // The model goes from the top down
        let is_down = via.entry_layer < via.exit_layer;
        if let (ViaTopology::Differential { trace_gap_m, .. }, Some(gap_m)) = (&mut config.topology, after.pair_gap_m)
            && is_other(gap_m, *trace_gap_m)
        {
            let gap_m = gap_m.max(MIN_PAIR_GAP_M);
            let exit = if is_down { gap_m } else { std::mem::replace(trace_gap_m, gap_m) };
            config.exit_trace_gap_m = Some(exit);
        }
        if let Some(gap_m) = pour_gap_m
            && is_other(gap_m, config.pour.trace_gap_m)
        {
            let exit = if is_down { gap_m } else { std::mem::replace(&mut config.pour.trace_gap_m, gap_m) };
            config.pour.exit_trace_gap_m = Some(exit);
        }
        if config.validate().is_ok() || via.model.via.validate().is_err() {
            via.model.via = config;
        }
    }

    /// The pad of the via of `jump` on `layer` (metres), as drawn. Without a drawn one, the layer that the trace leaves
    /// on has that of the entry layer, and the others have none.
    fn pad_diameter_on(&self, jump: &ViaJump, layer: &LayerAtVia) -> Option<f64> {
        let drill_m = jump.drill.drill_diameter_m;
        let of_entry = pad_diameter(self.board, jump);
        if layer.row == jump.entry_layer {
            return Some(of_entry);
        }
        let drawn = self.board.measure_pad_diameter_m(jump.center, layer.row, jump.drill.net.as_deref());
        let drawn = drawn.filter(|&pad_m| layer.is_drilled && pad_m > drill_m);
        drawn.map(|pad_m| pad_m.max(drill_m + MIN_PAD_RING_M)).or(layer.has_traces.then_some(of_entry))
    }

    /// The model of `step`, and the middles of the ground vias in it.
    fn via_config(&self, step: &ViaStep, before: Option<&CrossSectionPlan>) -> (Via25dConfig, Vec<[f64; 2]>) {
        let (board, jump_p) = (self.board, &step.jump);
        let via_pitch_m = step.pitch_m();
        let drill_d = jump_p.drill.drill_diameter_m;
        let barrel_r = 0.5 * drill_d;
        let pad_d = pad_diameter(board, jump_p);

        let trace_gap_m = before.and_then(|cut| cut.pair_gap_m);
        let ground = self.ground_around_step(step);
        let pads: Vec<Option<f64>> = ground.iter().map(|layer| self.pad_diameter_on(jump_p, layer)).collect();
        let largest_pad_m = pads.iter().flatten().copied().fold(pad_d, f64::max);
        let antipads = |beside_traces: bool| {
            let layers = ground.iter().filter(move |l| l.is_drilled && l.has_traces == beside_traces);
            layers.filter_map(|l| l.ground_radius_m)
        };
        // For ground that is only assumed: that of the first plane, else of the pour
        let antipad_r = antipads(false).chain(antipads(true)).next();
        let antipad_r = antipad_r.unwrap_or_else(|| guessed_antipad_radius(board, jump_p));

        let largest_r = antipads(false).fold(antipad_r, f64::max);
        // As on most of the planes, or in the pour of a board without any
        let slots = |beside_traces: bool| -> Vec<bool> {
            let layers = ground.iter().filter(|l| l.is_drilled && l.has_traces == beside_traces);
            layers.filter(|l| l.ground_radius_m.is_some()).map(|l| l.is_slot).collect()
        };
        let of_planes = slots(false);
        let votes = if of_planes.is_empty() { slots(true) } else { of_planes };
        let has_slot = 2 * votes.iter().filter(|&&is_slot| is_slot).count() > votes.len();
        let return_vias = step.return_vias(board, &self.references, largest_r, has_slot);

        let ring = step.return_via_ring(&return_vias, barrel_r);
        let pitch = via_pitch_m.unwrap_or(0.0);
        let board_width_m = (pitch + 2.0 * ring.distance_m + 4.0e-3).max(8.0e-3);
        let mut via_cfg = ViaConfig {
            stackup: self.stackup_at(step, ExtraGround::None),
            entry_layer: jump_p.entry_layer.min(jump_p.exit_layer),
            exit_layer: jump_p.entry_layer.max(jump_p.exit_layer),
            drill_diameter_m: drill_d,
            pad_diameter_m: pad_d,
            antipad_diameter_m: 2.0 * antipad_r.max(barrel_r + 0.10e-3),
            antipad_shape: if has_slot { AntipadShape::Slot } else { AntipadShape::Round },
            port_ohms: self.port_ohms,
            f_max_hz: self.config.f_max_hz,
            board_width_m,
            return_vias: ring,
            topology: match via_pitch_m {
                Some(pitch) => ViaTopology::Differential {
                    via_pitch_m: pitch.max(largest_pad_m + 0.10e-3),
                    trace_gap_m: trace_gap_m.unwrap_or(0.18e-3).max(MIN_PAIR_GAP_M),
                },
                None => ViaTopology::SingleEnded,
            },
            ..Default::default()
        };
        // The model goes from the top down
        let mut widths = [step.entry_width_m, step.exit_width_m];
        if jump_p.entry_layer > jump_p.exit_layer {
            widths.reverse();
        }
        if let Some(width_m) = widths[0].or(widths[1]) {
            via_cfg.trace_width = TraceWidth::FixedM(width_m);
            via_cfg.exit_trace_width = Some(TraceWidth::FixedM(widths[1].unwrap_or(width_m)));
        }
        for (layer, pad_m) in ground.iter().zip(pads).filter(|(layer, _)| layer.is_drilled) {
            let pad_r = 0.5 * pad_m.unwrap_or(pad_d);
            let radius_m = match (layer.has_traces, layer.ground_radius_m) {
                (false, None) => None,
                (false, Some(radius_m)) => Some(radius_m.max(barrel_r + 0.10e-3)),
                (true, Some(radius_m)) => Some(radius_m.max(pad_r + MIN_POUR_GAP_M)),
                (true, None) => Some(pad_r + POUR_PAD_GAP_M),
            };
            let has_unused_pad = !layer.has_traces && pad_m.is_some();
            via_cfg.edit_layer(layer.row, |own| {
                own.antipad_diameter_m = radius_m.map(|radius_m| 2.0 * radius_m);
                own.pad = has_unused_pad.then_some(true);
                own.pad_diameter_m = pad_m.filter(|pad_m| (pad_m - pad_d).abs() > 1e-9);
            });
        }
        if let Some(gap_m) = before.and_then(|cut| self.trace_pour_gap(cut)) {
            via_cfg.pour.trace_gap_m = gap_m.clamp(MIN_POUR_GAP_M, MAX_POUR_GAP_M);
        }
        set_drill(&mut via_cfg, &jump_p.drill);
        // A ground via that is too close to a slot can still be clear of round antipads
        let round = ViaConfig { antipad_shape: AntipadShape::Round, ..via_cfg.clone() };
        if via_cfg.validate().is_err() && round.validate().is_ok() {
            via_cfg = round;
        }
        // The model needs two layers of ground
        for extra in [ExtraGround::FarOff, ExtraGround::BesideTraces] {
            if via_cfg.validate().is_ok() {
                break;
            }
            via_cfg.stackup = self.stackup_at(step, extra);
        }
        (Via25dConfig::from_via(via_cfg), return_vias.iter().map(|via| via.center).collect())
    }
}

/// Sets which layers `via` is drilled between, and what is drilled out of it again.
fn set_drill(via: &mut ViaConfig, drill: &DrillHole) {
    let (top, bottom) = (drill.start_layer.min(drill.end_layer), drill.start_layer.max(drill.end_layer));
    if via.span_indices(ViaSpan::Layers { top, bottom }).is_none() {
        return;
    }
    if via.span_indices(ViaSpan::Through) != Some((top, bottom)) {
        via.drill = ViaSpan::Layers { top, bottom };
    }

    let is_copper = |&row: &usize| via.stackup.layers.get(row).is_some_and(|layer| layer.is_copper());
    let (Some(stop), Some(z)) = (drill.backdrill_to_layer.filter(is_copper), via.layer_z_spans()) else {
        return;
    };
    // The barrel stays down to the layer where the backdrill stops, and a little past it
    let mut backdrill = Backdrill::for_drill(via.drill_diameter_m);
    let (entry, exit) = (via.entry_layer, via.exit_layer);
    if stop >= exit {
        backdrill.residual_stub_m += z[exit].0 - z[stop].0;
        if backdrill.residual_stub_m < z[exit].0 - z[bottom].0 {
            via.backdrill_bottom = Some(backdrill);
        }
    } else if stop <= entry {
        backdrill.residual_stub_m += z[stop].1 - z[entry].1;
        if backdrill.residual_stub_m < z[top].1 - z[entry].1 {
            via.backdrill_top = Some(backdrill);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        CopperFeature, CrossSectionConfig, TracePlan, TraceSetup, analyze_trace_differential, analyze_trace_single_ended,
    };

    fn is_near(value: f64, expected: f64) -> bool {
        (value - expected).abs() <= 1e-6
    }

    fn step(jump: ViaJump, partner: Option<ViaJump>) -> ViaStep {
        ViaStep { jump, partner, distance_m: 0.0, length_m: 0.0, entry_width_m: None, exit_width_m: None }
    }

    /// In1 also has a trace somewhere else, and In2 is a supply.
    #[test]
    fn a_layer_is_a_plane_to_the_vias_that_have_ground_around_them() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        for layer in &mut board.layers {
            let (is_in1, is_in2) = (layer.stackup_row == 2, layer.stackup_row == 4);
            if is_in1 {
                layer.features.push(CopperFeature::trace_segment([0.0, 7.0e-3], [2.0e-3, 7.0e-3], 0.2e-3, "OTHER"));
            }
            if let StackupLayerKind::Copper { content, .. } = &mut board.stackup.layers[layer.stackup_row].kind {
                *content = CopperContent::SIGNAL_AND_GROUND;
            }
            for feat in layer.features.iter_mut().filter(|f| is_in2 && f.net.is_some()) {
                feat.net = Some("+3V3".into());
            }
        }
        assert_eq!(board.reference_nets(), ["+3V3", "GND"]);
        let contents = |board: &PcbBoard, reference_nets: Option<Vec<String>>| {
            let config = CrossSectionConfig { reference_nets, ..Default::default() };
            let setup = TraceSetup::single_ended(board, "SIG1", &config).unwrap();
            let step = step(setup.via_jumps().next().unwrap().clone(), None);
            let stackup = Tracer::new(board, &setup).unwrap().stackup_at(&step, ExtraGround::None);
            [0, 2, 4, 6].map(|row| stackup.layers[row].copper_content().unwrap())
        };
        let (signal, plane) = (CopperContent::SIGNAL, CopperContent::GROUND);
        assert_eq!(contents(&board, None), [signal, plane, plane, signal]);
        assert_eq!(contents(&board, Some(vec!["GND".into()])), [signal, plane, signal, signal]);

        let hole = CopperFeature::clear_circle([12.0e-3, 2.0e-3], 3.0e-3);
        board.layers[1].features.push(hole);
        assert_eq!(contents(&board, None), [signal, signal, plane, signal]);
    }

    /// The model of a via needs two layers of ground. With one, the rest of the trace still has its impedance.
    #[test]
    fn a_via_on_a_board_with_one_ground_layer_is_solved() {
        let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
        for (mut board, is_pair) in
            [(PcbBoard::demo_4layer_single_ended(), false), (PcbBoard::demo_4layer_differential(), true)]
        {
            board.layers.iter_mut().find(|layer| layer.stackup_row == 4).unwrap().features.clear();
            let results = if is_pair {
                let nets: Vec<String> = board.net_names().into_iter().filter(|net| net != "GND").collect();
                analyze_trace_differential(&board, &nets[0], &nets[1], &cfg).unwrap()
            } else {
                analyze_trace_single_ended(&board, "SIG1", &cfg).unwrap()
            };
            assert_eq!(results.via_jumps.len(), 1);
            assert!((20.0..150.0).contains(&results.via_jumps[0].z0_ohms), "{}", results.via_jumps[0].z0_ohms);
            assert!(results.caveats.iter().any(|c| c.contains("Ground beside the traces was assumed")));
        }
    }

    /// Ground poured on the top layer, 0.7 mm from the via's centre and 0.2 mm from the 0.34 mm trace.
    #[test]
    fn the_via_model_gets_the_clearances_of_the_pour() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        if let StackupLayerKind::Copper { content, .. } = &mut board.stackup.layers[0].kind {
            *content = CopperContent::SIGNAL_AND_GROUND;
        }
        let mm = |x: f64, y: f64| [x * 1e-3, y * 1e-3];
        let mut top = vec![
            CopperFeature::rect_pour(mm(-4.0, -6.0), mm(24.0, 8.0), "GND"),
            CopperFeature::clear_rect(mm(-1.0, -0.37), mm(7.0, 0.37)),
            CopperFeature::clear_rect(mm(5.5, -0.37), mm(8.5, 2.37)),
            CopperFeature::clear_rect(mm(8.0, 1.63), mm(12.0, 2.37)),
            CopperFeature::clear_circle(mm(12.0, 2.0), 0.7e-3),
        ];
        top.append(&mut board.layers[0].features);
        board.layers[0].features = top;
        let references = ReferenceNets::new(&board, &CrossSectionConfig::default());
        assert!(board.measure_ground_radius_m(mm(12.0, 2.0), 0, &["SIG1"], &references).is_some());

        let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
        let plan = TracePlan::single_ended(Arc::new(board), "SIG1", &cfg).unwrap();
        let via = plan.via_jumps().next().unwrap();
        let model = &via.model.via;
        assert!(is_near(model.antipad_radius_at(0), 0.7e-3), "{model:?}");
        assert!(is_near(model.pour.trace_gap_m, 0.2e-3), "{model:?}");
        assert_eq!(model.pour.exit_trace_gap_m, None, "there is no pour at the exit");
        assert!(is_near(via.zone_radius_m, 0.7e-3));
    }

    /// The pour is 0.2 mm from the trace before the via and 0.3 mm from the one after it, whichever of them is on top.
    #[test]
    fn the_traces_before_and_after_a_via_keep_their_own_gaps() {
        let mm = |x: f64, y: f64| [x * 1e-3, y * 1e-3];
        for starts_on_top in [true, false] {
            let mut board = PcbBoard::demo_4layer_single_ended();
            for (row, y, clear, gap_mm) in [(0, 0.0, [-1.0, 7.0], 0.2), (6, 2.0, [12.0, 21.0], 0.3)] {
                if let StackupLayerKind::Copper { content, .. } = &mut board.stackup.layers[row].kind {
                    *content = CopperContent::SIGNAL_AND_GROUND;
                }
                let half = 0.17 + gap_mm;
                let layer = board.layers.iter_mut().find(|layer| layer.stackup_row == row).unwrap();
                let mut features = vec![
                    CopperFeature::rect_pour(mm(-4.0, -6.0), mm(24.0, 8.0), "GND"),
                    CopperFeature::clear_rect(mm(clear[0], y - half), mm(clear[1], y + half)),
                    CopperFeature::clear_circle(mm(12.0, 2.0), 0.7e-3),
                ];
                if row == 0 {
                    features.push(CopperFeature::clear_rect(mm(5.5, -half), mm(8.5, 2.0 + half)));
                    features.push(CopperFeature::clear_rect(mm(8.0, 2.0 - half), mm(12.0, 2.0 + half)));
                }
                features.append(&mut layer.features);
                layer.features = features;
            }
            if !starts_on_top {
                let last = board.layers.len() - 1;
                let bottom = std::mem::take(&mut board.layers[last].features);
                board.layers[last].features = std::mem::replace(&mut board.layers[0].features, bottom);
                for port in &mut board.ports {
                    if let crate::PortSpec::SingleEnded { layer, .. } = port {
                        *layer = 6 - *layer;
                    }
                }
            }
            let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
            let plan = TracePlan::single_ended(Arc::new(board), "SIG1", &cfg).unwrap();
            let via = plan.via_jumps().next().unwrap();
            assert_eq!(via.entry_layer < via.exit_layer, starts_on_top);
            let gaps = via_design::FeedEnd::ALL.map(|end| via.model.via.coplanar_gap_at(end).unwrap());
            let expected = if starts_on_top { [0.2e-3, 0.3e-3] } else { [0.3e-3, 0.2e-3] };
            assert!(is_near(gaps[0], expected[0]) && is_near(gaps[1], expected[1]), "{starts_on_top}: {gaps:?}");
        }
    }

    /// The hole in In1 is larger, and only In2 has an unused pad, which is smaller. The pad at the exit is larger.
    #[test]
    fn the_via_model_gets_the_antipad_and_the_pad_of_each_layer() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        let center = [12.0e-3, 2.0e-3];
        let add = |board: &mut PcbBoard, row: usize, feature: CopperFeature| {
            board.layers.iter_mut().find(|layer| layer.stackup_row == row).unwrap().features.push(feature);
        };
        add(&mut board, 2, CopperFeature::clear_circle(center, 0.9e-3));
        add(&mut board, 4, CopperFeature::round_pad(center, 0.45e-3, Some("SIG1".into())));
        add(&mut board, 6, CopperFeature::round_pad(center, 0.7e-3, Some("SIG1".into())));
        let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
        let plan = TracePlan::single_ended(Arc::new(board), "SIG1", &cfg).unwrap();
        let via = plan.via_jumps().next().unwrap();
        let model = &via.model.via;
        assert!(is_near(model.antipad_radius_at(2), 0.9e-3) && is_near(model.antipad_radius_at(4), 0.55e-3), "{model:?}");
        assert_eq!([0, 2, 4, 6].map(|row| model.has_pad(row)), [true, false, true, true]);
        let pads = [0, 4, 6].map(|row| model.pad_diameter_at(row));
        assert!(pads.iter().zip([0.6e-3, 0.45e-3, 0.7e-3]).all(|(d, drawn)| is_near(*d, drawn)), "{pads:?}");
        assert_eq!([0, 6].map(|row| model.has_own_pad_size(row)), [false, true]);
        let planned: Vec<_> = via.layers.iter().map(|layer| layer.pad_diameter_m).collect();
        assert_eq!(planned, [Some(pads[0]), None, Some(pads[1]), Some(pads[2])]);
        model.validate().unwrap();
        assert!(is_near(via.zone_radius_m, 0.9e-3));
    }

    /// Both vias have one model, so an opening around one of them counts half.
    #[test]
    fn the_model_of_a_pair_has_the_mean_of_both_antipads() {
        let mut board = PcbBoard::demo_4layer_differential();
        let at_n = CopperFeature::clear_circle([10.0e-3, -0.4e-3], 0.9e-3);
        board.layers.iter_mut().find(|layer| layer.stackup_row == 2).unwrap().features.push(at_n);
        let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
        let plan = TracePlan::differential(Arc::new(board), "USB_DP", "USB_DN", &cfg).unwrap();
        let model = &plan.via_jumps().next().unwrap().model.via;
        let [changed, other] = [2, 4].map(|row| model.antipad_radius_at(row));
        assert!(is_near(other, 0.5e-3) && (0.6e-3..0.9e-3).contains(&changed), "{changed} {other}");
    }

    /// One slot round both vias, as wide as the round antipads of the demo board, on the planes in `slots`. The ground
    /// vias are beside the middle of the slot and clear of both circles, or further off.
    #[test]
    fn a_pair_with_slots_on_most_planes_gets_them_in_its_model() {
        let (p, n) = ([10.0e-3, 0.4e-3], [10.0e-3, -0.4e-3]);
        for (slots, is_slot) in [(vec![], false), (vec![2], false), (vec![2, 4], true)] {
            let mut board = PcbBoard::demo_4layer_differential();
            for layer in board.layers.iter_mut().filter(|layer| slots.contains(&layer.stackup_row)) {
                let mut slot = CopperFeature::trace_segment(p, n, 1.0e-3, "");
                (slot.polarity, slot.net) = (crate::Polarity::Clear, None);
                layer.features.push(slot);
            }
            let ground_via = board.drills.iter().find(|via| via.net.as_deref() == Some("GND")).unwrap().clone();
            board.drills.push(DrillHole { center: [10.0e-3 + 0.52e-3, 0.0], ..ground_via });
            let references = ReferenceNets::new(&board, &CrossSectionConfig::default());
            let opening = |row| board.measure_opening_between_m([p, n], row, &["USB_DP", "USB_DN"], &references).unwrap();
            for row in [2, 4] {
                // Halfway, the circles are 0.6 mm wide, and a little more beside it
                let expected = if slots.contains(&row) { 0.5e-3 } else { 0.3e-3 };
                assert!(is_near(opening(row), expected), "L{row}: {}", opening(row));
            }

            let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
            let plan = TracePlan::differential(Arc::new(board), "USB_DP", "USB_DN", &cfg).unwrap();
            let via = plan.via_jumps().next().unwrap();
            assert_eq!(via.model.via.has_slots(), is_slot, "{slots:?}");
            assert!(is_near(via.model.via.antipad_radius_at(2), 0.5e-3));
            let seen: Vec<usize> = via.layers.iter().filter(|layer| layer.is_slot).map(|layer| layer.layer).collect();
            assert_eq!(seen, slots);
            let is_close = |at: &[f64; 2]| (at[0] - 10.52e-3).abs() < 1e-9 && at[1].abs() < 1e-9;
            assert_eq!(via.return_vias.iter().any(is_close), !is_slot, "{slots:?}");
            let is_mixed = plan.caveats.iter().any(|c| c.contains("one slot round both vias on L2"));
            assert_eq!(is_mixed, slots.len() == 1, "{:?}", plan.caveats);
        }
    }

    #[test]
    fn return_vias_are_modelled_where_they_are() {
        let hole = |x: f64, y: f64, drill_diameter_m: f64| DrillHole {
            center: [x * 1e-3, y * 1e-3],
            drill_diameter_m,
            ..PcbBoard::demo_4layer_single_ended().drills[0].clone()
        };
        let jump = |x: f64, y: f64| {
            let drill = hole(x, y, 0.3e-3);
            ViaJump { center: drill.center, drill, entry_layer: 0, exit_layer: 6 }
        };
        let placed = |ring: &ReturnViaRing| match &ring.angles {
            RingAngles::Placed(at) => at.iter().map(|(x, y)| [x * 1e3, y * 1e3]).collect::<Vec<_>>(),
            other => panic!("{other:?}"),
        };
        let near = |a: [f64; 2], b: [f64; 2]| hypot2(a[0] - b[0], a[1] - b[1]) < 1e-6;

        // A pair along x on the board is along y in the model, with distances and sides kept
        let pair = step(jump(1.0, 0.0), Some(jump(-1.0, 0.0)));
        let (beside_p, off_axis) = (hole(2.0, 0.0, 0.3e-3), hole(-1.0, 1.5, 0.5e-3));
        let ring = pair.return_via_ring(&[&beside_p, &off_axis], 0.15e-3);
        let at = placed(&ring);
        assert!(near(at[0], [0.0, 2.0]) && near(at[1], [-1.5, -1.0]), "{at:?}");
        assert!((ring.via.radius_m() - 0.2e-3).abs() < 1e-9, "the mean size");

        let single = step(jump(1.0, 0.0), None);
        assert!(near(placed(&single.return_via_ring(&[&beside_p], 0.15e-3))[0], [1.0, 0.0]));
        let assumed = placed(&single.return_via_ring(&[], 0.15e-3));
        assert!(near(assumed[0], [0.0, MAX_RETURN_VIA_DISTANCE_M * 1e3]) && assumed.len() == 1);
    }
}
