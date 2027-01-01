//! Exact perpendicular 2D cross-section slicing from [`PcbBoard`] into [`electrostatic_2d`].
//!
//! At any point `(x, y)` and unit normal `(nx, ny)` across a trace, [`build_cross_section_scene`]
//! intersects the cut line analytically with every copper layer's exact 2D vector features
//! (`Dark`/`Clear` painter's stack), combines the resulting 1D copper intervals with
//! [`PcbBoard::stackup`], and builds a [`ContinuousScene2d`] + [`Mesher2d`] ready for
//! [`electrostatic_2d::solve_tem`].
//!
//! @design(analysis/trace_impedance#cut-across-the-trace)

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use electrostatic_2d::{
    Aabb2d, Axis2d, ContinuousScene2d, CoordSystem2d, DiscreteScene2d, Material2d, MeshReport2d,
    Mesher2d, NetId, OuterBoundary, Shape2d, Solution2d, Solve2d, SolveJob, SolveOutput,
};
use pcb_stackup::{DielectricKind, StackupLayerKind};
use rf_math::C0_SI;

use crate::{
    board::PcbBoard,
    error::PcbImportError,
    geometry::{CutInterval, FeatureRole, hypot2, intersect_layer_cut, intersect_trace_cut},
    reference::ReferenceNets,
};

/// Settings controlling 2D cross-section slicing, meshing, and full-path impedance profiling.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossSectionConfig {
    /// The furthest that a cut reaches to each side (metres). Where the plane has a gap, the return current runs far
    /// beside the trace, and a narrow window reads too high. The default is within 1 % for a gap that is 4 mm wide.
    /// With ground right above or below the trace, a cut is narrower.
    pub half_width_m: f64,
    /// Cell size near signal traces in the 2D electrostatic mesh (metres). It is 8 times finer at the
    /// corners of the copper, where the field peaks.
    pub resolution_m: f64,
    /// Maximum graded cell size far from signal traces (metres).
    pub max_cell_m: f64,
    /// Air padding above the top layer and below the bottom layer (metres). The field stops at its edge,
    /// so a few times the height of the trace over its plane is needed, or the impedance reads too high: with
    /// 0.8 mm by 3 % for a trace 0.48 mm above its plane, and by 7 % over a gap.
    pub air_margin_m: f64,
    /// Longitudinal sampling step along each trace span (metres).
    pub sample_step_m: f64,
    /// Reference / target impedance for S-parameters and TDR (ohms).
    /// Defaults to `50.0` for single-ended and `100.0` for differential when `None`.
    pub target_z0_ohms: Option<f64>,
    /// Upper frequency bound for broadband S-parameters and Gaussian TDR pulse (Hz).
    pub f_max_hz: f64,
    /// Where the trace starts and ends: pins such as `U4.29`, or parts such as `U4`. For a pair, the
    /// second trace is between the same parts. `None` picks them, see [`extract_trace_path`].
    ///
    /// [`extract_trace_path`]: crate::extract_trace_path
    pub ends: Option<[String; 2]>,
    /// Only this stretch, from where to where along the traces of the path (metres). Vias add nothing to
    /// this distance. For a pair, it is measured along the first trace. `None` takes it all.
    pub range_m: Option<[f64; 2]>,
    /// The nets that count as ground, for the cross-sections and as return vias. `None` takes those of
    /// [`PcbBoard::reference_nets`]. Other nets with a plane float, see [`ReferenceNets`].
    pub reference_nets: Option<Vec<String>>,
    /// Counts branches as open stubs, and the pads on the way as capacitance. Without it, the profile is that
    /// of the traces alone.
    pub branches: bool,
}

/// How far beyond the traces a cut goes if the next copper layer is ground: in heights of the trace over that ground,
/// and at least so far (metres). That is within 0.2 % of a wide cut for heights of 0.1 to 0.48 mm. The fields of the
/// two traces of a pair cancel a little way off, those of a single trace go on: with 5 heights, it reads 1 to 3 % high.
const PAIR_REACH: (f64, f64) = (5.0, 1.0e-3);
const SINGLE_REACH: (f64, f64) = (10.0, 3.0e-3);

impl Default for CrossSectionConfig {
    fn default() -> Self {
        Self {
            half_width_m: 6.0e-3,
            resolution_m: 0.025e-3,
            max_cell_m: 0.25e-3,
            air_margin_m: 3.0e-3,
            sample_step_m: 0.5e-3,
            target_z0_ohms: None,
            f_max_hz: 20.0e9,
            ends: None,
            range_m: None,
            reference_nets: None,
            branches: true,
        }
    }
}

/// Electrical result of solving one perpendicular 2D cross-section slice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SliceResult {
    /// Distance along the trace path from Port 1 (metres).
    pub distance_m: f64,
    /// Board `(x, y)` cut centre (metres).
    pub pos: [f64; 2],
    /// Unit cut direction `(nx, ny)` perpendicular to the trace.
    pub cut_dir: [f64; 2],
    /// Copper stackup row of the signal trace(s).
    pub layer: usize,
    /// Single-ended characteristic impedance `Z0` (ohms), when single-ended.
    pub z0_ohms: Option<f64>,
    /// Differential impedance `Z_diff = 2 * Z_odd` (ohms), when differential.
    pub z_diff_ohms: Option<f64>,
    /// Common-mode impedance `Z_common = Z_even / 2` (ohms), when differential.
    pub z_common_ohms: Option<f64>,
    /// Effective permittivity (`eps_eff` single-ended, or odd-mode `eps_eff` differential).
    pub eps_eff: f64,
    /// Phase velocity `c0 / sqrt(eps_eff)` (m/s).
    pub vp_m_s: f64,
    /// Measured width of the signal conductor(s) in this cut (metres).
    pub trace_width_m: f64,
    /// Edge-to-edge gap between differential traces (metres), if differential.
    pub pair_gap_m: Option<f64>,
    /// How far the cut reaches to each side (metres).
    pub half_width_m: f64,
    /// The net that stands in for ground here, though it is none: see [`BorrowedGround`].
    ///
    /// [`BorrowedGround`]: crate::BorrowedGround
    pub borrowed_ground: Option<String>,
    /// Length of trace that this cut stands for (metres), or 0 for a cut on its own. It reaches to
    /// where the cross-section changes, so the cut isn't always in the middle.
    pub length_m: f64,
}

impl SliceResult {
    /// Primary impedance (`z_diff_ohms` for differential, `z0_ohms` for single-ended).
    pub fn primary_z_ohms(&self) -> f64 {
        self.z_diff_ohms.or(self.z0_ohms).unwrap_or(50.0)
    }
}

/// Which signal net(s) to excite in a 2D cross-section cut.
#[derive(Clone, Copy, Debug)]
pub enum SignalNets<'a> {
    Single(&'a str),
    Differential { pos: &'a str, neg: &'a str },
}

impl<'a> SignalNets<'a> {
    fn names(self) -> impl Iterator<Item = &'a str> {
        let (first, second) = match self {
            Self::Single(net) => (net, None),
            Self::Differential { pos, neg } => (pos, Some(neg)),
        };
        std::iter::once(first).chain(second)
    }
}

/// Quantised cross-section signature for caching identical slices along uniform trace segments.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SliceSignature {
    layer: usize,
    half_width_um: i64,
    /// `(stackup_row, role_tag, u0_um, u1_um)` per copper interval across all layers.
    intervals: Vec<(usize, u8, i64, i64)>,
}

/// A piece of copper in a cut across a trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CutCopper {
    /// Stackup row.
    pub layer: usize,
    pub net: Option<String>,
    pub role: FeatureRole,
    pub part: CopperPart,
    /// Where it starts and ends along the cut, from its middle (metres).
    pub across_m: [f64; 2],
}

/// What a [`CutCopper`] is to the trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CopperPart {
    /// The trace, or the positive one of a pair.
    Signal,
    /// The negative one of a pair.
    Partner,
    /// Carries the return current, at 0 V.
    Ground,
    /// A plane that doesn't count as ground, without a net charge.
    Floating,
    /// At 0 V like ground: traces of other nets, and other legs of the same one.
    Other,
}

/// The rows of the closest of `copper` that is ground straight above and below the middle of each trace.
fn closest_ground(copper: &[CutCopper], signal_layer: usize) -> [Option<usize>; 2] {
    let is_signal = |c: &&CutCopper| matches!(c.part, CopperPart::Signal | CopperPart::Partner);
    let middles: Vec<f64> = copper.iter().filter(is_signal).map(|c| 0.5 * (c.across_m[0] + c.across_m[1])).collect();
    let is_ground = |row: usize| {
        middles.iter().all(|middle| {
            let mut on_row = copper.iter().filter(|c| c.layer == row && c.part == CopperPart::Ground);
            on_row.any(|c| (c.across_m[0]..=c.across_m[1]).contains(middle))
        })
    };
    let last = copper.iter().map(|c| c.layer).max().unwrap_or(signal_layer);
    [(0..signal_layer).rev().find(|&row| is_ground(row)), (signal_layer + 1..=last).find(|&row| is_ground(row))]
}

/// The net of the copper closest to a single trace, if that is another signal, and no ground is straight above or
/// below. `spans` are the heights of the stackup rows.
fn borrowed_ground(copper: &[CutCopper], signal_layer: usize, spans: &[(f64, f64)]) -> Option<String> {
    let is_pair = copper.iter().any(|c| c.part == CopperPart::Partner);
    if is_pair || closest_ground(copper, signal_layer) != [None; 2] {
        return None;
    }
    let line = copper.iter().find(|c| c.part == CopperPart::Signal)?;
    let away_m = |c: &CutCopper| {
        let beside = (c.across_m[0] - line.across_m[1]).max(line.across_m[0] - c.across_m[1]).max(0.0);
        let [a, b] = [spans[c.layer], spans[line.layer]];
        hypot2(beside, (a.0 - b.1).max(b.0 - a.1).max(0.0))
    };
    let held = copper.iter().filter(|c| match c.part {
        CopperPart::Ground => true,
        CopperPart::Other => c.net != line.net,
        _ => false,
    });
    let closest = held.min_by(|a, b| away_m(a).total_cmp(&away_m(b)))?;
    closest.net.clone().filter(|_| closest.part == CopperPart::Other)
}

/// Whether one of `copper` is the line that is solved, and not another leg of the net or of its partner.
///
/// The net may come back beside itself, as in a serpentine. Only the leg at the cut's centre is that line: the wave is
/// elsewhere on the others, so they are held at 0 V like the traces of other nets.
fn is_line(copper: &[CutInterval], index: usize, net: &str) -> bool {
    let beside = |iv: &CutInterval| iv.u0.max(-iv.u1).max(0.0);
    let legs = copper.iter().enumerate().filter(|(_, iv)| iv.net.as_deref() == Some(net));
    legs.min_by(|a, b| beside(a.1).total_cmp(&beside(b.1))).is_some_and(|(i, _)| i == index)
}

/// How far a cut has to reach to each side of its centre (metres), from all the copper within
/// [`CrossSectionConfig::half_width_m`]. The field stays near the traces if the next copper layer above or below is
/// ground all the way across them.
fn needed_half_width_m(
    board: &PcbBoard,
    references: &ReferenceNets,
    copper: &[(usize, Vec<CutInterval>)],
    signal_layer: usize,
    signal_nets: SignalNets<'_>,
    widest_m: f64,
) -> f64 {
    let Some((_, on_layer)) = copper.iter().find(|(row, _)| *row == signal_layer) else {
        return widest_m;
    };
    let lines = on_layer.iter().enumerate().filter(|(i, _)| signal_nets.names().any(|net| is_line(on_layer, *i, net)));
    let [low, high] = lines.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], (_, iv)| {
        [low.min(iv.u0), high.max(iv.u1)]
    });
    let is_ground_across = |row: usize| {
        let on_row = copper.iter().filter(|(r, _)| *r == row).flat_map(|(_, intervals)| intervals);
        let mut ground: Vec<[f64; 2]> =
            on_row.filter(|iv| references.holds_copper(iv.net.as_deref(), iv.role)).map(|iv| [iv.u0, iv.u1]).collect();
        ground.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut up_to = low;
        for [from, to] in ground {
            if from <= up_to + 1.0e-6 {
                up_to = up_to.max(to);
            }
        }
        up_to >= high - 1.0e-6
    };
    let rows = || copper.iter().map(|(row, _)| *row);
    let next = [rows().filter(|&row| row < signal_layer).max(), rows().filter(|&row| row > signal_layer).min()];
    let spans = board.stackup.z_spans_from_bottom();
    let apart = |row: usize| {
        let [a, b] = [spans[row], spans[signal_layer]];
        (a.0 - b.1).max(b.0 - a.1)
    };
    let heights = next.into_iter().flatten().filter(|&row| is_ground_across(row)).map(apart);
    let Some(height_m) = heights.min_by(f64::total_cmp) else {
        return widest_m;
    };
    let (in_heights, least_m) = match signal_nets {
        SignalNets::Single(_) => SINGLE_REACH,
        SignalNets::Differential { .. } => PAIR_REACH,
    };
    let needed_m = high.max(-low) + (in_heights * height_m).max(least_m);
    // In steps, so that rounding makes no difference between cuts that look the same
    const STEP_M: f64 = 0.1e-3;
    ((needed_m / STEP_M - 1.0e-3).ceil() * STEP_M).min(widest_m)
}

/// Where a piece of copper starts or ends, as far as it matters to the impedance: far from the traces, which are
/// within `reach_m` of the centre, in steps of 50 µm.
fn edge_key(at_m: f64, reach_m: f64) -> i64 {
    const NEAR_M: f64 = 0.5e-3;
    let step = if at_m.abs() < reach_m + NEAR_M { 1.0 } else { 50.0 };
    ((at_m * 1e6 / step).round() * step) as i64
}

/// Builds a [`ContinuousScene2d`] and [`Mesher2d`] for a single perpendicular 2D cross-section
/// cut across `board` at `center` along `cut_dir` (unit vector).
pub fn build_cross_section_scene(
    board: &PcbBoard,
    center: [f64; 2],
    cut_dir: [f64; 2],
    signal_layer: usize,
    signal_nets: SignalNets<'_>,
    config: &CrossSectionConfig,
) -> Result<(ContinuousScene2d, Mesher2d, SliceLayout), PcbImportError> {
    build_scene(board, center, cut_dir, signal_layer, signal_nets, config, false)
}

/// [`build_cross_section_scene`]. With `is_widest`, it always reaches as far as `config` lets it.
fn build_scene(
    board: &PcbBoard,
    center: [f64; 2],
    cut_dir: [f64; 2],
    signal_layer: usize,
    signal_nets: SignalNets<'_>,
    config: &CrossSectionConfig,
    is_widest: bool,
) -> Result<(ContinuousScene2d, Mesher2d, SliceLayout), PcbImportError> {
    let dir_len = (cut_dir[0] * cut_dir[0] + cut_dir[1] * cut_dir[1]).sqrt();
    if dir_len <= 1e-12 {
        return Err(PcbImportError::InvalidBoard(
            "cut_dir must be a non-zero vector".into(),
        ));
    }
    let dir = [cut_dir[0] / dir_len, cut_dir[1] / dir_len];
    let references = ReferenceNets::new(board, config);
    let is_signal_net = |net: &str| match signal_nets {
        SignalNets::Single(name) => net == name,
        SignalNets::Differential { pos, neg } => net == pos || net == neg,
    };
    let widest_m = config.half_width_m;
    let mut on_layers: Vec<(usize, Vec<CutInterval>)> = Vec::with_capacity(board.layers.len());
    for layer in &board.layers {
        let copper = if layer.stackup_row == signal_layer {
            let nets: Vec<&str> = signal_nets.names().collect();
            intersect_trace_cut(&layer.features, center, dir, widest_m, &nets)
        } else {
            intersect_layer_cut(&layer.features, center, dir, widest_m)
        };
        on_layers.push((layer.stackup_row, copper));
    }
    let hw = if is_widest {
        widest_m
    } else {
        needed_half_width_m(board, &references, &on_layers, signal_layer, signal_nets, widest_m)
    };
    for (_, copper) in &mut on_layers {
        copper.retain(|iv| iv.u1 > -hw + 1.0e-9 && iv.u0 < hw - 1.0e-9);
        for iv in copper {
            (iv.u0, iv.u1) = (iv.u0.max(-hw), iv.u1.min(hw));
        }
    }
    let z_spans = board.stackup.z_spans_from_bottom();
    let total_h = board.stackup.total_thickness_m();

    let mut scene = ContinuousScene2d::new(CoordSystem2d::Cartesian);
    let mut stripe = 0usize;

    // 1. Add all dielectric layers from PcbStackup across [-hw, +hw], also beside the copper.
    let filled_spans = board.stackup.filled_z_spans_from_bottom();
    for (idx, layer) in board.stackup.layers.iter().enumerate() {
        if let StackupLayerKind::Dielectric {
            epsilon_r, kind, ..
        } = &layer.kind
        {
            let (z0, z1) = filled_spans[idx];
            if z1 - z0 <= 1e-12 {
                continue;
            }
            let color = match kind {
                DielectricKind::Dielectric if stripe.is_multiple_of(2) => [0.16, 0.45, 0.24, 0.55],
                DielectricKind::Dielectric => [0.22, 0.54, 0.30, 0.50],
                DielectricKind::SolderMask => [0.10, 0.52, 0.42, 0.45],
            };
            stripe += 1;
            let mat = Material2d::dielectric(layer.name.clone(), f64::from(*epsilon_r), color);
            let id = scene.add_dielectric(mat, Shape2d::rect([-hw, z0], [hw, z1]));
            scene.label(id, format!("diel_{idx}"));
        }
    }

    // 2. Define conductor nets.
    let gnd_net = scene.add_net("gnd");
    let (net_p_id, net_n_id) = match signal_nets {
        SignalNets::Single(name) => (scene.add_net(name), None),
        SignalNets::Differential { pos, neg } => (scene.add_net(pos), Some(scene.add_net(neg))),
    };

    // 3. Intersect every copper layer with the cut line and place exact copper rects/segments.
    let mut sig_p_ivs: Vec<CutInterval> = Vec::new();
    let mut sig_n_ivs: Vec<CutInterval> = Vec::new();
    let mut tags: Vec<u8> = Vec::new();
    let mut has_ground = false;
    let mut floating: Vec<(String, NetId)> = Vec::new();
    let mut references_seen: Vec<String> = Vec::new();
    let mut copper: Vec<CutCopper> = Vec::new();

    let mut refine_lo = f64::INFINITY;
    let mut refine_hi = f64::NEG_INFINITY;

    for (row, ivs) in &on_layers {
        let row = *row;
        let (z0, z1) = z_spans[row];
        let is_line = |k: usize, net: &str| is_line(ivs, k, net);
        for (k, iv) in ivs.iter().enumerate() {
            let mut held = |scene: &mut ContinuousScene2d| {
                if let Some(net) = iv.net.as_deref().filter(|net| !is_signal_net(net)) {
                    if references.floats(net) {
                        let known = floating.iter().position(|(name, _)| name == net);
                        let index = known.unwrap_or_else(|| {
                            floating.push((net.to_owned(), scene.add_net(net)));
                            floating.len() - 1
                        });
                        return (floating[index].1, 3 + index as u8);
                    }
                    if references.holds(net) && !references_seen.iter().any(|name| name == net) {
                        references_seen.push(net.to_owned());
                    }
                }
                has_ground = true;
                (gnd_net, 0u8)
            };
            let (net_id, role_tag) = match signal_nets {
                SignalNets::Single(net)
                    if row == signal_layer && is_line(k, net) =>
                {
                    refine_lo = refine_lo.min(iv.u0);
                    refine_hi = refine_hi.max(iv.u1);
                    sig_p_ivs.push(iv.clone());
                    (net_p_id, 1u8)
                }
                SignalNets::Differential { pos, neg } if row == signal_layer => {
                    if is_line(k, pos) {
                        refine_lo = refine_lo.min(iv.u0);
                        refine_hi = refine_hi.max(iv.u1);
                        sig_p_ivs.push(iv.clone());
                        (net_p_id, 1u8)
                    } else if is_line(k, neg) {
                        refine_lo = refine_lo.min(iv.u0);
                        refine_hi = refine_hi.max(iv.u1);
                        sig_n_ivs.push(iv.clone());
                        (net_n_id.expect("diff net"), 2u8)
                    } else {
                        held(&mut scene)
                    }
                }
                _ => held(&mut scene),
            };

            let part = match role_tag {
                1 => CopperPart::Signal,
                2 => CopperPart::Partner,
                0 if references.holds_copper(iv.net.as_deref(), iv.role) => CopperPart::Ground,
                0 => CopperPart::Other,
                _ => CopperPart::Floating,
            };
            copper.push(CutCopper {
                layer: row,
                net: iv.net.clone(),
                role: iv.role,
                part,
                across_m: [iv.u0, iv.u1],
            });
            tags.push(role_tag);

            let shape = if z1 - z0 <= 1e-9 {
                Shape2d::segment([iv.u0, z0], [iv.u1, z0])
            } else {
                Shape2d::rect([iv.u0, z0], [iv.u1, z1])
            };
            let id = scene.add_conductor(net_id, shape);
            scene.label(id, format!("cu_{row}_{k}"));
        }
    }

    if sig_p_ivs.is_empty() {
        return Err(PcbImportError::Electrostatic(format!(
            "cut at ({:.3} mm, {:.3} mm) on layer {} missed the signal trace",
            center[0] * 1e3,
            center[1] * 1e3,
            signal_layer
        )));
    }
    if net_n_id.is_some() && sig_n_ivs.is_empty() {
        return Err(PcbImportError::Electrostatic(format!(
            "cut at ({:.3} mm, {:.3} mm) on layer {} missed the negative differential trace",
            center[0] * 1e3,
            center[1] * 1e3,
            signal_layer
        )));
    }
    // Guarantee at least a distant reference if the cut landed over a total plane void on all
    // layers (e.g. a full-board slot): ground outer top/bottom boundary via Dirichlet.
    let outer = if has_ground {
        OuterBoundary::Neumann
    } else {
        OuterBoundary::Dirichlet(0.0)
    };

    let (sz0, sz1) = z_spans[signal_layer];
    let pad = 0.25e-3;
    let refine_box = Aabb2d::new(
        [(refine_lo - pad).max(-hw), (sz0 - pad).max(-config.air_margin_m)],
        [(refine_hi + pad).min(hw), (sz1 + pad).min(total_h + config.air_margin_m)],
    );

    let mesher = Mesher2d::new()
        .max_cell(config.max_cell_m)
        .min_cell(config.resolution_m / 8.0)
        .max_ratio(1.35)
        .padding_axis(Axis2d::X, 0.0, 0.0)
        .padding_axis(Axis2d::Y, config.air_margin_m, config.air_margin_m)
        .outer_boundary(outer)
        .refine(refine_box, config.resolution_m)
        .corner_cell(config.resolution_m / 8.0);

    let trace_width_m = sig_p_ivs
        .iter()
        .map(|iv| iv.u1 - iv.u0)
        .sum::<f64>();
    let pair_gap_m = if !sig_n_ivs.is_empty() {
        let p_mid = 0.5 * (sig_p_ivs[0].u0 + sig_p_ivs[0].u1);
        let n_mid = 0.5 * (sig_n_ivs[0].u0 + sig_n_ivs[0].u1);
        let gap = if p_mid < n_mid {
            sig_n_ivs[0].u0 - sig_p_ivs[0].u1
        } else {
            sig_p_ivs[0].u0 - sig_n_ivs[0].u1
        };
        Some(gap.max(0.0))
    } else {
        None
    };

    let reach_m = refine_hi.max(-refine_lo);
    let keys = copper.iter().zip(tags).map(|(c, tag)| {
        let [from, to] = c.across_m.map(|at| edge_key(at, reach_m));
        (c.layer, tag, from, to)
    });
    let signature = SliceSignature { layer: signal_layer, half_width_um: (hw * 1e6).round() as i64, intervals: keys.collect() };
    let [ground_above, ground_below] = closest_ground(&copper, signal_layer);
    let borrowed_ground = borrowed_ground(&copper, signal_layer, &z_spans);
    let layout = SliceLayout {
        gnd_net,
        _net_p: net_p_id,
        net_n: net_n_id,
        trace_width_m,
        pair_gap_m,
        floating,
        references_seen,
        copper,
        ground_above,
        ground_below,
        borrowed_ground,
        half_width_m: hw,
        signature,
    };
    Ok((scene, mesher, layout))
}

/// What the cut at `center` along `cut_dir` looks like, without solving it.
pub fn cut_layout(
    board: &PcbBoard,
    center: [f64; 2],
    cut_dir: [f64; 2],
    signal_layer: usize,
    signal_nets: SignalNets<'_>,
    config: &CrossSectionConfig,
) -> Result<SliceLayout, PcbImportError> {
    build_cross_section_scene(board, center, cut_dir, signal_layer, signal_nets, config).map(|(_, _, layout)| layout)
}

/// Metadata extracted when building a 2D cross-section slice.
#[derive(Clone, Debug)]
pub struct SliceLayout {
    pub(crate) gnd_net: NetId,
    pub(crate) _net_p: NetId,
    pub(crate) net_n: Option<NetId>,
    pub trace_width_m: f64,
    pub pair_gap_m: Option<f64>,
    /// Nets with a plane in this cut that don't count as ground.
    pub(crate) floating: Vec<(String, NetId)>,
    /// Nets in this cut that count as ground.
    pub(crate) references_seen: Vec<String>,
    pub(crate) copper: Vec<CutCopper>,
    /// How far the cut reaches to each side (metres).
    pub half_width_m: f64,
    /// Stackup row of the closest ground straight above the traces.
    pub(crate) ground_above: Option<usize>,
    pub(crate) ground_below: Option<usize>,
    /// See [`SliceResult::borrowed_ground`].
    pub(crate) borrowed_ground: Option<String>,
    pub signature: SliceSignature,
}

impl SliceLayout {
    fn floating_ids(&self) -> Vec<NetId> {
        self.floating.iter().map(|&(_, id)| id).collect()
    }
}

/// Cached 2D cross-section TEM impedance `(z0_ohms, z_diff_ohms, z_common_ohms, eps_eff)`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CachedSliceImpedance {
    pub z0_ohms: Option<f64>,
    pub z_diff_ohms: Option<f64>,
    pub z_common_ohms: Option<f64>,
    pub eps_eff: f64,
}

/// Cache mapping quantised cross-section signatures to solved TEM impedances.
pub type SliceCache = HashMap<SliceSignature, CachedSliceImpedance>;

/// The impedance of a cross-section, meshed and ready to solve on this thread or in the background. Goes into a
/// [`SliceCache`] under the signature of `layout`.
pub(crate) fn prepare_impedance(
    scene: &ContinuousScene2d,
    mesher: &Mesher2d,
    layout: &SliceLayout,
) -> Result<Solve2d<CachedSliceImpedance>, PcbImportError> {
    let (discrete, _report) = mesher.mesh(scene).map_err(|e| PcbImportError::Electrostatic(e.to_string()))?;
    let job = SolveJob::SolveTem { scene: discrete, reference: layout.gnd_net, field_excitations: Vec::new() };
    let (floating, is_pair) = (layout.floating_ids(), layout.net_n.is_some());
    Ok(Solve2d::new(vec![job], move |outputs| {
        let Some(SolveOutput::Tem { tem, .. }) = outputs.into_iter().next() else {
            return Err("the solver returned something other than TEM parameters".to_owned());
        };
        let modes = tem.with_floating(&floating).modes();
        if is_pair {
            let diff = modes.differential().ok_or("differential solve produced no odd mode")?;
            Ok(CachedSliceImpedance {
                z0_ohms: None,
                z_diff_ohms: Some(diff.z0_ohms),
                z_common_ohms: modes.common().map(|c| c.z0_ohms),
                eps_eff: diff.eps_eff,
            })
        } else {
            let single = modes.single.ok_or("single-ended solve produced no single mode")?;
            Ok(CachedSliceImpedance {
                z0_ohms: Some(single.z0_ohms),
                z_diff_ohms: None,
                z_common_ohms: None,
                eps_eff: single.eps_eff,
            })
        }
    }))
}

/// Solves a single 2D cross-section cut at `(center, cut_dir)` on `signal_layer`.
#[allow(clippy::too_many_arguments)]
pub fn solve_cross_section(
    board: &PcbBoard,
    distance_m: f64,
    center: [f64; 2],
    cut_dir: [f64; 2],
    signal_layer: usize,
    signal_nets: SignalNets<'_>,
    config: &CrossSectionConfig,
    cache: Option<&mut SliceCache>,
) -> Result<SliceResult, PcbImportError> {
    let (scene, mesher, layout) =
        build_cross_section_scene(board, center, cut_dir, signal_layer, signal_nets, config)?;

    let solved = if let Some(&cached) = cache.as_ref().and_then(|c| c.get(&layout.signature)) {
        cached
    } else {
        let solve = prepare_impedance(&scene, &mesher, &layout)?;
        let res = solve.run().map_err(PcbImportError::Electrostatic)?;
        if let Some(c) = cache {
            c.insert(layout.signature.clone(), res);
        }
        res
    };

    let dir_len = (cut_dir[0] * cut_dir[0] + cut_dir[1] * cut_dir[1]).sqrt();
    let unit_dir = [cut_dir[0] / dir_len, cut_dir[1] / dir_len];

    Ok(SliceResult {
        distance_m,
        pos: center,
        cut_dir: unit_dir,
        layer: signal_layer,
        z0_ohms: solved.z0_ohms,
        z_diff_ohms: solved.z_diff_ohms,
        z_common_ohms: solved.z_common_ohms,
        eps_eff: solved.eps_eff,
        vp_m_s: C0_SI / solved.eps_eff.sqrt(),
        trace_width_m: layout.trace_width_m,
        pair_gap_m: layout.pair_gap_m,
        half_width_m: layout.half_width_m,
        borrowed_ground: layout.borrowed_ground,
        length_m: 0.0,
    })
}

/// Full solved 2D electrostatic slice data for interactive inspection in `electrostatic_2d_ui`.
#[derive(Clone, Debug)]
pub struct SolvedSliceInspector {
    pub scene: ContinuousScene2d,
    pub discrete: DiscreteScene2d,
    pub report: MeshReport2d,
    pub solutions: Vec<(String, Solution2d)>,
}

/// A single 2D cross-section cut, meshed and ready to solve with its fields, on this thread or in the background
/// (`Odd` / `Even` for differential, `Signal` for single-ended).
pub fn prepare_slice_for_inspector(
    board: &PcbBoard,
    center: [f64; 2],
    cut_dir: [f64; 2],
    signal_layer: usize,
    signal_nets: SignalNets<'_>,
    config: &CrossSectionConfig,
) -> Result<Solve2d<SolvedSliceInspector>, PcbImportError> {
    let (scene, mesher, layout) =
        build_cross_section_scene(board, center, cut_dir, signal_layer, signal_nets, config)?;
    let (discrete, report) = mesher
        .mesh(&scene)
        .map_err(|e| PcbImportError::Electrostatic(e.to_string()))?;
    let (names, excitations) = match layout.net_n {
        Some(net_n) => (
            vec!["Odd (Differential)", "Even (Common)"],
            vec![vec![(layout._net_p, 0.5), (net_n, -0.5)], vec![(layout._net_p, 1.0), (net_n, 1.0)]],
        ),
        None => (vec!["Signal (+1 V)"], vec![vec![(layout._net_p, 1.0)]]),
    };
    let job = SolveJob::SolveNetsWithFloating {
        scene: discrete.clone(),
        reference: layout.gnd_net,
        floating: layout.floating_ids(),
        excitations,
    };
    Ok(Solve2d::new(vec![job], move |outputs| {
        let Some(SolveOutput::Solutions(solutions)) = outputs.into_iter().next() else {
            return Err("the solver returned something other than fields".to_owned());
        };
        let solutions = names.into_iter().map(str::to_owned).zip(solutions).collect();
        Ok(SolvedSliceInspector { scene, discrete, report, solutions })
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TracePlan;
    use crate::CopperFeature;

    #[test]
    fn ground_cutout_produces_clear_impedance_spike() {
        let board = PcbBoard::demo_4layer_single_ended();
        let cfg = CrossSectionConfig::default();

        // Over solid GND plane at x = 1.5 mm, y = 0
        let over_gnd = solve_cross_section(
            &board,
            1.5e-3,
            [1.5e-3, 0.0],
            [0.0, 1.0],
            0,
            SignalNets::Single("SIG1"),
            &cfg,
            None,
        )
        .expect("solve over gnd");

        // Over In1.Cu cutout slot at x = 4.0 mm, y = 0 (reference drops down to In2.Cu!)
        let over_void = solve_cross_section(
            &board,
            4.0e-3,
            [4.0e-3, 0.0],
            [0.0, 1.0],
            0,
            SignalNets::Single("SIG1"),
            &cfg,
            None,
        )
        .expect("solve over void");

        let z_gnd = over_gnd.z0_ohms.unwrap();
        let z_void = over_void.z0_ohms.unwrap();
        assert!(
            (45.0..=55.0).contains(&z_gnd),
            "expected ~50 ohm over solid GND, got {z_gnd:.2}"
        );
        assert!(
            z_void > z_gnd + 30.0,
            "expected big impedance spike over GND cutout, got {z_void:.2} vs {z_gnd:.2}"
        );
    }

    /// A trace along x with a signal 0.15 mm beside it. Planes and coplanar ground come and go.
    #[test]
    fn another_signal_stands_in_for_ground_only_where_none_is_near() {
        let at_the_middle = |copper: &[(usize, CopperFeature)], nets: SignalNets<'_>| {
            let mut board = PcbBoard::demo_4layer_single_ended();
            board.drills.clear();
            let trace = |y: f64, net: &str| (0, CopperFeature::trace_segment([-9e-3, y], [9e-3, y], 0.15e-3, net));
            let all = [trace(0.0, "SIG"), trace(0.3e-3, "BESIDE")];
            for layer in &mut board.layers {
                let on_layer = all.iter().chain(copper).filter(|(row, _)| *row == layer.stackup_row);
                layer.features = on_layer.map(|(_, feature)| feature.clone()).collect();
            }
            let layout = cut_layout(&board, [0.0; 2], [0.0, 1.0], 0, nets, &CrossSectionConfig::default());
            layout.unwrap().borrowed_ground
        };
        let single = SignalNets::Single("SIG");
        let plane = |from_y: f64| (2, CopperFeature::rect_pour([-9e-3, from_y], [9e-3, 9e-3], "GND"));
        let coplanar = (0, CopperFeature::rect_pour([-9e-3, -9e-3], [9e-3, -0.2e-3], "GND"));
        assert_eq!(at_the_middle(&[plane(2.0e-3)], single).as_deref(), Some("BESIDE"));
        assert_eq!(at_the_middle(&[plane(-9.0e-3)], single), None, "over a plane");
        assert_eq!(at_the_middle(&[plane(2.0e-3), coplanar], single), None, "ground is closer");
        let pair = SignalNets::Differential { pos: "SIG", neg: "BESIDE" };
        assert_eq!(at_the_middle(&[plane(2.0e-3)], pair), None, "a pair returns its own current");
    }

    #[test]
    fn differential_slice_gives_expected_z_diff() {
        let board = PcbBoard::demo_4layer_differential();
        let cfg = CrossSectionConfig::default();
        let slice = solve_cross_section(
            &board,
            3.0e-3,
            [3.0e-3, 0.0],
            [0.0, 1.0],
            0,
            SignalNets::Differential {
                pos: "USB_DP",
                neg: "USB_DN",
            },
            &cfg,
            None,
        )
        .expect("solve diff slice");
        let zd = slice.z_diff_ohms.unwrap();
        assert!(
            (85.0..=115.0).contains(&zd),
            "expected ~100 ohm diff pair, got {zd:.2}"
        );
    }

    fn at_1500um(board: &PcbBoard) -> SliceResult {
        let (center, dir) = ([1.5e-3, 0.0], [0.0, 1.0]);
        let cfg = CrossSectionConfig::default();
        solve_cross_section(board, 0.0, center, dir, 0, SignalNets::Single("SIG1"), &cfg, None)
            .unwrap()
    }

    /// A serpentine or U-turn: the wave isn't on both legs at once, so they aren't one wide line.
    #[test]
    fn a_net_that_comes_back_beside_itself_is_one_trace_wide() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        let alone = at_1500um(&board);
        let leg =
            CopperFeature::trace_segment([-1.0e-3, 1.0e-3], [3.0e-3, 1.0e-3], 0.35e-3, "SIG1");
        board.layers[0].features.push(leg);
        let beside = at_1500um(&board);
        assert!((beside.trace_width_m - alone.trace_width_m).abs() < 1e-6);
        let (z, z_alone) = (beside.primary_z_ohms(), alone.primary_z_ohms());
        assert!((z / z_alone - 1.0).abs() < 0.01, "{z:.2} beside itself, {z_alone:.2} alone");
    }

    /// A cut that isn't square to a trace gives the same impedance, with ground beside it and without.
    #[test]
    fn a_slanted_cut_gives_the_impedance_of_a_square_one() {
        let solve = |board: &PcbBoard, degrees: f64| {
            let dir = [-degrees.to_radians().sin(), degrees.to_radians().cos()];
            let nets = SignalNets::Single("SIG1");
            let cfg = CrossSectionConfig::default();
            solve_cross_section(board, 0.0, [1.5e-3, 0.0], dir, 0, nets, &cfg, None).unwrap()
        };
        let mut board = PcbBoard::demo_4layer_single_ended();
        // Planes without gaps
        for layer in board.layers.iter_mut().filter(|l| l.stackup_row != 0) {
            layer.features.retain(|f| f.polarity == crate::Polarity::Dark);
        }
        let mut poured = board.clone();
        let mut features = vec![
            CopperFeature::rect_pour([-9.0e-3, -9.0e-3], [12.0e-3, 9.0e-3], "GND"),
            CopperFeature::clear_rect([-9.0e-3, -0.3e-3], [12.0e-3, 0.3e-3]),
        ];
        features.append(&mut poured.layers[0].features);
        poured.layers[0].features = features;
        for board in [board, poured] {
            let square = solve(&board, 0.0);
            for degrees in [-45.0, 20.0, 45.0] {
                let slanted = solve(&board, degrees);
                assert!((slanted.trace_width_m - square.trace_width_m).abs() < 1e-7);
                let (z, z_square) = (slanted.primary_z_ohms(), square.primary_z_ohms());
                assert!((z / z_square - 1.0).abs() < 0.01, "{degrees}: {z:.2} for {z_square:.2}");
            }
        }
    }

    /// Through a bend, the trace is as wide as before and after it.
    #[test]
    fn a_trace_keeps_its_width_through_a_bend() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        let mm = |x: f64, y: f64| [x * 1e-3, y * 1e-3];
        board.layers[0].features = vec![
            CopperFeature::trace_segment(mm(0.0, 0.0), mm(3.0, 0.0), 0.35e-3, "SIG1"),
            CopperFeature::trace_segment(mm(3.0, 0.0), mm(5.0, 2.0), 0.35e-3, "SIG1"),
        ];
        let cfg = CrossSectionConfig::default();
        for i in 0..=20 {
            let x = 2.5 + 0.05 * f64::from(i);
            let center = mm(x, (x - 3.0).max(0.0));
            let nets = SignalNets::Single("SIG1");
            let cut = build_cross_section_scene(&board, center, [0.0, 1.0], 0, nets, &cfg).unwrap();
            let width_m = cut.2.trace_width_m;
            assert!((width_m - 0.35e-3).abs() < 1e-8, "{width_m:e} at x = {x} mm");
        }
    }

    /// Narrow over a plane, and as wide as it may be over the gap from 3 to 5 mm.
    #[test]
    fn a_cut_is_as_wide_as_it_has_to_be() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        let layout = |board: &PcbBoard, x: f64, config: &CrossSectionConfig| {
            cut_layout(board, [x, 0.0], [0.0, 1.0], 0, SignalNets::Single("SIG1"), config).unwrap()
        };
        let config = CrossSectionConfig::default();
        let over_plane = layout(&board, 1.5e-3, &config);
        assert!((3.0e-3..4.0e-3).contains(&over_plane.half_width_m), "{}", over_plane.half_width_m);
        assert_eq!(layout(&board, 4.0e-3, &config).half_width_m, config.half_width_m);
        let pair = SignalNets::Differential { pos: "USB_DP", neg: "USB_DN" };
        let of_pair = PcbBoard::demo_4layer_differential();
        let of_pair = TracePlan::differential(of_pair, "USB_DP", "USB_DN", &config).unwrap();
        let cut = of_pair.cross_sections().next().unwrap();
        assert!((1.0e-3..1.6e-3).contains(&cut.half_width_m), "{}", cut.half_width_m);
        let (scene, mesher, wide) =
            build_scene(&of_pair.board, cut.pos, cut.cut_dir, cut.layer, pair, &config, true).unwrap();
        let expected = prepare_impedance(&scene, &mesher, &wide).unwrap().run().unwrap().z_diff_ohms.unwrap();
        let z = of_pair.solve_cut(cut, &mut SliceCache::new()).unwrap().z_diff_ohms.unwrap();
        assert!((z / expected - 1.0).abs() < 2.0e-3, "{z:.2} against {expected:.2}");

        let narrower = CrossSectionConfig { half_width_m: 1.0e-3, ..config.clone() };
        assert_eq!(layout(&board, 1.5e-3, &narrower).half_width_m, 1.0e-3);

        // Copper of others beyond it changes nothing, and further in it does
        let with_trace_at = |board: &PcbBoard, y: f64| {
            let mut board = board.clone();
            let trace = crate::CopperFeature::trace_segment([0.0, y], [3.0e-3, y], 0.2e-3, "OTHER");
            board.layers[0].features.push(trace);
            layout(&board, 1.5e-3, &config).signature
        };
        assert_eq!(with_trace_at(&board, 5.0e-3), over_plane.signature);
        assert_ne!(with_trace_at(&board, 1.0e-3), over_plane.signature);
        assert_eq!(with_trace_at(&board, 1.5e-3), with_trace_at(&board, 1.51e-3));
        assert_ne!(with_trace_at(&board, 0.4e-3), with_trace_at(&board, 0.41e-3));

        // The field reaches further if the plane is
        board.stackup.set_layer_thickness_m(1, 0.48e-3);
        assert!(layout(&board, 1.5e-3, &config).half_width_m > 4.5e-3);
    }

    /// Over a gap in the plane the return current runs far out. The default window has to hold it.
    #[test]
    fn default_window_and_mesh_are_converged() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        // High over the plane, where the field reaches further
        board.stackup.set_layer_thickness_m(1, 0.48e-3);
        let solve = |x: f64, cfg: &CrossSectionConfig| {
            let nets = SignalNets::Single("SIG1");
            let solved = solve_cross_section(&board, 0.0, [x, 0.0], [0.0, 1.0], 0, nets, cfg, None);
            solved.unwrap().primary_z_ohms()
        };
        let default = CrossSectionConfig::default();
        let fine = CrossSectionConfig {
            half_width_m: 12.0e-3,
            air_margin_m: 12.0e-3,
            resolution_m: 0.5 * default.resolution_m,
            ..default.clone()
        };
        let solve_widest = |x: f64, cfg: &CrossSectionConfig| {
            let nets = SignalNets::Single("SIG1");
            let (scene, mesher, layout) = build_scene(&board, [x, 0.0], [0.0, 1.0], 0, nets, cfg, true).unwrap();
            assert_eq!(layout.half_width_m, 12.0e-3);
            prepare_impedance(&scene, &mesher, &layout).unwrap().run().unwrap().z0_ohms.unwrap()
        };
        for (x, tolerance) in [(1.5e-3, 0.01), (4.0e-3, 0.015)] {
            let (z, z_fine) = (solve(x, &default), solve_widest(x, &fine));
            assert!((z / z_fine - 1.0).abs() < tolerance, "{z:.2} against {z_fine:.2} at x = {x}");
        }
    }
}
