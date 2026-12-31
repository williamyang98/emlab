//! Solves a cut across a trace with [`electrostatic_2d`].
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use electrostatic_2d::{
    Aabb2d, Axis2d, ContinuousScene2d, CoordSystem2d, DiscreteScene2d, ElectrostaticError, Material2d, MeshReport2d,
    Mesher2d, NetId, OuterBoundary, SceneSolver, Shape2d, Solution2d, Solve2d, SolveJob, SolveOutput,
};
use pcb_features::{CopperPart, CutCopper, CutLayout, CutLine, ReferenceNets, SignalNets, SliceSignature, measure_cut};
use pcb_import::PcbBoard;
use pcb_stackup::{DielectricKind, PcbStackup, StackupLayerKind};
use rf_math::C0_SI;

use crate::{config::CrossSectionConfig, error::ImpedanceError};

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
    /// The net that stands in for ground here, though it is none: see [`BorrowedGround`](crate::BorrowedGround).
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

/// Cached 2D cross-section TEM impedance `(z0_ohms, z_diff_ohms, z_common_ohms, eps_eff)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CachedSliceImpedance {
    pub z0_ohms: Option<f64>,
    pub z_diff_ohms: Option<f64>,
    pub z_common_ohms: Option<f64>,
    pub eps_eff: f64,
}

/// Cache mapping quantised cross-section signatures to solved TEM impedances.
pub type SliceCache = HashMap<SliceSignature, CachedSliceImpedance>;

/// A cut across the trace, and the stretch of it that the cut stands for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossSectionPlan {
    /// Distance of the cut from port 1 (metres).
    pub distance_m: f64,
    /// Where the stretch starts and ends, in distance from port 1 (metres).
    pub range_m: [f64; 2],
    /// Middle of the trace, or between the two of a pair (metres).
    pub pos: [f64; 2],
    /// Direction of the cut, as a unit vector: straight across the trace, for a pair from the negative to the
    /// positive one.
    pub cut_dir: [f64; 2],
    /// Stackup row of the trace.
    pub layer: usize,
    pub trace_width_m: f64,
    /// Between the two traces of a pair.
    pub pair_gap_m: Option<f64>,
    /// How far the cut reaches to each side (metres), see [`CrossSectionConfig::half_width_m`].
    pub half_width_m: f64,
    /// All the copper in the cut.
    pub copper: Vec<CutCopper>,
    /// Stackup row of the closest ground straight above the trace. `None` without any.
    pub ground_above: Option<usize>,
    pub ground_below: Option<usize>,
    /// See [`SliceResult::borrowed_ground`].
    pub borrowed_ground: Option<String>,
    /// Cuts with the same one have the same impedance.
    pub signature: SliceSignature,
}

impl CrossSectionPlan {
    /// Length of the trace that it stands for (metres).
    pub fn length_m(&self) -> f64 {
        self.range_m[1] - self.range_m[0]
    }
}

/// A cut as the 2D solver gets it.
#[derive(Clone, Debug)]
pub struct CutScene {
    pub scene: ContinuousScene2d,
    pub mesher: Mesher2d,
    pub layout: CutLayout,
    ground: NetId,
    positive: NetId,
    negative: Option<NetId>,
    floating: Vec<NetId>,
    /// Of the stackup rows.
    z_spans: Vec<(f64, f64)>,
}

impl CutScene {
    /// Measures the cut along `line`, and draws it.
    pub fn measure(
        board: &PcbBoard,
        references: &ReferenceNets,
        line: CutLine<'_>,
        config: &CrossSectionConfig,
    ) -> Result<Self, ImpedanceError> {
        let layout = measure_cut(board, references, line, config.half_width_m)?;
        Ok(Self::new(&board.stackup, layout, line.nets, config))
    }

    /// Draws a cut through a board with `stackup`. It needn't have been measured on one.
    pub fn new(stackup: &PcbStackup, layout: CutLayout, nets: SignalNets<'_>, config: &CrossSectionConfig) -> Self {
        let hw = layout.half_width_m;
        let z_spans = stackup.z_spans_from_bottom();
        let total_h = stackup.total_thickness_m();
        let mut scene = ContinuousScene2d::new(CoordSystem2d::Cartesian);
        let mut stripe = 0usize;

        // The dielectrics, also beside the copper
        let filled_spans = stackup.filled_z_spans_from_bottom();
        for (idx, layer) in stackup.layers.iter().enumerate() {
            if let StackupLayerKind::Dielectric { epsilon_r, kind, .. } = &layer.kind {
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

        let ground = scene.add_net("gnd");
        let (positive, negative) = match nets {
            SignalNets::Single(name) => (scene.add_net(name), None),
            SignalNets::Differential { pos, neg } => (scene.add_net(pos), Some(scene.add_net(neg))),
        };
        let floating: Vec<NetId> = layout.floating.iter().map(|net| scene.add_net(net)).collect();

        let (mut has_ground, mut on_row) = (false, (usize::MAX, 0));
        let [mut refine_lo, mut refine_hi] = [f64::INFINITY, f64::NEG_INFINITY];
        for copper in &layout.copper {
            let [u0, u1] = copper.across_m;
            let net_id = match copper.part {
                CopperPart::Signal | CopperPart::Partner => {
                    (refine_lo, refine_hi) = (refine_lo.min(u0), refine_hi.max(u1));
                    if copper.part == CopperPart::Signal { positive } else { negative.unwrap_or(positive) }
                }
                CopperPart::Floating => {
                    let index = layout.floating.iter().position(|net| Some(net) == copper.net.as_ref());
                    index.map_or(ground, |index| floating[index])
                }
                CopperPart::Ground | CopperPart::Other => {
                    has_ground = true;
                    ground
                }
            };
            let (z0, z1) = z_spans[copper.layer];
            let shape = if z1 - z0 <= 1e-9 {
                Shape2d::segment([u0, z0], [u1, z0])
            } else {
                Shape2d::rect([u0, z0], [u1, z1])
            };
            on_row = if on_row.0 == copper.layer { (on_row.0, on_row.1 + 1) } else { (copper.layer, 0) };
            let id = scene.add_conductor(net_id, shape);
            scene.label(id, format!("cu_{}_{}", on_row.0, on_row.1));
        }

        // Without any copper to return to, such as in a slot across the whole board, the edge is ground
        let outer = if has_ground { OuterBoundary::Neumann } else { OuterBoundary::Dirichlet(0.0) };
        let (sz0, sz1) = z_spans[layout.layer];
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
        Self { scene, mesher, layout, ground, positive, negative, floating, z_spans }
    }

    /// Its impedance, meshed and ready to solve on this thread or in the background. Goes into a [`SliceCache`] under
    /// the signature of its layout.
    pub fn prepare_impedance(&self) -> Result<Solve2d<CachedSliceImpedance>, ImpedanceError> {
        let (discrete, _report) =
            self.mesher.mesh(&self.scene).map_err(|e| ImpedanceError::Electrostatic(e.to_string()))?;
        let job = SolveJob::SolveTem { scene: discrete, reference: self.ground, field_excitations: Vec::new() };
        let (floating, is_pair) = (self.floating.clone(), self.negative.is_some());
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

    /// How much charge each piece of its copper has while the traces carry a signal, relative to that of a trace: with
    /// the dielectrics, which is about the capacitance, and without, which is about the inductance. All of it counts as
    /// positive, so that copper without a net charge doesn't get a 0. Solves on this thread.
    pub(crate) fn charge_shares(&self) -> Result<Vec<[f64; 2]>, ImpedanceError> {
        let mesh = self.mesher.mesh(&self.scene).map_err(|why| ImpedanceError::Electrostatic(why.to_string()))?;
        let vacuum = self.charges_in(mesh.0.with_vacuum_dielectric())?;
        Ok(self.charges_in(mesh.0)?.into_iter().zip(vacuum).map(|(with, without)| [with, without]).collect())
    }

    /// See [`Self::charge_shares`].
    fn charges_in(&self, scene: DiscreteScene2d) -> Result<Vec<f64>, ImpedanceError> {
        // In a cell of the mesh, up to rounding
        const EDGE_M: f64 = 1.0e-9;
        let wrong = |why: ElectrostaticError| ImpedanceError::Electrostatic(why.to_string());
        let volts = match self.negative {
            Some(negative) => vec![(self.positive, 0.5), (negative, -0.5)],
            None => vec![(self.positive, 1.0)],
        };
        let solver = SceneSolver::new(scene).map_err(wrong)?;
        let field = solver.solve_nets_with_floating(self.ground, &volts, &self.floating).map_err(wrong)?;
        let (scene, copper) = (solver.scene(), &self.layout.copper);
        let [xs, ys] = [scene.grid().x_lines(), scene.grid().y_lines()];
        let holds = |c: &CutCopper, [x, y]: [f64; 2]| {
            let [(from, to), (low, high)] = [c.across_m.into(), self.z_spans[c.layer]];
            (from - EDGE_M..=to + EDGE_M).contains(&x) && (low - EDGE_M..=high + EDGE_M).contains(&y)
        };
        let mut charges = vec![0.0; copper.len()];
        let nets = [self.ground, self.positive].into_iter().chain(self.negative).chain(self.floating.iter().copied());
        for (i, j) in nets.flat_map(|net| scene.net_nodes(net).iter().copied()) {
            if let Some(piece) = copper.iter().position(|c| holds(c, [xs[i], ys[j]])) {
                charges[piece] += field.node_charge(i, j).abs();
            }
        }
        let signal = copper.iter().position(|c| c.part == CopperPart::Signal).map_or(0.0, |piece| charges[piece]);
        if signal <= 0.0 {
            return Err(ImpedanceError::Electrostatic("the trace has no charge".into()));
        }
        Ok(charges.into_iter().map(|charge| charge / signal).collect())
    }

    /// Its fields, ready to solve on this thread or in the background: `Odd` and `Even` for a pair, else `Signal`.
    pub fn prepare_fields(self) -> Result<Solve2d<SolvedSliceInspector>, ImpedanceError> {
        let Self { scene, mesher, ground, positive, negative, floating, .. } = self;
        let (discrete, report) = mesher.mesh(&scene).map_err(|e| ImpedanceError::Electrostatic(e.to_string()))?;
        let (names, excitations) = match negative {
            Some(negative) => (
                vec!["Odd (Differential)", "Even (Common)"],
                vec![vec![(positive, 0.5), (negative, -0.5)], vec![(positive, 1.0), (negative, 1.0)]],
            ),
            None => (vec!["Signal (+1 V)"], vec![vec![(positive, 1.0)]]),
        };
        let job =
            SolveJob::SolveNetsWithFloating { scene: discrete.clone(), reference: ground, floating, excitations };
        Ok(Solve2d::new(vec![job], move |outputs| {
            let Some(SolveOutput::Solutions(solutions)) = outputs.into_iter().next() else {
                return Err("the solver returned something other than fields".to_owned());
            };
            let solutions = names.into_iter().map(str::to_owned).zip(solutions).collect();
            Ok(SolvedSliceInspector { scene, discrete, report, solutions })
        }))
    }
}

/// Full solved 2D electrostatic slice data for interactive inspection in `electrostatic_2d_ui`.
#[derive(Clone, Debug)]
pub struct SolvedSliceInspector {
    pub scene: ContinuousScene2d,
    pub discrete: DiscreteScene2d,
    pub report: MeshReport2d,
    pub solutions: Vec<(String, Solution2d)>,
}

/// Solves the cut along `line` on this thread. It has no place along a trace, so its distance and length are 0.
pub fn solve_cross_section(
    board: &PcbBoard,
    references: &ReferenceNets,
    line: CutLine<'_>,
    config: &CrossSectionConfig,
    cache: Option<&mut SliceCache>,
) -> Result<SliceResult, ImpedanceError> {
    let cut = CutScene::measure(board, references, line, config)?;
    let solved = if let Some(&cached) = cache.as_ref().and_then(|c| c.get(&cut.layout.signature)) {
        cached
    } else {
        let res = cut.prepare_impedance()?.run().map_err(ImpedanceError::Electrostatic)?;
        if let Some(c) = cache {
            c.insert(cut.layout.signature.clone(), res);
        }
        res
    };
    let [dx, dy] = line.direction;
    let length = (dx * dx + dy * dy).sqrt();
    let layout = cut.layout;
    Ok(SliceResult {
        distance_m: 0.0,
        pos: line.center,
        cut_dir: [dx / length, dy / length],
        layer: line.layer,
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

#[cfg(test)]
mod tests {
    use pcb_features::cut::measure_wide_cut;
    use pcb_import::{CopperFeature, Polarity};

    use super::*;
    use crate::{ProfileConfig, TracePlan};

    const SINGLE: SignalNets<'static> = SignalNets::Single("SIG1");
    const PAIR: SignalNets<'static> = SignalNets::Differential { pos: "USB_DP", neg: "USB_DN" };

    /// A cut across a trace along x on the top layer.
    fn across(center: [f64; 2], nets: SignalNets<'static>) -> CutLine<'static> {
        CutLine { center, direction: [0.0, 1.0], layer: 0, nets }
    }

    fn solve(board: &PcbBoard, line: CutLine<'_>, config: &CrossSectionConfig) -> SliceResult {
        solve_cross_section(board, &ReferenceNets::new(board, None), line, config, None).unwrap()
    }

    /// The cut as far as the config allows, also where a narrower one would do.
    fn widest(board: &PcbBoard, line: CutLine<'_>, config: &CrossSectionConfig) -> CutScene {
        let layout = measure_wide_cut(board, &ReferenceNets::new(board, None), line, config.half_width_m).unwrap();
        CutScene::new(&board.stackup, layout, line.nets, config)
    }

    #[test]
    fn ground_cutout_produces_clear_impedance_spike() {
        let board = PcbBoard::demo_4layer_single_ended();
        let cfg = CrossSectionConfig::default();

        // Over solid GND plane at x = 1.5 mm, y = 0
        let over_gnd = solve(&board, across([1.5e-3, 0.0], SINGLE), &cfg);

        // Over In1.Cu cutout slot at x = 4.0 mm, y = 0 (reference drops down to In2.Cu!)
        let over_void = solve(&board, across([4.0e-3, 0.0], SINGLE), &cfg);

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

    #[test]
    fn differential_slice_gives_expected_z_diff() {
        let board = PcbBoard::demo_4layer_differential();
        let cfg = CrossSectionConfig::default();
        let slice = solve(&board, across([3.0e-3, 0.0], PAIR), &cfg);
        let zd = slice.z_diff_ohms.unwrap();
        assert!(
            (85.0..=115.0).contains(&zd),
            "expected ~100 ohm diff pair, got {zd:.2}"
        );
    }

    fn at_1500um(board: &PcbBoard) -> SliceResult {
        solve(board, across([1.5e-3, 0.0], SINGLE), &CrossSectionConfig::default())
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
        let solve_at = |board: &PcbBoard, degrees: f64| {
            let dir = [-degrees.to_radians().sin(), degrees.to_radians().cos()];
            let line = CutLine { direction: dir, ..across([1.5e-3, 0.0], SINGLE) };
            solve(board, line, &CrossSectionConfig::default())
        };
        let mut board = PcbBoard::demo_4layer_single_ended();
        // Planes without gaps
        for layer in board.layers.iter_mut().filter(|l| l.stackup_row != 0) {
            layer.features.retain(|f| f.polarity == Polarity::Dark);
        }
        let mut poured = board.clone();
        let mut features = vec![
            CopperFeature::rect_pour([-9.0e-3, -9.0e-3], [12.0e-3, 9.0e-3], "GND"),
            CopperFeature::clear_rect([-9.0e-3, -0.3e-3], [12.0e-3, 0.3e-3]),
        ];
        features.append(&mut poured.layers[0].features);
        poured.layers[0].features = features;
        for board in [board, poured] {
            let square = solve_at(&board, 0.0);
            for degrees in [-45.0, 20.0, 45.0] {
                let slanted = solve_at(&board, degrees);
                assert!((slanted.trace_width_m - square.trace_width_m).abs() < 1e-7);
                let (z, z_square) = (slanted.primary_z_ohms(), square.primary_z_ohms());
                assert!((z / z_square - 1.0).abs() < 0.01, "{degrees}: {z:.2} for {z_square:.2}");
            }
        }
    }

    /// A pair keeps its field to itself, so its cuts can be narrow.
    #[test]
    fn a_narrow_cut_has_the_impedance_of_a_wide_one() {
        let config = CrossSectionConfig::default();
        let plan = TracePlan::differential(
            PcbBoard::demo_4layer_differential(),
            "USB_DP",
            "USB_DN",
            &ProfileConfig::default(),
        );
        let plan = plan.unwrap();
        let cut = plan.cross_sections().next().unwrap();
        assert!((1.0e-3..1.6e-3).contains(&cut.half_width_m), "{}", cut.half_width_m);
        let line = CutLine { center: cut.pos, direction: cut.cut_dir, layer: cut.layer, nets: PAIR };
        let wide = widest(&plan.board, line, &config).prepare_impedance().unwrap().run().unwrap();
        let expected = wide.z_diff_ohms.unwrap();
        let z = plan.solve_cut(cut, &mut SliceCache::new()).unwrap().z_diff_ohms.unwrap();
        assert!((z / expected - 1.0).abs() < 2.0e-3, "{z:.2} against {expected:.2}");
    }

    /// Over a gap in the plane the return current runs far out. The default window has to hold it.
    #[test]
    fn default_window_and_mesh_are_converged() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        // High over the plane, where the field reaches further
        board.stackup.set_layer_thickness_m(1, 0.48e-3);
        let solve = |x: f64, cfg: &CrossSectionConfig| solve(&board, across([x, 0.0], SINGLE), cfg).primary_z_ohms();
        let default = CrossSectionConfig::default();
        let fine = CrossSectionConfig {
            half_width_m: 12.0e-3,
            air_margin_m: 12.0e-3,
            resolution_m: 0.5 * default.resolution_m,
            ..default.clone()
        };
        let solve_widest = |x: f64, cfg: &CrossSectionConfig| {
            let cut = widest(&board, across([x, 0.0], SINGLE), cfg);
            assert_eq!(cut.layout.half_width_m, 12.0e-3);
            cut.prepare_impedance().unwrap().run().unwrap().z0_ohms.unwrap()
        };
        for (x, tolerance) in [(1.5e-3, 0.01), (4.0e-3, 0.015)] {
            let (z, z_fine) = (solve(x, &default), solve_widest(x, &fine));
            assert!((z / z_fine - 1.0).abs() < tolerance, "{z:.2} against {z_fine:.2} at x = {x}");
        }
    }

    /// A layout can be written by hand, for a stackup without a board.
    #[test]
    fn a_cut_can_be_solved_without_a_board() {
        let board = PcbBoard::demo_4layer_single_ended();
        let (line, config) = (across([1.5e-3, 0.0], SINGLE), CrossSectionConfig::default());
        let measured = CutScene::measure(&board, &ReferenceNets::new(&board, None), line, &config).unwrap();
        let mut layout = measured.layout.clone();
        let z = |layout: CutLayout| {
            let cut = CutScene::new(&board.stackup, layout, SINGLE, &config);
            cut.prepare_impedance().unwrap().run().unwrap().z0_ohms.unwrap()
        };
        assert_eq!(z(layout.clone()), measured.prepare_impedance().unwrap().run().unwrap().z0_ohms.unwrap());
        let before = z(layout.clone());
        // Twice as wide
        let trace = layout.copper.iter_mut().find(|copper| copper.part == CopperPart::Signal).unwrap();
        trace.across_m = trace.across_m.map(|at| 2.0 * at);
        assert!(z(layout) < 0.8 * before);
    }
}
