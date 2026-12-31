//! Solves the pieces of a [`TracePlan`], each on its own. [`TracePlan::cascade`] joins them.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::sync::Arc;

use electrostatic_2d::Solve2d;
use via_25d::{SolvedSlice2d, SolvedVia25d, Via25dConfig, ViaNetworkModel};

use pcb_features::{CutLine, ReferenceNets, SignalNets};
use pcb_import::CopperFeature;

use crate::{
    cross_section::{CachedSliceImpedance, CrossSectionPlan, CutScene, SliceCache, SliceResult, solve_cross_section},
    error::ImpedanceError,
    plan::{LumpedKind, LumpedPlan, TracePlan, TraceSegment},
    plane_gaps::{Detour, GapSolver},
    stubs::{Stub, StubSolver},
    via_plan::ViaJumpPlan,
};

/// The result of a [`TraceSegment`].
#[derive(Clone, Debug)]
pub enum SolvedSegment {
    CrossSection(CachedSliceImpedance),
    ViaJump(Box<SolvedVia>),
}

/// The result of a [`ViaJumpPlan`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolvedVia {
    /// What was solved: [`ViaJumpPlan::model`], or another one in its place.
    pub model: Via25dConfig,
    pub network: ViaNetworkModel,
    /// See [`crate::ViaJumpResult::pair_coupling_f`].
    pub pair_coupling_f: [f64; 2],
    pub caveats: Vec<String>,
    pub fields: Arc<[SolvedSlice2d]>,
}

/// The result of a [`LumpedPlan`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolvedLumped(pub(crate) SolvedPart);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum SolvedPart {
    /// Of a pad or a branch.
    Stub(Stub),
    Gap {
        /// The cut there with the gap filled.
        plain: SliceResult,
        detour: Detour,
        /// Those that take part of the current past it (metres).
        ground_vias: Vec<[f64; 2]>,
    },
    LeftOut,
}

impl SolvedVia {
    pub(crate) fn new(solved: SolvedVia25d, pair_coupling_f: [f64; 2]) -> Self {
        Self {
            model: solved.config,
            network: solved.network,
            pair_coupling_f,
            caveats: solved.caveats,
            fields: solved.slices.into(),
        }
    }

    /// Impedance of the whole via, see [`crate::ViaJumpResult::z0_ohms`].
    pub fn z0_ohms(&self) -> f64 {
        let [inductance_h, capacitance_f] = self.network.inductance_and_capacitance();
        (inductance_h / (capacitance_f + self.pair_coupling_f.iter().sum::<f64>())).sqrt()
    }
}

impl SolvedLumped {
    /// For a trace without it.
    pub const LEFT_OUT: Self = Self(SolvedPart::LeftOut);

    /// Of a pad or a branch, at low frequency (farads).
    pub fn capacitance_f(&self) -> Option<f64> {
        match &self.0 {
            SolvedPart::Stub(stub) => Some(stub.capacitance_f()),
            SolvedPart::Gap { .. } | SolvedPart::LeftOut => None,
        }
    }

    /// How much lower the inductance of the trace is at a pad (henries).
    pub(crate) fn less_inductance_h(&self) -> f64 {
        match &self.0 {
            SolvedPart::Stub(stub) => stub.less_inductance_h,
            SolvedPart::Gap { .. } | SolvedPart::LeftOut => 0.0,
        }
    }

    /// What a gap adds (henries).
    pub fn inductance_h(&self) -> Option<f64> {
        match &self.0 {
            SolvedPart::Gap { detour, .. } => Some(detour.inductance_h),
            SolvedPart::Stub(_) | SolvedPart::LeftOut => None,
        }
    }
}

impl TracePlan {
    /// Solves one of [`Self::segments`]. `cache` has the cuts that are solved, for those that look the same.
    pub fn solve_segment(
        &self,
        segment: &TraceSegment,
        cache: &mut SliceCache,
    ) -> Result<SolvedSegment, ImpedanceError> {
        match segment {
            TraceSegment::CrossSection(cut) => self.solve_cut(cut, cache).map(SolvedSegment::CrossSection),
            TraceSegment::ViaJump(via) => {
                self.solve_via(via, &via.model).map(|solved| SolvedSegment::ViaJump(Box::new(solved)))
            }
        }
    }

    pub fn solve_cut(
        &self,
        cut: &CrossSectionPlan,
        cache: &mut SliceCache,
    ) -> Result<CachedSliceImpedance, ImpedanceError> {
        if let Some(solved) = cache.get(&cut.signature) {
            return Ok(*solved);
        }
        let solved = self.prepare_cut(cut)?.run().map_err(ImpedanceError::Electrostatic)?;
        cache.insert(cut.signature.clone(), solved);
        Ok(solved)
    }

    /// `model` is that of `via`, or a changed one to see what it does to the trace.
    pub fn solve_via(&self, via: &ViaJumpPlan, model: &Via25dConfig) -> Result<SolvedVia, ImpedanceError> {
        if model.via.is_differential() != self.is_differential() {
            return Err(ImpedanceError::WrongPieces("a pair needs the model of a pair of vias, a trace that of one".into()));
        }
        let solved = via_25d::solve_sync(model).map_err(ImpedanceError::Via25d)?;
        Ok(SolvedVia::new(solved, self.via_coupling_f(via)))
    }

    /// Solves one of [`Self::lumped`]. With the cuts of the whole path in `cache`, its result is that of
    /// [`crate::TraceAnalysis`].
    pub fn solve_lumped(&self, lumped: &LumpedPlan, cache: &mut SliceCache) -> Result<SolvedLumped, ImpedanceError> {
        let foreign = || ImpedanceError::WrongPieces("a pad, branch or gap isn't one of this trace".into());
        let part = if lumped.kind == LumpedKind::PlaneGap {
            let gap = self.features.plane_gaps.get(lumped.index).ok_or_else(foreign)?;
            // The same cut with the gap filled
            const FILL_M: f64 = 20.0e-3;
            let mut filled = (*self.board).clone();
            for layer in filled.layers.iter_mut().filter(|layer| layer.stackup_row == gap.layer) {
                let [min, max] = [-FILL_M, FILL_M].map(|d| gap.at.map(|v| v + d));
                let fill = CopperFeature::rect_pour(min, max, "");
                layer.features = vec![CopperFeature { net: None, ..fill }];
            }
            let path = &self.features.setup.paths[0];
            let references = ReferenceNets::new(&filled, self.features.setup.config.reference_nets.as_deref());
            let line = CutLine {
                center: gap.at,
                direction: gap.across,
                layer: gap.trace_layer,
                nets: SignalNets::Single(&path.net),
            };
            let mut plain = solve_cross_section(&filled, &references, line, &self.cuts, Some(cache))?;
            plain.distance_m = 0.5 * (gap.range_m[0] + gap.range_m[1]);
            let (detour, ground_vias) = GapSolver(gap).solve(&self.board, &self.features.references, path);
            SolvedPart::Gap { plain, detour, ground_vias }
        } else {
            let stub = self.features.stubs.get(lumped.index).ok_or_else(foreign)?;
            SolvedPart::Stub(self.stub_solver(stub.path).solve(stub, cache)?)
        };
        Ok(SolvedLumped(part))
    }

    /// The field of a cut, for any thread.
    pub(crate) fn prepare_cut(&self, cut: &CrossSectionPlan) -> Result<Solve2d<CachedSliceImpedance>, ImpedanceError> {
        let line = CutLine { center: cut.pos, direction: cut.cut_dir, layer: cut.layer, nets: self.signal_nets() };
        let layout = self.features.measure_cut(&self.board, line, cut.distance_m, self.cuts.half_width_m)?;
        CutScene::new(&self.board.stackup, layout, line.nets, &self.cuts).prepare_impedance()
    }

    /// [`SolvedVia::pair_coupling_f`]
    pub(crate) fn via_coupling_f(&self, via: &ViaJumpPlan) -> [f64; 2] {
        [via.entry_layer, via.exit_layer].map(|layer| self.stub_solver(0).via_coupling_f(layer, &via.barrels))
    }

    fn stub_solver(&self, path: usize) -> StubSolver<'_> {
        StubSolver::new(&self.board, &self.features, path, &self.cuts)
    }
}
