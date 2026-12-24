//! Solves the pieces of a [`TracePlan`], each on its own. [`TracePlan::cascade`] joins them.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::sync::Arc;

use electrostatic_2d::Solve2d;
use via_25d::{SolvedSlice2d, Via25dConfig, Via25dResults, ViaNetworkModel};

use crate::{
    error::PcbImportError,
    geometry::CopperFeature,
    plane_gaps::Detour,
    slicer::{
        CachedSliceImpedance, SignalNets, SliceCache, SliceResult, build_cross_section_scene, prepare_impedance,
        solve_cross_section,
    },
    stubs::{Stub, StubSolver},
    trace_plan::{CrossSectionPlan, LumpedPlan, LumpedWork, TracePlan, TraceSegment},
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
    pub(crate) fn new(results: Via25dResults, pair_coupling_f: [f64; 2]) -> Self {
        Self {
            model: results.config,
            network: results.network,
            pair_coupling_f,
            caveats: results.caveats,
            fields: results.slices.into(),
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
    ) -> Result<SolvedSegment, PcbImportError> {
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
    ) -> Result<CachedSliceImpedance, PcbImportError> {
        if let Some(solved) = cache.get(&cut.signature) {
            return Ok(*solved);
        }
        let solved = self.prepare_cut(cut)?.run().map_err(PcbImportError::Electrostatic)?;
        cache.insert(cut.signature.clone(), solved);
        Ok(solved)
    }

    /// `model` is that of `via`, or a changed one to see what it does to the trace.
    pub fn solve_via(&self, via: &ViaJumpPlan, model: &Via25dConfig) -> Result<SolvedVia, PcbImportError> {
        if model.via.is_differential() != self.is_differential() {
            return Err(PcbImportError::WrongPieces("a pair needs the model of a pair of vias, a trace that of one".into()));
        }
        let results = model.prepare().and_then(|solve| solve.run()).map_err(PcbImportError::Via25d)?;
        Ok(SolvedVia::new(results, self.via_coupling_f(via)))
    }

    /// Solves one of [`Self::lumped`]. With the cuts of the whole path in `cache`, its result is that of
    /// [`crate::TraceAnalysis`].
    pub fn solve_lumped(&self, lumped: &LumpedPlan, cache: &mut SliceCache) -> Result<SolvedLumped, PcbImportError> {
        let part = match &lumped.work {
            LumpedWork::Stub { path, stub } => SolvedPart::Stub(self.stub_solver(*path).solve(stub, cache)?),
            LumpedWork::Gap(gap) => {
                // The same cut with the gap filled
                const FILL_M: f64 = 20.0e-3;
                let mut filled = (*self.board).clone();
                for layer in filled.layers.iter_mut().filter(|layer| layer.stackup_row == gap.layer) {
                    let [min, max] = [-FILL_M, FILL_M].map(|d| gap.at.map(|v| v + d));
                    let fill = CopperFeature::rect_pour(min, max, "");
                    layer.features = vec![CopperFeature { net: None, ..fill }];
                }
                let nets = SignalNets::Single(&self.paths[0].net);
                let middle_m = 0.5 * (gap.range_m[0] + gap.range_m[1]);
                let plain = solve_cross_section(
                    &filled,
                    middle_m,
                    gap.at,
                    gap.across,
                    gap.trace_layer,
                    nets,
                    &self.config,
                    Some(cache),
                )?;
                let (detour, ground_vias) = gap.solve(&self.board, &self.references, &self.paths[0]);
                SolvedPart::Gap { plain, detour, ground_vias }
            }
        };
        Ok(SolvedLumped(part))
    }

    /// The field of a cut, for any thread.
    pub(crate) fn prepare_cut(&self, cut: &CrossSectionPlan) -> Result<Solve2d<CachedSliceImpedance>, PcbImportError> {
        let (scene, mesher, layout) =
            build_cross_section_scene(&self.board, cut.pos, cut.cut_dir, cut.layer, self.signal_nets(), &self.config)?;
        prepare_impedance(&scene, &mesher, &layout)
    }

    /// [`SolvedVia::pair_coupling_f`]
    pub(crate) fn via_coupling_f(&self, via: &ViaJumpPlan) -> [f64; 2] {
        [via.entry_layer, via.exit_layer].map(|layer| self.stub_solver(0).via_coupling_f(layer, &via.barrels))
    }

    fn stub_solver(&self, path: usize) -> StubSolver<'_> {
        StubSolver {
            board: &self.board,
            path: &self.paths[path],
            paths: &self.paths,
            config: &self.config,
            references: &self.references,
        }
    }
}
