//! Solving a [`Via25dConfig`] on this thread ([`run_sync`]) or in the background ([`Via25dConfig::start`]).
//!
//! Design overview: @design(via_25d_solver), and @design(web_workers) for the jobs.

use std::f64::consts::PI;

use electrostatic_2d::{
    EPSILON_0, Solve2d, SolveJob, SolveOutput, TemResults2d,
};
use job_pool::{Job, JobContext, JobError, JobHandle, Priority, submit_with};
use serde::{Deserialize, Serialize};
use via_design::{FeedEnd, FeedSizing, FeedSolution, KnownFeeds, TraceWidth, ViaConfig, feed_key};

use crate::{
    Via25dConfig,
    cascade::{BendInductance, LayerCapacitance, build_network_model, extract_layer_capacitances},
    results::{SolvedSlice2d, SolvedVia25d, Via25dResults},
    slices::{SideModelGeometry, mesh_side, mesh_top_antipad, mesh_top_core, with_round_antipads},
};

/// Estimates the equivalent coaxial return radius `r_cyl` for the axisymmetric side solve from
/// `via.coax_z0_2d()` (fast BEM) or falls back to `via.return_vias.distance_m`.
fn initial_return_cyl_r(via: &ViaConfig) -> f64 {
    if let Some(Ok(z_bem)) = via.coax_z0_2d() {
        let er = f64::from(via.core_er());
        // Single-ended: Z0 = (eta0 / (2*pi*sqrt(er))) * ln(r_eq / r_b)
        // Differential: Z_odd = Z_diff / 2
        let z_single = if via.is_differential() {
            0.5 * z_bem
        } else {
            z_bem
        };
        let c_per_m = er.sqrt() / (rf_math::C0_SI * z_single);
        let ln_r = (2.0 * PI * EPSILON_0 * er / c_per_m).clamp(0.1, 4.0);
        let r_eq = via.barrel_radius_m() * ln_r.exp();
        if r_eq.is_finite() && r_eq > via.barrel_radius_m() {
            return r_eq;
        }
    }
    via.return_vias.distance_m
}

/// Honest physics caveats where the v1 2.5D cascaded model can diverge from full 3D FDTD.
fn build_caveats(via: &ViaConfig) -> Vec<String> {
    let mut caveats = Vec::new();
    let n_planes = via
        .stackup
        .layers
        .iter()
        .filter(|l| l.is_plane())
        .count();
    let n_ret = via.return_via_positions_rel().len();
    if n_planes == 0 {
        caveats.push(
            "2-layer board without internal ground planes: return current loops through the \
             coplanar pour and return vias; check the coupling in 3D."
                .to_owned(),
        );
    } else if n_ret <= 2 {
        caveats.push(format!(
            "Only {n_ret} return via(s): radial parallel-plate radiation is modelled (open-plane \
             Z_pp), but finite board-edge cavity resonances are omitted; check with 3D."
        ));
    }
    if via.f_max_hz > via.core_cutoff_hz() && via.core_cutoff_hz().is_finite() {
        caveats.push(format!(
            "f_max ({:.1} GHz) exceeds the core parallel-plate cutoff ({:.1} GHz); above cutoff, \
             plane cavity modes dominate in 3D.",
            via.f_max_hz * 1e-9,
            via.core_cutoff_hz() * 1e-9
        ));
    }
    caveats
}

/// One of the cuts through a via that are solved, each on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Cut {
    /// The barrels and return vias from above.
    Core,
    /// The barrel from the side.
    Side,
    /// A plane's antipad from above.
    Antipad,
}

#[derive(Serialize, Deserialize)]
pub(crate) enum SolvedCut {
    FromAbove(Box<TemResults2d>),
    Side(Box<SolvedSide>),
}

#[derive(Serialize, Deserialize)]
pub(crate) struct SolvedSide {
    slice: SolvedSlice2d,
    geometry: SideModelGeometry,
    /// Of one barrel to everything else (farads).
    capacitance_f: f64,
    /// At the entry and the exit.
    bends: [Option<BendInductance>; 2],
    /// Of one barrel, for each copper row.
    layer_caps: Vec<LayerCapacitance>,
}

/// Meshes and solves one cut of a via.
#[derive(Serialize, Deserialize)]
pub(crate) struct SolveCut {
    config: Via25dConfig,
    cut: Cut,
    /// Return vias keep clear of the traces, so where they are depends on the widths.
    feeds: KnownFeeds,
}

impl Job for SolveCut {
    const NAME: &'static str = "solve a cut of a via";
    type Output = SolvedCut;
    type Error = String;

    fn run(self, _: &JobContext) -> Result<SolvedCut, JobError<String>> {
        self.feeds.with(|| self.config.solve_cut(self.cut)).map_err(JobError::Failed)
    }
}

impl Via25dConfig {
    fn cuts(&self) -> Vec<Cut> {
        let mut cuts = vec![Cut::Core, Cut::Side];
        // Where the drill goes through a plane
        cuts.extend(self.via.has_antipad().then_some(Cut::Antipad));
        cuts
    }

    fn solve_cut(&self, cut: Cut) -> Result<SolvedCut, String> {
        let from_above = |meshed| {
            let signals: &[&str] = if self.via.is_differential() { &["sig_p", "sig_n"] } else { &["sig"] };
            Ok(SolvedCut::FromAbove(Box::new(Solve2d::tem(meshed, "gnd", signals)?.run()?)))
        };
        match cut {
            Cut::Core => from_above(mesh_top_core(self)?),
            Cut::Antipad => from_above(mesh_top_antipad(self)?),
            Cut::Side => Ok(SolvedCut::Side(Box::new(self.solve_side()?))),
        }
    }

    fn solve_side(&self) -> Result<SolvedSide, String> {
        let round = with_round_antipads(self)?;
        let (scene, discrete, mesh, geometry) = mesh_side(&round, initial_return_cyl_r(&self.via))?;
        let barrel = scene.net_by_name("via").ok_or("the side cut has no net 'via'")?;
        let job = SolveJob::SolveNets { scene: discrete.clone(), excitations: vec![vec![(barrel, 1.0)]] };
        let SolveOutput::Solutions(mut solutions) = job.execute()? else {
            return Err("the side cut gave something other than fields".to_owned());
        };
        let field = solutions.pop().ok_or("the side cut gave no field")?;
        Ok(SolvedSide {
            capacitance_f: field.conductor_charge(discrete.net_nodes(barrel).iter().copied()),
            bends: FeedEnd::ALL.map(|end| BendInductance::of(&round.via, end)),
            layer_caps: extract_layer_capacitances(&self.via, &geometry, &discrete, &field, barrel),
            slice: SolvedSlice2d {
                name: "Via Side (R–Z)".to_owned(),
                scene,
                discrete,
                mesh,
                solutions: vec![("Via (+1 V)".to_owned(), field)],
            },
            geometry,
        })
    }

    /// The circuit of the via, from the traces at both ends and the solved [`Self::cuts`]. Solves no field. Has to be
    /// called with [`KnownFeeds`] of these traces.
    fn join(&self, [entry_feed, exit_feed]: [FeedSolution; 2], cuts: Vec<SolvedCut>) -> Result<SolvedVia25d, String> {
        let via = &self.via;
        let mut cuts = cuts.into_iter();
        let (Some(SolvedCut::FromAbove(core)), Some(SolvedCut::Side(side))) = (cuts.next(), cuts.next()) else {
            return Err("a cut of the via is missing".to_owned());
        };
        let antipad = match cuts.next() {
            Some(SolvedCut::FromAbove(antipad)) => Some(*antipad),
            _ => None,
        };
        let modes = core.modes();
        let core_z_ohms = if via.is_differential() { modes.differential() } else { modes.single }
            .ok_or("top core TEM solve produced no driven mode")?
            .z0_ohms;
        let network = build_network_model(
            via,
            &side.geometry,
            [entry_feed, exit_feed],
            core_z_ohms,
            f64::from(via.core_er()),
            &side.layer_caps,
            side.bends,
        )?;

        let from_above = |name: &str, tem: &TemResults2d| SolvedSlice2d {
            name: name.to_owned(),
            scene: tem.scene.clone(),
            discrete: tem.discrete.clone(),
            mesh: tem.mesh.clone(),
            solutions: tem.solutions.clone(),
        };
        let mut slices = vec![side.slice, from_above("Via Core Top (X–Y)", &core)];
        if let Some(antipad) = &antipad {
            slices.push(from_above("Plane Antipad Top (X–Y)", antipad));
        }
        Ok(SolvedVia25d {
            config: self.clone(),
            network,
            entry_feed,
            exit_feed,
            top_core_tem: *core,
            top_antipad_tem: antipad,
            total_side_capacitance_f: side.capacitance_f,
            slices,
            caveats: build_caveats(via),
        })
    }

    /// Solves on the [`job_pool`]: all cuts at once, and the traces that weren't solved before. Those come first if
    /// the cuts depend on a width that isn't known yet. `on_progress` is called after each, for example to request a
    /// repaint. Gives the same as [`run_sync`].
    pub fn start(&self, on_progress: impl Fn() + Clone + Send + 'static) -> Result<RunningVia25d, String> {
        self.validate()?;
        let mut running = RunningVia25d {
            config: self.clone(),
            feeds: [None; 2],
            solving_feeds: [None, None],
            cuts: Vec::new(),
            on_progress: Box::new(move || Box::new(on_progress.clone())),
            is_done: false,
        };
        running.poll_parts()?;
        Ok(running)
    }
}

type OnDone = Box<dyn FnOnce() + Send>;

/// A 2.5D via that is solved in the background. Dropping it stops it.
pub struct RunningVia25d {
    config: Via25dConfig,
    feeds: [Option<FeedSolution>; 2],
    solving_feeds: [Option<FeedSizing>; 2],
    /// Empty until the widths of the feeds are known.
    cuts: Vec<(JobHandle<SolveCut>, Option<SolvedCut>)>,
    on_progress: Box<dyn Fn() -> OnDone>,
    is_done: bool,
}

impl RunningVia25d {
    /// The results once everything is done, and `None` before and after that. Never blocks.
    pub fn poll(&mut self) -> Option<Result<Via25dResults, String>> {
        self.poll_solved().map(|solved| solved?.synthesize())
    }

    /// Like [`Self::poll`], for a via that is a part of something longer.
    pub fn poll_solved(&mut self) -> Option<Result<SolvedVia25d, String>> {
        if self.is_done {
            return None;
        }
        let results = self.poll_parts().transpose()?;
        self.is_done = true;
        self.solving_feeds = [None, None];
        self.cuts.clear();
        Some(results)
    }

    fn poll_parts(&mut self) -> Result<Option<SolvedVia25d>, String> {
        self.poll_feeds()?;
        // Each step uses the same widths, also if the cache was emptied since the last one
        self.known_feeds().with(|| self.poll_cuts())
    }

    fn known_feeds(&self) -> KnownFeeds {
        KnownFeeds::new(&self.config.via, self.feeds)
    }

    fn poll_cuts(&mut self) -> Result<Option<SolvedVia25d>, String> {
        let is_width_known = |(end, feed): (FeedEnd, &Option<_>)| feed.is_some() || !self.config.via.has_auto_width(end);
        if self.cuts.is_empty() {
            if !FeedEnd::ALL.into_iter().zip(&self.feeds).all(is_width_known) {
                return Ok(None);
            }
            self.cuts = self.config.cuts().into_iter().map(|cut| (self.submit(cut), None)).collect();
            return Ok(None);
        }
        for (job, cut) in &mut self.cuts {
            if let Some(result) = job.try_take() {
                *cut = Some(result.map_err(|e| e.to_string())?);
            }
        }
        let [Some(entry), Some(exit)] = self.feeds else { return Ok(None) };
        if self.cuts.iter().any(|(_, cut)| cut.is_none()) {
            return Ok(None);
        }
        let cuts = std::mem::take(&mut self.cuts).into_iter().filter_map(|(_, cut)| cut).collect();
        self.config.join([entry, exit], cuts).map(Some)
    }

    fn submit(&self, cut: Cut) -> JobHandle<SolveCut> {
        let feeds = KnownFeeds::of(&self.config.via);
        let job = SolveCut { config: self.config.clone(), cut, feeds };
        submit_with(Priority::First, job).on_done((self.on_progress)())
    }

    fn poll_feeds(&mut self) -> Result<(), String> {
        for (i, end) in FeedEnd::ALL.into_iter().enumerate() {
            if self.feeds[i].is_none() {
                self.known_feeds().with(|| self.poll_feed(i, end))?;
            }
        }
        Ok(())
    }

    fn poll_feed(&mut self, i: usize, end: FeedEnd) -> Result<(), String> {
        let via = &self.config.via;
        // The exit may be the same line as the entry, or take its width from it
        let needs_entry = via.exit_trace_width == Some(TraceWidth::SameAsEntry)
            || feed_key(via, FeedEnd::Exit) == feed_key(via, FeedEnd::Entry);
        if end == FeedEnd::Exit && self.feeds[0].is_none() && needs_entry {
            return Ok(());
        }
        if let Some(solving) = &mut self.solving_feeds[i] {
            self.feeds[i] = solving.poll().transpose()?;
        } else if let Some(known) = via.solved_feed(end) {
            self.feeds[i] = Some(known?);
        } else {
            self.solving_feeds[i] = Some(FeedSizing::start(via, end, (self.on_progress)())?);
        }
        Ok(())
    }
}

/// Meshes and solves a 2.5D via on this thread.
pub fn run_sync(config: &Via25dConfig) -> Result<Via25dResults, String> {
    solve_sync(config)?.synthesize()
}

/// Like [`run_sync`], for a via that is a part of something longer.
pub fn solve_sync(config: &Via25dConfig) -> Result<SolvedVia25d, String> {
    config.validate()?;
    let via = &config.via;
    let entry = via.solve_feed_2d(FeedEnd::Entry)?;
    // The exit can have the width of the entry
    let exit = KnownFeeds::new(via, [Some(entry), None]).with(|| via.solve_feed_2d(FeedEnd::Exit))?;
    KnownFeeds::new(via, [Some(entry), Some(exit)]).with(|| {
        let cuts = config.cuts().into_iter().map(|cut| config.solve_cut(cut)).collect::<Result<_, _>>()?;
        config.join([entry, exit], cuts)
    })
}

#[cfg(test)]
mod tests {
    use via_design::ViaPreset;

    use super::*;

    /// A trace on a board has its width, so only the impedance of the via's traces is left to solve.
    #[test]
    fn cuts_only_wait_for_a_width_that_is_not_known() {
        let mut config = Via25dConfig::from_preset(ViaPreset::FourLayer);
        // No other test solves these traces
        config.via.set_target_ohms(51.7);
        assert!(config.start(|| ()).unwrap().cuts.is_empty());

        config.via.trace_width = TraceWidth::FixedM(0.2317e-3);
        config.via.exit_trace_width = Some(TraceWidth::SameAsEntry);
        let mut running = config.start(|| ()).unwrap();
        assert!(running.solving_feeds[0].is_some());
        assert_eq!(running.cuts.len(), config.cuts().len());
        let solved = loop {
            if let Some(solved) = running.poll_solved() {
                break solved.unwrap();
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        assert_eq!(solved.network, solve_sync(&config).unwrap().network);
        assert!(running.poll_solved().is_none(), "it is given once");
    }
}
