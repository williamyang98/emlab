//! Feed trace widths and impedances from the [`transmission_line_2d`] solver.
//!
//! Each feed is solved as the 2D cross-section of its own line: the via's stackup, the feed's
//! signal layer, one trace or the pair, and the ground pour as grounded coplanar copper when that
//! layer is poured (the fence and return vias hold it at ground). That covers what the textbook
//! formulas don't: offset striplines between unequal dielectrics, coupled striplines, and coplanar
//! ground.
//!
//! A solve takes from a fraction of a second to a few seconds, so results are kept, keyed by the
//! cross-section and the width or target, in a cache shared by every thread. Anything that only
//! draws or checks the design uses the solved width when there is one and the formula until then
//! ([`ViaConfig::trace_width_at`]). [`ViaConfig::build`] solves first, so a simulation always gets
//! the solved width. [`FeedSizing`] runs a solve step by step in the background for the page.

use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

use electrostatic_2d::{RunningSolve2d, TemResults2d};
use rf_math::{LineParam, LineTarget, ParamSearch, SearchSpec, SearchStatus};
use pcb_stackup::CopperContent;
use transmission_line_2d::{CoplanarGuard2d, SignalTopology2d, TransmissionLine2dConfig};

use crate::config::{FeedEnd, TraceWidth, ViaConfig, ViaTopology};

/// Impedance tolerance of a width solve (ohms).
pub const FEED_WIDTH_TOLERANCE_OHMS: f64 = 0.25;

/// A feed line from the 2D solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedSolution {
    /// Trace width (metres): solved for the target, or as set.
    pub width_m: f64,
    /// `Z0`, or `Z_diff` for a pair (ohms).
    pub z_ohms: f64,
    /// Effective permittivity (of the odd mode for a pair).
    pub eps_eff: f64,
}

impl FeedSolution {
    fn from_results(width_m: f64, results: &TemResults2d) -> Result<Self, String> {
        let modes = results.modes();
        let mode = modes
            .single
            .or_else(|| modes.differential())
            .ok_or("the 2D solve gave no line mode")?;
        Ok(Self {
            width_m,
            z_ohms: mode.z0_ohms,
            eps_eff: mode.eps_eff,
        })
    }

    pub fn phase_velocity_m_s(&self) -> f64 {
        rf_math::C0_SI / self.eps_eff.sqrt()
    }
}

/// What a feed solve is asked for.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ask {
    /// The width that gives this impedance.
    Target(f64),
    /// The impedance of this width.
    Width(f64),
}

type Cache = Mutex<HashMap<String, Result<FeedSolution, String>>>;

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cached(key: &str) -> Option<Result<FeedSolution, String>> {
    cache().lock().ok()?.get(key).cloned()
}

fn store(key: String, value: Result<FeedSolution, String>) {
    if let Ok(mut c) = cache().lock() {
        // Plenty for a session of edits; dropping everything now and then is fine.
        if c.len() >= 256 {
            c.clear();
        }
        c.insert(key, value);
    }
}

impl ViaConfig {
    /// The 2D cross-section of the feed at `end` with traces `width_m` wide.
    pub fn feed_line_2d(&self, end: FeedEnd, width_m: f64) -> Result<TransmissionLine2dConfig, String> {
        let layer = self.feed_idx(end).ok_or("the feed layer is not a signal layer")?;
        let feed = self.feed(end).ok_or("the feed has no reference plane")?;
        let topology = match self.topology {
            ViaTopology::SingleEnded => SignalTopology2d::SingleEnded { width_m },
            ViaTopology::Differential { trace_gap_m, .. } => {
                SignalTopology2d::DifferentialPair { width_m, gap_m: trace_gap_m }
            }
        };
        let coplanar_guard = self.pour_layer_indices().contains(&layer).then_some(CoplanarGuard2d {
            gap_m: self.pour.trace_gap_m,
            guard_width_m: None,
        });
        // Under the trace, other layers' ground is solid, pour or plane alike, so the cross-section
        // has planes there; its own layer's pour is the coplanar guard.
        let mut stackup = self.stackup.clone();
        let mut active = None;
        for i in 0..stackup.layers.len() {
            let content = if i == layer {
                CopperContent::SIGNAL
            } else if stackup.layers[i].is_ground() {
                CopperContent::GROUND
            } else {
                continue;
            };
            stackup.set_copper_content(i, content, &mut active);
        }
        // The 2D solver wants a plane below the trace. A bottom-layer microstrip has its plane
        // above, so it is solved on the board turned over, which is the same line.
        let mut signal_layer_index = layer;
        if !stackup.layers[layer + 1..].iter().any(|l| l.is_plane()) {
            stackup.layers.reverse();
            signal_layer_index = stackup.layers.len() - 1 - layer;
        }
        // Names don't change the line, and without them a board's matching top and bottom feeds
        // share one solve.
        for (i, l) in stackup.layers.iter_mut().enumerate() {
            l.name = format!("layer {i}");
        }
        // Cells fine enough for the trace's height above its plane, which sets its field.
        // Rounded to a nanometre: the error in subtracting heights differs from layer to layer, and would give
        // equal lines a solve each.
        let h = (((feed.z_m - feed.ref_z_m).abs() * 1e9).round() / 1e9).max(10e-6);
        let base = TransmissionLine2dConfig::default();
        Ok(TransmissionLine2dConfig {
            label: "via feed".to_owned(),
            stackup,
            signal_layer_index,
            topology,
            coplanar_guard,
            broadside: None,
            resolution_m: (h / 10.0).clamp(5e-6, 50e-6),
            max_cell_m: (4.0 * h).clamp(0.1e-3, 0.4e-3),
            side_margin_m: (12.0 * h).max(2.0e-3),
            air_above_m: (8.0 * h).max(1.6e-3),
            ..base
        })
    }

    fn feed_ask(&self, end: FeedEnd) -> Result<Ask, String> {
        match self.trace_width_setting(end) {
            TraceWidth::AutoTargetOhms(z) if z.is_finite() && z > 0.0 => Ok(Ask::Target(z)),
            TraceWidth::FixedM(w) if w.is_finite() && w > 0.0 => Ok(Ask::Width(w)),
            _ => Err("the trace width or target impedance must be positive".to_owned()),
        }
    }

    /// The cache key of the feed at `end`: its cross-section and what is asked of it.
    fn feed_key(&self, end: FeedEnd) -> Result<String, String> {
        let ask = self.feed_ask(end)?;
        let line = self.feed_line_2d(end, 1.0)?;
        Ok(format!("{ask:?} {line:?}"))
    }

    /// The 2D solution of the feed at `end` if it has been solved (`None` until then).
    pub fn solved_feed(&self, end: FeedEnd) -> Option<Result<FeedSolution, String>> {
        cached(&self.feed_key(end).ok()?)
    }

    /// Solves the feed at `end` on this thread (or returns the kept solution): the width for the
    /// target impedance, or the impedance of the set width.
    pub fn solve_feed_2d(&self, end: FeedEnd) -> Result<FeedSolution, String> {
        let key = self.feed_key(end)?;
        if let Some(hit) = cached(&key) {
            return hit;
        }
        let mut sizing = FeedSizing::new(self, end)?;
        let solution = loop {
            if let Some(done) = sizing.step_blocking() {
                break done;
            }
        };
        store(key, solution.clone());
        solution
    }

    /// Solves the traces whose width is for a target impedance, on this thread (see
    /// [`Self::solve_feed_2d`]).
    pub fn solve_auto_widths_2d(&self) -> Result<(), String> {
        for end in FeedEnd::ALL {
            if self.has_auto_width(end) {
                self.solve_feed_2d(end)?;
            }
        }
        Ok(())
    }
}

/// A feed solve driven a step at a time: [`Self::poll`] in the background for the page, or
/// [`ViaConfig::solve_feed_2d`] on this thread.
pub struct FeedSizing {
    key: String,
    ask: Ask,
    search: Option<ParamSearch<TransmissionLine2dConfig>>,
    /// The cross-section being solved now, and its background solve when polled.
    current: Option<(TransmissionLine2dConfig, Option<RunningSolve2d<TemResults2d>>)>,
    done: Option<Result<FeedSolution, String>>,
}

impl FeedSizing {
    /// Sets up the solve of the feed at `end`, from the formula's width when solving for a
    /// target.
    pub fn new(config: &ViaConfig, end: FeedEnd) -> Result<Self, String> {
        let key = config.feed_key(end)?;
        let ask = config.feed_ask(end)?;
        let (search, first) = match ask {
            Ask::Width(w) => (None, config.feed_line_2d(end, w)?),
            Ask::Target(z) => {
                let base = config.feed_line_2d(end, config.formula_trace_width_at(end)?)?;
                let target = if config.is_differential() { LineTarget::ZDiff } else { LineTarget::Z0 };
                let spec = SearchSpec::new(
                    &base,
                    LineParam::TraceWidth,
                    target,
                    z,
                    FEED_WIDTH_TOLERANCE_OHMS,
                );
                let search = ParamSearch::new(&base, spec)?;
                let first = search.next_config().ok_or("the width search has nothing to try")?;
                (Some(search), first)
            }
        };
        Ok(Self {
            key,
            ask,
            search,
            current: Some((first, None)),
            done: None,
        })
    }

    /// Takes in the results of the cross-section being solved: the finished solution, or `None`
    /// with the next cross-section lined up.
    fn record(
        &mut self,
        line: TransmissionLine2dConfig,
        results: Result<TemResults2d, String>,
    ) -> Option<Result<FeedSolution, String>> {
        let width = match line.topology {
            SignalTopology2d::SingleEnded { width_m }
            | SignalTopology2d::DifferentialPair { width_m, .. } => width_m,
        };
        let finish = |r: Result<FeedSolution, String>| Some(r);
        let results = match results {
            Ok(r) => r,
            Err(e) => return finish(Err(format!("2D feed solve failed: {e}"))),
        };
        let Some(search) = &mut self.search else {
            return finish(FeedSolution::from_results(width, &results));
        };
        if let Err(e) = search.record(line, results) {
            return finish(Err(e));
        }
        if let Some(next) = search.next_config() {
            self.current = Some((next, None));
            return None;
        }
        let converged = matches!(search.status(), SearchStatus::Converged { .. });
        let Some(best) = search.best() else {
            return finish(Err("the width search found nothing".to_owned()));
        };
        let target = match self.ask {
            Ask::Target(z) => z,
            Ask::Width(_) => unreachable!("a set width needs no search"),
        };
        if !converged && best.target_error.abs() > 2.0 * FEED_WIDTH_TOLERANCE_OHMS {
            return finish(Err(format!(
                "no trace width gives {target:.1} Ω here: the nearest is {:.1} Ω",
                best.measured_value
            )));
        }
        finish(FeedSolution::from_results(best.param_value, &best.results))
    }

    /// Solves the next cross-section on this thread.
    fn step_blocking(&mut self) -> Option<Result<FeedSolution, String>> {
        if let Some(done) = &self.done {
            return Some(done.clone());
        }
        let (line, _) = self.current.take()?;
        let results = line.prepare().and_then(|s| s.run());
        let out = self.record(line, results);
        self.done.clone_from(&out);
        out
    }

    /// Advances the solve in the background without blocking. `on_progress` is called when a
    /// solve step finishes (to request a repaint). Returns the solution once it is done, and
    /// keeps it in the shared cache.
    pub fn poll(&mut self, on_progress: impl Fn() + Clone + Send + 'static) -> Option<Result<FeedSolution, String>> {
        if let Some(done) = &self.done {
            return Some(done.clone());
        }
        let (line, running) = self.current.as_mut()?;
        if running.is_none() {
            match line.prepare() {
                Ok(solve) => *running = Some(solve.start(on_progress)),
                Err(e) => {
                    let out = Err(format!("2D feed solve failed: {e}"));
                    self.done = Some(out.clone());
                    store(self.key.clone(), out.clone());
                    return Some(out);
                }
            }
        }
        let results = running.as_mut()?.poll()?;
        let (line, _) = self.current.take()?;
        let out = self.record(line, results)?;
        self.done = Some(out.clone());
        store(self.key.clone(), out.clone());
        Some(out)
    }

    /// The cache key this solve fills, to tell whether it is still the one wanted.
    pub fn key(&self) -> &str {
        &self.key
    }
}

/// The cache key of the feed at `end` of `config`, or `None` when it has no valid feed.
pub fn feed_key(config: &ViaConfig, end: FeedEnd) -> Option<String> {
    config.feed_key(end).ok()
}
