//! [`TraceProfileResults`]: the impedance along the path, its vias, and what a pulse sees of it.
//!
//! @design(trace_impedance)

use std::{ops::Range, sync::Arc};

use pcb_features::PathCoverage;
use rf_math::{Complex64, TdrProfile};
use via_25d::{SolvedSlice2d, ViaPart};

use crate::{cross_section::SliceResult, plane_gaps::PlaneGapResult, stubs::StubResult};

/// Summary of one via jump detected and solved along a traced path.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaJumpResult {
    /// Distance along the path where this via jump occurs (metres).
    pub distance_m: f64,
    /// Height between the two trace layers (metres).
    pub length_m: f64,
    /// Via centre `(x, y)` (or midpoint of differential pair) in board coordinates (metres).
    pub center: [f64; 2],
    pub entry_layer: usize,
    pub exit_layer: usize,
    pub drill_diameter_m: f64,
    /// That of the entry layer (metres).
    pub pad_diameter_m: f64,
    /// That of each copper layer where the via has a pad, by its stackup row, from the top down (metres).
    pub pads: Vec<(usize, f64)>,
    /// That of the first plane that it goes through, or of the pour without one (metres).
    pub antipad_diameter_m: f64,
    pub return_via_count: usize,
    /// Centre of the via, or of the two of a pair, in board coordinates (metres).
    pub barrels: Vec<[f64; 2]>,
    /// Centres of the ground vias that the model takes into account (metres).
    pub return_vias: Vec<[f64; 2]>,
    /// The via's model stands for everything within this radius of its barrels (metres). There are no
    /// cross-sections there.
    pub zone_radius_m: f64,
    /// Core impedance (`Z0` or `Z_diff`) predicted by `via_25d` (ohms).
    pub core_z_ohms: f64,
    /// Impedance of the whole via (ohms), from the inductance and capacitance of all of [`Self::parts`]. A pulse
    /// sees less of it, the shorter the via is.
    pub z0_ohms: f64,
    /// Differential via pitch (metres), if differential.
    pub via_pitch_m: Option<f64>,
    /// Capacitance between the two sides of a pair on the entry and on the exit layer (farads): from each pad to
    /// the other pad and trace. The core doesn't have it. 0 if single-ended.
    pub pair_coupling_f: [f64; 2],
    /// What its model is a cascade of, from the entry to the exit.
    pub parts: Vec<ViaPart>,
}

/// A stretch of a single trace without ground above or below, where the closest copper is another signal.
///
/// A cut holds all other traces at 0 V. With a plane close by, that hardly matters: 0.2 mm above the plane, with
/// another trace 0.15 mm away, it reads 3 % low. Without one, the return current is mostly in that trace, and the
/// impedance depends on what is at its ends. In 3D, it is half-way to that beside a floating trace if they are
/// matched, and more if they are open.
#[derive(Clone, Debug, PartialEq)]
pub struct BorrowedGround {
    /// From where to where along the path (metres).
    pub range_m: [f64; 2],
    /// The nets that stand in for ground.
    pub nets: Vec<String>,
}

/// Shorter stretches than this without ground hardly show in a pulse (metres).
const MIN_BORROWED_M: f64 = 1.0e-3;

/// Complete output of profiling a single-ended or differential trace (with any via jumps) on a
/// [`PcbBoard`](pcb_import::PcbBoard).
#[derive(Clone, Debug)]
pub struct TraceProfileResults {
    pub net_names: Vec<String>,
    /// What the path of each of the nets covers, and what it leaves out.
    pub coverage: Vec<PathCoverage>,
    pub is_differential: bool,
    pub target_z0_ohms: f64,
    pub total_length_m: f64,
    /// Spatial 2D cross-section impedance samples along every trace span.
    pub samples: Vec<SliceResult>,
    /// Solved 2.5D via jumps along the path.
    pub via_jumps: Vec<ViaJumpResult>,
    /// The solved fields of each of the vias, in the order of [`ViaField`](via_25d::ViaField), and then that of an antipad if it has one.
    pub via_fields: Vec<Arc<[SolvedSlice2d]>>,
    /// The branches and pads that load the trace, along the path. Empty without
    /// [`TraceConfig::branches`](pcb_features::TraceConfig::branches).
    pub stubs: Vec<StubResult>,
    /// Gaps in the planes under a single trace, which the return current goes round. The cuts over them don't have
    /// that detour, but [`Self::tdr`] and the S-parameters do.
    pub plane_gaps: Vec<PlaneGapResult>,
    /// Bandwidth of the TDR pulse (Hz), see [`TraceConfig::f_max_hz`](pcb_features::TraceConfig::f_max_hz).
    pub f_max_hz: f64,
    /// Broadband frequency grid (Hz) for `s11` and `s21`.
    pub freqs_hz: Vec<f64>,
    pub s11: Vec<Complex64>,
    pub s21: Vec<Complex64>,
    /// Synthesized Gaussian-pulse TDR profile along the full cascaded path.
    pub tdr: TdrProfile,
    /// `(round_trip_time_ps, Z_ohms)` cropped to the active trace window.
    pub tdr_by_time_ps: Vec<[f64; 2]>,
    /// `(distance_mm, Z_ohms)` mapped along the path from Port 1.
    pub tdr_by_distance_mm: Vec<[f64; 2]>,
    /// Honest modelling caveats collected from the path/via solvers.
    pub caveats: Vec<String>,
}

/// Impedance changes smaller than this, relative, belong to the same [`TraceSection`].
const SECTION_TOLERANCE: f64 = 0.05;

/// A stretch of the path with the same impedance, or one via.
#[derive(Clone, Debug, PartialEq)]
pub struct TraceSection {
    /// Distance from port 1 to its start (metres).
    pub start_m: f64,
    pub length_m: f64,
    /// Lowest and highest impedance in it (ohms).
    pub z_min_ohms: f64,
    pub z_max_ohms: f64,
    pub part: SectionPart,
    /// The one of [`TraceProfileResults::plane_gaps`] that it is over. Its impedance is that of the gap.
    pub gap: Option<usize>,
}

/// What a [`TraceSection`] is made of.
#[derive(Clone, Debug, PartialEq)]
pub enum SectionPart {
    /// These of [`TraceProfileResults::samples`], all on one layer.
    Trace(Range<usize>),
    /// One of [`TraceProfileResults::via_jumps`].
    Via(usize),
}

impl TraceSection {
    /// Distance from port 1 to its end (metres).
    pub fn end_m(&self) -> f64 {
        self.start_m + self.length_m
    }

    /// The impedance in it that is furthest from `target`.
    pub fn worst_ohms(&self, target: f64) -> f64 {
        if (self.z_min_ohms - target).abs() > (self.z_max_ohms - target).abs() {
            self.z_min_ohms
        } else {
            self.z_max_ohms
        }
    }
}

impl TraceProfileResults {
    /// Where the stretch that each of the samples stands for starts and ends, in distance from port 1
    /// (metres).
    pub fn sample_ranges_m(&self) -> Vec<[f64; 2]> {
        let mut vias = self.via_jumps.iter().peekable();
        let mut start = 0.0;
        self.samples
            .iter()
            .map(|s| {
                while let Some(via) = vias.next_if(|via| via.distance_m <= s.distance_m) {
                    start += via.length_m;
                }
                let end = start + s.length_m;
                [std::mem::replace(&mut start, end), end]
            })
            .collect()
    }

    /// The gap in the plane that one of the samples is over.
    pub fn gap_at(&self, sample: usize) -> Option<usize> {
        let at_m = self.samples.get(sample)?.distance_m;
        self.plane_gaps.iter().position(|gap| (gap.range_m[0]..gap.range_m[1]).contains(&at_m))
    }

    /// Where the impedance is that to the traces beside, for want of ground. Not over [`Self::plane_gaps`].
    pub fn borrowed_grounds(&self) -> Vec<BorrowedGround> {
        let mut out: Vec<(BorrowedGround, usize)> = Vec::new();
        for (i, (s, range_m)) in self.samples.iter().zip(self.sample_ranges_m()).enumerate() {
            let Some(net) = s.borrowed_ground.as_ref().filter(|_| self.gap_at(i).is_none()) else { continue };
            match out.last_mut().filter(|(last, _)| range_m[0] - last.range_m[1] < 1.0e-9) {
                Some((last, cuts)) => {
                    *cuts += 1;
                    last.range_m[1] = range_m[1];
                    if !last.nets.contains(net) {
                        last.nets.push(net.clone());
                    }
                }
                None => out.push((BorrowedGround { range_m, nets: vec![net.clone()] }, 1)),
            }
        }
        // A single cut can stand for more than there is
        out.retain(|(stretch, cuts)| *cuts > 1 && stretch.range_m[1] - stretch.range_m[0] >= MIN_BORROWED_M);
        out.into_iter().map(|(stretch, _)| stretch).collect()
    }

    /// The impedance of the trace where one of the samples is (ohms). Over a gap in the plane it is higher than
    /// that of the cross-section, see [`PlaneGapResult::z0_ohms`].
    pub fn impedance_at(&self, sample: usize) -> f64 {
        self.gap_at(sample).map_or_else(|| self.samples[sample].primary_z_ohms(), |gap| self.plane_gaps[gap].z0_ohms)
    }

    /// The path from port 1 to port 2 in as few parts as describe it.
    pub fn sections(&self) -> Vec<TraceSection> {
        let mut out: Vec<TraceSection> = Vec::new();
        let mut vias = self.via_jumps.iter().enumerate().peekable();
        for (i, (s, [start_m, _])) in self.samples.iter().zip(self.sample_ranges_m()).enumerate() {
            while let Some((v, via)) = vias.next_if(|(_, via)| via.distance_m <= s.distance_m) {
                out.push(TraceSection::of_via(v, via));
            }
            let (z, gap) = (self.impedance_at(i), self.gap_at(i));
            if let Some(last) = out.last_mut()
                && last.gap == gap
                && let SectionPart::Trace(samples) = &mut last.part
                && self.samples[samples.start].layer == s.layer
                && last.z_max_ohms.max(z) <= last.z_min_ohms.min(z) * (1.0 + SECTION_TOLERANCE)
            {
                samples.end = i + 1;
                last.length_m += s.length_m;
                last.z_min_ohms = last.z_min_ohms.min(z);
                last.z_max_ohms = last.z_max_ohms.max(z);
            } else {
                out.push(TraceSection {
                    start_m,
                    length_m: s.length_m,
                    z_min_ohms: z,
                    z_max_ohms: z,
                    part: SectionPart::Trace(i..i + 1),
                    gap,
                });
            }
        }
        out.extend(vias.map(|(v, via)| TraceSection::of_via(v, via)));
        out
    }

    /// The share of the trace's length, without its vias, that is within `tolerance` of the target.
    /// Both are fractions.
    pub fn share_within(&self, tolerance: f64) -> f64 {
        self.share_near(self.target_z0_ohms, tolerance)
    }

    /// Like [`Self::share_within`], but within `tolerance` of `ohms`. With [`Self::mean_ohms`], it says how even the
    /// impedance is, whatever the target.
    pub fn share_near(&self, ohms: f64, tolerance: f64) -> f64 {
        self.mean_over_length(|z| f64::from((z / ohms - 1.0).abs() <= tolerance))
    }

    /// The mean impedance of the trace by length, without its vias (ohms).
    pub fn mean_ohms(&self) -> f64 {
        self.mean_over_length(|z| z)
    }

    fn mean_over_length(&self, value: impl Fn(f64) -> f64) -> f64 {
        let sum: f64 = self.samples.iter().enumerate().map(|(i, s)| value(self.impedance_at(i)) * s.length_m).sum();
        let length_m: f64 = self.samples.iter().map(|s| s.length_m).sum();
        sum / length_m.max(f64::MIN_POSITIVE)
    }
}

impl TraceSection {
    fn of_via(index: usize, via: &ViaJumpResult) -> Self {
        Self {
            start_m: via.distance_m,
            length_m: via.length_m,
            z_min_ohms: via.z0_ohms,
            z_max_ohms: via.z0_ohms,
            part: SectionPart::Via(index),
            gap: None,
        }
    }
}
