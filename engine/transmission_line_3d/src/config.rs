//! [`TransmissionLineConfig`]: composable cross-section and solver descriptor for 3D PCB
//! transmission lines backed by [`pcb_stackup::PcbStackup`], owning validation, analytical
//! reference models, [`ContinuousScene`] construction, and [`Mesher`] setup.

use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, LinePort, Material, MeshReport, Mesher, Shape, ShapeId,
    cpml::PmlConfig,
    grid::FR4_EPSILON_R,
};
use gpu_common::primitives::Axis3D;
use pcb_stackup::{CopperRole, DielectricKind, PcbStackup, StackupLayer, StackupLayerKind};
use rf_math::{
    C0_SI, CoupledMicrostripAnalytics, CoupledStriplineAnalytics, MicrostripAnalytics,
    StriplineAnalytics, coupled_microstrip_kirschning_jensen, coupled_stripline_cohn,
    microstrip_hammerstad_jensen, stripline_cohn,
};

/// Cells per wavelength at the pulse's highest frequency, away from the conductors.
pub const LINE_CELLS_PER_WAVELENGTH: f64 = 15.0;

/// Excitation mode for a symmetric edge-coupled pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoupledExcitationMode {
    /// Drives Trace A only (`+I(t)` on A, `0` on B). Modal decomposition `(V_A ± V_B, I_A ± I_B)`
    /// extracts both even and odd modes (`Z0e`, `Z0o`, `Z_diff`, `Z_comm`, `k`) in a single run.
    SingleEndedModal,
    /// Drives Trace A (`+I`) and Trace B (`-I`) out of phase (pure odd / differential mode).
    OddDifferential,
    /// Drives Trace A (`+I`) and Trace B (`+I`) in phase (pure even / common mode).
    EvenCommon,
}

impl CoupledExcitationMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::SingleEndedModal => "Single-Ended Modal Decomposition (Even + Odd)",
            Self::OddDifferential => "Pure Odd / Differential (+I / -I)",
            Self::EvenCommon => "Pure Even / Common (+I / +I)",
        }
    }
}

/// Signal conductor arrangement on the active signal layer.
#[derive(Clone, Debug, PartialEq)]
pub enum SignalTopology {
    /// Single-ended trace of width `width_m`.
    SingleEnded { width_m: f64 },
    /// Symmetric edge-coupled pair (differential or modal single-ended pair).
    DifferentialPair {
        width_m: f64,
        gap_m: f64,
        excitation: CoupledExcitationMode,
    },
}

/// Periodic ground stitching vias connecting coplanar guard traces to the reference plane(s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuardStitchingVias {
    /// Centre-to-centre via pitch along the propagation axis `x` (metres).
    pub pitch_m: f64,
    /// Radius of each stitching via barrel (metres).
    pub via_radius_m: f64,
    /// Distance from the guard trace's inner edge to the via centre along `y` (metres).
    pub inset_from_edge_m: f64,
}

/// Coplanar ground flood (GCPW) or finite-width guard traces on both sides of the signal trace(s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoplanarGuard {
    /// Edge-to-edge clearance between the outermost signal trace and each guard trace (metres).
    pub gap_m: f64,
    /// Width of each guard trace (`None` = flood all the way to the board edges, i.e. GCPW).
    pub guard_width_m: Option<f64>,
    /// Optional periodic ground stitching vias.
    pub stitching: Option<GuardStitchingVias>,
}

/// Analytical closed-form reference for the configured line, when a textbook model applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LineAnalytics {
    Microstrip(MicrostripAnalytics),
    CoupledMicrostrip(CoupledMicrostripAnalytics),
    Stripline(StriplineAnalytics),
    CoupledStripline(CoupledStriplineAnalytics),
}

impl LineAnalytics {
    pub fn eps_eff_max(&self) -> f64 {
        match *self {
            Self::Microstrip(m) => m.eps_eff,
            Self::CoupledMicrostrip(m) => m.eps_eff_even.max(m.eps_eff_odd),
            Self::Stripline(s) => s.eps_eff,
            Self::CoupledStripline(s) => s.eps_eff,
        }
    }

    pub fn nominal_z0_ohms(&self) -> f64 {
        match *self {
            Self::Microstrip(m) => m.z0_ohms,
            Self::CoupledMicrostrip(m) => m.z_diff_ohms,
            Self::Stripline(s) => s.z0_ohms,
            Self::CoupledStripline(s) => s.z_diff_ohms,
        }
    }
}

/// Shifted `z` levels for the active signal layer and its reference plane(s).
/// The top face of `plane_below` always sits at `z = 0.0`.
#[derive(Clone, Debug, PartialEq)]
pub struct StackZLevels {
    pub layer_spans: Vec<(f64, f64)>,
    pub plane_below_idx: usize,
    pub plane_above_idx: Option<usize>,
    pub z_board_lo: f64,
    pub z_board_hi: f64,
    pub z_sig_lo: f64,
    pub z_sig_hi: f64,
    pub z_gnd_bot_lo: f64,
    pub z_gnd_bot_hi: f64,
    pub z_gnd_top_lo: Option<f64>,
    pub z_gnd_top_hi: Option<f64>,
}

fn dielectric_material(label: &str, epsilon_r: f32, kind: DielectricKind) -> Material {
    let color = match kind {
        DielectricKind::Core => [0.16, 0.45, 0.24, 0.45],
        DielectricKind::Prepreg => [0.22, 0.54, 0.30, 0.40],
        DielectricKind::SolderMask => [0.10, 0.52, 0.42, 0.35],
    };
    Material::dielectric(label, epsilon_r, 0.0, 1.0, color)
}

fn conductor_material(sigma: f32) -> Material {
    Material::dielectric("Conductor", 1.0, sigma, 1.0, [0.85, 0.55, 0.2, 1.0])
}

/// Composable 3D PCB transmission-line configuration backed by an ordered multi-layer
/// [`PcbStackup`].
#[derive(Clone, Debug, PartialEq)]
pub struct TransmissionLineConfig {
    pub label: String,
    /// Ordered top-to-bottom PCB stackup.
    pub stackup: PcbStackup,
    /// Index in `stackup.layers` of the copper layer carrying the signal trace(s).
    pub signal_layer_index: usize,
    pub topology: SignalTopology,
    pub coplanar_guard: Option<CoplanarGuard>,
    /// Highest frequency excited by the Gaussian launch pulse (Hz).
    pub f_max_hz: f64,
    /// Target cell size at the traces and through the dielectric stack (metres).
    pub resolution_m: f64,
    /// PML thickness on `[x, y, z]` faces (cells).
    pub pml_cells: [usize; 3],
    pub air_below_m: f64,
    pub air_above_m: f64,
    /// Board margin outside the outermost conductor along `y` (metres).
    pub side_margin_m: f64,
    /// Launch plane position from `-x` board edge (metres).
    pub launch_x_m: f64,
    pub port1_from_launch_m: f64,
    pub port_separation_m: f64,
    pub board_past_port2_m: f64,
    /// Current-loop margin beside each trace (metres, auto-clamped inside gaps).
    pub loop_margin_across_m: f64,
    /// Current-loop margin above each trace (metres, auto-clamped below stripline top ground).
    pub loop_margin_above_m: f64,
    /// Number of full line round trips simulated after the launch pulse (for coupled runs).
    pub max_reflections: f64,
}

impl Default for TransmissionLineConfig {
    fn default() -> Self {
        Self::microstrip_50ohm_fr4()
    }
}

impl TransmissionLineConfig {
    /// Standard 50 Ω FR-4 volumetric copper microstrip (matching `MicrostripSpec::fr4_standard_50ohm`).
    pub fn microstrip_50ohm_fr4() -> Self {
        Self::microstrip_volumetric("FR-4 Standard (~50 Ω)", 1.4e-3, 0.8e-3, FR4_EPSILON_R, 0.2e-3)
    }

    /// Volumetric copper microstrip preset (`metal_thickness_m = resolution_m`).
    pub fn microstrip_volumetric(
        label: impl Into<String>,
        width_m: f64,
        height_m: f64,
        epsilon_r: f32,
        resolution_m: f64,
    ) -> Self {
        let r = resolution_m;
        Self {
            label: label.into(),
            stackup: PcbStackup::microstrip_2layer(height_m, epsilon_r, r, None),
            signal_layer_index: 0,
            topology: SignalTopology::SingleEnded { width_m },
            coplanar_guard: None,
            f_max_hz: C0_SI / (20.0 * f64::from(epsilon_r).sqrt() * r),
            resolution_m: r,
            pml_cells: [10, 10, 8],
            air_below_m: 2.0 * r,
            air_above_m: 12.0 * r,
            side_margin_m: 10.0 * r,
            launch_x_m: 4.0 * r,
            port1_from_launch_m: 16.0 * r,
            port_separation_m: 20.0 * r,
            board_past_port2_m: 10.0 * r,
            loop_margin_across_m: 2.0 * r,
            loop_margin_above_m: 2.0 * r,
            max_reflections: 2.0,
        }
    }

    /// Zero-thickness 2D PEC sheet microstrip preset.
    pub fn microstrip_pec_sheet(
        label: impl Into<String>,
        width_m: f64,
        height_m: f64,
        epsilon_r: f32,
        resolution_m: f64,
    ) -> Self {
        let mut cfg = Self::microstrip_volumetric(label, width_m, height_m, epsilon_r, resolution_m);
        cfg.stackup.set_all_copper_thickness_m(0.0);
        cfg.f_max_hz = C0_SI / (10.0 * f64::from(epsilon_r).sqrt() * resolution_m);
        cfg.board_past_port2_m = 12.0 * resolution_m;
        cfg
    }

    /// Standard ~100 Ω FR-4 differential microstrip pair (PEC sheets, modal decomposition).
    pub fn diff_microstrip_100ohm_fr4() -> Self {
        let r = 0.15e-3;
        Self {
            label: "FR-4 ~100 Ω Diff Microstrip (Modal)".to_owned(),
            stackup: PcbStackup::microstrip_2layer(0.9e-3, FR4_EPSILON_R, 0.0, None),
            signal_layer_index: 0,
            topology: SignalTopology::DifferentialPair {
                width_m: 1.2e-3,
                gap_m: 0.9e-3,
                excitation: CoupledExcitationMode::SingleEndedModal,
            },
            coplanar_guard: None,
            f_max_hz: C0_SI / (20.0 * f64::from(FR4_EPSILON_R).sqrt() * r),
            resolution_m: r,
            pml_cells: [10, 10, 8],
            air_below_m: 2.0 * r,
            air_above_m: 12.0 * r,
            side_margin_m: 10.0 * r,
            launch_x_m: 4.0 * r,
            port1_from_launch_m: 14.0 * r,
            port_separation_m: 20.0 * r,
            board_past_port2_m: 12.0 * r,
            loop_margin_across_m: 2.0 * r,
            loop_margin_above_m: 2.0 * r,
            max_reflections: 2.0,
        }
    }

    /// Symmetric ~50 Ω FR-4 stripline (`h_below = h_above = 0.8 mm`, `b = 1.6 mm`, `W = 0.75 mm`).
    pub fn stripline_50ohm_fr4() -> Self {
        let r = 0.15e-3;
        Self {
            label: "FR-4 ~50 Ω Symmetric Stripline".to_owned(),
            stackup: PcbStackup::stripline_3layer(0.8e-3, FR4_EPSILON_R, 0.8e-3, FR4_EPSILON_R, 0.0),
            signal_layer_index: 2,
            topology: SignalTopology::SingleEnded { width_m: 0.75e-3 },
            coplanar_guard: None,
            f_max_hz: C0_SI / (20.0 * f64::from(FR4_EPSILON_R).sqrt() * r),
            resolution_m: r,
            pml_cells: [10, 10, 8],
            air_below_m: 2.0 * r,
            air_above_m: 2.0 * r,
            side_margin_m: 10.0 * r,
            launch_x_m: 4.0 * r,
            port1_from_launch_m: 14.0 * r,
            port_separation_m: 20.0 * r,
            board_past_port2_m: 12.0 * r,
            loop_margin_across_m: 2.0 * r,
            loop_margin_above_m: 2.0 * r,
            max_reflections: 2.0,
        }
    }

    /// Symmetric ~100 Ω FR-4 differential stripline (`h = 0.8 mm`, `W = 0.6 mm`, `S = 0.45 mm`).
    pub fn diff_stripline_100ohm_fr4() -> Self {
        let mut cfg = Self::stripline_50ohm_fr4();
        cfg.label = "FR-4 ~100 Ω Diff Stripline (Modal)".to_owned();
        cfg.topology = SignalTopology::DifferentialPair {
            width_m: 0.6e-3,
            gap_m: 0.45e-3,
            excitation: CoupledExcitationMode::SingleEndedModal,
        };
        cfg
    }

    /// Grounded Coplanar Waveguide (GCPW) on FR-4 with periodic ground stitching vias.
    pub fn gcpw_50ohm_fr4() -> Self {
        let r = 0.15e-3;
        Self {
            label: "FR-4 GCPW with Stitching Vias".to_owned(),
            stackup: PcbStackup::microstrip_2layer(0.8e-3, FR4_EPSILON_R, 0.0, None),
            signal_layer_index: 0,
            topology: SignalTopology::SingleEnded { width_m: 1.2e-3 },
            coplanar_guard: Some(CoplanarGuard {
                gap_m: 0.45e-3,
                guard_width_m: None,
                stitching: Some(GuardStitchingVias {
                    pitch_m: 1.5e-3,
                    via_radius_m: 0.15e-3,
                    inset_from_edge_m: 0.45e-3,
                }),
            }),
            f_max_hz: C0_SI / (20.0 * f64::from(FR4_EPSILON_R).sqrt() * r),
            resolution_m: r,
            pml_cells: [10, 10, 8],
            air_below_m: 2.0 * r,
            air_above_m: 12.0 * r,
            side_margin_m: 12.0 * r,
            launch_x_m: 4.0 * r,
            port1_from_launch_m: 14.0 * r,
            port_separation_m: 20.0 * r,
            board_past_port2_m: 12.0 * r,
            loop_margin_across_m: 2.0 * r,
            loop_margin_above_m: 2.0 * r,
            max_reflections: 2.0,
        }
    }

    /// Standard 4-layer FR-4 PCB stackup with L1 microstrip over L2 GND.
    pub fn four_layer_microstrip_50ohm() -> Self {
        let r = 0.10e-3;
        Self {
            label: "4-Layer PCB (L1 Microstrip ~50 Ω)".to_owned(),
            stackup: PcbStackup::standard_4layer(0.25e-3, 4.2, 0.8e-3, 4.4, 0.0),
            signal_layer_index: 0,
            topology: SignalTopology::SingleEnded { width_m: 0.48e-3 },
            coplanar_guard: None,
            f_max_hz: C0_SI / (20.0 * 4.4_f64.sqrt() * r),
            resolution_m: r,
            pml_cells: [10, 10, 8],
            air_below_m: 2.0 * r,
            air_above_m: 12.0 * r,
            side_margin_m: 10.0 * r,
            launch_x_m: 4.0 * r,
            port1_from_launch_m: 14.0 * r,
            port_separation_m: 20.0 * r,
            board_past_port2_m: 12.0 * r,
            loop_margin_across_m: 2.0 * r,
            loop_margin_above_m: 2.0 * r,
            max_reflections: 2.0,
        }
    }

    /// Recomputes solver frequency and domain margins from `resolution_m` and `max_epsilon_r()`.
    pub fn sync_solver_from_resolution(&mut self) {
        let r = self.resolution_m.max(1e-6);
        let er = f64::from(self.max_epsilon_r()).max(1.0);
        self.f_max_hz = C0_SI / (20.0 * er.sqrt() * r);
        self.air_below_m = 2.0 * r;
        self.air_above_m = if self.is_stripline() { 2.0 * r } else { 12.0 * r };
        self.side_margin_m = if self.coplanar_guard.is_some() { 12.0 * r } else { 10.0 * r };
        self.launch_x_m = 4.0 * r;
        self.port1_from_launch_m = 14.0 * r;
        self.port_separation_m = 20.0 * r;
        self.board_past_port2_m = 12.0 * r;
        self.loop_margin_across_m = 2.0 * r;
        self.loop_margin_above_m = 2.0 * r;
    }

    pub fn active_signal_layer(&self) -> Option<&StackupLayer> {
        self.stackup.layers.get(self.signal_layer_index)
    }

    pub fn metal_thickness_m(&self) -> f64 {
        self.active_signal_layer().map_or(0.0, |l| l.thickness_m)
    }

    pub fn uses_pec_sheets(&self) -> bool {
        self.metal_thickness_m() == 0.0
    }

    pub fn plane_below_index(&self) -> Option<usize> {
        self.stackup.nearest_plane_below(self.signal_layer_index)
    }

    pub fn plane_above_index(&self) -> Option<usize> {
        self.stackup.nearest_plane_above(self.signal_layer_index)
    }

    pub fn is_stripline(&self) -> bool {
        self.plane_below_index().is_some() && self.plane_above_index().is_some()
    }

    /// When stripline, returns `(height_below_m, height_above_m)` from the active signal layer to
    /// its adjacent bottom and top reference planes.
    pub fn stripline_heights_m(&self) -> Option<(f64, f64)> {
        let p_bot = self.plane_below_index()?;
        let p_top = self.plane_above_index()?;
        let d_bot = self.stackup.dielectric_between(self.signal_layer_index, p_bot)?;
        let d_top = self.stackup.dielectric_between(p_top, self.signal_layer_index)?;
        Some((d_bot.total_thickness_m, d_top.total_thickness_m))
    }

    pub fn is_coupled(&self) -> bool {
        matches!(self.topology, SignalTopology::DifferentialPair { .. })
    }

    pub fn max_epsilon_r(&self) -> f32 {
        self.stackup.max_epsilon_r()
    }

    pub fn port_x_m(&self) -> [f64; 2] {
        let p1 = self.launch_x_m + self.port1_from_launch_m;
        [p1, p1 + self.port_separation_m]
    }

    pub fn board_length_m(&self) -> f64 {
        self.port_x_m()[1] + self.board_past_port2_m
    }

    pub fn line_length_m(&self) -> f64 {
        self.port1_from_launch_m + self.port_separation_m + self.board_past_port2_m
    }

    /// `y` spans of the signal trace(s) and total board width along `y`.
    pub fn signal_y_spans(&self) -> (Vec<(f64, f64)>, f64) {
        let guard_pad = match self.coplanar_guard {
            Some(g) => g.gap_m + g.guard_width_m.unwrap_or(0.0),
            None => 0.0,
        };
        let left_margin = self.side_margin_m + guard_pad;
        match self.topology {
            SignalTopology::SingleEnded { width_m } => {
                let y0 = left_margin;
                let y1 = y0 + width_m;
                (vec![(y0, y1)], y1 + left_margin)
            }
            SignalTopology::DifferentialPair { width_m, gap_m, .. } => {
                let a0 = left_margin;
                let a1 = a0 + width_m;
                let b0 = a1 + gap_m;
                let b1 = b0 + width_m;
                (vec![(a0, a1), (b0, b1)], b1 + left_margin)
            }
        }
    }

    /// `y` spans of the left (`-y`) and right (`+y`) coplanar guard traces, when configured.
    pub fn guard_y_spans(&self) -> Option<[(f64, f64); 2]> {
        let guard = self.coplanar_guard?;
        let (sig, board_y) = self.signal_y_spans();
        let sig_min = sig.first()?.0;
        let sig_max = sig.last()?.1;
        let left_hi = sig_min - guard.gap_m;
        let right_lo = sig_max + guard.gap_m;
        let (left_lo, right_hi) = match guard.guard_width_m {
            Some(w) => (left_hi - w, right_lo + w),
            None => (0.0, board_y),
        };
        Some([(left_lo, left_hi), (right_lo, right_hi)])
    }

    /// Computes physical `z` elevations for every layer, shifted so that `plane_below`'s top face
    /// sits at `z = 0.0`.
    pub fn stack_z_levels(&self) -> Option<StackZLevels> {
        let plane_below_idx = self.plane_below_index()?;
        let plane_above_idx = self.plane_above_index();
        if self.signal_layer_index >= self.stackup.layers.len() {
            return None;
        }
        let raw = self.stackup.z_spans_from_bottom();
        let z_ref = raw[plane_below_idx].1; // top face of bottom reference plane -> z = 0.0
        let layer_spans: Vec<(f64, f64)> = raw.into_iter().map(|(a, b)| (a - z_ref, b - z_ref)).collect();

        let z_board_lo = layer_spans.last().map_or(0.0, |s| s.0);
        let z_board_hi = layer_spans.first().map_or(0.0, |s| s.1);
        let (z_sig_lo, z_sig_hi) = layer_spans[self.signal_layer_index];
        let (z_gnd_bot_lo, z_gnd_bot_hi) = layer_spans[plane_below_idx];
        let (z_gnd_top_lo, z_gnd_top_hi) = match plane_above_idx {
            Some(i) => (Some(layer_spans[i].0), Some(layer_spans[i].1)),
            None => (None, None),
        };

        Some(StackZLevels {
            layer_spans,
            plane_below_idx,
            plane_above_idx,
            z_board_lo,
            z_board_hi,
            z_sig_lo,
            z_sig_hi,
            z_gnd_bot_lo,
            z_gnd_bot_hi,
            z_gnd_top_lo,
            z_gnd_top_hi,
        })
    }

    /// Analytical reference when a textbook closed-form model applies (`None` when coplanar guard
    /// traces or top coverlays are active, where FDTD is the reference).
    pub fn analytics(&self) -> Option<Result<LineAnalytics, String>> {
        if self.coplanar_guard.is_some() {
            return None;
        }
        let sig_idx = self.signal_layer_index;
        let plane_below = self.plane_below_index()?;
        let d_below = self.stackup.dielectric_between(sig_idx, plane_below)?;
        let t = self.metal_thickness_m();

        if let Some(plane_above) = self.plane_above_index() {
            let d_above = self.stackup.dielectric_between(plane_above, sig_idx)?;
            match self.topology {
                SignalTopology::SingleEnded { width_m } => Some(
                    stripline_cohn(
                        width_m,
                        d_below.total_thickness_m,
                        d_below.effective_er,
                        d_above.total_thickness_m,
                        d_above.effective_er,
                        t,
                    )
                    .map(LineAnalytics::Stripline),
                ),
                SignalTopology::DifferentialPair { width_m, gap_m, .. }
                    if (d_below.total_thickness_m - d_above.total_thickness_m).abs() < 1e-9
                        && (d_below.effective_er - d_above.effective_er).abs() < 1e-5 =>
                {
                    let b = d_below.total_thickness_m + d_above.total_thickness_m + t;
                    Some(
                        coupled_stripline_cohn(width_m, gap_m, b, d_below.effective_er, t)
                            .map(LineAnalytics::CoupledStripline),
                    )
                }
                _ => None,
            }
        } else {
            // Microstrip: no closed-form model when coverlay / solder mask sits above signal
            if self.stackup.coverlay_above(sig_idx).is_some() {
                return None;
            }
            match self.topology {
                SignalTopology::SingleEnded { width_m } => Some(
                    microstrip_hammerstad_jensen(
                        width_m,
                        d_below.total_thickness_m,
                        d_below.effective_er,
                        t,
                    )
                    .map(LineAnalytics::Microstrip),
                ),
                SignalTopology::DifferentialPair { width_m, gap_m, .. } => Some(
                    coupled_microstrip_kirschning_jensen(
                        width_m,
                        gap_m,
                        d_below.total_thickness_m,
                        d_below.effective_er,
                        t,
                    )
                    .map(LineAnalytics::CoupledMicrostrip),
                ),
            }
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        self.stackup.validate()?;

        let sig = self
            .stackup
            .layers
            .get(self.signal_layer_index)
            .ok_or_else(|| "signal_layer_index is out of bounds".to_owned())?;
        if !sig.is_signal() {
            return Err(format!(
                "active layer '{}' must have CopperRole::Signal",
                sig.name
            ));
        }
        let plane_below = self
            .plane_below_index()
            .ok_or_else(|| "active signal layer requires a reference plane (GND) below it".to_owned())?;
        if self
            .stackup
            .dielectric_between(self.signal_layer_index, plane_below)
            .is_none()
        {
            return Err(
                "at least one dielectric layer is required between the signal layer and its lower reference plane"
                    .to_owned(),
            );
        }
        if let Some(plane_above) = self.plane_above_index()
            && self
                .stackup
                .dielectric_between(plane_above, self.signal_layer_index)
                .is_none()
        {
            return Err(
                "at least one dielectric layer is required between the upper reference plane and the signal layer"
                    .to_owned(),
            );
        }

        let positive = [
            ("f_max_hz", self.f_max_hz),
            ("resolution_m", self.resolution_m),
            ("port_separation_m", self.port_separation_m),
            ("side_margin_m", self.side_margin_m),
            ("launch_x_m", self.launch_x_m),
            ("port1_from_launch_m", self.port1_from_launch_m),
            ("board_past_port2_m", self.board_past_port2_m),
        ];
        for (name, v) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be finite and positive (got {v})"));
            }
        }

        match self.topology {
            SignalTopology::SingleEnded { width_m } => {
                if !width_m.is_finite() || width_m <= 0.0 {
                    return Err("trace width_m must be positive".to_owned());
                }
            }
            SignalTopology::DifferentialPair { width_m, gap_m, .. } => {
                if !width_m.is_finite() || width_m <= 0.0 || !gap_m.is_finite() || gap_m <= 0.0 {
                    return Err("differential pair width_m and gap_m must be positive".to_owned());
                }
            }
        }
        if let Some(guard) = self.coplanar_guard {
            if !guard.gap_m.is_finite() || guard.gap_m <= 0.0 {
                return Err("coplanar guard gap_m must be positive".to_owned());
            }
            if let Some(w) = guard.guard_width_m
                && (!w.is_finite() || w <= 0.0)
            {
                return Err("guard_width_m must be positive".to_owned());
            }
            if let Some(vias) = guard.stitching {
                if !vias.pitch_m.is_finite()
                    || vias.pitch_m <= 0.0
                    || !vias.via_radius_m.is_finite()
                    || vias.via_radius_m <= 0.0
                    || !vias.inset_from_edge_m.is_finite()
                    || vias.inset_from_edge_m <= vias.via_radius_m
                {
                    return Err(
                        "stitching vias require positive pitch_m, via_radius_m, and inset_from_edge_m > via_radius_m"
                            .to_owned(),
                    );
                }
                if vias.pitch_m <= 2.0 * vias.via_radius_m {
                    return Err("stitching via pitch_m must exceed 2 * via_radius_m".to_owned());
                }
                if let Some(w) = guard.guard_width_m
                    && vias.inset_from_edge_m + vias.via_radius_m > w
                {
                    return Err("stitching vias extend outside guard_width_m".to_owned());
                }
            }
        }
        Ok(())
    }

    /// Validates this configuration and builds the physical [`ContinuousScene`] in metres.
    ///
    /// Stable feature labels:
    /// - Single-ended: `"port1"`, `"port2"`, `"launch_bottom"` (and `"launch_top"` for stripline)
    /// - Differential: `"port1_a"`, `"port1_b"`, `"port2_a"`, `"port2_b"`,
    ///   `"launch_a_bottom"`, `"launch_b_bottom"` (and `"launch_a_top"`, `"launch_b_top"` for stripline)
    pub fn build(&self) -> Result<ContinuousScene, String> {
        self.validate()?;

        let (sig_y, board_y) = self.signal_y_spans();
        let board_x = self.board_length_m();
        let z = self
            .stack_z_levels()
            .ok_or_else(|| "failed to resolve stackup z-levels".to_owned())?;

        let mut scene = ContinuousScene::new();

        // Count dielectric layers between signal and bottom ground for stable "substrate" label
        let single_sub_idx = {
            let indices: Vec<usize> = ((self.signal_layer_index + 1)..z.plane_below_idx)
                .filter(|&i| self.stackup.layers[i].is_dielectric())
                .collect();
            (indices.len() == 1).then_some(indices[0])
        };

        // 1. All dielectric layers in the stackup
        for (idx, layer) in self.stackup.layers.iter().enumerate() {
            if let StackupLayerKind::Dielectric {
                material,
                epsilon_r,
                kind,
            } = &layer.kind
            {
                let (mut z0, mut z1) = z.layer_spans[idx];
                // Adjacent solder mask flows around the signal trace (copper is painted on top)
                if *kind == DielectricKind::SolderMask
                    && (idx + 1 == self.signal_layer_index || idx == self.signal_layer_index + 1)
                {
                    z0 = z0.min(z.z_sig_lo);
                    z1 = z1.max(z.z_sig_hi);
                }
                if z1 <= z0 {
                    continue;
                }
                let id = scene.add(
                    dielectric_material(material, *epsilon_r, *kind),
                    Shape::cuboid([0.0, 0.0, z0], [board_x, board_y, z1]),
                );
                let label = if Some(idx) == single_sub_idx {
                    "substrate".to_owned()
                } else if *kind == DielectricKind::SolderMask && idx < self.signal_layer_index {
                    "coverlay".to_owned()
                } else {
                    format!("dielectric_{idx}")
                };
                scene.label(id, label);
            }
        }

        // Helper to build a metal Material for a given copper layer
        let layer_metal = |layer: &StackupLayer| -> Material {
            if layer.thickness_m == 0.0 {
                Material::pec()
            } else if let StackupLayerKind::Copper {
                conductivity_s_m, ..
            } = layer.kind
            {
                conductor_material(conductivity_s_m)
            } else {
                Material::pec()
            }
        };

        // 2. All reference ground planes in the stackup
        let mut ground_bottom_id: Option<ShapeId> = None;
        for (idx, layer) in self.stackup.layers.iter().enumerate() {
            if let StackupLayerKind::Copper {
                role: CopperRole::Plane,
                ..
            } = layer.kind
            {
                let (z0, z1) = z.layer_spans[idx];
                let shape = if layer.thickness_m == 0.0 {
                    Shape::sheet_xy(z0, (0.0, board_x), (0.0, board_y))
                } else {
                    Shape::cuboid([0.0, 0.0, z0], [board_x, board_y, z1])
                };
                let id = scene.add(layer_metal(layer), shape);
                let name = if idx == z.plane_below_idx {
                    ground_bottom_id = Some(id);
                    "ground_bottom".to_owned()
                } else if Some(idx) == z.plane_above_idx {
                    "ground_top".to_owned()
                } else {
                    format!("ground_plane_{idx}")
                };
                scene.label(id, name);
            }
        }
        let ground_bottom =
            ground_bottom_id.ok_or_else(|| "missing ground_bottom shape".to_owned())?;

        // 3. Signal trace(s) on the active signal layer
        let sig_layer = &self.stackup.layers[self.signal_layer_index];
        let sig_metal = layer_metal(sig_layer);
        let sig_t = sig_layer.thickness_m;
        let add_strip = |scene: &mut ContinuousScene, (y0, y1): (f64, f64), name: &str| -> ShapeId {
            let shape = if sig_t == 0.0 {
                Shape::sheet_xy(z.z_sig_lo, (0.0, board_x), (y0, y1))
            } else {
                Shape::cuboid([0.0, y0, z.z_sig_lo], [board_x, y1, z.z_sig_hi])
            };
            let id = scene.add(sig_metal.clone(), shape);
            scene.label(id, name);
            id
        };

        let trace_ids: Vec<ShapeId> = match self.topology {
            SignalTopology::SingleEnded { .. } => {
                vec![add_strip(&mut scene, sig_y[0], "trace")]
            }
            SignalTopology::DifferentialPair { .. } => {
                vec![
                    add_strip(&mut scene, sig_y[0], "trace_a"),
                    add_strip(&mut scene, sig_y[1], "trace_b"),
                ]
            }
        };

        // 4. Optional coplanar guard traces & ground stitching vias
        if let (Some(guard), Some([left_y, right_y])) = (self.coplanar_guard, self.guard_y_spans())
        {
            add_strip(&mut scene, left_y, "guard_left");
            add_strip(&mut scene, right_y, "guard_right");
            if let Some(vias) = guard.stitching {
                let y_left = left_y.1 - vias.inset_from_edge_m;
                let y_right = right_y.0 + vias.inset_from_edge_m;
                let z_via_lo = z.z_gnd_bot_hi;
                let z_via_hi = z.z_gnd_top_lo.unwrap_or(z.z_sig_lo);
                let via_h = z_via_hi - z_via_lo;
                let via_zc = 0.5 * (z_via_lo + z_via_hi);
                let mut x = self.launch_x_m + 0.5 * vias.pitch_m;
                let mut idx = 0usize;
                while x < board_x - vias.via_radius_m {
                    for (side, y) in [("left", y_left), ("right", y_right)] {
                        let id = scene.add(
                            Material::pec(),
                            Shape::cylinder(Axis3D::Z, [x, y, via_zc], vias.via_radius_m, via_h),
                        );
                        scene.label(id, format!("guard_via_{side}_{idx}"));
                    }
                    x += vias.pitch_m;
                    idx += 1;
                }
            }
        }

        // 5. Launch source(s)
        let add_launch = |scene: &mut ContinuousScene, (y0, y1): (f64, f64), prefix: &str| {
            let bot_src = scene.add_source(
                Aabb::cuboid([self.launch_x_m, y0, 0.0], [self.launch_x_m, y1, z.z_sig_lo]),
                Axis3D::Z,
            );
            scene.label(bot_src, format!("{prefix}_bottom"));
            if let Some(z_top_lo) = z.z_gnd_top_lo {
                let top_src = scene.add_source(
                    Aabb::cuboid(
                        [self.launch_x_m, y0, z.z_sig_hi],
                        [self.launch_x_m, y1, z_top_lo],
                    ),
                    Axis3D::Z,
                );
                scene.label(top_src, format!("{prefix}_top"));
            }
        };

        match self.topology {
            SignalTopology::SingleEnded { .. } => {
                add_launch(&mut scene, sig_y[0], "launch");
            }
            SignalTopology::DifferentialPair { .. } => {
                add_launch(&mut scene, sig_y[0], "launch_a");
                add_launch(&mut scene, sig_y[1], "launch_b");
            }
        }

        // 6. Two measurement planes (`LinePort`s) along `x`
        let mut margin_across = self.loop_margin_across_m;
        if let SignalTopology::DifferentialPair { gap_m, .. } = self.topology {
            margin_across = margin_across.min(0.45 * gap_m);
        }
        if let Some(guard) = self.coplanar_guard {
            margin_across = margin_across.min(0.45 * guard.gap_m);
        }
        let margin_above = match z.z_gnd_top_lo {
            None => self.loop_margin_above_m,
            Some(z_top_lo) => self.loop_margin_above_m.min(0.6 * (z_top_lo - z.z_sig_hi)),
        };

        let [x1, x2] = self.port_x_m();
        match self.topology {
            SignalTopology::SingleEnded { .. } => {
                let p1 = scene.add_line_port(
                    LinePort::new(Axis3D::X, x1, trace_ids[0], ground_bottom)
                        .margins(margin_across, margin_above),
                );
                scene.label(p1, "port1");
                let p2 = scene.add_line_port(
                    LinePort::new(Axis3D::X, x2, trace_ids[0], ground_bottom)
                        .margins(margin_across, margin_above),
                );
                scene.label(p2, "port2");
            }
            SignalTopology::DifferentialPair { .. } => {
                for (plane_idx, x) in [(1, x1), (2, x2)] {
                    let pa = scene.add_line_port(
                        LinePort::new(Axis3D::X, x, trace_ids[0], ground_bottom)
                            .margins(margin_across, margin_above),
                    );
                    scene.label(pa, format!("port{plane_idx}_a"));
                    let pb = scene.add_line_port(
                        LinePort::new(Axis3D::X, x, trace_ids[1], ground_bottom)
                            .margins(margin_across, margin_above),
                    );
                    scene.label(pb, format!("port{plane_idx}_b"));
                }
            }
        }

        Ok(scene)
    }

    /// Configures a graded [`Mesher`] matched to this transmission line's cross-section and
    /// frequency band.
    pub fn mesher(&self) -> Result<Mesher, String> {
        self.validate()?;

        let r = self.resolution_m;
        let er_max = self.max_epsilon_r();
        let n = f64::from(er_max).max(1.0).sqrt();
        let at_resolution = C0_SI / (self.f_max_hz * n * r);
        let (sig_y, _) = self.signal_y_spans();
        let z = self
            .stack_z_levels()
            .ok_or_else(|| "failed to resolve stackup z-levels".to_owned())?;
        let reach = match z.z_gnd_top_lo {
            None => z.z_sig_lo.max(r),
            Some(z_top_lo) => z.z_sig_lo.min((z_top_lo - z.z_sig_hi).max(r)).max(r),
        };
        let z_lo = z.z_gnd_bot_lo;
        let z_hi = z.z_gnd_top_hi.unwrap_or(z.z_board_hi.max(z.z_sig_hi) + reach);

        let span = |axis: Axis3D, (lo, hi): (f64, f64)| {
            let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
            a[axis as usize] = lo;
            b[axis as usize] = hi;
            Aabb::cuboid(a, b)
        };

        let mut mesher = Mesher::new(self.f_max_hz)
            .cells_per_wavelength(LINE_CELLS_PER_WAVELENGTH.min(at_resolution))
            .max_step(span(Axis3D::Z, (z_lo, z_hi)), Axis3D::Z, r)
            .thirds_rule(true)
            .pml_through_axis(Axis3D::X, true, true)
            .pml_through_axis(Axis3D::Y, true, true);

        for &(y0, y1) in &sig_y {
            mesher = mesher.max_step(span(Axis3D::Y, (y0 - reach, y1 + reach)), Axis3D::Y, r);
        }
        if let Some([left_y, right_y]) = self.guard_y_spans() {
            mesher = mesher
                .max_step(span(Axis3D::Y, (left_y.1 - reach, left_y.1 + reach)), Axis3D::Y, r)
                .max_step(span(Axis3D::Y, (right_y.0 - reach, right_y.0 + reach)), Axis3D::Y, r);
        }
        mesher = mesher.max_step(
            span(Axis3D::X, (self.launch_x_m - reach, self.launch_x_m + reach)),
            Axis3D::X,
            r,
        );
        if self.coplanar_guard.and_then(|g| g.stitching).is_some() {
            mesher.snap_tolerance = 0.4 * r;
        }

        let pml_er_eff = if let Some(d_below) = self
            .stackup
            .dielectric_between(self.signal_layer_index, z.plane_below_idx)
        {
            if let Some(p_top) = z.plane_above_idx {
                let er_top = self
                    .stackup
                    .dielectric_between(p_top, self.signal_layer_index)
                    .map_or(d_below.effective_er, |d| d.effective_er);
                (0.5 * (d_below.effective_er + er_top)) as f32
            } else {
                (0.5 * (d_below.effective_er + 1.0)) as f32
            }
        } else {
            0.5 * (er_max + 1.0)
        };

        Ok(mesher
            .pml_axis(Axis3D::X, self.pml_cells[0])
            .pml_axis(Axis3D::Y, self.pml_cells[1])
            .pml_axis(Axis3D::Z, self.pml_cells[2])
            .padding_axis(Axis3D::Z, self.air_below_m, self.air_above_m)
            .pml_settings(PmlConfig {
                epsilon_r_eff: pml_er_eff,
                ..PmlConfig::default()
            }))
    }

    /// Convenience helper: `build()` followed by `mesher().mesh(&scene)`.
    pub fn mesh(&self) -> Result<(ContinuousScene, DiscreteScene, MeshReport), String> {
        let scene = self.build()?;
        let mesher = self.mesher()?;
        let (discrete, report) = mesher.mesh(&scene)?;
        Ok((scene, discrete, report))
    }
}
