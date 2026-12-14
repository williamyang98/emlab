//! [`TransmissionLineConfig`]: composable cross-section and solver descriptor for 3D PCB
//! transmission lines, owning validation, analytical reference models, [`ContinuousScene`]
//! construction, and [`Mesher`] setup.

use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, LinePort, Material, MeshReport, Mesher, Shape, ShapeId,
    cpml::PmlConfig,
    grid::{COPPER_SIGMA, FR4_EPSILON_R},
};
use gpu_common::primitives::Axis3D;
use rf_math::{
    C0_SI, CoupledMicrostripAnalytics, CoupledStriplineAnalytics, MicrostripAnalytics,
    StriplineAnalytics, coupled_microstrip_kirschning_jensen, coupled_stripline_cohn,
    microstrip_hammerstad_jensen, stripline_cohn,
};

/// Cells per wavelength at the pulse's highest frequency, away from the conductors.
pub const LINE_CELLS_PER_WAVELENGTH: f64 = 15.0;

/// Dielectric layer parameters (e.g. solder mask / coverlay above a microstrip).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DielectricLayer {
    pub thickness_m: f64,
    pub epsilon_r: f32,
}

/// Vertical stackup around the signal trace(s).
#[derive(Clone, Debug, PartialEq)]
pub enum StackupKind {
    /// Bottom reference ground plane, substrate below, air above (or embedded microstrip when
    /// `coverlay` is `Some`).
    Microstrip {
        substrate_height_m: f64,
        epsilon_r: f32,
        coverlay: Option<DielectricLayer>,
    },
    /// Sandwiched between two reference ground planes (`height_below_m` below, `height_above_m`
    /// above). Symmetric when `height_below == height_above && er_below == er_above`.
    Stripline {
        height_below_m: f64,
        er_below: f32,
        height_above_m: f64,
        er_above: f32,
    },
}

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

/// Signal conductor arrangement on the signal layer.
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

fn substrate_material(label: &'static str, epsilon_r: f32) -> Material {
    Material::dielectric(label, epsilon_r, 0.0, 1.0, [0.16, 0.45, 0.24, 0.45])
}

fn conductor_material(sigma: f32) -> Material {
    Material::dielectric("Conductor", 1.0, sigma, 1.0, [0.85, 0.55, 0.2, 1.0])
}

/// Composable 3D PCB transmission-line configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct TransmissionLineConfig {
    pub label: String,
    pub stackup: StackupKind,
    pub topology: SignalTopology,
    pub coplanar_guard: Option<CoplanarGuard>,
    /// Copper thickness of traces and ground planes (`0.0` = zero-thickness 2D PEC sheets).
    pub metal_thickness_m: f64,
    /// Bulk conductivity (S/m) used when `metal_thickness_m > 0.0`.
    pub conductor_sigma: f32,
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
            stackup: StackupKind::Microstrip {
                substrate_height_m: height_m,
                epsilon_r,
                coverlay: None,
            },
            topology: SignalTopology::SingleEnded { width_m },
            coplanar_guard: None,
            metal_thickness_m: r,
            conductor_sigma: COPPER_SIGMA,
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
        cfg.metal_thickness_m = 0.0;
        cfg.f_max_hz = C0_SI / (10.0 * f64::from(epsilon_r).sqrt() * resolution_m);
        cfg.board_past_port2_m = 12.0 * resolution_m;
        cfg
    }

    /// Standard ~100 Ω FR-4 differential microstrip pair (PEC sheets, modal decomposition).
    pub fn diff_microstrip_100ohm_fr4() -> Self {
        let r = 0.15e-3;
        Self {
            label: "FR-4 ~100 Ω Diff Microstrip (Modal)".to_owned(),
            stackup: StackupKind::Microstrip {
                substrate_height_m: 0.9e-3,
                epsilon_r: FR4_EPSILON_R,
                coverlay: None,
            },
            topology: SignalTopology::DifferentialPair {
                width_m: 1.2e-3,
                gap_m: 0.9e-3,
                excitation: CoupledExcitationMode::SingleEndedModal,
            },
            coplanar_guard: None,
            metal_thickness_m: 0.0,
            conductor_sigma: COPPER_SIGMA,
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
            stackup: StackupKind::Stripline {
                height_below_m: 0.8e-3,
                er_below: FR4_EPSILON_R,
                height_above_m: 0.8e-3,
                er_above: FR4_EPSILON_R,
            },
            topology: SignalTopology::SingleEnded { width_m: 0.75e-3 },
            coplanar_guard: None,
            metal_thickness_m: 0.0,
            conductor_sigma: COPPER_SIGMA,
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
            stackup: StackupKind::Microstrip {
                substrate_height_m: 0.8e-3,
                epsilon_r: FR4_EPSILON_R,
                coverlay: None,
            },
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
            metal_thickness_m: 0.0,
            conductor_sigma: COPPER_SIGMA,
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

    pub fn uses_pec_sheets(&self) -> bool {
        self.metal_thickness_m == 0.0
    }

    pub fn is_stripline(&self) -> bool {
        matches!(self.stackup, StackupKind::Stripline { .. })
    }

    pub fn is_coupled(&self) -> bool {
        matches!(self.topology, SignalTopology::DifferentialPair { .. })
    }

    pub fn max_epsilon_r(&self) -> f32 {
        match self.stackup {
            StackupKind::Microstrip {
                epsilon_r,
                coverlay,
                ..
            } => coverlay.map_or(epsilon_r, |c| epsilon_r.max(c.epsilon_r)),
            StackupKind::Stripline {
                er_below, er_above, ..
            } => er_below.max(er_above),
        }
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

    /// Key `z` levels: `(z_gnd_bot_lo, z_gnd_bot_hi, z_sig_lo, z_sig_hi, z_top_dielectric_hi, z_gnd_top_hi)`.
    /// Bottom ground's top face is always `z = 0.0`.
    pub fn stack_z_levels(&self) -> (f64, f64, f64, f64, f64, Option<f64>) {
        let t = self.metal_thickness_m;
        match self.stackup {
            StackupKind::Microstrip {
                substrate_height_m,
                coverlay,
                ..
            } => {
                let z_sig_lo = substrate_height_m;
                let z_sig_hi = z_sig_lo + t;
                let z_diel_top = z_sig_lo + coverlay.map_or(0.0, |c| c.thickness_m.max(t));
                (-t, 0.0, z_sig_lo, z_sig_hi, z_diel_top, None)
            }
            StackupKind::Stripline {
                height_below_m,
                height_above_m,
                ..
            } => {
                let z_sig_lo = height_below_m;
                let z_sig_hi = z_sig_lo + t;
                let z_diel_top = z_sig_hi + height_above_m;
                let z_gnd_top_hi = z_diel_top + t;
                (-t, 0.0, z_sig_lo, z_sig_hi, z_diel_top, Some(z_gnd_top_hi))
            }
        }
    }

    /// Analytical reference when a textbook closed-form model applies (`None` when coplanar guard
    /// traces or embedded coverlays are active, where FDTD is the reference).
    pub fn analytics(&self) -> Option<Result<LineAnalytics, String>> {
        if self.coplanar_guard.is_some() {
            return None;
        }
        match (&self.stackup, &self.topology) {
            (
                StackupKind::Microstrip {
                    substrate_height_m,
                    epsilon_r,
                    coverlay: None,
                },
                SignalTopology::SingleEnded { width_m },
            ) => Some(
                microstrip_hammerstad_jensen(
                    *width_m,
                    *substrate_height_m,
                    f64::from(*epsilon_r),
                    self.metal_thickness_m,
                )
                .map(LineAnalytics::Microstrip),
            ),
            (
                StackupKind::Microstrip {
                    substrate_height_m,
                    epsilon_r,
                    coverlay: None,
                },
                SignalTopology::DifferentialPair { width_m, gap_m, .. },
            ) => Some(
                coupled_microstrip_kirschning_jensen(
                    *width_m,
                    *gap_m,
                    *substrate_height_m,
                    f64::from(*epsilon_r),
                    self.metal_thickness_m,
                )
                .map(LineAnalytics::CoupledMicrostrip),
            ),
            (
                StackupKind::Stripline {
                    height_below_m,
                    er_below,
                    height_above_m,
                    er_above,
                },
                SignalTopology::SingleEnded { width_m },
            ) => Some(
                stripline_cohn(
                    *width_m,
                    *height_below_m,
                    f64::from(*er_below),
                    *height_above_m,
                    f64::from(*er_above),
                    self.metal_thickness_m,
                )
                .map(LineAnalytics::Stripline),
            ),
            (
                StackupKind::Stripline {
                    height_below_m,
                    er_below,
                    height_above_m,
                    er_above,
                },
                SignalTopology::DifferentialPair { width_m, gap_m, .. },
            ) if (height_below_m - height_above_m).abs() < 1e-9
                && (er_below - er_above).abs() < 1e-6 =>
            {
                let b = height_below_m + height_above_m + self.metal_thickness_m;
                Some(
                    coupled_stripline_cohn(
                        *width_m,
                        *gap_m,
                        b,
                        f64::from(*er_below),
                        self.metal_thickness_m,
                    )
                    .map(LineAnalytics::CoupledStripline),
                )
            }
            _ => None,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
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
        if !self.metal_thickness_m.is_finite() || self.metal_thickness_m < 0.0 {
            return Err("metal_thickness_m must be finite and >= 0".to_owned());
        }
        match self.stackup {
            StackupKind::Microstrip {
                substrate_height_m,
                epsilon_r,
                coverlay,
            } => {
                if !substrate_height_m.is_finite() || substrate_height_m <= 0.0 {
                    return Err("substrate_height_m must be positive".to_owned());
                }
                if !epsilon_r.is_finite() || epsilon_r < 1.0 {
                    return Err("epsilon_r must be >= 1.0".to_owned());
                }
                if let Some(c) = coverlay {
                    if !c.thickness_m.is_finite() || c.thickness_m <= 0.0 {
                        return Err("coverlay thickness_m must be positive".to_owned());
                    }
                    if !c.epsilon_r.is_finite() || c.epsilon_r < 1.0 {
                        return Err("coverlay epsilon_r must be >= 1.0".to_owned());
                    }
                }
            }
            StackupKind::Stripline {
                height_below_m,
                er_below,
                height_above_m,
                er_above,
            } => {
                if !height_below_m.is_finite()
                    || height_below_m <= 0.0
                    || !height_above_m.is_finite()
                    || height_above_m <= 0.0
                {
                    return Err("stripline height_below_m and height_above_m must be positive".to_owned());
                }
                if !er_below.is_finite() || er_below < 1.0 || !er_above.is_finite() || er_above < 1.0 {
                    return Err("stripline er_below and er_above must be >= 1.0".to_owned());
                }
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
            if let Some(w) = guard.guard_width_m {
                if !w.is_finite() || w <= 0.0 {
                    return Err("guard_width_m must be positive".to_owned());
                }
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
                if let Some(w) = guard.guard_width_m {
                    if vias.inset_from_edge_m + vias.via_radius_m > w {
                        return Err("stitching vias extend outside guard_width_m".to_owned());
                    }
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
        let (z_gnd_lo, z_gnd_hi, z_sig_lo, z_sig_hi, z_diel_top, z_gnd_top_hi) =
            self.stack_z_levels();
        let t = self.metal_thickness_m;
        let metal = if self.uses_pec_sheets() {
            Material::pec()
        } else {
            conductor_material(self.conductor_sigma)
        };

        let mut scene = ContinuousScene::new();

        // 1. Dielectric layers
        match self.stackup {
            StackupKind::Microstrip {
                substrate_height_m,
                epsilon_r,
                coverlay,
            } => {
                let id = scene.add(
                    substrate_material("Substrate", epsilon_r),
                    Shape::cuboid([0.0, 0.0, 0.0], [board_x, board_y, substrate_height_m]),
                );
                scene.label(id, "substrate");
                if let Some(c) = coverlay {
                    let id = scene.add(
                        substrate_material("Coverlay", c.epsilon_r),
                        Shape::cuboid(
                            [0.0, 0.0, substrate_height_m],
                            [board_x, board_y, z_diel_top],
                        ),
                    );
                    scene.label(id, "coverlay");
                }
            }
            StackupKind::Stripline {
                height_below_m,
                er_below,
                er_above,
                ..
            } => {
                if (er_below - er_above).abs() < 1e-6 {
                    let id = scene.add(
                        substrate_material("Dielectric", er_below),
                        Shape::cuboid([0.0, 0.0, 0.0], [board_x, board_y, z_diel_top]),
                    );
                    scene.label(id, "dielectric");
                } else {
                    let bot = scene.add(
                        substrate_material("Dielectric (Bottom)", er_below),
                        Shape::cuboid([0.0, 0.0, 0.0], [board_x, board_y, height_below_m]),
                    );
                    scene.label(bot, "dielectric_bottom");
                    let top = scene.add(
                        substrate_material("Dielectric (Top)", er_above),
                        Shape::cuboid([0.0, 0.0, height_below_m], [board_x, board_y, z_diel_top]),
                    );
                    scene.label(top, "dielectric_top");
                }
            }
        }

        // 2. Reference ground plane(s)
        let add_plane = |scene: &mut ContinuousScene, z0: f64, z1: f64, name: &str| -> ShapeId {
            let shape = if t == 0.0 {
                Shape::sheet_xy(z0, (0.0, board_x), (0.0, board_y))
            } else {
                Shape::cuboid([0.0, 0.0, z0], [board_x, board_y, z1])
            };
            let id = scene.add(metal.clone(), shape);
            scene.label(id, name);
            id
        };
        let ground_bottom = add_plane(&mut scene, z_gnd_lo, z_gnd_hi, "ground_bottom");
        let _ground_top = z_gnd_top_hi.map(|z_hi| add_plane(&mut scene, z_diel_top, z_hi, "ground_top"));

        // 3. Signal trace(s)
        let add_strip =
            |scene: &mut ContinuousScene, (y0, y1): (f64, f64), name: &str| -> ShapeId {
                let shape = if t == 0.0 {
                    Shape::sheet_xy(z_sig_lo, (0.0, board_x), (y0, y1))
                } else {
                    Shape::cuboid([0.0, y0, z_sig_lo], [board_x, y1, z_sig_hi])
                };
                let id = scene.add(metal.clone(), shape);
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
                let z_via_lo = z_gnd_hi;
                let z_via_hi = z_gnd_top_hi.map_or(z_sig_lo, |_| z_diel_top);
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
                Aabb::cuboid([self.launch_x_m, y0, 0.0], [self.launch_x_m, y1, z_sig_lo]),
                Axis3D::Z,
            );
            scene.label(bot_src, format!("{prefix}_bottom"));
            if self.is_stripline() {
                let top_src = scene.add_source(
                    Aabb::cuboid(
                        [self.launch_x_m, y0, z_sig_hi],
                        [self.launch_x_m, y1, z_diel_top],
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
        let margin_above = match self.stackup {
            StackupKind::Microstrip { .. } => self.loop_margin_above_m,
            StackupKind::Stripline { height_above_m, .. } => {
                self.loop_margin_above_m.min(0.6 * height_above_m)
            }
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
        let (z_gnd_lo, _, _, z_sig_hi, z_diel_top, z_gnd_top_hi) = self.stack_z_levels();
        let reach = match self.stackup {
            StackupKind::Microstrip {
                substrate_height_m, ..
            } => substrate_height_m,
            StackupKind::Stripline {
                height_below_m,
                height_above_m,
                ..
            } => height_below_m.min(height_above_m),
        };
        let z_hi = z_gnd_top_hi.unwrap_or(z_sig_hi.max(z_diel_top) + reach);

        let span = |axis: Axis3D, (lo, hi): (f64, f64)| {
            let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
            a[axis as usize] = lo;
            b[axis as usize] = hi;
            Aabb::cuboid(a, b)
        };

        let mut mesher = Mesher::new(self.f_max_hz)
            .cells_per_wavelength(LINE_CELLS_PER_WAVELENGTH.min(at_resolution))
            .max_step(span(Axis3D::Z, (z_gnd_lo, z_hi)), Axis3D::Z, r)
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

        let pml_er_eff = match self.stackup {
            StackupKind::Microstrip { epsilon_r, .. } => 0.5 * (epsilon_r + 1.0),
            StackupKind::Stripline {
                er_below, er_above, ..
            } => 0.5 * (er_below + er_above),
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
