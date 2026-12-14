//! [`ViaConfig`]: the pure-data descriptor for a 3D PCB via transition, owning validation,
//! analytical reference formulas, [`ContinuousScene`] construction, and [`Mesher`] setup.

use std::f64::consts::PI;

use cgmath::{Quaternion, Rad, Rotation3};
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, Material, Measure, MeshReport, Mesher, Shape,
    cpml::PmlConfig,
};
use gpu_common::primitives::Axis3D;
use pcb_stackup::{DielectricKind, DielectricSummary, PcbStackup, StackupLayerKind};
use rf_math::{
    C0_SI, CoupledMicrostripAnalytics, DiffCoaxAnalytics, MicrostripAnalytics, coax_cage_impedance,
    coax_cage_impedance_2d, coupled_microstrip_kirschning_jensen,
    coupled_microstrip_width_for_zdiff, diff_coax_cage_impedance_2d, microstrip_hammerstad_jensen,
    microstrip_width_for_z0,
};

/// Cells per wavelength at the pulse's highest frequency, away from the conductors.
pub const LINE_CELLS_PER_WAVELENGTH: f64 = 15.0;

/// The four barrel-to-stitching-via voltage paths on each measurement plane: along `axis`, out
/// from the barrel (`+1`) or in towards it (`-1`, so the probe reads the voltage negated). The
/// microstrips feed the via from one side, so near the ground planes the field round the barrel
/// is lopsided; the four-way average cancels the first three azimuthal harmonics of that.
pub const VOLTAGE_PATHS: [(Axis3D, f64); 4] = [
    (Axis3D::X, 1.0),
    (Axis3D::Y, 1.0),
    (Axis3D::X, -1.0),
    (Axis3D::Y, -1.0),
];

/// Single-ended via or edge-coupled differential via pair with independent trace gap and 45°
/// dogbone fanout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViaTopology {
    /// Single signal barrel with single-ended entry/exit microstrips.
    SingleEnded,
    /// Symmetric `+` / `−` differential via pair separated by `via_pitch_m` along `Y`, fed by
    /// parallel coupled microstrips with edge-to-edge spacing `trace_gap_m` and 45° dogbone
    /// fanouts into the via pads.
    Differential {
        /// Centre-to-centre spacing between the `+` and `−` signal via barrels along `Y` (metres).
        via_pitch_m: f64,
        /// Edge-to-edge gap between the parallel entry/exit coupled microstrip traces (metres).
        trace_gap_m: f64,
    },
}

/// How the entry and exit microstrip widths are chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TraceWidth {
    /// Solve Hammerstad–Jensen (single-ended) or Kirschning–Jensen (differential) for the width
    /// that yields `z0_ohms` (single-ended `Z0` or differential `Z_diff`) on the outer prepreg.
    AutoTargetOhms(f64),
    /// Explicit physical trace width in metres.
    FixedM(f64),
}

/// Ground stitching vias surrounding the signal barrel(s) between the two inner ground planes
/// (`L2` and `L3`), turning the via into a coaxial section of controlled impedance.
///
/// - In [`ViaTopology::SingleEnded`], `count` rods are evenly spaced on a circle of radius
///   `cage_radius_m` around the barrel.
/// - In [`ViaTopology::Differential`], `count` rods are placed **per outer cylindrical arc**
///   (so `2 * count` rods total) around the `+` and `−` barrels at radius `cage_radius_m`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StitchingCage {
    /// Number of stitching vias in the ring (single-ended) or **per arc** (differential), `>= 1`.
    pub count: usize,
    /// Radius of the circle/arc each stitching via centre sits on around its signal barrel (metres).
    pub cage_radius_m: f64,
    /// Radius of each stitching via barrel (metres).
    pub rod_radius_m: f64,
    /// Angular offset of the first stitching via from `+X` (radians, single-ended only).
    pub angle_offset_rad: f64,
}

impl Default for StitchingCage {
    fn default() -> Self {
        Self {
            count: 8,
            cage_radius_m: 1.15e-3,
            rod_radius_m: 0.15e-3,
            angle_offset_rad: 0.0,
        }
    }
}

/// Predicted discontinuity along the signal path from port 1 to port 2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransitionMarker {
    pub name: &'static str,
    /// Predicted round-trip time from port 1 (seconds), measured from the pulse peak.
    pub round_trip_s: f64,
    /// Cumulative physical distance along the signal path from port 1 (metres).
    pub distance_m: f64,
}

fn substrate_material(label: &str, epsilon_r: f32, kind: DielectricKind, stripe_idx: usize) -> Material {
    let color = match kind {
        DielectricKind::Dielectric if stripe_idx.is_multiple_of(2) => [0.16, 0.45, 0.24, 0.45],
        DielectricKind::Dielectric => [0.22, 0.54, 0.30, 0.42],
        DielectricKind::SolderMask => [0.08, 0.48, 0.20, 0.40],
    };
    Material::dielectric(label, epsilon_r, 0.0, 1.0, color)
}

/// Complete physical and solver descriptor for a 3D multi-layer microstrip-to-via-to-microstrip
/// transition backed by [`PcbStackup`] (top entry microstrip → via through inner ground plane(s) →
/// bottom exit microstrip).
///
/// Designed as the stable front-end of the pipeline:
/// `ViaConfig::validate()` + `ViaConfig::build()` → [`ContinuousScene`].
#[derive(Clone, Debug, PartialEq)]
pub struct ViaConfig {
    /// Single-ended or differential via pair topology.
    pub topology: ViaTopology,
    /// Ordered top-to-bottom PCB stackup (`Copper: Signal/Ground`, `Dielectric`, surface `SolderMask`).
    pub stackup: PcbStackup,

    /// Radius of the signal via barrel (metres).
    pub barrel_radius_m: f64,
    /// Diameter of the round pad where the via meets each microstrip (metres).
    pub pad_diameter_m: f64,
    /// Nominal copper thickness of each pad (metres). On meshes coarser than this, the meshed
    /// pad is thickened to one `z` cell (`effective_pad_thickness_m`) to avoid sliver cells.
    pub pad_thickness_m: f64,
    /// Radius of the clearance antipad cut in both inner ground planes (metres).
    pub antipad_radius_m: f64,
    /// Optional ring of ground stitching vias between `L2` and `L3`.
    pub stitching: Option<StitchingCage>,

    /// Reference impedance of ports 1 and 2 (ohms).
    pub port_ohms: f64,
    /// Width of the top and bottom microstrips.
    pub trace_width: TraceWidth,
    /// Length of the top microstrip from port 1 to the via centre (metres).
    pub entry_length_m: f64,
    /// Length of the bottom microstrip from the via centre to port 2 (metres).
    pub exit_length_m: f64,
    /// Board margin past each port along `x` (metres).
    pub port_margin_m: f64,
    /// Total board width along `y` (metres).
    pub board_width_m: f64,
    /// Air padding above `L1` and below `L4` (metres).
    pub air_padding_m: f64,

    /// Target cell size at the via, traces, and ports in `x`/`y` (and `z`, clamped by
    /// `min_z_step_m`), in metres.
    pub resolution_m: f64,
    /// Finest `z` step in the outer prepreg / pad regions (metres).
    pub min_z_step_m: f64,
    /// Highest excited frequency of the Gaussian port pulse (Hz).
    pub f_max_hz: f64,
    /// Total simulated physical duration (seconds).
    pub duration_s: f64,
}

impl Default for ViaConfig {
    fn default() -> Self {
        Self::coax_4layer_default()
    }
}

impl ViaConfig {
    /// Standard 4-layer FR-4 coaxial via resolutions: 2, 4, 8, and 16 cells across the barrel.
    pub const SWEEP_M: [f64; 4] = [0.2e-3, 0.1e-3, 0.05e-3, 0.025e-3];

    /// The baseline 4-layer FR-4 coaxial via at a chosen cell resolution (metres).
    pub fn coax_4layer(resolution_m: f64) -> Self {
        Self {
            topology: ViaTopology::SingleEnded,
            stackup: PcbStackup::standard_4layer(0.4e-3, 4.4, 3.2e-3, 4.4, 0.0),
            barrel_radius_m: 0.2e-3,
            pad_diameter_m: 0.8e-3,
            pad_thickness_m: 0.05e-3,
            antipad_radius_m: 0.7e-3,
            stitching: Some(StitchingCage::default()),
            port_ohms: 50.0,
            trace_width: TraceWidth::AutoTargetOhms(50.0),
            entry_length_m: 7.0e-3,
            exit_length_m: 7.0e-3,
            port_margin_m: 1.0e-3,
            board_width_m: 7.0e-3,
            air_padding_m: 2.0e-3,
            resolution_m,
            min_z_step_m: 0.05e-3,
            f_max_hz: 40e9,
            duration_s: 0.8e-9,
        }
    }

    /// Default 4-layer coaxial via at 0.05 mm resolution (8 cells across the barrel).
    pub fn coax_4layer_default() -> Self {
        Self::coax_4layer(Self::SWEEP_M[2])
    }

    /// Preset with the same 4-layer board but no stitching vias around the barrel.
    pub fn unstitched_4layer_default() -> Self {
        Self {
            stitching: None,
            ..Self::coax_4layer_default()
        }
    }

    /// Baseline 4-layer FR-4 differential 100 Ω coaxial via pair with a two-cylindrical-arc
    /// stitching cage (`4` rods per arc = `8` total) and 45° dogbone fanout.
    pub fn diff_coax_4layer(resolution_m: f64) -> Self {
        Self {
            topology: ViaTopology::Differential {
                via_pitch_m: 1.0e-3,
                trace_gap_m: 0.25e-3,
            },
            stackup: PcbStackup::standard_4layer(0.4e-3, 4.4, 3.2e-3, 4.4, 0.0),
            barrel_radius_m: 0.2e-3,
            pad_diameter_m: 0.7e-3,
            pad_thickness_m: 0.05e-3,
            antipad_radius_m: 0.65e-3,
            stitching: Some(StitchingCage {
                count: 4,
                cage_radius_m: 1.05e-3,
                rod_radius_m: 0.15e-3,
                angle_offset_rad: 0.0,
            }),
            port_ohms: 100.0,
            trace_width: TraceWidth::AutoTargetOhms(100.0),
            entry_length_m: 7.0e-3,
            exit_length_m: 7.0e-3,
            port_margin_m: 1.0e-3,
            board_width_m: 8.0e-3,
            air_padding_m: 2.0e-3,
            resolution_m,
            min_z_step_m: 0.05e-3,
            f_max_hz: 40e9,
            duration_s: 0.8e-9,
        }
    }

    /// Default 4-layer differential 100 Ω coaxial via at 0.05 mm resolution.
    pub fn diff_coax_4layer_default() -> Self {
        Self::diff_coax_4layer(Self::SWEEP_M[2])
    }

    pub fn is_differential(&self) -> bool {
        matches!(self.topology, ViaTopology::Differential { .. })
    }

    pub fn via_pitch_m(&self) -> Option<f64> {
        match self.topology {
            ViaTopology::SingleEnded => None,
            ViaTopology::Differential { via_pitch_m, .. } => Some(via_pitch_m),
        }
    }

    pub fn trace_gap_m(&self) -> Option<f64> {
        match self.topology {
            ViaTopology::SingleEnded => None,
            ViaTopology::Differential { trace_gap_m, .. } => Some(trace_gap_m),
        }
    }

    /// Signal barrel centres in world `(x, y)` coordinates: `[center]` for single-ended or
    /// `[plus, minus]` (`+Y`, `-Y`) for differential.
    pub fn barrel_centres(&self) -> Vec<(f64, f64)> {
        let (vx, yc) = self.via_centre();
        match self.topology {
            ViaTopology::SingleEnded => vec![(vx, yc)],
            ViaTopology::Differential { via_pitch_m, .. } => {
                let half = 0.5 * via_pitch_m;
                vec![(vx, yc + half), (vx, yc - half)]
            }
        }
    }

    /// Straight entry/exit microstrip centre `y` coordinates: `[yc]` for single-ended or
    /// `[y_plus, y_minus]` for differential.
    pub fn trace_centres_y(&self) -> Result<Vec<f64>, String> {
        let (_, yc) = self.via_centre();
        match self.topology {
            ViaTopology::SingleEnded => Ok(vec![yc]),
            ViaTopology::Differential { trace_gap_m, .. } => {
                let w = self.resolved_trace_width_m()?;
                let half = 0.5 * (w + trace_gap_m);
                Ok(vec![yc + half, yc - half])
            }
        }
    }

    /// Horizontal (`X`) run of each 45° dogbone fanout segment between the parallel coupled
    /// microstrips and the differential via pads (metres). Returns `0.0` in single-ended mode
    /// or when the trace already enters the via pad directly without needing a dogbone stub.
    pub fn dogbone_dx_m(&self) -> Result<f64, String> {
        match self.topology {
            ViaTopology::SingleEnded => Ok(0.0),
            ViaTopology::Differential {
                via_pitch_m,
                trace_gap_m,
            } => {
                let w = self.resolved_trace_width_m()?;
                let dy = (0.5 * via_pitch_m - 0.5 * (w + trace_gap_m)).abs();
                let seg_len = dy * 2f64.sqrt();
                let min_dogbone_len = 0.5 * self.pad_diameter_m + self.resolution_m;
                Ok(if seg_len > min_dogbone_len { dy } else { 0.0 })
            }
        }
    }

    /// Stitching rod `(dx, dy)` positions relative to [`Self::via_centre`].
    ///
    /// - Single-ended: `cage.count` rods evenly spaced around the circle of radius `cage_radius_m`.
    /// - Differential: `cage.count` rods **per outer cylindrical arc** (so `2 * cage.count` total)
    ///   around the `+` and `−` barrels at `(0, ±via_pitch_m / 2)`.
    pub fn stitching_rod_positions_rel(&self) -> Vec<(f64, f64)> {
        let Some(cage) = self.stitching else {
            return Vec::new();
        };
        if cage.count == 0 {
            return Vec::new();
        }
        let rc = cage.cage_radius_m;
        let n = cage.count;
        match self.topology {
            ViaTopology::SingleEnded => (0..n)
                .map(|k| {
                    let phi = cage.angle_offset_rad + 2.0 * PI * k as f64 / n as f64;
                    (rc * phi.cos(), rc * phi.sin())
                })
                .collect(),
            ViaTopology::Differential { via_pitch_m, .. } => {
                let half_p = 0.5 * via_pitch_m;
                let mut rods = Vec::with_capacity(2 * n);
                if rc > half_p {
                    // Two intersecting circles of radius Rc centred at (0, ±half_p):
                    // Upper outer arc around (0, +half_p) spans [-alpha, pi + alpha].
                    // Lower outer arc around (0, -half_p) spans [pi - alpha, 2*pi + alpha].
                    let alpha = (half_p / rc).clamp(-1.0, 1.0).asin();
                    let span = PI + 2.0 * alpha;
                    for k in 0..n {
                        let frac = (k as f64 + 0.5) / n as f64;
                        let phi_p = -alpha + frac * span;
                        rods.push((rc * phi_p.cos(), half_p + rc * phi_p.sin()));
                    }
                    for k in 0..n {
                        let frac = (k as f64 + 0.5) / n as f64;
                        let phi_n = (PI - alpha) + frac * span;
                        rods.push((rc * phi_n.cos(), -half_p + rc * phi_n.sin()));
                    }
                } else {
                    // Non-overlapping rings around each barrel.
                    for k in 0..n {
                        let phi = cage.angle_offset_rad + 2.0 * PI * (k as f64 + 0.5) / n as f64;
                        rods.push((rc * phi.cos(), half_p + rc * phi.sin()));
                    }
                    for k in 0..n {
                        let phi = cage.angle_offset_rad + 2.0 * PI * (k as f64 + 0.5) / n as f64;
                        rods.push((rc * phi.cos(), -half_p + rc * phi.sin()));
                    }
                }
                rods
            }
        }
    }

    /// Stitching rod centres in world `(x, y)` coordinates.
    pub fn stitching_rod_positions(&self) -> Vec<(f64, f64)> {
        let (vx, yc) = self.via_centre();
        self.stitching_rod_positions_rel()
            .into_iter()
            .map(|(dx, dy)| (vx + dx, yc + dy))
            .collect()
    }

    /// Human-readable resolution label, e.g. `"0.050 mm (8 cells across the barrel)"`.
    pub fn label(&self) -> String {
        format!(
            "{:.3} mm ({:.0} cells across the barrel)",
            self.resolution_m * 1e3,
            self.cells_across_barrel()
        )
    }

    pub fn cells_across_barrel(&self) -> f64 {
        2.0 * self.barrel_radius_m / self.resolution_m
    }

    pub fn z_step_m(&self) -> f64 {
        self.resolution_m.max(self.min_z_step_m)
    }

    /// Thickness of the pads on this mesh: at least one `z` cell so coarse meshes do not inherit
    /// sliver cells and tiny CFL timesteps.
    pub fn effective_pad_thickness_m(&self) -> f64 {
        self.pad_thickness_m.max(self.z_step_m())
    }

    /// Top-most `Signal` copper layer index in `self.stackup.layers` (Port 1 entry microstrip).
    pub fn entry_signal_idx(&self) -> Option<usize> {
        self.stackup.signal_layer_indices().first().copied()
    }

    /// Bottom-most `Signal` copper layer index in `self.stackup.layers` (Port 2 exit microstrip).
    /// Returns `None` if fewer than 2 `Signal` layers exist.
    pub fn exit_signal_idx(&self) -> Option<usize> {
        let sigs = self.stackup.signal_layer_indices();
        (sigs.len() >= 2).then(|| *sigs.last().unwrap())
    }

    /// All `Ground` (`Plane`) copper layer indices strictly between `entry_signal_idx` and
    /// `exit_signal_idx`, ordered top-to-bottom.
    pub fn inner_plane_indices(&self) -> Vec<usize> {
        let (Some(entry), Some(exit)) = (self.entry_signal_idx(), self.exit_signal_idx()) else {
            return Vec::new();
        };
        ((entry + 1)..exit)
            .filter(|&i| self.stackup.layers[i].is_plane())
            .collect()
    }

    /// Shifted `z` spans `(z_lo, z_hi)` for every layer in `self.stackup.layers`, with the bottom
    /// of `exit_signal_idx` sitting at `z = 0.0`.
    pub fn layer_z_spans(&self) -> Option<Vec<(f64, f64)>> {
        let exit = self.exit_signal_idx()?;
        let raw = self.stackup.z_spans_from_bottom();
        let z_ref = raw[exit].0;
        Some(raw.into_iter().map(|(a, b)| (a - z_ref, b - z_ref)).collect())
    }

    /// Dielectric summary between the top entry signal layer and the highest inner ground plane.
    pub fn top_prepreg_summary(&self) -> Option<DielectricSummary> {
        let entry = self.entry_signal_idx()?;
        let planes = self.inner_plane_indices();
        let top_plane = *planes.first()?;
        self.stackup.dielectric_between(entry, top_plane)
    }

    /// Dielectric summary between the lowest inner ground plane and the bottom exit signal layer.
    pub fn bot_prepreg_summary(&self) -> Option<DielectricSummary> {
        let exit = self.exit_signal_idx()?;
        let planes = self.inner_plane_indices();
        let bot_plane = *planes.last()?;
        self.stackup.dielectric_between(bot_plane, exit)
    }

    /// Dielectric summary across the core between the highest and lowest inner ground planes.
    pub fn core_summary(&self) -> Option<DielectricSummary> {
        let planes = self.inner_plane_indices();
        if planes.len() < 2 {
            return None;
        }
        self.stackup
            .dielectric_between(*planes.first().unwrap(), *planes.last().unwrap())
    }

    /// Effective outer prepreg thickness (between top entry signal and top-most inner ground plane).
    pub fn prepreg_thickness_m(&self) -> f64 {
        self.top_prepreg_summary()
            .map_or(0.4e-3, |d| d.total_thickness_m)
    }

    /// Effective outer prepreg relative permittivity.
    pub fn prepreg_er(&self) -> f32 {
        self.top_prepreg_summary()
            .map_or(4.4, |d| d.effective_er as f32)
    }

    /// Total core dielectric thickness between top-most and bottom-most inner ground planes.
    pub fn core_thickness_m(&self) -> f64 {
        self.core_summary()
            .map_or(3.2e-3, |d| d.total_thickness_m)
    }

    /// Effective core relative permittivity between top-most and bottom-most inner ground planes.
    pub fn core_er(&self) -> f32 {
        self.core_summary().map_or(4.4, |d| d.effective_er as f32)
    }

    /// `z` coordinates of `[exit_signal, bottom_plane, top_plane, entry_signal]`, bottom to top.
    pub fn layers_z(&self) -> [f64; 4] {
        if let (Some(spans), Some(entry), Some(exit)) = (
            self.layer_z_spans(),
            self.entry_signal_idx(),
            self.exit_signal_idx(),
        ) {
            let planes = self.inner_plane_indices();
            if planes.len() >= 2 {
                let top_p = *planes.first().unwrap();
                let bot_p = *planes.last().unwrap();
                return [
                    spans[exit].0,
                    spans[bot_p].0,
                    spans[top_p].1,
                    spans[entry].1,
                ];
            }
        }
        let (h, c) = (self.prepreg_thickness_m(), self.core_thickness_m());
        [0.0, h, h + c, 2.0 * h + c]
    }

    /// The coaxial section's two measurement planes, a quarter of the core in from each ground.
    pub fn coax_planes_z(&self) -> [f64; 2] {
        let [_, l3, l2, _] = self.layers_z();
        let c = (l2 - l3).max(1e-9);
        [l3 + 0.25 * c, l3 + 0.75 * c]
    }

    pub fn port1_x_m(&self) -> f64 {
        self.port_margin_m
    }

    pub fn via_x_m(&self) -> f64 {
        self.port_margin_m + self.entry_length_m
    }

    pub fn port2_x_m(&self) -> f64 {
        self.port_margin_m + self.entry_length_m + self.exit_length_m
    }

    pub fn board_length_m(&self) -> f64 {
        self.port2_x_m() + self.port_margin_m
    }

    pub fn via_centre(&self) -> (f64, f64) {
        (self.via_x_m(), 0.5 * self.board_width_m)
    }

    /// Cutoff of the first higher parallel-plate mode between `L2` and `L3`:
    /// `c / (2 * h_core * sqrt(core_er))`.
    pub fn core_cutoff_hz(&self) -> f64 {
        C0_SI / (2.0 * self.core_thickness_m() * f64::from(self.core_er()).sqrt())
    }

    /// Resolved microstrip trace width (metres), either solved for target impedance or fixed.
    pub fn resolved_trace_width_m(&self) -> Result<f64, String> {
        match self.trace_width {
            TraceWidth::AutoTargetOhms(z_target) => match self.topology {
                ViaTopology::SingleEnded => microstrip_width_for_z0(
                    z_target,
                    self.prepreg_thickness_m(),
                    f64::from(self.prepreg_er()),
                    0.0,
                ),
                ViaTopology::Differential { trace_gap_m, .. } => {
                    coupled_microstrip_width_for_zdiff(
                        z_target,
                        trace_gap_m,
                        self.prepreg_thickness_m(),
                        f64::from(self.prepreg_er()),
                        0.0,
                    )
                }
            },
            TraceWidth::FixedM(w) => {
                if w.is_finite() && w > 0.0 {
                    Ok(w)
                } else {
                    Err("trace width must be finite and positive".to_owned())
                }
            }
        }
    }

    /// Hammerstad–Jensen analytical parameters of the outer microstrips (single-ended).
    pub fn microstrip_analytics(&self) -> Result<MicrostripAnalytics, String> {
        let w = self.resolved_trace_width_m()?;
        microstrip_hammerstad_jensen(
            w,
            self.prepreg_thickness_m(),
            f64::from(self.prepreg_er()),
            0.0,
        )
    }

    /// Kirschning–Jensen analytical parameters of the outer edge-coupled differential microstrips
    /// (returns `None` in single-ended mode).
    pub fn coupled_microstrip_analytics(&self) -> Option<Result<CoupledMicrostripAnalytics, String>> {
        let ViaTopology::Differential { trace_gap_m, .. } = self.topology else {
            return None;
        };
        let w = match self.resolved_trace_width_m() {
            Ok(w) => w,
            Err(e) => return Some(Err(e)),
        };
        Some(coupled_microstrip_kirschning_jensen(
            w,
            trace_gap_m,
            self.prepreg_thickness_m(),
            f64::from(self.prepreg_er()),
            0.0,
        ))
    }

    /// Analytical target impedance of the outer entry/exit microstrip feed (`Z0` for single-ended,
    /// `Z_diff` for differential).
    pub fn feed_impedance_ohms(&self) -> Result<f64, String> {
        match self.topology {
            ViaTopology::SingleEnded => Ok(self.microstrip_analytics()?.z0_ohms),
            ViaTopology::Differential { .. } => {
                Ok(self.coupled_microstrip_analytics().unwrap()?.z_diff_ohms)
            }
        }
    }

    /// Coaxial section impedance from the 2D quasi-static cross-section solve:
    /// - Single-ended: `Z0` when a stitching cage is configured.
    /// - Differential: `Z_diff` (works both with a two-arc stitching cage and unstitched).
    pub fn coax_z0_2d(&self) -> Option<Result<f64, String>> {
        match self.topology {
            ViaTopology::SingleEnded => {
                let cage = self.stitching?;
                Some(coax_cage_impedance_2d(
                    self.barrel_radius_m,
                    cage.cage_radius_m,
                    cage.rod_radius_m,
                    cage.count,
                    f64::from(self.core_er()),
                    64,
                ))
            }
            ViaTopology::Differential { .. } => {
                self.diff_coax_2d().map(|r| r.map(|a| a.z_diff_ohms))
            }
        }
    }

    /// Full 2D quasi-static modal analysis (`Z_diff`, `Z_comm`, `Z0_odd`, `Z0_even`, `k`) for a
    /// differential via pair (returns `None` in single-ended mode).
    pub fn diff_coax_2d(&self) -> Option<Result<DiffCoaxAnalytics, String>> {
        let ViaTopology::Differential { via_pitch_m, .. } = self.topology else {
            return None;
        };
        let rods = self.stitching_rod_positions_rel();
        let rod_r = self.stitching.map_or(0.0, |c| c.rod_radius_m);
        Some(diff_coax_cage_impedance_2d(
            self.barrel_radius_m,
            via_pitch_m,
            &rods,
            rod_r,
            f64::from(self.core_er()),
            32,
        ))
    }

    /// Coaxial section impedance from the closed-form approximation (single-ended stitched only).
    pub fn coax_z0_closed_form(&self) -> Option<Result<f64, String>> {
        if self.is_differential() {
            return None;
        }
        let cage = self.stitching?;
        Some(coax_cage_impedance(
            self.barrel_radius_m,
            cage.cage_radius_m,
            cage.rod_radius_m,
            cage.count,
            f64::from(self.core_er()),
        ))
    }

    /// Allowed relative error of the via's impedance against the 2D solve at this resolution.
    pub fn coax_z0_tolerance(&self) -> f64 {
        let cells = self.cells_across_barrel();
        if cells >= 16.0 {
            0.04
        } else if cells >= 8.0 {
            0.06
        } else if cells >= 4.0 {
            0.08
        } else {
            0.15
        }
    }

    /// Allowed relative error of the microstrips' TDR level against Hammerstad–Jensen.
    pub fn microstrip_tolerance(&self) -> f64 {
        let cells = self.prepreg_thickness_m() / self.z_step_m();
        if cells >= 8.0 {
            0.05
        } else if cells >= 4.0 {
            0.08
        } else {
            0.12
        }
    }

    /// Half-side of the square current loop around each signal barrel inside the core.
    fn current_loop_half_side_m(&self) -> Option<f64> {
        let inner = self.barrel_radius_m;
        match self.topology {
            ViaTopology::SingleEnded => {
                let cage = self.stitching?;
                let outer = (cage.cage_radius_m - cage.rod_radius_m) / 2f64.sqrt();
                (outer > inner).then_some(0.5 * (inner + outer))
            }
            ViaTopology::Differential { via_pitch_m, .. } => {
                // Keep each loop strictly on its own side of y = yc so it encloses only one barrel.
                let midplane_cap = 0.5 * via_pitch_m - 0.5 * self.resolution_m;
                let cage_cap = self
                    .stitching
                    .map_or(f64::INFINITY, |c| (c.cage_radius_m - c.rod_radius_m) / 2f64.sqrt());
                let outer = midplane_cap.min(cage_cap);
                (outer > inner).then_some(0.5 * (inner + outer))
            }
        }
    }

    /// Predicted round-trip times and cumulative physical path distances from port 1 to every
    /// transition along the signal path.
    pub fn transitions(&self) -> Result<Vec<TransitionMarker>, String> {
        let v_ms = match self.topology {
            ViaTopology::SingleEnded => self.microstrip_analytics()?.phase_velocity_m_s,
            ViaTopology::Differential { .. } => {
                self.coupled_microstrip_analytics().unwrap()?.vp_odd_m_s
            }
        };
        let top_h = self.prepreg_thickness_m();
        let bot_h = self
            .bot_prepreg_summary()
            .map_or(top_h, |d| d.total_thickness_m);
        let bot_er = self
            .bot_prepreg_summary()
            .map_or(self.prepreg_er(), |d| d.effective_er as f32);
        let core_h = self.core_thickness_m();
        let v_prepreg_top = C0_SI / f64::from(self.prepreg_er()).sqrt();
        let v_prepreg_bot = C0_SI / f64::from(bot_er).sqrt();
        let v_core = C0_SI / f64::from(self.core_er()).sqrt();
        let dogbone_extra = self.dogbone_dx_m()? * (2f64.sqrt() - 1.0);
        let entry_path = self.entry_length_m + dogbone_extra;
        let exit_path = self.exit_length_m + dogbone_extra;

        let segments = [
            (
                "Microstrip → via (top pad)",
                2.0 * entry_path / v_ms,
                entry_path,
            ),
            (
                "Via → coaxial section (L2)",
                2.0 * top_h / v_prepreg_top,
                top_h,
            ),
            (
                "Coaxial section → via (L3)",
                2.0 * core_h / v_core,
                core_h,
            ),
            (
                "Via (bottom pad) → microstrip",
                2.0 * bot_h / v_prepreg_bot,
                bot_h,
            ),
            (
                "Microstrip → port 2",
                2.0 * exit_path / v_ms,
                exit_path,
            ),
        ];

        let mut t = 0.0;
        let mut d = 0.0;
        let mut out = vec![TransitionMarker {
            name: "Port 1 → microstrip",
            round_trip_s: 0.0,
            distance_m: 0.0,
        }];
        for (name, dt, dd) in segments {
            t += dt;
            d += dd;
            out.push(TransitionMarker {
                name,
                round_trip_s: t,
                distance_m: d,
            });
        }
        Ok(out)
    }

    /// Maps a round-trip time `t_s` (measured from the pulse peak at port 1) to an approximate
    /// physical distance along the path (metres), piecewise-linear across the stackup sections.
    pub fn round_trip_time_to_distance_m(
        transitions: &[TransitionMarker],
        t_s: f64,
    ) -> f64 {
        if transitions.len() < 2 || t_s <= 0.0 {
            return 0.0;
        }
        for pair in transitions.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if t_s <= b.round_trip_s {
                let dt = (b.round_trip_s - a.round_trip_s).max(f64::MIN_POSITIVE);
                let frac = (t_s - a.round_trip_s) / dt;
                return a.distance_m + frac * (b.distance_m - a.distance_m);
            }
        }
        let last = transitions[transitions.len() - 1];
        let prev = transitions[transitions.len() - 2];
        let v_last = (last.distance_m - prev.distance_m)
            / (last.round_trip_s - prev.round_trip_s).max(f64::MIN_POSITIVE);
        last.distance_m + (t_s - last.round_trip_s) * v_last
    }

    /// Validates all physical and numerical invariants of this via configuration.
    pub fn validate(&self) -> Result<(), String> {
        self.stackup.validate()?;
        if self.entry_signal_idx().is_none() || self.exit_signal_idx().is_none() {
            return Err(
                "3D via stackup requires at least two Signal copper layers (entry and exit)"
                    .to_owned(),
            );
        }
        if self.inner_plane_indices().len() < 2 {
            return Err(
                "3D via stackup requires at least two Ground plane layers between entry and exit Signal layers"
                    .to_owned(),
            );
        }
        if self.top_prepreg_summary().is_none()
            || self.core_summary().is_none()
            || self.bot_prepreg_summary().is_none()
        {
            return Err(
                "3D via stackup requires dielectric layers separating signal and ground layers"
                    .to_owned(),
            );
        }

        let positive_checks = [
            ("barrel_radius_m", self.barrel_radius_m),
            ("pad_diameter_m", self.pad_diameter_m),
            ("pad_thickness_m", self.pad_thickness_m),
            ("antipad_radius_m", self.antipad_radius_m),
            ("port_ohms", self.port_ohms),
            ("entry_length_m", self.entry_length_m),
            ("exit_length_m", self.exit_length_m),
            ("port_margin_m", self.port_margin_m),
            ("board_width_m", self.board_width_m),
            ("air_padding_m", self.air_padding_m),
            ("resolution_m", self.resolution_m),
            ("min_z_step_m", self.min_z_step_m),
            ("f_max_hz", self.f_max_hz),
            ("duration_s", self.duration_s),
        ];
        for (name, v) in positive_checks {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be finite and positive (got {v})"));
            }
        }
        if self.antipad_radius_m <= self.barrel_radius_m {
            return Err("antipad_radius_m must be larger than barrel_radius_m".to_owned());
        }
        if 0.5 * self.pad_diameter_m < self.barrel_radius_m {
            return Err("pad_diameter_m must be at least 2 * barrel_radius_m".to_owned());
        }
        let w = self.resolved_trace_width_m()?;
        match self.topology {
            ViaTopology::SingleEnded => {
                if w >= self.board_width_m {
                    return Err("trace width must be narrower than board_width_m".to_owned());
                }
            }
            ViaTopology::Differential {
                via_pitch_m,
                trace_gap_m,
            } => {
                if !via_pitch_m.is_finite() || via_pitch_m <= 0.0 {
                    return Err(format!(
                        "via_pitch_m must be finite and positive (got {via_pitch_m})"
                    ));
                }
                if !trace_gap_m.is_finite() || trace_gap_m <= 0.0 {
                    return Err(format!(
                        "trace_gap_m must be finite and positive (got {trace_gap_m})"
                    ));
                }
                if via_pitch_m <= 2.0 * self.barrel_radius_m {
                    return Err(
                        "differential via barrels overlap (via_pitch_m must exceed 2 * barrel_radius_m)"
                            .to_owned(),
                    );
                }
                if via_pitch_m <= self.pad_diameter_m {
                    return Err(
                        "differential via pads overlap (via_pitch_m must exceed pad_diameter_m)"
                            .to_owned(),
                    );
                }
                if 2.0 * w + trace_gap_m >= self.board_width_m {
                    return Err(
                        "differential microstrip pair extends past board_width_m".to_owned(),
                    );
                }
                let dogbone_dx = self.dogbone_dx_m()?;
                let dogbone_reach = dogbone_dx + 0.5 * self.pad_diameter_m.max(w);
                if dogbone_reach >= self.entry_length_m || dogbone_reach >= self.exit_length_m {
                    return Err("dogbone fanout overlaps port 1 or port 2".to_owned());
                }
            }
        }

        let half_p = 0.5 * self.via_pitch_m().unwrap_or(0.0);
        let single_feature_r = self
            .antipad_radius_m
            .max(0.5 * self.pad_diameter_m)
            .max(self.stitching.map_or(0.0, |c| c.cage_radius_m + c.rod_radius_m));
        if half_p + single_feature_r >= 0.5 * self.board_width_m {
            return Err("via/cage extends past the board_width_m edge".to_owned());
        }
        if single_feature_r >= self.entry_length_m || single_feature_r >= self.exit_length_m {
            return Err("via/cage overlaps port 1 or port 2".to_owned());
        }

        if let Some(cage) = self.stitching {
            if cage.count == 0 {
                return Err("stitching cage count must be >= 1 (or set stitching = None)".to_owned());
            }
            if !cage.cage_radius_m.is_finite()
                || cage.cage_radius_m <= 0.0
                || !cage.rod_radius_m.is_finite()
                || cage.rod_radius_m <= 0.0
            {
                return Err("stitching cage_radius_m and rod_radius_m must be positive".to_owned());
            }
            if self.barrel_radius_m + cage.rod_radius_m >= cage.cage_radius_m {
                return Err("barrel touches stitching vias".to_owned());
            }
            if cage.cage_radius_m - cage.rod_radius_m <= self.antipad_radius_m {
                return Err(
                    "stitching vias must sit outside the antipad clearance (cage_radius - rod_radius > antipad_radius)"
                        .to_owned(),
                );
            }
            let rods = self.stitching_rod_positions_rel();
            let barrels_rel: Vec<(f64, f64)> = match self.topology {
                ViaTopology::SingleEnded => vec![(0.0, 0.0)],
                ViaTopology::Differential { via_pitch_m, .. } => {
                    vec![(0.0, 0.5 * via_pitch_m), (0.0, -0.5 * via_pitch_m)]
                }
            };
            for &(rx, ry) in &rods {
                for &(bx, by) in &barrels_rel {
                    let d = (rx - bx).hypot(ry - by);
                    if d <= self.barrel_radius_m + cage.rod_radius_m {
                        return Err("barrel touches stitching vias".to_owned());
                    }
                    if d <= self.antipad_radius_m + cage.rod_radius_m - 1e-12 {
                        return Err(
                            "stitching vias must sit outside the antipad clearance (cage_radius - rod_radius > antipad_radius)"
                                .to_owned(),
                        );
                    }
                }
            }
            for i in 0..rods.len() {
                for j in (i + 1)..rods.len() {
                    let d = (rods[i].0 - rods[j].0).hypot(rods[i].1 - rods[j].1);
                    if d <= 2.0 * cage.rod_radius_m {
                        return Err("neighbouring stitching vias overlap".to_owned());
                    }
                }
            }
        }
        Ok(())
    }

    /// Validates this configuration and builds the physical [`ContinuousScene`] in metres.
    ///
    /// Feature labels are stable so downstream stages (`Mesher` → `DiscreteScene` → `Simulation`)
    /// can resolve ports and optional core probes without extra wrapper structs:
    /// - `"port1"`, `"port2"`
    /// - `"pad_top"`, `"pad_bottom"`
    /// - `"coax_v1_0"`..`"coax_v2_3"`, `"coax_i1"`, `"coax_i2"` (when a stitching cage is present)
    pub fn build(&self) -> Result<ContinuousScene, String> {
        self.validate()?;

        let spans = self
            .layer_z_spans()
            .ok_or_else(|| "invalid stackup for via_3d".to_owned())?;
        let planes = self.inner_plane_indices();
        let [l4, l3, l2, l1] = self.layers_z();
        let (bx, by) = (self.board_length_m(), self.board_width_m);
        let (vx, yc) = self.via_centre();
        let w = self.resolved_trace_width_m()?;
        let t = self.effective_pad_thickness_m();
        let barrels = self.barrel_centres();
        let trace_ys = self.trace_centres_y()?;
        let dogbone_dx = self.dogbone_dx_m()?;
        let mut scene = ContinuousScene::new();

        // 1. Dielectric and optional surface soldermask layers across the full stackup.
        let mut diel_stripe = 0usize;
        for (idx, layer) in self.stackup.layers.iter().enumerate() {
            let StackupLayerKind::Dielectric {
                epsilon_r, kind, ..
            } = layer.kind
            else {
                continue;
            };
            let (z0, z1) = spans[idx];
            let stripe = diel_stripe;
            if kind == DielectricKind::Dielectric {
                diel_stripe += 1;
            }
            if z1 > z0 {
                let id = scene.add(
                    substrate_material(&layer.name, epsilon_r, kind, stripe),
                    Shape::cuboid([0.0, 0.0, z0], [bx, by, z1]),
                );
                scene.label(id, format!("diel_L{idx}"));
            }
        }

        // 2. Inner reference ground planes + antipad cutouts (all Plane layers between entry & exit).
        let antipad_h = 2.0
            * self
                .prepreg_thickness_m()
                .min(0.5 * self.core_thickness_m());
        for (ord, &plane_idx) in planes.iter().enumerate() {
            let z = 0.5 * (spans[plane_idx].0 + spans[plane_idx].1);
            let name = format!("ground_L{plane_idx}");
            let id = scene.add(Material::pec(), Shape::sheet_xy(z, (0.0, bx), (0.0, by)));
            scene.label(id, name.clone());
            // Clamp antipad carve height so it never reaches adjacent copper layers
            let local_h = antipad_h.min(
                self.stackup
                    .layers
                    .get(plane_idx.saturating_sub(1))
                    .map_or(antipad_h, |l| l.thickness_m),
            );
            let _ = ord;
            for (idx, &(cx, cy)) in barrels.iter().enumerate() {
                let id = scene.remove_from(
                    Material::pec(),
                    Shape::cylinder(Axis3D::Z, [cx, cy, z], self.antipad_radius_m, local_h),
                );
                let suffix = if barrels.len() == 1 {
                    String::new()
                } else if idx == 0 {
                    "_p".to_owned()
                } else {
                    "_n".to_owned()
                };
                scene.label(id, format!("antipad_{name}{suffix}"));
            }
        }

        // Entry (L1) and exit (L4) microstrip traces, plus 45° dogbone fanouts when differential
        // trace centres differ from via centres.
        let x_elbow_in = vx - dogbone_dx;
        let x_elbow_out = vx + dogbone_dx;
        for (idx, (&(cx, cy), &ty)) in barrels.iter().zip(&trace_ys).enumerate() {
            let suffix = if barrels.len() == 1 {
                ""
            } else if idx == 0 {
                "_p"
            } else {
                "_n"
            };
            let (ty0, ty1) = (ty - 0.5 * w, ty + 0.5 * w);

            let top = scene.add(
                Material::pec(),
                Shape::sheet_xy(l1, (self.port1_x_m(), x_elbow_in), (ty0, ty1)),
            );
            scene.label(top, format!("trace_top{suffix}"));

            let bottom = scene.add(
                Material::pec(),
                Shape::sheet_xy(l4, (x_elbow_out, self.port2_x_m()), (ty0, ty1)),
            );
            scene.label(bottom, format!("trace_bottom{suffix}"));

            if dogbone_dx > 0.0 {
                let seg_len = dogbone_dx.hypot(cy - ty);
                let angle_in = (cy - ty).atan2(cx - x_elbow_in);
                let angle_out = (ty - cy).atan2(x_elbow_out - cx);

                // Top dogbone (L1: elbow -> via pad)
                let elbow_top = scene.add(
                    Material::pec(),
                    Shape::cylinder(Axis3D::Z, [x_elbow_in, ty, l1 + 0.5 * t], 0.5 * w, t),
                );
                scene.label(elbow_top, format!("elbow_top{suffix}"));
                let dog_top = scene.add(
                    Material::pec(),
                    Shape::cuboid(
                        [-0.5 * seg_len, -0.5 * w, -0.5 * t],
                        [0.5 * seg_len, 0.5 * w, 0.5 * t],
                    )
                    .transformed(
                        [0.5 * (x_elbow_in + cx), 0.5 * (ty + cy), l1 + 0.5 * t],
                        Quaternion::from_angle_z(Rad(angle_in)),
                    ),
                );
                scene.label(dog_top, format!("dogbone_top{suffix}"));

                // Bottom dogbone (L4: via pad -> elbow)
                let elbow_bot = scene.add(
                    Material::pec(),
                    Shape::cylinder(Axis3D::Z, [x_elbow_out, ty, l4 - 0.5 * t], 0.5 * w, t),
                );
                scene.label(elbow_bot, format!("elbow_bottom{suffix}"));
                let dog_bot = scene.add(
                    Material::pec(),
                    Shape::cuboid(
                        [-0.5 * seg_len, -0.5 * w, -0.5 * t],
                        [0.5 * seg_len, 0.5 * w, 0.5 * t],
                    )
                    .transformed(
                        [0.5 * (cx + x_elbow_out), 0.5 * (cy + ty), l4 - 0.5 * t],
                        Quaternion::from_angle_z(Rad(angle_out)),
                    ),
                );
                scene.label(dog_bot, format!("dogbone_bottom{suffix}"));
            }

            // Pads & barrels
            for (z, name) in [(l1 + 0.5 * t, "pad_top"), (l4 - 0.5 * t, "pad_bottom")] {
                let id = scene.add(
                    Material::pec(),
                    Shape::cylinder(Axis3D::Z, [cx, cy, z], 0.5 * self.pad_diameter_m, t),
                );
                scene.label(id, format!("{name}{suffix}"));
            }

            let id = scene.add(
                Material::pec(),
                Shape::cylinder(
                    Axis3D::Z,
                    [cx, cy, 0.5 * (l4 + l1)],
                    self.barrel_radius_m,
                    l1 - l4,
                ),
            );
            scene.label(id, format!("barrel{suffix}"));
        }

        // Ground stitching rods (full circle for single-ended, two outer cylindrical arcs for
        // differential).
        if let Some(cage) = self.stitching {
            for (k, (rx, ry)) in self.stitching_rod_positions().into_iter().enumerate() {
                let id = scene.add(
                    Material::pec(),
                    Shape::cylinder(
                        Axis3D::Z,
                        [rx, ry, 0.5 * (l3 + l2)],
                        cage.rod_radius_m,
                        l2 - l3,
                    ),
                );
                scene.label(id, format!("stitching_via_{k}"));
            }
        }

        // Lumped ports
        match self.topology {
            ViaTopology::SingleEnded => {
                let (y0, y1) = (yc - 0.5 * w, yc + 0.5 * w);
                let port1 = scene.add_port(
                    Aabb::cuboid([self.port1_x_m(), y0, l2], [self.port1_x_m(), y1, l1]),
                    Axis3D::Z,
                    self.port_ohms,
                );
                scene.label(port1, "port1");
                let port2 = scene.add_passive_port(
                    Aabb::cuboid([self.port2_x_m(), y0, l4], [self.port2_x_m(), y1, l3]),
                    Axis3D::Z,
                    self.port_ohms,
                );
                scene.label(port2, "port2");

                // Two-plane coaxial probes when a stitching cage is present with room for the loop.
                if let (Some(cage), Some(s)) = (self.stitching, self.current_loop_half_side_m()) {
                    let planes = self.coax_planes_z();
                    for (k, &z) in planes.iter().enumerate() {
                        for (j, &(axis, sign)) in VOLTAGE_PATHS.iter().enumerate() {
                            let (mut lo, mut hi) = ([vx, yc, z], [vx, yc, z]);
                            let i = axis as usize;
                            if sign > 0.0 {
                                hi[i] += cage.cage_radius_m;
                            } else {
                                lo[i] -= cage.cage_radius_m;
                            }
                            let id = scene.add_probe(Aabb::cuboid(lo, hi), Measure::Voltage(axis));
                            scene.label(id, format!("coax_v{}_{j}", k + 1));
                        }
                        let id = scene.add_probe(
                            Aabb::cuboid([vx - s, yc - s, z], [vx + s, yc + s, z]),
                            Measure::Current(Axis3D::Z),
                        );
                        scene.label(id, format!("coax_i{}", k + 1));
                    }
                }
            }
            ViaTopology::Differential { via_pitch_m, .. } => {
                // Each leg uses port_ohms / 2 so the differential port impedance is port_ohms.
                let leg_ohms = 0.5 * self.port_ohms;
                for (suffix, &ty) in ["_p", "_n"].iter().zip(&trace_ys) {
                    let (ty0, ty1) = (ty - 0.5 * w, ty + 0.5 * w);
                    let p1 = scene.add_port(
                        Aabb::cuboid([self.port1_x_m(), ty0, l2], [self.port1_x_m(), ty1, l1]),
                        Axis3D::Z,
                        leg_ohms,
                    );
                    scene.label(p1, format!("port1{suffix}"));
                    let p2 = scene.add_passive_port(
                        Aabb::cuboid([self.port2_x_m(), ty0, l4], [self.port2_x_m(), ty1, l3]),
                        Axis3D::Z,
                        leg_ohms,
                    );
                    scene.label(p2, format!("port2{suffix}"));
                }

                // Two-plane differential core probes: direct V_diff along Y between the two
                // barrels and individual current loops I+, I- around each barrel.
                if let Some(s) = self.current_loop_half_side_m() {
                    let half_p = 0.5 * via_pitch_m;
                    let planes = self.coax_planes_z();
                    for (k, &z) in planes.iter().enumerate() {
                        let vd = scene.add_probe(
                            Aabb::cuboid([vx, yc - half_p, z], [vx, yc + half_p, z]),
                            Measure::Voltage(Axis3D::Y),
                        );
                        scene.label(vd, format!("coax_vdiff_{}", k + 1));

                        let ip = scene.add_probe(
                            Aabb::cuboid(
                                [vx - s, yc + half_p - s, z],
                                [vx + s, yc + half_p + s, z],
                            ),
                            Measure::Current(Axis3D::Z),
                        );
                        scene.label(ip, format!("coax_ip_{}", k + 1));

                        let ineg = scene.add_probe(
                            Aabb::cuboid(
                                [vx - s, yc - half_p - s, z],
                                [vx + s, yc - half_p + s, z],
                            ),
                            Measure::Current(Axis3D::Z),
                        );
                        scene.label(ineg, format!("coax_in_{}", k + 1));
                    }
                }
            }
        }

        Ok(scene)
    }

    /// Configures a graded [`Mesher`] matched to this via's geometry and frequency band.
    pub fn mesher(&self) -> Result<Mesher, String> {
        self.validate()?;

        let r = self.resolution_m;
        let rz = self.z_step_m();
        let max_er = f64::from(self.stackup.max_epsilon_r());
        let n = max_er.sqrt();
        let at_resolution = C0_SI / (self.f_max_hz * n * r);
        let [l4, l3, l2, l1] = self.layers_z();
        let (vx, yc) = self.via_centre();
        let reach = self.prepreg_thickness_m();
        let w = self.resolved_trace_width_m()?;
        let half_w = 0.5 * w;
        let half_p = 0.5 * self.via_pitch_m().unwrap_or(0.0);
        let dogbone_dx = self.dogbone_dx_m()?;
        let cage_r = self
            .stitching
            .map_or(self.antipad_radius_m.max(0.5 * self.pad_diameter_m), |c| {
                c.cage_radius_m + c.rod_radius_m
            })
            + 0.2e-3;
        let cage_x = cage_r.max(dogbone_dx + half_w + 0.2e-3);
        let cage_y = half_p + cage_r;
        let trace_half_span_y = match self.topology {
            ViaTopology::SingleEnded => half_w,
            ViaTopology::Differential { trace_gap_m, .. } => w + 0.5 * trace_gap_m,
        };
        let span = |axis: Axis3D, lo: f64, hi: f64| {
            let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
            a[axis as usize] = lo;
            b[axis as usize] = hi;
            Aabb::cuboid(a, b)
        };

        let mut mesher = Mesher::new(self.f_max_hz)
            .cells_per_wavelength(LINE_CELLS_PER_WAVELENGTH.min(at_resolution))
            .max_step(span(Axis3D::Z, l4 - reach, l3 + reach), Axis3D::Z, rz)
            .max_step(span(Axis3D::Z, l2 - reach, l1 + reach), Axis3D::Z, rz)
            .max_step(
                span(
                    Axis3D::Y,
                    yc - trace_half_span_y - reach,
                    yc + trace_half_span_y + reach,
                ),
                Axis3D::Y,
                r,
            );
        // Split at the via's centre so a grid line runs through it on both axes.
        mesher = mesher
            .max_step(span(Axis3D::X, vx - cage_x, vx), Axis3D::X, r)
            .max_step(span(Axis3D::X, vx, vx + cage_x), Axis3D::X, r)
            .max_step(span(Axis3D::Y, yc - cage_y, yc), Axis3D::Y, r)
            .max_step(span(Axis3D::Y, yc, yc + cage_y), Axis3D::Y, r);
        for x in [self.port1_x_m(), self.port2_x_m()] {
            mesher = mesher.max_step(span(Axis3D::X, x - reach, x + reach), Axis3D::X, r);
        }
        mesher.snap_tolerance = 0.4 * r;
        let pml_er_eff = 0.5 * (self.prepreg_er() + 1.0);
        Ok(mesher
            .pml(10)
            .thirds_rule(true)
            .pml_through_axis(Axis3D::X, true, true)
            .pml_through_axis(Axis3D::Y, true, true)
            .pml_axis(Axis3D::Z, 8)
            .padding_axis(Axis3D::Z, self.air_padding_m, self.air_padding_m)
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
