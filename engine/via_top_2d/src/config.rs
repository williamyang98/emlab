//! [`ViaTop2dConfig`]: Cartesian 2D top cross-section descriptor for single-ended and differential
//! PCB vias (stitching via cage in core dielectric, ground plane antipad slice, or unstitched
//! differential pair), owning validation, analytical 2D reference models, [`ContinuousScene2d`]
//! construction, and [`Mesher2d`] setup.

use std::f64::consts::PI;

use electrostatic_2d::{
    Aabb2d, Axis2d, ContinuousScene2d, DiscreteScene2d, Material2d, MeshReport2d, Mesher2d,
    Shape2d,
};
use rf_math::{DiffCoaxAnalytics, ETA_0_SI, coax_cage_impedance_2d, diff_coax_cage_impedance_2d};

const FR4_EPSILON_R: f32 = 4.4;

/// Single-ended or edge-coupled differential via pair laid out horizontally along the X axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViaTopTopology {
    /// Single signal via barrel centred at `(0, 0)`.
    SingleEnded,
    /// Symmetric `+` / `−` differential via pair centred at `(-via_pitch_m/2, 0)` and
    /// `(+via_pitch_m/2, 0)` along X.
    Differential { via_pitch_m: f64 },
}

/// Ground stitching via cage surrounding the signal barrel(s) in the core dielectric slice.
///
/// - In [`ViaTopTopology::SingleEnded`], `count` rods are evenly spaced on a circle of radius
///   `cage_radius_m` around `(0, 0)`.
/// - In [`ViaTopTopology::Differential`], `count` rods are placed **per outer cylindrical arc**
///   (so `2 * count` rods total) around the left (`-X`) and right (`+X`) barrels at radius
///   `cage_radius_m`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StitchingCage2d {
    /// Number of stitching rods in the ring (single-ended) or **per arc** (differential), `>= 1`.
    pub count: usize,
    /// Distance from each signal barrel centre to its stitching rod centres (metres).
    pub cage_radius_m: f64,
    /// Outer diameter of each stitching via barrel (metres).
    pub rod_diameter_m: f64,
    /// Angular offset of the first stitching rod from `+X` (radians, single-ended only).
    pub angle_offset_rad: f64,
}

impl Default for StitchingCage2d {
    fn default() -> Self {
        Self {
            count: 8,
            cage_radius_m: 1.15e-3,
            rod_diameter_m: 0.30e-3,
            angle_offset_rad: 0.0,
        }
    }
}

/// Ground return geometry for the 2D top cross-section slice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GroundReturn2d {
    /// Dielectric core slice between ground planes: ring or two-arc cage of ground stitching vias.
    StitchingCage(StitchingCage2d),
    /// Ground-plane slice: solid reference plane with circular (or figure-8) antipad cutout of
    /// diameter `antipad_diameter_m` around each signal barrel.
    AntipadPlane { antipad_diameter_m: f64 },
    /// Unstitched differential pair in dielectric (only valid in [`ViaTopTopology::Differential`];
    /// a far outer reference boundary provides the zero-potential reference net).
    None,
}

/// Analytical 2D quasi-static reference impedance when a closed-form or BEM model applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViaTopAnalytics2d {
    /// Single-ended coaxial or stitching-cage reference.
    SingleEnded { z0_ohms: f64, eps_eff: f64 },
    /// Differential pair 2D quasi-static modal reference (`Z_diff`, `Z_comm`, `Z_odd`, `Z_even`, `k`).
    Differential(DiffCoaxAnalytics),
}

impl ViaTopAnalytics2d {
    pub fn nominal_z_ohms(&self) -> f64 {
        match *self {
            Self::SingleEnded { z0_ohms, .. } => z0_ohms,
            Self::Differential(d) => d.z_diff_ohms,
        }
    }
}

/// Complete Cartesian 2D top cross-section configuration for a PCB via or differential via pair.
#[derive(Clone, Debug, PartialEq)]
pub struct ViaTop2dConfig {
    pub label: String,
    pub topology: ViaTopTopology,
    /// Outer diameter of each signal via barrel `DB` (metres).
    pub barrel_diameter_m: f64,
    /// Ground return cross-section mode (stitching cage, antipad plane, or unstitched diff).
    pub ground_return: GroundReturn2d,
    /// Relative permittivity of the surrounding core dielectric `ER`.
    pub dielectric_er: f32,
    /// Material name for the dielectric preset selector.
    pub dielectric_material: String,
    /// Outer domain margin beyond the outermost conductor feature (metres).
    pub outer_margin_m: f64,
    /// Fine cell size around signal barrels, stitching rods, and antipad rims (metres).
    pub resolution_m: f64,
    /// Maximum cell width in stretched outer regions (metres).
    pub max_cell_m: f64,
    /// Adjacent cell geometric grading ratio (`>= 1.0`).
    pub max_ratio: f64,
}

impl Default for ViaTop2dConfig {
    fn default() -> Self {
        Self::diff_coax_cage_100ohm_fr4()
    }
}

impl ViaTop2dConfig {
    /// Single-ended ~50 Ω FR-4 coaxial via with 8 ground stitching vias (matches `via_3d` default).
    pub fn single_ended_cage_50ohm_fr4() -> Self {
        Self {
            label: "Single-Ended Coax Cage (~50 Ω)".to_owned(),
            topology: ViaTopTopology::SingleEnded,
            barrel_diameter_m: 0.40e-3,
            ground_return: GroundReturn2d::StitchingCage(StitchingCage2d {
                count: 8,
                cage_radius_m: 1.15e-3,
                rod_diameter_m: 0.30e-3,
                angle_offset_rad: 0.0,
            }),
            dielectric_er: FR4_EPSILON_R,
            dielectric_material: "FR-4".to_owned(),
            outer_margin_m: 1.2e-3,
            resolution_m: 0.025e-3,
            max_cell_m: 0.25e-3,
            max_ratio: 1.25,
        }
    }

    /// Differential ~100 Ω FR-4 via pair with two outer cylindrical arcs of 4 stitching vias each
    /// (oriented horizontally along X).
    pub fn diff_coax_cage_100ohm_fr4() -> Self {
        Self {
            label: "Differential Two-Arc Cage (~100 Ω)".to_owned(),
            topology: ViaTopTopology::Differential {
                via_pitch_m: 1.00e-3,
            },
            barrel_diameter_m: 0.30e-3,
            ground_return: GroundReturn2d::StitchingCage(StitchingCage2d {
                count: 4,
                cage_radius_m: 1.20e-3,
                rod_diameter_m: 0.30e-3,
                angle_offset_rad: 0.0,
            }),
            dielectric_er: FR4_EPSILON_R,
            dielectric_material: "FR-4".to_owned(),
            outer_margin_m: 1.5e-3,
            resolution_m: 0.025e-3,
            max_cell_m: 0.25e-3,
            max_ratio: 1.25,
        }
    }

    /// Unstitched differential FR-4 via pair in core dielectric.
    pub fn diff_unstitched_100ohm_fr4() -> Self {
        Self {
            label: "Differential Unstitched Pair (~100 Ω)".to_owned(),
            topology: ViaTopTopology::Differential {
                via_pitch_m: 1.20e-3,
            },
            barrel_diameter_m: 0.30e-3,
            ground_return: GroundReturn2d::None,
            dielectric_er: FR4_EPSILON_R,
            dielectric_material: "FR-4".to_owned(),
            // The pair's field reaches far: a closer ground lowers Z_diff (by 1.8% at 3.5 mm)
            outer_margin_m: 10.0e-3,
            resolution_m: 0.025e-3,
            max_cell_m: 0.35e-3,
            max_ratio: 1.25,
        }
    }

    /// Single-ended via through a circular ground-plane antipad cutout (exact coax reference).
    pub fn single_ended_antipad_50ohm_fr4() -> Self {
        Self {
            label: "Single-Ended Ground Plane Antipad (~50 Ω)".to_owned(),
            topology: ViaTopTopology::SingleEnded,
            barrel_diameter_m: 0.30e-3,
            ground_return: GroundReturn2d::AntipadPlane {
                antipad_diameter_m: 1.72e-3,
            },
            dielectric_er: FR4_EPSILON_R,
            dielectric_material: "FR-4".to_owned(),
            outer_margin_m: 0.6e-3,
            resolution_m: 0.020e-3,
            max_cell_m: 0.20e-3,
            max_ratio: 1.25,
        }
    }

    /// Differential via pair through a figure-8 / shared ground-plane antipad cutout.
    pub fn diff_antipad_100ohm_fr4() -> Self {
        Self {
            label: "Differential Ground Plane Antipad (~100 Ω)".to_owned(),
            topology: ViaTopTopology::Differential {
                via_pitch_m: 1.00e-3,
            },
            barrel_diameter_m: 0.30e-3,
            ground_return: GroundReturn2d::AntipadPlane {
                antipad_diameter_m: 1.40e-3,
            },
            dielectric_er: FR4_EPSILON_R,
            dielectric_material: "FR-4".to_owned(),
            outer_margin_m: 0.8e-3,
            resolution_m: 0.025e-3,
            max_cell_m: 0.25e-3,
            max_ratio: 1.25,
        }
    }

    pub fn presets() -> Vec<Self> {
        vec![
            Self::diff_coax_cage_100ohm_fr4(),
            Self::single_ended_cage_50ohm_fr4(),
            Self::diff_antipad_100ohm_fr4(),
            Self::single_ended_antipad_50ohm_fr4(),
            Self::diff_unstitched_100ohm_fr4(),
        ]
    }

    #[inline]
    pub fn is_differential(&self) -> bool {
        matches!(self.topology, ViaTopTopology::Differential { .. })
    }

    #[inline]
    pub fn via_pitch_m(&self) -> Option<f64> {
        match self.topology {
            ViaTopTopology::SingleEnded => None,
            ViaTopTopology::Differential { via_pitch_m } => Some(via_pitch_m),
        }
    }

    /// Signal barrel centres in `(x, y)` metres (differential laid out horizontally along X).
    pub fn barrel_centres(&self) -> Vec<(f64, f64)> {
        match self.topology {
            ViaTopTopology::SingleEnded => vec![(0.0, 0.0)],
            ViaTopTopology::Differential { via_pitch_m } => {
                let half = 0.5 * via_pitch_m;
                vec![(-half, 0.0), (half, 0.0)]
            }
        }
    }

    /// Stitching rod centres in `(x, y)` metres when [`GroundReturn2d::StitchingCage`] is active.
    pub fn stitching_rod_positions(&self) -> Vec<(f64, f64)> {
        let GroundReturn2d::StitchingCage(cage) = self.ground_return else {
            return Vec::new();
        };
        if cage.count == 0 {
            return Vec::new();
        }
        let rc = cage.cage_radius_m;
        let n = cage.count;
        match self.topology {
            ViaTopTopology::SingleEnded => (0..n)
                .map(|k| {
                    let phi = cage.angle_offset_rad + 2.0 * PI * k as f64 / n as f64;
                    (rc * phi.cos(), rc * phi.sin())
                })
                .collect(),
            ViaTopTopology::Differential { via_pitch_m } => {
                // Horizontal layout: left barrel at (-half_p, 0), right barrel at (+half_p, 0).
                // Left outer arc faces -X; right outer arc faces +X.
                let half_p = 0.5 * via_pitch_m;
                let mut rods = Vec::with_capacity(2 * n);
                if rc > half_p {
                    let alpha = (half_p / rc).clamp(-1.0, 1.0).asin();
                    let span = PI + 2.0 * alpha;
                    // Right barrel (+half_p, 0): outer arc spans [-pi/2 - alpha, +pi/2 + alpha]
                    let r_start = -0.5 * PI - alpha;
                    for k in 0..n {
                        let frac = (k as f64 + 0.5) / n as f64;
                        let phi = r_start + frac * span;
                        rods.push((half_p + rc * phi.cos(), rc * phi.sin()));
                    }
                    // Left barrel (-half_p, 0): outer arc spans [pi/2 - alpha, 3*pi/2 + alpha]
                    let l_start = 0.5 * PI - alpha;
                    for k in 0..n {
                        let frac = (k as f64 + 0.5) / n as f64;
                        let phi = l_start + frac * span;
                        rods.push((-half_p + rc * phi.cos(), rc * phi.sin()));
                    }
                } else {
                    for k in 0..n {
                        let phi = cage.angle_offset_rad + 2.0 * PI * (k as f64 + 0.5) / n as f64;
                        rods.push((half_p + rc * phi.cos(), rc * phi.sin()));
                    }
                    for k in 0..n {
                        let phi = cage.angle_offset_rad + 2.0 * PI * (k as f64 + 0.5) / n as f64;
                        rods.push((-half_p + rc * phi.cos(), rc * phi.sin()));
                    }
                }
                rods
            }
        }
    }

    /// Feature bounding half-extents `(half_x, half_y)` covering barrels and ground return features.
    pub fn feature_half_extents(&self) -> (f64, f64) {
        let half_p = 0.5 * self.via_pitch_m().unwrap_or(0.0);
        let rb = 0.5 * self.barrel_diameter_m;
        let reach = match self.ground_return {
            GroundReturn2d::StitchingCage(c) => c.cage_radius_m + 0.5 * c.rod_diameter_m,
            GroundReturn2d::AntipadPlane { antipad_diameter_m } => 0.5 * antipad_diameter_m,
            GroundReturn2d::None => rb,
        };
        (half_p + reach.max(rb), reach.max(rb))
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.barrel_diameter_m.is_finite() || self.barrel_diameter_m <= 0.0 {
            return Err("barrel_diameter_m must be > 0".to_owned());
        }
        if !self.dielectric_er.is_finite() || self.dielectric_er < 1.0 {
            return Err(format!(
                "dielectric_er must be >= 1.0 (got {})",
                self.dielectric_er
            ));
        }
        if !self.outer_margin_m.is_finite() || self.outer_margin_m <= 0.0 {
            return Err("outer_margin_m must be > 0".to_owned());
        }
        if !self.resolution_m.is_finite() || self.resolution_m <= 0.0 {
            return Err("resolution_m must be > 0".to_owned());
        }
        if !self.max_cell_m.is_finite() || self.max_cell_m < self.resolution_m {
            return Err("max_cell_m must be >= resolution_m".to_owned());
        }
        if !self.max_ratio.is_finite() || self.max_ratio < 1.0 {
            return Err("max_ratio must be >= 1.0".to_owned());
        }

        let rb = 0.5 * self.barrel_diameter_m;
        if let ViaTopTopology::Differential { via_pitch_m } = self.topology
            && (!via_pitch_m.is_finite() || via_pitch_m <= self.barrel_diameter_m)
        {
            return Err(format!(
                "via_pitch_m ({via_pitch_m}) must exceed barrel_diameter_m ({})",
                self.barrel_diameter_m
            ));
        }

        match self.ground_return {
            GroundReturn2d::None => {
                if !self.is_differential() {
                    return Err(
                        "single-ended via requires a ground return (stitching cage or antipad plane)"
                            .to_owned(),
                    );
                }
            }
            GroundReturn2d::AntipadPlane { antipad_diameter_m } => {
                if !antipad_diameter_m.is_finite() || antipad_diameter_m <= self.barrel_diameter_m {
                    return Err(format!(
                        "antipad_diameter_m ({antipad_diameter_m}) must exceed barrel_diameter_m ({})",
                        self.barrel_diameter_m
                    ));
                }
            }
            GroundReturn2d::StitchingCage(cage) => {
                if cage.count == 0 {
                    return Err("stitching cage count must be >= 1".to_owned());
                }
                if !cage.cage_radius_m.is_finite() || cage.cage_radius_m <= 0.0 {
                    return Err("cage_radius_m must be > 0".to_owned());
                }
                if !cage.rod_diameter_m.is_finite() || cage.rod_diameter_m <= 0.0 {
                    return Err("rod_diameter_m must be > 0".to_owned());
                }
                let rr = 0.5 * cage.rod_diameter_m;
                let barrels = self.barrel_centres();
                let rods = self.stitching_rod_positions();
                for &(rx, ry) in &rods {
                    for &(bx, by) in &barrels {
                        if (rx - bx).hypot(ry - by) <= rb + rr {
                            return Err("stitching rod overlaps signal barrel".to_owned());
                        }
                    }
                }
                for i in 0..rods.len() {
                    for j in (i + 1)..rods.len() {
                        if (rods[i].0 - rods[j].0).hypot(rods[i].1 - rods[j].1) <= 2.0 * rr {
                            return Err("neighbouring stitching rods overlap".to_owned());
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Analytical 2D quasi-static reference impedance when a closed-form or BEM model applies.
    pub fn analytics(&self) -> Option<Result<ViaTopAnalytics2d, String>> {
        let rb = 0.5 * self.barrel_diameter_m;
        let er = f64::from(self.dielectric_er);
        match (self.topology, self.ground_return) {
            (ViaTopTopology::SingleEnded, GroundReturn2d::StitchingCage(cage)) => Some(
                coax_cage_impedance_2d(
                    rb,
                    cage.cage_radius_m,
                    0.5 * cage.rod_diameter_m,
                    cage.count,
                    er,
                    64,
                )
                .map(|z0_ohms| ViaTopAnalytics2d::SingleEnded {
                    z0_ohms,
                    eps_eff: er,
                }),
            ),
            (ViaTopTopology::SingleEnded, GroundReturn2d::AntipadPlane { antipad_diameter_m }) => {
                if antipad_diameter_m <= self.barrel_diameter_m {
                    return Some(Err("antipad_diameter_m must exceed barrel_diameter_m".to_owned()));
                }
                // Exact coaxial cylinder TEM impedance: Z0 = (eta0 / 2*pi*sqrt(er)) * ln(DA / DB)
                let z0_ohms = ETA_0_SI / (2.0 * PI * er.sqrt())
                    * (antipad_diameter_m / self.barrel_diameter_m).ln();
                Some(Ok(ViaTopAnalytics2d::SingleEnded {
                    z0_ohms,
                    eps_eff: er,
                }))
            }
            (ViaTopTopology::Differential { via_pitch_m }, GroundReturn2d::StitchingCage(cage)) => {
                // `diff_coax_cage_impedance_2d` places barrels along Y at (0, ±pitch/2), so rotate
                // our horizontal X-aligned rods by 90°: (x, y) -> (-y, x).
                let rods_rot: Vec<(f64, f64)> = self
                    .stitching_rod_positions()
                    .into_iter()
                    .map(|(x, y)| (-y, x))
                    .collect();
                Some(
                    diff_coax_cage_impedance_2d(
                        rb,
                        via_pitch_m,
                        &rods_rot,
                        0.5 * cage.rod_diameter_m,
                        er,
                        32,
                    )
                    .map(ViaTopAnalytics2d::Differential),
                )
            }
            (ViaTopTopology::Differential { via_pitch_m }, GroundReturn2d::None) => Some(
                diff_coax_cage_impedance_2d(rb, via_pitch_m, &[], 0.0, er, 32)
                    .map(ViaTopAnalytics2d::Differential),
            ),
            (ViaTopTopology::Differential { .. }, GroundReturn2d::AntipadPlane { .. }) => None,
            (ViaTopTopology::SingleEnded, GroundReturn2d::None) => None,
        }
    }

    /// Builds the Cartesian 2D [`ContinuousScene2d`] in metres.
    pub fn build(&self) -> Result<ContinuousScene2d, String> {
        self.validate()?;
        let (feat_hx, feat_hy) = self.feature_half_extents();
        let dom_hx = feat_hx + self.outer_margin_m;
        let dom_hy = feat_hy + self.outer_margin_m;
        let rb = 0.5 * self.barrel_diameter_m;

        let mut scene = ContinuousScene2d::cartesian();
        let gnd = scene.add_net("gnd");
        let sig_nets = match self.topology {
            ViaTopTopology::SingleEnded => vec![scene.add_net("sig")],
            ViaTopTopology::Differential { .. } => {
                vec![scene.add_net("sig_p"), scene.add_net("sig_n")]
            }
        };

        // 1. Uniform core dielectric across the full cross-section domain
        let diel_mat = Material2d::dielectric(
            &self.dielectric_material,
            f64::from(self.dielectric_er),
            [0.16, 0.48, 0.24, 0.50],
        );
        let diel_id = scene.add_dielectric(
            diel_mat,
            Shape2d::rect([-dom_hx, -dom_hy], [dom_hx, dom_hy]),
        );
        scene.label(diel_id, "core_dielectric");

        // 2. Ground return conductors
        let barrels = self.barrel_centres();
        match self.ground_return {
            GroundReturn2d::StitchingCage(cage) => {
                let rr = 0.5 * cage.rod_diameter_m;
                for (k, (rx, ry)) in self.stitching_rod_positions().into_iter().enumerate() {
                    let id = scene.add_conductor(gnd, Shape2d::circle([rx, ry], rr));
                    scene.label(id, format!("stitching_via_{k}"));
                }
            }
            GroundReturn2d::AntipadPlane { antipad_diameter_m } => {
                let ra = 0.5 * antipad_diameter_m;
                let plane_id = scene.add_conductor(
                    gnd,
                    Shape2d::rect([-dom_hx, -dom_hy], [dom_hx, dom_hy]),
                );
                scene.label(plane_id, "ground_plane");
                for (i, &(bx, by)) in barrels.iter().enumerate() {
                    let cut_id = scene.remove_conductor(gnd, Shape2d::circle([bx, by], ra));
                    scene.label(cut_id, format!("antipad_{i}"));
                }
            }
            GroundReturn2d::None => {
                // Far outer reference perimeter so `solve_tem` has a well-posed `gnd` net
                let edges = [
                    ([-dom_hx, -dom_hy], [dom_hx, -dom_hy], "far_gnd_bot"),
                    ([-dom_hx, dom_hy], [dom_hx, dom_hy], "far_gnd_top"),
                    ([-dom_hx, -dom_hy], [-dom_hx, dom_hy], "far_gnd_left"),
                    ([dom_hx, -dom_hy], [dom_hx, dom_hy], "far_gnd_right"),
                ];
                for (a, b, name) in edges {
                    let id = scene.add_conductor(gnd, Shape2d::segment(a, b));
                    scene.label(id, name);
                }
            }
        }

        // 3. Signal via barrel(s)
        for (i, (&(bx, by), &net)) in barrels.iter().zip(&sig_nets).enumerate() {
            let id = scene.add_conductor(net, Shape2d::circle([bx, by], rb));
            let label = match self.topology {
                ViaTopTopology::SingleEnded => "signal_via".to_owned(),
                ViaTopTopology::Differential { .. } => {
                    if i == 0 {
                        "signal_via_p".to_owned()
                    } else {
                        "signal_via_n".to_owned()
                    }
                }
            };
            scene.label(id, label);
        }

        Ok(scene)
    }

    /// Builds the graded [`Mesher2d`] with fine cells across the barrels and ground return region.
    pub fn mesher(&self) -> Result<Mesher2d, String> {
        self.validate()?;
        let (feat_hx, feat_hy) = self.feature_half_extents();
        let pad = (0.25 * feat_hx.max(feat_hy)).max(4.0 * self.resolution_m);
        let fine_box = Aabb2d::new([-(feat_hx + pad), -(feat_hy + pad)], [feat_hx + pad, feat_hy + pad]);

        let mesher = Mesher2d::new()
            .max_cell(self.max_cell_m)
            .max_ratio(self.max_ratio)
            .padding_axis(Axis2d::X, 0.0, 0.0)
            .padding_axis(Axis2d::Y, 0.0, 0.0)
            .refine(fine_box, self.resolution_m);

        Ok(mesher)
    }

    pub fn mesh(&self) -> Result<(ContinuousScene2d, DiscreteScene2d, MeshReport2d), String> {
        let scene = self.build()?;
        let mesher = self.mesher()?;
        let (discrete, report) = mesher.mesh(&scene).map_err(|e| e.to_string())?;
        Ok((scene, discrete, report))
    }
}
