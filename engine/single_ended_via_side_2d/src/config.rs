//! [`SingleEndedVia2dConfig`]: axisymmetric $(r, z)$ descriptor for a free-standing single-ended
//! PCB via backed by [`pcb_stackup::PcbStackup`] (barrel, hollow fill `ERB`, per-copper-layer
//! pads `DPn` and plane antipads `DAn`, surface soldermasks, and dielectric stackup).

use electrostatic_2d::{
    Aabb2d, Axis2d, ContinuousScene2d, DiscreteScene2d, Material2d, MeshReport2d, Mesher2d,
    Shape2d,
};
use pcb_stackup::{CopperRole, DielectricKind, PcbStackup, StackupLayer, StackupLayerKind};

/// Copper conductivity used for barrel DC resistance ($\mathrm{S/m}$, annealed copper at 20 °C).
pub const COPPER_SIGMA_S_M: f64 = 5.96e7;

/// Model used to compute the via barrel inductance $L$ alongside the 2D cylindrical electrostatic $C$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InductanceModel {
    /// Howard Johnson / Bogatin through-signal via inductance:
    /// $L = \frac{\mu_0 h}{2\pi}\left[\ln\left(\frac{4h}{d}\right) + 1\right]$.
    #[default]
    HowardJohnson,
    /// Grover (1946) / Rosa finite hollow-tube partial self-inductance.
    Grover,
    /// Goldfarb & Pucel (1991) empirical shunt-to-ground via inductance.
    GoldfarbPucel,
    /// Sapongin & Prokopenko tubular inductance with virtual return cylinder $R = 10\max(h, r_2)$
    /// (matches legacy Impedance Lab).
    SaponginProkopenko,
    /// Quasi-TEM inductance derived purely from the vacuum cylindrical capacitance $L = h^2 / (c_0^2 C_0)$.
    QuasiTemVacuum,
}

impl InductanceModel {
    pub const ALL: [Self; 5] = [
        Self::HowardJohnson,
        Self::Grover,
        Self::GoldfarbPucel,
        Self::SaponginProkopenko,
        Self::QuasiTemVacuum,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::HowardJohnson => "Howard Johnson / Bogatin",
            Self::Grover => "Grover (Finite Tube)",
            Self::GoldfarbPucel => "Goldfarb–Pucel (Shunt Via)",
            Self::SaponginProkopenko => "Sapongin–Prokopenko (R=10h)",
            Self::QuasiTemVacuum => "Quasi-TEM (from C0)",
        }
    }
}

/// Via pad and antipad geometry attached to one copper layer in [`PcbStackup`].
///
/// - On [`CopperRole::Signal`] layers: `pad_diameter_m` is `Some(dp)` (functional via pad) and
///   `antipad_diameter_m` is unused.
/// - On [`CopperRole::Plane`] (Ground) layers: `antipad_diameter_m` defines the circular cutout
///   around the barrel, and `pad_diameter_m` is an optional non-functional inner pad (`Some(dp)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViaCopperSpec {
    pub pad_diameter_m: Option<f64>,
    pub antipad_diameter_m: f64,
}

impl ViaCopperSpec {
    pub fn signal_pad(pad_diameter_m: f64, default_antipad_m: f64) -> Self {
        Self {
            pad_diameter_m: Some(pad_diameter_m),
            antipad_diameter_m: default_antipad_m.max(pad_diameter_m + 0.10e-3),
        }
    }

    pub fn ground_plane(antipad_diameter_m: f64, non_functional_pad_m: Option<f64>) -> Self {
        Self {
            pad_diameter_m: non_functional_pad_m,
            antipad_diameter_m,
        }
    }
}

fn dielectric_material(label: &str, epsilon_r: f32, kind: DielectricKind, stripe_idx: usize) -> Material2d {
    let color = match kind {
        DielectricKind::Dielectric if stripe_idx.is_multiple_of(2) => [0.16, 0.45, 0.24, 0.55],
        DielectricKind::Dielectric => [0.22, 0.54, 0.30, 0.50],
        DielectricKind::SolderMask => [0.08, 0.48, 0.20, 0.50],
    };
    Material2d::dielectric(label, f64::from(epsilon_r), color)
}

/// Complete axisymmetric single-ended via side cross-section configuration backed by [`PcbStackup`].
#[derive(Clone, Debug, PartialEq)]
pub struct SingleEndedVia2dConfig {
    pub label: String,
    /// Ordered top-to-bottom PCB stackup (`Copper: Signal/Ground`, `Dielectric`, surface `SolderMask`).
    pub stackup: PcbStackup,
    /// Per-copper-layer via pad/antipad dimensions, indexed `0..n_copper` in top-to-bottom copper order.
    pub copper_specs: Vec<ViaCopperSpec>,
    /// Outer barrel / finished drill diameter `DB` (metres).
    pub barrel_diameter_m: f64,
    /// Barrel copper plating thickness `TB` (metres; clamped to `DB / 2` for solid filled vias).
    pub barrel_thickness_m: f64,
    /// Dielectric constant of the material filling the hollow barrel `ERB` (e.g. `1.0` air, `3.1` epoxy).
    pub barrel_fill_er: f64,
    /// Radial extent of the modelled ground planes / substrate (metres).
    pub board_radius_m: f64,
    /// Open-air padding above top of board and below bottom of board (metres).
    pub air_vertical_m: f64,
    /// Open-air radial padding outside `board_radius_m` (metres).
    pub air_radial_m: f64,
    /// Fine cell size around barrel, pads, and antipads (metres).
    pub resolution_m: f64,
    /// Maximum cell width in stretched outer air regions (metres).
    pub max_cell_m: f64,
    /// Adjacent cell geometric grading ratio (`>= 1.0`).
    pub max_ratio: f64,
    /// Inductance model used to compute `L`, `Z0`, `t_d`, and `f_res`.
    pub inductance_model: InductanceModel,
}

impl Default for SingleEndedVia2dConfig {
    fn default() -> Self {
        Self::standard_3layer_fr4()
    }
}

impl SingleEndedVia2dConfig {
    /// 3-copper-layer FR-4 via matching the Impedance Lab reference layout
    /// (`H0=H3=15 µm`, `H1=H2=150 µm`, `T0=T1=T2=1 oz`, `DB=0.15 mm`, `TB=0.5 oz`, `DP=0.25 mm`, `DA1=0.35 mm`).
    pub fn standard_3layer_fr4() -> Self {
        let one_oz = 0.035e-3;
        let half_oz = 0.0175e-3;
        let stackup = PcbStackup {
            layers: vec![
                StackupLayer::dielectric("Solder Mask", "Solder Mask", 0.015e-3, 3.3, DielectricKind::SolderMask),
                StackupLayer::signal("Signal", one_oz),
                StackupLayer::dielectric("Dielectric", "FR-4", 0.15e-3, 4.1, DielectricKind::Dielectric),
                StackupLayer::plane("GND Plane", one_oz),
                StackupLayer::dielectric("Dielectric", "FR-4", 0.15e-3, 4.1, DielectricKind::Dielectric),
                StackupLayer::signal("Signal", one_oz),
                StackupLayer::dielectric("Solder Mask", "Solder Mask", 0.015e-3, 3.3, DielectricKind::SolderMask),
            ],
        };
        Self {
            label: "3-Layer FR-4 Via (0.15 mm drill)".to_owned(),
            stackup,
            copper_specs: vec![
                ViaCopperSpec::signal_pad(0.25e-3, 0.35e-3),
                ViaCopperSpec::ground_plane(0.35e-3, Some(0.25e-3)),
                ViaCopperSpec::signal_pad(0.25e-3, 0.35e-3),
            ],
            barrel_diameter_m: 0.15e-3,
            barrel_thickness_m: half_oz,
            barrel_fill_er: 3.1,
            board_radius_m: 1.0e-3,
            air_vertical_m: 0.6e-3,
            air_radial_m: 0.6e-3,
            resolution_m: 0.012e-3,
            max_cell_m: 0.12e-3,
            max_ratio: 1.25,
            inductance_model: InductanceModel::HowardJohnson,
        }
    }

    /// 4-layer PCB via (Top pad, L1 GND plane, L2 GND plane, Bottom pad).
    pub fn standard_4layer_fr4() -> Self {
        let one_oz = 0.035e-3;
        let half_oz = 0.0175e-3;
        let stackup = PcbStackup {
            layers: vec![
                StackupLayer::dielectric("Solder Mask", "Solder Mask", 0.020e-3, 3.5, DielectricKind::SolderMask),
                StackupLayer::signal("Signal", one_oz),
                StackupLayer::dielectric("Dielectric", "FR-4", 0.20e-3, 4.1, DielectricKind::Dielectric),
                StackupLayer::plane("GND Plane", one_oz),
                StackupLayer::dielectric("Dielectric", "FR-4", 0.80e-3, 4.4, DielectricKind::Dielectric),
                StackupLayer::plane("GND Plane", one_oz),
                StackupLayer::dielectric("Dielectric", "FR-4", 0.20e-3, 4.1, DielectricKind::Dielectric),
                StackupLayer::signal("Signal", one_oz),
                StackupLayer::dielectric("Solder Mask", "Solder Mask", 0.020e-3, 3.5, DielectricKind::SolderMask),
            ],
        };
        Self {
            label: "4-Layer FR-4 Via (0.20 mm drill)".to_owned(),
            stackup,
            copper_specs: vec![
                ViaCopperSpec::signal_pad(0.40e-3, 0.65e-3),
                ViaCopperSpec::ground_plane(0.65e-3, None),
                ViaCopperSpec::ground_plane(0.65e-3, None),
                ViaCopperSpec::signal_pad(0.40e-3, 0.65e-3),
            ],
            barrel_diameter_m: 0.20e-3,
            barrel_thickness_m: half_oz,
            barrel_fill_er: 1.0,
            board_radius_m: 1.5e-3,
            air_vertical_m: 0.8e-3,
            air_radial_m: 0.8e-3,
            resolution_m: 0.020e-3,
            max_cell_m: 0.20e-3,
            max_ratio: 1.25,
            inductance_model: InductanceModel::HowardJohnson,
        }
    }

    pub fn presets() -> Vec<Self> {
        vec![Self::standard_3layer_fr4(), Self::standard_4layer_fr4()]
    }

    /// Indices of all copper layers in `self.stackup.layers`, ordered top-to-bottom.
    pub fn copper_layer_indices(&self) -> Vec<usize> {
        self.stackup
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.is_copper().then_some(i))
            .collect()
    }

    /// Copper ordinal `0..n_copper` for stackup layer `layer_idx`, if that layer is copper.
    pub fn copper_ordinal(&self, layer_idx: usize) -> Option<usize> {
        if !self.stackup.layers.get(layer_idx)?.is_copper() {
            return None;
        }
        Some(
            self.stackup.layers[..layer_idx]
                .iter()
                .filter(|l| l.is_copper())
                .count(),
        )
    }

    /// Returns the [`ViaCopperSpec`] for stackup layer `layer_idx`, if it is a copper layer.
    pub fn copper_spec(&self, layer_idx: usize) -> Option<&ViaCopperSpec> {
        let ord = self.copper_ordinal(layer_idx)?;
        self.copper_specs.get(ord)
    }

    /// Mutable reference to the [`ViaCopperSpec`] for stackup layer `layer_idx`.
    pub fn copper_spec_mut(&mut self, layer_idx: usize) -> Option<&mut ViaCopperSpec> {
        let ord = self.copper_ordinal(layer_idx)?;
        self.copper_specs.get_mut(ord)
    }

    /// Synchronizes `copper_specs` length and invariants after structural edits to `stackup`.
    pub fn sync_copper_specs(&mut self) {
        let cu_indices = self.copper_layer_indices();
        let default_pad = (self.barrel_diameter_m + 0.10e-3).max(0.25e-3);
        let default_anti = (default_pad + 0.10e-3).max(0.35e-3);

        while self.copper_specs.len() < cu_indices.len() {
            self.copper_specs
                .push(ViaCopperSpec::signal_pad(default_pad, default_anti));
        }
        self.copper_specs.truncate(cu_indices.len());

        for (ord, &layer_idx) in cu_indices.iter().enumerate() {
            let is_signal = self.stackup.layers[layer_idx].is_signal();
            let spec = &mut self.copper_specs[ord];
            if is_signal {
                let dp = spec
                    .pad_diameter_m
                    .unwrap_or(default_pad)
                    .max(self.barrel_diameter_m);
                spec.pad_diameter_m = Some(dp);
                spec.antipad_diameter_m = spec.antipad_diameter_m.max(dp + 0.10e-3);
            } else {
                let min_inner = spec.pad_diameter_m.unwrap_or(self.barrel_diameter_m);
                if !spec.antipad_diameter_m.is_finite() || spec.antipad_diameter_m <= min_inner {
                    spec.antipad_diameter_m = (min_inner + 0.10e-3).min(self.board_radius_m * 1.8);
                }
            }
        }
    }

    /// Shifted `z` spans for every layer in `stackup.layers`, with the bottom of the lowest copper
    /// layer sitting at `z = 0.0`.
    pub fn layer_z_spans(&self) -> Option<Vec<(f64, f64)>> {
        let cu = self.copper_layer_indices();
        let last_cu = *cu.last()?;
        let raw = self.stackup.z_spans_from_bottom();
        let z_ref = raw[last_cu].0;
        Some(raw.into_iter().map(|(a, b)| (a - z_ref, b - z_ref)).collect())
    }

    /// Total physical height of the copper via barrel (from bottom of lowest copper layer to top
    /// of highest copper layer), in metres.
    pub fn barrel_height_m(&self) -> f64 {
        let cu = self.copper_layer_indices();
        let (Some(&first_cu), Some(&last_cu)) = (cu.first(), cu.last()) else {
            return 0.0;
        };
        let raw = self.stackup.z_spans_from_bottom();
        (raw[first_cu].1 - raw[last_cu].0).max(0.0)
    }

    /// Inner hollow barrel diameter `max(0, DB - 2*TB)` in metres.
    pub fn inner_barrel_diameter_m(&self) -> f64 {
        (self.barrel_diameter_m - 2.0 * self.barrel_thickness_m).max(0.0)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.stackup.validate()?;
        let cu_indices = self.copper_layer_indices();
        if cu_indices.len() < 2 {
            return Err("via stackup requires at least 2 copper layers".to_owned());
        }
        if self.copper_specs.len() != cu_indices.len() {
            return Err(format!(
                "copper_specs length ({}) does not match copper layer count ({})",
                self.copper_specs.len(),
                cu_indices.len()
            ));
        }
        if !self.barrel_diameter_m.is_finite() || self.barrel_diameter_m <= 0.0 {
            return Err("barrel_diameter_m must be > 0".to_owned());
        }
        if !self.barrel_thickness_m.is_finite() || self.barrel_thickness_m <= 0.0 {
            return Err("barrel_thickness_m must be > 0".to_owned());
        }
        if !self.barrel_fill_er.is_finite() || self.barrel_fill_er < 1.0 {
            return Err("barrel_fill_er must be >= 1.0".to_owned());
        }

        let mut has_plane = false;
        let mut max_feature_r = 0.5 * self.barrel_diameter_m;
        for (ord, &layer_idx) in cu_indices.iter().enumerate() {
            let layer = &self.stackup.layers[layer_idx];
            if !layer.thickness_m.is_finite() || layer.thickness_m <= 0.0 {
                return Err(format!("copper layer L{layer_idx} thickness must be > 0"));
            }
            let spec = self.copper_specs[ord];
            match layer.kind {
                StackupLayerKind::Copper {
                    role: CopperRole::Signal,
                    ..
                } => {
                    let dp = spec.pad_diameter_m.ok_or_else(|| {
                        format!("signal layer L{layer_idx} requires a via pad diameter")
                    })?;
                    if !dp.is_finite() || dp < self.barrel_diameter_m {
                        return Err(format!(
                            "layer L{layer_idx} pad diameter ({dp}) must be >= barrel diameter ({})",
                            self.barrel_diameter_m
                        ));
                    }
                    max_feature_r = max_feature_r.max(0.5 * dp);
                }
                StackupLayerKind::Copper {
                    role: CopperRole::Plane,
                    ..
                } => {
                    has_plane = true;
                    let min_clear = if let Some(dp) = spec.pad_diameter_m {
                        if !dp.is_finite() || dp < self.barrel_diameter_m {
                            return Err(format!(
                                "plane layer L{layer_idx} pad diameter ({dp}) must be >= barrel diameter ({})",
                                self.barrel_diameter_m
                            ));
                        }
                        dp
                    } else {
                        self.barrel_diameter_m
                    };
                    if !spec.antipad_diameter_m.is_finite() || spec.antipad_diameter_m <= min_clear
                    {
                        return Err(format!(
                            "plane layer L{layer_idx} antipad ({}) must be > inner conductor diameter ({min_clear})",
                            spec.antipad_diameter_m
                        ));
                    }
                    max_feature_r = max_feature_r.max(0.5 * spec.antipad_diameter_m);
                }
                StackupLayerKind::Dielectric { .. } => unreachable!(),
            }
        }
        if !has_plane {
            return Err("via stackup requires at least one Ground plane layer".to_owned());
        }
        if !self.board_radius_m.is_finite() || self.board_radius_m <= max_feature_r {
            return Err(format!(
                "board_radius_m ({}) must exceed largest pad/antipad radius ({max_feature_r})",
                self.board_radius_m
            ));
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
        Ok(())
    }

    /// Builds the axisymmetric cylindrical $(r, z)$ [`ContinuousScene2d`] on $r \ge 0$.
    pub fn build(&self) -> Result<ContinuousScene2d, String> {
        self.validate()?;
        let spans = self
            .layer_z_spans()
            .ok_or_else(|| "via stackup has no copper layers".to_owned())?;
        let cu_indices = self.copper_layer_indices();
        let first_cu = *cu_indices.first().unwrap();
        let last_cu = *cu_indices.last().unwrap();

        let z_bot = 0.0;
        let z_top = self.barrel_height_m();
        let r_outer = 0.5 * self.barrel_diameter_m;
        let r_inner = 0.5 * self.inner_barrel_diameter_m();
        let r_board = self.board_radius_m;

        let mut scene = ContinuousScene2d::cylindrical();
        let gnd = scene.add_net("gnd");
        let via = scene.add_net("via");

        // 1. Dielectric and surface soldermask layers.
        //    - Top soldermask (if directly above top copper) embeds top copper down to `spans[first_cu].0`.
        //    - Bottom soldermask (if directly below bottom copper) embeds bottom copper up to `spans[last_cu].1`.
        //    - Interior dielectrics embed adjacent interior copper layers so no accidental air slit forms.
        let mut diel_stripe = 0usize;
        for (idx, layer) in self.stackup.layers.iter().enumerate() {
            let StackupLayerKind::Dielectric {
                epsilon_r, kind, ..
            } = layer.kind
            else {
                continue;
            };
            let (mut z0, mut z1) = spans[idx];
            if kind == DielectricKind::SolderMask && idx == 0 && idx + 1 == first_cu {
                z0 = spans[first_cu].0;
            } else if kind == DielectricKind::SolderMask
                && idx + 1 == self.stackup.layers.len()
                && idx == last_cu + 1
            {
                z1 = spans[last_cu].1;
            } else {
                // Interior or surface non-mask dielectric: extend across adjacent interior copper
                if idx > 0 && self.stackup.layers[idx - 1].is_copper() && (idx - 1) > first_cu {
                    z1 = spans[idx - 1].1;
                }
                if idx + 1 < self.stackup.layers.len()
                    && self.stackup.layers[idx + 1].is_copper()
                    && (idx + 1) < last_cu
                {
                    z0 = spans[idx + 1].0;
                }
            }
            let stripe = diel_stripe;
            if kind == DielectricKind::Dielectric {
                diel_stripe += 1;
            }
            let mat = dielectric_material(&layer.name, epsilon_r, kind, stripe);
            let id = scene.add_dielectric(mat, Shape2d::rect([r_outer, z0], [r_board, z1]));
            scene.label(id, format!("L{idx}_{}", layer.name));
        }

        // 2. Barrel fill dielectric ERB inside hollow barrel (r in [0, r_inner])
        if r_inner > 1e-12 && self.barrel_fill_er > 1.0 {
            let mat = Material2d::dielectric(
                "Barrel Fill",
                self.barrel_fill_er,
                [0.55, 0.85, 0.55, 0.50],
            );
            let id = scene.add_dielectric(mat, Shape2d::rect([0.0, z_bot], [r_inner, z_top]));
            scene.label(id, "barrel_fill");
        }

        // 3. Via barrel conductor: hollow wall [r_inner, r_outer] x [z_bot, z_top]
        let barrel_id = scene.add_conductor(via, Shape2d::rect([r_inner, z_bot], [r_outer, z_top]));
        scene.label(barrel_id, "via_barrel");

        // 4. Per-copper-layer pads (net `via`) and reference ground planes outside antipad (net `gnd`)
        for (ord, &layer_idx) in cu_indices.iter().enumerate() {
            let (z0, z1) = spans[layer_idx];
            let spec = self.copper_specs[ord];
            if let Some(dp) = spec.pad_diameter_m {
                let r_pad = 0.5 * dp;
                if r_pad > r_outer {
                    let id = scene.add_conductor(via, Shape2d::rect([r_outer, z0], [r_pad, z1]));
                    scene.label(id, format!("pad_L{layer_idx}"));
                }
            }
            if self.stackup.layers[layer_idx].is_plane() {
                let r_anti = 0.5 * spec.antipad_diameter_m;
                let id = scene.add_conductor(gnd, Shape2d::rect([r_anti, z0], [r_board, z1]));
                scene.label(id, format!("plane_L{layer_idx}"));
            }
        }

        Ok(scene)
    }

    /// Builds the graded [`Mesher2d`] for `scene` (pinning `-r` at `r = 0` with Neumann).
    pub fn mesher(&self) -> Result<Mesher2d, String> {
        self.validate()?;
        let spans = self
            .layer_z_spans()
            .ok_or_else(|| "via stackup has no copper layers".to_owned())?;
        let z_board_lo = spans.last().map_or(0.0, |s| s.0);
        let z_board_hi = spans.first().map_or(self.barrel_height_m(), |s| s.1);

        let mut fine_r = 0.5 * self.barrel_diameter_m;
        for (ord, &layer_idx) in self.copper_layer_indices().iter().enumerate() {
            let spec = self.copper_specs[ord];
            if let Some(dp) = spec.pad_diameter_m {
                fine_r = fine_r.max(0.5 * dp);
            }
            if self.stackup.layers[layer_idx].is_plane() {
                fine_r = fine_r.max(0.5 * spec.antipad_diameter_m);
            }
        }
        fine_r = (fine_r * 1.25).min(self.board_radius_m);

        let fine_box = Aabb2d::new([0.0, z_board_lo], [fine_r, z_board_hi]);

        let mesher = Mesher2d::new()
            .max_cell(self.max_cell_m)
            .max_ratio(self.max_ratio)
            .padding_axis(Axis2d::X, 0.0, self.air_radial_m)
            .padding_axis(Axis2d::Y, self.air_vertical_m, self.air_vertical_m)
            .refine(fine_box, self.resolution_m)
            .corner_cell(self.resolution_m / 8.0);

        Ok(mesher)
    }

    pub fn mesh(&self) -> Result<(ContinuousScene2d, DiscreteScene2d, MeshReport2d), String> {
        let scene = self.build()?;
        let mesher = self.mesher()?;
        let (discrete, report) = mesher.mesh(&scene).map_err(|e| e.to_string())?;
        Ok((scene, discrete, report))
    }
}
