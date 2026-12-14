//! [`SingleEndedVia2dConfig`]: axisymmetric $(r, z)$ descriptor for a free-standing single-ended
//! PCB via (barrel, hollow fill `ERB`, per-layer pads `DPn`, per-plane antipads `DAn`,
//! top/bottom soldermask, and dielectric stackup).

use electrostatic_2d::{
    Aabb2d, Axis2d, ContinuousScene2d, DiscreteScene2d, Material2d, MeshReport2d, Mesher2d,
    Shape2d,
};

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

/// One copper layer in the via stackup (ordered top-to-bottom).
#[derive(Clone, Debug, PartialEq)]
pub enum ViaLayerKind {
    /// Copper layer with a circular via pad of diameter `pad_diameter_m` (`DPn`) connected to the
    /// via barrel, and optional reference plane outside `antipad_diameter_m` (`DAn`, if `Some`).
    Pad {
        pad_diameter_m: f64,
        antipad_diameter_m: Option<f64>,
    },
    /// Reference ground plane layer with a circular antipad cutout of diameter `antipad_diameter_m`
    /// (`DAn`), optionally also carrying a non-functional pad (`DPn`) inside the antipad.
    Plane {
        antipad_diameter_m: f64,
        pad_diameter_m: Option<f64>,
    },
}

/// One copper layer and the dielectric directly below it (ordered top-to-bottom).
#[derive(Clone, Debug, PartialEq)]
pub struct ViaStackLayer {
    pub name: String,
    pub thickness_m: f64,
    pub kind: ViaLayerKind,
}

/// Dielectric slab separating two adjacent copper layers (ordered top-to-bottom).
#[derive(Clone, Debug, PartialEq)]
pub struct ViaDielectricLayer {
    pub name: String,
    pub height_m: f64,
    pub epsilon_r: f64,
}

/// Complete axisymmetric single-ended via side cross-section configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct SingleEndedVia2dConfig {
    pub label: String,
    /// Top soldermask thickness `H0` (`0.0` disables top soldermask).
    pub top_soldermask_height_m: f64,
    /// Top soldermask dielectric constant `ER0`.
    pub top_soldermask_er: f64,
    /// Bottom soldermask thickness `H_last` (`0.0` disables bottom soldermask).
    pub bottom_soldermask_height_m: f64,
    /// Bottom soldermask dielectric constant `ER_last`.
    pub bottom_soldermask_er: f64,
    /// Copper layers ordered top-to-bottom (`len >= 2`).
    pub copper_layers: Vec<ViaStackLayer>,
    /// Dielectric layers between adjacent copper layers (`len == copper_layers.len() - 1`).
    pub dielectrics: Vec<ViaDielectricLayer>,
    /// Outer barrel / finished drill diameter `DB` (metres).
    pub barrel_diameter_m: f64,
    /// Barrel copper plating thickness `TB` (metres; clamped to `DB / 2` for solid filled vias).
    pub barrel_thickness_m: f64,
    /// Dielectric constant of the material filling the hollow barrel `ERB` (e.g. `1.0` air, `3.1` epoxy).
    pub barrel_fill_er: f64,
    /// Radial extent of the modelled ground planes / substrate (metres).
    pub board_radius_m: f64,
    /// Open-air padding above top soldermask and below bottom soldermask (metres).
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
    /// (`H0=H3=15 µm`, `H1=H2=150 µm`, `T0=T1=T3=1 oz`, `DB=0.15 mm`, `TB=0.5 oz`, `DP=0.25 mm`, `DA1=0.35 mm`).
    pub fn standard_3layer_fr4() -> Self {
        let one_oz = 0.035e-3;
        let half_oz = 0.0175e-3;
        Self {
            label: "3-Layer FR-4 Via (0.15 mm drill)".to_owned(),
            top_soldermask_height_m: 0.015e-3,
            top_soldermask_er: 3.3,
            bottom_soldermask_height_m: 0.015e-3,
            bottom_soldermask_er: 3.3,
            copper_layers: vec![
                ViaStackLayer {
                    name: "L0 (surface)".to_owned(),
                    thickness_m: one_oz,
                    kind: ViaLayerKind::Pad {
                        pad_diameter_m: 0.25e-3,
                        antipad_diameter_m: None,
                    },
                },
                ViaStackLayer {
                    name: "L1 (inner plane)".to_owned(),
                    thickness_m: one_oz,
                    kind: ViaLayerKind::Plane {
                        antipad_diameter_m: 0.35e-3,
                        pad_diameter_m: Some(0.25e-3),
                    },
                },
                ViaStackLayer {
                    name: "L2 (surface)".to_owned(),
                    thickness_m: one_oz,
                    kind: ViaLayerKind::Pad {
                        pad_diameter_m: 0.25e-3,
                        antipad_diameter_m: None,
                    },
                },
            ],
            dielectrics: vec![
                ViaDielectricLayer {
                    name: "H1".to_owned(),
                    height_m: 0.15e-3,
                    epsilon_r: 4.1,
                },
                ViaDielectricLayer {
                    name: "H2".to_owned(),
                    height_m: 0.15e-3,
                    epsilon_r: 4.1,
                },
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
        Self {
            label: "4-Layer FR-4 Via (0.20 mm drill)".to_owned(),
            top_soldermask_height_m: 0.020e-3,
            top_soldermask_er: 3.5,
            bottom_soldermask_height_m: 0.020e-3,
            bottom_soldermask_er: 3.5,
            copper_layers: vec![
                ViaStackLayer {
                    name: "L0 (top)".to_owned(),
                    thickness_m: one_oz,
                    kind: ViaLayerKind::Pad {
                        pad_diameter_m: 0.40e-3,
                        antipad_diameter_m: None,
                    },
                },
                ViaStackLayer {
                    name: "L1 (GND)".to_owned(),
                    thickness_m: one_oz,
                    kind: ViaLayerKind::Plane {
                        antipad_diameter_m: 0.65e-3,
                        pad_diameter_m: None,
                    },
                },
                ViaStackLayer {
                    name: "L2 (GND)".to_owned(),
                    thickness_m: one_oz,
                    kind: ViaLayerKind::Plane {
                        antipad_diameter_m: 0.65e-3,
                        pad_diameter_m: None,
                    },
                },
                ViaStackLayer {
                    name: "L3 (bottom)".to_owned(),
                    thickness_m: one_oz,
                    kind: ViaLayerKind::Pad {
                        pad_diameter_m: 0.40e-3,
                        antipad_diameter_m: None,
                    },
                },
            ],
            dielectrics: vec![
                ViaDielectricLayer {
                    name: "Prepreg 1".to_owned(),
                    height_m: 0.20e-3,
                    epsilon_r: 4.1,
                },
                ViaDielectricLayer {
                    name: "Core".to_owned(),
                    height_m: 0.80e-3,
                    epsilon_r: 4.4,
                },
                ViaDielectricLayer {
                    name: "Prepreg 2".to_owned(),
                    height_m: 0.20e-3,
                    epsilon_r: 4.1,
                },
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

    /// Total physical height of the copper via barrel (from bottom of lowest copper layer to top
    /// of highest copper layer), in metres.
    pub fn barrel_height_m(&self) -> f64 {
        let cu: f64 = self.copper_layers.iter().map(|l| l.thickness_m).sum();
        let diel: f64 = self.dielectrics.iter().map(|d| d.height_m).sum();
        cu + diel
    }

    /// Inner hollow barrel diameter `max(0, DB - 2*TB)` in metres.
    pub fn inner_barrel_diameter_m(&self) -> f64 {
        (self.barrel_diameter_m - 2.0 * self.barrel_thickness_m).max(0.0)
    }

    /// Computes vertical `z` spans `(z_lo, z_hi)` for each copper layer and each dielectric layer,
    /// with the bottom of the lowest copper layer at `z = 0.0`.
    #[allow(clippy::type_complexity)]
    pub fn z_spans(&self) -> (Vec<(f64, f64)>, Vec<(f64, f64)>) {
        let n_cu = self.copper_layers.len();
        let mut cu_spans = vec![(0.0, 0.0); n_cu];
        let mut diel_spans = vec![(0.0, 0.0); self.dielectrics.len()];

        let mut z = 0.0;
        for idx in (0..n_cu).rev() {
            let t = self.copper_layers[idx].thickness_m;
            cu_spans[idx] = (z, z + t);
            z += t;
            if idx > 0 {
                let h = self.dielectrics[idx - 1].height_m;
                diel_spans[idx - 1] = (z, z + h);
                z += h;
            }
        }
        (cu_spans, diel_spans)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.copper_layers.len() < 2 {
            return Err("via stackup requires at least 2 copper layers".to_owned());
        }
        if self.dielectrics.len() + 1 != self.copper_layers.len() {
            return Err(format!(
                "expected {} dielectric layers for {} copper layers (got {})",
                self.copper_layers.len() - 1,
                self.copper_layers.len(),
                self.dielectrics.len()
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
        if !self.top_soldermask_height_m.is_finite() || self.top_soldermask_height_m < 0.0 {
            return Err("top_soldermask_height_m must be >= 0".to_owned());
        }
        if !self.bottom_soldermask_height_m.is_finite() || self.bottom_soldermask_height_m < 0.0 {
            return Err("bottom_soldermask_height_m must be >= 0".to_owned());
        }
        if !self.top_soldermask_er.is_finite() || self.top_soldermask_er < 1.0 {
            return Err("top_soldermask_er must be >= 1.0".to_owned());
        }
        if !self.bottom_soldermask_er.is_finite() || self.bottom_soldermask_er < 1.0 {
            return Err("bottom_soldermask_er must be >= 1.0".to_owned());
        }

        let mut has_plane = false;
        let mut max_feature_r = 0.5 * self.barrel_diameter_m;
        for (i, layer) in self.copper_layers.iter().enumerate() {
            if !layer.thickness_m.is_finite() || layer.thickness_m <= 0.0 {
                return Err(format!("copper layer {i} thickness must be > 0"));
            }
            match layer.kind {
                ViaLayerKind::Pad {
                    pad_diameter_m,
                    antipad_diameter_m,
                } => {
                    if !pad_diameter_m.is_finite() || pad_diameter_m < self.barrel_diameter_m {
                        return Err(format!(
                            "layer {i} pad diameter ({pad_diameter_m}) must be >= barrel diameter ({})",
                            self.barrel_diameter_m
                        ));
                    }
                    max_feature_r = max_feature_r.max(0.5 * pad_diameter_m);
                    if let Some(da) = antipad_diameter_m {
                        if !da.is_finite() || da <= pad_diameter_m {
                            return Err(format!(
                                "layer {i} antipad ({da}) must be > pad diameter ({pad_diameter_m})"
                            ));
                        }
                        max_feature_r = max_feature_r.max(0.5 * da);
                        has_plane = true;
                    }
                }
                ViaLayerKind::Plane {
                    antipad_diameter_m,
                    pad_diameter_m,
                } => {
                    has_plane = true;
                    let min_clear = pad_diameter_m.unwrap_or(self.barrel_diameter_m);
                    if !antipad_diameter_m.is_finite() || antipad_diameter_m <= min_clear {
                        return Err(format!(
                            "plane layer {i} antipad ({antipad_diameter_m}) must be > inner conductor diameter ({min_clear})"
                        ));
                    }
                    max_feature_r = max_feature_r.max(0.5 * antipad_diameter_m);
                }
            }
        }
        if !has_plane {
            return Err("via stackup requires at least one reference Plane layer".to_owned());
        }
        for (i, d) in self.dielectrics.iter().enumerate() {
            if !d.height_m.is_finite() || d.height_m <= 0.0 {
                return Err(format!("dielectric {i} height must be > 0"));
            }
            if !d.epsilon_r.is_finite() || d.epsilon_r < 1.0 {
                return Err(format!("dielectric {i} epsilon_r must be >= 1.0"));
            }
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
        let (cu_spans, diel_spans) = self.z_spans();
        let z_bot = 0.0;
        let z_top = self.barrel_height_m();
        let r_outer = 0.5 * self.barrel_diameter_m;
        let r_inner = 0.5 * self.inner_barrel_diameter_m();
        let r_board = self.board_radius_m;

        let mut scene = ContinuousScene2d::cylindrical();
        let gnd = scene.add_net("gnd");
        let via = scene.add_net("via");

        // 1. Dielectric layers (extending across the copper layers they embed, except the outer
        //    surface copper layers which are covered by soldermask if present).
        for (i, d) in self.dielectrics.iter().enumerate() {
            let (mut z0, mut z1) = diel_spans[i];
            // Embed inner copper layers in adjacent dielectric
            if i > 0 {
                z1 = cu_spans[i].1;
            }
            if i + 1 < self.copper_layers.len() - 1 {
                z0 = cu_spans[i + 1].0;
            }
            let mat = Material2d::dielectric(&d.name, d.epsilon_r, [0.18, 0.52, 0.26, 0.55]);
            scene.add_dielectric(mat, Shape2d::rect([r_outer, z0], [r_board, z1]));
        }

        // 2. Top and bottom soldermask (embedding top/bottom surface copper layers)
        if self.top_soldermask_height_m > 0.0 {
            let mat = Material2d::dielectric(
                "Top Soldermask",
                self.top_soldermask_er,
                [0.08, 0.48, 0.20, 0.50],
            );
            let z0 = cu_spans[0].0;
            let z1 = z_top + self.top_soldermask_height_m;
            scene.add_dielectric(mat, Shape2d::rect([r_outer, z0], [r_board, z1]));
        }
        if self.bottom_soldermask_height_m > 0.0 {
            let mat = Material2d::dielectric(
                "Bottom Soldermask",
                self.bottom_soldermask_er,
                [0.08, 0.48, 0.20, 0.50],
            );
            let last = cu_spans.len() - 1;
            let z0 = z_bot - self.bottom_soldermask_height_m;
            let z1 = cu_spans[last].1;
            scene.add_dielectric(mat, Shape2d::rect([r_outer, z0], [r_board, z1]));
        }

        // 3. Barrel fill dielectric ERB inside hollow barrel (r in [0, r_inner])
        if r_inner > 1e-12 && self.barrel_fill_er > 1.0 {
            let mat = Material2d::dielectric(
                "Barrel Fill",
                self.barrel_fill_er,
                [0.55, 0.85, 0.55, 0.50],
            );
            scene.add_dielectric(mat, Shape2d::rect([0.0, z_bot], [r_inner, z_top]));
        }

        // 4. Via barrel conductor: hollow wall [r_inner, r_outer] x [z_bot, z_top]
        let barrel_id = scene.add_conductor(via, Shape2d::rect([r_inner, z_bot], [r_outer, z_top]));
        scene.label(barrel_id, "via_barrel");

        // 5. Per-layer pads (net `via`) and reference planes outside antipad (net `gnd`)
        for (i, layer) in self.copper_layers.iter().enumerate() {
            let (z0, z1) = cu_spans[i];
            match layer.kind {
                ViaLayerKind::Pad {
                    pad_diameter_m,
                    antipad_diameter_m,
                } => {
                    let r_pad = 0.5 * pad_diameter_m;
                    if r_pad > r_outer {
                        let id = scene.add_conductor(via, Shape2d::rect([r_outer, z0], [r_pad, z1]));
                        scene.label(id, format!("pad_{i}"));
                    }
                    if let Some(da) = antipad_diameter_m {
                        let r_anti = 0.5 * da;
                        let id =
                            scene.add_conductor(gnd, Shape2d::rect([r_anti, z0], [r_board, z1]));
                        scene.label(id, format!("plane_{i}"));
                    }
                }
                ViaLayerKind::Plane {
                    antipad_diameter_m,
                    pad_diameter_m,
                } => {
                    if let Some(dp) = pad_diameter_m {
                        let r_pad = 0.5 * dp;
                        if r_pad > r_outer {
                            let id =
                                scene.add_conductor(via, Shape2d::rect([r_outer, z0], [r_pad, z1]));
                            scene.label(id, format!("pad_{i}"));
                        }
                    }
                    let r_anti = 0.5 * antipad_diameter_m;
                    let id = scene.add_conductor(gnd, Shape2d::rect([r_anti, z0], [r_board, z1]));
                    scene.label(id, format!("plane_{i}"));
                }
            }
        }

        Ok(scene)
    }

    /// Builds the graded [`Mesher2d`] for `scene` (pinning `-r` at `r = 0` with Neumann).
    pub fn mesher(&self) -> Result<Mesher2d, String> {
        self.validate()?;
        let z_top = self.barrel_height_m();

        // Fine refinement box covers the barrel, pads, and antipad clearances
        let mut fine_r = 0.5 * self.barrel_diameter_m;
        for layer in &self.copper_layers {
            match layer.kind {
                ViaLayerKind::Pad {
                    pad_diameter_m,
                    antipad_diameter_m,
                } => {
                    fine_r = fine_r.max(0.5 * pad_diameter_m);
                    if let Some(da) = antipad_diameter_m {
                        fine_r = fine_r.max(0.5 * da);
                    }
                }
                ViaLayerKind::Plane {
                    antipad_diameter_m, ..
                } => {
                    fine_r = fine_r.max(0.5 * antipad_diameter_m);
                }
            }
        }
        fine_r = (fine_r * 1.25).min(self.board_radius_m);

        let fine_box = Aabb2d::new(
            [0.0, -self.bottom_soldermask_height_m],
            [fine_r, z_top + self.top_soldermask_height_m],
        );

        let mesher = Mesher2d::new()
            .max_cell(self.max_cell_m)
            .max_ratio(self.max_ratio)
            .padding_axis(Axis2d::X, 0.0, self.air_radial_m)
            .padding_axis(Axis2d::Y, self.air_vertical_m, self.air_vertical_m)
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
