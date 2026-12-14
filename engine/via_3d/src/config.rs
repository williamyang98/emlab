//! [`ViaConfig`]: the pure-data descriptor for a 3D PCB via transition, owning validation,
//! analytical reference formulas, [`ContinuousScene`] construction, and [`Mesher`] setup.

use std::f64::consts::PI;

use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, Material, Measure, MeshReport, Mesher, Shape,
    cpml::PmlConfig,
};
use gpu_common::primitives::Axis3D;
use rf_math::{
    C0_SI, MicrostripAnalytics, coax_cage_impedance, coax_cage_impedance_2d,
    microstrip_hammerstad_jensen, microstrip_width_for_z0,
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

/// How the entry and exit microstrip widths are chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TraceWidth {
    /// Solve Hammerstad–Jensen for the width that yields `z0_ohms` on the outer prepreg.
    AutoTargetOhms(f64),
    /// Explicit physical trace width in metres.
    FixedM(f64),
}

/// Ring of ground stitching vias surrounding the signal barrel between the two inner ground
/// planes (`L2` and `L3`), turning the via into a coaxial section of controlled impedance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StitchingCage {
    /// Number of evenly-spaced stitching vias in the ring (`>= 1`).
    pub count: usize,
    /// Radius of the circle the stitching vias' centres sit on (metres).
    pub cage_radius_m: f64,
    /// Radius of each stitching via barrel (metres).
    pub rod_radius_m: f64,
    /// Angular offset of the first stitching via from `+X` (radians).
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

fn substrate_material(label: &'static str, epsilon_r: f32) -> Material {
    Material::dielectric(label, epsilon_r, 0.0, 1.0, [0.16, 0.45, 0.24, 0.45])
}

/// Complete physical and solver descriptor for a 4-layer microstrip-to-via-to-microstrip
/// transition (L1 top microstrip → via through L2/L3 reference planes → L4 bottom microstrip).
///
/// Designed as the stable front-end of the pipeline:
/// `ViaConfig::validate()` + `ViaConfig::build()` → [`ContinuousScene`].
#[derive(Clone, Debug, PartialEq)]
pub struct ViaConfig {
    /// Dielectric thickness between each outer layer (`L1`/`L4`) and its adjacent ground plane
    /// (`L2`/`L3`), in metres.
    pub prepreg_thickness_m: f64,
    /// Dielectric thickness between the two inner ground planes (`L2` and `L3`), in metres.
    pub core_thickness_m: f64,
    /// Relative permittivity of the outer prepreg layers.
    pub prepreg_er: f32,
    /// Relative permittivity of the inner core layer.
    pub core_er: f32,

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
            prepreg_thickness_m: 0.4e-3,
            core_thickness_m: 3.2e-3,
            prepreg_er: 4.4,
            core_er: 4.4,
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

    /// `z` coordinates of the four copper layers, bottom to top: `[L4, L3, L2, L1]`.
    pub fn layers_z(&self) -> [f64; 4] {
        let (h, c) = (self.prepreg_thickness_m, self.core_thickness_m);
        [0.0, h, h + c, 2.0 * h + c]
    }

    /// The coaxial section's two measurement planes, a quarter of the core in from each ground.
    pub fn coax_planes_z(&self) -> [f64; 2] {
        let [_, l3, _, _] = self.layers_z();
        [
            l3 + 0.25 * self.core_thickness_m,
            l3 + 0.75 * self.core_thickness_m,
        ]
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
        C0_SI / (2.0 * self.core_thickness_m * f64::from(self.core_er).sqrt())
    }

    /// Resolved microstrip trace width (metres), either solved for target impedance or fixed.
    pub fn resolved_trace_width_m(&self) -> Result<f64, String> {
        match self.trace_width {
            TraceWidth::AutoTargetOhms(z0) => microstrip_width_for_z0(
                z0,
                self.prepreg_thickness_m,
                f64::from(self.prepreg_er),
                0.0,
            ),
            TraceWidth::FixedM(w) => {
                if w.is_finite() && w > 0.0 {
                    Ok(w)
                } else {
                    Err("trace width must be finite and positive".to_owned())
                }
            }
        }
    }

    /// Hammerstad–Jensen analytical parameters of the outer microstrips.
    pub fn microstrip_analytics(&self) -> Result<MicrostripAnalytics, String> {
        let w = self.resolved_trace_width_m()?;
        microstrip_hammerstad_jensen(w, self.prepreg_thickness_m, f64::from(self.prepreg_er), 0.0)
    }

    /// Coaxial section impedance from the 2D quasi-static cross-section solve, when a stitching
    /// cage is configured.
    pub fn coax_z0_2d(&self) -> Option<Result<f64, String>> {
        let cage = self.stitching?;
        Some(coax_cage_impedance_2d(
            self.barrel_radius_m,
            cage.cage_radius_m,
            cage.rod_radius_m,
            cage.count,
            f64::from(self.core_er),
            64,
        ))
    }

    /// Coaxial section impedance from the closed-form approximation, when a stitching cage is
    /// configured.
    pub fn coax_z0_closed_form(&self) -> Option<Result<f64, String>> {
        let cage = self.stitching?;
        Some(coax_cage_impedance(
            self.barrel_radius_m,
            cage.cage_radius_m,
            cage.rod_radius_m,
            cage.count,
            f64::from(self.core_er),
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
        let cells = self.prepreg_thickness_m / self.z_step_m();
        if cells >= 8.0 {
            0.05
        } else if cells >= 4.0 {
            0.08
        } else {
            0.12
        }
    }

    /// Half-side of the square current loop around the barrel, when a stitching cage is present.
    fn current_loop_half_side_m(&self) -> Option<f64> {
        let cage = self.stitching?;
        let inner = self.barrel_radius_m;
        let outer = (cage.cage_radius_m - cage.rod_radius_m) / 2f64.sqrt();
        (outer > inner).then_some(0.5 * (inner + outer))
    }

    /// Predicted round-trip times and cumulative physical path distances from port 1 to every
    /// transition along the signal path.
    pub fn transitions(&self) -> Result<Vec<TransitionMarker>, String> {
        let v_ms = self.microstrip_analytics()?.phase_velocity_m_s;
        let v_prepreg = C0_SI / f64::from(self.prepreg_er).sqrt();
        let v_core = C0_SI / f64::from(self.core_er).sqrt();

        let segments = [
            (
                "Microstrip → via (top pad)",
                2.0 * self.entry_length_m / v_ms,
                self.entry_length_m,
            ),
            (
                "Via → coaxial section (L2)",
                2.0 * self.prepreg_thickness_m / v_prepreg,
                self.prepreg_thickness_m,
            ),
            (
                "Coaxial section → via (L3)",
                2.0 * self.core_thickness_m / v_core,
                self.core_thickness_m,
            ),
            (
                "Via (bottom pad) → microstrip",
                2.0 * self.prepreg_thickness_m / v_prepreg,
                self.prepreg_thickness_m,
            ),
            (
                "Microstrip → port 2",
                2.0 * self.exit_length_m / v_ms,
                self.exit_length_m,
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
        let positive_checks = [
            ("prepreg_thickness_m", self.prepreg_thickness_m),
            ("core_thickness_m", self.core_thickness_m),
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
        if !self.prepreg_er.is_finite() || self.prepreg_er < 1.0 {
            return Err(format!("prepreg_er must be >= 1.0 (got {})", self.prepreg_er));
        }
        if !self.core_er.is_finite() || self.core_er < 1.0 {
            return Err(format!("core_er must be >= 1.0 (got {})", self.core_er));
        }
        if self.antipad_radius_m <= self.barrel_radius_m {
            return Err("antipad_radius_m must be larger than barrel_radius_m".to_owned());
        }
        if 0.5 * self.pad_diameter_m < self.barrel_radius_m {
            return Err("pad_diameter_m must be at least 2 * barrel_radius_m".to_owned());
        }
        let w = self.resolved_trace_width_m()?;
        if w >= self.board_width_m {
            return Err("trace width must be narrower than board_width_m".to_owned());
        }
        let feature_radius = self
            .antipad_radius_m
            .max(0.5 * self.pad_diameter_m)
            .max(self.stitching.map_or(0.0, |c| c.cage_radius_m + c.rod_radius_m));
        if feature_radius >= 0.5 * self.board_width_m {
            return Err("via/cage extends past the board_width_m edge".to_owned());
        }
        if feature_radius >= self.entry_length_m || feature_radius >= self.exit_length_m {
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
            if cage.count > 1
                && cage.rod_radius_m >= cage.cage_radius_m * (PI / cage.count as f64).sin()
            {
                return Err("neighbouring stitching vias overlap".to_owned());
            }
            if cage.cage_radius_m - cage.rod_radius_m <= self.antipad_radius_m {
                return Err(
                    "stitching vias must sit outside the antipad clearance (cage_radius - rod_radius > antipad_radius)"
                        .to_owned(),
                );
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

        let [l4, l3, l2, l1] = self.layers_z();
        let (bx, by) = (self.board_length_m(), self.board_width_m);
        let (vx, yc) = self.via_centre();
        let w = self.resolved_trace_width_m()?;
        let (y0, y1) = (yc - 0.5 * w, yc + 0.5 * w);
        let mut scene = ContinuousScene::new();

        if (self.prepreg_er - self.core_er).abs() < 1e-6 {
            let id = scene.add(
                substrate_material("Substrate", self.prepreg_er),
                Shape::cuboid([0.0, 0.0, l4], [bx, by, l1]),
            );
            scene.label(id, "substrate");
        } else {
            let bot = scene.add(
                substrate_material("Prepreg (Bottom)", self.prepreg_er),
                Shape::cuboid([0.0, 0.0, l4], [bx, by, l3]),
            );
            scene.label(bot, "prepreg_bottom");
            let core = scene.add(
                substrate_material("Core", self.core_er),
                Shape::cuboid([0.0, 0.0, l3], [bx, by, l2]),
            );
            scene.label(core, "core");
            let top = scene.add(
                substrate_material("Prepreg (Top)", self.prepreg_er),
                Shape::cuboid([0.0, 0.0, l2], [bx, by, l1]),
            );
            scene.label(top, "prepreg_top");
        }

        // Antipad carve height straddles each ground sheet without touching any other copper layer.
        let antipad_h = 2.0 * self.prepreg_thickness_m.min(0.5 * self.core_thickness_m);
        for (z, name) in [(l3, "ground_l3"), (l2, "ground_l2")] {
            let id = scene.add(Material::pec(), Shape::sheet_xy(z, (0.0, bx), (0.0, by)));
            scene.label(id, name);
            let id = scene.remove_from(
                Material::pec(),
                Shape::cylinder(Axis3D::Z, [vx, yc, z], self.antipad_radius_m, antipad_h),
            );
            scene.label(id, format!("antipad_{name}"));
        }

        let top = scene.add(
            Material::pec(),
            Shape::sheet_xy(l1, (self.port1_x_m(), vx), (y0, y1)),
        );
        scene.label(top, "trace_top");
        let bottom = scene.add(
            Material::pec(),
            Shape::sheet_xy(l4, (vx, self.port2_x_m()), (y0, y1)),
        );
        scene.label(bottom, "trace_bottom");

        let t = self.effective_pad_thickness_m();
        for (z, name) in [(l1 + 0.5 * t, "pad_top"), (l4 - 0.5 * t, "pad_bottom")] {
            let id = scene.add(
                Material::pec(),
                Shape::cylinder(Axis3D::Z, [vx, yc, z], 0.5 * self.pad_diameter_m, t),
            );
            scene.label(id, name);
        }

        let id = scene.add(
            Material::pec(),
            Shape::cylinder(
                Axis3D::Z,
                [vx, yc, 0.5 * (l4 + l1)],
                self.barrel_radius_m,
                l1 - l4,
            ),
        );
        scene.label(id, "barrel");

        if let Some(cage) = self.stitching {
            for k in 0..cage.count {
                let phi = cage.angle_offset_rad + 2.0 * PI * k as f64 / cage.count as f64;
                let id = scene.add(
                    Material::pec(),
                    Shape::cylinder(
                        Axis3D::Z,
                        [
                            vx + cage.cage_radius_m * phi.cos(),
                            yc + cage.cage_radius_m * phi.sin(),
                            0.5 * (l3 + l2),
                        ],
                        cage.rod_radius_m,
                        l2 - l3,
                    ),
                );
                scene.label(id, format!("stitching_via_{k}"));
            }
        }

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

        // When a stitching cage is present with room for the current loop, place two (V[4], I)
        // planes inside the core to isolate the coaxial section's Z0(f).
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

        Ok(scene)
    }

    /// Configures a graded [`Mesher`] matched to this via's geometry and frequency band.
    pub fn mesher(&self) -> Result<Mesher, String> {
        self.validate()?;

        let r = self.resolution_m;
        let rz = self.z_step_m();
        let max_er = f64::from(self.prepreg_er.max(self.core_er));
        let n = max_er.sqrt();
        let at_resolution = C0_SI / (self.f_max_hz * n * r);
        let [l4, l3, l2, l1] = self.layers_z();
        let (vx, yc) = self.via_centre();
        let reach = self.prepreg_thickness_m;
        let half_w = 0.5 * self.resolved_trace_width_m()?;
        let cage = self
            .stitching
            .map_or(self.antipad_radius_m.max(0.5 * self.pad_diameter_m), |c| {
                c.cage_radius_m + c.rod_radius_m
            })
            + 0.2e-3;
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
                span(Axis3D::Y, yc - half_w - reach, yc + half_w + reach),
                Axis3D::Y,
                r,
            );
        // Split at the via's centre so a grid line runs through it on both axes.
        for (axis, c) in [(Axis3D::X, vx), (Axis3D::Y, yc)] {
            mesher = mesher.max_step(span(axis, c - cage, c), axis, r).max_step(
                span(axis, c, c + cage),
                axis,
                r,
            );
        }
        for x in [self.port1_x_m(), self.port2_x_m()] {
            mesher = mesher.max_step(span(Axis3D::X, x - reach, x + reach), Axis3D::X, r);
        }
        mesher.snap_tolerance = 0.4 * r;
        let pml_er_eff = 0.5 * (self.prepreg_er + 1.0);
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
