//! Reusable pure-CPU test setup builders with no GPU device dependency: the vacuum
//! [`DipoleConfig`] grid, and the [`SingleEndedPairConfig`] and [`DifferentialPairConfig`]
//! microstrip scenes declared in metres.

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, Measure, MeshReport, Mesher, ProbeId, Shape, SourceId,
    cpml::{PmlConfig, PmlFaceThickness},
    runner::{DiscreteScene, SourceSpec},
};
use gpu_common::primitives::Axis3D;

use crate::line_mesh::{LineFeatures, line_mesher};
use crate::rf_math::C0_SI;
use crate::materials::{conductor, substrate};

pub use ec_fdtd_3d::grid::{AIR_EPSILON_R, COPPER_SIGMA, FR4_EPSILON_R, VACUUM_MU_R};

/// Parameters for a centered free-space dipole current source in a CPML-bounded box.
#[derive(Clone, Debug, PartialEq)]
pub struct DipoleConfig {
    pub size: Vector3<usize>,
    pub cell_spacing: Vector3<f32>,
    pub pml: PmlConfig,
    pub source_length: usize,
    pub source_direction: Axis3D,
    pub source_amplitude: f32,
}

impl Default for DipoleConfig {
    fn default() -> Self {
        let mut pml = PmlConfig::uniform(12);
        // Keep the default 16-cell z-source clear of the +/-z PML slabs on the 32-cell-tall grid.
        pml.thickness.z = PmlFaceThickness::uniform(6);
        Self {
            size: Vector3::new(256, 256, 32),
            cell_spacing: Vector3::new(1.0, 1.0, 1.0),
            pml,
            source_length: 16,
            source_direction: Axis3D::Z,
            source_amplitude: 1.0,
        }
    }
}

/// The board both microstrip setups share, in metres: a copper ground below `z = 0`, a
/// substrate on `0..h` and copper traces on top. The board and the traces run into the PML on
/// the `x` and `y` faces, so the line is matched at both ends.
#[derive(Clone, Debug, PartialEq)]
pub struct MicrostripBoard {
    /// Cell width at the traces and through the substrate under them; elsewhere the cells are
    /// graded coarser (see [`crate::line_mesh`]).
    pub resolution_m: f64,
    /// Board length (along the line) inside the PML.
    pub length_m: f64,
    /// Board width inside the PML.
    pub width_m: f64,
    pub air_below_m: f64,
    pub air_above_m: f64,
    pub metal_thickness_m: f64,
    pub substrate_height_m: f64,
    /// Launch plane from the board's `-x` edge.
    pub launch_x_m: f64,
    /// PML cells on the `x`, `y` and `z` faces.
    pub pml_cells: [usize; 3],
    pub substrate_epsilon_r: f32,
    pub conductor_sigma: f32,
}

impl Default for MicrostripBoard {
    /// A 46.4 mm x 20.8 mm FR-4 board, 0.8 mm thick with 0.2 mm copper, meshed at 0.2 mm.
    fn default() -> Self {
        Self {
            resolution_m: 0.2e-3,
            length_m: 46.4e-3,
            width_m: 20.8e-3,
            air_below_m: 0.4e-3,
            air_above_m: 2.4e-3,
            metal_thickness_m: 0.2e-3,
            substrate_height_m: 0.8e-3,
            launch_x_m: 0.8e-3,
            pml_cells: [12, 12, 6],
            substrate_epsilon_r: FR4_EPSILON_R,
            conductor_sigma: COPPER_SIGMA,
        }
    }
}

impl MicrostripBoard {
    /// The plane `14 * resolution_m` down the line from the launch (inside the board) where the
    /// scenarios probe the guided wave.
    pub fn probe_x_m(&self) -> f64 {
        (self.launch_x_m + 14.0 * self.resolution_m).min(self.length_m - self.resolution_m)
    }

    fn validate(&self, traces_width_m: f64) -> Result<(), String> {
        let positive = [
            ("resolution_m", self.resolution_m),
            ("length_m", self.length_m),
            ("width_m", self.width_m),
            ("metal_thickness_m", self.metal_thickness_m),
            ("substrate_height_m", self.substrate_height_m),
        ];
        for (name, v) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} must be finite and positive (got {v})"));
            }
        }
        for (name, v) in [("air_below_m", self.air_below_m), ("air_above_m", self.air_above_m)] {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("{name} must be finite and >= 0 (got {v})"));
            }
        }
        if self.substrate_epsilon_r < 1.0 || !self.substrate_epsilon_r.is_finite() {
            return Err("Substrate epsilon_r must be >= 1.0.".to_owned());
        }
        if self.conductor_sigma <= 0.0 || !self.conductor_sigma.is_finite() {
            return Err("Conductor sigma must be > 0.".to_owned());
        }
        if traces_width_m > self.width_m {
            return Err(format!(
                "Traces span {:.2} mm but the board is {:.2} mm wide.",
                traces_width_m * 1e3,
                self.width_m * 1e3
            ));
        }
        if !(0.0..self.length_m).contains(&self.launch_x_m) {
            return Err("The launch must lie on the board.".to_owned());
        }
        Ok(())
    }

    /// The board with copper traces spanning `traces_y` (each `(y0, y1)`), a launch source
    /// across the substrate under each, and a voltage probe across the substrate at each
    /// `probes_y` on the probe plane.
    fn scene(
        &self,
        traces_y: &[(&str, (f64, f64))],
        probes_y: &[(&str, f64)],
    ) -> MicrostripPairGeometry {
        let (lx, ly) = (self.length_m, self.width_m);
        let (h, t) = (self.substrate_height_m, self.metal_thickness_m);
        let metal = conductor(self.conductor_sigma);
        let mut scene = ContinuousScene::new();
        let id = scene.add(metal.clone(), Shape::cuboid([0.0, 0.0, -t], [lx, ly, 0.0]));
        scene.label(id, "ground");
        let id = scene.add(
            substrate(self.substrate_epsilon_r),
            Shape::cuboid([0.0; 3], [lx, ly, h]),
        );
        scene.label(id, "substrate");
        let x = self.launch_x_m;
        let mut launches = Vec::with_capacity(traces_y.len());
        let traces: Vec<(f64, f64)> = traces_y.iter().map(|&(_, y)| y).collect();
        for &(label, (y0, y1)) in traces_y {
            let id = scene.add(metal.clone(), Shape::cuboid([0.0, y0, h], [lx, y1, h + t]));
            scene.label(id, label);
            let src = scene.add_source(Aabb::cuboid([x, y0, 0.0], [x, y1, h]), Axis3D::Z);
            scene.label(src, format!("{label}_launch"));
            launches.push(src);
        }
        let px = self.probe_x_m();
        let probes = probes_y
            .iter()
            .map(|&(label, y)| {
                let id = scene.add_probe(
                    Aabb::cuboid([px, y, 0.0], [px, y, h]),
                    Measure::Voltage(Axis3D::Z),
                );
                scene.label(id, label);
                id
            })
            .collect();
        MicrostripPairGeometry {
            scene,
            launches,
            probes,
            traces_y: traces,
        }
    }

    /// `resolution_m` cells at the traces spanning `traces_y` and graded cells elsewhere
    /// ([`line_mesher`]), PML on every face (absorbing for the line's effective permittivity)
    /// and air padding only in `z`. The pulse reaches 20 cells per wavelength at
    /// `resolution_m` in the substrate.
    pub fn mesher(&self, traces_y: &[(f64, f64)]) -> Mesher {
        let er = self.substrate_epsilon_r;
        let f_max = C0_SI / (20.0 * f64::from(er).sqrt() * self.resolution_m);
        let [px, py, pz] = self.pml_cells;
        let features = LineFeatures {
            stack_z: (-self.metal_thickness_m, self.substrate_height_m + self.metal_thickness_m),
            traces_y,
            along_x: &[self.launch_x_m],
            reach_m: self.substrate_height_m,
        };
        line_mesher(f_max, er, self.resolution_m, &features)
            .pml_axis(Axis3D::X, px)
            .pml_axis(Axis3D::Y, py)
            .pml_axis(Axis3D::Z, pz)
            .padding_axis(Axis3D::Z, self.air_below_m, self.air_above_m)
            .pml_settings(PmlConfig {
                epsilon_r_eff: 0.5 * (er + 1.0),
                ..PmlConfig::default()
            })
    }

    fn compile(
        &self,
        geom: MicrostripPairGeometry,
    ) -> Result<(MicrostripPairGeometry, DiscreteScene, MeshReport), String> {
        let (discrete, report) = self.mesher(&geom.traces_y).mesh(&geom.scene)?;
        Ok((geom, discrete, report))
    }
}

/// A microstrip setup declared in metres, with the ids of its launches and probes.
pub struct MicrostripPairGeometry {
    pub scene: ContinuousScene,
    /// One `Z`-directed launch under each trace.
    pub launches: Vec<SourceId>,
    /// Voltages across the substrate on the probe plane.
    pub probes: Vec<ProbeId>,
    /// Each trace's `y` span.
    pub traces_y: Vec<(f64, f64)>,
}

/// A single copper microstrip centred across a [`MicrostripBoard`].
#[derive(Clone, Debug, PartialEq)]
pub struct SingleEndedPairConfig {
    pub board: MicrostripBoard,
    pub trace_width_m: f64,
    pub source_amplitude: f32,
}

impl Default for SingleEndedPairConfig {
    fn default() -> Self {
        Self {
            board: MicrostripBoard::default(),
            trace_width_m: 0.8e-3,
            source_amplitude: 1.0,
        }
    }
}

impl SingleEndedPairConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.trace_width_m.is_finite() || self.trace_width_m <= 0.0 {
            return Err("Trace width must be positive.".to_owned());
        }
        if !self.source_amplitude.is_finite() {
            return Err("Source amplitude must be finite.".to_owned());
        }
        self.board.validate(self.trace_width_m)
    }

    /// The board with the trace, its launch, and two voltage probes: under the trace, and one
    /// cell in from the board's `-y` edge.
    pub fn geometry(&self) -> Result<MicrostripPairGeometry, String> {
        self.validate()?;
        let yc = 0.5 * self.board.width_m;
        let w = self.trace_width_m;
        Ok(self.board.scene(
            &[("trace", (yc - 0.5 * w, yc + 0.5 * w))],
            &[
                ("vz_under_trace", yc),
                ("vz_off_trace", self.board.resolution_m),
            ],
        ))
    }

    /// The geometry, meshed.
    pub fn compile(
        &self,
    ) -> Result<(MicrostripPairGeometry, DiscreteScene, MeshReport), String> {
        self.board.compile(self.geometry()?)
    }
}

/// Two copper microstrips `trace_gap_m` apart, centred across a [`MicrostripBoard`].
#[derive(Clone, Debug, PartialEq)]
pub struct DifferentialPairConfig {
    pub board: MicrostripBoard,
    pub trace_width_m: f64,
    pub trace_gap_m: f64,
    pub source_amplitude: f32,
}

impl Default for DifferentialPairConfig {
    fn default() -> Self {
        Self {
            board: MicrostripBoard::default(),
            trace_width_m: 0.8e-3,
            trace_gap_m: 0.8e-3,
            source_amplitude: 1.0,
        }
    }
}

impl DifferentialPairConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.trace_width_m.is_finite() || self.trace_width_m <= 0.0 {
            return Err("Trace width must be positive.".to_owned());
        }
        if !self.trace_gap_m.is_finite() || self.trace_gap_m <= 0.0 {
            return Err("Trace gap must be positive so the traces stay separated.".to_owned());
        }
        if !self.source_amplitude.is_finite() {
            return Err("Source amplitude must be finite.".to_owned());
        }
        self.board
            .validate(2.0 * self.trace_width_m + self.trace_gap_m)
    }

    /// The `(y0, y1)` extents of the `+` and `-` traces, mirrored about the board's centre.
    pub fn trace_y_m(&self) -> [(f64, f64); 2] {
        let yc = 0.5 * self.board.width_m;
        let (w, g) = (self.trace_width_m, self.trace_gap_m);
        [(yc + 0.5 * g, yc + 0.5 * g + w), (yc - 0.5 * g - w, yc - 0.5 * g)]
    }

    /// The board with both traces, a launch under each (`+` first), and voltage probes under the
    /// `+` trace, under the `-` trace and on the symmetry plane.
    pub fn geometry(&self) -> Result<MicrostripPairGeometry, String> {
        self.validate()?;
        let [pos, neg] = self.trace_y_m();
        let mid = |(y0, y1): (f64, f64)| 0.5 * (y0 + y1);
        Ok(self.board.scene(
            &[("trace_pos", pos), ("trace_neg", neg)],
            &[
                ("vz_pos", mid(pos)),
                ("vz_neg", mid(neg)),
                ("vz_mid", 0.5 * self.board.width_m),
            ],
        ))
    }

    /// The geometry, meshed.
    pub fn compile(
        &self,
    ) -> Result<(MicrostripPairGeometry, DiscreteScene, MeshReport), String> {
        self.board.compile(self.geometry()?)
    }
}

fn validate_common(
    size: Vector3<usize>,
    spacing: Vector3<f32>,
    pml: &PmlConfig,
) -> Result<(), String> {
    if size.x < 4 || size.y < 4 || size.z < 4 {
        return Err("Grid dimensions (Nx, Ny, Nz) must each be at least 4.".to_owned());
    }
    if !spacing.x.is_finite()
        || spacing.x <= 0.0
        || !spacing.y.is_finite()
        || spacing.y <= 0.0
        || !spacing.z.is_finite()
        || spacing.z <= 0.0
    {
        return Err("Cell spacing (dx, dy, dz) must be finite and > 0.".to_owned());
    }
    if pml.thickness.x.neg + pml.thickness.x.pos >= size.x {
        return Err("X CPML thickness must leave at least 1 interior cell.".to_owned());
    }
    if pml.thickness.y.neg + pml.thickness.y.pos >= size.y {
        return Err("Y CPML thickness must leave at least 1 interior cell.".to_owned());
    }
    if pml.thickness.z.neg + pml.thickness.z.pos >= size.z {
        return Err("Z CPML thickness must leave at least 1 interior cell.".to_owned());
    }
    if pml.kappa_max < 1.0 || !pml.kappa_max.is_finite() {
        return Err("CPML kappa_max must be >= 1.0.".to_owned());
    }
    if pml.epsilon_r_eff <= 0.0 || !pml.epsilon_r_eff.is_finite() {
        return Err("CPML epsilon_r_eff must be > 0.".to_owned());
    }
    Ok(())
}

impl DipoleConfig {
    pub fn validate(&self) -> Result<(), String> {
        validate_common(self.size, self.cell_spacing, &self.pml)?;
        if !self.source_amplitude.is_finite() {
            return Err("Dipole source amplitude must be finite.".to_owned());
        }
        if self.source_length == 0 {
            return Err("Dipole source length must be >= 1.".to_owned());
        }
        let axis_len = match self.source_direction {
            Axis3D::X => self.size.x,
            Axis3D::Y => self.size.y,
            Axis3D::Z => self.size.z,
        };
        if self.source_length > axis_len {
            return Err(format!(
                "Dipole source length ({}) exceeds {:?} grid size ({axis_len}).",
                self.source_length, self.source_direction
            ));
        }
        Ok(())
    }
}

/// Builds a pure-CPU free-space [`DiscreteScene`] and centered dipole [`SourceSpec`].
pub fn create_dipole(config: &DipoleConfig) -> Result<(DiscreteScene, Vec<SourceSpec>), String> {
    config.validate()?;
    let mut setup = DiscreteScene::uniform(config.size, config.cell_spacing)?;
    setup.pml = config.pml.clone();

    let (src_size, src_offset) = match config.source_direction {
        Axis3D::X => (
            Vector3::new(config.source_length as u32, 1, 1),
            Vector3::new(
                ((config.size.x - config.source_length) / 2) as u32,
                (config.size.y / 2) as u32,
                (config.size.z / 2) as u32,
            ),
        ),
        Axis3D::Y => (
            Vector3::new(1, config.source_length as u32, 1),
            Vector3::new(
                (config.size.x / 2) as u32,
                ((config.size.y - config.source_length) / 2) as u32,
                (config.size.z / 2) as u32,
            ),
        ),
        Axis3D::Z => (
            Vector3::new(1, 1, config.source_length as u32),
            Vector3::new(
                (config.size.x / 2) as u32,
                (config.size.y / 2) as u32,
                ((config.size.z - config.source_length) / 2) as u32,
            ),
        ),
    };

    let source = SourceSpec::new(
        "dipole_source",
        src_offset,
        src_size,
        config.source_direction,
        config.source_amplitude,
    );
    Ok((setup, vec![source]))
}
