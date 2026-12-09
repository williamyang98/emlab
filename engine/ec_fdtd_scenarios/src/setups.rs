//! Reusable pure-CPU test setup builders (`DipoleConfig`, `SingleEndedPairConfig`,
//! `DifferentialPairConfig`) returning `(DiscreteScene, Vec<SourceSpec>)` with no GPU device
//! dependency.

use std::ops::Range;

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::{PmlConfig, PmlFaceThickness},
    runner::{DiscreteScene, SourceSpec},
};
use gpu_common::primitives::Axis3D;

use crate::uniform_scene::{UniformScene, conductor, substrate};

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

/// Parameters for a single-ended microstrip transmission line (signal trace over a ground return plane)
/// running along the X axis and stacked along the Z axis.
#[derive(Clone, Debug, PartialEq)]
pub struct SingleEndedPairConfig {
    pub size: Vector3<usize>,
    pub cell_spacing: Vector3<f32>,
    pub pml: PmlConfig,
    /// Air cells between the `-z` PML interface and the bottom of the ground plane.
    pub bottom_air_cells: usize,
    pub metal_thickness: usize,
    pub substrate_thickness: usize,
    pub trace_width: usize,
    /// Offset in cells past the `-x` PML interface where the excitation port is placed.
    pub port_margin_x: usize,
    pub substrate_epsilon_r: f32,
    pub conductor_sigma: f32,
    pub source_amplitude: f32,
}

impl Default for SingleEndedPairConfig {
    fn default() -> Self {
        let mut pml = PmlConfig::uniform(12);
        pml.thickness.z = PmlFaceThickness::uniform(6);
        pml.epsilon_r_eff = 0.5 * (FR4_EPSILON_R + 1.0);
        Self {
            size: Vector3::new(256, 128, 32),
            cell_spacing: Vector3::new(0.2e-3, 0.2e-3, 0.2e-3),
            pml,
            bottom_air_cells: 2,
            metal_thickness: 1,
            substrate_thickness: 4,
            trace_width: 4,
            port_margin_x: 4,
            substrate_epsilon_r: FR4_EPSILON_R,
            conductor_sigma: COPPER_SIGMA,
            source_amplitude: 1.0,
        }
    }
}

impl SingleEndedPairConfig {
    pub fn ground_z_range(&self) -> Range<usize> {
        let start = self.pml.thickness.z.neg + self.bottom_air_cells;
        start..(start + self.metal_thickness)
    }

    pub fn substrate_z_range(&self) -> Range<usize> {
        let start = self.ground_z_range().end;
        start..(start + self.substrate_thickness)
    }

    pub fn trace_z_range(&self) -> Range<usize> {
        let start = self.substrate_z_range().end;
        start..(start + self.metal_thickness)
    }

    pub fn trace_y_range(&self) -> Range<usize> {
        let start = (self.size.y - self.trace_width) / 2;
        start..(start + self.trace_width)
    }

    pub fn port_x(&self) -> usize {
        self.pml.thickness.x.neg + self.port_margin_x
    }
}

/// Parameters for a differential microstrip pair (two coupled signal traces over a shared ground plane)
/// running along the X axis and stacked along the Z axis, driven with opposite-polarity sources.
#[derive(Clone, Debug, PartialEq)]
pub struct DifferentialPairConfig {
    pub size: Vector3<usize>,
    pub cell_spacing: Vector3<f32>,
    pub pml: PmlConfig,
    /// Air cells between the `-z` PML interface and the bottom of the ground plane.
    pub bottom_air_cells: usize,
    pub metal_thickness: usize,
    pub substrate_thickness: usize,
    pub trace_width: usize,
    /// Gap in cells separating the two signal traces along Y.
    pub trace_gap: usize,
    /// Offset in cells past the `-x` PML interface where the differential launch ports are placed.
    pub port_margin_x: usize,
    pub substrate_epsilon_r: f32,
    pub conductor_sigma: f32,
    pub source_amplitude: f32,
}

impl Default for DifferentialPairConfig {
    fn default() -> Self {
        let mut pml = PmlConfig::uniform(12);
        pml.thickness.z = PmlFaceThickness::uniform(6);
        pml.epsilon_r_eff = 0.5 * (FR4_EPSILON_R + 1.0);
        Self {
            size: Vector3::new(256, 128, 32),
            cell_spacing: Vector3::new(0.2e-3, 0.2e-3, 0.2e-3),
            pml,
            bottom_air_cells: 2,
            metal_thickness: 1,
            substrate_thickness: 4,
            trace_width: 4,
            trace_gap: 4,
            port_margin_x: 4,
            substrate_epsilon_r: FR4_EPSILON_R,
            conductor_sigma: COPPER_SIGMA,
            source_amplitude: 1.0,
        }
    }
}

impl DifferentialPairConfig {
    pub fn ground_z_range(&self) -> Range<usize> {
        let start = self.pml.thickness.z.neg + self.bottom_air_cells;
        start..(start + self.metal_thickness)
    }

    pub fn substrate_z_range(&self) -> Range<usize> {
        let start = self.ground_z_range().end;
        start..(start + self.substrate_thickness)
    }

    pub fn trace_z_range(&self) -> Range<usize> {
        let start = self.substrate_z_range().end;
        start..(start + self.metal_thickness)
    }

    pub fn neg_trace_y_range(&self) -> Range<usize> {
        let pair_span = 2 * self.trace_width + self.trace_gap;
        let start = (self.size.y - pair_span) / 2;
        start..(start + self.trace_width)
    }

    pub fn pos_trace_y_range(&self) -> Range<usize> {
        let start = self.neg_trace_y_range().end + self.trace_gap;
        start..(start + self.trace_width)
    }

    pub fn port_x(&self) -> usize {
        self.pml.thickness.x.neg + self.port_margin_x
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

impl SingleEndedPairConfig {
    pub fn validate(&self) -> Result<(), String> {
        validate_common(self.size, self.cell_spacing, &self.pml)?;
        if self.metal_thickness == 0 || self.substrate_thickness == 0 || self.trace_width == 0 {
            return Err(
                "Metal thickness, substrate thickness, and trace width must be >= 1.".to_owned(),
            );
        }
        if self.substrate_epsilon_r < 1.0 || !self.substrate_epsilon_r.is_finite() {
            return Err("Substrate epsilon_r must be >= 1.0.".to_owned());
        }
        if self.conductor_sigma <= 0.0 || !self.conductor_sigma.is_finite() {
            return Err("Conductor sigma must be > 0.".to_owned());
        }
        if !self.source_amplitude.is_finite() {
            return Err("Source amplitude must be finite.".to_owned());
        }
        if self.trace_width > self.size.y {
            return Err(format!(
                "Trace width ({}) exceeds Ny ({}).",
                self.trace_width, self.size.y
            ));
        }
        let trace_z = self.trace_z_range();
        let z_interior_end = self.size.z.saturating_sub(self.pml.thickness.z.pos);
        if trace_z.end > z_interior_end {
            return Err(format!(
                "Vertical stack ends at z={} but +z PML starts at z={z_interior_end}.",
                trace_z.end
            ));
        }
        let trace_y = self.trace_y_range();
        let y_interior_end = self.size.y.saturating_sub(self.pml.thickness.y.pos);
        if trace_y.start < self.pml.thickness.y.neg || trace_y.end > y_interior_end {
            return Err(format!(
                "Trace Y range ({}..{}) overlaps Y CPML ({}..{y_interior_end}).",
                trace_y.start, trace_y.end, self.pml.thickness.y.neg
            ));
        }
        let x_interior_end = self.size.x.saturating_sub(self.pml.thickness.x.pos);
        if self.port_x() >= x_interior_end {
            return Err(format!(
                "Launch port x={} must be < +x PML start ({x_interior_end}).",
                self.port_x()
            ));
        }
        Ok(())
    }
}

/// The single-ended microstrip as a [`UniformScene`]: a volumetric ground, a full-width
/// substrate and a volumetric trace, on the config's uniform grid.
pub fn single_ended_scene(config: &SingleEndedPairConfig) -> Result<UniformScene, String> {
    config.validate()?;
    let n = config.size;
    let mut u = UniformScene::new(n, config.cell_spacing, config.pml.clone())?;
    let metal = conductor(config.conductor_sigma);
    let ground = u.cells(0..n.x, 0..n.y, config.ground_z_range());
    let sub = u.cells(0..n.x, 0..n.y, config.substrate_z_range());
    let trace = u.cells(0..n.x, config.trace_y_range(), config.trace_z_range());
    let id = u.scene.add(metal.clone(), ground);
    u.scene.label(id, "ground");
    let id = u.scene.add(substrate(config.substrate_epsilon_r), sub);
    u.scene.label(id, "substrate");
    let id = u.scene.add(metal, trace);
    u.scene.label(id, "trace");
    Ok(u)
}

/// Builds a pure-CPU single-ended microstrip [`DiscreteScene`] and launch port [`SourceSpec`].
pub fn create_single_ended_pair(
    config: &SingleEndedPairConfig,
) -> Result<(DiscreteScene, Vec<SourceSpec>), String> {
    let (setup, _) = single_ended_scene(config)?.mesh()?;
    let sub_z = config.substrate_z_range();
    let trace_y = config.trace_y_range();
    let port_x = config.port_x();

    let source = SourceSpec::new(
        "single_ended_port",
        Vector3::new(port_x as u32, trace_y.start as u32, sub_z.start as u32),
        Vector3::new(
            1,
            (config.trace_width + 1) as u32,
            config.substrate_thickness as u32,
        ),
        Axis3D::Z,
        config.source_amplitude,
    );
    Ok((setup, vec![source]))
}

impl DifferentialPairConfig {
    pub fn validate(&self) -> Result<(), String> {
        validate_common(self.size, self.cell_spacing, &self.pml)?;
        if self.metal_thickness == 0 || self.substrate_thickness == 0 || self.trace_width == 0 {
            return Err(
                "Metal thickness, substrate thickness, and trace width must be >= 1.".to_owned(),
            );
        }
        if self.trace_gap == 0 {
            return Err("Trace gap must be >= 1 cell so traces stay separated.".to_owned());
        }
        if self.substrate_epsilon_r < 1.0 || !self.substrate_epsilon_r.is_finite() {
            return Err("Substrate epsilon_r must be >= 1.0.".to_owned());
        }
        if self.conductor_sigma <= 0.0 || !self.conductor_sigma.is_finite() {
            return Err("Conductor sigma must be > 0.".to_owned());
        }
        if !self.source_amplitude.is_finite() {
            return Err("Source amplitude must be finite.".to_owned());
        }
        let pair_span = 2 * self.trace_width + self.trace_gap;
        if pair_span > self.size.y {
            return Err(format!("Pair span ({pair_span}) exceeds Ny ({}).", self.size.y));
        }
        let trace_z = self.trace_z_range();
        let z_interior_end = self.size.z.saturating_sub(self.pml.thickness.z.pos);
        if trace_z.end > z_interior_end {
            return Err(format!(
                "Vertical stack ends at z={} but +z PML starts at z={z_interior_end}.",
                trace_z.end
            ));
        }
        let neg_y = self.neg_trace_y_range();
        let pos_y = self.pos_trace_y_range();
        let y_interior_end = self.size.y.saturating_sub(self.pml.thickness.y.pos);
        if neg_y.start < self.pml.thickness.y.neg || pos_y.end > y_interior_end {
            return Err(format!(
                "Differential pair Y span ({}..{}) overlaps Y CPML ({}..{y_interior_end}).",
                neg_y.start, pos_y.end, self.pml.thickness.y.neg
            ));
        }
        let x_interior_end = self.size.x.saturating_sub(self.pml.thickness.x.pos);
        if self.port_x() >= x_interior_end {
            return Err(format!(
                "Launch port x={} must be < +x PML start ({x_interior_end}).",
                self.port_x()
            ));
        }
        Ok(())
    }
}

/// The coupled differential microstrip as a [`UniformScene`]: a volumetric ground, a full-width
/// substrate and two volumetric traces, on the config's uniform grid.
pub fn differential_scene(config: &DifferentialPairConfig) -> Result<UniformScene, String> {
    config.validate()?;
    let n = config.size;
    let mut u = UniformScene::new(n, config.cell_spacing, config.pml.clone())?;
    let metal = conductor(config.conductor_sigma);
    let tz = config.trace_z_range();
    let ground = u.cells(0..n.x, 0..n.y, config.ground_z_range());
    let sub = u.cells(0..n.x, 0..n.y, config.substrate_z_range());
    let neg = u.cells(0..n.x, config.neg_trace_y_range(), tz.clone());
    let pos = u.cells(0..n.x, config.pos_trace_y_range(), tz);
    let id = u.scene.add(metal.clone(), ground);
    u.scene.label(id, "ground");
    let id = u.scene.add(substrate(config.substrate_epsilon_r), sub);
    u.scene.label(id, "substrate");
    let id = u.scene.add(metal.clone(), neg);
    u.scene.label(id, "trace_neg");
    let id = u.scene.add(metal, pos);
    u.scene.label(id, "trace_pos");
    Ok(u)
}

/// Builds a pure-CPU coupled differential microstrip [`DiscreteScene`] and opposite-polarity
/// [`SourceSpec`]s.
pub fn create_differential_pair(
    config: &DifferentialPairConfig,
) -> Result<(DiscreteScene, Vec<SourceSpec>), String> {
    let (setup, _) = differential_scene(config)?.mesh()?;
    let sub_z = config.substrate_z_range();
    let neg_y = config.neg_trace_y_range();
    let pos_y = config.pos_trace_y_range();
    let port_x = config.port_x();

    let source_pos = SourceSpec::new(
        "differential_port_pos",
        Vector3::new(port_x as u32, pos_y.start as u32, sub_z.start as u32),
        Vector3::new(
            1,
            (config.trace_width + 1) as u32,
            config.substrate_thickness as u32,
        ),
        Axis3D::Z,
        config.source_amplitude,
    );

    let source_neg = SourceSpec::new(
        "differential_port_neg",
        Vector3::new(port_x as u32, neg_y.start as u32, sub_z.start as u32),
        Vector3::new(
            1,
            (config.trace_width + 1) as u32,
            config.substrate_thickness as u32,
        ),
        Axis3D::Z,
        -config.source_amplitude,
    );

    Ok((setup, vec![source_pos, source_neg]))
}
