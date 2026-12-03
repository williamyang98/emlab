use std::ops::Range;
use cgmath::Vector3;
use ndarray::s;
use gpu_common::primitives::Axis3D;
use crate::{
    cpml::{PmlConfig, PmlFaceThickness},
    runner::{CurrentSource, GpuCurrentSource, Setup},
};

pub const AIR_EPSILON_R: f32 = 1.0;
pub const FR4_EPSILON_R: f32 = 4.4;
pub const VACUUM_MU_R: f32 = 1.0;
pub const COPPER_SIGMA: f32 = 5.8e7;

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

/// Builds a free-space grid with a centered dipole current source.
pub fn create_dipole(device: wgpu::Device, config: &DipoleConfig) -> Setup {
    assert!(config.source_length > 0, "source_length must be > 0");
    let mut setup = Setup::new(device.clone(), config.size);
    setup.grid.init_uniform_empty(config.cell_spacing);
    setup.grid.pml = config.pml.clone();

    let (src_size, src_offset) = match config.source_direction {
        Axis3D::X => {
            assert!(config.source_length <= config.size.x, "source_length exceeds size.x");
            (
                Vector3::new(config.source_length as u32, 1, 1),
                Vector3::new(
                    ((config.size.x - config.source_length) / 2) as u32,
                    (config.size.y / 2) as u32,
                    (config.size.z / 2) as u32,
                ),
            )
        }
        Axis3D::Y => {
            assert!(config.source_length <= config.size.y, "source_length exceeds size.y");
            (
                Vector3::new(1, config.source_length as u32, 1),
                Vector3::new(
                    (config.size.x / 2) as u32,
                    ((config.size.y - config.source_length) / 2) as u32,
                    (config.size.z / 2) as u32,
                ),
            )
        }
        Axis3D::Z => {
            assert!(config.source_length <= config.size.z, "source_length exceeds size.z");
            (
                Vector3::new(1, 1, config.source_length as u32),
                Vector3::new(
                    (config.size.x / 2) as u32,
                    (config.size.y / 2) as u32,
                    ((config.size.z - config.source_length) / 2) as u32,
                ),
            )
        }
    };

    let mut source = GpuCurrentSource::new(device, Some("dipole_source"));
    source.cpu = CurrentSource {
        offset: src_offset,
        size: src_size,
        direction: config.source_direction,
        value: config.source_amplitude,
    };
    setup.sources.push(source);
    setup
}

/// Builds a single-ended microstrip transmission line: a conductive signal trace over a dielectric
/// substrate and full-width ground return plane, excited by a vertical port across the substrate.
pub fn create_single_ended_pair(device: wgpu::Device, config: &SingleEndedPairConfig) -> Setup {
    assert!(config.metal_thickness > 0, "metal_thickness must be > 0");
    assert!(config.substrate_thickness > 0, "substrate_thickness must be > 0");
    assert!(config.trace_width > 0, "trace_width must be > 0");
    assert!(config.substrate_epsilon_r >= 1.0, "substrate_epsilon_r must be >= 1.0");
    assert!(config.conductor_sigma > 0.0, "conductor_sigma must be > 0.0");

    let gnd_z = config.ground_z_range();
    let sub_z = config.substrate_z_range();
    let trace_z = config.trace_z_range();
    let trace_y = config.trace_y_range();
    let port_x = config.port_x();

    assert!(
        trace_z.end <= config.size.z.saturating_sub(config.pml.thickness.z.pos),
        "microstrip stack ({}..{}) must fit inside z interior (..{})",
        gnd_z.start,
        trace_z.end,
        config.size.z.saturating_sub(config.pml.thickness.z.pos),
    );
    assert!(
        trace_y.start >= config.pml.thickness.y.neg
            && trace_y.end <= config.size.y.saturating_sub(config.pml.thickness.y.pos),
        "signal trace y range ({}..{}) must fit inside y interior ({}..{})",
        trace_y.start,
        trace_y.end,
        config.pml.thickness.y.neg,
        config.size.y.saturating_sub(config.pml.thickness.y.pos),
    );
    assert!(
        port_x < config.size.x.saturating_sub(config.pml.thickness.x.pos),
        "port_x ({port_x}) must lie inside x interior",
    );

    let mut setup = Setup::new(device.clone(), config.size);
    setup.grid.init_uniform_empty(config.cell_spacing);
    setup.grid.pml = config.pml.clone();

    // Ground plane and substrate span the full XY cross-section so they terminate cleanly in CPML.
    setup.grid.sigma_k.cpu.slice_mut(s![gnd_z.clone(), .., ..]).fill(config.conductor_sigma);
    setup.grid.epsilon_r.cpu.slice_mut(s![sub_z.clone(), .., ..]).fill(config.substrate_epsilon_r);
    // Signal trace runs along X into both -x and +x CPMLs for matched termination.
    setup.grid.sigma_k.cpu.slice_mut(s![trace_z.clone(), trace_y.clone(), ..]).fill(config.conductor_sigma);

    // Vertical launch port between ground plane and signal trace spanning all trace Vz edges.
    let mut source = GpuCurrentSource::new(device, Some("single_ended_port"));
    source.cpu = CurrentSource {
        offset: Vector3::new(port_x as u32, trace_y.start as u32, sub_z.start as u32),
        size: Vector3::new(1, (config.trace_width + 1) as u32, config.substrate_thickness as u32),
        direction: Axis3D::Z,
        value: config.source_amplitude,
    };
    setup.sources.push(source);
    setup
}

/// Builds a coupled differential microstrip pair: two parallel signal traces over a shared
/// dielectric substrate and ground plane, driven by equal-and-opposite vertical launch ports.
pub fn create_differential_pair(device: wgpu::Device, config: &DifferentialPairConfig) -> Setup {
    assert!(config.metal_thickness > 0, "metal_thickness must be > 0");
    assert!(config.substrate_thickness > 0, "substrate_thickness must be > 0");
    assert!(config.trace_width > 0, "trace_width must be > 0");
    assert!(config.trace_gap > 0, "trace_gap must be > 0 so traces remain separated");
    assert!(config.substrate_epsilon_r >= 1.0, "substrate_epsilon_r must be >= 1.0");
    assert!(config.conductor_sigma > 0.0, "conductor_sigma must be > 0.0");

    let pair_span = 2 * config.trace_width + config.trace_gap;
    assert!(pair_span <= config.size.y, "differential pair span ({pair_span}) exceeds size.y");

    let gnd_z = config.ground_z_range();
    let sub_z = config.substrate_z_range();
    let trace_z = config.trace_z_range();
    let neg_y = config.neg_trace_y_range();
    let pos_y = config.pos_trace_y_range();
    let port_x = config.port_x();

    assert!(
        trace_z.end <= config.size.z.saturating_sub(config.pml.thickness.z.pos),
        "microstrip stack ({}..{}) must fit inside z interior (..{})",
        gnd_z.start,
        trace_z.end,
        config.size.z.saturating_sub(config.pml.thickness.z.pos),
    );
    assert!(
        neg_y.start >= config.pml.thickness.y.neg
            && pos_y.end <= config.size.y.saturating_sub(config.pml.thickness.y.pos),
        "differential pair y span ({}..{}) must fit inside y interior ({}..{})",
        neg_y.start,
        pos_y.end,
        config.pml.thickness.y.neg,
        config.size.y.saturating_sub(config.pml.thickness.y.pos),
    );
    assert!(
        port_x < config.size.x.saturating_sub(config.pml.thickness.x.pos),
        "port_x ({port_x}) must lie inside x interior",
    );

    let mut setup = Setup::new(device.clone(), config.size);
    setup.grid.init_uniform_empty(config.cell_spacing);
    setup.grid.pml = config.pml.clone();

    setup.grid.sigma_k.cpu.slice_mut(s![gnd_z.clone(), .., ..]).fill(config.conductor_sigma);
    setup.grid.epsilon_r.cpu.slice_mut(s![sub_z.clone(), .., ..]).fill(config.substrate_epsilon_r);
    setup.grid.sigma_k.cpu.slice_mut(s![trace_z.clone(), neg_y.clone(), ..]).fill(config.conductor_sigma);
    setup.grid.sigma_k.cpu.slice_mut(s![trace_z.clone(), pos_y.clone(), ..]).fill(config.conductor_sigma);

    let mut source_pos = GpuCurrentSource::new(device.clone(), Some("differential_port_pos"));
    source_pos.cpu = CurrentSource {
        offset: Vector3::new(port_x as u32, pos_y.start as u32, sub_z.start as u32),
        size: Vector3::new(1, (config.trace_width + 1) as u32, config.substrate_thickness as u32),
        direction: Axis3D::Z,
        value: config.source_amplitude,
    };

    let mut source_neg = GpuCurrentSource::new(device, Some("differential_port_neg"));
    source_neg.cpu = CurrentSource {
        offset: Vector3::new(port_x as u32, neg_y.start as u32, sub_z.start as u32),
        size: Vector3::new(1, (config.trace_width + 1) as u32, config.substrate_thickness as u32),
        direction: Axis3D::Z,
        value: -config.source_amplitude,
    };

    setup.sources.push(source_pos);
    setup.sources.push(source_neg);
    setup
}
