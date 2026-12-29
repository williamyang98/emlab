use gpu_common::memory::TrackedDevice as _;
use cgmath::Vector3;
use gpu_common::{
    GpuError, GpuStream,
    ndgpuarray::{GpuBufferBinding, GpuVector3Ref, NdGpuArray},
    primitives::{AsNdArrayShape, Axis3D, HasAxis3D},
};
use ndarray::{Array1, Array3};
use rf_math::CopperSurface;

use crate::{
    cpml::{EPSILON_0, PmlConfig},
    copper_loss::{CopperLoss, changed_faces, copper_faces},
    cut_copper::CutCopper,
    dielectric_loss::DielectricLoss,
    error::{FdtdError, FdtdResult},
    features::{
        FarFieldId, LinePortId, LinePortSpec, LumpedPortSpec, PortId, ProbeId, ScaledProbeSpec,
        SourceId, next_id,
    },
    grid::{AIR_EPSILON_R, DEFAULT_COURANT_NUMBER, Grid, RlcBuffers, VACUUM_MU_R},
    lumped::{CompiledLumpedData, LumpedElement, LumpedInductorGpuState, LumpedKind, PecSheet, voltage_edge_shape},
    shaders::{
        kernel_apply_current_source::{
            I_SOURCE_BYTE_OFFSET, KernelApplyCurrentSource, Params as ParamsCurrentSource,
        },
        kernel_apply_cut_faces::{FaceChange, KernelApplyCutFaces, Params as ParamsCutFaces},
        kernel_copper_loss::KernelCopperLoss,
        kernel_apply_edge_overrides::{KernelApplyEdgeOverrides, Params as ParamsEdgeOverrides},
        kernel_bake_alpha_beta::{KernelBakeAlphaBeta, Params as ParamsBakeAlphaBeta},
        kernel_bake_phi::{KernelBakePhi, Params as ParamsBakePhi},
        kernel_bake_rlc::{KernelBakeRlc, Params as ParamsBakeRlc},
        kernel_extract_subvolume::KernelExtractSubvolume,
        kernel_lumped_inductor::KernelLumpedInductor,
        kernel_update_current::{KernelUpdateCurrent, Params as ParamsUpdateCurrent},
        kernel_update_voltage::{KernelUpdateVoltage, Params as ParamsUpdateVoltage},
        kernel_write_subvolume::KernelWriteSubvolume,
    },
    ntff::NtffProbeSpec,
    scene::validate_loss_tangent,
    simulation::Simulation,
};

pub const MAX_INDUCTANCE: f32 = 1e10;
pub const MAX_RESISTANCE: f32 = 1e10;

/// Descriptor for an external Yee-edge current source attached dynamically to a [`Simulation`].
#[derive(Clone, Debug, PartialEq)]
pub struct SourceSpec {
    pub label: String,
    pub offset: Vector3<u32>,
    pub size: Vector3<u32>,
    pub direction: Axis3D,
    pub value: f32,
}

impl SourceSpec {
    pub fn new(
        label: impl Into<String>,
        offset: Vector3<u32>,
        size: Vector3<u32>,
        direction: Axis3D,
        value: f32,
    ) -> Self {
        Self {
            label: label.into(),
            offset,
            size,
            direction,
            value,
        }
    }

    pub fn validate(&self, grid_size: Vector3<usize>) -> FdtdResult<()> {
        if self.size.x == 0 || self.size.y == 0 || self.size.z == 0 {
            return Err(FdtdError::InvalidSource(format!(
                "Source '{}' size must be >= 1 on every axis (got {:?})",
                self.label, self.size
            )));
        }
        if !self.value.is_finite() {
            return Err(FdtdError::InvalidSource(format!(
                "Source '{}' initial value must be finite (got {})",
                self.label, self.value
            )));
        }
        let field_size = voltage_edge_shape(grid_size, self.direction);
        let end = (self.offset + self.size).map(|v| v as usize);
        if end.x > field_size.x || end.y > field_size.y || end.z > field_size.z {
            return Err(FdtdError::InvalidSource(format!(
                "Source '{}' range ({}..{}, {}..{}, {}..{}) exceeds {:?} voltage shape {:?}",
                self.label,
                self.offset.x,
                end.x,
                self.offset.y,
                end.y,
                self.offset.z,
                end.z,
                self.direction,
                field_size
            )));
        }
        Ok(())
    }
}

/// Typed, cheaply copyable handle to a current source registered on a [`Simulation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SourceHandle(pub(crate) usize);

impl SourceHandle {
    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone)]
pub(crate) struct GpuCurrentSource {
    pub spec: SourceSpec,
    pub binding: GpuBufferBinding<ParamsCurrentSource>,
    pub bind_group: wgpu::BindGroup,
}

impl GpuCurrentSource {
    pub fn new(
        device: &wgpu::Device,
        engine: &Engine,
        grid: &Grid,
        stream: &GpuStream,
        spec: SourceSpec,
    ) -> FdtdResult<Self> {
        spec.validate(grid.size)?;
        let buffer_usages = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let mut binding = GpuBufferBinding::<ParamsCurrentSource>::new(
            device.clone(),
            Some(&format!("source:{}", spec.label)),
            Some(buffer_usages),
            None,
        );
        let voltage = grid.voltage.get_axis(spec.direction);
        let alpha_beta = grid.bake_alpha_beta.get_axis(spec.direction);
        let data_size = Vector3::from_ndarray_shape(&voltage.shape);
        binding.cpu.data_size_x = data_size.x as u32;
        binding.cpu.data_size_y = data_size.y as u32;
        binding.cpu.data_size_z = data_size.z as u32;
        binding.cpu.source_size_x = spec.size.x;
        binding.cpu.source_size_y = spec.size.y;
        binding.cpu.source_size_z = spec.size.z;
        binding.cpu.source_offset_x = spec.offset.x;
        binding.cpu.source_offset_y = spec.offset.y;
        binding.cpu.source_offset_z = spec.offset.z;
        binding.cpu.i_source = spec.value;
        binding.stage_write(stream)?;

        let bind_group = engine
            .kernel_apply_current_source
            .create_bind_group(voltage, alpha_beta, &binding);

        Ok(Self {
            spec,
            binding,
            bind_group,
        })
    }

    /// Stream-ordered 4-byte amplitude update (`i_source`) onto `stream` without flushing.
    pub fn stage_value(&mut self, stream: &GpuStream, value: f32) -> Result<(), GpuError> {
        self.spec.value = value;
        self.binding.cpu.i_source = value;
        stream.stage_pod(&self.binding.gpu.data, I_SOURCE_BYTE_OFFSET, &value)
    }
}

/// Pure-CPU geometry, grid spacing, CPML, material, PEC sheet, and lumped-element specification.
///
/// Holds no GPU resources and can be freely constructed, edited, cloned, and validated without a
/// GPU. Call [`DiscreteScene::bake_simulation`] with a [`GpuStream`] to allocate GPU buffers, bake
/// the equivalent-circuit coefficients (`R, C, L -> alpha, beta, phi`), and obtain a live
/// [`Simulation`].
#[derive(Clone, Debug)]
pub struct DiscreteScene {
    pub size: Vector3<usize>,
    pub grid_spacing: Vector3<Array1<f32>>,
    pub grid_lines: Vector3<Array1<f32>>,
    /// Cell-centered relative permittivity (`shape = [nz, ny, nx]`).
    pub epsilon_r: Array3<f32>,
    /// Cell-centered electrical conductivity in S/m (`shape = [nz, ny, nx]`).
    pub sigma_k: Array3<f32>,
    /// Cell-centered relative permeability (`shape = [nz, ny, nx]`).
    pub mu_r: Array3<f32>,
    /// Cell-centered loss tangent of the dielectric, at 10 GHz as `epsilon_r` (`shape = [nz, ny, nx]`). A scene in which
    /// it isn't 0 everywhere needs about a third more GPU memory.
    pub loss_tangent: Array3<f32>,
    pub pml: PmlConfig,
    /// Courant stability factor in `(0.0, 1.0]` used to compute `dt` from grid spacing.
    pub courant_number: f64,
    /// Physical timestep in seconds (`f64` for exact probe timestamps).
    pub dt: f64,
    pub pec_sheets: Vec<PecSheet>,
    pub lumped_elements: Vec<LumpedElement>,
    /// Edges and faces near copper that cuts cells. They replace what the sheets and the solid copper above make of them.
    pub cut_copper: CutCopper,
    /// What the sheets, the solid copper and the cut copper lose. Without, they are perfect.
    pub copper_surface: Option<CopperSurface>,
    /// Current sources, registered at bake in order; [`SourceId`] indexes this list.
    pub sources: Vec<SourceSpec>,
    /// Probes, registered at bake in order; [`ProbeId`] indexes this list.
    pub probes: Vec<ScaledProbeSpec>,
    /// Lumped ports (resistor + optional source + V/I probes); [`PortId`] indexes this list.
    pub ports: Vec<LumpedPortSpec>,
    /// NTFF Huygens boxes; [`FarFieldId`] indexes this list.
    pub far_fields: Vec<NtffProbeSpec>,
    /// Transmission-line measurement planes; [`LinePortId`] indexes this list.
    pub line_ports: Vec<LinePortSpec>,
}

impl DiscreteScene {
    /// Creates a pure-CPU air-filled setup with unit cell spacing `(1.0, 1.0, 1.0)` and
    /// auto-computed CFL timestep.
    pub fn new(size: Vector3<usize>) -> Self {
        let mut setup = Self {
            size,
            grid_spacing: Vector3::from_axes(|a| Array1::from_elem(*size.get_axis(a), 1.0)),
            grid_lines: Vector3::from_axes(|a| Array1::zeros(*size.get_axis(a) + 1)),
            epsilon_r: Array3::from_elem(size.into_ndarray_shape(), AIR_EPSILON_R),
            sigma_k: Array3::zeros(size.into_ndarray_shape()),
            mu_r: Array3::from_elem(size.into_ndarray_shape(), VACUUM_MU_R),
            loss_tangent: Array3::zeros(size.into_ndarray_shape()),
            pml: PmlConfig::disabled(),
            courant_number: DEFAULT_COURANT_NUMBER,
            dt: 0.0,
            pec_sheets: Vec::new(),
            lumped_elements: Vec::new(),
            cut_copper: CutCopper::default(),
            copper_surface: None,
            sources: Vec::new(),
            probes: Vec::new(),
            ports: Vec::new(),
            far_fields: Vec::new(),
            line_ports: Vec::new(),
        };
        setup.init_unit_empty();
        setup
    }

    /// Creates a pure-CPU air-filled setup with uniform cell spacing `spacing` (meters).
    pub fn uniform(size: Vector3<usize>, spacing: Vector3<f32>) -> FdtdResult<Self> {
        if size.x == 0 || size.y == 0 || size.z == 0 {
            return Err(FdtdError::InvalidGrid(format!(
                "Grid size must be >= 1 on every axis (got {size:?})"
            )));
        }
        if !spacing.x.is_finite()
            || spacing.x <= 0.0
            || !spacing.y.is_finite()
            || spacing.y <= 0.0
            || !spacing.z.is_finite()
            || spacing.z <= 0.0
        {
            return Err(FdtdError::InvalidGrid(format!(
                "Cell spacing must be finite and positive (got {spacing:?})"
            )));
        }
        let mut setup = Self::new(size);
        setup.init_uniform_empty(spacing);
        Ok(setup)
    }

    pub fn init_uniform_empty(&mut self, spacing: Vector3<f32>) {
        for axis in Axis3D::ALL {
            let s = *spacing.get_axis(axis);
            assert!(
                s > 0.0 && s.is_finite(),
                "spacing.{} must be finite and positive",
                axis.label()
            );
            self.grid_spacing.get_axis_mut(axis).fill(s);
            Self::rebuild_grid_lines(
                self.grid_spacing.get_axis(axis),
                self.grid_lines.get_axis_mut(axis),
            );
        }
        self.epsilon_r.fill(AIR_EPSILON_R);
        self.mu_r.fill(VACUUM_MU_R);
        self.sigma_k.fill(0.0);
        self.loss_tangent.fill(0.0);
        self.dt = self.calculate_minimum_timestep();
    }

    pub fn init_unit_empty(&mut self) {
        self.init_uniform_empty(Vector3::new(1.0, 1.0, 1.0));
    }

    /// Sets potentially non-uniform 1D cell spacings `dx`, `dy`, `dz`, rebuilds cumulative
    /// `grid_lines`, and updates the CFL timestep `dt`.
    pub fn set_spacing(
        &mut self,
        dx: Array1<f32>,
        dy: Array1<f32>,
        dz: Array1<f32>,
    ) -> FdtdResult<()> {
        if dx.len() != self.size.x || dy.len() != self.size.y || dz.len() != self.size.z {
            return Err(FdtdError::InvalidGrid(format!(
                "Grid spacing lengths ({}, {}, {}) must match grid size ({}, {}, {})",
                dx.len(),
                dy.len(),
                dz.len(),
                self.size.x,
                self.size.y,
                self.size.z
            )));
        }
        if dx
            .iter()
            .chain(dy.iter())
            .chain(dz.iter())
            .any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(FdtdError::InvalidGrid(
                "All grid spacing entries must be finite and positive".to_owned(),
            ));
        }
        self.grid_spacing.x = dx;
        self.grid_spacing.y = dy;
        self.grid_spacing.z = dz;
        Self::rebuild_grid_lines(&self.grid_spacing.x, &mut self.grid_lines.x);
        Self::rebuild_grid_lines(&self.grid_spacing.y, &mut self.grid_lines.y);
        Self::rebuild_grid_lines(&self.grid_spacing.z, &mut self.grid_lines.z);
        self.dt = self.calculate_minimum_timestep();
        Ok(())
    }

    fn rebuild_grid_lines(spacing: &Array1<f32>, lines: &mut Array1<f32>) {
        let mut acc = 0.0f32;
        lines[0] = 0.0;
        for (i, &ds) in spacing.iter().enumerate() {
            acc += ds;
            lines[i + 1] = acc;
        }
    }

    pub fn set_courant_number(&mut self, courant_number: f64) -> FdtdResult<f64> {
        if !courant_number.is_finite() || courant_number <= 0.0 || courant_number > 1.0 {
            return Err(FdtdError::InvalidGrid(format!(
                "courant_number must be finite and in (0.0, 1.0] (got {courant_number})"
            )));
        }
        self.courant_number = courant_number;
        self.dt = self.calculate_minimum_timestep();
        Ok(self.dt)
    }

    /// `courant_number` times the largest stable timestep of the cells and the lumped coils.
    pub fn calculate_minimum_timestep_with_courant(&self, courant_number: f64) -> f64 {
        let cells = Grid::calculate_cfl_timestep(
            &self.grid_spacing.x,
            &self.grid_spacing.y,
            &self.grid_spacing.z,
            1.0,
        );
        courant_number / (cells.powi(-2) + self.stiffest_coil()).sqrt()
    }

    /// The largest `1 / (4 L C)` of the edges with a coil (1/s²), and 0 without any. A coil and the capacitance of its
    /// edge ring by themselves, and `dt² / (4 L C) < 1` would keep that stable. Together with the waves in the cells,
    /// the sum of both has to stay below 1.
    fn stiffest_coil(&self) -> f64 {
        if !self.lumped_elements.iter().any(|element| element.kind.has_inductance()) {
            return 0.0;
        }
        // Solid copper is lots of elements, and doesn't matter here
        let is_copper = |element: &&LumpedElement| element.kind == LumpedKind::Pec;
        let elements: Vec<_> = self.lumped_elements.iter().filter(|e| !is_copper(e)).cloned().collect();
        // With a timestep of 1, `dt_over_l` is 1 / L
        let Ok(compiled) = CompiledLumpedData::compile(self.size, 1.0, &[], &elements) else {
            return 0.0; // An element that isn't valid, which the bake refuses
        };
        let mut stiffest = 0.0f64;
        for axis in Axis3D::ALL {
            let added = compiled.edge_overrides.get_axis(axis);
            for coil in compiled.inductors.get_axis(axis) {
                let found = added.binary_search_by_key(&coil.edge_idx, |edge| edge.edge_idx);
                let capacitor = found.map_or(0.0, |i| f64::from(added[i].added_capacitance));
                let capacitance = self.edge_capacitance_in_vacuum(axis, coil.edge_idx as usize) + capacitor;
                stiffest = stiffest.max(f64::from(coil.dt_over_l) / (4.0 * capacitance));
            }
        }
        stiffest
    }

    /// The least that an edge along `axis` can have, as materials only add to it (F).
    fn edge_capacitance_in_vacuum(&self, axis: Axis3D, edge_idx: usize) -> f64 {
        let shape = voltage_edge_shape(self.size, axis);
        let at = Vector3::new(edge_idx % shape.x, edge_idx / shape.x % shape.y, edge_idx / (shape.x * shape.y));
        let cell = |a: Axis3D, i: usize| self.grid_spacing.get_axis(a).get(i).map_or(0.0, |&d| f64::from(d));
        // Half of the cell on either side. There is none outside of the grid.
        let width = |a: Axis3D| {
            let i = *at.get_axis(a);
            0.5 * (cell(a, i) + i.checked_sub(1).map_or(0.0, |before| cell(a, before)))
        };
        let (u, v) = axis.curl_axes();
        f64::from(EPSILON_0) * width(u) * width(v) / cell(axis, *at.get_axis(axis))
    }

    pub fn calculate_minimum_timestep(&self) -> f64 {
        self.calculate_minimum_timestep_with_courant(self.courant_number)
    }

    /// Adds a sheet of copper, also over cut edges that the mesher made.
    pub fn add_pec_sheet(&mut self, sheet: PecSheet) -> FdtdResult<usize> {
        sheet.validate(self.size)?;
        for axis in Axis3D::ALL {
            self.cut_copper.forget_edges(axis, self.size, |at| sheet.covers_edge(axis, at));
        }
        let idx = self.pec_sheets.len();
        self.pec_sheets.push(sheet);
        Ok(idx)
    }

    /// Adds a lumped element. A coil can need a shorter timestep than the cells, and lowers `dt` if so.
    pub fn add_lumped_element(&mut self, element: LumpedElement) -> FdtdResult<usize> {
        element.validate(self.size)?;
        let idx = self.lumped_elements.len();
        let is_coil = element.kind.has_inductance();
        if element.kind == LumpedKind::Pec {
            self.cut_copper.forget_edges(element.direction, self.size, |at| element.covers_edge(at));
        }
        self.lumped_elements.push(element);
        if is_coil {
            self.dt = self.dt.min(self.calculate_minimum_timestep());
        }
        Ok(idx)
    }

    /// Declares a current source, registered when the scene is baked.
    pub fn add_source(&mut self, spec: SourceSpec) -> FdtdResult<SourceId> {
        spec.validate(self.size)?;
        let id = SourceId(next_id(self.sources.len())?);
        self.sources.push(spec);
        Ok(id)
    }

    /// Declares a probe (optionally scaled into physical units), registered when the scene is
    /// baked. Its region is checked against the grid at registration.
    pub fn add_probe(&mut self, spec: impl Into<ScaledProbeSpec>) -> FdtdResult<ProbeId> {
        let id = ProbeId(next_id(self.probes.len())?);
        self.probes.push(spec.into());
        Ok(id)
    }

    /// Declares a lumped port; its resistor is baked with the lumped elements, and its source
    /// and probes are registered when the scene is baked.
    pub fn add_port(&mut self, spec: LumpedPortSpec) -> FdtdResult<PortId> {
        spec.validate(self.size)?;
        let id = PortId(next_id(self.ports.len())?);
        self.ports.push(spec);
        Ok(id)
    }

    /// Declares an NTFF Huygens box, registered when the scene is baked.
    pub fn add_far_field(&mut self, spec: NtffProbeSpec) -> FdtdResult<FarFieldId> {
        let id = FarFieldId(next_id(self.far_fields.len())?);
        self.far_fields.push(spec);
        Ok(id)
    }

    /// Declares a transmission-line measurement plane, registered when the scene is baked.
    pub fn add_line_port(&mut self, spec: LinePortSpec) -> FdtdResult<LinePortId> {
        let id = LinePortId(next_id(self.line_ports.len())?);
        self.line_ports.push(spec);
        Ok(id)
    }

    /// The lumped elements the bake applies: [`lumped_elements`](Self::lumped_elements) followed
    /// by one resistor per port.
    pub fn baked_lumped_elements(&self) -> Vec<LumpedElement> {
        let ports = self.ports.iter().map(LumpedPortSpec::resistor);
        self.lumped_elements.iter().cloned().chain(ports).collect()
    }

    pub fn has_loss(&self) -> bool {
        self.loss_tangent.iter().any(|&tan| tan > 0.0)
    }

    /// Validates all CPU-side setup parameters (`size`, `dt`, spacing, materials, CPML, PEC
    /// sheets, lumped elements) without allocating any GPU resources.
    pub fn validate(&self) -> FdtdResult<()> {
        if self.size.x == 0 || self.size.y == 0 || self.size.z == 0 {
            return Err(FdtdError::InvalidGrid(format!(
                "Grid size must be >= 1 on every axis (got {:?})",
                self.size
            )));
        }
        if !self.dt.is_finite() || self.dt <= 0.0 {
            return Err(FdtdError::InvalidGrid(format!(
                "DiscreteScene::dt must be finite and positive before baking (got {})",
                self.dt
            )));
        }
        if self.epsilon_r.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(FdtdError::InvalidMaterial(
                "epsilon_r must contain only finite, strictly positive values".to_owned(),
            ));
        }
        if self.mu_r.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(FdtdError::InvalidMaterial(
                "mu_r must contain only finite, strictly positive values".to_owned(),
            ));
        }
        if self.sigma_k.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(FdtdError::InvalidMaterial(
                "sigma_k must contain only finite, non-negative values".to_owned(),
            ));
        }
        for (&epsilon_r, &loss_tangent) in self.epsilon_r.iter().zip(&self.loss_tangent) {
            validate_loss_tangent(epsilon_r, loss_tangent)?;
        }
        if let Some(surface) = &self.copper_surface {
            surface.validate().map_err(FdtdError::InvalidMaterial)?;
        }
        for sheet in &self.pec_sheets {
            sheet.validate(self.size)?;
        }
        for elem in &self.lumped_elements {
            elem.validate(self.size)?;
        }
        for source in &self.sources {
            source.validate(self.size)?;
        }
        for port in &self.ports {
            port.validate(self.size)?;
        }
        Ok(())
    }

    /// Allocates GPU grid & engine resources, uploads materials/CPML/PEC/lumped overrides, bakes
    /// equivalent-circuit coefficients (`R, C, L -> alpha, beta, phi`) onto `stream`, and returns
    /// Exact byte size of the largest single GPU storage binding required to bake this scene.
    ///
    /// Callers (design pages, mesher checks, Python scripts) can compare this against
    /// `min(limits.max_buffer_size, limits.max_storage_buffer_binding_size)` before baking.
    pub fn max_gpu_binding_bytes(&self) -> Option<u64> {
        Grid::max_storage_binding_bytes(self.size)
    }

    /// Validates, allocates, uploads, and bakes this [`DiscreteScene`] on the GPU, returning
    /// a live [`Simulation`] bound to `stream`, with the scene's sources, probes, ports, and
    /// far-field boxes registered (look them up by id with [`Simulation::source`],
    /// [`Simulation::probe`], [`Simulation::port`], and [`Simulation::far_field`]).
    pub fn bake_simulation(&self, stream: GpuStream) -> FdtdResult<Simulation> {
        gpu_common::profile_scope!("DiscreteScene::bake_simulation");
        self.validate()?;

        let device = stream.device().clone();
        // Pre-check the largest packed storage buffer binding against both `max_buffer_size` and
        // `max_storage_buffer_binding_size` so oversized grids return a clean `BufferTooLarge`
        // error before allocating or binding anything (keeping the GPU device healthy).
        let requested_bytes = self.max_gpu_binding_bytes().ok_or_else(|| {
            FdtdError::InvalidGrid("Grid byte size overflowed u64".to_owned())
        })?;
        let limits = device.limits();
        let max_bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if requested_bytes > max_bytes {
            return Err(FdtdError::BufferTooLarge {
                requested_bytes,
                max_bytes,
            });
        }

        let mut grid = Grid::new(device.clone(), self.size, self.pml.clone());
        grid.dt = self.dt;
        grid.courant_number = self.courant_number;
        for axis in Axis3D::ALL {
            grid.grid_spacing
                .get_axis_mut(axis)
                .cpu
                .assign(self.grid_spacing.get_axis(axis));
            grid.grid_lines
                .get_axis_mut(axis)
                .cpu
                .assign(self.grid_lines.get_axis(axis));
        }
        grid.epsilon_r.cpu.assign(&self.epsilon_r);
        grid.sigma_k.cpu.assign(&self.sigma_k);
        grid.mu_r.cpu.assign(&self.mu_r);

        let lumped_elements = self.baked_lumped_elements();
        let cut_copper = self.cut_copper.stable_with(self.dt, &self.grid_spacing);
        let loss_source = self.has_loss().then(|| {
            grid.loss = Some(DielectricLoss::new(&device, self.size, self.dt, &self.epsilon_r, &self.loss_tangent));
            &self.epsilon_r * &self.loss_tangent
        });
        if let Some(surface) = &self.copper_surface {
            let mut compiled =
                CompiledLumpedData::compile(self.size, grid.dt_f32(), &self.pec_sheets, &lumped_elements)?;
            compiled.cut(&cut_copper);
            let faces = copper_faces(self.size, &self.grid_spacing, &compiled.edge_overrides, &cut_copper);
            let offsets = Vector3::from_axes(|axis| grid.current.get_axis(axis).elem_offset());
            grid.copper_loss = CopperLoss::new(&stream, surface, self.dt, faces, offsets);
        }
        let mut engine = Engine::new(device, grid.loss.is_some());
        let mut lumped_inductors = LumpedInductorGpuState::default();
        engine.encode_bake_materials(
            &stream,
            &mut grid,
            &self.pec_sheets,
            &lumped_elements,
            &cut_copper,
            loss_source.as_ref(),
            &mut lumped_inductors,
        )?;
        engine.stage_field_uniforms(&stream, &grid)?;
        let mut sim = Simulation::from_baked(
            stream,
            engine,
            grid,
            lumped_inductors,
            self.pec_sheets.clone(),
            lumped_elements,
            cut_copper,
        );
        sim.register_scene_features(self)?;
        Ok(sim)
    }
}

/// Pre-built GPU bind groups for per-step Yee field updates and active lumped inductors.
pub(crate) struct StepBindGroups {
    pub size: Vector3<usize>,
    pub voltage: wgpu::BindGroup,
    pub current: wgpu::BindGroup,
    pub inductors: Vec<(u32, wgpu::BindGroup)>,
    /// Of the faces beside copper with loss, and how many there are.
    pub copper_loss: Option<(u32, wgpu::BindGroup)>,
}

/// Low-level FDTD compute kernel collection and uniform bindings.
pub struct Engine {
    pub device: wgpu::Device,
    pub kernel_apply_current_source: KernelApplyCurrentSource,
    pub kernel_apply_cut_faces: KernelApplyCutFaces,
    pub kernel_apply_edge_overrides: KernelApplyEdgeOverrides,
    pub kernel_copper_loss: KernelCopperLoss,
    pub kernel_bake_alpha_beta: KernelBakeAlphaBeta,
    pub kernel_bake_phi: KernelBakePhi,
    pub kernel_bake_rlc: KernelBakeRlc,
    pub kernel_extract_subvolume: KernelExtractSubvolume,
    pub kernel_lumped_inductor: KernelLumpedInductor,
    pub kernel_update_current: KernelUpdateCurrent,
    pub kernel_update_voltage: KernelUpdateVoltage,
    pub kernel_write_subvolume: KernelWriteSubvolume,
    pub params_bake_alpha_beta: GpuBufferBinding<ParamsBakeAlphaBeta>,
    pub params_bake_phi: GpuBufferBinding<ParamsBakePhi>,
    pub params_bake_rlc: GpuBufferBinding<ParamsBakeRlc>,
    pub params_cut_faces: Vector3<GpuBufferBinding<ParamsCutFaces>>,
    pub params_edge_overrides: Vector3<GpuBufferBinding<ParamsEdgeOverrides>>,
    pub params_update_voltage: GpuBufferBinding<ParamsUpdateVoltage>,
    pub params_update_current: GpuBufferBinding<ParamsUpdateCurrent>,
}

impl Engine {
    /// `with_loss` is for a grid with a [`DielectricLoss`].
    pub fn new(device: wgpu::Device, with_loss: bool) -> Self {
        gpu_common::profile_scope!("Engine::new");
        let workgroup_size = Vector3 { x: 16, y: 16, z: 1 };
        let field_workgroup_size = Vector3 { x: 32, y: 4, z: 1 };
        let uniform_usage = Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        Self {
            device: device.clone(),
            kernel_apply_current_source: KernelApplyCurrentSource::new(
                device.clone(),
                workgroup_size,
            ),
            kernel_apply_cut_faces: KernelApplyCutFaces::new(device.clone()),
            kernel_apply_edge_overrides: KernelApplyEdgeOverrides::new(device.clone()),
            kernel_copper_loss: KernelCopperLoss::new(device.clone()),
            kernel_bake_alpha_beta: KernelBakeAlphaBeta::new(device.clone(), workgroup_size),
            kernel_bake_phi: KernelBakePhi::new(device.clone(), workgroup_size),
            kernel_bake_rlc: KernelBakeRlc::new(device.clone(), workgroup_size),
            kernel_extract_subvolume: KernelExtractSubvolume::new(device.clone()),
            kernel_lumped_inductor: KernelLumpedInductor::new(device.clone()),
            kernel_update_current: KernelUpdateCurrent::new(device.clone(), field_workgroup_size),
            kernel_update_voltage: KernelUpdateVoltage::new(
                device.clone(),
                field_workgroup_size,
                with_loss,
            ),
            kernel_write_subvolume: KernelWriteSubvolume::new(device.clone()),
            params_bake_alpha_beta: GpuBufferBinding::new(
                device.clone(),
                Some("params_bake_alpha_beta:uniform"),
                uniform_usage,
                None,
            ),
            params_bake_phi: GpuBufferBinding::new(
                device.clone(),
                Some("params_bake_phi:uniform"),
                uniform_usage,
                None,
            ),
            params_bake_rlc: GpuBufferBinding::new(
                device.clone(),
                Some("params_bake_rlc:uniform"),
                uniform_usage,
                None,
            ),
            params_cut_faces: Vector3::from_axes(|axis| {
                GpuBufferBinding::new(
                    device.clone(),
                    Some(&format!("params_cut_faces_{}:uniform", axis.label())),
                    uniform_usage,
                    None,
                )
            }),
            params_edge_overrides: Vector3::from_axes(|axis| {
                GpuBufferBinding::new(
                    device.clone(),
                    Some(&format!("params_edge_overrides_{}:uniform", axis.label())),
                    uniform_usage,
                    None,
                )
            }),
            params_update_voltage: GpuBufferBinding::new(
                device.clone(),
                Some("params_update_voltage:uniform"),
                uniform_usage,
                None,
            ),
            params_update_current: GpuBufferBinding::new(
                device.clone(),
                Some("params_update_current:uniform"),
                uniform_usage,
                None,
            ),
        }
    }

    /// `loss_source` is `epsilon_r * loss_tangent` of each cell, for a grid with loss.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_bake_materials(
        &mut self,
        stream: &GpuStream,
        grid: &mut Grid,
        pec_sheets: &[PecSheet],
        lumped_elements: &[LumpedElement],
        cut_copper: &CutCopper,
        loss_source: Option<&Array3<f32>>,
        lumped_inductors: &mut LumpedInductorGpuState,
    ) -> FdtdResult<()> {
        gpu_common::profile_scope!("Engine::encode_bake_materials");
        let queue = stream.queue().clone();
        grid.bake_cpml()?;
        for axis in Axis3D::ALL {
            grid.grid_lines.get_axis(axis).write(&queue);
            grid.grid_spacing.get_axis(axis).write(&queue);
            grid.cpml_e.get_axis(axis).write(&queue);
            grid.cpml_m.get_axis(axis).write(&queue);
        }
        grid.epsilon_r.write(&queue);
        grid.sigma_k.write(&queue);
        grid.mu_r.write(&queue);

        self.params_bake_rlc.cpu.size_x = grid.size.x as u32;
        self.params_bake_rlc.cpu.size_y = grid.size.y as u32;
        self.params_bake_rlc.cpu.size_z = grid.size.z as u32;
        self.params_bake_rlc.cpu.max_inductance = MAX_INDUCTANCE;
        self.params_bake_rlc.cpu.max_resistance = MAX_RESISTANCE;
        self.params_bake_rlc.stage_write(stream)?;

        let rlc = RlcBuffers::new(self.device.clone(), grid.size);
        if let (Some(loss), Some(source)) = (&grid.loss, loss_source) {
            self.encode_bake_loss(stream, grid, loss, source, &rlc)?;
        }
        self.encode_bake_cells(stream, grid, &rlc);

        if !pec_sheets.is_empty() || !lumped_elements.is_empty() || !cut_copper.is_empty() {
            let mut compiled = CompiledLumpedData::compile(
                grid.size,
                grid.dt_f32(),
                pec_sheets,
                lumped_elements,
            )?;
            compiled.cut(cut_copper);

            for axis in Axis3D::ALL {
                let overrides = compiled.edge_overrides.get_axis(axis);
                if overrides.is_empty() {
                    continue;
                }
                let params = self.params_edge_overrides.get_axis_mut(axis);
                params.cpu.count = overrides.len() as u32;
                params.cpu.max_resistance = MAX_RESISTANCE;
                params.stage_write(stream)?;

                let bytes: &[u8] = bytemuck::cast_slice(overrides);
                let overrides_buffer = self.device.tracked_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("edge_overrides:{axis:?}")),
                    size: bytes.len() as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&overrides_buffer, 0, bytes);

                stream.with_encoder(|encoder| {
                    self.kernel_apply_edge_overrides.create_pass(
                        encoder,
                        params,
                        &overrides_buffer,
                        rlc.resistance.get_axis(axis),
                        rlc.capacitance.get_axis(axis),
                    );
                    if let Some(loss) = &grid.loss {
                        let capacitance = loss.capacitance.get_axis(axis);
                        self.kernel_apply_edge_overrides.create_loss_pass(encoder, params, &overrides_buffer, capacitance);
                    }
                });
            }

            lumped_inductors.upload_from_compiled(&self.device, &queue, compiled.inductors);
        } else {
            *lumped_inductors = LumpedInductorGpuState::default();
        }

        let changes = changed_faces(cut_copper, grid.copper_loss.as_ref());
        for axis in Axis3D::ALL {
            let params = self.params_cut_faces.get_axis_mut(axis);
            params.cpu.count = changes.get_axis(axis).len() as u32;
            params.cpu.max_inductance = MAX_INDUCTANCE;
            params.stage_write(stream)?;
        }
        self.encode_changed_faces(stream, &rlc, &changes);

        // resistance, capacitance -> alpha, beta
        self.params_bake_alpha_beta.cpu.size_x = grid.size.x as u32;
        self.params_bake_alpha_beta.cpu.size_y = grid.size.y as u32;
        self.params_bake_alpha_beta.cpu.size_z = grid.size.z as u32;
        self.params_bake_alpha_beta.cpu.dt = grid.dt_f32();
        self.params_bake_alpha_beta.cpu.max_resistance = MAX_RESISTANCE;
        self.params_bake_alpha_beta.stage_write(stream)?;

        // inductance -> phi
        self.params_bake_phi.cpu.size_x = grid.size.x as u32;
        self.params_bake_phi.cpu.size_y = grid.size.y as u32;
        self.params_bake_phi.cpu.size_z = grid.size.z as u32;
        self.params_bake_phi.cpu.dt = grid.dt_f32();
        self.params_bake_phi.cpu.max_inductance = MAX_INDUCTANCE;
        self.params_bake_phi.cpu.phi_off_x = grid.bake_phi.x.elem_offset();
        self.params_bake_phi.cpu.phi_off_y = grid.bake_phi.y.elem_offset();
        self.params_bake_phi.cpu.phi_off_z = grid.bake_phi.z.elem_offset();
        self.params_bake_phi.stage_write(stream)?;

        stream.with_encoder(|encoder| {
            self.kernel_bake_alpha_beta.create_pass(
                encoder,
                &rlc.resistance.as_vec_ref(),
                &rlc.capacitance.as_vec_ref(),
                &grid.bake_alpha_beta.as_vec_ref(),
                &self.params_bake_alpha_beta,
            );
            self.kernel_bake_phi.create_pass(
                encoder,
                &rlc.inductance.as_vec_ref(),
                &grid.bake_phi.as_vec_ref(),
                &self.params_bake_phi,
            );
        });
        // Drop temporary R/C/L buffers once alpha_beta and phi are baked; they can be
        // re-materialized on demand via `encode_materialize_rlc`.
        grid.bake_rlc = None;

        Ok(())
    }

    /// `R`, `C` and `L` as the materials of the cells make them.
    fn encode_bake_cells(&self, stream: &GpuStream, grid: &Grid, rlc: &RlcBuffers) {
        let with_loss = grid.loss.as_ref().map(|loss| self.upload_cells(stream, &loss.epsilon_r_within_step));
        let epsilon_r = with_loss.as_ref().unwrap_or(&grid.epsilon_r.gpu);
        stream.with_encoder(|encoder| {
            self.kernel_bake_rlc.create_pass(
                encoder,
                &grid.grid_spacing.as_vec_ref(),
                epsilon_r,
                &grid.sigma_k.gpu,
                &grid.mu_r.gpu,
                &rlc.resistance.as_vec_ref(),
                &rlc.capacitance.as_vec_ref(),
                &rlc.inductance.as_vec_ref(),
                &self.params_bake_rlc,
            );
        });
    }

    /// `K` is to `epsilon_r * loss_tangent` what a capacitance is to `epsilon_r`. This also writes to the resistance in
    /// `rlc`, so it goes before [`encode_bake_cells`](Self::encode_bake_cells).
    ///
    /// @equation(7.2.2)
    fn encode_bake_loss(
        &self,
        stream: &GpuStream,
        grid: &Grid,
        loss: &DielectricLoss,
        source: &Array3<f32>,
        rlc: &RlcBuffers,
    ) -> FdtdResult<()> {
        loss.terms.stage_write(stream)?;
        let source = self.upload_cells(stream, source);
        stream.with_encoder(|encoder| {
            self.kernel_bake_rlc.create_rc_pass(
                encoder,
                &grid.grid_spacing.as_vec_ref(),
                &source,
                &grid.sigma_k.gpu,
                &rlc.resistance.as_vec_ref(),
                &loss.capacitance.as_vec_ref(),
                &self.params_bake_rlc,
            );
        });
        Ok(())
    }

    /// Only for the bake, so that it takes no memory afterwards.
    fn upload_cells(&self, stream: &GpuStream, cells: &Array3<f32>) -> NdGpuArray<f32, 3> {
        let (nz, ny, nx) = cells.dim();
        let on_gpu = NdGpuArray::new(self.device.clone(), [nz, ny, nx], Some("bake_cells"), None, None);
        on_gpu.write(stream.queue(), cells);
        on_gpu
    }

    /// Changes the inductance of the faces near copper. Their counts are in `params_cut_faces`.
    fn encode_changed_faces(&self, stream: &GpuStream, rlc: &RlcBuffers, changes: &Vector3<Vec<FaceChange>>) {
        for axis in Axis3D::ALL {
            let faces = changes.get_axis(axis);
            if faces.is_empty() {
                continue;
            }
            let bytes: &[u8] = bytemuck::cast_slice(faces);
            let buffer = self.device.tracked_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cut_faces:{axis:?}")),
                size: bytes.len() as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            stream.queue().write_buffer(&buffer, 0, bytes);
            stream.with_encoder(|encoder| {
                let params = self.params_cut_faces.get_axis(axis);
                self.kernel_apply_cut_faces.create_pass(encoder, params, &buffer, rlc.inductance.get_axis(axis));
            });
        }
    }

    /// Re-allocates and bakes `R`, `C`, `L` on `stream` from `grid`'s cell materials, PEC sheets,
    /// and lumped elements (used on demand by `Simulation::read_data` / `write_data`).
    pub(crate) fn encode_materialize_rlc(
        &self,
        stream: &GpuStream,
        grid: &Grid,
        pec_sheets: &[PecSheet],
        lumped_elements: &[LumpedElement],
        cut_copper: &CutCopper,
    ) -> FdtdResult<RlcBuffers> {
        let rlc = RlcBuffers::new(self.device.clone(), grid.size);
        self.encode_bake_cells(stream, grid, &rlc);

        if !pec_sheets.is_empty() || !lumped_elements.is_empty() || !cut_copper.is_empty() {
            let mut compiled = CompiledLumpedData::compile(
                grid.size,
                grid.dt_f32(),
                pec_sheets,
                lumped_elements,
            )?;
            compiled.cut(cut_copper);
            let queue = stream.queue().clone();
            for axis in Axis3D::ALL {
                let overrides = compiled.edge_overrides.get_axis(axis);
                if overrides.is_empty() {
                    continue;
                }
                let bytes: &[u8] = bytemuck::cast_slice(overrides);
                let overrides_buffer = self.device.tracked_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("edge_overrides:{axis:?}")),
                    size: bytes.len() as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&overrides_buffer, 0, bytes);

                stream.with_encoder(|encoder| {
                    self.kernel_apply_edge_overrides.create_pass(
                        encoder,
                        self.params_edge_overrides.get_axis(axis),
                        &overrides_buffer,
                        rlc.resistance.get_axis(axis),
                        rlc.capacitance.get_axis(axis),
                    );
                });
            }
        }
        self.encode_changed_faces(stream, &rlc, &changed_faces(cut_copper, grid.copper_loss.as_ref()));
        Ok(rlc)
    }

    /// Re-bakes `alpha` and `beta` for a single edge axis on `stream` after runtime `R` or `C`
    /// mutation via `write_data`.
    pub(crate) fn encode_rebake_alpha_beta_axis(
        &self,
        stream: &GpuStream,
        grid: &Grid,
        axis: Axis3D,
    ) {
        let rlc = grid
            .bake_rlc
            .as_ref()
            .expect("R/C/L buffers must be materialized before rebaking");
        stream.with_encoder(|encoder| {
            self.kernel_bake_alpha_beta.create_axis_pass(
                encoder,
                axis,
                rlc.resistance.get_axis(axis),
                rlc.capacitance.get_axis(axis),
                grid.bake_alpha_beta.get_axis(axis),
                &self.params_bake_alpha_beta,
            );
        });
    }

    /// Re-bakes `phi` on `stream` after runtime `L` mutation via `write_data`.
    pub(crate) fn encode_rebake_phi(&self, stream: &GpuStream, grid: &Grid) {
        let rlc = grid
            .bake_rlc
            .as_ref()
            .expect("R/C/L buffers must be materialized before rebaking");
        stream.with_encoder(|encoder| {
            self.kernel_bake_phi.create_pass(
                encoder,
                &rlc.inductance.as_vec_ref(),
                &grid.bake_phi.as_vec_ref(),
                &self.params_bake_phi,
            );
        });
    }

    pub(crate) fn stage_field_uniforms(
        &mut self,
        stream: &GpuStream,
        grid: &Grid,
    ) -> Result<(), GpuError> {
        let [psi_off_x, psi_off_y, psi_off_z] = grid.psi_v.offsets();
        self.params_update_voltage.cpu = ParamsUpdateVoltage {
            size_x: grid.size.x as u32,
            size_y: grid.size.y as u32,
            size_z: grid.size.z as u32,
            pec_boundary: u32::from(grid.pml.is_enabled()),
            v_off_y: grid.voltage.y.elem_offset(),
            v_off_z: grid.voltage.z.elem_offset(),
            i_off_y: grid.current.y.elem_offset(),
            i_off_z: grid.current.z.elem_offset(),
            alpha_beta_off_y: grid.bake_alpha_beta.y.elem_offset(),
            alpha_beta_off_z: grid.bake_alpha_beta.z.elem_offset(),
            cpml_off_y: grid.cpml_e.y.gpu.elem_offset(),
            cpml_off_z: grid.cpml_e.z.gpu.elem_offset(),
            psi_layers: grid.psi_v.layers(),
            psi_off_x,
            psi_off_y,
            psi_off_z,
        };
        self.params_update_voltage.stage_write(stream)?;
        let [psi_off_x, psi_off_y, psi_off_z] = grid.psi_i.offsets();
        self.params_update_current.cpu = ParamsUpdateCurrent {
            size_x: grid.size.x as u32,
            size_y: grid.size.y as u32,
            size_z: grid.size.z as u32,
            _pad_0: 0,
            i_off_y: grid.current.y.elem_offset(),
            i_off_z: grid.current.z.elem_offset(),
            v_off_y: grid.voltage.y.elem_offset(),
            v_off_z: grid.voltage.z.elem_offset(),
            cpml_off_y: grid.cpml_m.y.gpu.elem_offset(),
            cpml_off_z: grid.cpml_m.z.gpu.elem_offset(),
            psi_layers: grid.psi_i.layers(),
            psi_off_x,
            psi_off_y,
            psi_off_z,
        };
        self.params_update_current.stage_write(stream)
    }

    pub(crate) fn create_step_bind_groups(
        &self,
        grid: &Grid,
        lumped_inductors: &LumpedInductorGpuState,
    ) -> StepBindGroups {
        let voltage = self.kernel_update_voltage.create_bind_group(
            &grid.voltage.as_vec_ref(),
            &grid.current.as_vec_ref(),
            &grid.bake_alpha_beta.as_vec_ref(),
            &grid.psi_v,
            &grid.cpml_e.as_vec_ref(),
            grid.loss.as_ref(),
            &self.params_update_voltage,
        );
        let current = self.kernel_update_current.create_bind_group(
            &grid.current.as_vec_ref(),
            &grid.voltage.as_vec_ref(),
            &grid.bake_phi.as_vec_ref(),
            &grid.psi_i,
            &grid.cpml_m.as_vec_ref(),
            &self.params_update_current,
        );
        let mut inductors = Vec::new();
        for axis in Axis3D::ALL {
            if let Some(ind) = lumped_inductors.get_axis(axis) {
                let bind_group = self.kernel_lumped_inductor.create_bind_group(
                    &ind.params,
                    grid.voltage.get_axis(axis),
                    grid.bake_alpha_beta.get_axis(axis),
                    &ind.buffer,
                );
                inductors.push((ind.count, bind_group));
            }
        }
        StepBindGroups {
            size: grid.size,
            voltage,
            current,
            inductors,
            copper_loss: grid.copper_loss.as_ref().map(|loss| {
                let (current, phi) = (&grid.current.x.data, &grid.bake_phi.x.data);
                (loss.count(), self.kernel_copper_loss.create_bind_group(loss, current, phi))
            }),
        }
    }

    pub(crate) fn encode_update_voltage_cached(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        bind_groups: &StepBindGroups,
    ) {
        self.kernel_update_voltage.create_pass_with_bind_group(
            command_encoder,
            bind_groups.size,
            &bind_groups.voltage,
        );
        for (count, bind_group) in &bind_groups.inductors {
            self.kernel_lumped_inductor
                .encode_apply_to_voltage(command_encoder, *count, bind_group);
        }
    }

    pub(crate) fn encode_apply_sources(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        sources: &[GpuCurrentSource],
    ) {
        for source in sources {
            self.kernel_apply_current_source.create_pass_with_bind_group(
                command_encoder,
                source.spec.size,
                &source.bind_group,
            );
        }
    }

    pub(crate) fn encode_update_current_cached(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        bind_groups: &StepBindGroups,
    ) {
        // It needs the currents before the update, and only adds to them
        if let Some((count, bind_group)) = &bind_groups.copper_loss {
            self.kernel_copper_loss.create_pass(command_encoder, *count, bind_group);
        }
        self.kernel_update_current.create_pass_with_bind_group(
            command_encoder,
            bind_groups.size,
            &bind_groups.current,
        );
        for (count, bind_group) in &bind_groups.inductors {
            self.kernel_lumped_inductor
                .encode_update_current(command_encoder, *count, bind_group);
        }
    }
}
