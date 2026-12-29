use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

use cgmath::{Vector2, Vector3};
use gpu_common::{
    GpuStream,
    ndgpuarray::{GpuVector3Ref, NdGpuArray, NdGpuArrayBinding},
    primitives::{AsNdArrayShape, Axis3D, HasAxis3D},
};
use ndarray::{Array1, Array3};

use crate::{
    cpml::{CpmlCoefficients, CpmlMemory, PmlConfig, bake_cpml_axis},
    copper_loss::CopperLoss,
    current_factors::CurrentFactors,
    dielectric_loss::DielectricLoss,
    error::{FdtdError, FdtdResult},
    field_component::{FieldComponent, FieldTarget, HasFieldComponents},
    render::{FieldRenderShader, RenderView, encode_render},
};

/// Standard reference electromagnetic material constants.
pub const AIR_EPSILON_R: f32 = 1.0;
pub const FR4_EPSILON_R: f32 = 4.4;
pub const VACUUM_MU_R: f32 = 1.0;
pub const COPPER_SIGMA: f32 = 5.8e7;
/// Default Courant-Friedrichs-Lewy (CFL) stability factor (slightly below 1.0 for stability).
pub const DEFAULT_COURANT_NUMBER: f64 = 0.98;

/// Cheap, `Clone`-able, `'static` zero-copy handle to all baked GPU buffers, physical axis lines,
/// CPML configuration, and step counter of a running simulation.
///
/// Shared between [`crate::simulation::Simulation`], `FieldRenderShader` renderers, `FieldStreamer`,
/// `Window`, and custom GPU shaders so independent subsystems synchronize purely through a shared
/// [`GpuStream`] with zero ownership conflicts.
#[derive(Clone, Debug)]
pub struct FieldData {
    pub grid_size: Vector3<usize>,
    /// Physical timestep in seconds (stored in `f64` on CPU for exact probe timestamps).
    pub dt: f64,
    pub pml: PmlConfig,
    pub physical_min: Vector2<f32>,
    pub physical_extent: Vector2<f32>,
    pub x_lines_cpu: Vec<f32>,
    pub y_lines_cpu: Vec<f32>,
    pub z_lines_cpu: Vec<f32>,
    pub grid_lines: Vector3<NdGpuArray<f32, 1>>,
    /// Yee edge voltages (`Vx`, `Vy`, `Vz`).
    pub voltage: Vector3<NdGpuArray<f32, 3>>,
    /// Yee face magnetic currents (`Ix`, `Iy`, `Iz`).
    pub current: Vector3<NdGpuArray<f32, 3>>,
    /// Lazily materialized equivalent-circuit buffers (`R`, `C`, `L`), `None` after baking unless
    /// runtime `write_data` mutated R/C/L.
    pub rlc: Option<RlcBuffers>,
    /// Interleaved baked voltage update/damping coefficients (`(alpha, beta)`).
    pub alpha_beta: Vector3<NdGpuArray<[f32; 2], 3>>,
    /// The factors of the current update (`phi`), on the GPU for every face once something asks for them.
    pub phi: Arc<CurrentFactors>,
    /// The materials of the cells, on the GPU once something asks for them.
    pub materials: Arc<CellMaterials>,
    /// Shared atomic step counter updated by [`crate::simulation::Simulation::step`].
    pub current_step: Arc<AtomicUsize>,
}

impl FieldData {
    /// `grid` must be baked.
    pub fn from_grid(grid: &Grid, current_step: Arc<AtomicUsize>) -> Self {
        let x_lines_cpu = grid.grid_lines.x.cpu.to_vec();
        let y_lines_cpu = grid.grid_lines.y.cpu.to_vec();
        let z_lines_cpu = grid.grid_lines.z.cpu.to_vec();
        let x_min = x_lines_cpu[0];
        let x_max = x_lines_cpu[grid.size.x];
        let y_min = y_lines_cpu[0];
        let y_max = y_lines_cpu[grid.size.y];
        let width = (x_max - x_min).abs();
        let height = (y_max - y_min).abs();
        let (physical_min, physical_extent) = if width > 0.0 && height > 0.0 {
            (Vector2::new(x_min, y_min), Vector2::new(width, height))
        } else {
            (
                Vector2::new(0.0, 0.0),
                Vector2::new(grid.size.x.max(1) as f32, grid.size.y.max(1) as f32),
            )
        };
        Self {
            grid_size: grid.size,
            dt: grid.dt,
            pml: grid.pml.clone(),
            physical_min,
            physical_extent,
            x_lines_cpu,
            y_lines_cpu,
            z_lines_cpu,
            grid_lines: grid.grid_lines.as_vec_ref().map(|x| x.clone()),
            voltage: grid.voltage.clone(),
            current: grid.current.clone(),
            rlc: grid.bake_rlc.clone(),
            alpha_beta: grid.bake_alpha_beta.clone(),
            phi: Arc::clone(grid.phi()),
            materials: Arc::clone(&grid.materials),
            current_step,
        }
    }

    pub fn dt_f32(&self) -> f32 {
        self.dt as f32
    }

    pub fn current_step(&self) -> usize {
        self.current_step.load(Ordering::Acquire)
    }

    pub fn current_time(&self) -> f64 {
        (self.current_step() as f64) * self.dt
    }

    /// Returns the underlying GPU buffer slice and element stride/offset for `target`, or `None`
    /// if `target` is a discarded R/C/L bake buffer (`Resistance`, `Capacitance`, `Inductance`).
    pub fn try_target_slice(&self, target: FieldTarget) -> Option<FieldSliceRef<'_>> {
        fn plain(a: &NdGpuArray<f32, 3>) -> FieldSliceRef<'_> {
            FieldSliceRef {
                data: &a.data,
                offset: a.offset,
                size: a.size,
                shape: a.shape,
                elem_stride: 1,
                elem_offset: 0,
            }
        }
        fn ab(a: &NdGpuArray<[f32; 2], 3>, elem_offset: u32) -> FieldSliceRef<'_> {
            FieldSliceRef {
                data: &a.data,
                offset: a.offset,
                size: a.size,
                shape: a.shape,
                elem_stride: 2,
                elem_offset,
            }
        }
        match target {
            FieldTarget::Voltage(axis) => Some(plain(self.voltage.get_axis(axis))),
            FieldTarget::Current(axis) => Some(plain(self.current.get_axis(axis))),
            FieldTarget::Resistance(axis) => {
                self.rlc.as_ref().map(|r| plain(r.resistance.get_axis(axis)))
            }
            FieldTarget::Capacitance(axis) => {
                self.rlc.as_ref().map(|r| plain(r.capacitance.get_axis(axis)))
            }
            FieldTarget::Inductance(axis) => {
                self.rlc.as_ref().map(|r| plain(r.inductance.get_axis(axis)))
            }
            FieldTarget::Alpha(axis) => Some(ab(self.alpha_beta.get_axis(axis), 0)),
            FieldTarget::Beta(axis) => Some(ab(self.alpha_beta.get_axis(axis), 1)),
            FieldTarget::Phi(axis) => Some(plain(self.phi.on_gpu().get_axis(axis))),
            FieldTarget::EpsilonR => Some(plain(self.materials.epsilon_r.on_gpu())),
            FieldTarget::SigmaK => Some(plain(self.materials.sigma_k.on_gpu())),
            FieldTarget::MuR => Some(plain(self.materials.mu_r.on_gpu())),
        }
    }

    /// Returns the `(x, y, z)` element dimensions of `target`.
    pub fn target_shape(&self, target: FieldTarget) -> Vector3<usize> {
        match target {
            FieldTarget::Voltage(axis)
            | FieldTarget::Resistance(axis)
            | FieldTarget::Capacitance(axis)
            | FieldTarget::Alpha(axis)
            | FieldTarget::Beta(axis) => axis.edge_shape(self.grid_size),
            FieldTarget::Current(axis)
            | FieldTarget::Inductance(axis)
            | FieldTarget::Phi(axis) => axis.face_shape(self.grid_size),
            FieldTarget::EpsilonR | FieldTarget::SigmaK | FieldTarget::MuR => self.grid_size,
        }
    }

    /// Renders this simulation's live GPU fields into `target` (`&RenderTarget` or
    /// `(&wgpu::TextureView, TextureSpec)`) on `stream` (100% GPU, no CPU readback).
    /// Chain `target.read_to_cpu(stream)` on a `RenderTarget` to copy pixels back to CPU.
    pub fn render<'a, S: FieldRenderShader>(
        &self,
        stream: &GpuStream,
        shader: &mut S,
        target: impl Into<RenderView<'a>>,
    ) -> FdtdResult<()> {
        encode_render(self, stream, shader, target)
    }
}

impl HasFieldComponents for FieldData {
    type Output = NdGpuArray<f32, 3>;

    fn try_get_field_array(&self, field: FieldComponent) -> Option<&Self::Output> {
        match field {
            FieldComponent::Voltage(axis) => Some(self.voltage.get_axis(axis)),
            FieldComponent::Current(axis) => Some(self.current.get_axis(axis)),
            FieldComponent::EdgeCurrent(_) => None,
        }
    }

    fn get_field_shape(&self, field: FieldComponent) -> Vector3<usize> {
        let shape = match field {
            FieldComponent::Voltage(axis) => self.voltage.get_axis(axis).shape,
            FieldComponent::Current(axis) => self.current.get_axis(axis).shape,
            FieldComponent::EdgeCurrent(axis) => self.voltage.get_axis(axis).shape,
        };
        Vector3::from_ndarray_shape(&shape)
    }
}

/// Borrowed reference to a 3D `f32` field (or one component of an interleaved `[f32; 2]` buffer).
#[derive(Clone, Copy, Debug)]
pub struct FieldSliceRef<'a> {
    pub data: &'a wgpu::Buffer,
    pub offset: wgpu::BufferAddress,
    pub size: wgpu::BufferAddress,
    pub shape: [usize; 3],
    pub elem_stride: u32,
    pub elem_offset: u32,
}

/// Intermediate equivalent-circuit GPU buffers (`R`, `C`, `L`). Allocated temporarily during
/// material baking and discarded afterward to save ~25–30% VRAM; re-materialized on demand if
/// `Simulation::read_data` or `Simulation::write_data` accesses `Resistance`/`Capacitance`/`Inductance`.
#[derive(Clone, Debug)]
pub struct RlcBuffers {
    pub resistance: Vector3<NdGpuArray<f32, 3>>,
    /// In a dielectric with loss, as large as it is within one step.
    pub capacitance: Vector3<NdGpuArray<f32, 3>>,
    pub inductance: Vector3<NdGpuArray<f32, 3>>,
}

impl RlcBuffers {
    pub fn new(device: wgpu::Device, size: Vector3<usize>) -> Self {
        let create_face = |label: &str| {
            Vector3::from_axes(|axis| {
                NdGpuArray::<f32, 3>::new(
                    device.clone(),
                    axis.face_shape(size).into_ndarray_shape(),
                    Some(&format!("{label}_{}", axis.label())),
                    None,
                    None,
                )
            })
        };
        Self {
            resistance: edge_values(&device, size, "bake_resistance"),
            capacitance: edge_values(&device, size, "bake_capacitance"),
            inductance: create_face("bake_inductance"),
        }
    }

    pub fn slice_for(&self, target: FieldTarget) -> Option<FieldSliceRef<'_>> {
        let a = match target {
            FieldTarget::Resistance(axis) => self.resistance.get_axis(axis),
            FieldTarget::Capacitance(axis) => self.capacitance.get_axis(axis),
            FieldTarget::Inductance(axis) => self.inductance.get_axis(axis),
            _ => return None,
        };
        Some(FieldSliceRef {
            data: &a.data,
            offset: a.offset,
            size: a.size,
            shape: a.shape,
            elem_stride: 1,
            elem_offset: 0,
        })
    }
}

/// A value for each edge, with a buffer of its own for each axis.
#[track_caller]
pub(crate) fn edge_values(device: &wgpu::Device, size: Vector3<usize>, label: &str) -> Vector3<NdGpuArray<f32, 3>> {
    Vector3::from_axes(|axis| {
        let shape = axis.edge_shape(size).into_ndarray_shape();
        NdGpuArray::new(device.clone(), shape, Some(&format!("{label}_{}", axis.label())), None, None)
    })
}

/// One material property of every cell (`shape = [nz, ny, nx]`). It stays on the CPU, as no step
/// reads it. A copy on the GPU takes 4 bytes for each cell.
#[derive(Debug)]
pub struct CellValues {
    device: wgpu::Device,
    label: &'static str,
    values: Array3<f32>,
    gpu: OnceLock<NdGpuArray<f32, 3>>,
}

impl CellValues {
    fn new(device: &wgpu::Device, label: &'static str, values: &Array3<f32>) -> Self {
        let values = values.as_standard_layout().into_owned();
        Self { device: device.clone(), label, values, gpu: OnceLock::new() }
    }

    /// `[z, y, x]`, contiguous.
    pub(crate) fn values(&self) -> &Array3<f32> {
        &self.values
    }

    /// The copy on the GPU, for the viewer and for reading back. The first call uploads it, and it
    /// stays as long as the simulation.
    pub fn on_gpu(&self) -> &NdGpuArray<f32, 3> {
        self.gpu.get_or_init(|| upload_cells(&self.device, self.label, &self.values))
    }

    /// For the bake: a copy that is freed after it, unless there is one that stays.
    pub(crate) fn for_bake(&self) -> NdGpuArray<f32, 3> {
        let kept = self.gpu.get().cloned();
        kept.unwrap_or_else(|| upload_cells(&self.device, self.label, &self.values))
    }
}

/// The materials of the cells, which only the bake needs on the GPU.
#[derive(Debug)]
pub struct CellMaterials {
    /// Relative permittivity.
    pub epsilon_r: CellValues,
    /// Electrical conductivity.
    pub sigma_k: CellValues,
    /// Relative permeability.
    pub mu_r: CellValues,
}

impl CellMaterials {
    pub fn new(device: &wgpu::Device, epsilon_r: &Array3<f32>, sigma_k: &Array3<f32>, mu_r: &Array3<f32>) -> Self {
        Self {
            epsilon_r: CellValues::new(device, "epsilon_r", epsilon_r),
            sigma_k: CellValues::new(device, "sigma_k", sigma_k),
            mu_r: CellValues::new(device, "mu_r", mu_r),
        }
    }
}

/// `cells` must be contiguous.
#[track_caller]
pub(crate) fn upload_cells(device: &wgpu::Device, label: &str, cells: &Array3<f32>) -> NdGpuArray<f32, 3> {
    let (nz, ny, nx) = cells.dim();
    let on_gpu = NdGpuArray::new(device.clone(), [nz, ny, nx], Some(label), None, Some(true));
    let cells = cells.as_slice().expect("cells are contiguous");
    let mut mapped = on_gpu.data.slice(..).get_mapped_range_mut().expect("the buffer is mapped when it is made");
    mapped.copy_from_slice(bytemuck::cast_slice(cells));
    drop(mapped);
    on_gpu.data.unmap();
    on_gpu
}

/// GPU-allocated staggered Yee FDTD grid holding dynamic fields, CPML auxiliary fields, and
/// baked equivalent-circuit parameters.
#[derive(Clone)]
pub struct Grid {
    pub size: Vector3<usize>,
    pub dt: f64,
    pub courant_number: f64,
    pub device: wgpu::Device,
    pub pml: PmlConfig,
    pub grid_lines: Vector3<NdGpuArrayBinding<f32, 1>>,
    pub grid_spacing: Vector3<NdGpuArrayBinding<f32, 1>>,
    pub materials: Arc<CellMaterials>,
    /// VRAM-only Yee edge voltages (`Vx`, `Vy`, `Vz`).
    pub voltage: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only Yee face currents (`Ix`, `Iy`, `Iz`).
    pub current: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only CPML electric auxiliary fields.
    pub psi_v: CpmlMemory,
    /// VRAM-only CPML magnetic auxiliary fields.
    pub psi_i: CpmlMemory,
    pub cpml_e: Vector3<NdGpuArrayBinding<CpmlCoefficients, 1>>,
    pub cpml_m: Vector3<NdGpuArrayBinding<CpmlCoefficients, 1>>,
    /// Lazily materialized R/C/L buffers (`None` after initial baking to save VRAM).
    pub bake_rlc: Option<RlcBuffers>,
    /// VRAM-only interleaved baked voltage update/damping coefficients (`(alpha, beta)`).
    pub bake_alpha_beta: Vector3<NdGpuArray<[f32; 2], 3>>,
    /// The factors of the current update. `None` before the bake.
    pub phi: Option<Arc<CurrentFactors>>,
    /// `None` if no dielectric has loss.
    pub loss: Option<DielectricLoss>,
    /// `None` if the copper is perfect.
    pub copper_loss: Option<CopperLoss>,
}

impl Grid {
    /// Exact byte size of the largest single storage buffer binding allocated by [`Grid::new`] for
    /// `size` (the 3-axis packed `vec2<f32>` buffer `bake_alpha_beta`, with 256-byte slice alignment
    /// matching [`NdGpuArray::new_packed`]). The memory of the absorbing boundary is smaller, even
    /// for one that fills the grid.
    ///
    /// Returns `None` if the grid dimensions overflow `u64`.
    pub fn max_storage_binding_bytes(size: Vector3<usize>) -> Option<u64> {
        const PACKED_ALIGN: u64 = 256;
        let packed_bytes = |shapes: [[usize; 3]; 3], elem_bytes: u64| -> Option<u64> {
            let mut cursor = 0u64;
            for shape in shapes {
                let elems = (shape[0] as u64)
                    .checked_mul(shape[1] as u64)?
                    .checked_mul(shape[2] as u64)?;
                let bytes = elems.checked_mul(elem_bytes)?.max(4);
                let next = cursor.checked_add(bytes)?;
                let rem = next % PACKED_ALIGN;
                cursor = if rem == 0 {
                    next
                } else {
                    next.checked_add(PACKED_ALIGN - rem)?
                };
            }
            Some(cursor)
        };
        let edge_shapes = Axis3D::ALL.map(|axis| axis.edge_shape(size).into_ndarray_shape());
        packed_bytes(edge_shapes, std::mem::size_of::<[f32; 2]>() as u64)
    }

    /// `pml` can't change afterwards, as the grid only has memory for its layers.
    pub fn new(device: wgpu::Device, size: Vector3<usize>, pml: PmlConfig, materials: CellMaterials) -> Self {
        gpu_common::profile_scope!("Grid::new");
        let edge_shapes = Axis3D::ALL.map(|axis| axis.edge_shape(size).into_ndarray_shape());
        let face_shapes = Axis3D::ALL.map(|axis| axis.face_shape(size).into_ndarray_shape());
        let create_edge_gpu_arrays = |label: &str| {
            let [x, y, z] =
                NdGpuArray::<f32, 3>::new_packed(device.clone(), edge_shapes, Some(label), None);
            Vector3 { x, y, z }
        };
        let create_face_gpu_arrays = |label: &str| {
            let [x, y, z] =
                NdGpuArray::<f32, 3>::new_packed(device.clone(), face_shapes, Some(label), None);
            Vector3 { x, y, z }
        };

        let grid_spacing = Vector3::from_axes(|axis| {
            NdGpuArrayBinding::<f32, 1>::new(
                device.clone(),
                [*size.get_axis(axis)],
                Some(&format!("grid_spacing_{}", axis.label())),
                None,
                None,
            )
        });
        let grid_lines = Vector3::from_axes(|axis| {
            NdGpuArrayBinding::<f32, 1>::new(
                device.clone(),
                [*size.get_axis(axis) + 1],
                Some(&format!("grid_lines_{}", axis.label())),
                None,
                None,
            )
        });
        let cpml_e = {
            let shapes = Axis3D::ALL.map(|axis| [*size.get_axis(axis) + 1]);
            let [x, y, z] = NdGpuArrayBinding::<CpmlCoefficients, 1>::new_packed(
                device.clone(),
                shapes,
                Some("cpml_e"),
                None,
            );
            Vector3 { x, y, z }
        };
        let cpml_m = {
            let shapes = Axis3D::ALL.map(|axis| [*size.get_axis(axis)]);
            let [x, y, z] = NdGpuArrayBinding::<CpmlCoefficients, 1>::new_packed(
                device.clone(),
                shapes,
                Some("cpml_m"),
                None,
            );
            Vector3 { x, y, z }
        };

        Self {
            size,
            device: device.clone(),
            dt: 0.0,
            courant_number: DEFAULT_COURANT_NUMBER,
            psi_v: CpmlMemory::new(
                &device,
                "psi_v",
                Vector3::from_axes(|axis| axis.edge_shape(size)),
                &pml.thickness,
            ),
            psi_i: CpmlMemory::new(
                &device,
                "psi_i",
                Vector3::from_axes(|axis| axis.face_shape(size)),
                &pml.thickness,
            ),
            pml,
            grid_spacing,
            grid_lines,
            materials: Arc::new(materials),
            voltage: create_edge_gpu_arrays("voltage"),
            current: create_face_gpu_arrays("current"),
            cpml_e,
            cpml_m,
            bake_rlc: None,
            bake_alpha_beta: {
                let [x, y, z] = NdGpuArray::<[f32; 2], 3>::new_packed(
                    device.clone(),
                    edge_shapes,
                    Some("bake_alpha_beta"),
                    None,
                );
                Vector3 { x, y, z }
            },
            phi: None,
            loss: None,
            copper_loss: None,
        }
    }

    pub fn dt_f32(&self) -> f32 {
        self.dt as f32
    }

    #[track_caller]
    pub fn phi(&self) -> &Arc<CurrentFactors> {
        self.phi.as_ref().expect("the grid is baked")
    }

    pub fn bake_cpml(&mut self) -> FdtdResult<()> {
        if !self.dt.is_finite() || self.dt <= 0.0 {
            return Err(FdtdError::InvalidGrid(format!(
                "Grid::dt must be finite and positive before baking CPML/materials (got {})",
                self.dt
            )));
        }
        let dt = self.dt as f32;
        for axis in Axis3D::ALL {
            let name = axis.label();
            let lines = self.grid_lines.get_axis(axis).cpu.as_slice().ok_or_else(|| {
                FdtdError::InvalidGrid(format!("grid_lines.{name} must be contiguous"))
            })?;
            let cpml_e = self
                .cpml_e
                .get_axis_mut(axis)
                .cpu
                .as_slice_mut()
                .ok_or_else(|| {
                    FdtdError::InvalidGrid(format!("cpml_e.{name} must be contiguous"))
                })?;
            let cpml_m = self
                .cpml_m
                .get_axis_mut(axis)
                .cpu
                .as_slice_mut()
                .ok_or_else(|| {
                    FdtdError::InvalidGrid(format!("cpml_m.{name} must be contiguous"))
                })?;
            bake_cpml_axis(
                lines,
                *self.pml.thickness.get_axis(axis),
                dt,
                &self.pml,
                cpml_e,
                cpml_m,
            )?;
        }
        Ok(())
    }

    /// Encodes zero-copy GPU buffer clears (`encoder.clear_buffer`) for all dynamic electromagnetic
    /// and CPML auxiliary fields (`voltage`, `current`, `psi_v`, `psi_i`), and what dielectrics and
    /// copper with loss remember.
    pub fn encode_clear_fields(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.voltage.x.data, 0, None);
        encoder.clear_buffer(&self.current.x.data, 0, None);
        encoder.clear_buffer(self.psi_v.buffer(), 0, None);
        encoder.clear_buffer(self.psi_i.buffer(), 0, None);
        if let Some(loss) = &self.loss {
            encoder.clear_buffer(&loss.delayed_voltage.x.data, 0, None);
        }
        if let Some(loss) = &self.copper_loss {
            encoder.clear_buffer(&loss.delayed_current, 0, None);
        }
    }

    pub fn target_array(&self, target: FieldTarget) -> &NdGpuArray<f32, 3> {
        match target {
            FieldTarget::Voltage(axis) => self.voltage.get_axis(axis),
            FieldTarget::Current(axis) => self.current.get_axis(axis),
            FieldTarget::Resistance(axis) => {
                self.bake_rlc
                    .as_ref()
                    .expect("R/C/L buffers must be materialized before writing")
                    .resistance
                    .get_axis(axis)
            }
            FieldTarget::Capacitance(axis) => {
                self.bake_rlc
                    .as_ref()
                    .expect("R/C/L buffers must be materialized before writing")
                    .capacitance
                    .get_axis(axis)
            }
            FieldTarget::Inductance(axis) => {
                self.bake_rlc
                    .as_ref()
                    .expect("R/C/L buffers must be materialized before writing")
                    .inductance
                    .get_axis(axis)
            }
            FieldTarget::Alpha(_) | FieldTarget::Beta(_) => {
                unreachable!("Alpha/Beta are read-only interleaved coefficients; use FieldData::target_slice")
            }
            FieldTarget::Phi(axis) => self.phi().on_gpu().get_axis(axis),
            FieldTarget::EpsilonR => self.materials.epsilon_r.on_gpu(),
            FieldTarget::SigmaK => self.materials.sigma_k.on_gpu(),
            FieldTarget::MuR => self.materials.mu_r.on_gpu(),
        }
    }

    /// `courant_number` times the largest stable timestep of these cells, `1 / (c √(1/dx² + 1/dy² + 1/dz²))` with the
    /// smallest cell along each axis. That is exact when the cells are even, and a little low when they aren't.
    /// Materials, resistors and capacitors only allow more. Coils allow less, which
    /// [`DiscreteScene`](crate::DiscreteScene) adds in its own `calculate_minimum_timestep_with_courant`.
    pub fn try_calculate_cfl_timestep(
        dx: &Array1<f32>,
        dy: &Array1<f32>,
        dz: &Array1<f32>,
        courant_number: f64,
    ) -> FdtdResult<f64> {
        if !courant_number.is_finite() || courant_number <= 0.0 || courant_number > 1.0 {
            return Err(FdtdError::InvalidGrid(format!(
                "courant_number must be finite and in (0.0, 1.0] (got {courant_number})"
            )));
        }
        let min_fold = |acc: f64, &x: &f32| acc.min(x as f64);
        let dx_min = dx.fold(f64::INFINITY, min_fold);
        let dy_min = dy.fold(f64::INFINITY, min_fold);
        let dz_min = dz.fold(f64::INFINITY, min_fold);
        if !dx_min.is_finite() || dx_min <= 0.0 {
            return Err(FdtdError::InvalidGrid(
                "min(dx) must be finite and positive".to_owned(),
            ));
        }
        if !dy_min.is_finite() || dy_min <= 0.0 {
            return Err(FdtdError::InvalidGrid(
                "min(dy) must be finite and positive".to_owned(),
            ));
        }
        if !dz_min.is_finite() || dz_min <= 0.0 {
            return Err(FdtdError::InvalidGrid(
                "min(dz) must be finite and positive".to_owned(),
            ));
        }
        const SPEED_OF_LIGHT: f64 = 299_792_458.0;
        let k_max = (dx_min.powi(-2) + dy_min.powi(-2) + dz_min.powi(-2)).sqrt();
        Ok(courant_number / (SPEED_OF_LIGHT * k_max))
    }

    pub fn calculate_cfl_timestep(
        dx: &Array1<f32>,
        dy: &Array1<f32>,
        dz: &Array1<f32>,
        courant_number: f64,
    ) -> f64 {
        Self::try_calculate_cfl_timestep(dx, dy, dz, courant_number)
            .expect("valid grid spacing and courant_number for CFL timestep")
    }
}

impl HasFieldComponents for Grid {
    type Output = NdGpuArray<f32, 3>;

    fn try_get_field_array(&self, field: FieldComponent) -> Option<&Self::Output> {
        match field {
            FieldComponent::Voltage(axis) => Some(self.voltage.get_axis(axis)),
            FieldComponent::Current(axis) => Some(self.current.get_axis(axis)),
            FieldComponent::EdgeCurrent(_) => None,
        }
    }

    fn get_field_shape(&self, field: FieldComponent) -> Vector3<usize> {
        let shape = match field {
            FieldComponent::Voltage(axis) => self.voltage.get_axis(axis).shape,
            FieldComponent::Current(axis) => self.current.get_axis(axis).shape,
            FieldComponent::EdgeCurrent(axis) => self.voltage.get_axis(axis).shape,
        };
        Vector3::from_ndarray_shape(&shape)
    }
}

/// Helper for computing element dimensions of any Yee edge/face/cell field from grid dimensions.
pub fn field_component_shape(grid_size: Vector3<usize>, field: FieldComponent) -> Vector3<usize> {
    match field {
        FieldComponent::Voltage(axis) | FieldComponent::EdgeCurrent(axis) => {
            axis.edge_shape(grid_size)
        }
        FieldComponent::Current(axis) => axis.face_shape(grid_size),
    }
}
