use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use cgmath::{Vector2, Vector3};
use gpu_common::{
    GpuReadback, GpuStream,
    ndgpuarray::{GpuVector3Ref, NdGpuArray, NdGpuArrayBinding},
    primitives::{AsNdArrayShape, Axis3D, HasAxis3D},
};
use ndarray::Array1;

use crate::{
    cpml::{CpmlCoefficients, CpmlPsi, PmlConfig, bake_cpml_axis},
    error::{FdtdError, FdtdResult},
    field_component::{FieldComponent, FieldTarget, HasFieldComponents},
    render::{FieldRenderShader, RgbaImage, TextureSpec, encode_render_to_texture},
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
/// Shared between [`crate::simulation::Simulation`], `OffscreenRenderer`, `FieldStreamer`,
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
    /// Equivalent-circuit edge resistances (`Rx`, `Ry`, `Rz`).
    pub resistance: Vector3<NdGpuArray<f32, 3>>,
    /// Equivalent-circuit edge capacitances (`Cx`, `Cy`, `Cz`).
    pub capacitance: Vector3<NdGpuArray<f32, 3>>,
    /// Equivalent-circuit face inductances (`Lx`, `Ly`, `Lz`).
    pub inductance: Vector3<NdGpuArray<f32, 3>>,
    /// Baked voltage update coefficients (`alpha`).
    pub alpha: Vector3<NdGpuArray<f32, 3>>,
    /// Baked voltage damping coefficients (`beta`).
    pub beta: Vector3<NdGpuArray<f32, 3>>,
    /// Baked current update coefficients (`phi`).
    pub phi: Vector3<NdGpuArray<f32, 3>>,
    /// Cell-centered relative permittivity (`epsilon_r`).
    pub epsilon_r: NdGpuArray<f32, 3>,
    /// Cell-centered electrical conductivity (`sigma_k`).
    pub sigma_k: NdGpuArray<f32, 3>,
    /// Cell-centered relative permeability (`mu_r`).
    pub mu_r: NdGpuArray<f32, 3>,
    /// Shared atomic step counter updated by [`crate::simulation::Simulation::step`].
    pub current_step: Arc<AtomicUsize>,
}

impl FieldData {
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
            resistance: grid.bake_resistance.clone(),
            capacitance: grid.bake_capacitance.clone(),
            inductance: grid.bake_inductance.clone(),
            alpha: grid.bake_alpha.clone(),
            beta: grid.bake_beta.clone(),
            phi: grid.bake_phi.clone(),
            epsilon_r: grid.epsilon_r.gpu.clone(),
            sigma_k: grid.sigma_k.gpu.clone(),
            mu_r: grid.mu_r.gpu.clone(),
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

    /// Returns the underlying GPU buffer for any [`FieldTarget`].
    pub fn target_array(&self, target: FieldTarget) -> &NdGpuArray<f32, 3> {
        match target {
            FieldTarget::Voltage(axis) => self.voltage.get_axis(axis),
            FieldTarget::Current(axis) => self.current.get_axis(axis),
            FieldTarget::Resistance(axis) => self.resistance.get_axis(axis),
            FieldTarget::Capacitance(axis) => self.capacitance.get_axis(axis),
            FieldTarget::Inductance(axis) => self.inductance.get_axis(axis),
            FieldTarget::Alpha(axis) => self.alpha.get_axis(axis),
            FieldTarget::Beta(axis) => self.beta.get_axis(axis),
            FieldTarget::Phi(axis) => self.phi.get_axis(axis),
            FieldTarget::EpsilonR => &self.epsilon_r,
            FieldTarget::SigmaK => &self.sigma_k,
            FieldTarget::MuR => &self.mu_r,
        }
    }

    /// Returns the `(x, y, z)` element dimensions of `target`.
    pub fn target_shape(&self, target: FieldTarget) -> Vector3<usize> {
        Vector3::from_ndarray_shape(&self.target_array(target).shape)
    }

    /// Renders this simulation's live GPU fields into an offscreen 2D texture on `stream` using
    /// `shader` and returns a standalone [`GpuReadback<RgbaImage>`] ticket.
    pub fn render_to_texture<S: FieldRenderShader>(
        &self,
        stream: &GpuStream,
        shader: &mut S,
        spec: TextureSpec,
    ) -> FdtdResult<GpuReadback<RgbaImage>> {
        encode_render_to_texture(self, stream, shader, spec)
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

    fn try_get_field_array_mut(&mut self, field: FieldComponent) -> Option<&mut Self::Output> {
        match field {
            FieldComponent::Voltage(axis) => Some(self.voltage.get_axis_mut(axis)),
            FieldComponent::Current(axis) => Some(self.current.get_axis_mut(axis)),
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
    pub sigma_k: NdGpuArrayBinding<f32, 3>,
    pub epsilon_r: NdGpuArrayBinding<f32, 3>,
    pub mu_r: NdGpuArrayBinding<f32, 3>,
    /// VRAM-only Yee edge voltages (`Vx`, `Vy`, `Vz`).
    pub voltage: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only Yee face currents (`Ix`, `Iy`, `Iz`).
    pub current: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only CPML electric auxiliary fields.
    pub psi_v: Vector3<NdGpuArray<CpmlPsi, 3>>,
    /// VRAM-only CPML magnetic auxiliary fields.
    pub psi_i: Vector3<NdGpuArray<CpmlPsi, 3>>,
    pub cpml_e: Vector3<NdGpuArrayBinding<CpmlCoefficients, 1>>,
    pub cpml_m: Vector3<NdGpuArrayBinding<CpmlCoefficients, 1>>,
    /// VRAM-only baked equivalent-circuit edge resistances (`Rx`, `Ry`, `Rz`).
    pub bake_resistance: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only baked equivalent-circuit edge capacitances (`Cx`, `Cy`, `Cz`).
    pub bake_capacitance: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only baked equivalent-circuit face inductances (`Lx`, `Ly`, `Lz`).
    pub bake_inductance: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only baked voltage update coefficients (`alpha`).
    pub bake_alpha: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only baked voltage damping coefficients (`beta`).
    pub bake_beta: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only baked current update coefficients (`phi`).
    pub bake_phi: Vector3<NdGpuArray<f32, 3>>,
}

impl Grid {
    pub fn new(device: wgpu::Device, size: Vector3<usize>) -> Self {
        let create_cell_array = |label: String| {
            NdGpuArrayBinding::<f32, 3>::new(
                device.clone(),
                [size.z, size.y, size.x],
                Some(&label),
                None,
                None,
            )
        };
        let create_edge_gpu_arrays = |label: String| Vector3 {
            x: NdGpuArray::<f32, 3>::new(
                device.clone(),
                [size.z + 1, size.y + 1, size.x],
                Some(&format!("{label}_x")),
                None,
                None,
            ),
            y: NdGpuArray::<f32, 3>::new(
                device.clone(),
                [size.z + 1, size.y, size.x + 1],
                Some(&format!("{label}_y")),
                None,
                None,
            ),
            z: NdGpuArray::<f32, 3>::new(
                device.clone(),
                [size.z, size.y + 1, size.x + 1],
                Some(&format!("{label}_z")),
                None,
                None,
            ),
        };
        let create_face_gpu_arrays = |label: String| Vector3 {
            x: NdGpuArray::<f32, 3>::new(
                device.clone(),
                [size.z, size.y, size.x + 1],
                Some(&format!("{label}_x")),
                None,
                None,
            ),
            y: NdGpuArray::<f32, 3>::new(
                device.clone(),
                [size.z, size.y + 1, size.x],
                Some(&format!("{label}_y")),
                None,
                None,
            ),
            z: NdGpuArray::<f32, 3>::new(
                device.clone(),
                [size.z + 1, size.y, size.x],
                Some(&format!("{label}_z")),
                None,
                None,
            ),
        };
        let create_edge_psi_arrays = |label: String| Vector3 {
            x: NdGpuArray::<CpmlPsi, 3>::new(
                device.clone(),
                [size.z + 1, size.y + 1, size.x],
                Some(&format!("{label}_x")),
                None,
                None,
            ),
            y: NdGpuArray::<CpmlPsi, 3>::new(
                device.clone(),
                [size.z + 1, size.y, size.x + 1],
                Some(&format!("{label}_y")),
                None,
                None,
            ),
            z: NdGpuArray::<CpmlPsi, 3>::new(
                device.clone(),
                [size.z, size.y + 1, size.x + 1],
                Some(&format!("{label}_z")),
                None,
                None,
            ),
        };
        let create_face_psi_arrays = |label: String| Vector3 {
            x: NdGpuArray::<CpmlPsi, 3>::new(
                device.clone(),
                [size.z, size.y, size.x + 1],
                Some(&format!("{label}_x")),
                None,
                None,
            ),
            y: NdGpuArray::<CpmlPsi, 3>::new(
                device.clone(),
                [size.z, size.y + 1, size.x],
                Some(&format!("{label}_y")),
                None,
                None,
            ),
            z: NdGpuArray::<CpmlPsi, 3>::new(
                device.clone(),
                [size.z + 1, size.y, size.x],
                Some(&format!("{label}_z")),
                None,
                None,
            ),
        };

        let grid_spacing = Vector3 {
            x: NdGpuArrayBinding::<f32, 1>::new(
                device.clone(),
                [size.x],
                Some("grid_spacing_x"),
                None,
                None,
            ),
            y: NdGpuArrayBinding::<f32, 1>::new(
                device.clone(),
                [size.y],
                Some("grid_spacing_y"),
                None,
                None,
            ),
            z: NdGpuArrayBinding::<f32, 1>::new(
                device.clone(),
                [size.z],
                Some("grid_spacing_z"),
                None,
                None,
            ),
        };
        let grid_lines = Vector3 {
            x: NdGpuArrayBinding::<f32, 1>::new(
                device.clone(),
                [size.x + 1],
                Some("grid_lines_x"),
                None,
                None,
            ),
            y: NdGpuArrayBinding::<f32, 1>::new(
                device.clone(),
                [size.y + 1],
                Some("grid_lines_y"),
                None,
                None,
            ),
            z: NdGpuArrayBinding::<f32, 1>::new(
                device.clone(),
                [size.z + 1],
                Some("grid_lines_z"),
                None,
                None,
            ),
        };
        let cpml_e = Vector3 {
            x: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(
                device.clone(),
                [size.x + 1],
                Some("cpml_e_x"),
                None,
                None,
            ),
            y: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(
                device.clone(),
                [size.y + 1],
                Some("cpml_e_y"),
                None,
                None,
            ),
            z: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(
                device.clone(),
                [size.z + 1],
                Some("cpml_e_z"),
                None,
                None,
            ),
        };
        let cpml_m = Vector3 {
            x: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(
                device.clone(),
                [size.x],
                Some("cpml_m_x"),
                None,
                None,
            ),
            y: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(
                device.clone(),
                [size.y],
                Some("cpml_m_y"),
                None,
                None,
            ),
            z: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(
                device.clone(),
                [size.z],
                Some("cpml_m_z"),
                None,
                None,
            ),
        };

        Self {
            size,
            device: device.clone(),
            dt: 0.0,
            courant_number: DEFAULT_COURANT_NUMBER,
            pml: PmlConfig::disabled(),
            grid_spacing,
            grid_lines,
            sigma_k: create_cell_array("sigma_k".to_owned()),
            epsilon_r: create_cell_array("epsilon_r".to_owned()),
            mu_r: create_cell_array("mu_r".to_owned()),
            voltage: create_edge_gpu_arrays("voltage".to_owned()),
            current: create_face_gpu_arrays("current".to_owned()),
            psi_v: create_edge_psi_arrays("psi_v".to_owned()),
            psi_i: create_face_psi_arrays("psi_i".to_owned()),
            cpml_e,
            cpml_m,
            bake_resistance: create_edge_gpu_arrays("bake_resistance".to_owned()),
            bake_capacitance: create_edge_gpu_arrays("bake_capacitance".to_owned()),
            bake_inductance: create_face_gpu_arrays("bake_inductance".to_owned()),
            bake_alpha: create_edge_gpu_arrays("bake_alpha".to_owned()),
            bake_beta: create_edge_gpu_arrays("bake_beta".to_owned()),
            bake_phi: create_face_gpu_arrays("bake_phi".to_owned()),
        }
    }

    pub fn dt_f32(&self) -> f32 {
        self.dt as f32
    }

    pub fn bake_cpml(&mut self) -> FdtdResult<()> {
        if !self.dt.is_finite() || self.dt <= 0.0 {
            return Err(FdtdError::InvalidGrid(format!(
                "Grid::dt must be finite and positive before baking CPML/materials (got {})",
                self.dt
            )));
        }
        let dt = self.dt as f32;
        bake_cpml_axis(
            self.grid_lines.x.cpu.as_slice().ok_or_else(|| {
                FdtdError::InvalidGrid("grid_lines.x must be contiguous".to_owned())
            })?,
            self.pml.thickness.x,
            dt,
            &self.pml,
            self.cpml_e.x.cpu.as_slice_mut().ok_or_else(|| {
                FdtdError::InvalidGrid("cpml_e.x must be contiguous".to_owned())
            })?,
            self.cpml_m.x.cpu.as_slice_mut().ok_or_else(|| {
                FdtdError::InvalidGrid("cpml_m.x must be contiguous".to_owned())
            })?,
        )?;
        bake_cpml_axis(
            self.grid_lines.y.cpu.as_slice().ok_or_else(|| {
                FdtdError::InvalidGrid("grid_lines.y must be contiguous".to_owned())
            })?,
            self.pml.thickness.y,
            dt,
            &self.pml,
            self.cpml_e.y.cpu.as_slice_mut().ok_or_else(|| {
                FdtdError::InvalidGrid("cpml_e.y must be contiguous".to_owned())
            })?,
            self.cpml_m.y.cpu.as_slice_mut().ok_or_else(|| {
                FdtdError::InvalidGrid("cpml_m.y must be contiguous".to_owned())
            })?,
        )?;
        bake_cpml_axis(
            self.grid_lines.z.cpu.as_slice().ok_or_else(|| {
                FdtdError::InvalidGrid("grid_lines.z must be contiguous".to_owned())
            })?,
            self.pml.thickness.z,
            dt,
            &self.pml,
            self.cpml_e.z.cpu.as_slice_mut().ok_or_else(|| {
                FdtdError::InvalidGrid("cpml_e.z must be contiguous".to_owned())
            })?,
            self.cpml_m.z.cpu.as_slice_mut().ok_or_else(|| {
                FdtdError::InvalidGrid("cpml_m.z must be contiguous".to_owned())
            })?,
        )?;
        Ok(())
    }

    /// Encodes zero-copy GPU buffer clears (`encoder.clear_buffer`) for all dynamic electromagnetic
    /// and CPML auxiliary fields (`voltage`, `current`, `psi_v`, `psi_i`).
    pub fn encode_clear_fields(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.voltage.x.data, 0, None);
        encoder.clear_buffer(&self.voltage.y.data, 0, None);
        encoder.clear_buffer(&self.voltage.z.data, 0, None);
        encoder.clear_buffer(&self.current.x.data, 0, None);
        encoder.clear_buffer(&self.current.y.data, 0, None);
        encoder.clear_buffer(&self.current.z.data, 0, None);
        encoder.clear_buffer(&self.psi_v.x.data, 0, None);
        encoder.clear_buffer(&self.psi_v.y.data, 0, None);
        encoder.clear_buffer(&self.psi_v.z.data, 0, None);
        encoder.clear_buffer(&self.psi_i.x.data, 0, None);
        encoder.clear_buffer(&self.psi_i.y.data, 0, None);
        encoder.clear_buffer(&self.psi_i.z.data, 0, None);
    }

    pub fn target_array(&self, target: FieldTarget) -> &NdGpuArray<f32, 3> {
        match target {
            FieldTarget::Voltage(axis) => self.voltage.get_axis(axis),
            FieldTarget::Current(axis) => self.current.get_axis(axis),
            FieldTarget::Resistance(axis) => self.bake_resistance.get_axis(axis),
            FieldTarget::Capacitance(axis) => self.bake_capacitance.get_axis(axis),
            FieldTarget::Inductance(axis) => self.bake_inductance.get_axis(axis),
            FieldTarget::Alpha(axis) => self.bake_alpha.get_axis(axis),
            FieldTarget::Beta(axis) => self.bake_beta.get_axis(axis),
            FieldTarget::Phi(axis) => self.bake_phi.get_axis(axis),
            FieldTarget::EpsilonR => &self.epsilon_r.gpu,
            FieldTarget::SigmaK => &self.sigma_k.gpu,
            FieldTarget::MuR => &self.mu_r.gpu,
        }
    }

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
        let k_max = 1.0 / dx_min + 1.0 / dy_min + 1.0 / dz_min;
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

    fn try_get_field_array_mut(&mut self, field: FieldComponent) -> Option<&mut Self::Output> {
        match field {
            FieldComponent::Voltage(axis) => Some(self.voltage.get_axis_mut(axis)),
            FieldComponent::Current(axis) => Some(self.current.get_axis_mut(axis)),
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
        FieldComponent::Voltage(Axis3D::X) | FieldComponent::EdgeCurrent(Axis3D::X) => {
            Vector3::new(grid_size.x, grid_size.y + 1, grid_size.z + 1)
        }
        FieldComponent::Voltage(Axis3D::Y) | FieldComponent::EdgeCurrent(Axis3D::Y) => {
            Vector3::new(grid_size.x + 1, grid_size.y, grid_size.z + 1)
        }
        FieldComponent::Voltage(Axis3D::Z) | FieldComponent::EdgeCurrent(Axis3D::Z) => {
            Vector3::new(grid_size.x + 1, grid_size.y + 1, grid_size.z)
        }
        FieldComponent::Current(Axis3D::X) => {
            Vector3::new(grid_size.x + 1, grid_size.y, grid_size.z)
        }
        FieldComponent::Current(Axis3D::Y) => {
            Vector3::new(grid_size.x, grid_size.y + 1, grid_size.z)
        }
        FieldComponent::Current(Axis3D::Z) => {
            Vector3::new(grid_size.x, grid_size.y, grid_size.z + 1)
        }
    }
}
