use std::sync::{Arc, OnceLock};
use cgmath::{Vector2, Vector3};
use ndarray::{Array1, Dim, Dimension, Ix};
use gpu_common::{
    ndgpuarray::{GpuVector3Ref, NdGpuArray, NdGpuArrayBinding},
    primitives::HasAxis3D,
};
use crate::{
    cpml::{CpmlCoefficients, CpmlPsi, PmlConfig, bake_cpml_axis},
    probes::FieldComponent,
};

/// Standard reference electromagnetic material constants.
pub const AIR_EPSILON_R: f32 = 1.0;
pub const FR4_EPSILON_R: f32 = 4.4;
pub const VACUUM_MU_R: f32 = 1.0;
pub const COPPER_SIGMA: f32 = 5.8e7;
/// Default Courant-Friedrichs-Lewy (CFL) stability factor (slightly below 1.0 for stability).
pub const DEFAULT_COURANT_NUMBER: f32 = 0.98;

/// Cheap, `Clone`-able GPU handle view of the 3 cell-centered material arrays on a [`Grid`].
#[derive(Clone, Debug)]
pub struct MaterialFieldViews {
    pub epsilon_r: NdGpuArray<f32, 3>,
    pub sigma_k: NdGpuArray<f32, 3>,
    pub mu_r: NdGpuArray<f32, 3>,
}

/// Cheap, `Clone`-able, `'static` zero-copy handle to a simulation's GPU field and material buffers
/// plus 1D physical axis metadata.
///
/// Decouples visualisers (`visualiser_ui`), `OffscreenRenderer`, `FieldStreamer`, and external
/// Python/WASM render loops from borrowing or owning `&mut Simulation`.
#[derive(Clone, Debug)]
pub struct FieldView {
    pub grid_size: Vector3<usize>,
    pub dt: f32,
    pub physical_min: Vector2<f32>,
    pub physical_extent: Vector2<f32>,
    pub x_lines_cpu: Vec<f32>,
    pub y_lines_cpu: Vec<f32>,
    pub z_lines_cpu: Vec<f32>,
    pub grid_lines: Vector3<NdGpuArray<f32, 1>>,
    pub voltage: Vector3<NdGpuArray<f32, 3>>,
    pub current: Vector3<NdGpuArray<f32, 3>>,
    pub cell: MaterialFieldViews,
}

impl FieldView {
    pub fn from_grid(grid: &Grid) -> Self {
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
            physical_min,
            physical_extent,
            x_lines_cpu,
            y_lines_cpu,
            z_lines_cpu,
            grid_lines: grid.grid_lines.as_vec_ref().map(|x| x.clone()),
            voltage: grid.voltage.clone(),
            current: grid.current.clone(),
            cell: MaterialFieldViews {
                epsilon_r: grid.epsilon_r.gpu.clone(),
                sigma_k: grid.sigma_k.gpu.clone(),
                mu_r: grid.mu_r.gpu.clone(),
            },
        }
    }

    pub fn field_array(&self, component: FieldComponent) -> &NdGpuArray<f32, 3> {
        match component {
            FieldComponent::Voltage(axis) => self.voltage.get_axis(axis),
            FieldComponent::Current(axis) => self.current.get_axis(axis),
        }
    }

    pub fn field_shape(&self, component: FieldComponent) -> [usize; 3] {
        self.field_array(component).shape
    }
}

impl From<&Grid> for FieldView {
    fn from(grid: &Grid) -> Self {
        Self::from_grid(grid)
    }
}

#[derive(Clone)]
pub struct Grid {
    pub size: Vector3<usize>,
    pub dt: f32,
    /// Courant stability factor in `(0.0, 1.0]` used by [`Grid::calculate_minimum_timestep`].
    pub courant_number: f32,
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
    /// VRAM-only baked equivalent-circuit edge resistances.
    pub bake_resistance: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only baked equivalent-circuit edge capacitances.
    pub bake_capacitance: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only baked equivalent-circuit face inductances.
    pub bake_inductance: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only baked voltage update coefficients (`alpha`).
    pub bake_alpha: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only baked voltage damping coefficients (`beta`).
    pub bake_beta: Vector3<NdGpuArray<f32, 3>>,
    /// VRAM-only baked current update coefficients (`phi`).
    pub bake_phi: Vector3<NdGpuArray<f32, 3>>,
    max_readback_bytes: u64,
    readback_buffer: Arc<OnceLock<wgpu::Buffer>>,
}

impl Grid {
    pub fn new(device: wgpu::Device, size: Vector3<usize>) -> Self {
        let create_cell_array = |label: String| {
            NdGpuArrayBinding::<f32, 3>::new(device.clone(), [size.z, size.y, size.x], Some(&label), None, None)
        };
        let create_edge_gpu_arrays = |label: String| {
            Vector3 {
                x: NdGpuArray::<f32, 3>::new(device.clone(), [size.z+1,size.y+1,size.x], Some(&format!("{label}_x")), None, None),
                y: NdGpuArray::<f32, 3>::new(device.clone(), [size.z+1,size.y,size.x+1], Some(&format!("{label}_y")), None, None),
                z: NdGpuArray::<f32, 3>::new(device.clone(), [size.z,size.y+1,size.x+1], Some(&format!("{label}_z")), None, None),
            }
        };
        let create_face_gpu_arrays = |label: String| {
            Vector3 {
                x: NdGpuArray::<f32, 3>::new(device.clone(), [size.z,size.y,size.x+1], Some(&format!("{label}_x")), None, None),
                y: NdGpuArray::<f32, 3>::new(device.clone(), [size.z,size.y+1,size.x], Some(&format!("{label}_y")), None, None),
                z: NdGpuArray::<f32, 3>::new(device.clone(), [size.z+1,size.y,size.x], Some(&format!("{label}_z")), None, None),
            }
        };
        let create_edge_psi_arrays = |label: String| {
            Vector3 {
                x: NdGpuArray::<CpmlPsi, 3>::new(device.clone(), [size.z+1,size.y+1,size.x], Some(&format!("{label}_x")), None, None),
                y: NdGpuArray::<CpmlPsi, 3>::new(device.clone(), [size.z+1,size.y,size.x+1], Some(&format!("{label}_y")), None, None),
                z: NdGpuArray::<CpmlPsi, 3>::new(device.clone(), [size.z,size.y+1,size.x+1], Some(&format!("{label}_z")), None, None),
            }
        };
        let create_face_psi_arrays = |label: String| {
            Vector3 {
                x: NdGpuArray::<CpmlPsi, 3>::new(device.clone(), [size.z,size.y,size.x+1], Some(&format!("{label}_x")), None, None),
                y: NdGpuArray::<CpmlPsi, 3>::new(device.clone(), [size.z,size.y+1,size.x], Some(&format!("{label}_y")), None, None),
                z: NdGpuArray::<CpmlPsi, 3>::new(device.clone(), [size.z+1,size.y,size.x], Some(&format!("{label}_z")), None, None),
            }
        };

        let grid_spacing = Vector3 {
            x: NdGpuArrayBinding::<f32, 1>::new(device.clone(), [size.x], Some("grid_spacing_x"), None, None),
            y: NdGpuArrayBinding::<f32, 1>::new(device.clone(), [size.y], Some("grid_spacing_y"), None, None),
            z: NdGpuArrayBinding::<f32, 1>::new(device.clone(), [size.z], Some("grid_spacing_z"), None, None),
        };
        let grid_lines = Vector3 {
            x: NdGpuArrayBinding::<f32, 1>::new(device.clone(), [size.x+1], Some("grid_lines_x"), None, None),
            y: NdGpuArrayBinding::<f32, 1>::new(device.clone(), [size.y+1], Some("grid_lines_y"), None, None),
            z: NdGpuArrayBinding::<f32, 1>::new(device.clone(), [size.z+1], Some("grid_lines_z"), None, None),
        };
        let cpml_e = Vector3 {
            x: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(device.clone(), [size.x+1], Some("cpml_e_x"), None, None),
            y: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(device.clone(), [size.y+1], Some("cpml_e_y"), None, None),
            z: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(device.clone(), [size.z+1], Some("cpml_e_z"), None, None),
        };
        let cpml_m = Vector3 {
            x: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(device.clone(), [size.x], Some("cpml_m_x"), None, None),
            y: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(device.clone(), [size.y], Some("cpml_m_y"), None, None),
            z: NdGpuArrayBinding::<CpmlCoefficients, 1>::new(device.clone(), [size.z], Some("cpml_m_z"), None, None),
        };
        let sigma_k = create_cell_array("sigma_k".to_owned());
        let epsilon_r = create_cell_array("epsilon_r".to_owned());
        let mu_r = create_cell_array("mu_r".to_owned());
        let voltage = create_edge_gpu_arrays("voltage".to_owned());
        let current = create_face_gpu_arrays("current".to_owned());
        let psi_v = create_edge_psi_arrays("psi_v".to_owned());
        let psi_i = create_face_psi_arrays("psi_i".to_owned());
        let bake_resistance = create_edge_gpu_arrays("bake_resistance".to_owned());
        let bake_capacitance = create_edge_gpu_arrays("bake_capacitance".to_owned());
        let bake_inductance = create_face_gpu_arrays("bake_inductance".to_owned());
        let bake_alpha = create_edge_gpu_arrays("bake_alpha".to_owned());
        let bake_beta = create_edge_gpu_arrays("bake_beta".to_owned());
        let bake_phi = create_face_gpu_arrays("bake_phi".to_owned());

        let max_readback_bytes = [
            get_vec3_binding_max_size_bytes(&grid_spacing),
            get_vec3_binding_max_size_bytes(&grid_lines),
            get_vec3_binding_max_size_bytes(&cpml_e),
            get_vec3_binding_max_size_bytes(&cpml_m),
            sigma_k.gpu.data.size(),
            epsilon_r.gpu.data.size(),
            mu_r.gpu.data.size(),
            get_vec3_gpu_max_size_bytes(&voltage),
            get_vec3_gpu_max_size_bytes(&current),
            get_vec3_gpu_max_size_bytes(&psi_v),
            get_vec3_gpu_max_size_bytes(&psi_i),
            get_vec3_gpu_max_size_bytes(&bake_resistance),
            get_vec3_gpu_max_size_bytes(&bake_capacitance),
            get_vec3_gpu_max_size_bytes(&bake_inductance),
            get_vec3_gpu_max_size_bytes(&bake_alpha),
            get_vec3_gpu_max_size_bytes(&bake_beta),
            get_vec3_gpu_max_size_bytes(&bake_phi),
        ].iter().max().copied().unwrap();

        Self {
            size,
            device: device.clone(),
            dt: 0.0,
            courant_number: DEFAULT_COURANT_NUMBER,
            pml: PmlConfig::disabled(),
            grid_spacing,
            grid_lines,
            sigma_k,
            epsilon_r,
            mu_r,
            voltage,
            current,
            psi_v,
            psi_i,
            cpml_e,
            cpml_m,
            bake_resistance,
            bake_capacitance,
            bake_inductance,
            bake_alpha,
            bake_beta,
            bake_phi,
            max_readback_bytes,
            readback_buffer: Arc::new(OnceLock::new()),
        }
    }

    /// Lazily allocates and returns the shared `MAP_READ` staging buffer used for full-grid GPU
    /// readbacks. Headless probe-only runs never allocate this buffer.
    pub fn readback_buffer(&self) -> &wgpu::Buffer {
        self.readback_buffer.get_or_init(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback_buffer"),
                size: self.max_readback_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        })
    }

    /// Returns `true` if the lazy full-grid `MAP_READ` staging buffer has been allocated.
    pub fn has_readback_buffer(&self) -> bool {
        self.readback_buffer.get().is_some()
    }

    /// Sets potentially non-uniform 1D cell spacings `dx`, `dy`, `dz` (lengths `size.x`, `size.y`,
    /// `size.z`), recomputes cumulative `grid_lines`, and updates the CFL timestep `dt`.
    pub fn set_spacing(
        &mut self,
        dx: Array1<f32>,
        dy: Array1<f32>,
        dz: Array1<f32>,
    ) -> Result<(), String> {
        if dx.len() != self.size.x || dy.len() != self.size.y || dz.len() != self.size.z {
            return Err(format!(
                "Grid spacing lengths ({}, {}, {}) must match grid size ({}, {}, {})",
                dx.len(),
                dy.len(),
                dz.len(),
                self.size.x,
                self.size.y,
                self.size.z
            ));
        }
        if dx
            .iter()
            .chain(dy.iter())
            .chain(dz.iter())
            .any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err("All grid spacing entries must be finite and positive".to_owned());
        }

        self.grid_spacing.x.cpu = dx;
        self.grid_spacing.y.cpu = dy;
        self.grid_spacing.z.cpu = dz;

        Self::rebuild_grid_lines(&self.grid_spacing.x.cpu, &mut self.grid_lines.x.cpu);
        Self::rebuild_grid_lines(&self.grid_spacing.y.cpu, &mut self.grid_lines.y.cpu);
        Self::rebuild_grid_lines(&self.grid_spacing.z.cpu, &mut self.grid_lines.z.cpu);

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

    pub fn bake_cpml(&mut self) {
        assert!(
            self.dt.is_finite() && self.dt > 0.0,
            "Grid::dt must be finite and positive before baking CPML/materials (got {}); \
             call init_uniform_empty(), init_unit_empty(), or set_spacing() first",
            self.dt
        );
        bake_cpml_axis(
            self.grid_lines.x.cpu.as_slice().expect("grid_lines.x must be contiguous"),
            self.pml.thickness.x,
            self.dt,
            &self.pml,
            self.cpml_e.x.cpu.as_slice_mut().expect("cpml_e.x must be contiguous"),
            self.cpml_m.x.cpu.as_slice_mut().expect("cpml_m.x must be contiguous"),
        );
        bake_cpml_axis(
            self.grid_lines.y.cpu.as_slice().expect("grid_lines.y must be contiguous"),
            self.pml.thickness.y,
            self.dt,
            &self.pml,
            self.cpml_e.y.cpu.as_slice_mut().expect("cpml_e.y must be contiguous"),
            self.cpml_m.y.cpu.as_slice_mut().expect("cpml_m.y must be contiguous"),
        );
        bake_cpml_axis(
            self.grid_lines.z.cpu.as_slice().expect("grid_lines.z must be contiguous"),
            self.pml.thickness.z,
            self.dt,
            &self.pml,
            self.cpml_e.z.cpu.as_slice_mut().expect("cpml_e.z must be contiguous"),
            self.cpml_m.z.cpu.as_slice_mut().expect("cpml_m.z must be contiguous"),
        );
    }

    /// Returns a cheap, `Clone`-able [`FieldView`] of this grid's GPU buffers and 1D axis lines.
    pub fn field_view(&self) -> FieldView {
        FieldView::from_grid(self)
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

    /// Zeroes all dynamic electromagnetic and CPML auxiliary GPU buffers directly on the GPU.
    pub fn clear_fields_on_gpu(&self, queue: &wgpu::Queue) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("grid:clear_fields_on_gpu"),
            });
        self.encode_clear_fields(&mut encoder);
        queue.submit([encoder.finish()]);
    }

    /// Updates [`Grid::courant_number`] (must be finite and in `(0.0, 1.0]`) and recomputes
    /// [`Grid::dt`] if grid spacings have already been initialized.
    pub fn set_courant_number(&mut self, courant_number: f32) -> Result<f32, String> {
        if !courant_number.is_finite() || courant_number <= 0.0 || courant_number > 1.0 {
            return Err(format!(
                "courant_number must be finite and in (0.0, 1.0] (got {courant_number})"
            ));
        }
        self.courant_number = courant_number;
        let min_fold = |acc: f32, x: &f32| acc.min(*x);
        let dx_min = self.grid_spacing.x.cpu.fold(f32::INFINITY, min_fold);
        let dy_min = self.grid_spacing.y.cpu.fold(f32::INFINITY, min_fold);
        let dz_min = self.grid_spacing.z.cpu.fold(f32::INFINITY, min_fold);
        if dx_min > 0.0
            && dy_min > 0.0
            && dz_min > 0.0
            && dx_min.is_finite()
            && dy_min.is_finite()
            && dz_min.is_finite()
        {
            self.dt = self.calculate_minimum_timestep_with_courant(courant_number);
        }
        Ok(self.dt)
    }

    /// Calculates the maximum stable FDTD timestep for the current grid spacings using a custom
    /// Courant stability factor `courant_number` in `(0.0, 1.0]`.
    pub fn calculate_minimum_timestep_with_courant(&self, courant_number: f32) -> f32 {
        assert!(
            courant_number.is_finite() && courant_number > 0.0 && courant_number <= 1.0,
            "courant_number must be finite and in (0.0, 1.0] (got {courant_number})"
        );
        // https://en.wikipedia.org/wiki/Courant%E2%80%93Friedrichs%E2%80%93Lewy_condition#The_two_and_general_n-dimensional_case
        // satisfy courant criteria
        // Cmax >= dt*sum(ui/xi), u = speed, x = distance
        // Cmax >= dt*(c/dx + c/dy + c/dz)
        // dt <= Cmax/[c*(1/dx+1/dy+1/dz)]
        // For an explicit time marching solver Cmax=1
        // dt(max) = Cmax/[c*(1/dx(min)+1/dy(min)+1/dz(min))]
        let min_fold = |acc: f32, x: &f32| acc.min(*x);
        let dx_min = self.grid_spacing.x.cpu.fold(f32::INFINITY, min_fold);
        let dy_min = self.grid_spacing.y.cpu.fold(f32::INFINITY, min_fold);
        let dz_min = self.grid_spacing.z.cpu.fold(f32::INFINITY, min_fold);
        assert!(dx_min > 0.0, "min(dx) is zero or less but must have a finite positive cell dimension");
        assert!(dy_min > 0.0, "min(dy) is zero or less but must have a finite positive cell dimension");
        assert!(dz_min > 0.0, "min(dz) is zero or less but must have a finite positive cell dimension");
        assert!(dx_min.is_finite(), "dx is not finite since no grid spacings provided");
        assert!(dy_min.is_finite(), "dy is not finite since no grid spacings provided");
        assert!(dz_min.is_finite(), "dz is not finite since no grid spacings provided");
        const SPEED_OF_LIGHT: f32 = 299792458.0;
        let k_max: f32 = 1.0 / dx_min + 1.0 / dy_min + 1.0 / dz_min;

        courant_number / (SPEED_OF_LIGHT * k_max)
    }

    /// Calculates the maximum stable FDTD timestep using [`Grid::courant_number`] (defaults to
    /// [`DEFAULT_COURANT_NUMBER`] = `0.98`).
    pub fn calculate_minimum_timestep(&self) -> f32 {
        self.calculate_minimum_timestep_with_courant(self.courant_number)
    }

    pub fn init_uniform_empty(&mut self, spacing: Vector3<f32>) {
        assert!(spacing.x > 0.0 && spacing.x.is_finite(), "spacing.x must be finite and positive");
        assert!(spacing.y > 0.0 && spacing.y.is_finite(), "spacing.y must be finite and positive");
        assert!(spacing.z > 0.0 && spacing.z.is_finite(), "spacing.z must be finite and positive");
        self.grid_spacing.x.cpu.fill(spacing.x);
        self.grid_spacing.y.cpu.fill(spacing.y);
        self.grid_spacing.z.cpu.fill(spacing.z);
        for (i, v) in self.grid_lines.x.cpu.indexed_iter_mut() {
            *v = i as f32 * spacing.x;
        }
        for (i, v) in self.grid_lines.y.cpu.indexed_iter_mut() {
            *v = i as f32 * spacing.y;
        }
        for (i, v) in self.grid_lines.z.cpu.indexed_iter_mut() {
            *v = i as f32 * spacing.z;
        }
        self.epsilon_r.cpu.fill(1.0);
        self.mu_r.cpu.fill(1.0);
        self.sigma_k.cpu.fill(0.0);
        self.dt = self.calculate_minimum_timestep();
    }

    pub fn init_unit_empty(&mut self) {
        self.init_uniform_empty(Vector3::new(1.0, 1.0, 1.0));
    }
}

fn get_vec3_binding_max_size_bytes<T: bytemuck::Pod, const N: usize>(
    buffers: &Vector3<NdGpuArrayBinding<T, N>>,
) -> u64
where
    Dim<[Ix; N]>: Dimension,
{
    [
        buffers.x.gpu.data.size(),
        buffers.y.gpu.data.size(),
        buffers.z.gpu.data.size(),
    ]
    .iter()
    .max()
    .copied()
    .unwrap()
}

fn get_vec3_gpu_max_size_bytes<T, const N: usize>(buffers: &Vector3<NdGpuArray<T, N>>) -> u64 {
    [
        buffers.x.data.size(),
        buffers.y.data.size(),
        buffers.z.data.size(),
    ]
    .iter()
    .max()
    .copied()
    .unwrap()
}