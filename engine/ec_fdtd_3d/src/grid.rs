use cgmath::Vector3;
use ndarray::{Dim, Dimension, Ix};
use gpu_common::ndgpuarray::NdGpuArrayBinding;

#[derive(Clone)]
pub struct Grid {
    pub size: Vector3<usize>,
    pub dt: f32,
    pub device: wgpu::Device,
    pub grid_lines: Vector3<NdGpuArrayBinding<f32, 1>>,
    pub grid_spacing: Vector3<NdGpuArrayBinding<f32, 1>>,
    pub sigma_k: NdGpuArrayBinding<f32, 3>,
    pub epsilon_r: NdGpuArrayBinding<f32, 3>,
    pub mu_r: NdGpuArrayBinding<f32, 3>,
    pub voltage: Vector3<NdGpuArrayBinding<f32, 3>>,
    pub current: Vector3<NdGpuArrayBinding<f32, 3>>,
    pub bake_resistance: Vector3<NdGpuArrayBinding<f32, 3>>,
    pub bake_capacitance: Vector3<NdGpuArrayBinding<f32, 3>>,
    pub bake_inductance: Vector3<NdGpuArrayBinding<f32, 3>>,
    pub bake_alpha: Vector3<NdGpuArrayBinding<f32, 3>>,
    pub bake_beta: Vector3<NdGpuArrayBinding<f32, 3>>,
    pub bake_phi: Vector3<NdGpuArrayBinding<f32, 3>>,
    pub readback_buffer: wgpu::Buffer,
}

impl Grid {
    pub fn new(device: wgpu::Device, size: Vector3<usize>) -> Self {
        let create_cell_array = |label: String| {
            NdGpuArrayBinding::<f32, 3>::new(device.clone(), [size.z, size.y, size.x], Some(&label), None, None)
        };
        let create_edge_arrays = |label: String| {
            Vector3 {
                x: NdGpuArrayBinding::<f32, 3>::new(device.clone(), [size.z+1,size.y+1,size.x], Some(&format!("{label}_x")), None, None),
                y: NdGpuArrayBinding::<f32, 3>::new(device.clone(), [size.z+1,size.y,size.x+1], Some(&format!("{label}_y")), None, None),
                z: NdGpuArrayBinding::<f32, 3>::new(device.clone(), [size.z,size.y+1,size.x+1], Some(&format!("{label}_z")), None, None),
            }
        };
        let create_face_arrays = |label: String| {
            Vector3 {
                x: NdGpuArrayBinding::<f32, 3>::new(device.clone(), [size.z,size.y,size.x+1], Some(&format!("{label}_x")), None, None),
                y: NdGpuArrayBinding::<f32, 3>::new(device.clone(), [size.z,size.y+1,size.x], Some(&format!("{label}_y")), None, None),
                z: NdGpuArrayBinding::<f32, 3>::new(device.clone(), [size.z+1,size.y,size.x], Some(&format!("{label}_z")), None, None),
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
        let sigma_k = create_cell_array("sigma_k".to_owned());
        let epsilon_r = create_cell_array("epsilon_r".to_owned());
        let mu_r = create_cell_array("mu_r".to_owned());
        let voltage = create_edge_arrays("voltage".to_owned());
        let current = create_face_arrays("current".to_owned());
        let bake_resistance = create_edge_arrays("bake_resistance".to_owned());
        let bake_capacitance = create_edge_arrays("bake_capacitance".to_owned());
        let bake_inductance = create_face_arrays("bake_inductance".to_owned());
        let bake_alpha = create_edge_arrays("bake_alpha".to_owned());
        let bake_beta = create_edge_arrays("bake_beta".to_owned());
        let bake_phi = create_face_arrays("bake_phi".to_owned());

        let max_size_bytes = [
            get_vec3_max_size_bytes(&grid_spacing),
            get_vec3_max_size_bytes(&grid_spacing),
            sigma_k.gpu.data.size(),
            epsilon_r.gpu.data.size(),
            mu_r.gpu.data.size(),
            get_vec3_max_size_bytes(&voltage),
            get_vec3_max_size_bytes(&current),
            get_vec3_max_size_bytes(&bake_resistance),
            get_vec3_max_size_bytes(&bake_capacitance),
            get_vec3_max_size_bytes(&bake_inductance),
            get_vec3_max_size_bytes(&bake_alpha),
            get_vec3_max_size_bytes(&bake_beta),
            get_vec3_max_size_bytes(&bake_phi),
        ].iter().max().copied().unwrap();

        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_buffer"),
            size: max_size_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Self {
            size,
            device: device.clone(),
            dt: 0.0,
            grid_spacing,
            grid_lines,
            sigma_k,
            epsilon_r,
            mu_r,
            voltage,
            current,
            bake_resistance,
            bake_capacitance,
            bake_inductance,
            bake_alpha,
            bake_beta,
            bake_phi,
            readback_buffer,
        }
    }

    pub fn calculate_minimum_timestep(&self) -> f32 {
        // https://en.wikipedia.org/wiki/Courant%E2%80%93Friedrichs%E2%80%93Lewy_condition#The_two_and_general_n-dimensional_case
        // satisfy courant criteria
        // Cmax >= dt*sum(ui/xi), u = speed, x = distance
        // Cmax >= dt*(c/dx + c/dy + c/dz)
        // dt <= Cmax/[c*(1/dx+1/dy+1/dz)]
        // For an explicit time marching solver Cmax=1
        // dt <= Cmax/[c*(1/dx+1/dy+1/dz)]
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
        const COURANT_NUMBER_MAX: f32 = 0.98; // slightly less than 1 to guarantee stability
        const SPEED_OF_LIGHT: f32 = 299792458.0;
        let k_max: f32 = 1.0/dx_min + 1.0/dy_min + 1.0/dz_min;
        let dt_max = COURANT_NUMBER_MAX/(SPEED_OF_LIGHT*k_max);
        dt_max
    }

    pub fn init_unit_empty(&mut self) {
        let grid_spacing = 1.0;
        self.grid_spacing.x.cpu.fill(grid_spacing);
        self.grid_spacing.y.cpu.fill(grid_spacing);
        self.grid_spacing.z.cpu.fill(grid_spacing);
        for (i, v) in self.grid_lines.x.cpu.indexed_iter_mut() {
            *v = i as f32 * grid_spacing;
        }
        for (i, v) in self.grid_lines.y.cpu.indexed_iter_mut() {
            *v = i as f32 * grid_spacing;
        }
        for (i, v) in self.grid_lines.z.cpu.indexed_iter_mut() {
            *v = i as f32 * grid_spacing;
        }
        self.epsilon_r.cpu.fill(1.0);
        self.mu_r.cpu.fill(1.0);
        self.sigma_k.cpu.fill(0.0);
        self.dt = self.calculate_minimum_timestep();
    }
}

fn get_vec3_max_size_bytes<T: bytemuck::Pod, const N: usize>(buffers: &Vector3<NdGpuArrayBinding<T, N>>) -> u64
where
    Dim<[Ix; N]>: Dimension
{
    [
        buffers.x.gpu.data.size(),
        buffers.y.gpu.data.size(),
        buffers.z.gpu.data.size(),
    ].iter().max().copied().unwrap()
}