use ndarray::{Array1, Array3};
use cgmath::Vector3;
use gpu_common::ndgpuarray::NdGpuArray;

pub struct CpuGrid {
    pub size: Vector3<usize>,
    pub grid_spacing: Vector3<Array1<f32>>,
    pub grid_lines: Vector3<Array1<f32>>,
    pub dt: f32,
    pub sigma_k: Array3<f32>,
    pub epsilon_r: Array3<f32>,
    pub mu_r: Array3<f32>,
    pub voltage: Vector3<Array3<f32>>,
    pub current: Vector3<Array3<f32>>,
    pub bake_resistance: Vector3<Array3<f32>>,
    pub bake_capacitance: Vector3<Array3<f32>>,
    pub bake_inductance: Vector3<Array3<f32>>,
    pub bake_alpha: Vector3<Array3<f32>>,
    pub bake_beta: Vector3<Array3<f32>>,
    pub bake_phi: Vector3<Array3<f32>>,
}

impl CpuGrid {
    pub fn new(size: Vector3<usize>) -> Self {
        let create_cell_array = || {
            Array3::<f32>::default([size.z, size.y, size.x])
        };
        let create_edge_arrays = || {
            Vector3 {
                x: Array3::<f32>::default([size.z+1,size.y+1,size.x]),
                y: Array3::<f32>::default([size.z+1,size.y,size.x+1]),
                z: Array3::<f32>::default([size.z,size.y+1,size.x+1]),
            }
        };
        let create_face_arrays = || {
            Vector3 {
                x: Array3::<f32>::default([size.z,size.y,size.x+1]),
                y: Array3::<f32>::default([size.z,size.y,size.x+1]),
                z: Array3::<f32>::default([size.z+1,size.y,size.x]),
            }
        };
        let grid_spacing = Vector3 {
            x: Array1::<f32>::default([size.x]),
            y: Array1::<f32>::default([size.y]),
            z: Array1::<f32>::default([size.z]),
        };
        let grid_lines = Vector3 {
            x: Array1::<f32>::default([size.x+1]),
            y: Array1::<f32>::default([size.y+1]),
            z: Array1::<f32>::default([size.z+1]),
        };

        Self {
            size,
            dt: 0.0,
            grid_spacing,
            grid_lines,
            sigma_k: create_cell_array(),
            epsilon_r: create_cell_array(),
            mu_r: create_cell_array(),
            voltage: create_edge_arrays(),
            current: create_face_arrays(),
            bake_resistance: create_edge_arrays(),
            bake_capacitance: create_edge_arrays(),
            bake_inductance: create_face_arrays(),
            bake_alpha: create_edge_arrays(),
            bake_beta: create_edge_arrays(),
            bake_phi: create_face_arrays(),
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
        let dx_min = self.grid_spacing.x.fold(f32::INFINITY, min_fold);
        let dy_min = self.grid_spacing.y.fold(f32::INFINITY, min_fold);
        let dz_min = self.grid_spacing.z.fold(f32::INFINITY, min_fold);
        assert!(dx_min > 0.0, "min(dx) is zero or less but must have a finite positive cell dimension");
        assert!(dy_min > 0.0, "min(dy) is zero or less but must have a finite positive cell dimension");
        assert!(dz_min > 0.0, "min(dz) is zero or less but must have a finite positive cell dimension");
        const COURANT_NUMBER_MAX: f32 = 0.98; // slightly less than 1 to guarantee stability
        const SPEED_OF_LIGHT: f32 = 299792458.0;
        let k_max: f32 = 1.0/dx_min + 1.0/dy_min + 1.0/dz_min;
        let dt_max = COURANT_NUMBER_MAX/(SPEED_OF_LIGHT*k_max);
        dt_max
  }
}


pub struct GpuGrid {
    pub size: Vector3<usize>,
    pub device: wgpu::Device,
    pub grid_lines: Vector3<NdGpuArray<f32, 1>>,
    pub grid_spacing: Vector3<NdGpuArray<f32, 1>>,
    pub sigma_k: NdGpuArray<f32, 3>,
    pub epsilon_r: NdGpuArray<f32, 3>,
    pub mu_r: NdGpuArray<f32, 3>,
    pub voltage: Vector3<NdGpuArray<f32, 3>>,
    pub current: Vector3<NdGpuArray<f32, 3>>,
    pub bake_resistance: Vector3<NdGpuArray<f32, 3>>,
    pub bake_capacitance: Vector3<NdGpuArray<f32, 3>>,
    pub bake_inductance: Vector3<NdGpuArray<f32, 3>>,
    pub bake_alpha: Vector3<NdGpuArray<f32, 3>>,
    pub bake_beta: Vector3<NdGpuArray<f32, 3>>,
    pub bake_phi: Vector3<NdGpuArray<f32, 3>>,
    pub readback: Option<wgpu::Buffer>,
}

impl GpuGrid {
    pub fn new(device: wgpu::Device, size: Vector3<usize>) -> Self {
        let create_cell_array = |label: String| {
            NdGpuArray::<f32, 3>::new(device.clone(), [size.z, size.y, size.x], Some(&label), None, None)
        };
        let create_edge_arrays = |label: String| {
            Vector3 {
                x: NdGpuArray::<f32, 3>::new(device.clone(), [size.z+1,size.y+1,size.x], Some(&format!("{label}_x")), None, None),
                y: NdGpuArray::<f32, 3>::new(device.clone(), [size.z+1,size.y,size.x+1], Some(&format!("{label}_y")), None, None),
                z: NdGpuArray::<f32, 3>::new(device.clone(), [size.z,size.y+1,size.x+1], Some(&format!("{label}_z")), None, None),
            }
        };
        let create_face_arrays = |label: String| {
            Vector3 {
                x: NdGpuArray::<f32, 3>::new(device.clone(), [size.z,size.y,size.x+1], Some(&format!("{label}_x")), None, None),
                y: NdGpuArray::<f32, 3>::new(device.clone(), [size.z,size.y+1,size.x], Some(&format!("{label}_y")), None, None),
                z: NdGpuArray::<f32, 3>::new(device.clone(), [size.z+1,size.y,size.x], Some(&format!("{label}_z")), None, None),
            }
        };
        let grid_spacing = Vector3 {
            x: NdGpuArray::<f32, 1>::new(device.clone(), [size.x], Some("grid_spacing_x"), None, None),
            y: NdGpuArray::<f32, 1>::new(device.clone(), [size.y], Some("grid_spacing_y"), None, None),
            z: NdGpuArray::<f32, 1>::new(device.clone(), [size.z], Some("grid_spacing_z"), None, None),
        };
        let grid_lines = Vector3 {
            x: NdGpuArray::<f32, 1>::new(device.clone(), [size.x+1], Some("grid_lines_x"), None, None),
            y: NdGpuArray::<f32, 1>::new(device.clone(), [size.y+1], Some("grid_lines_y"), None, None),
            z: NdGpuArray::<f32, 1>::new(device.clone(), [size.z+1], Some("grid_lines_z"), None, None),
        };

        Self {
            size,
            device: device.clone(),
            grid_spacing,
            grid_lines,
            sigma_k: create_cell_array("sigma_k".to_owned()),
            epsilon_r: create_cell_array("epsilon_r".to_owned()),
            mu_r: create_cell_array("mu_r".to_owned()),
            voltage: create_edge_arrays("voltage".to_owned()),
            current: create_face_arrays("current".to_owned()),
            bake_resistance: create_edge_arrays("bake_resistance".to_owned()),
            bake_capacitance: create_edge_arrays("bake_capacitance".to_owned()),
            bake_inductance: create_face_arrays("bake_inductance".to_owned()),
            bake_alpha: create_edge_arrays("bake_alpha".to_owned()),
            bake_beta: create_edge_arrays("bake_beta".to_owned()),
            bake_phi: create_face_arrays("bake_phi".to_owned()),
            readback: None,
        }
    }
}