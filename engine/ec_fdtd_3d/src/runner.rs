use cgmath::Vector3;
use crate::{
    grid::{CpuGrid, GpuGrid},
};

pub struct Simulation {
    pub size: Vector3<usize>,
    pub cpu_grid: CpuGrid,
    pub gpu_grid: GpuGrid,
}

impl Simulation {
    pub fn new(device: wgpu::Device, size: Vector3<usize>) -> Self {
        Self {
            size,
            cpu_grid: CpuGrid::new(size),
            gpu_grid: GpuGrid::new(device, size),
        } 
    }
}

pub struct Engine {
    device: wgpu::Device,
}