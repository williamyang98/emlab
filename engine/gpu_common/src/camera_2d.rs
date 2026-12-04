use bytemuck::{Pod, Zeroable};
use cgmath::Vector2;

use crate::{error::GpuError, ndgpuarray::GpuBuffer, primitives::Vec4f, stream::GpuStream};

/// A 3x3 affine transform padded to three `vec4<f32>` columns.
///
/// The fourth component of each column is padding so the Rust layout matches
/// WGSL's `mat3x3<f32>` layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct PaddedMatrix3x3 {
    pub col_x: Vec4f,
    pub col_y: Vec4f,
    pub col_z: Vec4f,
}

/// Backwards-compatible name for the padded shader matrix.
pub type Matrix3x3f = PaddedMatrix3x3;

#[derive(Clone)]
pub struct Camera2D {
    pub device: wgpu::Device,
    pub gpu: GpuBuffer<Matrix3x3f>,
    pub data: Matrix3x3f,
    pub aspect_ratio: f32,
    pub zoom: f32,
    pub offset: Vector2<f32>,
}

impl Camera2D {
    pub fn new(device: wgpu::Device) -> Self {
        let usage_flags = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM;
        let gpu = GpuBuffer::new(device.clone(), Some("camera_2d"), Some(usage_flags), None);
        Self {
            device,
            gpu,
            data: Matrix3x3f::default(),
            aspect_ratio: 1.0,
            zoom: 1.0,
            offset: Vector2::new(0.0, 0.0),
        }
    }

    fn update_matrix(&mut self) {
        // x' = H/W * z*(x + x0) = H/W*z*x + H/W*z*x0
        // y' = z*(y+y0) = z*y + z*y0
        // [x', y', 1.0] = A * [x, y, 1.0]
        self.data.col_x.x = self.zoom / self.aspect_ratio;
        self.data.col_x.z = self.zoom / self.aspect_ratio * self.offset.x;
        self.data.col_y.y = self.zoom;
        self.data.col_y.z = self.zoom * self.offset.y;
        self.data.col_z.z = 1.0;
    }

    pub fn write(&mut self, queue: &wgpu::Queue) {
        self.update_matrix();
        self.gpu.write(queue, &self.data);
    }

    /// Stream-ordered uniform upload into `stream` (no `queue.write_buffer` ordering hazards).
    pub fn stage_write(&mut self, stream: &mut GpuStream) -> Result<(), GpuError> {
        self.update_matrix();
        stream.stage_pod(&self.gpu.data, 0, &self.data)
    }
}
