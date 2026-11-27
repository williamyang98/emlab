use crate::ndgpuarray::GpuBuffer;
use cgmath::Vector2;

pub type Matrix3x3f = [[f32; 4]; 3];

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

    pub fn write(&mut self, queue: &wgpu::Queue) {
        // x' = H/W * z*(x + x0) = H/W*z*x + H/W*z*x0
        // y' = z*(y+y0) = z*y + z*y0
        // [x', y', 1.0] = A * [x, y, 1.0]
        self.data[0][0] = self.zoom/self.aspect_ratio;
        self.data[0][2] = self.zoom/self.aspect_ratio*self.offset.x;
        self.data[1][1] = self.zoom;
        self.data[1][2] = self.zoom*self.offset.y;
        self.data[2][2] = 1.0;
        self.gpu.write(queue, &self.data);
    }
}
