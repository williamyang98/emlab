use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Zeroable, Debug)]
pub struct RGBA<T> {
    pub r: T,
    pub g: T,
    pub b: T,
    pub a: T,
}

unsafe impl<T: Pod> Pod for RGBA<T> {}

#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Axis3D {
    X = 0,
    Y = 1,
    Z = 2,
}

pub trait HasAxis3D {
    type Output;
    fn get_axis(&self, axis: Axis3D) -> &Self::Output;
    fn get_axis_mut(&mut self, axis: Axis3D) -> &mut Self::Output;
}

impl<T> HasAxis3D for Vector3<T> {
    type Output = T;
    fn get_axis(&self, axis: Axis3D) -> &Self::Output {
        match axis {
            Axis3D::X => &self.x,
            Axis3D::Y => &self.y,
            Axis3D::Z => &self.z,
        }
    }

    fn get_axis_mut(&mut self, axis: Axis3D) -> &mut Self::Output {
        match axis {
            Axis3D::X => &mut self.x,
            Axis3D::Y => &mut self.y,
            Axis3D::Z => &mut self.z,
        }
    }
}