use bytemuck::{Pod, Zeroable};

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