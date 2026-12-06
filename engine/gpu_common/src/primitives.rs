use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use enum_map::Enum;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Zeroable, Debug)]
pub struct RGBA<T> {
    pub r: T,
    pub g: T,
    pub b: T,
    pub a: T,
}

unsafe impl<T: Pod> Pod for RGBA<T> {}

/// Two-component shader vector with named fields.
///
/// This mirrors `vec2<f32>` in WGSL and `Vector2<f32>` in cgmath while
/// staying directly usable in `#[repr(C)]` storage and uniform buffers.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Zeroable, Debug)]
pub struct Vec2f {
    pub x: f32,
    pub y: f32,
}

unsafe impl Pod for Vec2f {}

/// Four-component shader vector with named fields.
///
/// This mirrors `vec4<f32>` in WGSL and `Vector4<f32>` in cgmath while
/// staying directly usable in `#[repr(C)]` uniform buffers.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Zeroable, Debug)]
pub struct Vec4f {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

unsafe impl Pod for Vec4f {}

#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Enum)]
pub enum Axis3D {
    X = 0,
    Y = 1,
    Z = 2,
}

/// Shader-facing description of where a scalar field lives on the Yee grid.
///
/// The numeric values mirror the `TOPOLOGY_*` constants in the WGSL shaders.
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Enum)]
pub enum Topology3D {
    EdgeX = 0,
    EdgeY = 1,
    EdgeZ = 2,
    FaceX = 3,
    FaceY = 4,
    FaceZ = 5,
    Cell = 6,
}

impl Axis3D {
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    /// Lowercase single-character axis name (`"x"`, `"y"`, or `"z"`).
    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }

    /// Yee staggered edge-field `(nx, ny, nz)` dimensions for a grid of `grid_size` cells.
    ///
    /// Edges along `axis` have `grid_size[axis]` samples along `axis` and `grid_size[other] + 1`
    /// along the two transverse axes.
    pub fn edge_shape(self, grid_size: Vector3<usize>) -> Vector3<usize> {
        match self {
            Self::X => Vector3::new(grid_size.x, grid_size.y + 1, grid_size.z + 1),
            Self::Y => Vector3::new(grid_size.x + 1, grid_size.y, grid_size.z + 1),
            Self::Z => Vector3::new(grid_size.x + 1, grid_size.y + 1, grid_size.z),
        }
    }

    /// Yee staggered face-field `(nx, ny, nz)` dimensions for a grid of `grid_size` cells.
    ///
    /// Faces normal to `axis` have `grid_size[axis] + 1` samples along `axis` and
    /// `grid_size[other]` along the two transverse axes.
    pub fn face_shape(self, grid_size: Vector3<usize>) -> Vector3<usize> {
        match self {
            Self::X => Vector3::new(grid_size.x + 1, grid_size.y, grid_size.z),
            Self::Y => Vector3::new(grid_size.x, grid_size.y + 1, grid_size.z),
            Self::Z => Vector3::new(grid_size.x, grid_size.y, grid_size.z + 1),
        }
    }

    /// Returns the cyclic `(next, prev)` axes perpendicular to `self` in right-handed order.
    pub const fn curl_axes(self) -> (Self, Self) {
        match self {
            Self::X => (Self::Y, Self::Z),
            Self::Y => (Self::Z, Self::X),
            Self::Z => (Self::X, Self::Y),
        }
    }

    pub fn edge_topology(self) -> Topology3D {
        match self {
            Self::X => Topology3D::EdgeX,
            Self::Y => Topology3D::EdgeY,
            Self::Z => Topology3D::EdgeZ,
        }
    }

    pub fn face_topology(self) -> Topology3D {
        match self {
            Self::X => Topology3D::FaceX,
            Self::Y => Topology3D::FaceY,
            Self::Z => Topology3D::FaceZ,
        }
    }
}

impl Topology3D {
    pub const ALL: [Self; 7] = [
        Self::EdgeX,
        Self::EdgeY,
        Self::EdgeZ,
        Self::FaceX,
        Self::FaceY,
        Self::FaceZ,
        Self::Cell,
    ];

    pub const EDGE: [Self; 3] = [Self::EdgeX, Self::EdgeY, Self::EdgeZ];

    pub fn axis(self) -> Option<Axis3D> {
        match self {
            Self::EdgeX | Self::FaceX => Some(Axis3D::X),
            Self::EdgeY | Self::FaceY => Some(Axis3D::Y),
            Self::EdgeZ | Self::FaceZ => Some(Axis3D::Z),
            Self::Cell => None,
        }
    }

    pub fn is_edge(self) -> bool {
        matches!(self, Self::EdgeX | Self::EdgeY | Self::EdgeZ)
    }

    pub fn is_face(self) -> bool {
        matches!(self, Self::FaceX | Self::FaceY | Self::FaceZ)
    }

    pub fn is_cell(self) -> bool {
        matches!(self, Self::Cell)
    }
}

pub trait HasAxis3D {
    type Output;
    fn get_axis(&self, axis: Axis3D) -> &Self::Output;
    fn get_axis_mut(&mut self, axis: Axis3D) -> &mut Self::Output;
    fn from_axes(callback: impl FnMut(Axis3D) -> Self::Output) -> Vector3<Self::Output>;
    fn try_from_axes<E>(
        mut callback: impl FnMut(Axis3D) -> Result<Self::Output, E>,
    ) -> Result<Vector3<Self::Output>, E> {
        Ok(Vector3::new(
            callback(Axis3D::X)?,
            callback(Axis3D::Y)?,
            callback(Axis3D::Z)?,
        ))
    }
    fn map_axes<U>(&self, mut callback: impl FnMut(Axis3D, &Self::Output) -> U) -> Vector3<U> {
        Vector3::new(
            callback(Axis3D::X, self.get_axis(Axis3D::X)),
            callback(Axis3D::Y, self.get_axis(Axis3D::Y)),
            callback(Axis3D::Z, self.get_axis(Axis3D::Z)),
        )
    }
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

    fn from_axes(mut callback: impl FnMut(Axis3D) -> T) -> Vector3<T> {
        Vector3::new(
            callback(Axis3D::X),
            callback(Axis3D::Y),
            callback(Axis3D::Z),
        )
    }
}

pub trait AsNdArrayShape {
    type Output;
    fn into_ndarray_shape(&self) -> [Self::Output; 3];
    fn from_ndarray_shape(shape: &[Self::Output; 3]) -> Vector3<Self::Output>;
}

impl<T: Copy> AsNdArrayShape  for Vector3<T> {
    type Output = T;
    fn into_ndarray_shape(&self) -> [Self::Output; 3] {
        [self.z, self.y, self.x]
    }

    fn from_ndarray_shape(shape: &[Self::Output; 3]) -> Vector3<Self::Output> {
        let [nz, ny, nx] = shape.to_owned();
        Vector3::new(nx, ny, nz)
    }
}