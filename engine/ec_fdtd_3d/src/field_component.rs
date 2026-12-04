use gpu_common::primitives::Axis3D;

use enum_map::Enum;
use cgmath::Vector3;

/// Selects one of the six staggered Yee field buffers on a [`Grid`], or a reconstructed
/// circuital edge current (`EdgeCurrent`, discrete right-hand-rule Ampere curl of surrounding
/// face magnetic currents) for GPU probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Enum)]
pub enum FieldComponent {
    Voltage(Axis3D),
    Current(Axis3D),
    EdgeCurrent(Axis3D),
}

impl FieldComponent {
    pub const ALL: [Self; 9] = [
        Self::Voltage(Axis3D::X),
        Self::Voltage(Axis3D::Y),
        Self::Voltage(Axis3D::Z),
        Self::Current(Axis3D::X),
        Self::Current(Axis3D::Y),
        Self::Current(Axis3D::Z),
        Self::EdgeCurrent(Axis3D::X),
        Self::EdgeCurrent(Axis3D::Y),
        Self::EdgeCurrent(Axis3D::Z),
    ];

    pub fn is_voltage(&self) -> bool {
        matches!(self, Self::Voltage(_))
    }

    pub fn is_current(&self) -> bool {
        matches!(self, Self::Current(_))
    }

    pub fn is_edge_current(&self) -> bool {
        matches!(self, Self::EdgeCurrent(_))
    }
}

pub trait HasFieldComponents {
    type Output;
    fn try_get_field_array(&self, field: FieldComponent) -> Option<&Self::Output>;
    fn try_get_field_array_mut(&mut self, field: FieldComponent) -> Option<&mut Self::Output>;
    fn get_field_shape(&self, field: FieldComponent) -> Vector3<usize>;
}