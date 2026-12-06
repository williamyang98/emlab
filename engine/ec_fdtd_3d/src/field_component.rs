use cgmath::Vector3;
use enum_map::Enum;
use gpu_common::primitives::Axis3D;

/// Selects one of the six staggered Yee field buffers on a grid, or a reconstructed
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

/// Selects a 3-axis vector field family for vector probes (`Vector3<f32>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldVector {
    Voltage,
    Current,
    EdgeCurrent,
}

impl FieldVector {
    pub fn component(self, axis: Axis3D) -> FieldComponent {
        match self {
            Self::Voltage => FieldComponent::Voltage(axis),
            Self::Current => FieldComponent::Current(axis),
            Self::EdgeCurrent => FieldComponent::EdgeCurrent(axis),
        }
    }
}

/// Selects any 3D GPU field or equivalent-circuit parameter buffer on [`crate::grid::FieldData`]
/// for stream-ordered `read_data` and (for dynamic/RLC fields) `write_data`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldTarget {
    /// Yee edge voltages (`Vx`, `Vy`, `Vz`) — readable & writable.
    Voltage(Axis3D),
    /// Yee face magnetic currents (`Ix`, `Iy`, `Iz`) — readable & writable.
    Current(Axis3D),
    /// Equivalent-circuit edge resistances (`Rx`, `Ry`, `Rz`) — readable & writable (auto-rebakes `alpha`/`beta`).
    Resistance(Axis3D),
    /// Equivalent-circuit edge capacitances (`Cx`, `Cy`, `Cz`) — readable & writable (auto-rebakes `alpha`/`beta`).
    Capacitance(Axis3D),
    /// Equivalent-circuit face inductances (`Lx`, `Ly`, `Lz`) — readable & writable (auto-rebakes `phi`).
    Inductance(Axis3D),
    /// Baked voltage update coefficient (`alpha_x`, `alpha_y`, `alpha_z`) — readable.
    Alpha(Axis3D),
    /// Baked voltage damping coefficient (`beta_x`, `beta_y`, `beta_z`) — readable.
    Beta(Axis3D),
    /// Baked current update coefficient (`phi_x`, `phi_y`, `phi_z`) — readable.
    Phi(Axis3D),
    /// Cell-centered relative permittivity (`epsilon_r`) — readable.
    EpsilonR,
    /// Cell-centered electrical conductivity (`sigma_k`) — readable.
    SigmaK,
    /// Cell-centered relative permeability (`mu_r`) — readable.
    MuR,
}

impl FieldTarget {
    /// Returns `true` if `write_data` supports mutating this buffer at runtime.
    pub fn is_writable(self) -> bool {
        matches!(
            self,
            Self::Voltage(_)
                | Self::Current(_)
                | Self::Resistance(_)
                | Self::Capacitance(_)
                | Self::Inductance(_)
        )
    }

    pub fn from_field_component(component: FieldComponent) -> Option<Self> {
        match component {
            FieldComponent::Voltage(a) => Some(Self::Voltage(a)),
            FieldComponent::Current(a) => Some(Self::Current(a)),
            FieldComponent::EdgeCurrent(_) => None,
        }
    }
}

pub trait HasFieldComponents {
    type Output;
    fn try_get_field_array(&self, field: FieldComponent) -> Option<&Self::Output>;
    fn try_get_field_array_mut(&mut self, field: FieldComponent) -> Option<&mut Self::Output>;
    fn get_field_shape(&self, field: FieldComponent) -> Vector3<usize>;
}
