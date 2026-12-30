//! Which part of a board stands out, while the rest is see-through.

use pcb_import::{CopperFeature, DrillHole};

/// Opacity of the traces, pads and vias that aren't highlighted while something else is.
pub(crate) const FADED: f32 = 0.09;
/// That of pours, which cover a lot and lie over each other.
pub(crate) const FADED_POUR: f32 = 0.04;

/// The part of a board that is highlighted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Highlight {
    /// Nothing is, so nothing is faded either.
    #[default]
    None,
    /// Nothing is, but all is faded for what is drawn over it.
    Faded,
    /// All copper and drills of these nets, such as the two of a pair.
    Nets(Vec<String>),
    /// The pads of the component with this reference designator.
    Component(String),
}

impl Highlight {
    pub fn is_some(&self) -> bool {
        *self != Self::None
    }

    pub fn has_net(&self, net: Option<&str>) -> bool {
        matches!((self, net), (Self::Nets(nets), Some(net)) if nets.iter().any(|n| n == net))
    }

    pub fn has_feature(&self, feature: &CopperFeature) -> bool {
        match self {
            Self::Component(refdes) => feature.refdes.as_ref() == Some(refdes),
            _ => self.has_net(feature.net.as_deref()),
        }
    }

    pub fn has_drill(&self, drill: &DrillHole) -> bool {
        self.has_net(drill.net.as_deref())
    }
}

impl std::fmt::Display for Highlight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None | Self::Faded => f.write_str("nothing"),
            Self::Nets(nets) => f.write_str(&nets.join(" / ")),
            Self::Component(refdes) => f.write_str(refdes),
        }
    }
}
