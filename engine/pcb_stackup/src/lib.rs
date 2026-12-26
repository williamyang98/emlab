//! Reusable ordered multi-layer PCB stackup descriptor, material/copper presets, and (with the
//! `ui` feature) an interactive egui stackup table editor and 2D schematic cross-section diagram.

pub mod model;
pub mod palette;

#[cfg(feature = "ui")]
pub mod ui;

pub use model::{
    COPPER_CONDUCTIVITY_S_M, CopperContent, CopperUnit, CopperWeight, DielectricKind,
    DielectricPreset, DielectricSummary, LayerEdit, LengthUnit, PcbStackup, StackupLayer, StackupLayerKind,
};
pub use palette::{DielectricAppearance, PcbPalette, PcbRole, PcbTheme};
