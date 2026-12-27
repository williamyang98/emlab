//! The 3D preview of a small design that a page edits, such as a via or a piece of a transmission line.
//!
//! - [`model`] is the board to draw as plain data: tagged solids and cuts with the layers stretched, labels, and
//!   dimensions between two points. It needs neither a GPU nor a UI, so a test or script can read it.
//! - `view` (feature `ui`) is the widget that draws it: a camera that orbits, turns to the size being edited and comes
//!   back, buttons for views and focus, and dimensions round the picture.
//!
//! What is particular to a kind of design is in its own crate: its parts, sizes and labels, which implement [`Part`],
//! [`Size`] and [`Note`], and a [`DesignKind`] that puts them together.

pub mod model;
#[cfg(feature = "ui")]
pub mod view;

pub use model::{
    Axis, DesignKind, Edited, Features, HoleGrid, LayerName, Look, Measure, Note, NotePlace, NoteText, NoteTone,
    Outline, Part, Preview, PreviewDimension, PreviewLabel, PreviewSolid, PreviewView, Size, StackRole, Step, ZMap,
    ZStretch, stretch_shape,
};
