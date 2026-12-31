//! Steady flow in stacked thin sheets that are joined in places: of current, driven by voltage, or of heat, driven by
//! temperature. Both follow the same equation, so this calls what flows the *flow*, and what drives it the *potential*.
//!
//! ```text
//! Scene ──► Mesh ──► Solver ──► the potential of each unknown ──► flows, gradients
//! ```
//!
//! - A [`Sheet`] is thin enough that the potential is the same through its thickness. All sheets share one uniform
//!   [`Grid`], and have a conductance from each node to the next. That is where the shape of the copper goes.
//! - A [`Post`] is something with one potential that touches sheets in places, such as a pad with a pin soldered to it.
//! - Posts are linked to each other by a conductance, such as the barrel of a via between two layers.
//!
//! It knows no boards, nets or vias. The matrix is factorised, so that other sources take little time.
//!
//! @design(board_power)

mod mesh;
mod scene;
mod solve;

pub use mesh::{LinkPlace, Mesh, MeshLink};
pub use scene::{Between, Contact, Footprint, Grid, Leak, Post, PostLink, Scene, Sheet};
pub use solve::Solver;

/// Why something can't be solved.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, thiserror::Error)]
pub enum SheetError {
    #[error("invalid scene: {0}")]
    InvalidScene(String),

    /// What flows into a piece has nowhere to go. It has the unknown of one of its sources.
    #[error("what flows into the piece of unknown {unknown} doesn't flow out of it again (it is off by {excess})")]
    Unbalanced { unknown: u32, excess: f64 },

    #[error("the matrix can't be factorised: {0}")]
    Factorisation(String),
}
