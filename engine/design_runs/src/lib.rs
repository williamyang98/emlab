//! What the pages with one design share. A quick solver follows the design ([`Following`]), and 3D runs when it is asked
//! to ([`FdtdDriver`]). [`Status`] says which results fit the design, and [`Status3d`] if there is only 3D.
//!
//! A page says how its design is solved with a [`QuickSolver`] and a [`Solver3d`]. One whose 3D works in another way
//! still has its workbench in a [`LazyShell`].

pub mod fdtd;
pub mod following;
pub mod lazy_3d;
pub mod status;

pub use fdtd::{FdtdDriver, Going, InspectedRun, Solver3d};
pub use following::{Following, QuickSolver};
pub use lazy_3d::{Lazy3d, LazyShell, RUN_3D};
pub use status::{Fit, Status, Status3d, short_list};
