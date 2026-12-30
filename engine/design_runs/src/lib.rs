//! What the pages with one design and two solvers share. A quick solver follows the design ([`Following`]), and 3D runs
//! when it is asked to ([`FdtdDriver`]). [`Status`] says which results fit the design.
//! @design(via_page)
//!
//! A page says how its design is solved with a [`QuickSolver`] and a [`Solver3d`].

pub mod fdtd;
pub mod following;
pub mod lazy_3d;
pub mod status;

pub use fdtd::{FdtdDriver, Going, InspectedRun, Solver3d};
pub use following::{Following, QuickSolver};
pub use lazy_3d::{Lazy3d, RUN_3D};
pub use status::{Fit, Status, short_list};
