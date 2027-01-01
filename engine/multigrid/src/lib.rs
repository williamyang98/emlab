//! Solves large networks of conductances, such as the resistors of a sheet of copper, in little memory.
//!
//! ```text
//! Matrix ──► Multigrid ──► the potential of each unknown
//! ```
//!
//! A factorisation is exact, but its factor has far more entries than the matrix. This instead corrects a guess in steps, with
//! conjugate gradients, until it is close enough. What makes that take few steps is **multigrid**: a few rounds of averaging
//! between neighbours only even out an error that differs between them. What is left is smooth, so a network with fewer
//! unknowns has it too, where neighbours are further apart. That goes on until there are few enough to factorise.
//!
//! The smaller networks come from the matrix alone (*algebraic* multigrid by *smoothed aggregation*): unknowns with a strong link go
//! together, wherever they are. So it doesn't need to know of sheets, vias or gaps.
//!
//! The smaller networks are in single precision, which takes half the memory. They only say how to correct the guess, and
//! how far off it is comes from the matrix in double precision, so the result is as exact as is asked for.
//!
//! It runs on a few threads, which all solves at the same time share, or on those of the [`rayon`] pool that it is called in. In
//! the browser there is only one. However many there are, the result is the same to the last bit.
//!
//! @design(solver/electrothermal_25d#multigrid)

mod levels;
mod rows;
mod threads;

pub use levels::{Multigrid, NotSolved};
pub use rows::Matrix;
