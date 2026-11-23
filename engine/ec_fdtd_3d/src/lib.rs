//! Rust-side wgpu bindings for the EC FDTD 3D WGSL shaders.
//!
//! Each sibling `.rs` file mirrors one `.wgsl` file: the uniform structs,
//! `@group(0)` / `@binding(n)` declarations, and the bind group for that shader.
//! No simulation or rendering logic lives here.

pub mod kernel_apply_current_source;
pub mod utility;
pub mod grid;
pub mod runner;
pub mod ndgpuarray;