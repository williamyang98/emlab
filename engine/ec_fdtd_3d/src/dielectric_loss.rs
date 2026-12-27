//! What dielectrics with loss add to the grid: for each edge one constant, and for each term of the material a voltage
//! that follows that of the edge with a delay. A grid without loss has none of it.
//!
//! The material is [`rf_math::dielectric`], and the update is derived in `web_app/docs/derivations/3d_ec_fdtd.md`.

use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
    primitives::{AsNdArrayShape, Axis3D},
};
use ndarray::{Array3, Zip};
use rf_math::{LOSS_SHAPE_AT_INFINITY, LOSS_TERMS};

/// The numbers of the update that are the same for every edge, for the first and the second term.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct LossTerms {
    /// `2 b`: the part of its lag that the delayed voltage catches up in a step.
    pub catch_up: [f32; 2],
    /// `1 - b`.
    pub rest: [f32; 2],
    /// `2 G / K` (1/s).
    pub conductance: [f32; 2],
    pub _pad: [f32; 2],
}

impl LossTerms {
    /// @equation(7.3.1), @equation(7.3.2)
    pub fn new(dt: f64) -> Self {
        let b = shares(dt);
        let conductance = [0, 1].map(|p| (2.0 * LOSS_TERMS[p].weight * b[p] / dt) as f32);
        Self {
            catch_up: b.map(|b| (2.0 * b) as f32),
            rest: b.map(|b| (1.0 - b) as f32),
            conductance,
            _pad: [0.0; 2],
        }
    }
}

/// `b` of each term: how much of a change of the voltage it follows within the step.
fn shares(dt: f64) -> [f64; 2] {
    LOSS_TERMS.map(|term| dt / (2.0 * term.delay_s() + dt))
}

/// What the charges add to the capacitance within a step, as a part of `K`.
///
/// @equation(7.3.3)
fn share_within_step(dt: f64) -> f64 {
    let terms = LOSS_TERMS.iter().zip(shares(dt)).map(|(term, b)| term.weight * b);
    LOSS_SHAPE_AT_INFINITY + terms.sum::<f64>()
}

/// The part of a [`Grid`](crate::grid::Grid) that only dielectrics with loss need.
#[derive(Clone)]
pub struct DielectricLoss {
    /// Permittivity of each cell with [`share_within_step`]. It takes the place of the plain one for the capacitance of
    /// the edges.
    pub(crate) epsilon_r_within_step: Array3<f32>,
    /// `K` of each edge (F).
    pub(crate) capacitance: Vector3<NdGpuArray<f32, 3>>,
    /// `Q` of each edge, for both terms (V).
    pub(crate) delayed_voltage: Vector3<NdGpuArray<[f32; 2], 3>>,
    pub(crate) terms: GpuBufferBinding<LossTerms>,
}

impl DielectricLoss {
    pub(crate) fn new(
        device: &wgpu::Device,
        size: Vector3<usize>,
        dt: f64,
        epsilon_r: &Array3<f32>,
        loss_tangent: &Array3<f32>,
    ) -> Self {
        gpu_common::profile_scope!("DielectricLoss::new");
        let shapes = Axis3D::ALL.map(|axis| axis.edge_shape(size).into_ndarray_shape());
        let share = share_within_step(dt);
        let epsilon_r_within_step = Zip::from(epsilon_r)
            .and(loss_tangent)
            .map_collect(|&er, &tan| (f64::from(er) * (1.0 + share * f64::from(tan))) as f32);
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let mut terms = GpuBufferBinding::new(device.clone(), Some("loss_terms:uniform"), Some(uniform), None);
        terms.cpu = LossTerms::new(dt);
        let [x, y, z] = NdGpuArray::new_packed(device.clone(), shapes, Some("loss_capacitance"), None);
        let capacitance = Vector3 { x, y, z };
        let [x, y, z] = NdGpuArray::new_packed(device.clone(), shapes, Some("delayed_voltage"), None);
        Self { epsilon_r_within_step, capacitance, delayed_voltage: Vector3 { x, y, z }, terms }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_longer_step_leaves_less_to_the_delay() {
        assert!((share_within_step(1e-20) - LOSS_SHAPE_AT_INFINITY).abs() < 1e-6);
        // Charges that all follow within a step are only a larger permittivity
        let weights: f64 = LOSS_TERMS.iter().map(|term| term.weight).sum();
        assert!((share_within_step(1.0) - LOSS_SHAPE_AT_INFINITY - weights).abs() < 1e-6);
        let terms = LossTerms::new(1e-13);
        assert!(terms.catch_up.iter().chain(&terms.rest).all(|v| (0.0..1.0).contains(v)), "{terms:?}");
    }
}
