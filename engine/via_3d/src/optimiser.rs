//! Runs the via optimiser of `via_design` on 3D FDTD: @design(analysis/via_tuning#in-2-5d-and-in-3d).

use gpu_common::GpuContext;
use via_design::{ViaConfig, ViaOptimiseSpec, ViaOptimiseStatus, ViaOptimiser};

use crate::runner::simulate_via;

/// Headless entry point: runs a [`ViaOptimiser`] on 3D FDTD until it finishes, from a fit in 2.5D.
pub async fn optimise_via_fdtd(
    ctx: &GpuContext,
    base: &ViaConfig,
    spec: ViaOptimiseSpec,
) -> Result<ViaOptimiser, String> {
    let mut optimiser = via_25d::start_optimiser(base, spec)?;
    while let Some((_, config)) = optimiser.next_candidate() {
        let results = simulate_via(ctx, config).await?;
        optimiser.record(results);
    }
    match optimiser.status() {
        ViaOptimiseStatus::Failed(message) => Err(message.clone()),
        _ => Ok(optimiser),
    }
}
