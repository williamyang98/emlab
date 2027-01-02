//! Checks of numbers that the antennas share.

use ec_fdtd_3d::COPPER_SIGMA;
use rf_math::{CopperSurface, max_loss_tangent};

/// An error that names the first of `values` that isn't a positive number.
pub(crate) fn all_positive(values: &[(&str, f64)]) -> Result<(), String> {
    match values.iter().find(|(_, v)| !v.is_finite() || *v <= 0.0) {
        Some((name, v)) => Err(format!("{name} must be more than 0 (it is {v})")),
        None => Ok(()),
    }
}

/// Whether the board can be of a material like this.
pub(crate) fn valid_board(epsilon_r: f64, loss_tangent: f64) -> Result<(), String> {
    if !epsilon_r.is_finite() || epsilon_r < 1.0 {
        return Err("The permittivity must be 1 or more".to_owned());
    }
    if !loss_tangent.is_finite() || loss_tangent < 0.0 {
        return Err("The loss tangent must not be negative".to_owned());
    }
    let max = max_loss_tangent(epsilon_r);
    if loss_tangent > max {
        return Err(format!("No material with this permittivity has a loss tangent above {max:.3}"));
    }
    Ok(())
}

/// The surface of copper with this roughness, if it has a loss.
pub(crate) fn copper_surface(roughness_m: Option<f64>) -> Result<Option<CopperSurface>, String> {
    let Some(roughness_m) = roughness_m else { return Ok(None) };
    if !(0.0..=CopperSurface::MAX_ROUGHNESS_M).contains(&roughness_m) {
        return Err(format!("The roughness of the copper must be 0 to {:.0} µm", 1e6 * CopperSurface::MAX_ROUGHNESS_M));
    }
    Ok(Some(CopperSurface { conductivity_s_m: f64::from(COPPER_SIGMA), roughness_m }))
}
