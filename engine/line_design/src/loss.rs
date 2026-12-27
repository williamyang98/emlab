//! What of a design turns some of the signal into heat.

use pcb_stackup::PcbStackup;
use rf_math::{CopperSurface, max_loss_tangent};

use crate::LineConfig;

/// Whether materials can have these losses. `copper_roughness_m` is [`LineConfig::copper_roughness_m`].
pub fn validate_losses(stackup: &PcbStackup, copper_roughness_m: Option<f64>) -> Result<(), String> {
    for layer in &stackup.layers {
        let (er, tan) = (layer.epsilon_r().map_or(1.0, f64::from), layer.loss_tangent().map_or(0.0, f64::from));
        let max = max_loss_tangent(er);
        // It may be the limit itself, rounded to an `f32`
        if tan > max * (1.0 + 1e-5) {
            let name = &layer.name;
            return Err(format!("the loss tangent of '{name}' is {tan:.4}, but at most {max:.3} fits its εr"));
        }
    }
    if let Some(rz) = copper_roughness_m
        && !(0.0..=CopperSurface::MAX_ROUGHNESS_M).contains(&rz)
    {
        let (um, max) = (1e6 * rz, 1e6 * CopperSurface::MAX_ROUGHNESS_M);
        return Err(format!("the roughness of the copper is {um:.1} µm, and has to be 0 to {max:.0} µm"));
    }
    Ok(())
}

impl LineConfig {
    /// The surface of the copper of the traces. `None` if it has no loss.
    pub fn copper_surface(&self) -> Option<CopperSurface> {
        let layer = self.stackup.layers.get(self.signal_layers().ok()?[0])?;
        let conductivity_s_m = f64::from(layer.conductivity_s_m()?);
        self.copper_roughness_m.map(|roughness_m| CopperSurface { conductivity_s_m, roughness_m })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LinePreset;

    #[test]
    fn losses_that_no_material_has_are_refused() {
        let line = LineConfig::from_preset(LinePreset::StriplineSingle);
        let error = |edit: &dyn Fn(&mut LineConfig)| {
            let mut line = line.clone();
            edit(&mut line);
            line.validate().unwrap_err()
        };
        for rz in [-1e-6, 3e-3, f64::NAN] {
            assert!(error(&|line| line.copper_roughness_m = Some(rz)).contains("roughness"), "{rz}");
        }
        assert!(error(&|line| line.stackup.set_loss_tangent(Some(5.0))).contains("loss tangent"));
    }

    #[test]
    fn every_preset_has_the_loss_of_its_materials() {
        for line in LineConfig::presets() {
            let mut dielectrics = line.stackup.layers.iter().filter(|layer| layer.is_dielectric());
            let tan = if line.label.starts_with("Flex") { 0.003 } else { 0.02 };
            assert!(dielectrics.all(|layer| layer.loss_tangent() == Some(tan)), "{}", line.label);
            assert_eq!(line.copper_surface().unwrap().roughness_m, 0.0);
        }
        assert_eq!(LineConfig::default().copper_surface(), None);
    }
}
