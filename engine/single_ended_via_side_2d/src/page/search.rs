//! Names and starting values for the search tab.

use search_ui::{SearchLabels, SearchPage};

use crate::{SingleEndedVia2dConfig, SingleEndedVia2dResults, ViaSearchParam, ViaSearchTarget};

impl SearchPage for SingleEndedVia2dConfig {
    const LABELS: SearchLabels = SearchLabels {
        id: "via_side_2d",
        solver: "2D Cylindrical",
        formula: "Approx. (Analytical)",
        inspect_hint: "Switch to the Workbench tab to inspect this point's 2D cylindrical V / E fields and graded mesh.",
    };

    fn params(&self) -> Vec<ViaSearchParam> {
        let layers = || self.stackup.layers.iter().enumerate();
        let mut params = Vec::new();
        for (i, layer) in layers().filter(|(_, layer)| layer.is_copper()) {
            if layer.is_plane() {
                params.push(ViaSearchParam::AntipadDiameter(i));
            }
            if self
                .copper_spec(i)
                .is_some_and(|spec| spec.pad_diameter_m.is_some())
            {
                params.push(ViaSearchParam::PadDiameter(i));
            }
        }
        params.push(ViaSearchParam::BarrelDiameter);
        for (i, _) in layers().filter(|(_, layer)| layer.is_dielectric()) {
            params.extend([
                ViaSearchParam::LayerThickness(i),
                ViaSearchParam::LayerEpsilonR(i),
            ]);
        }
        params.push(ViaSearchParam::BarrelFillEr);
        params
    }

    fn targets(&self) -> Vec<ViaSearchTarget> {
        vec![
            ViaSearchTarget::Z0,
            ViaSearchTarget::CapacitanceFf,
            ViaSearchTarget::InductancePh,
            ViaSearchTarget::EpsEff,
        ]
    }

    fn first_param(&self) -> ViaSearchParam {
        self.params()
            .into_iter()
            .find(|p| matches!(p, ViaSearchParam::AntipadDiameter(_)))
            .unwrap_or(ViaSearchParam::BarrelDiameter)
    }

    fn param_label(&self, param: ViaSearchParam) -> String {
        let copper = |i: usize| self.copper_ordinal(i).unwrap_or(i);
        let dielectric = |i: usize| {
            let name = self
                .stackup
                .layers
                .get(i)
                .map_or("Dielectric", |l| l.name.as_str());
            (name, self.stackup.dielectric_symbol_index(i).unwrap_or(i))
        };
        match param {
            ViaSearchParam::AntipadDiameter(i) => format!("Antipad DA{} (L{i})", copper(i)),
            ViaSearchParam::PadDiameter(i) => format!("Via Pad DP{} (L{i})", copper(i)),
            ViaSearchParam::BarrelDiameter => "Barrel Diameter DB".to_owned(),
            ViaSearchParam::LayerThickness(i) => {
                let (name, symbol) = dielectric(i);
                format!("{name} Height H{symbol}")
            }
            ViaSearchParam::LayerEpsilonR(i) => {
                let (name, symbol) = dielectric(i);
                format!("{name} ER{symbol}")
            }
            ViaSearchParam::BarrelFillEr => "Barrel Fill ERB".to_owned(),
        }
    }

    fn target_label(&self, target: ViaSearchTarget) -> &'static str {
        match target {
            ViaSearchTarget::Z0 => "Impedance Z0",
            ViaSearchTarget::CapacitanceFf => "Capacitance",
            ViaSearchTarget::InductancePh => "Inductance",
            ViaSearchTarget::EpsEff => "Effective ε_eff",
        }
    }

    fn target_unit(target: ViaSearchTarget) -> &'static str {
        match target {
            ViaSearchTarget::Z0 => "Ω",
            ViaSearchTarget::CapacitanceFf => "fF",
            ViaSearchTarget::InductancePh => "pH",
            ViaSearchTarget::EpsEff => "",
        }
    }

    fn default_target(&self, target: ViaSearchTarget) -> f64 {
        match target {
            ViaSearchTarget::Z0 => 50.0,
            ViaSearchTarget::CapacitanceFf => 150.0,
            ViaSearchTarget::InductancePh => 300.0,
            ViaSearchTarget::EpsEff => 3.5,
        }
    }

    fn default_tolerance(target: ViaSearchTarget) -> f64 {
        match target {
            ViaSearchTarget::Z0 => 0.5,
            ViaSearchTarget::CapacitanceFf => 1.0,
            ViaSearchTarget::InductancePh => 2.0,
            ViaSearchTarget::EpsEff => 0.02,
        }
    }

    fn grid_label(results: &SingleEndedVia2dResults) -> String {
        format!("{}×{}", results.mesh.nx, results.mesh.ny)
    }
}
