//! Names and starting values for the search tab.

use rf_math::{LineTarget, SearchDesign as _};
use search_ui::{SearchLabels, SearchPage, line_target_label};

use crate::{TemResults2d, ViaTop2dConfig, ViaTopSearchParam};

impl SearchPage for ViaTop2dConfig {
    const LABELS: SearchLabels = SearchLabels {
        id: "via_top_2d",
        solver: "2D Solver",
        formula: "Approx. (2D BEM)",
        inspect_hint: "Switch to the Workbench tab to inspect this point's 2D V / E fields and graded mesh.",
    };

    fn params(&self) -> Vec<ViaTopSearchParam> {
        use ViaTopSearchParam as P;
        [
            P::ViaPitch,
            P::BarrelDiameter,
            P::CageRadius,
            P::RodDiameter,
            P::AntipadDiameter,
            P::DielectricEr,
        ]
        .into_iter()
        .filter(|&param| self.param_value(param).is_some())
        .collect()
    }

    /// The dielectric is uniform, so the effective permittivity is known.
    fn targets(&self) -> Vec<LineTarget> {
        if self.is_differential() {
            vec![
                LineTarget::ZDiff,
                LineTarget::ZComm,
                LineTarget::Z0Odd,
                LineTarget::Z0Even,
            ]
        } else {
            vec![LineTarget::Z0]
        }
    }

    fn first_param(&self) -> ViaTopSearchParam {
        use ViaTopSearchParam as P;
        self.params()
            .into_iter()
            .find(|p| matches!(p, P::CageRadius | P::AntipadDiameter | P::ViaPitch))
            .unwrap_or(P::BarrelDiameter)
    }

    fn param_label(&self, param: ViaTopSearchParam) -> String {
        match param {
            ViaTopSearchParam::ViaPitch => "Via Pitch P",
            ViaTopSearchParam::BarrelDiameter => "Barrel Diameter DB",
            ViaTopSearchParam::CageRadius => "Cage Radius Rc",
            ViaTopSearchParam::RodDiameter => "Stitching Rod Dr",
            ViaTopSearchParam::AntipadDiameter => "Antipad Diameter DA",
            ViaTopSearchParam::DielectricEr => "Dielectric εr",
        }
        .to_owned()
    }

    fn target_label(&self, target: LineTarget) -> &'static str {
        line_target_label(target)
    }

    fn default_target(&self, target: LineTarget) -> f64 {
        match target {
            LineTarget::ZDiff => 100.0,
            LineTarget::ZComm => 25.0,
            _ => 50.0,
        }
    }

    fn default_tolerance(target: LineTarget) -> f64 {
        if target == LineTarget::ZDiff {
            0.75
        } else {
            0.5
        }
    }

    fn grid_label(results: &TemResults2d) -> String {
        format!("{}×{}", results.mesh.nx, results.mesh.ny)
    }
}
