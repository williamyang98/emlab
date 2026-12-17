//! Names and starting values for the search tab.

use electrostatic_2d::TemResults2d;
use rf_math::{LineParam, LineTarget};
use search_ui::{SearchLabels, SearchPage, line_param_label, line_params, line_target_label};

use crate::TransmissionLine2dConfig;

impl SearchPage for TransmissionLine2dConfig {
    const LABELS: SearchLabels = SearchLabels {
        id: "tline_2d",
        solver: "2D Solver",
        formula: "Approx. (Analytical)",
        inspect_hint: "Switch to the Workbench tab to inspect this point's 2D V / E fields and graded mesh.",
    };

    fn params(&self) -> Vec<LineParam> {
        let mut params =
            line_params(&self.stackup, self.has_pair_per_layer(), self.coplanar_guard.is_some());
        if self.broadside.is_some() {
            params.insert(1, LineParam::BroadsideOffset);
        }
        params
    }

    fn targets(&self) -> Vec<LineTarget> {
        let mut targets = LineTarget::available(self.is_coupled());
        if !self.has_ground() {
            targets.retain(|target| {
                matches!(target, LineTarget::ZDiff | LineTarget::Z0Odd | LineTarget::EpsEff)
            });
        }
        targets
    }

    fn first_param(&self) -> LineParam {
        LineParam::TraceWidth
    }

    fn param_label(&self, param: LineParam) -> String {
        line_param_label(param, &self.stackup)
    }

    fn target_label(&self, target: LineTarget) -> &'static str {
        line_target_label(target)
    }

    fn target_unit(target: LineTarget) -> &'static str {
        if target.is_impedance() { "Ω" } else { "" }
    }

    fn default_target(&self, target: LineTarget) -> f64 {
        match target {
            LineTarget::Z0 | LineTarget::Z0Odd => 50.0,
            LineTarget::ZDiff => 100.0,
            LineTarget::ZComm => 25.0,
            LineTarget::Z0Even => 60.0,
            LineTarget::CouplingK => 0.15,
            LineTarget::EpsEff => 3.2,
        }
    }

    fn default_tolerance(target: LineTarget) -> f64 {
        match target {
            LineTarget::CouplingK => 0.005,
            LineTarget::EpsEff => 0.01,
            _ => 0.25,
        }
    }

    fn grid_label(results: &TemResults2d) -> String {
        format!("{}×{}", results.mesh.nx, results.mesh.ny)
    }
}
