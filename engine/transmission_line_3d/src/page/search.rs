//! Names and starting values for the search tab.

use rf_math::{LineParam, LineTarget};
use search_ui::{
    FreqChoice, SearchLabels, SearchPage, line_param_label, line_params, line_target_label,
};

use crate::{TransmissionLineConfig, TransmissionLineResults};

impl SearchPage for TransmissionLineConfig {
    const LABELS: SearchLabels = SearchLabels {
        id: "tline_3d",
        solver: "FDTD",
        formula: "Approx. (Analytical)",
        inspect_hint: "Switch to the Measurements tab to inspect this point's full Z(f), ε_eff(f), and waveforms.",
    };

    fn params(&self) -> Vec<LineParam> {
        line_params(
            &self.stackup,
            self.is_coupled(),
            self.coplanar_guard.is_some(),
        )
    }

    fn targets(&self) -> Vec<LineTarget> {
        LineTarget::available(self.is_coupled())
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
            LineTarget::EpsEff => 0.02,
            _ => 0.5,
        }
    }

    fn freq_choice(&self) -> Option<FreqChoice> {
        let f_max_ghz = self.f_max_hz * 1e-9;
        Some(FreqChoice {
            use_single: false,
            single_ghz: (0.25 * f_max_ghz).max(0.5),
            band_ghz: ((0.10 * f_max_ghz).max(0.2), (0.55 * f_max_ghz).max(1.0)),
        })
    }

    fn grid_label(results: &TransmissionLineResults) -> String {
        let [nx, ny, nz] = results.mesh.grid_size;
        format!("{nx}×{ny}×{nz}")
    }
}
