//! Names and starting values for the search tab.

use search_ui::{FreqChoice, SearchLabels, SearchPage};

use crate::{FeedEnd, ViaConfig, ViaResults, ViaSearchParam, ViaSearchTarget};

impl SearchPage for ViaConfig {
    const LABELS: SearchLabels = SearchLabels {
        id: "via_3d",
        solver: "FDTD",
        formula: "Approx. (2D BEM)",
        inspect_hint: "Switch to the Measurements tab to inspect this point's TDR, Z0(f), and S-parameters.",
    };

    fn params(&self) -> Vec<ViaSearchParam> {
        let mut params = Vec::new();
        if self.is_differential() {
            params.push(ViaSearchParam::ViaPitch);
            params.extend(FeedEnd::ALL.map(ViaSearchParam::TraceGap));
        }
        params.extend([
            ViaSearchParam::RingDistance,
            ViaSearchParam::DrillDiameter,
            ViaSearchParam::ReturnViaDiameter,
            ViaSearchParam::AntipadDiameter,
        ]);
        params.extend(self.antipad_layers().into_iter().map(ViaSearchParam::LayerAntipad));
        for (i, layer) in self.stackup.layers.iter().enumerate() {
            if layer.is_dielectric() {
                params.extend([
                    ViaSearchParam::LayerThickness(i),
                    ViaSearchParam::LayerEpsilonR(i),
                ]);
            }
        }
        params
    }

    fn targets(&self) -> Vec<ViaSearchTarget> {
        vec![
            ViaSearchTarget::CoaxViaZ0,
            ViaSearchTarget::TdrCoaxZ,
            ViaSearchTarget::TdrMinZ,
            ViaSearchTarget::TdrMaxZ,
        ]
    }

    fn first_param(&self) -> ViaSearchParam {
        ViaSearchParam::RingDistance
    }

    fn param_label(&self, param: ViaSearchParam) -> String {
        param.label(self)
    }

    fn target_label(&self, target: ViaSearchTarget) -> &'static str {
        match (target, self.is_differential()) {
            (ViaSearchTarget::CoaxViaZ0, false) => "Coax Via Z0(f)",
            (ViaSearchTarget::CoaxViaZ0, true) => "Via Core Zdiff(f)",
            (ViaSearchTarget::TdrCoaxZ, false) => "TDR Core Z",
            (ViaSearchTarget::TdrCoaxZ, true) => "TDR Core Zdiff",
            (ViaSearchTarget::TdrMinZ, false) => "TDR Min Z",
            (ViaSearchTarget::TdrMinZ, true) => "TDR Min Zdiff",
            (ViaSearchTarget::TdrMaxZ, false) => "TDR Max Z",
            (ViaSearchTarget::TdrMaxZ, true) => "TDR Max Zdiff",
        }
    }

    fn default_target(&self, _target: ViaSearchTarget) -> f64 {
        self.port_ohms
    }

    fn default_tolerance(target: ViaSearchTarget) -> f64 {
        if target == ViaSearchTarget::CoaxViaZ0 {
            0.75
        } else {
            1.0
        }
    }

    fn freq_choice(&self) -> Option<FreqChoice> {
        let cutoff_ghz = (self.core_cutoff_hz().min(self.f_max_hz) * 1e-9).max(2.0);
        Some(FreqChoice {
            use_single: false,
            single_ghz: (0.4 * cutoff_ghz).max(1.0),
            band_ghz: ((0.15 * cutoff_ghz).max(0.5), (0.75 * cutoff_ghz).max(1.5)),
        })
    }

    fn grid_label(results: &ViaResults) -> String {
        let [nx, ny, nz] = results.mesh.grid_size;
        format!("{nx}×{ny}×{nz}")
    }
}
