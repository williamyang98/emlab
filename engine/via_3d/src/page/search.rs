//! Names and starting values for the search tab.

use search_ui::{FreqChoice, SearchLabels, SearchPage};

use crate::{ViaConfig, ViaResults, ViaSearchParam, ViaSearchTarget};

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
            params.extend([ViaSearchParam::ViaPitch, ViaSearchParam::TraceGap]);
        }
        if self.return_vias.is_some() {
            params.push(ViaSearchParam::RingRadius);
        }
        params.push(ViaSearchParam::BarrelRadius);
        if self.return_vias.is_some() {
            params.push(ViaSearchParam::ReturnViaRadius);
        }
        params.push(ViaSearchParam::AntipadRadius);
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
        let tdr = [
            ViaSearchTarget::TdrCoaxZ,
            ViaSearchTarget::TdrMinZ,
            ViaSearchTarget::TdrMaxZ,
        ];
        let has_core = self.return_vias.is_some() || self.is_differential();
        has_core
            .then_some(ViaSearchTarget::CoaxViaZ0)
            .into_iter()
            .chain(tdr)
            .collect()
    }

    fn first_param(&self) -> ViaSearchParam {
        if self.return_vias.is_some() {
            ViaSearchParam::RingRadius
        } else {
            ViaSearchParam::AntipadRadius
        }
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
