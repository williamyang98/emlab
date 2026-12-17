//! Names shared by the pages of traces over a board.

use pcb_stackup::PcbStackup;
use rf_math::{LineParam, LineTarget};

/// Every parameter of a trace on `stackup`.
pub fn line_params(stackup: &PcbStackup, is_pair: bool, has_guard: bool) -> Vec<LineParam> {
    let mut params = vec![LineParam::TraceWidth];
    if is_pair {
        params.push(LineParam::PairGap);
    }
    if has_guard {
        params.push(LineParam::GuardGap);
    }
    for (i, layer) in stackup.layers.iter().enumerate() {
        if layer.is_dielectric() {
            params.extend([LineParam::LayerThickness(i), LineParam::LayerEpsilonR(i)]);
        }
    }
    params
}

pub fn line_param_label(param: LineParam, stackup: &PcbStackup) -> String {
    let layer = |i: usize| stackup.layers.get(i).map_or("Layer", |l| l.name.as_str());
    match param {
        LineParam::TraceWidth => "Trace width W".to_owned(),
        LineParam::PairGap => "Pair gap S".to_owned(),
        LineParam::GuardGap => "Coplanar guard gap CS".to_owned(),
        LineParam::BroadsideOffset => "Broadside spacing BS".to_owned(),
        LineParam::LayerThickness(i) => format!("{} thickness", layer(i)),
        LineParam::LayerEpsilonR(i) => format!("{} εr", layer(i)),
    }
}

pub fn line_target_label(target: LineTarget) -> &'static str {
    match target {
        LineTarget::Z0 => "Characteristic Z0",
        LineTarget::ZDiff => "Differential Z_diff",
        LineTarget::ZComm => "Common Z_comm",
        LineTarget::Z0Even => "Even Mode Z0e",
        LineTarget::Z0Odd => "Odd Mode Z0o",
        LineTarget::CouplingK => "Coupling k",
        LineTarget::EpsEff => "Effective ε_eff",
    }
}
