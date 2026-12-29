// The end of kernel_update_voltage.wgsl for a grid with loss in its dielectrics.
// External source term alpha * I_source is applied in kernel_apply_current_source.wgsl. That is after the delayed
// voltages have moved on, which is right, as they only need the voltage of the step before.
struct LossTerms {
    catch_up: vec2<f32>,    // 2 b
    rest: vec2<f32>,        // 1 - b
    conductance: vec2<f32>, // 2 G / K
    _pad: vec2<f32>,
}

@group(0) @binding(6) var<storage,read> loss_capacitance: array<f32>; // K
@group(0) @binding(7) var<storage,read_write> delayed_voltage: array<vec2<f32>>; // Q
@group(0) @binding(8) var<uniform> loss_terms: LossTerms;

fn update_edge(v_idx: u32, alpha_beta_idx: u32, cI: f32) {
    let ab = alpha_beta[alpha_beta_idx];
    let v = V[v_idx];
    let K = loss_capacitance[v_idx];
    var current = cI;
    if (K != 0.0) {
        let Q = delayed_voltage[alpha_beta_idx];
        let lag = loss_terms.rest * v - Q; // @equation(7.3.7)
        current += K * dot(loss_terms.conductance, lag);
        delayed_voltage[alpha_beta_idx] = Q + loss_terms.catch_up * lag; // @equation(7.4.2)
    }
    V[v_idx] = -ab.x * current + ab.y * v; // @equation(7.4.1)
}
