// The end of kernel_update_voltage.wgsl for a grid without loss in its dielectrics.
// External source term alpha * I_source is applied in kernel_apply_current_source.wgsl.
// @equation(5.4.1), @equation(5.4.2), @equation(5.4.3)
fn update_edge(v_idx: u32, alpha_beta_idx: u32, cI: f32) {
    let ab = alpha_beta[alpha_beta_idx];
    V[v_idx] = -ab.x * cI + ab.y * V[v_idx];
}
