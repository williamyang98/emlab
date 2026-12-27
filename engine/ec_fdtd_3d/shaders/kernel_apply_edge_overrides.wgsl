// @bindings(wgpu) kernel_apply_edge_overrides
// Applies deduplicated per-edge PEC sheets and lumped R / C overrides to baked R and C buffers
// between kernel_bake_rlc and kernel_bake_alpha_beta (3 storage buffers <= WebGPU limit of 8).

struct Params {
    count: u32,
    max_R: f32,
    _pad_0: u32,
    _pad_1: u32,
}

struct EdgeOverride {
    edge_idx: u32,
    added_conductance: f32, // G_add = sum(1 / R_lump_edge) [S]
    added_capacitance: f32, // C_add = sum(C_lump_edge) [F]
    is_pec: u32,            // 1 => force R = 0.0 (zero-thickness PEC edge)
    free: f32,              // part of the edge outside of the copper: C / free, G / free
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> overrides: array<EdgeOverride>;
@group(0) @binding(2) var<storage, read_write> R_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> C_buf: array<f32>;
// Only for cut_loss
@group(0) @binding(4) var<storage, read_write> K_buf: array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }

    let ov = overrides[i];
    let idx = ov.edge_idx;

    if (ov.free < 1.0) {
        C_buf[idx] = C_buf[idx] / ov.free;
        if (R_buf[idx] < params.max_R) {
            R_buf[idx] = R_buf[idx] * ov.free;
        }
    }

    if (ov.is_pec != 0u) {
        R_buf[idx] = 0.0;
    } else if (ov.added_conductance > 0.0) {
        let r_bg = R_buf[idx];
        let g_bg = select(0.0, 1.0 / r_bg, r_bg > 0.0 && r_bg < params.max_R);
        let g_tot = g_bg + ov.added_conductance;
        R_buf[idx] = min(1.0 / g_tot, params.max_R);
    }

    if (ov.added_capacitance > 0.0) {
        C_buf[idx] = C_buf[idx] + ov.added_capacitance;
    }
}

// The loss of a dielectric belongs to the capacitance of the cells, so it is cut in the same way.
@compute
@workgroup_size(64, 1, 1)
fn cut_loss(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }
    let ov = overrides[i];
    if (ov.free < 1.0) {
        K_buf[ov.edge_idx] = K_buf[ov.edge_idx] / ov.free;
    }
}
