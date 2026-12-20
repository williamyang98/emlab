// @bindings(wgpu) kernel_lumped_inductor
// Two-phase Yee leapfrog update for lumped inductors connected across electric voltage edges:
//   1. apply_to_voltage: V^{n+1} -= alpha * I_L^{n+1/2}
//   2. update_current:   I_L^{n+3/2} = I_L^{n+1/2} + (dt / L_edge) * V^{n+1}
// Uses 3 storage buffers total (<= WebGPU baseline limit of 8).

struct Params {
    count: u32,
    _pad_0: u32,
    _pad_1: u32,
    _pad_2: u32,
}

struct LumpedInductorEdge {
    edge_idx: u32,
    dt_over_l: f32,
    current: f32,
    _pad_0: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> V: array<f32>;
@group(0) @binding(2) var<storage, read> alpha_beta: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> inductors: array<LumpedInductorEdge>;

@compute
@workgroup_size(64, 1, 1)
fn apply_to_voltage(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }
    let ind = inductors[i];
    let idx = ind.edge_idx;
    V[idx] = V[idx] - alpha_beta[idx].x * ind.current;
}

@compute
@workgroup_size(64, 1, 1)
fn update_current(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }
    let ind = inductors[i];
    let idx = ind.edge_idx;
    inductors[i].current = ind.current + ind.dt_over_l * V[idx];
}
