// @bindings(wgpu) kernel_copper_loss
// The voltage that copper with loss takes from the faces beside it. It goes before kernel_update_current.wgsl, which
// adds what the voltages around the face do: the update is a sum, and this part only needs the currents before it.
struct SkinTerms {
    catch_up: array<vec4<f32>, 2>,   // 2 b
    rest: array<vec4<f32>, 2>,       // 1 - b
    resistance: array<vec4<f32>, 2>, // H
    count: u32,
    _pad_0: u32,
    _pad_1: u32,
    _pad_2: u32,
}

struct Face {
    current_idx: u32,
    squares: f32,
}

@group(0) @binding(0) var<uniform> terms: SkinTerms;
@group(0) @binding(1) var<storage, read> faces: array<Face>;
@group(0) @binding(2) var<storage, read_write> delayed_current: array<array<vec4<f32>, 2>>; // Q
@group(0) @binding(3) var<storage, read_write> I: array<f32>;
// phi is in stored_phi.wgsl, which is added to this file. All of these faces have a mark.

@compute
@workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let n = gid.y * groups.x * 64u + gid.x;
    if (n >= terms.count) {
        return;
    }
    let face = faces[n];
    let current = I[face.current_idx];
    var drop = 0.0;
    for (var p = 0u; p < 2u; p++) {
        let Q = delayed_current[n][p];
        let lag = terms.rest[p] * current - Q; // @equation(8.3.5)
        drop += dot(terms.resistance[p], lag);
        delayed_current[n][p] = Q + terms.catch_up[p] * lag; // @equation(8.4.2)
    }
    I[face.current_idx] = current - phi_of_face(face.current_idx, 0.0) * face.squares * drop; // @equation(8.4.1)
}
