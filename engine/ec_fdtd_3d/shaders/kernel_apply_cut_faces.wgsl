// @bindings(wgpu) kernel_apply_cut_faces
// Changes the baked inductance of faces that are partly inside copper, or beside copper with loss, between kernel_bake_rlc and kernel_bake_phi.

struct Params {
    count: u32,
    max_L: f32,
    _pad_0: u32,
    _pad_1: u32,
}

struct FaceChange {
    face_idx: u32,
    free: f32,    // the part of the face outside of the copper
    added_L: f32, // of copper with loss
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> faces: array<FaceChange>;
@group(0) @binding(2) var<storage, read_write> L_buf: array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }
    let face = faces[i];
    let L = L_buf[face.face_idx];
    if (L < params.max_L) {
        L_buf[face.face_idx] = L * face.free + face.added_L;
    }
}
