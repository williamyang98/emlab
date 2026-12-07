// @bindings(wgpu) kernel_accumulate_ntff_dft
// Running frequency-domain DFT accumulator on one face of a 3D Huygens box.
//
// Uses 6 storage buffers (Vt1, Vt2, It1, It2, trig, accum), staying strictly within
// WebGPU's 8-storage-buffer-per-stage default limit.
//
// Face axes use right-handed cyclic ordering (t1 x t2 = +normal):
//   axis == 0 (X face): normal = X, u = Y (t1 = Vy, Iy), v = Z (t2 = Vz, Iz)
//   axis == 1 (Y face): normal = Y, u = Z (t1 = Vz, Iz), v = X (t2 = Vx, Ix)
//   axis == 2 (Z face): normal = Z, u = X (t1 = Vx, Ix), v = Y (t2 = Vy, Iy)

struct NtffFaceParams {
    grid_size_x: u32,
    grid_size_y: u32,
    grid_size_z: u32,
    axis: u32,
    plane_index: u32,
    u_start: u32,
    u_len: u32,
    v_start: u32,
    v_len: u32,
    num_freqs: u32,
    accum_base_f32: u32,
    decay: f32,
}

@group(0) @binding(0) var<uniform> params: NtffFaceParams;
@group(0) @binding(1) var<storage, read> vt1: array<f32>;
@group(0) @binding(2) var<storage, read> vt2: array<f32>;
@group(0) @binding(3) var<storage, read> it1: array<f32>;
@group(0) @binding(4) var<storage, read> it2: array<f32>;
@group(0) @binding(5) var<storage, read> trig: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> accum: array<f32>;

fn idx3(i: u32, j: u32, k: u32, sx: u32, sy: u32) -> u32 {
    return (k * sy + j) * sx + i;
}

@compute
@workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lu = gid.x;
    let lv = gid.y;
    if (lu >= params.u_len || lv >= params.v_len) {
        return;
    }

    let u = params.u_start + lu;
    let v = params.v_start + lv;
    let p = params.plane_index;
    let nx = params.grid_size_x;
    let ny = params.grid_size_y;

    var v1: f32 = 0.0;
    var v2: f32 = 0.0;
    var h1: f32 = 0.0;
    var h2: f32 = 0.0;

    if (params.axis == 0u) {
        // X face at i = p, j = u, k = v
        // Vy: [Nz+1, Ny, Nx+1], Vz: [Nz, Ny+1, Nx+1]
        // Iy: [Nz, Ny+1, Nx],   Iz: [Nz+1, Ny, Nx]
        let i = p;
        let j = u;
        let k = v;
        v1 = 0.5 * (
            vt1[idx3(i, j, k, nx + 1u, ny)] +
            vt1[idx3(i, j, k + 1u, nx + 1u, ny)]
        );
        v2 = 0.5 * (
            vt2[idx3(i, j, k, nx + 1u, ny + 1u)] +
            vt2[idx3(i, j + 1u, k, nx + 1u, ny + 1u)]
        );
        h1 = 0.25 * (
            it1[idx3(i - 1u, j, k, nx, ny + 1u)] +
            it1[idx3(i - 1u, j + 1u, k, nx, ny + 1u)] +
            it1[idx3(i, j, k, nx, ny + 1u)] +
            it1[idx3(i, j + 1u, k, nx, ny + 1u)]
        );
        h2 = 0.25 * (
            it2[idx3(i - 1u, j, k, nx, ny)] +
            it2[idx3(i - 1u, j, k + 1u, nx, ny)] +
            it2[idx3(i, j, k, nx, ny)] +
            it2[idx3(i, j, k + 1u, nx, ny)]
        );
    } else if (params.axis == 1u) {
        // Y face at j = p, k = u, i = v
        // Vz: [Nz, Ny+1, Nx+1], Vx: [Nz+1, Ny+1, Nx]
        // Iz: [Nz+1, Ny, Nx],   Ix: [Nz, Ny, Nx+1]
        let i = v;
        let j = p;
        let k = u;
        v1 = 0.5 * (
            vt1[idx3(i, j, k, nx + 1u, ny + 1u)] +
            vt1[idx3(i + 1u, j, k, nx + 1u, ny + 1u)]
        );
        v2 = 0.5 * (
            vt2[idx3(i, j, k, nx, ny + 1u)] +
            vt2[idx3(i, j, k + 1u, nx, ny + 1u)]
        );
        h1 = 0.25 * (
            it1[idx3(i, j - 1u, k, nx, ny)] +
            it1[idx3(i, j - 1u, k + 1u, nx, ny)] +
            it1[idx3(i, j, k, nx, ny)] +
            it1[idx3(i, j, k + 1u, nx, ny)]
        );
        h2 = 0.25 * (
            it2[idx3(i, j - 1u, k, nx + 1u, ny)] +
            it2[idx3(i + 1u, j - 1u, k, nx + 1u, ny)] +
            it2[idx3(i, j, k, nx + 1u, ny)] +
            it2[idx3(i + 1u, j, k, nx + 1u, ny)]
        );
    } else {
        // Z face at k = p, i = u, j = v
        // Vx: [Nz+1, Ny+1, Nx], Vy: [Nz+1, Ny, Nx+1]
        // Ix: [Nz, Ny, Nx+1],   Iy: [Nz, Ny+1, Nx]
        let i = u;
        let j = v;
        let k = p;
        v1 = 0.5 * (
            vt1[idx3(i, j, k, nx, ny + 1u)] +
            vt1[idx3(i, j + 1u, k, nx, ny + 1u)]
        );
        v2 = 0.5 * (
            vt2[idx3(i, j, k, nx + 1u, ny)] +
            vt2[idx3(i + 1u, j, k, nx + 1u, ny)]
        );
        h1 = 0.25 * (
            it1[idx3(i, j, k - 1u, nx + 1u, ny)] +
            it1[idx3(i + 1u, j, k - 1u, nx + 1u, ny)] +
            it1[idx3(i, j, k, nx + 1u, ny)] +
            it1[idx3(i + 1u, j, k, nx + 1u, ny)]
        );
        h2 = 0.25 * (
            it2[idx3(i, j, k - 1u, nx, ny + 1u)] +
            it2[idx3(i, j + 1u, k - 1u, nx, ny + 1u)] +
            it2[idx3(i, j, k, nx, ny + 1u)] +
            it2[idx3(i, j + 1u, k, nx, ny + 1u)]
        );
    }

    let cell_idx = lv * params.u_len + lu;
    let face_cells = params.u_len * params.v_len;

    let d = params.decay;
    for (var f: u32 = 0u; f < params.num_freqs; f = f + 1u) {
        let cs = trig[f];
        let c = cs.x;
        let s = cs.y;
        let base = params.accum_base_f32 + (f * face_cells + cell_idx) * 8u;
        accum[base + 0u] = accum[base + 0u] * d + v1 * c;
        accum[base + 1u] = accum[base + 1u] * d + v1 * s;
        accum[base + 2u] = accum[base + 2u] * d + v2 * c;
        accum[base + 3u] = accum[base + 3u] * d + v2 * s;
        accum[base + 4u] = accum[base + 4u] * d + h1 * c;
        accum[base + 5u] = accum[base + 5u] * d + h1 * s;
        accum[base + 6u] = accum[base + 6u] * d + h2 * c;
        accum[base + 7u] = accum[base + 7u] * d + h2 * s;
    }
}
