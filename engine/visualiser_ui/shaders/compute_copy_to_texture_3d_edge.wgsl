// Reconstructs edge current from face currents and projects it into a 3D texture.
// Like the direct component shader, it is topology-driven via `topology`.
struct GridSize {
    nx: u32,
    ny: u32,
    nz: u32,
    _pad: u32,
}

struct Scale {
    linear: f32,
    offset_x: u32,
    offset_y: u32,
    offset_z: u32,
}

struct Params {
    grid_size: GridSize,
    scale: Scale,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> current_x: array<f32>; // [nz, ny, nx+1]
@group(0) @binding(2) var<storage, read> current_y: array<f32>; // [nz, ny+1, nx]
@group(0) @binding(3) var<storage, read> current_z: array<f32>; // [nz+1, ny, nx]
@group(0) @binding(4) var volume: texture_storage_3d<rgba16float, write>;

const TOPOLOGY_EDGE_X: i32 = 0;
const TOPOLOGY_EDGE_Y: i32 = 1;
const TOPOLOGY_EDGE_Z: i32 = 2;
override topology: i32 = TOPOLOGY_EDGE_X;

fn grid_size_i32(grid_size: GridSize) -> vec3<i32> {
    return vec3<i32>(i32(grid_size.nx), i32(grid_size.ny), i32(grid_size.nz));
}

fn data_index(shape: vec3<i32>, i: i32, j: i32, k: i32) -> i32 {
    return k * (shape.x * shape.y) + j * shape.x + i;
}

fn get_Ix(i: i32, j: i32, k: i32, n: vec3<i32>) -> f32 {
    let shape = vec3<i32>(n.x + 1, n.y, n.z);
    if (i < 0 || i >= shape.x || j < 0 || j >= shape.y || k < 0 || k >= shape.z) { return 0.0; }
    return current_x[data_index(shape, i, j, k)];
}

fn get_Iy(i: i32, j: i32, k: i32, n: vec3<i32>) -> f32 {
    let shape = vec3<i32>(n.x, n.y + 1, n.z);
    if (i < 0 || i >= shape.x || j < 0 || j >= shape.y || k < 0 || k >= shape.z) { return 0.0; }
    return current_y[data_index(shape, i, j, k)];
}

fn get_Iz(i: i32, j: i32, k: i32, n: vec3<i32>) -> f32 {
    let shape = vec3<i32>(n.x, n.y, n.z + 1);
    if (i < 0 || i >= shape.x || j < 0 || j >= shape.y || k < 0 || k >= shape.z) { return 0.0; }
    return current_z[data_index(shape, i, j, k)];
}

// Right-hand-rule Ampere curl reconstruction matching kernel_update_voltage.wgsl (@equation(5.3.1)-(5.3.6)).
fn load_edge_current(i: i32, j: i32, k: i32, n: vec3<i32>) -> f32 {
    let Ix_ij1k0 = get_Ix(i, j, k - 1, n);
    let Ix_ij1k1 = get_Ix(i, j, k, n);
    let Ix_ij0k1 = get_Ix(i, j - 1, k, n);
    let Iy_i0jk1 = get_Iy(i - 1, j, k, n);
    let Iy_i1jk1 = get_Iy(i, j, k, n);
    let Iy_i1jk0 = get_Iy(i, j, k - 1, n);
    let Iz_i0j1k = get_Iz(i - 1, j, k, n);
    let Iz_i1j1k = get_Iz(i, j, k, n);
    let Iz_i1j0k = get_Iz(i, j - 1, k, n);

    if (topology == TOPOLOGY_EDGE_X) {
        return (Iz_i1j1k - Iz_i1j0k) - (Iy_i1jk1 - Iy_i1jk0);
    }
    if (topology == TOPOLOGY_EDGE_Y) {
        return (Ix_ij1k1 - Ix_ij1k0) - (Iz_i1j1k - Iz_i0j1k);
    }
    return (Iy_i1jk1 - Iy_i0jk1) - (Ix_ij1k1 - Ix_ij0k1);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let out_dim = textureDimensions(volume);
    if (any(invocation >= out_dim)) { return; }

    let n = grid_size_i32(params.grid_size);
    let i = i32(invocation.x + params.scale.offset_x);
    let j = i32(invocation.y + params.scale.offset_y);
    let k = i32(invocation.z + params.scale.offset_z);
    if (i >= n.x || j >= n.y || k >= n.z) { return; }

    let value = load_edge_current(i, j, k, n);

    textureStore(volume, vec3<i32>(invocation), vec4<f32>(value * params.scale.linear, 0.0, 0.0, 1.0));
}
