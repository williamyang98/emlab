// Projects one directly stored field into a 3D texture.
// The shader only knows topology; the Rust binding supplies the matching data buffer.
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
@group(0) @binding(1) var<storage, read> data: array<f32>;
@group(0) @binding(2) var volume: texture_storage_3d<rgba16float, write>;

const TOPOLOGY_EDGE_X: i32 = 0;
const TOPOLOGY_EDGE_Y: i32 = 1;
const TOPOLOGY_EDGE_Z: i32 = 2;
const TOPOLOGY_FACE_X: i32 = 3;
const TOPOLOGY_FACE_Y: i32 = 4;
const TOPOLOGY_FACE_Z: i32 = 5;
const TOPOLOGY_CELL: i32 = 6;
override topology: i32 = TOPOLOGY_EDGE_X;

fn data_shape(n: vec3<i32>) -> vec3<i32> {
    if (topology == TOPOLOGY_EDGE_X) { return vec3<i32>(n.x,     n.y + 1, n.z + 1); }
    if (topology == TOPOLOGY_EDGE_Y) { return vec3<i32>(n.x + 1, n.y,     n.z + 1); }
    if (topology == TOPOLOGY_EDGE_Z) { return vec3<i32>(n.x + 1, n.y + 1, n.z    ); }
    if (topology == TOPOLOGY_FACE_X) { return vec3<i32>(n.x + 1, n.y,     n.z    ); }
    if (topology == TOPOLOGY_FACE_Y) { return vec3<i32>(n.x,     n.y + 1, n.z    ); }
    if (topology == TOPOLOGY_FACE_Z) { return vec3<i32>(n.x,     n.y,     n.z + 1); }
    return vec3<i32>(n.x, n.y, n.z); // TOPOLOGY_CELL
}

fn grid_size_i32(grid_size: GridSize) -> vec3<i32> {
    return vec3<i32>(i32(grid_size.nx), i32(grid_size.ny), i32(grid_size.nz));
}

fn data_index(shape: vec3<i32>, i: i32, j: i32, k: i32) -> i32 {
    return k * (shape.x * shape.y) + j * shape.x + i;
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

    let value = data[data_index(data_shape(n), i, j, k)];

    textureStore(volume, vec3<i32>(invocation), vec4<f32>(value * params.scale.linear, 0.0, 0.0, 1.0));
}
