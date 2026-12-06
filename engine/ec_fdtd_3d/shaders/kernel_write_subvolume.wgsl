// @bindings(wgpu) kernel_write_subvolume
//
// Scatters a tightly packed 3D `[box_z, box_y, box_x]` f32 upload buffer into an axis-aligned
// sub-box `[offset .. offset + box_size)` of a 3D EC-FDTD field or equivalent-circuit parameter
// buffer (`Vx..Iz`, `Rx..Lz`). Uses 2 storage buffers + 1 uniform buffer.

struct WriteParams {
    dst_size_x: u32,
    dst_size_y: u32,
    dst_size_z: u32,
    src_offset: u32,
    offset_x: u32,
    offset_y: u32,
    offset_z: u32,
    _pad0: u32,
    box_size_x: u32,
    box_size_y: u32,
    box_size_z: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: WriteParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;       // packed [box_z, box_y, box_x]
@group(0) @binding(2) var<storage, read_write> dst: array<f32>; // shape=[dst_z, dst_y, dst_x]

@compute
@workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let bx = params.box_size_x;
    let by = params.box_size_y;
    let bz = params.box_size_z;
    let total = bx * by * bz;
    if (total == 0u) {
        return;
    }

    let bxy = bx * by;
    let nx = params.dst_size_x;
    let nxy = nx * params.dst_size_y;
    let grid_stride = num_wg.x * 64u;

    var idx = gid.x;
    while (idx < total) {
        let lz = idx / bxy;
        let rem = idx - lz * bxy;
        let ly = rem / bx;
        let lx = rem - ly * bx;

        let gx = params.offset_x + lx;
        let gy = params.offset_y + ly;
        let gz = params.offset_z + lz;

        dst[gz * nxy + gy * nx + gx] = src[params.src_offset + idx];
        idx += grid_stride;
    }
}
