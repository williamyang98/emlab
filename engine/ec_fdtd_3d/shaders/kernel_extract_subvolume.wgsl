// @bindings(wgpu) kernel_extract_subvolume
//
// Extracts an axis-aligned 3D ROI, 2D slice (any axis), or strided downsampled subvolume
// from a 3D EC-FDTD field buffer into a tightly packed contiguous output buffer.
// Uses only 2 storage buffers (1 read, 1 read_write) + 1 uniform buffer so it stays well
// within WebGPU's 8-storage-buffer baseline limit.

struct ExtractParams {
    src_size_x: u32,
    src_size_y: u32,
    src_size_z: u32,
    dst_offset: u32,
    offset_x: u32,
    offset_y: u32,
    offset_z: u32,
    src_elem_stride: u32,
    out_size_x: u32,
    out_size_y: u32,
    out_size_z: u32,
    src_elem_offset: u32,
    stride_x: u32,
    stride_y: u32,
    stride_z: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: ExtractParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;       // shape=[src_z, src_y, src_x]
@group(0) @binding(2) var<storage, read_write> dst: array<f32>; // packed subvolume at dst_offset

@compute
@workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let ox = params.out_size_x;
    let oy = params.out_size_y;
    let oz = params.out_size_z;
    let total = ox * oy * oz;
    if (total == 0u) {
        return;
    }

    let oxy = ox * oy;
    let nx = params.src_size_x;
    let nxy = nx * params.src_size_y;
    let grid_stride = num_wg.x * 64u;

    var idx = gid.x;
    while (idx < total) {
        let lz = idx / oxy;
        let rem = idx - lz * oxy;
        let ly = rem / ox;
        let lx = rem - ly * ox;

        let gx = params.offset_x + lx * params.stride_x;
        let gy = params.offset_y + ly * params.stride_y;
        let gz = params.offset_z + lz * params.stride_z;

        dst[params.dst_offset + idx] = src[(gz * nxy + gy * nx + gx) * params.src_elem_stride + params.src_elem_offset];
        idx += grid_stride;
    }
}
