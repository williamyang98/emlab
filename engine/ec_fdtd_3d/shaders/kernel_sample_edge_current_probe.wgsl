// @bindings(wgpu) kernel_sample_edge_current_probe
//
// Samples and reduces circuital edge current (discrete right-hand-rule Ampere curl of surrounding
// face magnetic currents, @equation(5.3.1)-(5.3.6)) over 3D axis-aligned probe regions into the
// shared `[sample_index, total_probes]` GPU probe recording buffer.
//
// Uses 4 storage buffers (i_next, i_prev, probes, output), staying well under WebGPU's 8-buffer limit.

struct EdgeCurrentProbeParams {
    grid_size_x: u32,
    grid_size_y: u32,
    grid_size_z: u32,
    probe_count: u32, // 16 bytes
}

struct SampleCursor {
    sample_index: u32,
    total_probes: u32,
    _pad_0: u32,
    _pad_1: u32, // 16 bytes
}

struct ProbeDesc {
    offset_x: u32,
    offset_y: u32,
    offset_z: u32,
    reduction: u32,     // 0=Sum, 1=Mean, 2=MaxAbs, 3=SumSquares
    size_x: u32,
    size_y: u32,
    size_z: u32,
    output_slot: u32,
    stride_x: u32,      // spatial subsampling stride >= 1
    stride_y: u32,      // spatial subsampling stride >= 1
    stride_z: u32,      // spatial subsampling stride >= 1
    sample_stride: u32, // temporal stride >= 1
}

@group(0) @binding(0) var<uniform> params: EdgeCurrentProbeParams;
@group(0) @binding(1) var<uniform> cursor: SampleCursor;
@group(0) @binding(2) var<storage, read> i_next: array<f32>;       // X: Iz, Y: Ix, Z: Iy
@group(0) @binding(3) var<storage, read> i_prev: array<f32>;       // X: Iy, Y: Iz, Z: Ix
@group(0) @binding(4) var<storage, read> probes: array<ProbeDesc>; // length=probe_count
@group(0) @binding(5) var<storage, read_write> output: array<f32>; // shape=[capacity, total_probes]

const WORKGROUP_SIZE: u32 = 64u;
const REDUCTION_SUM: u32 = 0u;
const REDUCTION_MEAN: u32 = 1u;
const REDUCTION_MAX_ABS: u32 = 2u;
const REDUCTION_SUM_SQUARES: u32 = 3u;

const AXIS_X: u32 = 0u;
const AXIS_Y: u32 = 1u;
const AXIS_Z: u32 = 2u;

var<workgroup> shared_acc: array<f32, 64>;

fn get_i_next(i: i32, j: i32, k: i32, mx: i32, my: i32, mz: i32) -> f32 {
    if (i < 0 || i >= mx || j < 0 || j >= my || k < 0 || k >= mz) {
        return 0.0;
    }
    return i_next[k * (mx * my) + j * mx + i];
}

fn get_i_prev(i: i32, j: i32, k: i32, mx: i32, my: i32, mz: i32) -> f32 {
    if (i < 0 || i >= mx || j < 0 || j >= my || k < 0 || k >= mz) {
        return 0.0;
    }
    return i_prev[k * (mx * my) + j * mx + i];
}

fn sample_edge_current(i: i32, j: i32, k: i32, axis: u32) -> f32 {
    let nx = i32(params.grid_size_x);
    let ny = i32(params.grid_size_y);
    let nz = i32(params.grid_size_z);

    if (axis == AXIS_X) {
        // I_next = Iz [Nz+1, Ny, Nx], I_prev = Iy [Nz, Ny+1, Nx]
        // @equation(5.3.1), @equation(5.3.2)
        let d_iz_dy = get_i_next(i, j, k, nx, ny, nz + 1) - get_i_next(i, j - 1, k, nx, ny, nz + 1);
        let d_iy_dz = get_i_prev(i, j, k, nx, ny + 1, nz) - get_i_prev(i, j, k - 1, nx, ny + 1, nz);
        return d_iz_dy - d_iy_dz;
    } else if (axis == AXIS_Y) {
        // I_next = Ix [Nz, Ny, Nx+1], I_prev = Iz [Nz+1, Ny, Nx]
        // @equation(5.3.3), @equation(5.3.4)
        let d_ix_dz = get_i_next(i, j, k, nx + 1, ny, nz) - get_i_next(i, j, k - 1, nx + 1, ny, nz);
        let d_iz_dx = get_i_prev(i, j, k, nx, ny, nz + 1) - get_i_prev(i - 1, j, k, nx, ny, nz + 1);
        return d_ix_dz - d_iz_dx;
    } else {
        // I_next = Iy [Nz, Ny+1, Nx], I_prev = Ix [Nz, Ny, Nx+1]
        // @equation(5.3.5), @equation(5.3.6)
        let d_iy_dx = get_i_next(i, j, k, nx, ny + 1, nz) - get_i_next(i - 1, j, k, nx, ny + 1, nz);
        let d_ix_dy = get_i_prev(i, j, k, nx + 1, ny, nz) - get_i_prev(i, j - 1, k, nx + 1, ny, nz);
        return d_iy_dx - d_ix_dy;
    }
}

fn reduce_edge_probes(wg_id: vec3<u32>, local_id: vec3<u32>, axis: u32) {
    let probe_idx = wg_id.x;
    if (probe_idx >= params.probe_count) {
        return;
    }

    let tid = local_id.x;
    let p = probes[probe_idx];

    if (p.sample_stride > 1u && (cursor.sample_index % p.sample_stride) != 0u) {
        if (tid == 0u) {
            let prev_index = (cursor.sample_index - 1u) * cursor.total_probes + p.output_slot;
            let out_index = cursor.sample_index * cursor.total_probes + p.output_slot;
            output[out_index] = output[prev_index];
        }
        return;
    }

    let step_x = max(p.stride_x, 1u);
    let step_y = max(p.stride_y, 1u);
    let step_z = max(p.stride_z, 1u);
    let sx = (p.size_x + step_x - 1u) / step_x;
    let sy = (p.size_y + step_y - 1u) / step_y;
    let sz = (p.size_z + step_z - 1u) / step_z;
    let total_elems = sx * sy * sz;
    let slice_xy = sx * sy;

    var acc: f32 = 0.0;
    var linear = tid;
    while (linear < total_elems) {
        let lz = linear / slice_xy;
        let rem = linear - lz * slice_xy;
        let ly = rem / sx;
        let lx = rem - ly * sx;

        let gx = i32(p.offset_x + lx * step_x);
        let gy = i32(p.offset_y + ly * step_y);
        let gz = i32(p.offset_z + lz * step_z);
        let v = sample_edge_current(gx, gy, gz, axis);

        switch (p.reduction) {
            case REDUCTION_SUM, REDUCTION_MEAN: {
                acc += v;
            }
            case REDUCTION_MAX_ABS: {
                acc = max(acc, abs(v));
            }
            case REDUCTION_SUM_SQUARES: {
                acc += v * v;
            }
            default: {}
        }
        linear += WORKGROUP_SIZE;
    }

    shared_acc[tid] = acc;
    workgroupBarrier();

    var stride: u32 = WORKGROUP_SIZE / 2u;
    while (stride > 0u) {
        if (tid < stride) {
            let other = shared_acc[tid + stride];
            if (p.reduction == REDUCTION_MAX_ABS) {
                shared_acc[tid] = max(shared_acc[tid], other);
            } else {
                shared_acc[tid] = shared_acc[tid] + other;
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        var result = shared_acc[0];
        if (p.reduction == REDUCTION_MEAN && total_elems > 0u) {
            result = result / f32(total_elems);
        }
        let out_index = cursor.sample_index * cursor.total_probes + p.output_slot;
        output[out_index] = result;
    }
}

@compute
@workgroup_size(64, 1, 1)
fn sample_edge_x(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    reduce_edge_probes(wg_id, local_id, AXIS_X);
}

@compute
@workgroup_size(64, 1, 1)
fn sample_edge_y(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    reduce_edge_probes(wg_id, local_id, AXIS_Y);
}

@compute
@workgroup_size(64, 1, 1)
fn sample_edge_z(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    reduce_edge_probes(wg_id, local_id, AXIS_Z);
}
