// @bindings(wgpu) kernel_sample_probes
//
// Samples and reduces 3D axis-aligned probe regions from one EC-FDTD field buffer into a
// dense `[sample_index, total_probes]` GPU recording buffer. One 64-thread workgroup handles
// one probe via parallel tree reduction (zero atomics, deterministic order, 3 storage buffers).

struct ComponentParams {
    data_size_x: u32,
    data_size_y: u32,
    data_size_z: u32,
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
    sample_stride: u32, // temporal stride >= 1 (1 = evaluate every recorded sample)
}

@group(0) @binding(0) var<uniform> params: ComponentParams;
@group(0) @binding(1) var<uniform> cursor: SampleCursor;
@group(0) @binding(2) var<storage, read> field: array<f32>;        // shape=[z, y, x]
@group(0) @binding(3) var<storage, read> probes: array<ProbeDesc>; // length=probe_count
@group(0) @binding(4) var<storage, read_write> output: array<f32>; // shape=[capacity, total_probes]

const WORKGROUP_SIZE: u32 = 64u;
const REDUCTION_SUM: u32 = 0u;
const REDUCTION_MEAN: u32 = 1u;
const REDUCTION_MAX_ABS: u32 = 2u;
const REDUCTION_SUM_SQUARES: u32 = 3u;

var<workgroup> shared_acc: array<f32, 64>;

@compute
@workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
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
    let nx = params.data_size_x;
    let ny = params.data_size_y;
    let field_xy = nx * ny;

    var acc: f32 = 0.0;
    var linear = tid;
    while (linear < total_elems) {
        let lz = linear / slice_xy;
        let rem = linear - lz * slice_xy;
        let ly = rem / sx;
        let lx = rem - ly * sx;

        let gx = p.offset_x + lx * step_x;
        let gy = p.offset_y + ly * step_y;
        let gz = p.offset_z + lz * step_z;
        let v = field[gz * field_xy + gy * nx + gx];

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
