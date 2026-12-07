// @bindings(wgpu) kernel_eval_ntff_far_field
// Full-GPU Near-to-Far-Field (NTFF) Huygens-box reduction shader.
//
// Reads the VRAM DFT accumulator buffer directly (zero multi-MB CPU readback) and
// computes both closed-surface Poynting radiated power P_rad(f) and far-field
// spherical components (E_theta, E_phi) for arbitrary (theta, phi, freq) queries.
//
// Uses 6 storage buffers (accum, cells, eval_freqs, angles, p_rad_out, ff_out),
// staying strictly within WebGPU's 8-storage-buffer-per-stage default limit.

struct NtffEvalParams {
    total_cells: u32,
    num_angles: u32,
    num_eval_freqs: u32,
    _pad: u32,
}

struct NtffCellGeom {
    rel_pos: vec3<f32>,
    area_m2: f32,
    inv_du: f32,
    inv_dv: f32,
    inv_dual_du: f32,
    inv_dual_dv: f32,
    t1_axis: u32,
    t2_axis: u32,
    face_sign: f32,
    face_accum_base: u32,
    face_cells: u32,
    local_cell: u32,
    _pad0: u32,
    _pad1: u32,
}

struct NtffFreqDesc {
    orig_freq_idx: u32,
    k0: f32,
    dt_eff: f32,
    h_cos: f32,
    h_sin: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

struct NtffAngleDesc {
    r_hat: vec3<f32>,
    _pad0: f32,
    th_hat: vec3<f32>,
    _pad1: f32,
    ph_hat: vec3<f32>,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: NtffEvalParams;
@group(0) @binding(1) var<storage, read> accum: array<f32>;
@group(0) @binding(2) var<storage, read> cells: array<NtffCellGeom>;
@group(0) @binding(3) var<storage, read> eval_freqs: array<NtffFreqDesc>;
@group(0) @binding(4) var<storage, read> angles: array<NtffAngleDesc>;
@group(0) @binding(5) var<storage, read_write> p_rad_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> ff_out: array<vec4<f32>>;

const ETA_0_SI: f32 = 376.73032;
const INV_FOUR_PI: f32 = 0.07957747154594767;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn axis_comp(v: vec3<f32>, axis: u32) -> f32 {
    if (axis == 0u) {
        return v.x;
    } else if (axis == 1u) {
        return v.y;
    }
    return v.z;
}

var<workgroup> wg_prad: array<f32, 256>;
var<workgroup> wg_ff: array<vec4<f32>, 256>;

// Dispatched with workgroups = (1, num_eval_freqs, 1)
@compute
@workgroup_size(256, 1, 1)
fn eval_p_rad(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let ef = wid.y;
    if (ef >= params.num_eval_freqs) {
        return;
    }

    let fd = eval_freqs[ef];
    let h_scale = vec2<f32>(fd.h_cos, fd.h_sin);
    var sum_p: f32 = 0.0;

    var c = tid;
    while (c < params.total_cells) {
        let cell = cells[c];
        let base = cell.face_accum_base + (fd.orig_freq_idx * cell.face_cells + cell.local_cell) * 8u;

        let e1 = vec2<f32>(accum[base + 0u], accum[base + 1u]) * (fd.dt_eff * cell.inv_du);
        let e2 = vec2<f32>(accum[base + 2u], accum[base + 3u]) * (fd.dt_eff * cell.inv_dv);
        let h1 = cmul(vec2<f32>(accum[base + 4u], accum[base + 5u]), h_scale) * cell.inv_dual_du;
        let h2 = cmul(vec2<f32>(accum[base + 6u], accum[base + 7u]), h_scale) * cell.inv_dual_dv;

        // Re(E1 * conj(H2) - E2 * conj(H1))
        let cross_re = (e1.x * h2.x + e1.y * h2.y) - (e2.x * h1.x + e2.y * h1.y);
        sum_p = sum_p + 0.5 * cell.face_sign * cross_re * cell.area_m2;
        c = c + 256u;
    }

    wg_prad[tid] = sum_p;
    workgroupBarrier();

    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            wg_prad[tid] = wg_prad[tid] + wg_prad[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        p_rad_out[ef] = wg_prad[0];
    }
}

// Dispatched with workgroups = (num_angles, num_eval_freqs, 1)
@compute
@workgroup_size(256, 1, 1)
fn eval_far_field(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let a = wid.x;
    let ef = wid.y;
    if (a >= params.num_angles || ef >= params.num_eval_freqs) {
        return;
    }

    let fd = eval_freqs[ef];
    let ang = angles[a];
    let h_scale = vec2<f32>(fd.h_cos, fd.h_sin);

    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);

    var c = tid;
    while (c < params.total_cells) {
        let cell = cells[c];
        let base = cell.face_accum_base + (fd.orig_freq_idx * cell.face_cells + cell.local_cell) * 8u;

        let e1 = vec2<f32>(accum[base + 0u], accum[base + 1u]) * (fd.dt_eff * cell.inv_du);
        let e2 = vec2<f32>(accum[base + 2u], accum[base + 3u]) * (fd.dt_eff * cell.inv_dv);
        let h1 = cmul(vec2<f32>(accum[base + 4u], accum[base + 5u]), h_scale) * cell.inv_dual_du;
        let h2 = cmul(vec2<f32>(accum[base + 6u], accum[base + 7u]), h_scale) * cell.inv_dual_dv;

        let s_area = cell.face_sign * cell.area_m2;
        // J_s * dS = (-s*dS * H2) t1 + (+s*dS * H1) t2
        let j1 = h2 * (-s_area);
        let j2 = h1 * s_area;
        // M_s * dS = (+s*dS * E2) t1 + (-s*dS * E1) t2
        let m1 = e2 * s_area;
        let m2 = e1 * (-s_area);

        let th1 = axis_comp(ang.th_hat, cell.t1_axis);
        let th2 = axis_comp(ang.th_hat, cell.t2_axis);
        let ph1 = axis_comp(ang.ph_hat, cell.t1_axis);
        let ph2 = axis_comp(ang.ph_hat, cell.t2_axis);

        let n_th = j1 * th1 + j2 * th2;
        let n_ph = j1 * ph1 + j2 * ph2;
        let l_th = m1 * th1 + m2 * th2;
        let l_ph = m1 * ph1 + m2 * ph2;

        let phase = fd.k0 * dot(ang.r_hat, cell.rel_pos);
        let exp_p = vec2<f32>(cos(phase), sin(phase));

        let term_th = cmul(n_th * ETA_0_SI + l_ph, exp_p);
        let term_ph = cmul(n_ph * ETA_0_SI - l_th, exp_p);
        acc = acc + vec4<f32>(term_th.x, term_th.y, term_ph.x, term_ph.y);

        c = c + 256u;
    }

    wg_ff[tid] = acc;
    workgroupBarrier();

    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            wg_ff[tid] = wg_ff[tid] + wg_ff[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        // Multiply by pre = -j * k0 / (4 * pi): (re, im) * (-j * scale) = (im * scale, -re * scale)
        let s = fd.k0 * INV_FOUR_PI;
        let v = wg_ff[0];
        let out_idx = ef * params.num_angles + a;
        ff_out[out_idx] = vec4<f32>(v.y * s, -v.x * s, v.w * s, -v.z * s);
    }
}
