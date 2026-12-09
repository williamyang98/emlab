// Analytical CSG sphere-tracing raymarcher for `ec_fdtd_3d::ContinuousScene`.
// Supports dual-SDF opaque + translucent dielectrics, per-material visibility/opacity, and
// per-op hide/highlight flags. Uses 2 storage buffers (ops + materials, @pitfall(PIT-001)).

struct Vec4f {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

struct RGBA {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

struct Params {
    camera_position: Vec4f,
    camera_forward: Vec4f,
    camera_right: Vec4f,
    camera_up: Vec4f,
    // (tan_half_fov, aspect_ratio, hit_eps, sheet_half_thickness)
    projection: Vec4f,
    bounds_min: Vec4f,
    bounds_max: Vec4f,
    clip_min: Vec4f,
    clip_max: Vec4f,
    background: RGBA,
    // (op_count, material_count, max_steps, transparent_background)
    counts: vec4<u32>,
    // (opacity, ambient, diffuse, specular)
    lighting: Vec4f,
    // (near, far, 0, 0) for `csg_fragment_depth`
    depth: Vec4f,
}

struct GpuCsgOp {
    op_kind: u32,
    prim_kind: u32,
    material_id: u32,
    target_material_id: u32,
    // xyz = world center, w = per-op opacity multiplier in [0, 1]
    origin: Vec4f,
    params: Vec4f,
    // xyz = row 0 of R^T, w = OP_FLAG_* bits encoded as integer float
    inv_rot_row0: Vec4f,
    inv_rot_row1: Vec4f,
    inv_rot_row2: Vec4f,
}

struct GpuMaterialVisual {
    color: RGBA,
    metallic: f32,
    visible: u32,
    _pad_0: u32,
    _pad_1: u32,
}

const OP_ADD: u32 = 0u;
const OP_SUBTRACT: u32 = 1u;

const OP_FLAG_HIDDEN: u32 = 1u;
const OP_FLAG_HIGHLIGHT: u32 = 2u;

const HL_NONE: u32 = 0u;
const HL_ADD: u32 = 1u;
const HL_SUB_WALL: u32 = 2u;
const HL_SUB_GHOST: u32 = 3u;

const PRIM_BOX: u32 = 0u;
const PRIM_SHEET: u32 = 1u;
const PRIM_CYLINDER: u32 = 2u;
const PRIM_SPHERE: u32 = 3u;
const PRIM_FRUSTUM: u32 = 4u;

const TARGET_ALL: u32 = 0xFFFFFFFFu;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> ops: array<GpuCsgOp>;
@group(0) @binding(2) var<storage, read> materials: array<GpuMaterialVisual>;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) viewport_coords: vec2<f32>,
}

fn xyz(v: Vec4f) -> vec3<f32> {
    return vec3<f32>(v.x, v.y, v.z);
}

fn op_flags(op: GpuCsgOp) -> u32 {
    return u32(max(op.inv_rot_row0.w, 0.0) + 0.5);
}

fn ray_box(origin: vec3<f32>, direction: vec3<f32>, lower: vec3<f32>, upper: vec3<f32>) -> vec2<f32> {
    let inv_dir = 1.0 / direction;
    let t0 = (lower - origin) * inv_dir;
    let t1 = (upper - origin) * inv_dir;
    let smaller = min(t0, t1);
    let larger = max(t0, t1);
    let near = max(max(max(smaller.x, smaller.y), smaller.z), 0.0);
    let far = min(min(larger.x, larger.y), larger.z);
    return vec2<f32>(near, far);
}

fn sd_box(p: vec3<f32>, half: vec3<f32>) -> f32 {
    let q = abs(p) - half;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn sd_cylinder_z(p: vec3<f32>, radius: f32, half_h: f32) -> f32 {
    let dr = length(p.xy) - radius;
    let dh = abs(p.z) - half_h;
    return length(vec2<f32>(max(dr, 0.0), max(dh, 0.0))) + min(max(dr, dh), 0.0);
}

fn sd_frustum_z(p: vec3<f32>, r1: f32, r2: f32, h: f32) -> f32 {
    let q = vec2<f32>(length(p.xy), p.z);
    let k1 = vec2<f32>(r2, h);
    let k2 = vec2<f32>(r2 - r1, 2.0 * h);
    let cap_r = select(r2, r1, q.y < 0.0);
    let ca = vec2<f32>(q.x - min(q.x, cap_r), abs(q.y) - h);
    let t = clamp(dot(k1 - q, k2) / max(dot(k2, k2), 1.0e-12), 0.0, 1.0);
    let cb = q - k1 + k2 * t;
    let s = select(1.0, -1.0, cb.x < 0.0 && ca.y < 0.0);
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}

fn eval_prim_sdf(op: GpuCsgOp, p_world: vec3<f32>) -> f32 {
    let q = p_world - xyz(op.origin);
    let pl = vec3<f32>(
        dot(xyz(op.inv_rot_row0), q),
        dot(xyz(op.inv_rot_row1), q),
        dot(xyz(op.inv_rot_row2), q),
    );
    switch (op.prim_kind) {
        case PRIM_BOX: {
            return sd_box(pl, vec3<f32>(op.params.x, op.params.y, op.params.z));
        }
        case PRIM_SHEET: {
            return sd_box(pl, vec3<f32>(op.params.x, op.params.y, params.projection.w));
        }
        case PRIM_CYLINDER: {
            return sd_cylinder_z(pl, op.params.x, op.params.y);
        }
        case PRIM_SPHERE: {
            return length(pl) - op.params.x;
        }
        case PRIM_FRUSTUM: {
            return sd_frustum_z(pl, op.params.x, op.params.y, op.params.z);
        }
        default: {
            return 1.0e30;
        }
    }
}

struct DualSdfHit {
    d_opaque: f32,
    mat_opaque: u32,
    hl_opaque: u32,
    d_trans: f32,
    mat_trans: u32,
    hl_trans: u32,
    alpha_trans: f32,
}

fn eval_dual_sdf(p: vec3<f32>, clip_lo: vec3<f32>, clip_hi: vec3<f32>) -> DualSdfHit {
    let op_count = params.counts.x;
    let mat_count = params.counts.y;
    let eps = params.projection.z * 2.0;

    var d_op: f32 = 1.0e30;
    var mat_op: u32 = 0u;
    var hl_op: u32 = 0u;

    var d_tr: f32 = 1.0e30;
    var mat_tr: u32 = 0u;
    var hl_tr: u32 = 0u;
    var alpha_tr: f32 = 0.0;

    for (var idx: u32 = 0u; idx < op_count; idx = idx + 1u) {
        let op = ops[idx];
        let flags = op_flags(op);
        if ((flags & OP_FLAG_HIDDEN) != 0u) {
            continue;
        }
        let dp = eval_prim_sdf(op, p);
        if (op.op_kind == OP_ADD) {
            let safe_mat = min(op.material_id, mat_count - 1u);
            let mat = materials[safe_mat];
            if (mat.visible == 0u) {
                continue;
            }
            let eff_alpha = clamp(mat.color.a * clamp(op.origin.w, 0.0, 1.0), 0.0, 1.0);
            if (eff_alpha <= 0.005) {
                continue;
            }
            let is_hl = select(HL_NONE, HL_ADD, (flags & OP_FLAG_HIGHLIGHT) != 0u);
            if (eff_alpha >= 0.99) {
                if (dp <= d_op + eps) {
                    mat_op = safe_mat;
                    hl_op = is_hl;
                }
                d_op = min(d_op, dp);
            } else {
                if (dp <= d_tr + eps) {
                    mat_tr = safe_mat;
                    hl_tr = is_hl;
                    alpha_tr = eff_alpha;
                }
                d_tr = min(d_tr, dp);
            }
        } else {
            let is_hl = (flags & OP_FLAG_HIGHLIGHT) != 0u;
            let neg_dp = -dp;
            if (op.target_material_id == TARGET_ALL || mat_op == op.target_material_id) {
                if (is_hl && d_op < 1.0e20 && neg_dp >= d_op - eps) {
                    hl_op = HL_SUB_WALL;
                }
                d_op = max(d_op, neg_dp);
            }
            if (op.target_material_id == TARGET_ALL || mat_tr == op.target_material_id) {
                if (is_hl && d_tr < 1.0e20 && neg_dp >= d_tr - eps) {
                    hl_tr = HL_SUB_WALL;
                }
                d_tr = max(d_tr, neg_dp);
            }
            if (is_hl) {
                if (dp <= d_tr + eps) {
                    hl_tr = HL_SUB_GHOST;
                    alpha_tr = 0.28;
                }
                d_tr = min(d_tr, dp);
            }
        }
    }

    let clip_center = 0.5 * (clip_lo + clip_hi);
    let clip_half = 0.5 * (clip_hi - clip_lo);
    let d_clip = sd_box(p - clip_center, clip_half);
    if (d_op < 1.0e20) {
        d_op = max(d_op, d_clip);
    }
    if (d_tr < 1.0e20) {
        d_tr = max(d_tr, d_clip);
    }

    return DualSdfHit(d_op, mat_op, hl_op, d_tr, mat_tr, hl_tr, alpha_tr);
}

fn estimate_normal_opaque(p: vec3<f32>, clip_lo: vec3<f32>, clip_hi: vec3<f32>, h: f32) -> vec3<f32> {
    let k0 = vec3<f32>( 1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0,  1.0);
    let k2 = vec3<f32>(-1.0,  1.0, -1.0);
    let k3 = vec3<f32>( 1.0,  1.0,  1.0);
    let n = k0 * eval_dual_sdf(p + k0 * h, clip_lo, clip_hi).d_opaque
          + k1 * eval_dual_sdf(p + k1 * h, clip_lo, clip_hi).d_opaque
          + k2 * eval_dual_sdf(p + k2 * h, clip_lo, clip_hi).d_opaque
          + k3 * eval_dual_sdf(p + k3 * h, clip_lo, clip_hi).d_opaque;
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len >= 1.0e-12);
}

fn estimate_normal_trans(p: vec3<f32>, clip_lo: vec3<f32>, clip_hi: vec3<f32>, h: f32) -> vec3<f32> {
    let k0 = vec3<f32>( 1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0,  1.0);
    let k2 = vec3<f32>(-1.0,  1.0, -1.0);
    let k3 = vec3<f32>( 1.0,  1.0,  1.0);
    let n = k0 * eval_dual_sdf(p + k0 * h, clip_lo, clip_hi).d_trans
          + k1 * eval_dual_sdf(p + k1 * h, clip_lo, clip_hi).d_trans
          + k2 * eval_dual_sdf(p + k2 * h, clip_lo, clip_hi).d_trans
          + k3 * eval_dual_sdf(p + k3 * h, clip_lo, clip_hi).d_trans;
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len >= 1.0e-12);
}

fn shade_surface(
    mat: GpuMaterialVisual,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    hl_mode: u32,
) -> vec3<f32> {
    let rim = pow(1.0 - max(dot(normal, view_dir), 0.0), 2.0);
    if (hl_mode == HL_SUB_GHOST) {
        return mix(vec3<f32>(1.0, 0.26, 0.22), vec3<f32>(1.0, 0.72, 0.52), rim);
    }

    let light_dir = normalize(
        -xyz(params.camera_forward) * 0.65
        + xyz(params.camera_right) * 0.45
        + xyz(params.camera_up) * 0.60
    );
    let fill_dir = normalize(
        -xyz(params.camera_forward) * 0.40
        - xyz(params.camera_right) * 0.55
        + xyz(params.camera_up) * 0.25
    );
    let ndotl = max(dot(normal, light_dir), 0.0);
    let ndotf = max(dot(normal, fill_dir), 0.0);
    let half_v = normalize(light_dir + view_dir);
    let shininess = mix(24.0, 72.0, mat.metallic);
    let spec = pow(max(dot(normal, half_v), 0.0), shininess) * mix(0.25, 0.85, mat.metallic);

    let base_rgb = vec3<f32>(mat.color.r, mat.color.g, mat.color.b);
    var lit_rgb = base_rgb * (params.lighting.y + params.lighting.z * (ndotl * 0.82 + ndotf * 0.28))
        + vec3<f32>(1.0) * (params.lighting.w * spec);

    if (hl_mode == HL_ADD) {
        let hl_color = vec3<f32>(0.25, 0.85, 1.0);
        lit_rgb = mix(lit_rgb, hl_color, 0.28 + 0.55 * rim);
    } else if (hl_mode == HL_SUB_WALL) {
        let sub_color = vec3<f32>(1.0, 0.32, 0.20);
        lit_rgb = mix(lit_rgb, sub_color, 0.45 + 0.40 * rim);
    }
    return clamp(lit_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
}

@vertex
fn csg_vertex(@builtin(vertex_index) index: u32) -> VertexOut {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var output: VertexOut;
    output.position = vec4<f32>(corners[index], 0.0, 1.0);
    output.viewport_coords = corners[index];
    return output;
}

fn csg_shade(input: VertexOut) -> vec4<f32> {
    let bg = vec4<f32>(params.background.r, params.background.g, params.background.b, params.background.a);
    let transparent_bg = params.counts.w != 0u;
    let miss_color = select(bg, vec4<f32>(0.0, 0.0, 0.0, 0.0), transparent_bg);

    if (params.counts.x == 0u || params.counts.y == 0u) {
        return miss_color;
    }

    let vc = input.viewport_coords;
    let tan_half_fov = params.projection.x;
    let aspect = params.projection.y;
    let origin = xyz(params.camera_position);
    let direction = normalize(
        xyz(params.camera_forward)
        + xyz(params.camera_right) * (vc.x * aspect * tan_half_fov)
        + xyz(params.camera_up) * (vc.y * tan_half_fov)
    );
    let view_dir = -direction;

    let bmin = xyz(params.bounds_min);
    let bmax = xyz(params.bounds_max);
    let bsize = bmax - bmin;
    let clip_lo = bmin + clamp(xyz(params.clip_min), vec3<f32>(0.0), vec3<f32>(1.0)) * bsize;
    let clip_hi = bmin + clamp(xyz(params.clip_max), vec3<f32>(0.0), vec3<f32>(1.0)) * bsize;

    let hit_box = ray_box(origin, direction, clip_lo, clip_hi);
    if (hit_box.x >= hit_box.y) {
        return miss_color;
    }

    let hit_eps = params.projection.z;
    let max_steps = params.counts.z;

    // Pass 1: Trace opaque SDF to find nearest opaque conductor / solid hit.
    var t_opaque: f32 = hit_box.y;
    var hit_opaque: bool = false;
    var opaque_mat: u32 = 0u;
    var opaque_hl: u32 = 0u;
    var has_trans: bool = false;

    var t: f32 = hit_box.x;
    for (var step: u32 = 0u; step < max_steps; step = step + 1u) {
        let p = origin + direction * t;
        let res = eval_dual_sdf(p, clip_lo, clip_hi);
        if (res.d_trans < 1.0e20) {
            has_trans = true;
        }
        if (res.d_opaque >= 1.0e20) {
            break;
        }
        if (res.d_opaque < hit_eps) {
            t_opaque = t;
            opaque_mat = res.mat_opaque;
            opaque_hl = res.hl_opaque;
            hit_opaque = true;
            g_view_z = t * dot(direction, xyz(params.camera_forward));
            break;
        }
        t = t + max(res.d_opaque, hit_eps * 0.5);
        if (t > hit_box.y) {
            break;
        }
    }

    // Pass 2: Trace translucent shells (`abs(d_trans)`) from `hit_box.x` up to `t_opaque`.
    var accum_rgb = vec3<f32>(0.0);
    var accum_a: f32 = 0.0;

    if (has_trans) {
        t = hit_box.x;
        var layers: u32 = 0u;
        let max_trans_steps = max_steps;
        for (var step: u32 = 0u; step < max_trans_steps; step = step + 1u) {
            if (t >= t_opaque - hit_eps || accum_a >= 0.98 || layers >= 6u) {
                break;
            }
            let p = origin + direction * t;
            let res = eval_dual_sdf(p, clip_lo, clip_hi);
            let ad = abs(res.d_trans);
            if (ad < hit_eps) {
                let raw_n = estimate_normal_trans(p, clip_lo, clip_hi, hit_eps * 2.0);
                let front_facing = dot(raw_n, view_dir) >= 0.0;
                let n = select(-raw_n, raw_n, front_facing);
                let safe_mat = min(res.mat_trans, params.counts.y - 1u);
                let mat = materials[safe_mat];
                let shaded = shade_surface(mat, n, view_dir, res.hl_trans);
                // Slightly softer alpha on back-facing exit shells so translucent substrates look crisp.
                let shell_a = res.alpha_trans * select(0.45, 1.0, front_facing);
                accum_rgb = accum_rgb + (1.0 - accum_a) * shaded * shell_a;
                accum_a = accum_a + (1.0 - accum_a) * shell_a;
                layers = layers + 1u;
                t = t + hit_eps * 8.0;
            } else {
                t = t + max(ad, hit_eps * 0.6);
            }
        }
    }

    // Composite opaque surface behind accumulated translucent shells.
    if (hit_opaque) {
        let hit_pos = origin + direction * t_opaque;
        let normal = estimate_normal_opaque(hit_pos, clip_lo, clip_hi, hit_eps * 2.0);
        let safe_mat = min(opaque_mat, params.counts.y - 1u);
        let mat = materials[safe_mat];
        let opaque_rgb = shade_surface(mat, normal, view_dir, opaque_hl);
        accum_rgb = accum_rgb + (1.0 - accum_a) * opaque_rgb;
        accum_a = 1.0;
    }

    if (accum_a <= 1.0e-4) {
        return miss_color;
    }

    let layer_alpha = clamp(params.lighting.x, 0.0, 1.0);
    let out_rgb = clamp(accum_rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * layer_alpha;
    let out_a = clamp(accum_a * layer_alpha, 0.0, 1.0);
    if (transparent_bg) {
        return vec4<f32>(out_rgb, out_a);
    }
    return vec4<f32>(out_rgb + bg.rgb * (1.0 - out_a), 1.0);
}

// ---- Depth output -------------------------------------------------------------------------------
// `csg_fragment_depth` writes the view depth of the surface it shaded so gizmos and other geometry can
// be depth-tested against the raymarched image. The mapping is the standard WebGPU perspective
// depth for `params.depth = (near, far)`, matching `PhysicalView::depth` on the CPU.

var<private> g_view_z: f32 = -1.0;

fn view_z_to_depth(vz: f32) -> f32 {
    let near = params.depth.x;
    let far = params.depth.y;
    if (vz <= 0.0 || far <= near) {
        return 1.0;
    }
    return clamp(far * (vz - near) / (vz * (far - near)), 0.0, 1.0);
}

struct DepthOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn csg_fragment(input: VertexOut) -> @location(0) vec4<f32> {
    return csg_shade(input);
}

@fragment
fn csg_fragment_depth(input: VertexOut) -> DepthOut {
    g_view_z = -1.0;
    var out: DepthOut;
    out.color = csg_shade(input);
    out.depth = view_z_to_depth(g_view_z);
    return out;
}
