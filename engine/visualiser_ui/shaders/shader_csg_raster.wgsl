// Hybrid CSG rasterizer for `ec_fdtd_3d::ContinuousScene`.
//
// Additive primitives (`Box`, `Sheet`, `Cylinder`, `Sphere`, `Frustum`) are tessellated once on
// the CPU; boolean subtractions (`OP_SUBTRACT`) are evaluated analytically per fragment against
// only the cuts whose AABB overlaps that primitive. Subtract primitives are also tessellated with
// inverted winding so carved holes have watertight inner walls and highlightable cut surfaces.
// Uses 3 read-only storage buffers (ops, materials, cut_lists; @pitfall(PIT-001)).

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
    // (tan_half_fov, aspect_ratio, near, far)
    projection: Vec4f,
    clip_lo: Vec4f,
    clip_hi: Vec4f,
    // (op_count, material_count, sheet_half_thickness_bits_unused, 0)
    counts: vec4<u32>,
    // (opacity, ambient, diffuse, specular)
    lighting: Vec4f,
    // (sheet_half_thickness, eps, 0, 0)
    geom: Vec4f,
    // Visual-only axis expansion (sx, sy, sz, 1.0)
    axis_scale: Vec4f,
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
    // Optional per-op RGB colour override (w > 0.5 overrides material RGB)
    color_override: Vec4f,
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

// Mesh role bits packed in `role`:
const ROLE_ADD: u32 = 0u;
const ROLE_SUB_WALL: u32 = 1u;
const ROLE_SUB_GHOST: u32 = 2u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> ops: array<GpuCsgOp>;
@group(0) @binding(2) var<storage, read> materials: array<GpuMaterialVisual>;
@group(0) @binding(3) var<storage, read> cut_lists: array<u32>;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) op_index: u32,
    @location(3) list_offset: u32,
    @location(4) list_count: u32,
    @location(5) role: u32,
    @location(6) priority: f32,
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) op_index: u32,
    @location(3) @interpolate(flat) list_offset: u32,
    @location(4) @interpolate(flat) list_count: u32,
    @location(5) @interpolate(flat) role: u32,
}

fn xyz(v: Vec4f) -> vec3<f32> {
    return vec3<f32>(v.x, v.y, v.z);
}

fn op_flags(op: GpuCsgOp) -> u32 {
    return u32(max(op.inv_rot_row0.w, 0.0) + 0.5);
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
            return sd_box(pl, vec3<f32>(op.params.x, op.params.y, params.geom.x));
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

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let s = xyz(params.axis_scale);
    let rel = v.position * s - xyz(params.camera_position);
    let vx = dot(rel, xyz(params.camera_right));
    let vy = dot(rel, xyz(params.camera_up));
    let vz = dot(rel, xyz(params.camera_forward));

    let tan_half_fov = params.projection.x;
    let aspect = params.projection.y;
    let near = params.projection.z;
    let far = params.projection.w;

    let clip_x = vx / (aspect * tan_half_fov);
    let clip_y = vy / tan_half_fov;
    var clip_z = far * (vz - near) / max(far - near, 1.0e-12);
    // Tiny view-space depth priority (<= 0.08% of camera distance) driven by the semantic role
    // hierarchy Dielectric < Pour < Other < Trace < Pad < Via (or an explicit per-shape override)
    // so coplanar faces win cleanly without pulling geometry behind a copper layer through.
    // @design(pcb_visualisation#the-view-space-depth-bias-formula)
    if (v.role == ROLE_ADD && v.priority > 0.0 && vz > near) {
        let vz_depth = max(vz * (1.0 - 8.0e-4 * v.priority), near);
        clip_z = (far / max(far - near, 1.0e-12)) * (vz - near * (vz / vz_depth));
    }

    var o: VsOut;
    o.clip = vec4<f32>(clip_x, clip_y, clip_z, vz);
    o.world = v.position;
    o.normal = v.normal;
    o.op_index = v.op_index;
    o.list_offset = v.list_offset;
    o.list_count = v.list_count;
    o.role = v.role;
    return o;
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

fn outside_clip(p: vec3<f32>) -> bool {
    let lo = xyz(params.clip_lo);
    let hi = xyz(params.clip_hi);
    return any(p < lo) || any(p > hi);
}

fn is_cut_by_list(p: vec3<f32>, list_offset: u32, list_count: u32, eps: f32) -> bool {
    for (var i: u32 = 0u; i < list_count; i = i + 1u) {
        let cut_idx = cut_lists[list_offset + i];
        let cut_op = ops[cut_idx];
        if ((op_flags(cut_op) & OP_FLAG_HIDDEN) != 0u) {
            continue;
        }
        if (eval_prim_sdf(cut_op, p) <= eps) {
            return true;
        }
    }
    return false;
}

@fragment
fn fs_opaque(o: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if (o.role == ROLE_SUB_GHOST || outside_clip(o.world)) {
        discard;
    }
    let op = ops[o.op_index];
    let flags = op_flags(op);
    if ((flags & OP_FLAG_HIDDEN) != 0u) {
        discard;
    }
    let mat_count = max(params.counts.y, 1u);
    let eps = params.geom.y;
    let view_dir = normalize(xyz(params.camera_position) - o.world * xyz(params.axis_scale));

    if (o.role == ROLE_ADD) {
        let safe_mat = min(op.material_id, mat_count - 1u);
        var mat = materials[safe_mat];
        if (mat.visible == 0u) {
            discard;
        }
        if (op.color_override.w > 0.5) {
            mat.color.r = op.color_override.x;
            mat.color.g = op.color_override.y;
            mat.color.b = op.color_override.z;
        }
        let eff_alpha = clamp(mat.color.a * clamp(op.origin.w, 0.0, 1.0), 0.0, 1.0);
        if (eff_alpha < 0.99) {
            discard;
        }
        if (is_cut_by_list(o.world, o.list_offset, o.list_count, eps)) {
            discard;
        }
        var n = normalize(o.normal);
        if (!front) {
            n = -n;
        }
        let hl = select(HL_NONE, HL_ADD, (flags & OP_FLAG_HIGHLIGHT) != 0u);
        let rgb = shade_surface(mat, n, view_dir, hl);
        let layer_alpha = clamp(params.lighting.x, 0.0, 1.0);
        return vec4<f32>(rgb * layer_alpha, layer_alpha);
    }

    // ROLE_SUB_WALL: inward-facing wall of a subtract primitive. Keep only where it carves an
    // active, visible, opaque earlier OP_ADD solid (and is not itself carved by a later subtract).
    if (!front) {
        discard;
    }
    var hit_mat_id: u32 = 0u;
    var found_solid: bool = false;
    for (var i: u32 = 0u; i < o.list_count; i = i + 1u) {
        let idx = cut_lists[o.list_offset + i];
        let cand = ops[idx];
        if ((op_flags(cand) & OP_FLAG_HIDDEN) != 0u) {
            continue;
        }
        if (cand.op_kind == OP_SUBTRACT) {
            // Later subtract overrides this wall.
            if (eval_prim_sdf(cand, o.world) <= eps) {
                discard;
            }
        } else {
            let safe_m = min(cand.material_id, mat_count - 1u);
            let m = materials[safe_m];
            if (m.visible == 0u) {
                continue;
            }
            let a = clamp(m.color.a * clamp(cand.origin.w, 0.0, 1.0), 0.0, 1.0);
            if (a < 0.99) {
                continue;
            }
            // Strictly interior (`< -eps`) keeps hole side walls & blind-pocket floors while
            // discarding coplanar caps on through-holes (e.g. antipads / pour clearances).
            if (eval_prim_sdf(cand, o.world) < -eps) {
                hit_mat_id = safe_m;
                found_solid = true;
            }
        }
    }
    if (!found_solid) {
        discard;
    }
    let mat = materials[hit_mat_id];
    let n = normalize(o.normal);
    let hl = select(HL_NONE, HL_SUB_WALL, (flags & OP_FLAG_HIGHLIGHT) != 0u);
    let rgb = shade_surface(mat, n, view_dir, hl);
    let layer_alpha = clamp(params.lighting.x, 0.0, 1.0);
    return vec4<f32>(rgb * layer_alpha, layer_alpha);
}

@fragment
fn fs_translucent(o: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if (o.role == ROLE_SUB_WALL || outside_clip(o.world)) {
        discard;
    }
    let op = ops[o.op_index];
    let flags = op_flags(op);
    if ((flags & OP_FLAG_HIDDEN) != 0u) {
        discard;
    }
    let mat_count = max(params.counts.y, 1u);
    let eps = params.geom.y;
    let view_dir = normalize(xyz(params.camera_position) - o.world * xyz(params.axis_scale));

    if (o.role == ROLE_SUB_GHOST) {
        if ((flags & OP_FLAG_HIGHLIGHT) == 0u) {
            discard;
        }
        var n = normalize(o.normal);
        if (!front) {
            n = -n;
        }
        let mat = materials[0u];
        let rgb = shade_surface(mat, n, view_dir, HL_SUB_GHOST);
        let alpha = 0.28 * select(0.45, 1.0, front) * clamp(params.lighting.x, 0.0, 1.0);
        return vec4<f32>(rgb * alpha, alpha);
    }

    // Translucent OP_ADD solid
    let safe_mat = min(op.material_id, mat_count - 1u);
    var mat = materials[safe_mat];
    if (mat.visible == 0u) {
        discard;
    }
    if (op.color_override.w > 0.5) {
        mat.color.r = op.color_override.x;
        mat.color.g = op.color_override.y;
        mat.color.b = op.color_override.z;
    }
    let eff_alpha = clamp(mat.color.a * clamp(op.origin.w, 0.0, 1.0), 0.0, 1.0);
    if (eff_alpha <= 0.005 || eff_alpha >= 0.99) {
        discard;
    }
    if (is_cut_by_list(o.world, o.list_offset, o.list_count, eps)) {
        discard;
    }
    var n = normalize(o.normal);
    if (!front) {
        n = -n;
    }
    let hl = select(HL_NONE, HL_ADD, (flags & OP_FLAG_HIGHLIGHT) != 0u);
    let rgb = shade_surface(mat, n, view_dir, hl);
    let shell_a = eff_alpha * select(0.45, 1.0, front) * clamp(params.lighting.x, 0.0, 1.0);
    return vec4<f32>(rgb * shell_a, shell_a);
}
