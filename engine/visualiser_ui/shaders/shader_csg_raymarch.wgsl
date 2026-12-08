// Analytical CSG sphere-tracing raymarcher for `ec_fdtd_geom::GeometryScene`.
// Uses 2 storage buffers (ops + materials), well within WebGPU's 8-buffer limit (@pitfall(PIT-001)).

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
}

struct GpuCsgOp {
    op_kind: u32,
    prim_kind: u32,
    material_id: u32,
    target_material_id: u32,
    origin: Vec4f,
    params: Vec4f,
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

struct SdfHit {
    dist: f32,
    mat_id: u32,
}

fn eval_scene_sdf(p: vec3<f32>, clip_lo: vec3<f32>, clip_hi: vec3<f32>) -> SdfHit {
    let op_count = params.counts.x;
    let eps = params.projection.z * 2.0;
    var d: f32 = 1.0e30;
    var mat_id: u32 = 0u;

    for (var idx: u32 = 0u; idx < op_count; idx = idx + 1u) {
        let op = ops[idx];
        let dp = eval_prim_sdf(op, p);
        if (op.op_kind == OP_ADD) {
            if (dp <= d + eps) {
                mat_id = op.material_id;
            }
            d = min(d, dp);
        } else {
            let matches_target = (op.target_material_id == TARGET_ALL) || (mat_id == op.target_material_id);
            if (matches_target) {
                d = max(d, -dp);
            }
        }
    }

    let clip_center = 0.5 * (clip_lo + clip_hi);
    let clip_half = 0.5 * (clip_hi - clip_lo);
    let d_clip = sd_box(p - clip_center, clip_half);
    d = max(d, d_clip);

    return SdfHit(d, mat_id);
}

fn eval_painter_material(p: vec3<f32>) -> u32 {
    let op_count = params.counts.x;
    let eps = params.projection.z * 2.0;
    var mat_id: u32 = 0u;
    for (var idx: u32 = 0u; idx < op_count; idx = idx + 1u) {
        let op = ops[idx];
        let dp = eval_prim_sdf(op, p);
        if (dp <= eps) {
            if (op.op_kind == OP_ADD) {
                mat_id = op.material_id;
            } else {
                let matches_target = (op.target_material_id == TARGET_ALL) || (mat_id == op.target_material_id);
                if (matches_target) {
                    mat_id = 0u;
                }
            }
        }
    }
    return mat_id;
}

fn estimate_normal(p: vec3<f32>, clip_lo: vec3<f32>, clip_hi: vec3<f32>, h: f32) -> vec3<f32> {
    let k0 = vec3<f32>( 1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0,  1.0);
    let k2 = vec3<f32>(-1.0,  1.0, -1.0);
    let k3 = vec3<f32>( 1.0,  1.0,  1.0);
    let n = k0 * eval_scene_sdf(p + k0 * h, clip_lo, clip_hi).dist
          + k1 * eval_scene_sdf(p + k1 * h, clip_lo, clip_hi).dist
          + k2 * eval_scene_sdf(p + k2 * h, clip_lo, clip_hi).dist
          + k3 * eval_scene_sdf(p + k3 * h, clip_lo, clip_hi).dist;
    let len = length(n);
    if (len < 1.0e-12) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return n / len;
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

@fragment
fn csg_fragment(input: VertexOut) -> @location(0) vec4<f32> {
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
    var t: f32 = hit_box.x;
    var hit_mat: u32 = 0u;
    var did_hit: bool = false;

    for (var step: u32 = 0u; step < max_steps; step = step + 1u) {
        let p = origin + direction * t;
        let res = eval_scene_sdf(p, clip_lo, clip_hi);
        if (res.dist < hit_eps) {
            hit_mat = res.mat_id;
            did_hit = true;
            break;
        }
        t = t + max(res.dist, hit_eps * 0.5);
        if (t > hit_box.y) {
            break;
        }
    }

    if (!did_hit) {
        return miss_color;
    }

    let hit_pos = origin + direction * t;
    // If clipped on a cross-section face, resolve exact interior painter's material.
    let clip_center = 0.5 * (clip_lo + clip_hi);
    let clip_half = 0.5 * (clip_hi - clip_lo);
    let d_clip = abs(sd_box(hit_pos - clip_center, clip_half));
    if (d_clip < hit_eps * 4.0) {
        let interior_mat = eval_painter_material(hit_pos);
        if (interior_mat != 0u) {
            hit_mat = interior_mat;
        }
    }

    let safe_mat = min(hit_mat, params.counts.y - 1u);
    let mat = materials[safe_mat];
    if (mat.visible == 0u) {
        return miss_color;
    }

    let normal = estimate_normal(hit_pos, clip_lo, clip_hi, hit_eps * 2.0);
    let view_dir = -direction;
    // Key light aligned slightly off the camera for crisp 3D depth perception from any orbit angle.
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
    let lit_rgb = base_rgb * (params.lighting.y + params.lighting.z * (ndotl * 0.82 + ndotf * 0.28))
        + vec3<f32>(1.0) * (params.lighting.w * spec);

    let alpha = clamp(params.lighting.x, 0.0, 1.0);
    if (transparent_bg) {
        return vec4<f32>(clamp(lit_rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * alpha, alpha);
    }
    let final_rgb = mix(bg.rgb, clamp(lit_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
    return vec4<f32>(final_rgb, 1.0);
}
