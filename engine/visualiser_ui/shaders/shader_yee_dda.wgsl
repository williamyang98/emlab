// Non-uniform rectilinear Yee-grid 3D DDA raystepper for a meshed `ec_fdtd_3d::DiscreteScene`.
// Uses 3 storage buffers (grid_lines + cell_data + materials), well within WebGPU's 8-buffer limit (@pitfall(PIT-001)).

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
    // (tan_half_fov, aspect_ratio, gridline_width, show_gridlines)
    projection: Vec4f,
    bounds_min: Vec4f,
    bounds_max: Vec4f,
    clip_min: Vec4f,
    clip_max: Vec4f,
    background: RGBA,
    // (nx, ny, nz, max_steps)
    grid_size: vec4<u32>,
    // (x_offset, y_offset, z_offset, transparent_background)
    line_offsets: vec4<u32>,
    // (opacity, material_count_f32, ambient, diffuse)
    render_opts: Vec4f,
    pec_color: RGBA,
    // (near, far, 0, 0) for `dda_fragment_depth`
    depth: Vec4f,
    // (use_cell_colors, use_pec_sheet_colors, 0, 0): when `x != 0`, volume cells take their
    // colour from `cell_colors[0..N]`; when `y != 0`, zero-thickness PEC sheet faces take their
    // colour from `cell_colors[N..2*N]` (indexed by the cell carrying the `PEC_FACE_NEG_*` flag).
    cell_colors_mode: vec4<u32>,
    // Visual-only axis expansion (sx, sy, sz, 1.0)
    axis_scale: Vec4f,
}

struct GpuMaterialVisual {
    color: RGBA,
    metallic: f32,
    visible: u32,
    _pad_0: u32,
    _pad_1: u32,
}

const PEC_FACE_NEG_X: u32 = 1u << 16u;
const PEC_FACE_NEG_Y: u32 = 1u << 17u;
const PEC_FACE_NEG_Z: u32 = 1u << 18u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> grid_lines: array<f32>;
@group(0) @binding(2) var<storage, read> cell_data: array<u32>;
@group(0) @binding(3) var<storage, read> materials: array<GpuMaterialVisual>;
@group(0) @binding(4) var<storage, read> cell_colors: array<u32>;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) viewport_coords: vec2<f32>,
}

fn xyz(v: Vec4f) -> vec3<f32> {
    return vec3<f32>(v.x, v.y, v.z);
}

fn ray_box_slabs(origin: vec3<f32>, direction: vec3<f32>, lower: vec3<f32>, upper: vec3<f32>) -> vec4<f32> {
    // Returns (t_near, t_far, entry_axis_as_f32, 0.0)
    let safe_dir = vec3<f32>(
        select(direction.x, 1.0e-12, abs(direction.x) < 1.0e-12),
        select(direction.y, 1.0e-12, abs(direction.y) < 1.0e-12),
        select(direction.z, 1.0e-12, abs(direction.z) < 1.0e-12),
    );
    let inv_dir = 1.0 / safe_dir;
    let t0 = (lower - origin) * inv_dir;
    let t1 = (upper - origin) * inv_dir;
    let smaller = min(t0, t1);
    let larger = max(t0, t1);

    var entry_axis: f32 = 0.0;
    var near = smaller.x;
    if (smaller.y > near) {
        near = smaller.y;
        entry_axis = 1.0;
    }
    if (smaller.z > near) {
        near = smaller.z;
        entry_axis = 2.0;
    }
    near = max(near, 0.0);
    let far = min(min(larger.x, larger.y), larger.z);
    return vec4<f32>(near, far, entry_axis, 0.0);
}

fn find_cell(offset: u32, count: u32, coord: f32) -> i32 {
    var lo: u32 = 0u;
    var hi: u32 = count - 1u;
    for (var iter: u32 = 0u; iter < 20u; iter = iter + 1u) {
        if (lo >= hi) {
            break;
        }
        let mid = (lo + hi + 1u) >> 1u;
        if (grid_lines[offset + mid] <= coord) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    return i32(lo);
}

fn next_plane_t(offset: u32, cell: i32, step_a: i32, orig_a: f32, dir_a: f32) -> f32 {
    if (abs(dir_a) < 1.0e-12) {
        return 1.0e30;
    }
    let line_idx = u32(cell + select(0, 1, step_a > 0));
    return (grid_lines[offset + line_idx] - orig_a) / dir_a;
}

fn shade_face(
    base_rgb: vec3<f32>,
    metallic: f32,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    grid_edge_factor: f32,
) -> vec3<f32> {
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
    let shininess = mix(20.0, 64.0, metallic);
    let spec = pow(max(dot(normal, half_v), 0.0), shininess) * mix(0.20, 0.80, metallic);

    let lit = base_rgb * (params.render_opts.z + params.render_opts.w * (ndotl * 0.82 + ndotf * 0.28))
        + vec3<f32>(0.42 * spec);
    // Darken crisp Yee grid cell borders when gridline overlay is enabled.
    return mix(lit, lit * 0.35, grid_edge_factor);
}

fn compute_gridline_factor(
    hit_pos: vec3<f32>,
    cell: vec3<i32>,
    axis: i32,
) -> f32 {
    if (params.projection.w < 0.5) {
        return 0.0;
    }
    let x_off = params.line_offsets.x;
    let y_off = params.line_offsets.y;
    let z_off = params.line_offsets.z;
    let cmin = vec3<f32>(
        grid_lines[x_off + u32(cell.x)],
        grid_lines[y_off + u32(cell.y)],
        grid_lines[z_off + u32(cell.z)],
    );
    let cmax = vec3<f32>(
        grid_lines[x_off + u32(cell.x + 1)],
        grid_lines[y_off + u32(cell.y + 1)],
        grid_lines[z_off + u32(cell.z + 1)],
    );
    let uvw = clamp((hit_pos - cmin) / max(cmax - cmin, vec3<f32>(1.0e-12)), vec3<f32>(0.0), vec3<f32>(1.0));
    let edge_d = min(uvw, vec3<f32>(1.0) - uvw);
    var d_face: f32 = 1.0;
    if (axis == 0) {
        d_face = min(edge_d.y, edge_d.z);
    } else if (axis == 1) {
        d_face = min(edge_d.x, edge_d.z);
    } else {
        d_face = min(edge_d.x, edge_d.y);
    }
    let w = clamp(params.projection.z, 0.005, 0.25);
    return 1.0 - smoothstep(w * 0.5, w, d_face);
}

@vertex
fn dda_vertex(@builtin(vertex_index) index: u32) -> VertexOut {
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

// Records the view depth where accumulated opacity first reaches one half.
fn mark_depth(accum_a: f32, t: f32, direction: vec3<f32>) {
    if (g_view_z < 0.0 && accum_a >= 0.5) {
        g_view_z = t * dot(direction * xyz(params.axis_scale), xyz(params.camera_forward));
    }
}

fn dda_shade(input: VertexOut) -> vec4<f32> {
    let bg = vec4<f32>(params.background.r, params.background.g, params.background.b, params.background.a);
    let transparent_bg = params.line_offsets.w != 0u;
    let miss_color = select(bg, vec4<f32>(0.0, 0.0, 0.0, 0.0), transparent_bg);

    let nx = params.grid_size.x;
    let ny = params.grid_size.y;
    let nz = params.grid_size.z;
    let mat_count = u32(params.render_opts.y);
    if (nx == 0u || ny == 0u || nz == 0u || mat_count == 0u) {
        return miss_color;
    }

    let vc = input.viewport_coords;
    let tan_half_fov = params.projection.x;
    let aspect = params.projection.y;
    let s = xyz(params.axis_scale);
    let origin = xyz(params.camera_position) / s;
    let dir_scaled = xyz(params.camera_forward)
        + xyz(params.camera_right) * (vc.x * aspect * tan_half_fov)
        + xyz(params.camera_up) * (vc.y * tan_half_fov);
    let direction = normalize(dir_scaled / s);
    let view_dir = -normalize(dir_scaled);

    let bmin = xyz(params.bounds_min);
    let bmax = xyz(params.bounds_max);
    let bsize = bmax - bmin;
    let clip_lo = bmin + clamp(xyz(params.clip_min), vec3<f32>(0.0), vec3<f32>(1.0)) * bsize;
    let clip_hi = bmin + clamp(xyz(params.clip_max), vec3<f32>(0.0), vec3<f32>(1.0)) * bsize;

    let slab = ray_box_slabs(origin, direction, clip_lo, clip_hi);
    let t_near = slab.x;
    let t_far = slab.y;
    if (t_near >= t_far) {
        return miss_color;
    }

    let x_off = params.line_offsets.x;
    let y_off = params.line_offsets.y;
    let z_off = params.line_offsets.z;

    let eps_t = (t_far - t_near) * 1.0e-5;
    let p_entry = origin + direction * (t_near + eps_t);
    var cell = vec3<i32>(
        find_cell(x_off, nx, p_entry.x),
        find_cell(y_off, ny, p_entry.y),
        find_cell(z_off, nz, p_entry.z),
    );
    let step = vec3<i32>(
        select(-1, 1, direction.x >= 0.0),
        select(-1, 1, direction.y >= 0.0),
        select(-1, 1, direction.z >= 0.0),
    );
    var t_max = vec3<f32>(
        next_plane_t(x_off, cell.x, step.x, origin.x, direction.x),
        next_plane_t(y_off, cell.y, step.y, origin.y, direction.y),
        next_plane_t(z_off, cell.z, step.z, origin.z, direction.z),
    );

    var last_axis: i32 = i32(slab.z);
    var normal = vec3<f32>(0.0, 0.0, 0.0);
    if (last_axis == 0) {
        normal.x = -f32(step.x);
    } else if (last_axis == 1) {
        normal.y = -f32(step.y);
    } else {
        normal.z = -f32(step.z);
    }

    var t_cur: f32 = t_near;
    var prev_mat: u32 = 0u;
    var prev_cell_val: u32 = 0u;
    var prev_idx: u32 = 0u;
    var accum_rgb = vec3<f32>(0.0);
    var accum_a: f32 = 0.0;

    let max_steps = params.grid_size.w;
    let stride_z = nx * ny;
    let total_cells = stride_z * nz;

    for (var s: u32 = 0u; s < max_steps; s = s + 1u) {
        let cur_idx = u32(cell.z) * stride_z + u32(cell.y) * nx + u32(cell.x);
        let cell_val = cell_data[cur_idx];

        // 1. Check zero-thickness 2D PEC sheet on the Yee face just crossed.
        if (s > 0u) {
            var hit_pec_face: bool = false;
            var flag_idx: u32 = cur_idx;
            if (last_axis == 0) {
                let take_cur = step.x > 0;
                let flag_val = select(prev_cell_val, cell_val, take_cur);
                flag_idx = select(prev_idx, cur_idx, take_cur);
                hit_pec_face = (flag_val & PEC_FACE_NEG_X) != 0u;
            } else if (last_axis == 1) {
                let take_cur = step.y > 0;
                let flag_val = select(prev_cell_val, cell_val, take_cur);
                flag_idx = select(prev_idx, cur_idx, take_cur);
                hit_pec_face = (flag_val & PEC_FACE_NEG_Y) != 0u;
            } else {
                let take_cur = step.z > 0;
                let flag_val = select(prev_cell_val, cell_val, take_cur);
                flag_idx = select(prev_idx, cur_idx, take_cur);
                hit_pec_face = (flag_val & PEC_FACE_NEG_Z) != 0u;
            }
            if (hit_pec_face && params.pec_color.a > 0.01) {
                var pec_rgb = vec3<f32>(params.pec_color.r, params.pec_color.g, params.pec_color.b);
                var a = clamp(params.pec_color.a, 0.0, 1.0);
                if (params.cell_colors_mode.y != 0u) {
                    let raw = cell_colors[total_cells + flag_idx];
                    if (raw != 0u) {
                        let sc = unpack4x8unorm(raw);
                        pec_rgb = sc.rgb;
                        a = clamp(sc.a * params.pec_color.a, 0.0, 1.0);
                    }
                }
                if (a > 0.004) {
                    let hit_pos = origin + direction * t_cur;
                    let gf = compute_gridline_factor(hit_pos, cell, last_axis);
                    let shaded = shade_face(pec_rgb, 1.0, normal, view_dir, gf);
                    accum_rgb = accum_rgb + (1.0 - accum_a) * shaded * a;
                    accum_a = accum_a + (1.0 - accum_a) * a;
                    mark_depth(accum_a, t_cur, direction);
                    if (accum_a >= 0.99) {
                        break;
                    }
                }
            }
        }

        // 2. Check volumetric cell material boundary crossing.
        let mat_id = cell_val & 0xFFFFu;
        let use_cell_colors = params.cell_colors_mode.x != 0u;
        var key = mat_id;
        if (use_cell_colors) {
            key = cell_colors[cur_idx];
        }
        if (mat_id != 0u && key != prev_mat) {
            let safe_mat = min(mat_id, mat_count - 1u);
            let mat = materials[safe_mat];
            if (mat.visible != 0u) {
                let hit_pos = origin + direction * t_cur;
                let gf = compute_gridline_factor(hit_pos, cell, last_axis);
                var base_rgb = vec3<f32>(mat.color.r, mat.color.g, mat.color.b);
                var metallic = mat.metallic;
                var a = clamp(mat.color.a, 0.0, 1.0);
                if (use_cell_colors) {
                    let c = unpack4x8unorm(key);
                    base_rgb = c.rgb;
                    metallic = 0.0;
                    a = c.a;
                }
                if (a > 0.004) {
                    let shaded = shade_face(base_rgb, metallic, normal, view_dir, gf);
                    accum_rgb = accum_rgb + (1.0 - accum_a) * shaded * a;
                    accum_a = accum_a + (1.0 - accum_a) * a;
                    mark_depth(accum_a, t_cur, direction);
                    if (accum_a >= 0.99) {
                        break;
                    }
                }
            }
        }
        // In cell-colour mode this tracks the colour key, so equal colours merge into one surface.
        prev_mat = select(mat_id, key, use_cell_colors && mat_id != 0u);
        prev_cell_val = cell_val;
        prev_idx = cur_idx;

        // 3. Advance DDA to next non-uniform grid plane.
        if (t_max.x <= t_max.y && t_max.x <= t_max.z) {
            t_cur = t_max.x;
            cell.x = cell.x + step.x;
            last_axis = 0;
            normal = vec3<f32>(-f32(step.x), 0.0, 0.0);
            if (cell.x < 0 || cell.x >= i32(nx) || t_cur >= t_far) {
                break;
            }
            t_max.x = next_plane_t(x_off, cell.x, step.x, origin.x, direction.x);
        } else if (t_max.y <= t_max.z) {
            t_cur = t_max.y;
            cell.y = cell.y + step.y;
            last_axis = 1;
            normal = vec3<f32>(0.0, -f32(step.y), 0.0);
            if (cell.y < 0 || cell.y >= i32(ny) || t_cur >= t_far) {
                break;
            }
            t_max.y = next_plane_t(y_off, cell.y, step.y, origin.y, direction.y);
        } else {
            t_cur = t_max.z;
            cell.z = cell.z + step.z;
            last_axis = 2;
            normal = vec3<f32>(0.0, 0.0, -f32(step.z));
            if (cell.z < 0 || cell.z >= i32(nz) || t_cur >= t_far) {
                break;
            }
            t_max.z = next_plane_t(z_off, cell.z, step.z, origin.z, direction.z);
        }
    }

    if (accum_a <= 1.0e-4) {
        return miss_color;
    }

    let layer_alpha = clamp(params.render_opts.x, 0.0, 1.0);
    let out_rgb = clamp(accum_rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * layer_alpha;
    let out_a = clamp(accum_a * layer_alpha, 0.0, 1.0);
    if (transparent_bg) {
        return vec4<f32>(out_rgb, out_a);
    }
    return vec4<f32>(out_rgb + bg.rgb * (1.0 - out_a), 1.0);
}

// ---- Depth output -------------------------------------------------------------------------------
// `dda_fragment_depth` writes the view depth of the surface it shaded so gizmos and other geometry can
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
fn dda_fragment(input: VertexOut) -> @location(0) vec4<f32> {
    return dda_shade(input);
}

@fragment
fn dda_fragment_depth(input: VertexOut) -> DepthOut {
    g_view_z = -1.0;
    var out: DepthOut;
    out.color = dda_shade(input);
    out.depth = view_z_to_depth(g_view_z);
    return out;
}
