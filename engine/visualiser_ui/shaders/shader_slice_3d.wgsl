// 3D axis-aligned X-ray slice quad shader for Slice3DLayer.
//
// Samples the 3D Rgba16Float field texture along a chosen X, Y, or Z plane and composites with
// premultiplied alpha. The quad spans the grid in world units: [0..n] per axis in cells, or the
// grid lines in metres, where each fragment finds its cell through the graded lines.

struct Slice3DUniforms {
    view_proj: mat4x4<f32>,
    // xyz = corner0 (origin of quad in grid coords), w = slice_norm (0..1 along slice axis)
    origin_and_slice: vec4<f32>,
    // xyz = u_axis vector (full span in grid coords), w = slice_axis (0=X, 1=Y, 2=Z)
    u_vec_and_axis: vec4<f32>,
    // xyz = v_axis vector (full span in grid coords), w = opacity (0..1)
    v_vec_and_opacity: vec4<f32>,
    // x = xray_mode (1.0 = near-zero transparent, 0.0 = solid plane),
    // y = show_border (1.0 = thin frame outline),
    // z = unsigned_material (1.0 = grayscale/teal for eps_r/mu_r/sigma),
    // w = metres (1.0 = the quad spans the grid lines in metres)
    flags: vec4<f32>,
    // Viewport colours from the light/dark theme (display RGB, alpha unused): zero field,
    // material ramp low and high, and the plane border.
    neutral: vec4<f32>,
    material_low: vec4<f32>,
    material_high: vec4<f32>,
    border: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Slice3DUniforms;
@group(0) @binding(1) var vol_sampler: sampler;
@group(0) @binding(2) var vol_texture: texture_3d<f32>;
@group(0) @binding(3) var<storage, read> lines_x: array<f32>;
@group(0) @binding(4) var<storage, read> lines_y: array<f32>;
@group(0) @binding(5) var<storage, read> lines_z: array<f32>;

fn line_count(axis: u32) -> i32 {
    if (axis == 0u) { return i32(arrayLength(&lines_x)); }
    if (axis == 1u) { return i32(arrayLength(&lines_y)); }
    return i32(arrayLength(&lines_z));
}

fn grid_line(axis: u32, i: i32) -> f32 {
    let at = u32(clamp(i, 0, line_count(axis) - 1));
    if (axis == 0u) { return lines_x[at]; }
    if (axis == 1u) { return lines_y[at]; }
    return lines_z[at];
}

// Texture coordinate along `axis` of the point `frac` of the way across the quad. In cells the
// two agree; in metres the point is placed in its graded cell.
fn texcoord_on(axis: u32, frac: f32) -> f32 {
    if (u.flags.w < 0.5) {
        return frac;
    }
    let n = line_count(axis) - 1;
    if (n < 1) {
        return frac;
    }
    let x = mix(grid_line(axis, 0), grid_line(axis, n), frac);
    var lo = 0;
    var hi = n;
    loop {
        if (hi - lo <= 1) { break; }
        let mid = (lo + hi) / 2;
        if (grid_line(axis, mid) <= x) { lo = mid; } else { hi = mid; }
    }
    let a = grid_line(axis, lo);
    let width = max(grid_line(axis, lo + 1) - a, 1.0e-12);
    return (f32(lo) + clamp((x - a) / width, 0.0, 1.0)) / f32(n);
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_slice(@builtin(vertex_index) vid: u32) -> VsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let uv = quad[vid];
    let world = u.origin_and_slice.xyz + u.u_vec_and_axis.xyz * uv.x + u.v_vec_and_opacity.xyz * uv.y;
    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(world, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_slice(in: VsOut) -> @location(0) vec4<f32> {
    let slice_norm = u.origin_and_slice.w;
    let axis = i32(round(u.u_vec_and_axis.w));
    var tc: vec3<f32>;
    if (axis == 0) {
        tc = vec3<f32>(slice_norm, texcoord_on(1u, in.uv.x), texcoord_on(2u, in.uv.y));
    } else if (axis == 1) {
        tc = vec3<f32>(texcoord_on(0u, in.uv.x), slice_norm, texcoord_on(2u, in.uv.y));
    } else {
        tc = vec3<f32>(texcoord_on(0u, in.uv.x), texcoord_on(1u, in.uv.y), slice_norm);
    }

    let opacity = clamp(u.v_vec_and_opacity.w, 0.0, 1.0);
    let xray = u.flags.x > 0.5;
    let show_border = u.flags.y > 0.5;
    let is_material = u.flags.z > 0.5;

    // Optional crisp plane frame border
    if (show_border) {
        let edge_dist = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
        if (edge_dist < 0.008) {
            let border_col = u.border.rgb;
            let a = clamp(opacity * 0.85 + 0.15, 0.0, 1.0);
            return vec4<f32>(border_col * a, a);
        }
    }

    let raw = textureSampleLevel(vol_texture, vol_sampler, tc, 0.0).r;
    var color: vec3<f32>;
    var local_alpha: f32;

    if (is_material) {
        let v = clamp(raw, 0.0, 1.0);
        color = mix(u.material_low.rgb, u.material_high.rgb, v);
        local_alpha = select(1.0, smoothstep(0.02, 0.25, v), xray);
    } else {
        let v = clamp(raw, -1.0, 1.0);
        let mag = abs(v);
        let pos_col = vec3<f32>(0.12, 1.0, 0.28);
        let neg_col = vec3<f32>(1.0, 0.18, 0.14);
        let neutral = u.neutral.rgb;
        let signed_col = select(pos_col, neg_col, v < 0.0);
        color = mix(neutral, signed_col, mag);
        local_alpha = select(1.0, clamp(0.12 + 0.88 * pow(mag, 0.6), 0.0, 1.0), xray);
    }

    let a = clamp(local_alpha * opacity, 0.0, 1.0);
    return vec4<f32>(color * a, a);
}
