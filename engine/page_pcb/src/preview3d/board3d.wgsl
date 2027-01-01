struct Globals {
    view_proj: mat4x4<f32>,
    light_dir: vec4<f32>,
    /// `(near, far, ..)` matching `OrbitCamera3d::depth_range`, and 1 if the maps have links between their cells.
    depth_params: vec4<f32>,
    /// From a position to the place in a map: `xy * map_place.xy + map_place.zw`.
    map_place: vec4<f32>,
    /// If each pixel of the maps is a cell of a mesh: how many there are in x and y, how many maps, and how bright the lines are where
    /// nothing flows from one to the next, and the nodes.
    map_cells: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Globals;
/// Pictures on the copper, one for each layer of each net that has one. Then for each of them, if its cells have links, the
/// colour of those to the next cell in x and in y. Their alpha is how wide they are, or 0 where there is none.
@group(0) @binding(1) var maps: texture_2d_array<f32>;
@group(0) @binding(2) var map_sampler: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) priority: f32,
    /// Which of the maps is on it, or below 0.
    @location(4) map: f32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) map_uv: vec2<f32>,
    @location(3) @interpolate(flat) map: i32,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    var clip = u.view_proj * vec4<f32>(in.pos, 1.0);
    // Tiny view-space depth priority (<= 0.04% of camera distance) driven by the semantic
    // hierarchy Pour < Trace < Pad < Via so coplanar faces and sidewalls never Z-fight without
    // shifting physical vertex positions or pulling distant geometry through.
    // @design(pcb_visualisation#the-view-space-depth-bias-formula)
    let near = u.depth_params.x;
    let far = u.depth_params.y;
    let vz = clip.w;
    if (in.priority > 0.0 && vz > near) {
        let vz_depth = max(vz * (1.0 - 4.0e-4 * in.priority), near);
        clip.z = (far / max(far - near, 1.0e-12)) * (vz - near * (vz / vz_depth));
    }
    out.clip = clip;
    out.normal = in.normal;
    out.color = in.color;
    out.map_uv = in.pos.xy * u.map_place.xy + u.map_place.zw;
    out.map = i32(round(in.map));
    return out;
}

/// A cell of a mesh, or nothing beside it.
fn cell_at(cell: vec2<i32>, map: i32) -> vec4<f32> {
    let size = vec2<i32>(u.map_cells.xy);
    if (any(cell < vec2<i32>(0)) || any(cell >= size)) {
        return vec4<f32>(0.0);
    }
    return textureLoad(maps, cell, map, 0);
}

/// The colour of a cell with the lines around it. `pixels` is how wide a cell is on the screen.
fn cell_color(uv: vec2<f32>, map: i32, pixels: vec2<f32>) -> vec4<f32> {
    let least = min(pixels.x, pixels.y);
    if (least < 1.5) {
        let far = textureSampleLevel(maps, map_sampler, uv, map, 0.0);
        return vec4<f32>(far.rgb / max(far.a, 0.01), far.a);
    }
    let at = uv * u.map_cells.xy;
    let cell = vec2<i32>(floor(at));
    let own = cell_at(cell, map);
    var color = own.rgb / max(own.a, 0.01);
    let inside = fract(at);
    let to_edge = min(inside, 1.0 - inside) * pixels;
    let side = select(vec2<i32>(-1), vec2<i32>(1), inside > vec2<f32>(0.5));
    let strength = smoothstep(3.0, 8.0, least);
    for (var axis = 0; axis < 2; axis++) {
        let line = strength * (1.0 - smoothstep(0.4, 1.2, to_edge[axis]));
        var step = vec2<i32>(0);
        step[axis] = side[axis];
        let other = cell_at(cell + step, map);
        if (other.a < 0.5) {
            color = mix(color, vec3<f32>(u.map_cells.w), 0.8 * line);
        } else if (own.a > 0.9 || other.a > 0.9) {
            color = mix(color, 0.35 * color, line);
        }
    }
    if (u.depth_params.z > 0.5) {
        color = with_links(color, cell, map, inside - 0.5, pixels, own.a > 0.9);
    }
    return vec4<f32>(color, own.a);
}

/// Draws the resistors from the middle of a cell to those beside it, and its node. `from_middle` is in cells.
fn with_links(
    under: vec3<f32>,
    cell: vec2<i32>,
    map: i32,
    from_middle: vec2<f32>,
    pixels: vec2<f32>,
    has_node: bool,
) -> vec3<f32> {
    let least = min(pixels.x, pixels.y);
    // They fade out where they get too close to each other
    let strength = smoothstep(2.5, 7.0, least);
    let widest = clamp(0.14 * least, 1.0, 4.0);
    let away = abs(from_middle) * pixels;
    var color = under;
    for (var axis = 0; axis < 2; axis++) {
        var start = cell;
        if (from_middle[axis] < 0.0) {
            start[axis] -= 1;
        }
        let link = cell_at(start, i32(u.map_cells.z) + 2 * map + axis);
        if (link.a > 0.0) {
            let half_width = 0.5 * mix(1.0, widest, link.a);
            let line = 1.0 - smoothstep(half_width - 0.5, half_width + 0.5, away[1 - axis]);
            color = mix(color, link.rgb, strength * line);
        }
    }
    if (has_node) {
        let radius = clamp(0.1 * least, 0.8, 3.0);
        let dot = 1.0 - smoothstep(radius - 0.5, radius + 0.5, length(away));
        color = mix(color, vec3<f32>(u.map_cells.w), strength * dot);
    }
    return color;
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
    }
    let cell_pixels = 1.0 / max(fwidth(in.map_uv) * u.map_cells.xy, vec2<f32>(1.0e-6));
    if (in.map >= 0 && u.map_cells.z > 0.5) {
        let cell = cell_color(in.map_uv, in.map, cell_pixels);
        if (cell.a < 0.4) {
            discard;
        }
        return vec4<f32>(cell.rgb, 1.0);
    }
    if (in.map >= 0) {
        let mapped = textureSampleLevel(maps, map_sampler, in.map_uv, in.map, 0.0);
        if (mapped.a > 0.5) {
            // Without light on the faces, so that the colours are those of the scale
            return vec4<f32>(mapped.rgb / mapped.a * mix(0.72, 1.0, abs(n.z)), in.color.a);
        }
    }
    let l = normalize(u.light_dir.xyz);
    let ndotl = max(dot(n, l), 0.0);
    // Warm key light + subtle cool sky/ground hemisphere fill so cylindrical vias & edges pop.
    let hemi = 0.5 + 0.5 * n.z;
    let lit = 0.38 + 0.14 * hemi + 0.52 * ndotl;
    return vec4<f32>(in.color.rgb * lit, in.color.a);
}
