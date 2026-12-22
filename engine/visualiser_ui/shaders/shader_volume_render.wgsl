// Ray marches the 3D texture built by the compute_copy_to_texture_3d_* shaders.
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

struct Projection {
    tan_half_fov: f32,
    aspect_ratio: f32,
    _pad_0: f32,
    _pad_1: f32,
}

struct GridAndSteps {
    nx: u32,
    ny: u32,
    nz: u32,
    max_cell_steps: u32,
}

struct Density {
    // 1.0 = bounds are in metres and cells sit between the graded grid lines;
    // 0.0 = every cell is a unit cube in [0, n].
    metres: f32,
    density: f32,
    opacity: f32,
    // 0.0 = opaque background fill, 1.0 = premultiplied transparent overlay
    composite_mode: f32,
}

struct Params {
    camera_position: Vec4f,
    camera_forward: Vec4f,
    camera_right: Vec4f,
    camera_up: Vec4f,
    projection: Projection,
    bounds_min: Vec4f,
    bounds_max: Vec4f,
    grid_size: GridAndSteps,
    volume: Density,
    clip_min: Vec4f,   // normalised box min (0..1)
    clip_max: Vec4f,   // normalised box max (0..1)
    background: RGBA,
    axis_scale: Vec4f, // visual-only axis expansion (sx, sy, sz, 1.0)
}

fn xyz(v: Vec4f) -> vec3<f32> {
    return vec3<f32>(v.x, v.y, v.z);
}

fn rgb(colour: RGBA) -> vec3<f32> {
    return vec3<f32>(colour.r, colour.g, colour.b);
}

fn grid_xyz(grid_size: GridAndSteps) -> vec3<u32> {
    return vec3<u32>(grid_size.nx, grid_size.ny, grid_size.nz);
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var volume_sampler: sampler;
@group(0) @binding(2) var volume_texture: texture_3d<f32>;
@group(0) @binding(3) var<storage, read> lines_x: array<f32>;
@group(0) @binding(4) var<storage, read> lines_y: array<f32>;
@group(0) @binding(5) var<storage, read> lines_z: array<f32>;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    // Normalized coordinates in [-1, 1] x [-1, 1] across the active viewport.
    @location(0) viewport_coords: vec2<f32>,
}

struct BoxOut {
    @builtin(position) position: vec4<f32>,
}

fn ray_box(origin: vec3<f32>, direction: vec3<f32>, lower: vec3<f32>, upper: vec3<f32>) -> vec2<f32> {
    let inverse_direction = 1.0 / direction;
    let t0 = (lower - origin) * inverse_direction;
    let t1 = (upper - origin) * inverse_direction;
    let smaller = min(t0, t1);
    let larger = max(t0, t1);
    let near = max(max(max(smaller.x, smaller.y), smaller.z), 0.0);
    let far = min(min(larger.x, larger.y), larger.z);
    return vec2<f32>(near, far);
}

fn diverging_colour(value: f32) -> vec3<f32> {
    let v = clamp(value, -1.0, 1.0);
    let neutral = rgb(params.background);
    let negative = vec3<f32>(1.0, 0.15, 0.1);
    let positive = vec3<f32>(0.1, 1.0, 0.2);
    if (v < 0.0) {
        return mix(neutral, negative, -v);
    }
    return mix(neutral, positive, v);
}

// World coordinate of grid line `i` on `axis`: the line itself in metres, `i` in cells.
fn grid_line(axis: u32, i: i32) -> f32 {
    if (params.volume.metres < 0.5) {
        return f32(i);
    }
    if (axis == 0u) {
        return lines_x[u32(clamp(i, 0, i32(arrayLength(&lines_x)) - 1))];
    }
    if (axis == 1u) {
        return lines_y[u32(clamp(i, 0, i32(arrayLength(&lines_y)) - 1))];
    }
    return lines_z[u32(clamp(i, 0, i32(arrayLength(&lines_z)) - 1))];
}

// The cell of `n` containing world coordinate `x` on `axis`.
fn locate_cell(axis: u32, x: f32, n: i32) -> i32 {
    if (params.volume.metres < 0.5) {
        return clamp(i32(floor(x)), 0, n - 1);
    }
    var lo = 0;
    var hi = n;
    loop {
        if (hi - lo <= 1) { break; }
        let mid = (lo + hi) / 2;
        if (grid_line(axis, mid) <= x) { lo = mid; } else { hi = mid; }
    }
    return lo;
}

// Time to the next face of `cell` on one axis. Rays parallel to an axis never cross it.
fn axis_next_time(axis: u32, origin: f32, direction: f32, cell: i32) -> f32 {
    if (direction > 0.0) { return (grid_line(axis, cell + 1) - origin) / direction; }
    if (direction < 0.0) { return (grid_line(axis, cell) - origin) / direction; }
    return 1.0e30;
}

@vertex
fn volume_vertex(@builtin(vertex_index) index: u32) -> VertexOut {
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
fn volume_fragment(input: VertexOut) -> @location(0) vec4<f32> {
    let viewport_coords = input.viewport_coords;
    let tan_half_fov = params.projection.tan_half_fov;
    let aspect = params.projection.aspect_ratio;
    let s = max(xyz(params.axis_scale), vec3<f32>(1.0e-3));
    let origin = xyz(params.camera_position) / s;
    let dir_scaled = xyz(params.camera_forward) +
        xyz(params.camera_right) * (viewport_coords.x * aspect * tan_half_fov) +
        xyz(params.camera_up) * (viewport_coords.y * tan_half_fov);
    let direction = normalize(dir_scaled / s);

    let clip_lower = clamp(xyz(params.clip_min), vec3<f32>(0.0), vec3<f32>(1.0));
    let clip_upper = clamp(xyz(params.clip_max), vec3<f32>(0.0), vec3<f32>(1.0));
    let lower = mix(xyz(params.bounds_min), xyz(params.bounds_max), clip_lower);
    let upper = mix(xyz(params.bounds_min), xyz(params.bounds_max), max(clip_lower, clip_upper));
    let hit = ray_box(origin, direction, lower, upper);
    let opacity = clamp(params.volume.opacity, 0.0, 1.0);
    let transparent_mode = params.volume.composite_mode > 0.5;
    if (hit.x > hit.y) {
        if (transparent_mode) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        return vec4<f32>(rgb(params.background), 1.0);
    }

    let grid_f = vec3<f32>(grid_xyz(params.grid_size));
    let grid_i = vec3<i32>(grid_xyz(params.grid_size));
    let density = params.volume.density;

    // Walk the cells (unit cubes, or the graded cells between grid lines in metres).
    // `t` is world distance along the ray.
    let t_start = max(hit.x, 0.0);
    let t_end = hit.y;

    let entry = origin + direction * t_start;
    var cell = vec3<i32>(
        locate_cell(0u, entry.x, grid_i.x),
        locate_cell(1u, entry.y, grid_i.y),
        locate_cell(2u, entry.z, grid_i.z),
    );
    var t_max = vec3<f32>(
        axis_next_time(0u, origin.x, direction.x, cell.x),
        axis_next_time(1u, origin.y, direction.y, cell.y),
        axis_next_time(2u, origin.z, direction.z, cell.z),
    );

    var t = t_start;
    var accumulated = vec4<f32>(0.0);
    let max_steps = i32(params.grid_size.max_cell_steps);

    for (var step_index = 0; step_index < max_steps; step_index = step_index + 1) {
        if (t >= t_end || accumulated.a > 0.99) { break; }

        let next_boundary = min(t_max.x, min(t_max.y, t_max.z));
        let segment_end = min(next_boundary, t_end);

        if (segment_end > t) {
            // This cell's corner and size in world units.
            let lower_line = vec3<f32>(
                grid_line(0u, cell.x),
                grid_line(1u, cell.y),
                grid_line(2u, cell.z),
            );
            let cell_size = max(
                vec3<f32>(
                    grid_line(0u, cell.x + 1),
                    grid_line(1u, cell.y + 1),
                    grid_line(2u, cell.z + 1),
                ) - lower_line,
                vec3<f32>(1.0e-12),
            );
            // Sample halfway through the segment, at its fractional cell index.
            let midpoint = origin + direction * (0.5 * (t + segment_end));
            let index = vec3<f32>(cell) + clamp((midpoint - lower_line) / cell_size, vec3<f32>(0.0), vec3<f32>(1.0));
            // Texel centres live at (i + 0.5) / N, not i / N.
            let texcoord = clamp(
                (index + vec3<f32>(0.5)) / grid_f,
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
            let value = textureSampleLevel(volume_texture, volume_sampler, texcoord, 0.0).r;
            // Opacity per cell crossed, so graded cells look as dense as uniform ones.
            let cells_crossed = (segment_end - t) * length(direction / cell_size);
            let strength = abs(value) * density * cells_crossed;
            if (strength > 0.0001) {
                let alpha = 1.0 - exp(-strength);
                let remaining = 1.0 - accumulated.a;
                let contribution = remaining * alpha * diverging_colour(value);
                accumulated = vec4<f32>(accumulated.rgb + contribution, accumulated.a + remaining * alpha);
            }
        }

        if (next_boundary >= t_end) { break; }

        // Advance across whichever face we hit first. Equal times (corners)
        // are resolved one axis at a time on subsequent iterations.
        if (t_max.x <= t_max.y && t_max.x <= t_max.z) {
            cell.x = cell.x + select(-1, 1, direction.x > 0.0);
            t_max.x = axis_next_time(0u, origin.x, direction.x, cell.x);
        } else if (t_max.y <= t_max.z) {
            cell.y = cell.y + select(-1, 1, direction.y > 0.0);
            t_max.y = axis_next_time(1u, origin.y, direction.y, cell.y);
        } else {
            cell.z = cell.z + select(-1, 1, direction.z > 0.0);
            t_max.z = axis_next_time(2u, origin.z, direction.z, cell.z);
        }
        t = next_boundary;
    }

    if (transparent_mode) {
        return vec4<f32>(accumulated.rgb * opacity, accumulated.a * opacity);
    }
    let colour = rgb(params.background) * (1.0 - accumulated.a * opacity) + accumulated.rgb * opacity;
    return vec4<f32>(colour, 1.0);
}

const BOX_CORNERS = array<vec3<f32>, 8>(
    vec3<f32>(0.0, 0.0, 0.0),
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(1.0, 1.0, 0.0),
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, 1.0),
    vec3<f32>(1.0, 0.0, 1.0),
    vec3<f32>(1.0, 1.0, 1.0),
    vec3<f32>(0.0, 1.0, 1.0),
);

const BOX_EDGES = array<vec2<u32>, 12>(
    vec2<u32>(0u, 1u), vec2<u32>(1u, 2u), vec2<u32>(2u, 3u), vec2<u32>(3u, 0u),
    vec2<u32>(4u, 5u), vec2<u32>(5u, 6u), vec2<u32>(6u, 7u), vec2<u32>(7u, 4u),
    vec2<u32>(0u, 4u), vec2<u32>(1u, 5u), vec2<u32>(2u, 6u), vec2<u32>(3u, 7u),
);

@vertex
fn box_vertex(@builtin(vertex_index) index: u32) -> BoxOut {
    let edge = BOX_EDGES[index / 2u];
    let corner_index = select(edge.x, edge.y, (index % 2u) == 1u);
    let world = mix(xyz(params.bounds_min), xyz(params.bounds_max), BOX_CORNERS[corner_index])
        * max(xyz(params.axis_scale), vec3<f32>(1.0e-3));
    let relative = world - xyz(params.camera_position);
    let depth = dot(relative, xyz(params.camera_forward));

    var output: BoxOut;
    if (depth <= 1.0e-6) {
        output.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        return output;
    }
    let projected = vec2<f32>(
        dot(relative, xyz(params.camera_right)) / (depth * params.projection.aspect_ratio * params.projection.tan_half_fov),
        dot(relative, xyz(params.camera_up)) / (depth * params.projection.tan_half_fov),
    );
    output.position = vec4<f32>(projected, 0.0, 1.0);
    return output;
}

@fragment
fn box_fragment(_input: BoxOut) -> @location(0) vec4<f32> {
    return vec4<f32>(0.65, 0.7, 0.8, 0.45 * clamp(params.volume.opacity, 0.0, 1.0));
}
