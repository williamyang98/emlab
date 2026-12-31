struct Globals {
    view_proj: mat4x4<f32>,
    light_dir: vec4<f32>,
    /// `(near, far, 0, 0)` matching `OrbitCamera3d::depth_range`.
    depth_params: vec4<f32>,
    /// From a position to the place in a map: `xy * map_place.xy + map_place.zw`.
    map_place: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Globals;
/// Pictures on the copper, one for each layer of each net that has one.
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

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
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
