// Dedicated 3D far-field radiation lobe mesh shader + fullscreen blit pass.
//
// Pass 1 (offscreen with hardware Depth32Float buffer):
//   vs_lobe / fs_lobe renders the smooth colormapped 3D radiation surface with
//   two-sided Blinn-Phong lighting, Fresnel rim shading, and anti-aliased iso-dB contours.
// Pass 2 (inside egui's color-only render pass):
//   vs_blit / fs_blit samples the offscreen color target onto the viewport rect.

struct LobeUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    light_dir: vec4<f32>,
    // x = floor_db, y = ceil_db, z = contour_step_db, w = show_contours (0 or 1)
    db_params: vec4<f32>,
    // x = ambient, y = diffuse, z = specular, w = unused
    light_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: LobeUniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) dbi: f32,
    @location(3) norm_val: f32,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) dbi: f32,
    @location(3) norm_val: f32,
};

@vertex
fn vs_lobe(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_pos = uniforms.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.world_normal = in.normal;
    out.dbi = in.dbi;
    out.norm_val = in.norm_val;
    return out;
}

// Perceptually uniform Turbo colormap approximation (Mikhailov 2019).
fn turbo_colormap(x_in: f32) -> vec3<f32> {
    let x = clamp(x_in, 0.0, 1.0);
    let kRedVec4 = vec4<f32>(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    let kGreenVec4 = vec4<f32>(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    let kBlueVec4 = vec4<f32>(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    let kRedVec2 = vec2<f32>(-152.94239396, 59.28637943);
    let kGreenVec2 = vec2<f32>(4.27729857, 2.82956604);
    let kBlueVec2 = vec2<f32>(-89.90310912, 27.34824973);

    let v4 = vec4<f32>(1.0, x, x * x, x * x * x);
    let v2 = v4.zw * v4.z;
    let r = dot(v4, kRedVec4) + dot(v2, kRedVec2);
    let g = dot(v4, kGreenVec4) + dot(v2, kGreenVec2);
    let b = dot(v4, kBlueVec4) + dot(v2, kBlueVec2);
    return clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_lobe(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let n_raw = normalize(in.world_normal);
    let n = select(-n_raw, n_raw, front_facing);
    let v = normalize(uniforms.camera_pos.xyz - in.world_pos);
    let l1 = normalize(uniforms.light_dir.xyz);
    let l2 = normalize(vec3<f32>(-uniforms.light_dir.x, -uniforms.light_dir.y, -0.35));

    let base_color = turbo_colormap(in.norm_val);

    // Primary key light + subtle back fill light + hemisphere ambient
    let ndotl1 = max(dot(n, l1), 0.0);
    let ndotl2 = max(dot(n, l2), 0.0) * 0.28;
    let hemi = 0.5 + 0.5 * n.z;
    let ambient = uniforms.light_params.x * mix(0.75, 1.15, hemi);
    let diffuse = uniforms.light_params.y * (ndotl1 + ndotl2);

    let h = normalize(l1 + v);
    let spec = pow(max(dot(n, h), 0.0), 36.0) * uniforms.light_params.z;

    // Subtle Fresnel rim so overlapping lobes separate cleanly
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.14;

    var color = base_color * (ambient + diffuse) + vec3<f32>(spec + rim);

    // Anti-aliased iso-dB contour lines via screen-space derivative
    if (uniforms.db_params.w > 0.5 && uniforms.db_params.z > 0.0) {
        let step_db = uniforms.db_params.z;
        let scaled = in.dbi / step_db;
        let fw = max(fwidth(scaled), 1e-4);
        let dist = abs(fract(scaled - 0.5) - 0.5) / fw;
        let line_alpha = 1.0 - smoothstep(0.55, 1.35, dist);
        // Darken along contour lines for crisp readability across bright yellow/cyan regions
        color = mix(color, color * 0.22, line_alpha * 0.72);
    }

    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// --- Fullscreen blit pass for compositing the offscreen depth-buffered target into egui ---

struct BlitOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> BlitOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: BlitOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

@group(0) @binding(0)
var blit_tex: texture_2d<f32>;
@group(0) @binding(1)
var blit_sampler: sampler;
@group(0) @binding(2)
var<uniform> blit_uniforms: LobeUniforms;

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
    let tex = textureSample(blit_tex, blit_sampler, in.uv);
    let opacity = clamp(blit_uniforms.light_params.w, 0.0, 1.0);
    // Premultiplied output avoids dark fringe halos along the silhouette when composited over the volume.
    return vec4<f32>(tex.rgb * opacity, tex.a * opacity);
}
