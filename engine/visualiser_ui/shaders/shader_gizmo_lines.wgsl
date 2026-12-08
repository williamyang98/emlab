// Depth-tested debug gizmo lines in physical (metre) coordinates.
//
// Each instance is one segment `a -> b`, expanded in screen space into a quad `width_px` wide, so
// lines stay legible at any zoom. Drawn twice against the raymarchers' depth buffer:
// a visible pass (`LessEqual`) at full alpha and an X-ray pass (`Greater`) at `alpha_scale`, so
// gizmos hidden behind geometry still show, dimmed.

struct Uniforms {
    view_proj: mat4x4<f32>,
    // (camera position xyz, pull fraction toward the camera to avoid z-fighting with surfaces)
    camera: vec4<f32>,
    // (viewport width px, viewport height px, alpha_scale, min clip w)
    viewport: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;

struct SegmentIn {
    // (xyz, width_px)
    @location(0) a: vec4<f32>,
    // (xyz, unused)
    @location(1) b: vec4<f32>,
    // straight (non-premultiplied) RGBA
    @location(2) color: vec4<f32>,
}

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
}

fn pull(p: vec3<f32>) -> vec3<f32> {
    let cam = u.camera.xyz;
    return cam + (p - cam) * (1.0 - u.camera.w);
}

@vertex
fn gizmo_vertex(@builtin(vertex_index) vi: u32, seg: SegmentIn) -> VertexOut {
    var out: VertexOut;
    out.color = seg.color;

    var ca = u.view_proj * vec4<f32>(pull(seg.a.xyz), 1.0);
    var cb = u.view_proj * vec4<f32>(pull(seg.b.xyz), 1.0);
    let w_min = u.viewport.w;
    if (ca.w < w_min && cb.w < w_min) {
        out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0); // fully behind the camera: cull
        return out;
    }
    // Clip the segment to the near plane so the perspective divide stays finite.
    if (ca.w < w_min) {
        ca = mix(ca, cb, (w_min - ca.w) / (cb.w - ca.w));
    } else if (cb.w < w_min) {
        cb = mix(cb, ca, (w_min - cb.w) / (ca.w - cb.w));
    }

    let half_px = 0.5 * u.viewport.xy;
    let sa = ca.xy / ca.w * half_px;
    let sb = cb.xy / cb.w * half_px;
    let d = sb - sa;
    let len = length(d);
    let dir = select(vec2<f32>(1.0, 0.0), d / len, len > 1.0e-6);
    let n = vec2<f32>(-dir.y, dir.x);

    // Two triangles: (end, side) per corner.
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vi % 6u];
    let c = select(ca, cb, corner.x > 0.5);
    let half_w = 0.5 * max(seg.a.w, 1.0);
    // Extend by half a width along the segment so joints between segments close up.
    let along = (corner.x * 2.0 - 1.0) * half_w;
    let offset_px = n * (corner.y * half_w) + dir * along;
    out.position = vec4<f32>(c.xy + offset_px / half_px * c.w, c.z, c.w);
    return out;
}

@fragment
fn gizmo_fragment(input: VertexOut) -> @location(0) vec4<f32> {
    let a = clamp(input.color.a * u.viewport.z, 0.0, 1.0);
    return vec4<f32>(input.color.rgb * a, a);
}
