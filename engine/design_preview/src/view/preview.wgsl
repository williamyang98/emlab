// The preview of a design: lit solids in model units, with cuts tested per pixel.

struct Globals {
    view_proj: mat4x4<f32>,
    // Towards the light, in model units.
    light: vec4<f32>,
    // Opacity of the dielectric, the planes and the pour (solder mask is the dielectric's, denser).
    opacity: vec4<f32>,
    // Focus: x is the mask of groups in focus (0 for none: everything as usual), y the opacity
    // of everything else, z the only layer in focus plus one (0 for any), w the opacity of the sheets
    // out of focus.
    focus: vec4<f32>,
};

struct Cut {
    a: vec4<f32>,
    b: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var<storage, read> cuts: array<Cut>;
@group(0) @binding(2) var<storage, read> cut_lists: array<u32>;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) cuts: vec2<u32>,
    @location(4) kind: u32,
    @location(5) priority: f32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) @interpolate(flat) cuts: vec2<u32>,
    @location(4) @interpolate(flat) kind: u32,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var o: VsOut;
    var clip = g.view_proj * vec4(v.position, 1.0);
    // Orthographic view-space depth priority (<= 1e-3 model units, ~1/18th of a copper sheet)
    // driven by Dielectric < Pour/Plane < Trace < Pad < Via so coplanar faces never Z-fight.
    if v.priority > 0.0 {
        clip.z = max(clip.z - 2.0e-4 * v.priority, 0.0);
    }
    o.clip = clip;
    o.world = v.position;
    o.normal = v.normal;
    o.color = v.color;
    o.cuts = v.cuts;
    o.kind = v.kind;
    return o;
}

fn inside(c: Cut, p: vec3<f32>) -> bool {
    let kind = u32(c.a.w + 0.5);
    if kind == 1u {
        let d = p.xy - c.a.xy;
        return dot(d, d) < c.a.z * c.a.z && p.z > c.b.x && p.z < c.b.y;
    }
    if kind == 2u {
        let d = p.xy - c.a.xy;
        let cs = cos(c.a.z);
        let sn = sin(c.a.z);
        let local = vec2(cs * d.x + sn * d.y, -sn * d.x + cs * d.y);
        return abs(local.x) < c.b.x && abs(local.y) < c.b.y && p.z > c.b.z && p.z < c.b.w;
    }
    if kind == 3u {
        let d = p.xy - c.a.xy;
        let cs = cos(c.a.z);
        let sn = sin(c.a.z);
        let local = vec2(cs * d.x + sn * d.y, -sn * d.x + cs * d.y);
        let from_middle = abs(local - c.b.x * (floor(local / c.b.x) + 0.5));
        return all(from_middle < vec2(0.5 * c.b.y)) && p.z > c.b.z && p.z < c.b.w;
    }
    return all(p > c.a.xyz) && all(p < c.b.xyz);
}

fn focusing() -> bool {
    return u32(g.focus.x + 0.5) != 0u;
}

fn in_focus(kind: u32) -> bool {
    let layer = u32(g.focus.z + 0.5);
    if layer != 0u && layer != (kind >> 16u) {
        return false;
    }
    return ((u32(g.focus.x + 0.5) >> ((kind >> 8u) & 255u)) & 1u) != 0u;
}

// Lit colour, or discarded where cut away.
fn shade(o: VsOut, front: bool, alpha: f32) -> vec4<f32> {
    for (var i = 0u; i < o.cuts.y; i++) {
        if inside(cuts[cut_lists[o.cuts.x + i]], o.world) {
            discard;
        }
    }
    var n = normalize(o.normal);
    if !front {
        n = -n;
    }
    let lit = 0.55 + 0.45 * max(dot(n, normalize(g.light.xyz)), 0.0);
    return vec4(o.color.rgb * lit, alpha);
}

// Solid copper (opaque, depth written) and the see-through sheets (blended, sorted).
@fragment
fn fs_main(o: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let opacity_class = o.kind & 255u;
    var alpha = o.color.a;
    if opacity_class == 1u {
        alpha = g.opacity.x;
    } else if opacity_class == 2u {
        alpha = min(1.0, 1.6 * g.opacity.x);
    } else if opacity_class == 3u {
        alpha = g.opacity.y;
    } else if opacity_class == 4u {
        alpha = g.opacity.z;
    }
    if focusing() {
        if in_focus(o.kind) {
            alpha = 1.0;
        } else if opacity_class == 0u {
            // Out of focus, solid copper is drawn faint in the ghost pass instead.
            discard;
        } else {
            alpha = min(alpha, g.focus.w);
        }
    }
    if alpha < 0.004 {
        discard;
    }
    return shade(o, front, alpha);
}

// Solid copper out of focus, faint.
@fragment
fn fs_ghost(o: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if !focusing() || (o.kind & 255u) != 0u || in_focus(o.kind) {
        discard;
    }
    return shade(o, front, g.focus.y);
}

