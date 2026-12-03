// @bindings(wgpu) kernel_bake_alpha_beta
struct Params {
    size_x: u32,
    size_y: u32,
    size_z: u32,
    dt: f32,
    max_R: f32,
    _pad_0: u32,
    _pad_1: u32,
    _pad_2: u32,
}

// Per-axis alpha/beta pass bindings (4 storage buffers total <= WebGPU baseline limit of 8)
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage,read> R_in: array<f32>;
@group(0) @binding(2) var<storage,read> C_in: array<f32>;
@group(0) @binding(3) var<storage,read_write> alpha_out: array<f32>;
@group(0) @binding(4) var<storage,read_write> beta_out: array<f32>;

override workgroup_size_x = 16;
override workgroup_size_y = 16;
override workgroup_size_z = 16;

fn bake_edge(idx: i32) {
    let dt = params.dt;
    let C = C_in[idx];
    let R = R_in[idx];
    var alpha = 0.0;
    var beta = 0.0;
    // PEC edge: R <= 0 => V^{n+1} = 0 identically (alpha = 0, beta = 0)
    // alpha = 2*dt*R/(dt + 2*R*C) -> dt/C as R -> inf
    // beta  = (-dt + 2*R*C)/(dt + 2*R*C) -> 1.0 as R -> inf
    if (R <= 0.0) {
        alpha = 0.0;
        beta = 0.0;
    } else if (R < params.max_R) {
        alpha = (2.0*dt*R)/(dt + 2.0*R*C); // @equation(3.3.1), @equation(3.3.2), @equation(3.3.3)
        beta = (-dt+2.0*R*C)/(dt+2.0*R*C); // @equation(3.3.4), @equation(3.3.5), @equation(3.3.6)
    } else { // limit R->inf
        alpha = dt/C;
        beta = 1.0;
    }
    alpha_out[idx] = alpha;
    beta_out[idx] = beta;
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn bake_x(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = i32(_index.x);
    let j = i32(_index.y);
    let k = i32(_index.z);
    let Nx = i32(params.size_x);
    let Ny = i32(params.size_y);
    let Nz = i32(params.size_z);

    if (i >= Nx || j > Ny || k > Nz) { return; }

    let idx = k * (Nx * (Ny + 1)) + j * Nx + i;
    bake_edge(idx);
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn bake_y(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = i32(_index.x);
    let j = i32(_index.y);
    let k = i32(_index.z);
    let Nx = i32(params.size_x);
    let Ny = i32(params.size_y);
    let Nz = i32(params.size_z);

    if (i > Nx || j >= Ny || k > Nz) { return; }

    let idx = k * ((Nx + 1) * Ny) + j * (Nx + 1) + i;
    bake_edge(idx);
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn bake_z(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = i32(_index.x);
    let j = i32(_index.y);
    let k = i32(_index.z);
    let Nx = i32(params.size_x);
    let Ny = i32(params.size_y);
    let Nz = i32(params.size_z);

    if (i > Nx || j > Ny || k >= Nz) { return; }

    let idx = k * ((Nx + 1) * (Ny + 1)) + j * (Nx + 1) + i;
    bake_edge(idx);
}
