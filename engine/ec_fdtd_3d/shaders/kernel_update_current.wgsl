// @bindings(wgpu) kernel_update_current
struct Params {
    size_x: u32,
    size_y: u32,
    size_z: u32,
    _pad_0: u32,
}

struct CpmlCoefficients {
    inv_kappa: f32,
    b: f32,
    a: f32,
    _pad_0: f32,
}

struct CpmlPsi {
    next: f32,
    prev: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage,read_write> I: array<f32>;
@group(0) @binding(2) var<storage,read> V_next: array<f32>;
@group(0) @binding(3) var<storage,read> V_prev: array<f32>;
@group(0) @binding(4) var<storage,read> phi: array<f32>;
@group(0) @binding(5) var<storage,read_write> psi_i: array<CpmlPsi>;
@group(0) @binding(6) var<storage,read> cpml_next: array<CpmlCoefficients>;
@group(0) @binding(7) var<storage,read> cpml_prev: array<CpmlCoefficients>;

override workgroup_size_x = 16;
override workgroup_size_y = 16;
override workgroup_size_z = 16;

fn get_V_next(i: i32, j: i32, k: i32, Mx: i32, My: i32, Mz: i32) -> f32 {
    if (i < 0 || i >= Mx) { return 0.0; }
    if (j < 0 || j >= My) { return 0.0; }
    if (k < 0 || k >= Mz) { return 0.0; }
    return V_next[k*(Mx*My) + j*Mx + i];
}

fn get_V_prev(i: i32, j: i32, k: i32, Mx: i32, My: i32, Mz: i32) -> f32 {
    if (i < 0 || i >= Mx) { return 0.0; }
    if (j < 0 || j >= My) { return 0.0; }
    if (k < 0 || k >= Mz) { return 0.0; }
    return V_prev[k*(Mx*My) + j*Mx + i];
}

// Applies the CFS-CPML recursive convolution and EC-FDTD current update for a single
// face component (see proofs/cpml.py and Section 5 of proofs/equations.tex).
// When outside the PML (inv_kappa = 1, b = 0, a = 0), this reduces identically to @equation(3.4.4)–@equation(3.4.6).
fn apply_cpml_current(
    idx: i32,
    d_next: f32,
    d_prev: f32,
    c_next: CpmlCoefficients,
    c_prev: CpmlCoefficients,
) {
    var psi = psi_i[idx];
    var psi_next = 0.0;
    var psi_prev = 0.0;
    var write_psi = false;

    // @equation(5.3.19), @equation(5.3.21), @equation(5.3.23)
    if (c_next.a != 0.0) {
        psi_next = c_next.b * psi.next + c_next.a * d_next;
        psi.next = psi_next;
        write_psi = true;
    }
    // @equation(5.3.20), @equation(5.3.22), @equation(5.3.24)
    if (c_prev.a != 0.0) {
        psi_prev = c_prev.b * psi.prev + c_prev.a * d_prev;
        psi.prev = psi_prev;
        write_psi = true;
    }
    if (write_psi) {
        psi_i[idx] = psi;
    }

    // Stretched voltage loop sum: @equation(5.3.28), @equation(5.3.29), @equation(5.3.30)
    let cV = d_next * c_next.inv_kappa + d_prev * c_prev.inv_kappa + psi_next + psi_prev;
    // @equation(5.4.4), @equation(5.4.5), @equation(5.4.6)
    I[idx] = I[idx] + phi[idx] * cV;
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_ix(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = i32(_index.x);
    let j = i32(_index.y);
    let k = i32(_index.z);
    let Nx = i32(params.size_x);
    let Ny = i32(params.size_y);
    let Nz = i32(params.size_z);

    if (i > Nx || j >= Ny || k >= Nz) { return; }

    let idx = k * ((Nx + 1) * Ny) + j * (Nx + 1) + i;
    // V_next = Vz [Nz, Ny+1, Nx+1], V_prev = Vy [Nz+1, Ny, Nx+1]
    let dVz_dy = get_V_next(i, j + 1, k, Nx + 1, Ny + 1, Nz) - get_V_next(i, j, k, Nx + 1, Ny + 1, Nz); // @equation(5.3.7)
    let dVy_dz = -get_V_prev(i, j, k + 1, Nx + 1, Ny, Nz + 1) + get_V_prev(i, j, k, Nx + 1, Ny, Nz + 1); // @equation(5.3.8)
    apply_cpml_current(idx, dVz_dy, dVy_dz, cpml_next[j], cpml_prev[k]); // @equation(5.4.4)
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_iy(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = i32(_index.x);
    let j = i32(_index.y);
    let k = i32(_index.z);
    let Nx = i32(params.size_x);
    let Ny = i32(params.size_y);
    let Nz = i32(params.size_z);

    if (i >= Nx || j > Ny || k >= Nz) { return; }

    let idx = k * (Nx * (Ny + 1)) + j * Nx + i;
    // V_next = Vx [Nz+1, Ny+1, Nx], V_prev = Vz [Nz, Ny+1, Nx+1]
    let dVx_dz = get_V_next(i, j, k + 1, Nx, Ny + 1, Nz + 1) - get_V_next(i, j, k, Nx, Ny + 1, Nz + 1); // @equation(5.3.9)
    let dVz_dx = -get_V_prev(i + 1, j, k, Nx + 1, Ny + 1, Nz) + get_V_prev(i, j, k, Nx + 1, Ny + 1, Nz); // @equation(5.3.10)
    apply_cpml_current(idx, dVx_dz, dVz_dx, cpml_next[k], cpml_prev[i]); // @equation(5.4.5)
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_iz(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = i32(_index.x);
    let j = i32(_index.y);
    let k = i32(_index.z);
    let Nx = i32(params.size_x);
    let Ny = i32(params.size_y);
    let Nz = i32(params.size_z);

    if (i >= Nx || j >= Ny || k > Nz) { return; }

    let idx = k * (Nx * Ny) + j * Nx + i;
    // V_next = Vy [Nz+1, Ny, Nx+1], V_prev = Vx [Nz+1, Ny+1, Nx]
    let dVy_dx = get_V_next(i + 1, j, k, Nx + 1, Ny, Nz + 1) - get_V_next(i, j, k, Nx + 1, Ny, Nz + 1); // @equation(5.3.11)
    let dVx_dy = -get_V_prev(i, j + 1, k, Nx, Ny + 1, Nz + 1) + get_V_prev(i, j, k, Nx, Ny + 1, Nz + 1); // @equation(5.3.12)
    apply_cpml_current(idx, dVy_dx, dVx_dy, cpml_next[i], cpml_prev[j]); // @equation(5.4.6)
}
