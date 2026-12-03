// @bindings(wgpu) kernel_update_voltage
struct Params {
    size_x: u32,
    size_y: u32,
    size_z: u32,
    pec_boundary: u32,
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
@group(0) @binding(1) var<storage,read_write> V: array<f32>;
@group(0) @binding(2) var<storage,read> I_next: array<f32>;
@group(0) @binding(3) var<storage,read> I_prev: array<f32>;
@group(0) @binding(4) var<storage,read> alpha: array<f32>;
@group(0) @binding(5) var<storage,read> beta: array<f32>;
@group(0) @binding(6) var<storage,read_write> psi_v: array<CpmlPsi>;
@group(0) @binding(7) var<storage,read> cpml_next: array<CpmlCoefficients>;
@group(0) @binding(8) var<storage,read> cpml_prev: array<CpmlCoefficients>;

override workgroup_size_x = 16;
override workgroup_size_y = 16;
override workgroup_size_z = 16;

fn get_I_next(i: i32, j: i32, k: i32, Mx: i32, My: i32, Mz: i32) -> f32 {
    if (i < 0 || i >= Mx) { return 0.0; }
    if (j < 0 || j >= My) { return 0.0; }
    if (k < 0 || k >= Mz) { return 0.0; }
    return I_next[k*(Mx*My) + j*Mx + i];
}

fn get_I_prev(i: i32, j: i32, k: i32, Mx: i32, My: i32, Mz: i32) -> f32 {
    if (i < 0 || i >= Mx) { return 0.0; }
    if (j < 0 || j >= My) { return 0.0; }
    if (k < 0 || k >= Mz) { return 0.0; }
    return I_prev[k*(Mx*My) + j*Mx + i];
}

// Applies the CFS-CPML recursive convolution and EC-FDTD voltage update for a single
// edge component (see proofs/cpml.py and Section 5 of proofs/equations.tex).
// When outside the PML (inv_kappa = 1, b = 0, a = 0), this reduces identically to @equation(3.4.1)–@equation(3.4.3).
fn apply_cpml_voltage(
    idx: i32,
    d_next: f32,
    d_prev: f32,
    c_next: CpmlCoefficients,
    c_prev: CpmlCoefficients,
) {
    var psi = psi_v[idx];
    var psi_next = 0.0;
    var psi_prev = 0.0;
    var write_psi = false;

    // @equation(5.3.13), @equation(5.3.15), @equation(5.3.17)
    if (c_next.a != 0.0) {
        psi_next = c_next.b * psi.next + c_next.a * d_next;
        psi.next = psi_next;
        write_psi = true;
    }
    // @equation(5.3.14), @equation(5.3.16), @equation(5.3.18)
    if (c_prev.a != 0.0) {
        psi_prev = c_prev.b * psi.prev + c_prev.a * d_prev;
        psi.prev = psi_prev;
        write_psi = true;
    }
    if (write_psi) {
        psi_v[idx] = psi;
    }

    // Stretched current loop sum: @equation(5.3.25), @equation(5.3.26), @equation(5.3.27)
    let cI = d_next * c_next.inv_kappa + d_prev * c_prev.inv_kappa + psi_next + psi_prev;
    // External source term alpha * I_source is applied in kernel_apply_current_source.wgsl.
    // @equation(5.4.1), @equation(5.4.2), @equation(5.4.3)
    V[idx] = -alpha[idx] * cI + beta[idx] * V[idx];
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_vx(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = i32(_index.x);
    let j = i32(_index.y);
    let k = i32(_index.z);
    let Nx = i32(params.size_x);
    let Ny = i32(params.size_y);
    let Nz = i32(params.size_z);

    if (i >= Nx || j > Ny || k > Nz) { return; }

    let idx = k * (Nx * (Ny + 1)) + j * Nx + i;
    if (params.pec_boundary != 0u && (j == 0 || j == Ny || k == 0 || k == Nz)) {
        V[idx] = 0.0;
        return;
    }

    // I_next = Iz [Nz+1, Ny, Nx], I_prev = Iy [Nz, Ny+1, Nx]
    let dIz_dy = get_I_next(i, j, k, Nx, Ny, Nz + 1) - get_I_next(i, j - 1, k, Nx, Ny, Nz + 1); // @equation(5.3.1)
    let dIy_dz = -get_I_prev(i, j, k, Nx, Ny + 1, Nz) + get_I_prev(i, j, k - 1, Nx, Ny + 1, Nz); // @equation(5.3.2)
    apply_cpml_voltage(idx, dIz_dy, dIy_dz, cpml_next[j], cpml_prev[k]); // @equation(5.4.1)
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_vy(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = i32(_index.x);
    let j = i32(_index.y);
    let k = i32(_index.z);
    let Nx = i32(params.size_x);
    let Ny = i32(params.size_y);
    let Nz = i32(params.size_z);

    if (i > Nx || j >= Ny || k > Nz) { return; }

    let idx = k * ((Nx + 1) * Ny) + j * (Nx + 1) + i;
    if (params.pec_boundary != 0u && (i == 0 || i == Nx || k == 0 || k == Nz)) {
        V[idx] = 0.0;
        return;
    }

    // I_next = Ix [Nz, Ny, Nx+1], I_prev = Iz [Nz+1, Ny, Nx]
    let dIx_dz = get_I_next(i, j, k, Nx + 1, Ny, Nz) - get_I_next(i, j, k - 1, Nx + 1, Ny, Nz); // @equation(5.3.3)
    let dIz_dx = -get_I_prev(i, j, k, Nx, Ny, Nz + 1) + get_I_prev(i - 1, j, k, Nx, Ny, Nz + 1); // @equation(5.3.4)
    apply_cpml_voltage(idx, dIx_dz, dIz_dx, cpml_next[k], cpml_prev[i]); // @equation(5.4.2)
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_vz(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = i32(_index.x);
    let j = i32(_index.y);
    let k = i32(_index.z);
    let Nx = i32(params.size_x);
    let Ny = i32(params.size_y);
    let Nz = i32(params.size_z);

    if (i > Nx || j > Ny || k >= Nz) { return; }

    let idx = k * ((Nx + 1) * (Ny + 1)) + j * (Nx + 1) + i;
    if (params.pec_boundary != 0u && (i == 0 || i == Nx || j == 0 || j == Ny)) {
        V[idx] = 0.0;
        return;
    }

    // I_next = Iy [Nz, Ny+1, Nx], I_prev = Ix [Nz, Ny, Nx+1]
    let dIy_dx = get_I_next(i, j, k, Nx, Ny + 1, Nz) - get_I_next(i - 1, j, k, Nx, Ny + 1, Nz); // @equation(5.3.5)
    let dIx_dy = -get_I_prev(i, j, k, Nx + 1, Ny, Nz) + get_I_prev(i, j - 1, k, Nx + 1, Ny, Nz); // @equation(5.3.6)
    apply_cpml_voltage(idx, dIy_dx, dIx_dy, cpml_next[i], cpml_prev[j]); // @equation(5.4.3)
}
