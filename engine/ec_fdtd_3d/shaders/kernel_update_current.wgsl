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

override workgroup_size_x = 32;
override workgroup_size_y = 8;
override workgroup_size_z = 1;

// Applies the CFS-CPML recursive convolution and EC-FDTD current update for a single
// face component (see proofs/cpml.py and Section 5 of proofs/equations.tex).
// When outside the PML (inv_kappa = 1, b = 0, a = 0), this reduces identically to @equation(3.4.4)–@equation(3.4.6).
fn apply_cpml_current(
    idx: u32,
    d_next: f32,
    d_prev: f32,
    c_next: CpmlCoefficients,
    c_prev: CpmlCoefficients,
) {
    var psi_next = 0.0;
    var psi_prev = 0.0;

    if (c_next.a != 0.0 || c_prev.a != 0.0) {
        var psi = psi_i[idx];
        // @equation(5.3.19), @equation(5.3.21), @equation(5.3.23)
        if (c_next.a != 0.0) {
            psi_next = c_next.b * psi.next + c_next.a * d_next;
            psi.next = psi_next;
        }
        // @equation(5.3.20), @equation(5.3.22), @equation(5.3.24)
        if (c_prev.a != 0.0) {
            psi_prev = c_prev.b * psi.prev + c_prev.a * d_prev;
            psi.prev = psi_prev;
        }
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
    let i = _index.x;
    let j = _index.y;
    let k = _index.z;
    let Nx = params.size_x;
    let Ny = params.size_y;
    let Nz = params.size_z;

    if (i > Nx || j >= Ny || k >= Nz) { return; }

    let nx1 = Nx + 1u;
    let ny1 = Ny + 1u;
    let idx = k * (nx1 * Ny) + j * nx1 + i;
    // V_next = Vz [Nz, Ny+1, Nx+1], V_prev = Vy [Nz+1, Ny, Nx+1] — all accesses are in bounds.
    let vz_base = k * (nx1 * ny1) + j * nx1 + i;
    let dVz_dy = V_next[vz_base + nx1] - V_next[vz_base]; // @equation(5.3.7)
    let vy_stride_z = nx1 * Ny;
    let dVy_dz = V_prev[idx] - V_prev[idx + vy_stride_z]; // @equation(5.3.8)
    apply_cpml_current(idx, dVz_dy, dVy_dz, cpml_next[j], cpml_prev[k]); // @equation(5.4.4)
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_iy(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = _index.x;
    let j = _index.y;
    let k = _index.z;
    let Nx = params.size_x;
    let Ny = params.size_y;
    let Nz = params.size_z;

    if (i >= Nx || j > Ny || k >= Nz) { return; }

    let nx1 = Nx + 1u;
    let ny1 = Ny + 1u;
    let vx_stride_z = Nx * ny1;
    let idx = k * vx_stride_z + j * Nx + i;
    // V_next = Vx [Nz+1, Ny+1, Nx], V_prev = Vz [Nz, Ny+1, Nx+1] — all accesses are in bounds.
    let dVx_dz = V_next[idx + vx_stride_z] - V_next[idx]; // @equation(5.3.9)
    let vz_base = k * (nx1 * ny1) + j * nx1 + i;
    let dVz_dx = V_prev[vz_base] - V_prev[vz_base + 1u]; // @equation(5.3.10)
    apply_cpml_current(idx, dVx_dz, dVz_dx, cpml_next[k], cpml_prev[i]); // @equation(5.4.5)
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_iz(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = _index.x;
    let j = _index.y;
    let k = _index.z;
    let Nx = params.size_x;
    let Ny = params.size_y;
    let Nz = params.size_z;

    if (i >= Nx || j >= Ny || k > Nz) { return; }

    let nx1 = Nx + 1u;
    let ny1 = Ny + 1u;
    let idx = k * (Nx * Ny) + j * Nx + i;
    // V_next = Vy [Nz+1, Ny, Nx+1], V_prev = Vx [Nz+1, Ny+1, Nx] — all accesses are in bounds.
    let vy_base = k * (nx1 * Ny) + j * nx1 + i;
    let dVy_dx = V_next[vy_base + 1u] - V_next[vy_base]; // @equation(5.3.11)
    let vx_base = k * (Nx * ny1) + j * Nx + i;
    let dVx_dy = V_prev[vx_base] - V_prev[vx_base + Nx]; // @equation(5.3.12)
    apply_cpml_current(idx, dVy_dx, dVx_dy, cpml_next[i], cpml_prev[j]); // @equation(5.4.6)
}
