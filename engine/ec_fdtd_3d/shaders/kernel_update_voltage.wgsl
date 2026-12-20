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

override workgroup_size_x = 32;
override workgroup_size_y = 8;
override workgroup_size_z = 1;

// Applies the CFS-CPML recursive convolution and EC-FDTD voltage update for a single
// edge component (see proofs/cpml.py and Section 5 of proofs/equations.tex).
// When outside the PML (inv_kappa = 1, b = 0, a = 0), this reduces identically to @equation(3.4.1)–@equation(3.4.3).
fn apply_cpml_voltage(
    idx: u32,
    d_next: f32,
    d_prev: f32,
    c_next: CpmlCoefficients,
    c_prev: CpmlCoefficients,
) {
    var psi_next = 0.0;
    var psi_prev = 0.0;

    if (c_next.a != 0.0 || c_prev.a != 0.0) {
        var psi = psi_v[idx];
        // @equation(5.3.13), @equation(5.3.15), @equation(5.3.17)
        if (c_next.a != 0.0) {
            psi_next = c_next.b * psi.next + c_next.a * d_next;
            psi.next = psi_next;
        }
        // @equation(5.3.14), @equation(5.3.16), @equation(5.3.18)
        if (c_prev.a != 0.0) {
            psi_prev = c_prev.b * psi.prev + c_prev.a * d_prev;
            psi.prev = psi_prev;
        }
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
    let i = _index.x;
    let j = _index.y;
    let k = _index.z;
    let Nx = params.size_x;
    let Ny = params.size_y;
    let Nz = params.size_z;

    if (i >= Nx || j > Ny || k > Nz) { return; }

    let ny1 = Ny + 1u;
    let iy_stride_z = Nx * ny1;
    let idx = k * iy_stride_z + j * Nx + i;
    let on_bdy = j == 0u || j == Ny || k == 0u || k == Nz;
    if (params.pec_boundary != 0u && on_bdy) {
        V[idx] = 0.0;
        return;
    }

    // I_next = Iz [Nz+1, Ny, Nx], I_prev = Iy [Nz, Ny+1, Nx]
    let iz_base = k * (Nx * Ny) + j * Nx + i;
    var dIz_dy: f32;
    var dIy_dz: f32;
    if (!on_bdy) {
        dIz_dy = I_next[iz_base] - I_next[iz_base - Nx]; // @equation(5.3.1)
        dIy_dz = I_prev[idx - iy_stride_z] - I_prev[idx]; // @equation(5.3.2)
    } else {
        var iz_hi = 0.0;
        var iz_lo = 0.0;
        if (j < Ny) { iz_hi = I_next[iz_base]; }
        if (j > 0u) { iz_lo = I_next[iz_base - Nx]; }
        dIz_dy = iz_hi - iz_lo;
        var iy_hi = 0.0;
        var iy_lo = 0.0;
        if (k < Nz) { iy_hi = I_prev[idx]; }
        if (k > 0u) { iy_lo = I_prev[idx - iy_stride_z]; }
        dIy_dz = iy_lo - iy_hi;
    }
    apply_cpml_voltage(idx, dIz_dy, dIy_dz, cpml_next[j], cpml_prev[k]); // @equation(5.4.1)
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_vy(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = _index.x;
    let j = _index.y;
    let k = _index.z;
    let Nx = params.size_x;
    let Ny = params.size_y;
    let Nz = params.size_z;

    if (i > Nx || j >= Ny || k > Nz) { return; }

    let nx1 = Nx + 1u;
    let ix_stride_z = nx1 * Ny;
    let idx = k * ix_stride_z + j * nx1 + i;
    let on_bdy = i == 0u || i == Nx || k == 0u || k == Nz;
    if (params.pec_boundary != 0u && on_bdy) {
        V[idx] = 0.0;
        return;
    }

    // I_next = Ix [Nz, Ny, Nx+1], I_prev = Iz [Nz+1, Ny, Nx]
    let iz_base = k * (Nx * Ny) + j * Nx + i;
    var dIx_dz: f32;
    var dIz_dx: f32;
    if (!on_bdy) {
        dIx_dz = I_next[idx] - I_next[idx - ix_stride_z]; // @equation(5.3.3)
        dIz_dx = I_prev[iz_base - 1u] - I_prev[iz_base]; // @equation(5.3.4)
    } else {
        var ix_hi = 0.0;
        var ix_lo = 0.0;
        if (k < Nz) { ix_hi = I_next[idx]; }
        if (k > 0u) { ix_lo = I_next[idx - ix_stride_z]; }
        dIx_dz = ix_hi - ix_lo;
        var iz_hi = 0.0;
        var iz_lo = 0.0;
        if (i < Nx) { iz_hi = I_prev[iz_base]; }
        if (i > 0u) { iz_lo = I_prev[iz_base - 1u]; }
        dIz_dx = iz_lo - iz_hi;
    }
    apply_cpml_voltage(idx, dIx_dz, dIz_dx, cpml_next[k], cpml_prev[i]); // @equation(5.4.2)
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_vz(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = _index.x;
    let j = _index.y;
    let k = _index.z;
    let Nx = params.size_x;
    let Ny = params.size_y;
    let Nz = params.size_z;

    if (i > Nx || j > Ny || k >= Nz) { return; }

    let nx1 = Nx + 1u;
    let ny1 = Ny + 1u;
    let idx = k * (nx1 * ny1) + j * nx1 + i;
    let on_bdy = i == 0u || i == Nx || j == 0u || j == Ny;
    if (params.pec_boundary != 0u && on_bdy) {
        V[idx] = 0.0;
        return;
    }

    // I_next = Iy [Nz, Ny+1, Nx], I_prev = Ix [Nz, Ny, Nx+1]
    let iy_base = k * (Nx * ny1) + j * Nx + i;
    let ix_base = k * (nx1 * Ny) + j * nx1 + i;
    var dIy_dx: f32;
    var dIx_dy: f32;
    if (!on_bdy) {
        dIy_dx = I_next[iy_base] - I_next[iy_base - 1u]; // @equation(5.3.5)
        dIx_dy = I_prev[ix_base - nx1] - I_prev[ix_base]; // @equation(5.3.6)
    } else {
        var iy_hi = 0.0;
        var iy_lo = 0.0;
        if (i < Nx) { iy_hi = I_next[iy_base]; }
        if (i > 0u) { iy_lo = I_next[iy_base - 1u]; }
        dIy_dx = iy_hi - iy_lo;
        var ix_hi = 0.0;
        var ix_lo = 0.0;
        if (j < Ny) { ix_hi = I_prev[ix_base]; }
        if (j > 0u) { ix_lo = I_prev[ix_base - nx1]; }
        dIx_dy = ix_lo - ix_hi;
    }
    apply_cpml_voltage(idx, dIy_dx, dIx_dy, cpml_next[i], cpml_prev[j]); // @equation(5.4.3)
}
