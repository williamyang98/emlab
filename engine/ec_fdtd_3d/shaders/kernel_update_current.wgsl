// @bindings(wgpu) kernel_update_current
struct Params {
    size_x: u32,
    size_y: u32,
    size_z: u32,
    _pad_0: u32,
    i_off_y: u32,
    i_off_z: u32,
    v_off_y: u32,
    v_off_z: u32,
    cpml_off_y: u32,
    cpml_off_z: u32,
    psi_layers: vec2<u32>, // Of the boundary, along x and y
    psi_off_x: vec2<u32>,  // The two blocks of each component
    psi_off_y: vec2<u32>,
    psi_off_z: vec2<u32>,
}

struct CpmlCoefficients {
    inv_kappa: f32,
    b: f32,
    a: f32,
    layer: u32, // Among those of the boundary, along the axis
}

// phi of a whole face is `normal` along its normal, times `across` along the other two axes.
// @equation(3.3.16), @equation(3.3.17), @equation(3.3.18)
struct PhiFactors {
    across: f32, // Of the cell
    normal: f32, // Of the line
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage,read_write> I: array<f32>;
@group(0) @binding(2) var<storage,read> V: array<f32>;
@group(0) @binding(3) var<storage,read> phi_axes: array<PhiFactors>; // x || y || z
@group(0) @binding(4) var<storage,read_write> psi_i: array<f32>;
@group(0) @binding(5) var<storage,read> cpml_m: array<CpmlCoefficients>;

override workgroup_size_x = 32;
override workgroup_size_y = 8;
override workgroup_size_z = 1;

// A component has a block of memory for each of the two axes across it. It is as large as the component, but only has the
// layers of the boundary along its axis. Elsewhere the index is of no use, and isn't used.
fn psi_index_x(base: u32, layer: u32, j: u32, k: u32, ny: u32) -> u32 {
    return base + (k * ny + j) * params.psi_layers.x + layer;
}

fn psi_index_y(base: u32, i: u32, layer: u32, k: u32, nx: u32) -> u32 {
    return base + (k * params.psi_layers.y + layer) * nx + i;
}

fn psi_index_z(base: u32, i: u32, j: u32, layer: u32, nx: u32, ny: u32) -> u32 {
    return base + (layer * ny + j) * nx + i;
}

// Applies the CFS-CPML recursive convolution and EC-FDTD current update for a single
// face component (see proofs/cpml.py and Section 5 of proofs/equations.tex).
// When outside the PML (inv_kappa = 1, b = 0, a = 0), this reduces identically to @equation(3.4.4)–@equation(3.4.6).
fn apply_cpml_current(
    i_idx: u32,
    whole_phi: f32,
    d_next: f32,
    d_prev: f32,
    c_next: CpmlCoefficients,
    c_prev: CpmlCoefficients,
    psi_next_idx: u32,
    psi_prev_idx: u32,
) {
    var psi_next = 0.0;
    var psi_prev = 0.0;

    // @equation(5.3.19), @equation(5.3.21), @equation(5.3.23)
    if (c_next.a != 0.0) {
        psi_next = c_next.b * psi_i[psi_next_idx] + c_next.a * d_next;
        psi_i[psi_next_idx] = psi_next;
    }
    // @equation(5.3.20), @equation(5.3.22), @equation(5.3.24)
    if (c_prev.a != 0.0) {
        psi_prev = c_prev.b * psi_i[psi_prev_idx] + c_prev.a * d_prev;
        psi_i[psi_prev_idx] = psi_prev;
    }

    // Stretched voltage loop sum: @equation(5.3.28), @equation(5.3.29), @equation(5.3.30)
    let cV = d_next * c_next.inv_kappa + d_prev * c_prev.inv_kappa + psi_next + psi_prev;
    // @equation(5.4.4), @equation(5.4.5), @equation(5.4.6)
    // phi_of_face is in stored_phi.wgsl or no_stored_phi.wgsl, which is added to this file
    I[i_idx] = I[i_idx] + phi_of_face(i_idx, whole_phi) * cV;
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_i(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = _index.x;
    let j = _index.y;
    let k = _index.z;
    let Nx = params.size_x;
    let Ny = params.size_y;
    let Nz = params.size_z;

    if (i > Nx || j > Ny || k > Nz) { return; }

    let nx1 = Nx + 1u;
    let ny1 = Ny + 1u;
    let vy_stride_z = nx1 * Ny;
    let vx_stride_z = Nx * ny1;
    let vz_stride_z = nx1 * ny1;
    let iz_stride_z = Nx * Ny;

    let cx = cpml_m[i];
    let cy = cpml_m[params.cpml_off_y + j];
    let cz = cpml_m[params.cpml_off_z + k];

    // phi is multiplied where it is used: doing it once here made this pass 7 % slower
    let fx = phi_axes[i];
    let fy = phi_axes[nx1 + j];
    let fz = phi_axes[nx1 + ny1 + k];

    if (i < Nx && j < Ny && k < Nz) {
        let idx_ix = k * vy_stride_z + j * nx1 + i;
        let idx_iy_local = k * vx_stride_z + j * Nx + i;
        let idx_iz_local = k * iz_stride_z + j * Nx + i;

        let idx_vx = idx_iy_local;
        let idx_vy = params.v_off_y + idx_ix;
        let idx_vz = params.v_off_z + k * vz_stride_z + j * nx1 + i;

        // Load center edge voltages once and reuse across both curl components.
        let vx0 = V[idx_vx];
        let vy0 = V[idx_vy];
        let vz0 = V[idx_vz];

        let dVz_dy = V[idx_vz + nx1] - vz0;            // @equation(5.3.7)
        let dVy_dz = vy0 - V[idx_vy + vy_stride_z];    // @equation(5.3.8)
        apply_cpml_current(idx_ix, fx.normal * (fy.across * fz.across), dVz_dy, dVy_dz, cy, cz,
            psi_index_y(params.psi_off_x.x, i, cy.layer, k, nx1),
            psi_index_z(params.psi_off_x.y, i, j, cz.layer, nx1, Ny)); // @equation(5.4.4)

        let dVx_dz = V[idx_vx + vx_stride_z] - vx0;    // @equation(5.3.9)
        let dVz_dx = vz0 - V[idx_vz + 1u];             // @equation(5.3.10)
        apply_cpml_current(params.i_off_y + idx_iy_local, fy.normal * (fx.across * fz.across), dVx_dz, dVz_dx, cz, cx,
            psi_index_z(params.psi_off_y.x, i, j, cz.layer, Nx, ny1),
            psi_index_x(params.psi_off_y.y, cx.layer, j, k, ny1)); // @equation(5.4.5)

        let dVy_dx = V[idx_vy + 1u] - vy0;             // @equation(5.3.11)
        let dVx_dy = vx0 - V[idx_vx + Nx];             // @equation(5.3.12)
        apply_cpml_current(params.i_off_z + idx_iz_local, fz.normal * (fx.across * fy.across), dVy_dx, dVx_dy, cx, cy,
            psi_index_x(params.psi_off_z.x, cx.layer, j, k, Ny),
            psi_index_y(params.psi_off_z.y, i, cy.layer, k, Nx)); // @equation(5.4.6)
        return;
    }

    // Upper boundary faces (i == Nx, j == Ny, or k == Nz).
    if (j < Ny && k < Nz) {
        let idx_ix = k * vy_stride_z + j * nx1 + i;
        let idx_vz = params.v_off_z + k * vz_stride_z + j * nx1 + i;
        let idx_vy = params.v_off_y + idx_ix;
        let dVz_dy = V[idx_vz + nx1] - V[idx_vz];
        let dVy_dz = V[idx_vy] - V[idx_vy + vy_stride_z];
        apply_cpml_current(idx_ix, fx.normal * (fy.across * fz.across), dVz_dy, dVy_dz, cy, cz,
            psi_index_y(params.psi_off_x.x, i, cy.layer, k, nx1),
            psi_index_z(params.psi_off_x.y, i, j, cz.layer, nx1, Ny));
    }

    if (i < Nx && k < Nz) {
        let idx_iy_local = k * vx_stride_z + j * Nx + i;
        let idx_vz = params.v_off_z + k * vz_stride_z + j * nx1 + i;
        let dVx_dz = V[idx_iy_local + vx_stride_z] - V[idx_iy_local];
        let dVz_dx = V[idx_vz] - V[idx_vz + 1u];
        apply_cpml_current(params.i_off_y + idx_iy_local, fy.normal * (fx.across * fz.across), dVx_dz, dVz_dx, cz, cx,
            psi_index_z(params.psi_off_y.x, i, j, cz.layer, Nx, ny1),
            psi_index_x(params.psi_off_y.y, cx.layer, j, k, ny1));
    }

    if (i < Nx && j < Ny) {
        let idx_iz_local = k * iz_stride_z + j * Nx + i;
        let idx_vy = params.v_off_y + k * vy_stride_z + j * nx1 + i;
        let idx_vx = k * vx_stride_z + j * Nx + i;
        let dVy_dx = V[idx_vy + 1u] - V[idx_vy];
        let dVx_dy = V[idx_vx] - V[idx_vx + Nx];
        apply_cpml_current(params.i_off_z + idx_iz_local, fz.normal * (fx.across * fy.across), dVy_dx, dVx_dy, cx, cy,
            psi_index_x(params.psi_off_z.x, cx.layer, j, k, Ny),
            psi_index_y(params.psi_off_z.y, i, cy.layer, k, Nx));
    }
}
