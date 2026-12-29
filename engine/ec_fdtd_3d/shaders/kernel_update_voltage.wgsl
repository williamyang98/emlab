// @bindings(wgpu) kernel_update_voltage
struct Params {
    size_x: u32,
    size_y: u32,
    size_z: u32,
    pec_boundary: u32,
    v_off_y: u32,
    v_off_z: u32,
    i_off_y: u32,
    i_off_z: u32,
    alpha_beta_off_y: u32,
    alpha_beta_off_z: u32,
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

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage,read_write> V: array<f32>;
@group(0) @binding(2) var<storage,read> I: array<f32>;
@group(0) @binding(3) var<storage,read> alpha_beta: array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> psi_v: array<f32>;
@group(0) @binding(5) var<storage,read> cpml_e: array<CpmlCoefficients>;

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

// Applies the CFS-CPML recursive convolution and EC-FDTD voltage update for a single
// edge component (see proofs/cpml.py and Section 5 of proofs/equations.tex).
// When outside the PML (inv_kappa = 1, b = 0, a = 0), this reduces identically to @equation(3.4.1)–@equation(3.4.3).
fn apply_cpml_voltage(
    v_idx: u32,
    alpha_beta_idx: u32,
    d_next: f32,
    d_prev: f32,
    c_next: CpmlCoefficients,
    c_prev: CpmlCoefficients,
    psi_next_idx: u32,
    psi_prev_idx: u32,
) {
    var psi_next = 0.0;
    var psi_prev = 0.0;

    // @equation(5.3.13), @equation(5.3.15), @equation(5.3.17)
    if (c_next.a != 0.0) {
        psi_next = c_next.b * psi_v[psi_next_idx] + c_next.a * d_next;
        psi_v[psi_next_idx] = psi_next;
    }
    // @equation(5.3.14), @equation(5.3.16), @equation(5.3.18)
    if (c_prev.a != 0.0) {
        psi_prev = c_prev.b * psi_v[psi_prev_idx] + c_prev.a * d_prev;
        psi_v[psi_prev_idx] = psi_prev;
    }

    // Stretched current loop sum: @equation(5.3.25), @equation(5.3.26), @equation(5.3.27)
    let cI = d_next * c_next.inv_kappa + d_prev * c_prev.inv_kappa + psi_next + psi_prev;
    // In update_edge_without_loss.wgsl or update_edge_with_loss.wgsl, which is added to this file
    update_edge(v_idx, alpha_beta_idx, cI);
}

@compute
@workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn update_v(@builtin(global_invocation_id) _index: vec3<u32>) {
    let i = _index.x;
    let j = _index.y;
    let k = _index.z;
    let Nx = params.size_x;
    let Ny = params.size_y;
    let Nz = params.size_z;

    if (i > Nx || j > Ny || k > Nz) { return; }

    let nx1 = Nx + 1u;
    let ny1 = Ny + 1u;
    let ix_stride_z = nx1 * Ny;
    let iy_stride_z = Nx * ny1;
    let iz_stride_z = Nx * Ny;
    let vz_stride_z = nx1 * ny1;

    let cx = cpml_e[i];
    let cy = cpml_e[params.cpml_off_y + j];
    let cz = cpml_e[params.cpml_off_z + k];

    if (i > 0u && i < Nx && j > 0u && j < Ny && k > 0u && k < Nz) {
        let idx_vx = k * iy_stride_z + j * Nx + i;
        let idx_vy_local = k * ix_stride_z + j * nx1 + i;
        let idx_vz_local = k * vz_stride_z + j * nx1 + i;

        let idx_ix = idx_vy_local;
        let idx_iy = params.i_off_y + idx_vx;
        let idx_iz = params.i_off_z + k * iz_stride_z + j * Nx + i;

        // Load center face currents once and reuse across both curl components.
        let ix0 = I[idx_ix];
        let iy0 = I[idx_iy];
        let iz0 = I[idx_iz];

        let dIz_dy = iz0 - I[idx_iz - Nx];             // @equation(5.3.1)
        let dIy_dz = I[idx_iy - iy_stride_z] - iy0;    // @equation(5.3.2)
        apply_cpml_voltage(idx_vx, idx_vx, dIz_dy, dIy_dz, cy, cz,
            psi_index_y(params.psi_off_x.x, i, cy.layer, k, Nx),
            psi_index_z(params.psi_off_x.y, i, j, cz.layer, Nx, ny1)); // @equation(5.4.1)

        let dIx_dz = ix0 - I[idx_ix - ix_stride_z];    // @equation(5.3.3)
        let dIz_dx = I[idx_iz - 1u] - iz0;             // @equation(5.3.4)
        apply_cpml_voltage(params.v_off_y + idx_vy_local, params.alpha_beta_off_y + idx_vy_local, dIx_dz, dIz_dx, cz, cx,
            psi_index_z(params.psi_off_y.x, i, j, cz.layer, nx1, Ny),
            psi_index_x(params.psi_off_y.y, cx.layer, j, k, Ny)); // @equation(5.4.2)

        let dIy_dx = iy0 - I[idx_iy - 1u];             // @equation(5.3.5)
        let dIx_dy = I[idx_ix - nx1] - ix0;            // @equation(5.3.6)
        apply_cpml_voltage(params.v_off_z + idx_vz_local, params.alpha_beta_off_z + idx_vz_local, dIy_dx, dIx_dy, cx, cy,
            psi_index_x(params.psi_off_z.x, cx.layer, j, k, ny1),
            psi_index_y(params.psi_off_z.y, i, cy.layer, k, nx1)); // @equation(5.4.3)
        return;
    }

    // Boundary faces (i == 0|Nx || j == 0|Ny || k == 0|Nz).
    if (i < Nx) {
        let idx_vx = k * iy_stride_z + j * Nx + i;
        let on_bdy = j == 0u || j == Ny || k == 0u || k == Nz;
        if (params.pec_boundary != 0u && on_bdy) {
            V[idx_vx] = 0.0;
        } else {
            let iz_base = params.i_off_z + k * iz_stride_z + j * Nx + i;
            let iy_base = params.i_off_y + idx_vx;
            var iz_hi = 0.0;
            var iz_lo = 0.0;
            if (j < Ny) { iz_hi = I[iz_base]; }
            if (j > 0u) { iz_lo = I[iz_base - Nx]; }
            var iy_hi = 0.0;
            var iy_lo = 0.0;
            if (k < Nz) { iy_hi = I[iy_base]; }
            if (k > 0u) { iy_lo = I[iy_base - iy_stride_z]; }
            apply_cpml_voltage(idx_vx, idx_vx, iz_hi - iz_lo, iy_lo - iy_hi, cy, cz,
                psi_index_y(params.psi_off_x.x, i, cy.layer, k, Nx),
                psi_index_z(params.psi_off_x.y, i, j, cz.layer, Nx, ny1));
        }
    }

    if (j < Ny) {
        let idx_vy_local = k * ix_stride_z + j * nx1 + i;
        let v_idx = params.v_off_y + idx_vy_local;
        let on_bdy = i == 0u || i == Nx || k == 0u || k == Nz;
        if (params.pec_boundary != 0u && on_bdy) {
            V[v_idx] = 0.0;
        } else {
            let iz_base = params.i_off_z + k * iz_stride_z + j * Nx + i;
            var ix_hi = 0.0;
            var ix_lo = 0.0;
            if (k < Nz) { ix_hi = I[idx_vy_local]; }
            if (k > 0u) { ix_lo = I[idx_vy_local - ix_stride_z]; }
            var iz_hi = 0.0;
            var iz_lo = 0.0;
            if (i < Nx) { iz_hi = I[iz_base]; }
            if (i > 0u) { iz_lo = I[iz_base - 1u]; }
            apply_cpml_voltage(v_idx, params.alpha_beta_off_y + idx_vy_local, ix_hi - ix_lo, iz_lo - iz_hi, cz, cx,
                psi_index_z(params.psi_off_y.x, i, j, cz.layer, nx1, Ny),
                psi_index_x(params.psi_off_y.y, cx.layer, j, k, Ny));
        }
    }

    if (k < Nz) {
        let idx_vz_local = k * vz_stride_z + j * nx1 + i;
        let v_idx = params.v_off_z + idx_vz_local;
        let on_bdy = i == 0u || i == Nx || j == 0u || j == Ny;
        if (params.pec_boundary != 0u && on_bdy) {
            V[v_idx] = 0.0;
        } else {
            let iy_base = params.i_off_y + k * iy_stride_z + j * Nx + i;
            let ix_base = k * ix_stride_z + j * nx1 + i;
            var iy_hi = 0.0;
            var iy_lo = 0.0;
            if (i < Nx) { iy_hi = I[iy_base]; }
            if (i > 0u) { iy_lo = I[iy_base - 1u]; }
            var ix_hi = 0.0;
            var ix_lo = 0.0;
            if (j < Ny) { ix_hi = I[ix_base]; }
            if (j > 0u) { ix_lo = I[ix_base - nx1]; }
            apply_cpml_voltage(v_idx, params.alpha_beta_off_z + idx_vz_local, iy_hi - iy_lo, ix_lo - ix_hi, cx, cy,
                psi_index_x(params.psi_off_z.x, cx.layer, j, k, ny1),
                psi_index_y(params.psi_off_z.y, i, cy.layer, k, nx1));
        }
    }
}
