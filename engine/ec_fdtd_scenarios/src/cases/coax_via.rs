//! A coaxial via: a 50 Ω microstrip on the top layer of a 4-layer FR-4 board drops through a
//! via to a 50 Ω microstrip on the bottom layer. Through the core, a ring of ground stitching
//! vias between the two inner ground planes turns the via into a coaxial line of controlled
//! impedance. Both microstrips end in 50 Ω lumped ports; port 1 drives the line.
//!
//! ```text
//!   L1 ═══════════════╗■                      port 1 ─ top microstrip ─ pad
//!   L2 ────────────── ║ ──────────────        ground (antipad around the via)
//!          ┃  core   ║  ┃                     stitching vias ┃ around the barrel ║
//!   L3 ────────────── ║ ──────────────        ground (antipad around the via)
//!   L4                ■╚═══════════════       pad ─ bottom microstrip ─ port 2
//! ```
//!
//! The scenario reads three things:
//!
//! - **The via's impedance**, from two `(V, I)` planes inside the core (barrel-to-stitching-via
//!   voltage, current around the barrel). For a uniform line `Z0^2 = (V1^2 - V2^2) / (I1^2 - I2^2)`
//!   whatever terminates it, so this isolates the coaxial section. It is compared with a 2D
//!   quasi-static solve of the cage's cross-section ([`coax_cage_impedance_2d`]) and with the
//!   closed-form approximation ([`coax_cage_impedance`]).
//! - **A reflectometer (TDR) trace** from port 1: the impedance a step sees along the path,
//!   with the predicted round-trip time of every transition (port, pad, coaxial section, pad,
//!   port) marked, so each mismatch can be placed.
//! - **`S11` and `S21`** of the whole transition, referenced to the 50 Ω ports.
//!
//! The round barrel and stitching vias are drawn on a rectilinear grid as staircases, so the
//! via's impedance depends on the cell size. Each [`CoaxViaSpec::SWEEP_M`] resolution is its own
//! scenario; [`coax_via_checks`] compares them.

use std::f64::consts::PI;
use std::sync::Mutex;

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, LumpedPortHandle, Material, Measure, MeshReport, Mesher, PortId,
    ProbeId, ScaledProbe, Shape, ShapeId,
    cpml::PmlConfig,
    probes::ProbeHandle,
    runner::{DiscreteScene, SourceHandle},
    simulation::Simulation,
};
use gpu_common::{GpuStream, primitives::Axis3D};

use crate::{
    CompiledScene,
    family::{Cx, Expect, LiveRun, Pending, ScenarioFamily, Variant},
    line_mesh::LINE_CELLS_PER_WAVELENGTH,
    materials::substrate,
    report::{InfoRow, MetricCheck, PlotData, PlotSeries},
    rf_math::{
        C0_SI, Complex64, MicrostripAnalytics, coax_cage_impedance, coax_cage_impedance_2d,
        compute_port_spectrum, median, microstrip_hammerstad_jensen, microstrip_width_for_z0,
        recommended_gaussian_pulse, rfft_real, rfftfreq, tdr_step_impedance,
    },
};

/// The four barrel-to-stitching-via voltage paths on each measurement plane: along `axis`, out
/// from the barrel (`+1`) or in towards it (`-1`, so the probe reads the voltage negated). The
/// microstrips feed the via from one side, so near the ground planes the field round the barrel
/// is lopsided; the four-way average cancels the first three azimuthal harmonics of that.
pub const VOLTAGE_PATHS: [(Axis3D, f64); 4] = [
    (Axis3D::X, 1.0),
    (Axis3D::Y, 1.0),
    (Axis3D::X, -1.0),
    (Axis3D::Y, -1.0),
];

/// Weight on each record's last quarter: a cosine taper to zero, so what still rings at the
/// end of the run (the core's parallel-plate resonance) does not leak across the spectrum.
fn tail_taper(n: usize) -> impl Fn(usize) -> f64 {
    let start = n - n / 4;
    let len = (n - start).max(1) as f64;
    move |k| {
        if k < start {
            1.0
        } else {
            0.5 * (1.0 + (PI * (k - start) as f64 / len).cos())
        }
    }
}

/// One mesh of the fixed coaxial-via board: `resolution_m` cells at the via, the traces and the
/// ports.
#[derive(Clone, Debug, PartialEq)]
pub struct CoaxViaSpec {
    /// Largest cell across the via, the traces and the ports (in `x` and `y`), and through the
    /// outer layers (in `z`, but no finer than [`Self::MIN_Z_STEP_M`]).
    pub resolution_m: f64,
}

impl Default for CoaxViaSpec {
    fn default() -> Self {
        Self::new(Self::SWEEP_M[2])
    }
}

/// The declared board and the ids of what the scenario drives and reads.
pub struct CoaxViaGeometry {
    pub scene: ContinuousScene,
    /// The driven port at the start of the top microstrip.
    pub port1: PortId,
    /// The matched port at the end of the bottom microstrip.
    pub port2: PortId,
    /// The round pads on the top and bottom layers.
    pub pads: [ShapeId; 2],
    /// Barrel-to-stitching-via voltages on the two planes in the core, along
    /// [`VOLTAGE_PATHS`].
    pub coax_v: [[ProbeId; 4]; 2],
    /// Current around the barrel on the same two planes.
    pub coax_i: [ProbeId; 2],
}

impl CoaxViaSpec {
    pub const EPSILON_R: f32 = 4.4;
    /// Dielectric between each outer layer and its ground plane.
    pub const PREPREG_M: f64 = 0.4e-3;
    /// Dielectric between the two ground planes: the coaxial section's length.
    pub const CORE_M: f64 = 3.2e-3;
    pub const BARREL_RADIUS_M: f64 = 0.2e-3;
    /// Diameter of the round pad where the via meets each microstrip.
    pub const PAD_DIAMETER_M: f64 = 0.8e-3;
    /// Copper thickness of each pad (about 1.4 oz), on meshes that can hold it; see
    /// [`Self::pad_thickness_m`].
    pub const PAD_THICKNESS_M: f64 = 0.05e-3;
    /// Radius of the clearance cut in both ground planes around the barrel.
    pub const ANTIPAD_RADIUS_M: f64 = 0.7e-3;
    /// Radius of the circle the stitching vias' centres sit on.
    pub const CAGE_RADIUS_M: f64 = 1.15e-3;
    pub const ROD_RADIUS_M: f64 = 0.15e-3;
    pub const RODS: usize = 8;
    pub const PORT1_X_M: f64 = 1.0e-3;
    pub const VIA_X_M: f64 = 8.0e-3;
    pub const PORT2_X_M: f64 = 15.0e-3;
    pub const BOARD_X_M: f64 = 16.0e-3;
    pub const BOARD_Y_M: f64 = 7.0e-3;
    /// Air above the top layer and below the bottom layer.
    pub const AIR_M: f64 = 2.0e-3;
    pub const PORT_OHMS: f64 = 50.0;
    pub const F_MAX_HZ: f64 = 40e9;
    /// Simulated time: the pulse, a round trip to port 2 and back, and the ring-down.
    pub const DURATION_S: f64 = 0.8e-9;
    /// The finest `z` step: the via is uniform along `z`, so only the microstrips and pads need
    /// fine `z` cells, and 8 across the prepreg is plenty.
    pub const MIN_Z_STEP_M: f64 = 0.05e-3;
    /// The resolutions the "9. Coaxial Via" scenarios run: 2, 4, 8 and 16 cells across the
    /// barrel.
    pub const SWEEP_M: [f64; 4] = [0.2e-3, 0.1e-3, 0.05e-3, 0.025e-3];

    pub fn new(resolution_m: f64) -> Self {
        Self { resolution_m }
    }

    /// e.g. "0.050 mm (8 cells across the barrel)".
    pub fn label(&self) -> String {
        format!(
            "{:.3} mm ({:.0} cells across the barrel)",
            self.resolution_m * 1e3,
            self.cells_across_barrel()
        )
    }

    pub fn cells_across_barrel(&self) -> f64 {
        2.0 * Self::BARREL_RADIUS_M / self.resolution_m
    }

    fn z_step_m(&self) -> f64 {
        self.resolution_m.max(Self::MIN_Z_STEP_M)
    }

    /// Thickness of the pads on this mesh. A pad is a solid cylinder, so it needs a whole cell
    /// across its thickness to exist at all, and thinner than the `z` cells there it would put
    /// sliver cells (and the time step that goes with them) into the coarse meshes. So it is
    /// [`Self::PAD_THICKNESS_M`] or one `z` cell, whichever is thicker: copper-thin on the two
    /// finest meshes, one cell thick on the coarser ones.
    pub fn pad_thickness_m(&self) -> f64 {
        Self::PAD_THICKNESS_M.max(self.z_step_m())
    }

    /// `z` of the four copper layers, bottom to top: `[L4, L3, L2, L1]`.
    pub fn layers_z() -> [f64; 4] {
        let (h, c) = (Self::PREPREG_M, Self::CORE_M);
        [0.0, h, h + c, 2.0 * h + c]
    }

    /// The coaxial section's two measurement planes, a quarter of the core in from each ground.
    pub fn coax_planes_z() -> [f64; 2] {
        let [_, l3, _, _] = Self::layers_z();
        [l3 + 0.25 * Self::CORE_M, l3 + 0.75 * Self::CORE_M]
    }

    pub fn via_centre() -> (f64, f64) {
        (Self::VIA_X_M, 0.5 * Self::BOARD_Y_M)
    }

    /// Cutoff of the first higher parallel-plate mode between the two ground planes, where the
    /// plane spacing is half a wavelength: `c / (2 h_core sqrt(epsilon_r))`. Near it, energy
    /// leaking out between the stitching vias into the core can no longer travel away, so the
    /// board rings there and `|S21|` dips; the via's impedance is read below it.
    pub fn core_cutoff_hz() -> f64 {
        C0_SI / (2.0 * Self::CORE_M * f64::from(Self::EPSILON_R).sqrt())
    }

    /// The width that makes both microstrips 50 Ω by Hammerstad-Jensen.
    pub fn trace_width_m() -> f64 {
        microstrip_width_for_z0(
            Self::PORT_OHMS,
            Self::PREPREG_M,
            f64::from(Self::EPSILON_R),
            0.0,
        )
        .expect("50 ohm is reachable on the prepreg")
    }

    /// Hammerstad-Jensen parameters of both microstrips.
    pub fn microstrip() -> MicrostripAnalytics {
        microstrip_hammerstad_jensen(
            Self::trace_width_m(),
            Self::PREPREG_M,
            f64::from(Self::EPSILON_R),
            0.0,
        )
        .expect("valid microstrip")
    }

    /// The coaxial section's impedance by the 2D quasi-static solve of its cross-section.
    pub fn coax_z0_2d() -> f64 {
        coax_cage_impedance_2d(
            Self::BARREL_RADIUS_M,
            Self::CAGE_RADIUS_M,
            Self::ROD_RADIUS_M,
            Self::RODS,
            f64::from(Self::EPSILON_R),
            64,
        )
        .expect("valid cage")
    }

    /// The coaxial section's impedance by the closed-form approximation.
    pub fn coax_z0_closed_form() -> f64 {
        coax_cage_impedance(
            Self::BARREL_RADIUS_M,
            Self::CAGE_RADIUS_M,
            Self::ROD_RADIUS_M,
            Self::RODS,
            f64::from(Self::EPSILON_R),
        )
        .expect("valid cage")
    }

    /// Allowed error of the via's impedance against the 2D solve. A cell is metal when its
    /// centre is inside a cylinder, so the barrel and stitching vias are staircases that act a
    /// little fatter than the circles they stand for, and the via reads low, by about 10%, 5%,
    /// 4% and 3% at 2, 4, 8 and 16 cells across the barrel.
    pub fn coax_z0_tolerance(&self) -> f64 {
        let cells = self.cells_across_barrel();
        if cells >= 16.0 {
            0.04
        } else if cells >= 8.0 {
            0.06
        } else if cells >= 4.0 {
            0.08
        } else {
            0.15
        }
    }

    /// Allowed error of the microstrips' TDR level against Hammerstad-Jensen: the fringing
    /// fields need a few cells across the prepreg and the trace.
    pub fn microstrip_tolerance(&self) -> f64 {
        let cells = Self::PREPREG_M / self.z_step_m();
        if cells >= 8.0 {
            0.05
        } else if cells >= 4.0 {
            0.08
        } else {
            0.12
        }
    }

    /// The board in metres: an FR-4 stack, two ground planes with antipads, both microstrips
    /// with their pads, the barrel from the top layer to the bottom one, the stitching vias
    /// between the ground planes, both ports and the coaxial section's probes.
    pub fn geometry(&self) -> CoaxViaGeometry {
        let [l4, l3, l2, l1] = Self::layers_z();
        let (bx, by) = (Self::BOARD_X_M, Self::BOARD_Y_M);
        let (vx, yc) = Self::via_centre();
        let w = Self::trace_width_m();
        let (y0, y1) = (yc - 0.5 * w, yc + 0.5 * w);
        let mut scene = ContinuousScene::new();

        let id = scene.add(
            substrate(Self::EPSILON_R),
            Shape::cuboid([0.0, 0.0, l4], [bx, by, l1]),
        );
        scene.label(id, "substrate");
        for (z, name) in [(l3, "ground_l3"), (l2, "ground_l2")] {
            let id = scene.add(Material::pec(), Shape::sheet_xy(z, (0.0, bx), (0.0, by)));
            scene.label(id, name);
            // A solid straddling the plane carves the sheet; it reaches the outer layer's plane
            // exactly, so it leaves the trace and pad there alone.
            let id = scene.remove_from(
                Material::pec(),
                Shape::cylinder(
                    Axis3D::Z,
                    [vx, yc, z],
                    Self::ANTIPAD_RADIUS_M,
                    2.0 * Self::PREPREG_M,
                ),
            );
            scene.label(id, format!("antipad_{name}"));
        }

        let top = scene.add(
            Material::pec(),
            Shape::sheet_xy(l1, (Self::PORT1_X_M, vx), (y0, y1)),
        );
        scene.label(top, "trace_top");
        let bottom = scene.add(
            Material::pec(),
            Shape::sheet_xy(l4, (vx, Self::PORT2_X_M), (y0, y1)),
        );
        scene.label(bottom, "trace_bottom");
        // Round pads: thin solid cylinders sitting on the outside of each trace, so the trace's
        // sheet is the pad's inner face.
        let t = self.pad_thickness_m();
        let pads = [(l1 + 0.5 * t, "pad_top"), (l4 - 0.5 * t, "pad_bottom")].map(|(z, name)| {
            let id = scene.add(
                Material::pec(),
                Shape::cylinder(Axis3D::Z, [vx, yc, z], 0.5 * Self::PAD_DIAMETER_M, t),
            );
            scene.label(id, name);
            id
        });

        let id = scene.add(
            Material::pec(),
            Shape::cylinder(
                Axis3D::Z,
                [vx, yc, 0.5 * (l4 + l1)],
                Self::BARREL_RADIUS_M,
                l1 - l4,
            ),
        );
        scene.label(id, "barrel");
        for k in 0..Self::RODS {
            let phi = 2.0 * PI * k as f64 / Self::RODS as f64;
            let id = scene.add(
                Material::pec(),
                Shape::cylinder(
                    Axis3D::Z,
                    [
                        vx + Self::CAGE_RADIUS_M * phi.cos(),
                        yc + Self::CAGE_RADIUS_M * phi.sin(),
                        0.5 * (l3 + l2),
                    ],
                    Self::ROD_RADIUS_M,
                    l2 - l3,
                ),
            );
            scene.label(id, format!("stitching_via_{k}"));
        }

        let port1 = scene.add_port(
            Aabb::cuboid([Self::PORT1_X_M, y0, l2], [Self::PORT1_X_M, y1, l1]),
            Axis3D::Z,
            Self::PORT_OHMS,
        );
        scene.label(port1, "port1");
        let port2 = scene.add_passive_port(
            Aabb::cuboid([Self::PORT2_X_M, y0, l4], [Self::PORT2_X_M, y1, l3]),
            Axis3D::Z,
            Self::PORT_OHMS,
        );
        scene.label(port2, "port2");

        // Both measures start or end inside metal, where the field is zero, so the staircase of
        // the barrel and stitching via surfaces does not move them: each voltage runs from the
        // barrel's centre to the centre of a stitching via, and the current loop encloses the
        // barrel but none of the stitching vias.
        let s = Self::current_loop_half_side_m();
        let planes = Self::coax_planes_z();
        let coax_v = planes.map(|z| {
            VOLTAGE_PATHS.map(|(axis, sign)| {
                let (mut lo, mut hi) = ([vx, yc, z], [vx, yc, z]);
                let i = axis as usize;
                if sign > 0.0 {
                    hi[i] += Self::CAGE_RADIUS_M;
                } else {
                    lo[i] -= Self::CAGE_RADIUS_M;
                }
                scene.add_probe(Aabb::cuboid(lo, hi), Measure::Voltage(axis))
            })
        });
        let coax_i = planes.map(|z| {
            scene.add_probe(
                Aabb::cuboid([vx - s, yc - s, z], [vx + s, yc + s, z]),
                Measure::Current(Axis3D::Z),
            )
        });
        for k in 0..2 {
            for (j, id) in coax_v[k].into_iter().enumerate() {
                scene.label(id, format!("coax_v{}_{j}", k + 1));
            }
            scene.label(coax_i[k], format!("coax_i{}", k + 1));
        }
        CoaxViaGeometry {
            scene,
            port1,
            port2,
            pads,
            coax_v,
            coax_i,
        }
    }

    /// Half-side of the square current loop around the barrel: halfway between the barrel and
    /// the closest a stitching via comes to the loop's corner.
    fn current_loop_half_side_m() -> f64 {
        let inner = Self::BARREL_RADIUS_M;
        let outer = (Self::CAGE_RADIUS_M - Self::ROD_RADIUS_M) / 2f64.sqrt();
        0.5 * (inner + outer)
    }

    /// `resolution_m` cells across the via and its cage, the traces and the ports, and through
    /// the outer layers and the ground planes either side; elsewhere the cells grade out to
    /// [`LINE_CELLS_PER_WAVELENGTH`] per wavelength. The board runs into the PML on `x` and `y`,
    /// with air above and below it.
    ///
    /// Every cylinder anchors grid lines at its bounding box, and the eight stitching vias put
    /// some of them within a few microns of each other: anchors closer than 40% of a cell merge,
    /// so the coarse meshes do not inherit sliver cells (and the finest one's time step). The
    /// pads are at least one `z` cell thick, so their two faces never merge. The traces'
    /// edges get straddling cells by the thirds rule, and the `x` and `y` faces are declared
    /// `pml_through` (@pitfall(PIT-007)).
    pub fn mesher(&self) -> Mesher {
        let r = self.resolution_m;
        let rz = self.z_step_m();
        let n = f64::from(Self::EPSILON_R).sqrt();
        let at_resolution = C0_SI / (Self::F_MAX_HZ * n * r);
        let [l4, l3, l2, l1] = Self::layers_z();
        let (vx, yc) = Self::via_centre();
        let reach = Self::PREPREG_M;
        let half_w = 0.5 * Self::trace_width_m();
        let cage = Self::CAGE_RADIUS_M + Self::ROD_RADIUS_M + 0.2e-3;
        let span = |axis: Axis3D, lo: f64, hi: f64| {
            let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
            a[axis as usize] = lo;
            b[axis as usize] = hi;
            Aabb::cuboid(a, b)
        };
        let mut mesher = Mesher::new(Self::F_MAX_HZ)
            .cells_per_wavelength(LINE_CELLS_PER_WAVELENGTH.min(at_resolution))
            .max_step(span(Axis3D::Z, l4 - reach, l3 + reach), Axis3D::Z, rz)
            .max_step(span(Axis3D::Z, l2 - reach, l1 + reach), Axis3D::Z, rz)
            .max_step(
                span(Axis3D::Y, yc - half_w - reach, yc + half_w + reach),
                Axis3D::Y,
                r,
            );
        // Split at the via's centre, so a grid line runs through it on both axes.
        for (axis, c) in [(Axis3D::X, vx), (Axis3D::Y, yc)] {
            mesher = mesher.max_step(span(axis, c - cage, c), axis, r).max_step(
                span(axis, c, c + cage),
                axis,
                r,
            );
        }
        for x in [Self::PORT1_X_M, Self::PORT2_X_M] {
            mesher = mesher.max_step(span(Axis3D::X, x - reach, x + reach), Axis3D::X, r);
        }
        mesher.snap_tolerance = 0.4 * r;
        mesher
            .pml(10)
            .thirds_rule(true)
            .pml_through_axis(Axis3D::X, true, true)
            .pml_through_axis(Axis3D::Y, true, true)
            .pml_axis(Axis3D::Z, 8)
            .padding_axis(Axis3D::Z, Self::AIR_M, Self::AIR_M)
            .pml_settings(PmlConfig {
                epsilon_r_eff: 0.5 * (Self::EPSILON_R + 1.0),
                ..PmlConfig::default()
            })
    }

    /// The geometry, meshed.
    pub fn compile(&self) -> Result<(CoaxViaGeometry, DiscreteScene, MeshReport), String> {
        let geom = self.geometry();
        let (discrete, report) = self.mesher().mesh(&geom.scene)?;
        Ok((geom, discrete, report))
    }

    /// Predicted round-trip times (s) from port 1 to each transition, measured from the step
    /// leaving port 1, in path order.
    pub fn transitions() -> Vec<(&'static str, f64)> {
        let v_ms = Self::microstrip().phase_velocity_m_s;
        let v_d = C0_SI / f64::from(Self::EPSILON_R).sqrt();
        let microstrip = 2.0 * (Self::VIA_X_M - Self::PORT1_X_M) / v_ms;
        let prepreg = 2.0 * Self::PREPREG_M / v_d;
        let core = 2.0 * Self::CORE_M / v_d;
        let mut t = 0.0;
        let mut out = vec![("Port 1 → microstrip", t)];
        for (name, dt) in [
            ("Microstrip → via (top pad)", microstrip),
            ("Via → coaxial section (L2)", prepreg),
            ("Coaxial section → via (L3)", core),
            ("Via (bottom pad) → microstrip", prepreg),
            ("Microstrip → port 2", microstrip),
        ] {
            t += dt;
            out.push((name, t));
        }
        out
    }
}

/// What one mesh of the coaxial via measured, for comparing meshes.
#[derive(Clone, Debug, PartialEq)]
pub struct CoaxViaPoint {
    pub spec: CoaxViaSpec,
    pub cells: usize,
    pub min_cell_m: f64,
    pub max_cell_m: f64,
    /// The coaxial section's impedance by the 2D solve and by the closed form.
    pub coax_z0_2d: f64,
    pub coax_z0_closed_form: f64,
    /// Median two-plane impedance of the coaxial section over the measured band.
    pub coax_z0: Option<f64>,
    /// The TDR level along the top microstrip.
    pub microstrip_tdr_ohms: Option<f64>,
    /// The TDR trace from port 1, as (ps, ohm).
    pub tdr: Vec<[f64; 2]>,
}

impl CoaxViaPoint {
    /// Signed relative error of the via's impedance against the 2D solve.
    pub fn coax_error(&self) -> Option<f64> {
        self.coax_z0.map(|z| z / self.coax_z0_2d - 1.0)
    }
}

/// First-order Richardson extrapolation of the two finest measured meshes to zero cell size.
pub fn extrapolated_coax_z0(points: &[CoaxViaPoint]) -> Option<f64> {
    let mut measured: Vec<(f64, f64)> = points
        .iter()
        .filter_map(|p| Some((p.spec.resolution_m, p.coax_z0?)))
        .collect();
    measured.sort_by(|a, b| a.0.total_cmp(&b.0));
    let [(r1, z1), (r2, z2), ..] = measured[..] else {
        return None;
    };
    Some(z1 + (z1 - z2) * r1 / (r2 - r1))
}

/// Compares the meshes of the via: refining must close in on the 2D solve, and the extrapolated
/// impedance must land on it. Checks whose meshes have not been measured yet are pending.
pub fn coax_via_checks(points: &[CoaxViaPoint]) -> Vec<MetricCheck> {
    let theory = CoaxViaSpec::coax_z0_2d();
    let mut sweep: Vec<&CoaxViaPoint> = points.iter().collect();
    sweep.sort_by(|a, b| b.spec.resolution_m.total_cmp(&a.spec.resolution_m));
    let errors: Option<Vec<f64>> = sweep.iter().map(|p| Some(p.coax_error()?.abs())).collect();
    let mut checks = Vec::new();

    let name = "Via error shrinks as the cells halve";
    checks.push(match &errors {
        Some(e) if e.len() >= 3 => {
            let measured = e
                .iter()
                .map(|e| format!("{:.1}%", 100.0 * e))
                .collect::<Vec<_>>()
                .join(" → ");
            let cells = sweep
                .iter()
                .map(|p| format!("{:.3}", p.spec.resolution_m * 1e3))
                .collect::<Vec<_>>()
                .join(" → ");
            let closing_in = e.windows(2).all(|w| w[1] < w[0]);
            MetricCheck::evaluated(
                name,
                measured,
                "decreasing",
                format!("{cells} mm"),
                closing_in,
            )
        }
        _ => MetricCheck::pending(name, "decreasing"),
    });

    let name = "Via Z0 extrapolated to zero cell size";
    checks.push(match extrapolated_coax_z0(points) {
        Some(z) if errors.is_some() => {
            let err = z / theory - 1.0;
            MetricCheck::evaluated(
                name,
                format!("{z:.2} Ω"),
                format!("{theory:.2} Ω 2D solve (±2.5%)"),
                format!("{:+.2}%", 100.0 * err),
                err.abs() < 0.025,
            )
        }
        _ => MetricCheck::pending(name, "within 2.5% of the 2D solve"),
    });
    checks
}

/// What the last evaluation measured.
#[derive(Clone, Debug, Default)]
struct Measurement {
    coax_z0: Option<f64>,
    microstrip_tdr_ohms: Option<f64>,
    tdr: Vec<[f64; 2]>,
}

pub struct CoaxViaScenario {
    spec: CoaxViaSpec,
    sources: Vec<SourceHandle>,
    port1: LumpedPortHandle,
    port2: LumpedPortHandle,
    /// Per plane, the four voltage paths of [`VOLTAGE_PATHS`].
    coax_v: [[ScaledProbe; 4]; 2],
    coax_i: [ScaledProbe; 2],
    /// Port 1's open-circuit voltage (V) per step.
    pulse: Vec<f32>,
    /// When the pulse peaks: the TDR's time zero.
    pulse_delay_s: f64,
    microstrip: MicrostripAnalytics,
    coax_z0_2d: f64,
    coax_z0_closed_form: f64,
    cells: usize,
    min_cell_m: f64,
    max_cell_m: f64,
    core_z_mid: usize,
    measurement: Mutex<Measurement>,
}

impl CoaxViaScenario {
    pub fn build(stream: GpuStream, spec: CoaxViaSpec) -> Result<(Simulation, Self), String> {
        let (geom, discrete, report) = spec.compile()?;
        let sim = discrete.bake_simulation(stream)?;
        let dt = sim.dt();
        let port = |id: PortId, what: &str| {
            sim.port(id)
                .cloned()
                .ok_or_else(|| format!("{what} was not baked"))
        };
        let port1 = port(geom.port1, "port 1")?;
        let port2 = port(geom.port2, "port 2")?;
        let source = port1.source.ok_or("port 1 is not driven")?;
        let probe = |id: ProbeId| {
            sim.probe(id)
                .cloned()
                .ok_or_else(|| "a coaxial-section probe was not baked".to_owned())
        };
        let plane = |ids: [ProbeId; 4]| -> Result<[ScaledProbe; 4], String> {
            Ok([
                probe(ids[0])?,
                probe(ids[1])?,
                probe(ids[2])?,
                probe(ids[3])?,
            ])
        };
        let coax_v = [plane(geom.coax_v[0])?, plane(geom.coax_v[1])?];
        let coax_i = [probe(geom.coax_i[0])?, probe(geom.coax_i[1])?];

        let steps = (CoaxViaSpec::DURATION_S / dt).ceil() as usize;
        let (attenuation_db, delay_sigmas) = (20.0, 5.0);
        let pulse = recommended_gaussian_pulse(
            dt,
            CoaxViaSpec::F_MAX_HZ,
            steps,
            1.0,
            attenuation_db,
            delay_sigmas,
        );
        let sigma_t = (2.0 * (attenuation_db / 20.0) * 10f64.ln()).sqrt()
            / (2.0 * PI * CoaxViaSpec::F_MAX_HZ);

        let spacing = &report.grid.spacing;
        let (min_cell_m, max_cell_m) = spacing
            .x
            .iter()
            .chain(&spacing.y)
            .chain(&spacing.z)
            .fold((f64::INFINITY, 0.0f64), |(lo, hi), &d| {
                (lo.min(d), hi.max(d))
            });
        let size = report.grid.size;
        let (vx, yc) = CoaxViaSpec::via_centre();
        let [_, l3, l2, _] = CoaxViaSpec::layers_z();
        let core_z_mid = report
            .grid
            .cell_at(Vector3::new(vx, yc, 0.5 * (l3 + l2)))?
            .z;

        Ok((
            sim,
            Self {
                spec,
                sources: vec![source],
                port1,
                port2,
                coax_v,
                coax_i,
                pulse,
                pulse_delay_s: delay_sigmas * sigma_t,
                microstrip: CoaxViaSpec::microstrip(),
                coax_z0_2d: CoaxViaSpec::coax_z0_2d(),
                coax_z0_closed_form: CoaxViaSpec::coax_z0_closed_form(),
                cells: size.x * size.y * size.z,
                min_cell_m,
                max_cell_m,
                core_z_mid,
                measurement: Mutex::new(Measurement::default()),
            },
        ))
    }

    fn measurement(&self) -> std::sync::MutexGuard<'_, Measurement> {
        self.measurement.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn values(probe: &ScaledProbe) -> Vec<f64> {
        probe.history().into_iter().map(|(_, v)| v).collect()
    }

    /// The coaxial section's two-plane impedance `Z0(f)`, as (GHz, ohm), and its median: from
    /// the four-path average voltage and the current round the barrel on each plane, over the
    /// band where the planes see clearly different fields and below the core's parallel-plate
    /// cutoff ([`CoaxViaSpec::core_cutoff_hz`]).
    fn coax_impedance(&self, dt: f64, n: usize) -> (Vec<[f64; 2]>, Option<f64>) {
        let paths = |k: usize| self.coax_v[k].each_ref().map(Self::values);
        let [p1, p2] = [paths(0), paths(1)];
        let [i1, i2] = [0, 1].map(|k| Self::values(&self.coax_i[k]));
        if p1.iter().chain(&p2).chain([&i1, &i2]).any(|s| s.len() < n) {
            return (Vec::new(), None);
        }
        let taper = tail_taper(n);
        let average = |p: &[Vec<f64>; 4]| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let sum: f64 = VOLTAGE_PATHS
                        .iter()
                        .zip(p)
                        .map(|(&(_, sign), v)| sign * v[t])
                        .sum();
                    0.25 * sum * taper(t)
                })
                .collect()
        };
        let tapered = |i: &[f64]| -> Vec<f64> { (0..n).map(|t| i[t] * taper(t)).collect() };
        let (v1, v2) = (average(&p1), average(&p2));
        let (i1, i2) = (tapered(&i1), tapered(&i2));
        let (freqs, v1f, i1f) = compute_port_spectrum(&v1, &i1, dt, 1, 1 << 15);
        let (_, v2f, i2f) = compute_port_spectrum(&v2, &i2, dt, 1, 1 << 15);
        let separation = CoaxViaSpec::CORE_M / 2.0;
        let beta_l =
            |f: f64| 2.0 * PI * f * f64::from(CoaxViaSpec::EPSILON_R).sqrt() * separation / C0_SI;
        let band = 0.05 * CoaxViaSpec::F_MAX_HZ..=0.85 * CoaxViaSpec::core_cutoff_hz();
        let sq = |c: Complex64| c * c;
        let curve: Vec<[f64; 2]> = (0..freqs.len())
            .filter(|&k| band.contains(&freqs[k]) && beta_l(freqs[k]).sin().abs() >= 0.7)
            .map(|k| {
                let z0 = ((sq(v1f[k]) - sq(v2f[k])) / (sq(i1f[k]) - sq(i2f[k])))
                    .sqrt()
                    .re;
                [freqs[k] * 1e-9, z0]
            })
            .collect();
        let values: Vec<f64> = curve.iter().map(|p| p[1]).collect();
        let z0 = (values.len() >= 8).then(|| median(&values));
        (curve, z0)
    }

    /// `|S11|` and `|S21|` in dB over the pulse's band, as (GHz, dB) each.
    fn sparams(
        &self,
        dt: f64,
        incident: &[f64],
        reflected: &[f64],
        transmitted: &[f64],
    ) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
        let taper = tail_taper(incident.len());
        let tapered =
            |x: &[f64]| -> Vec<f64> { x.iter().enumerate().map(|(t, &v)| v * taper(t)).collect() };
        let (nfft, a) = rfft_real(incident, 1 << 14);
        let (_, b1) = rfft_real(&tapered(reflected), nfft);
        let (_, b2) = rfft_real(&tapered(transmitted), nfft);
        let freqs = rfftfreq(nfft, dt);
        let db = |c: Complex64| 20.0 * c.norm().max(1e-12).log10();
        let band = |f: f64| (0.25e9..=CoaxViaSpec::F_MAX_HZ).contains(&f);
        let (mut s11, mut s21) = (Vec::new(), Vec::new());
        for k in (0..freqs.len()).filter(|&k| band(freqs[k])) {
            s11.push([freqs[k] * 1e-9, db(b1[k] / a[k])]);
            s21.push([freqs[k] * 1e-9, db(b2[k] / a[k])]);
        }
        (s11, s21)
    }
}

/// Largest port voltage over the run's last tenth, as a share of the peak. The pulse itself is
/// long gone by then; what is left is the core ringing at its parallel-plate cutoff (a real
/// resonance of a board stitched only around the via), which the spectra taper away.
const RING_DOWN_FRACTION: f64 = 0.02;

/// Median of the `[from, to)` part of a (ps, value) trace.
fn window_median(trace: &[[f64; 2]], from_ps: f64, to_ps: f64) -> Option<f64> {
    let values: Vec<f64> = trace
        .iter()
        .filter(|p| (from_ps..to_ps).contains(&p[0]))
        .map(|p| p[1])
        .collect();
    (!values.is_empty()).then(|| median(&values))
}

impl LiveRun for CoaxViaScenario {
    fn suggested_z_slice(&self) -> usize {
        self.core_z_mid
    }

    fn recommended_steps(&self) -> usize {
        self.pulse.len()
    }

    fn sources(&self) -> &[SourceHandle] {
        &self.sources
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        [&self.port1, &self.port2]
            .into_iter()
            .flat_map(|p| [&p.voltage.handle, &p.current.handle])
            .chain(self.coax_v.iter().flatten().map(|p| &p.handle))
            .chain(self.coax_i.iter().map(|p| &p.handle))
            .collect()
    }

    fn on_reset(&self) {
        *self.measurement() = Measurement::default();
    }

    fn source_sample(&self, step: usize, _source_idx: usize) -> f32 {
        let v_open = self.pulse.get(step).copied().unwrap_or(0.0);
        self.port1.source_value(f64::from(v_open))
    }

    fn coax_via(&self) -> Option<CoaxViaPoint> {
        let m = self.measurement().clone();
        Some(CoaxViaPoint {
            spec: self.spec.clone(),
            cells: self.cells,
            min_cell_m: self.min_cell_m,
            max_cell_m: self.max_cell_m,
            coax_z0_2d: self.coax_z0_2d,
            coax_z0_closed_form: self.coax_z0_closed_form,
            coax_z0: m.coax_z0,
            microstrip_tdr_ohms: m.microstrip_tdr_ohms,
            tdr: m.tdr,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// The family: the via on several meshes, what each measures and expects, its plots and editor.
// ---------------------------------------------------------------------------------------------

/// The L1→L4 via caged into a coaxial section, meshed at the sweep's resolutions.
pub struct CoaxVia;

macro_rules! via_variant {
    ($name:ident, $slug:literal, $label:literal, $brief:literal, $k:literal) => {
        pub static $name: Variant<CoaxVia> = Variant {
            slug: $slug,
            label: $label,
            brief: $brief,
            spec: || CoaxViaSpec::new(CoaxViaSpec::SWEEP_M[$k]),
        };
    };
}

via_variant!(
    CELLS_200UM,
    "coax_via/cells_200um",
    "Coaxial Via: 0.2 mm cells (2 across the barrel)",
    "L1→L4 caged via, 0.2 mm cells: via Z0, TDR & S-params",
    0
);
via_variant!(
    CELLS_100UM,
    "coax_via/cells_100um",
    "Coaxial Via: 0.1 mm cells (4 across the barrel)",
    "L1→L4 caged via, 0.1 mm cells: via Z0, TDR & S-params",
    1
);
via_variant!(
    CELLS_50UM,
    "coax_via/cells_50um",
    "Coaxial Via: 0.05 mm cells (8 across the barrel)",
    "L1→L4 caged via, 0.05 mm cells: via Z0, TDR & S-params",
    2
);
via_variant!(
    CELLS_25UM,
    "coax_via/cells_25um",
    "Coaxial Via: 0.025 mm cells (16 across the barrel)",
    "L1→L4 caged via, 0.025 mm cells: via Z0, TDR & S-params",
    3
);

/// The via's two-plane `Z0`, the reflectometer's section levels, and the traces they came from.
/// A value that could not be read is NaN, which fails its check.
#[derive(Clone, Debug)]
pub struct CoaxViaMeasured {
    pub coax_z0: f64,
    /// Median TDR level mid-way along the top microstrip, the coaxial section and the bottom
    /// microstrip.
    pub top_microstrip_tdr: f64,
    pub coax_tdr: f64,
    pub bottom_microstrip_tdr: f64,
    /// Largest port voltage over the last tenth of the run, as % of the peak.
    pub tail_pct_of_peak: f64,
    /// (ps, Ω) from just before the pulse to past the far port.
    pub tdr: Vec<[f64; 2]>,
    pub t_end_ps: f64,
    /// (GHz, Ω).
    pub coax_curve: Vec<[f64; 2]>,
    /// (GHz, dB).
    pub s11: Vec<[f64; 2]>,
    pub s21: Vec<[f64; 2]>,
}

impl ScenarioFamily for CoaxVia {
    type Spec = CoaxViaSpec;
    type Run = CoaxViaScenario;
    type Measured = CoaxViaMeasured;

    const NAMESPACE: &'static str = "coax_via";
    const CATEGORY: &'static str = "9. Coaxial Via";
    const DESCRIPTION: &'static str = "50 Ω microstrip on L1 through a via, caged by 8 stitching vias between the L2/L3 grounds into a coaxial section, to a 50 Ω microstrip on L4. The via's Z0 from two planes in the core against a 2D solve, and a TDR trace from port 1 locating each mismatch.";

    fn variants() -> &'static [&'static Variant<Self>] {
        static VARIANTS: [&Variant<CoaxVia>; 4] =
            [&CELLS_200UM, &CELLS_100UM, &CELLS_50UM, &CELLS_25UM];
        &VARIANTS
    }

    fn title(spec: &CoaxViaSpec) -> String {
        format!("Coaxial Via: {}", spec.label())
    }

    fn compile_scene(spec: &CoaxViaSpec) -> Option<Result<CompiledScene, String>> {
        Some(spec.compile().map(|(g, d, r)| (g.scene, d, r)))
    }

    fn build(spec: &CoaxViaSpec, stream: GpuStream) -> Result<(Simulation, CoaxViaScenario), String> {
        CoaxViaScenario::build(stream, spec.clone())
    }

    fn info(cx: Cx<'_, Self>) -> Vec<InfoRow> {
        let (spec, run) = (cx.spec, cx.run);
        let ms = run.microstrip;
        vec![
            InfoRow::new("Mesh", spec.label()),
            InfoRow::new(
                "Cells",
                format!(
                    "{} ({:.0}-{:.0} µm)",
                    run.cells,
                    run.min_cell_m * 1e6,
                    run.max_cell_m * 1e6
                ),
            ),
            InfoRow::new(
                "Stack",
                format!(
                    "FR-4 εr {:.1}: {:.1} mm prepreg / {:.1} mm core / {:.1} mm prepreg",
                    CoaxViaSpec::EPSILON_R,
                    CoaxViaSpec::PREPREG_M * 1e3,
                    CoaxViaSpec::CORE_M * 1e3,
                    CoaxViaSpec::PREPREG_M * 1e3
                ),
            ),
            InfoRow::new(
                "Via",
                format!(
                    "Ø{:.2} mm barrel, Ø{:.2} mm antipads, {} × Ø{:.2} mm stitching vias on Ø{:.2} mm",
                    2e3 * CoaxViaSpec::BARREL_RADIUS_M,
                    2e3 * CoaxViaSpec::ANTIPAD_RADIUS_M,
                    CoaxViaSpec::RODS,
                    2e3 * CoaxViaSpec::ROD_RADIUS_M,
                    2e3 * CoaxViaSpec::CAGE_RADIUS_M
                ),
            ),
            InfoRow::new(
                "Pads",
                format!(
                    "Ø{:.2} mm round, {:.0} µm thick",
                    CoaxViaSpec::PAD_DIAMETER_M * 1e3,
                    spec.pad_thickness_m() * 1e6
                ),
            ),
            InfoRow::new(
                "Via Z0 (2D solve / closed form)",
                format!("{:.2} Ω / {:.2} Ω", run.coax_z0_2d, run.coax_z0_closed_form),
            ),
            InfoRow::new(
                "Core parallel-plate cutoff",
                format!(
                    "{:.1} GHz (via Z0 read below {:.1} GHz)",
                    CoaxViaSpec::core_cutoff_hz() * 1e-9,
                    0.85 * CoaxViaSpec::core_cutoff_hz() * 1e-9
                ),
            ),
            InfoRow::new(
                "Microstrips (Hammerstad-Jensen)",
                format!(
                    "{:.3} mm wide: {:.2} Ω, εeff {:.3}",
                    CoaxViaSpec::trace_width_m() * 1e3,
                    ms.z0_ohms,
                    ms.eps_eff
                ),
            ),
        ]
    }

    /// The via's `Z0` against the 2D solve and both microstrips' TDR levels against
    /// Hammerstad-Jensen, within the resolution's tolerances; the reflectometer reading the
    /// coaxial section where the probes in the core do; and a board that rang down.
    fn expectations(spec: &CoaxViaSpec) -> Vec<Expect<CoaxViaMeasured>> {
        type M = CoaxViaMeasured;
        let (coax, ms) = (CoaxViaSpec::coax_z0_2d(), CoaxViaSpec::microstrip().z0_ohms);
        let (coax_tol, ms_tol) = (spec.coax_z0_tolerance(), spec.microstrip_tolerance());
        let ohms = |name: &str, value: fn(&M) -> f64, target: f64, tol: f64| {
            Expect::near(name, value, target, tol * target).digits(2).unit("Ω")
        };
        vec![
            ohms("Via Z0 vs 2D solve", |m| m.coax_z0, coax, coax_tol),
            ohms("Top microstrip TDR level", |m| m.top_microstrip_tdr, ms, ms_tol),
            ohms("Bottom microstrip TDR level", |m| m.bottom_microstrip_tdr, ms, ms_tol),
            Expect::near(
                "TDR coaxial level vs two-plane Z0",
                |m: &M| 100.0 * (m.coax_tdr / m.coax_z0 - 1.0),
                0.0,
                2.0,
            )
            .digits(2)
            .unit("%"),
            Expect::below(
                "Board rang down",
                |m: &CoaxViaMeasured| m.tail_pct_of_peak,
                100.0 * RING_DOWN_FRACTION,
            )
            .digits(2)
            .unit("% of peak"),
        ]
    }

    fn measure(cx: Cx<'_, Self>) -> Result<CoaxViaMeasured, Pending> {
        let (run, dt) = (cx.run, cx.dt);
        let (v1, _) = run.port1.extract_vi_from_history();
        let (v2, _) = run.port2.extract_vi_from_history();
        let n = v1.len().min(v2.len()).min(run.pulse.len());
        if n < run.pulse.len() {
            *run.measurement() = Measurement::default();
            return Err(Pending(format!(
                "{}: running the pulse through the via ({n} / {} steps)...",
                cx.spec.label(),
                run.pulse.len()
            )));
        }

        // Port 1 launches `V_open / 2` into a matched line; whatever else it sees came back.
        let incident: Vec<f64> = run.pulse[..n]
            .iter()
            .map(|&v| 0.5 * f64::from(v))
            .collect();
        let reflected: Vec<f64> = (0..n).map(|k| v1[k] - incident[k]).collect();
        let (_, z_tdr) = tdr_step_impedance(&incident, &reflected, CoaxViaSpec::PORT_OHMS);
        let t_ps = |k: usize| (k as f64 * dt - run.pulse_delay_s) * 1e12;
        let tdr: Vec<[f64; 2]> = z_tdr
            .iter()
            .enumerate()
            .map(|(k, &z)| [t_ps(k), z])
            .collect();

        let transitions = CoaxViaSpec::transitions();
        let at = |k: usize| transitions[k].1 * 1e12;
        // Mid-section windows, clear of the step's rise at either end.
        let mid = |a: f64, b: f64, keep: f64| {
            let c = 0.5 * (a + b);
            let half = 0.5 * keep * (b - a);
            (c - half, c + half)
        };
        let level = |(from, to): (f64, f64)| window_median(&tdr, from, to);
        let ms_level = level(mid(at(0), at(1), 0.4));
        let coax_level = level(mid(at(2), at(3), 0.3));
        let bottom_level = level(mid(at(4), at(5), 0.4));

        let t_end_ps = at(5) + 120.0;
        let shown: Vec<[f64; 2]> = tdr
            .iter()
            .copied()
            .filter(|p| (-60.0..=t_end_ps).contains(&p[0]))
            .collect();
        let (coax_curve, coax_z0) = run.coax_impedance(dt, n);
        let (s11, s21) = run.sparams(dt, &incident, &reflected, &v2[..n]);

        *run.measurement() = Measurement {
            coax_z0,
            microstrip_tdr_ohms: ms_level,
            tdr: shown.clone(),
        };

        let peak = v1[..n].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let tail = v1[n * 9 / 10..n]
            .iter()
            .chain(&v2[n * 9 / 10..n])
            .fold(0.0f64, |m, v| m.max(v.abs()));
        let nan = |z: Option<f64>| z.unwrap_or(f64::NAN);
        Ok(CoaxViaMeasured {
            coax_z0: nan(coax_z0),
            top_microstrip_tdr: nan(ms_level),
            coax_tdr: nan(coax_level),
            bottom_microstrip_tdr: nan(bottom_level),
            tail_pct_of_peak: 100.0 * tail / peak.max(f64::MIN_POSITIVE),
            tdr: shown,
            t_end_ps,
            coax_curve,
            s11,
            s21,
        })
    }

    fn plots(cx: Cx<'_, Self>, measured: Option<&CoaxViaMeasured>) -> Vec<PlotData> {
        let (run, dt) = (cx.run, cx.dt);
        let t_ps = |k: usize| (k as f64 * dt - run.pulse_delay_s) * 1e12;
        let trace = |p: &LumpedPortHandle| -> Vec<[f64; 2]> {
            let (v, _) = p.extract_vi_from_history();
            v.iter().enumerate().map(|(k, &v)| [t_ps(k), v]).collect()
        };
        let mut plots = vec![PlotData {
            title: "Port voltages".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "V".to_owned(),
            series: vec![
                PlotSeries::solid("V1(t)", trace(&run.port1)),
                PlotSeries::solid("V2(t)", trace(&run.port2)),
            ],
        }];
        let Some(m) = measured else {
            return plots;
        };

        let ms = run.microstrip;
        let transitions = CoaxViaSpec::transitions();
        let at = |k: usize| transitions[k].1 * 1e12;
        let (z_lo, z_hi) = m.tdr.iter().fold((40.0f64, 60.0f64), |(lo, hi), p| {
            (lo.min(p[1]), hi.max(p[1]))
        });
        let (z_lo, z_hi) = (z_lo - 2.0, z_hi + 2.0);
        // The ideal sections: 50 Ω ports, Hammerstad-Jensen microstrips up to where the coaxial
        // section starts and after it ends, and the 2D solve through it.
        let ideal = vec![
            [-60.0, CoaxViaSpec::PORT_OHMS],
            [at(0), CoaxViaSpec::PORT_OHMS],
            [at(0), ms.z0_ohms],
            [at(2), ms.z0_ohms],
            [at(2), run.coax_z0_2d],
            [at(3), run.coax_z0_2d],
            [at(3), ms.z0_ohms],
            [at(5), ms.z0_ohms],
            [at(5), CoaxViaSpec::PORT_OHMS],
            [m.t_end_ps, CoaxViaSpec::PORT_OHMS],
        ];
        let mut tdr_series = vec![
            PlotSeries::solid("FDTD Z(t)", m.tdr.clone()),
            PlotSeries::dashed("Ideal sections", ideal),
        ];
        for &(name, t) in &transitions {
            let t = t * 1e12;
            tdr_series.push(PlotSeries::dashed(name, vec![[t, z_lo], [t, z_hi]]));
        }
        plots.push(PlotData {
            title: "Reflectometer (TDR) from port 1".to_owned(),
            x_label: "Round-trip time (ps)".to_owned(),
            y_label: "Z (Ω)".to_owned(),
            series: tdr_series,
        });

        let flat = |z: f64| m.coax_curve.iter().map(|p| [p[0], z]).collect::<Vec<_>>();
        plots.push(PlotData {
            title: "Via impedance Z0(f), two planes in the core".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "Z0 (Ω)".to_owned(),
            series: vec![
                PlotSeries::solid("FDTD (two-plane)", m.coax_curve.clone()),
                PlotSeries::dashed("2D solve", flat(run.coax_z0_2d)),
                PlotSeries::dashed("Closed form", flat(run.coax_z0_closed_form)),
            ],
        });

        let cutoff_ghz = CoaxViaSpec::core_cutoff_hz() * 1e-9;
        plots.push(PlotData {
            title: "S-parameters (50 Ω ports)".to_owned(),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: "dB".to_owned(),
            series: vec![
                PlotSeries::solid("|S11|", m.s11.clone()),
                PlotSeries::solid("|S21|", m.s21.clone()),
                PlotSeries::dashed(
                    "Core parallel-plate cutoff",
                    vec![[cutoff_ghz, -40.0], [cutoff_ghz, 0.0]],
                ),
            ],
        });
        plots
    }

    fn summary(cx: Cx<'_, Self>, m: &CoaxViaMeasured) -> String {
        let fmt = |z: f64| {
            if z.is_finite() {
                format!("{z:.2} Ω")
            } else {
                "—".to_owned()
            }
        };
        format!(
            "{}: via Z0 {} (2D solve {:.2} Ω), TDR microstrip {} / coax {} / microstrip {}",
            cx.spec.label(),
            fmt(m.coax_z0),
            cx.run.coax_z0_2d,
            fmt(m.top_microstrip_tdr),
            fmt(m.coax_tdr),
            fmt(m.bottom_microstrip_tdr),
        )
    }

    #[cfg(feature = "ui")]
    fn edit(spec: &mut CoaxViaSpec, ui: &mut egui::Ui) {
        editor::render_coax_via_editor(ui, spec);
    }
}

#[cfg(feature = "ui")]
mod editor {
    #![allow(unused_imports)]
    use gpu_common::primitives::Axis3D;

    use super::*;
    use crate::editors::*;

    pub(super) fn render_coax_via_editor(ui: &mut egui::Ui, spec: &mut CoaxViaSpec) {
        egui::Grid::new("cfg:coax_via").num_columns(2).show(ui, |ui| {
            ui.label("Resolution (mm)");
            let mut r_mm = spec.resolution_m * 1e3;
            if ui
                .add(
                    egui::DragValue::new(&mut r_mm)
                        .speed(0.005)
                        .range(0.02..=0.4),
                )
                .changed()
            {
                spec.resolution_m = r_mm * 1e-3;
            }
            ui.end_row();
        });
        ui.weak(format!(
            "Cells at the via, traces and ports: {:.1} across the Ø{:.1} mm barrel. Allowed via Z0 error at this resolution: ±{:.0}%.",
            spec.cells_across_barrel(),
            2e3 * CoaxViaSpec::BARREL_RADIUS_M,
            100.0 * spec.coax_z0_tolerance()
        ));
    }
}
