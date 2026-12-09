//! Golden regression test: pins the exact FDTD rasterisation output (material arrays, PEC face
//! flags, decomposed PEC sheets, volumetric PEC edge overrides, PML) so refactors of the
//! rasteriser cannot silently change what reaches `ec_fdtd_3d::DiscreteScene`.
//!
//! If a change is *meant* to alter output, re-run with `--nocapture`, check the printed hashes,
//! and update `EXPECTED`.

use cgmath::{Deg, Quaternion, Rotation3};
use ec_fdtd_3d::LumpedKind;
use ec_fdtd_geom::{RasteriseConfig, RasterisedScene};
use em_geom::{
    FaceSpec, GeometryScene, Material, MeshConfig, Primitive, PrimitiveMeshHint, RasterConfig,
};
use gpu_common::primitives::Axis3D;

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn eat(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn raster_hash(r: &RasterisedScene) -> u64 {
    let mut h = Fnv::new();
    for &m in r.cell_materials().iter() {
        h.eat(m as u64);
    }
    for arr in [&r.epsilon_r, &r.sigma_k, &r.mu_r] {
        for &v in arr.iter() {
            h.eat(v.to_bits() as u64);
        }
    }
    for &f in r.pec_face_flags.iter() {
        h.eat(f as u64);
    }
    h.eat(r.pec_sheets.len() as u64);
    for s in &r.pec_sheets {
        h.eat(s.normal as u64);
        h.eat(s.plane_index as u64);
        for v in [s.u_range.start, s.u_range.end, s.v_range.start, s.v_range.end] {
            h.eat(v as u64);
        }
    }
    h.eat(r.pec_lumped.len() as u64);
    for e in &r.pec_lumped {
        h.eat(e.direction as u64);
        for v in [e.offset.x, e.offset.y, e.offset.z, e.size.x, e.size.y, e.size.z] {
            h.eat(v as u64);
        }
        h.eat(matches!(e.kind, LumpedKind::Pec) as u64);
    }
    for t in [r.pml.thickness.x, r.pml.thickness.y, r.pml.thickness.z] {
        h.eat(t.neg as u64);
        h.eat(t.pos as u64);
    }
    h.0
}

fn notched_patch_scene() -> GeometryScene {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    scene.add(Primitive::cuboid([0.0, 0.0, 0.0], [10e-3, 10e-3, 2e-3]), fr4);
    scene.subtract(Primitive::cuboid([0.0, 0.0, 0.0], [2e-3, 2e-3, 2e-3]));
    scene.add(Primitive::sheet_xy(2e-3, (2e-3, 8e-3), (2e-3, 8e-3)), pec);
    scene.add(Primitive::sheet_xy(0.0, (0.0, 10e-3), (0.0, 10e-3)), pec);
    scene.subtract_from(
        Primitive::cuboid([4e-3, 2e-3, 1.5e-3], [6e-3, 5e-3, 2.5e-3]),
        pec,
    );
    // A vertical PEC wall (X-normal sheet) and a Y-normal strip.
    scene.add(Primitive::sheet_yz(9e-3, (1e-3, 9e-3), (0.0, 2e-3)), pec);
    scene.add(Primitive::sheet_xz(1e-3, (3e-3, 7e-3), (0.0, 2e-3)), pec);
    scene
}

fn mixed_volume_scene() -> GeometryScene {
    let mut scene = GeometryScene::new();
    let diel = scene
        .add_material(Material::dielectric("Ceramic", 5.0, 0.0, 1.0, [0.8, 0.3, 0.3, 1.0]))
        .unwrap();
    let copper = scene.add_material(Material::copper()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    scene.add(Primitive::sphere([0.0, 0.0, 0.0], 4e-3), diel);
    scene.add(
        Primitive::cuboid([-1e-3, -1e-3, -1e-3], [1e-3, 1e-3, 1e-3])
            .transformed([6e-3, 0.0, 0.0], Quaternion::from_angle_z(Deg(45.0))),
        copper,
    );
    scene.add(Primitive::cylinder(Axis3D::Z, [-6e-3, 0.0, 0.0], 1.5e-3, 6e-3), pec);
    scene.add_labeled(
        "block",
        Primitive::cuboid([1e-3, 2e-3, -2e-3], [3e-3, 5e-3, 2e-3]),
        pec,
        Some(PrimitiveMeshHint::new().with_min_cells(Axis3D::X, 3)),
    );
    scene.subtract_from(Primitive::sphere([0.0, 0.0, 0.0], 2e-3), diel);
    scene
}

fn cases() -> Vec<(&'static str, GeometryScene, MeshConfig, RasteriseConfig)> {
    let mut out = Vec::new();

    let mut cfg = MeshConfig::for_max_frequency(15e9);
    cfg.grid.padding = FaceSpec::uniform(2e-3);
    cfg.policy.pml_cells = FaceSpec::uniform(4);
    out.push(("notched_patch", notched_patch_scene(), cfg.clone(), RasteriseConfig::default()));

    let mut thirds = MeshConfig::for_rf_band(5e9, 15e9);
    thirds.grid.padding = FaceSpec::uniform(2e-3);
    out.push(("notched_patch_rf_band", notched_patch_scene(), thirds, RasteriseConfig::default()));

    let mut cfg = MeshConfig::for_max_frequency(15e9);
    cfg.policy.cells_per_wavelength = 10.0;
    cfg.grid.padding = FaceSpec::uniform(2e-3);
    cfg.policy.pml_cells = FaceSpec::uniform(2);
    for (name, sub, lumped) in [
        ("mixed_center_lumped", 1, true),
        ("mixed_sub3_lumped", 3, true),
        ("mixed_sub2_copper", 2, false),
    ] {
        out.push((
            name,
            mixed_volume_scene(),
            cfg.clone(),
            RasteriseConfig {
                raster: RasterConfig {
                    subcell_samples: sub,
                    ..RasterConfig::default()
                },
                solid_pec_as_lumped: lumped,
            },
        ));
    }
    out
}

const EXPECTED: &[(&str, u64)] = &[
    ("notched_patch", 0x6208_6ad8_2297_4825),
    ("notched_patch_rf_band", 0x1f9a_b714_bdbc_fbb4),
    ("mixed_center_lumped", 0x6481_13cc_abfe_ca4f),
    ("mixed_sub3_lumped", 0xfe9c_c6c0_802d_4df7),
    ("mixed_sub2_copper", 0x73c4_894a_ec73_90a5),
];

#[test]
fn rasterised_scenes_match_golden_hashes() {
    let mut actual = Vec::new();
    for (name, scene, cfg, rcfg) in cases() {
        let raster = RasterisedScene::build(&scene, &cfg, &rcfg).unwrap();
        raster.to_setup(0.98).unwrap();
        let h = raster_hash(&raster);
        println!(
            "(\"{name}\", 0x{h:016x}), // sheets {} lumped {}",
            raster.pec_sheets.len(),
            raster.pec_lumped.len()
        );
        actual.push((name, h));
    }
    assert_eq!(actual, EXPECTED);
}
