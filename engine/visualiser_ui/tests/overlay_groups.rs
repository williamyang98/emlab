//! `SceneOverlay::group_by_declaration`: the PEC sheets and lumped elements of a meshed scene
//! gathered under the shape that made them.

use ec_fdtd_3d::{Aabb, ContinuousScene, Material, Mesher, SceneId, Shape};
use gpu_common::primitives::Axis3D;
use visualiser_ui::overlays::{OverlayHighlight, OverlayVisibility, SceneOverlay};

/// A ground sheet with an antipad, a barrel through it, and one resistor.
fn via_scene() -> (ContinuousScene, [ec_fdtd_3d::ShapeId; 2]) {
    let mut scene = ContinuousScene::new();
    scene.add(Material::fr4(), Shape::cuboid([0.0; 3], [4e-3, 4e-3, 2e-3]));
    let ground = scene.add(
        Material::pec(),
        Shape::sheet_xy(1e-3, (0.0, 4e-3), (0.0, 4e-3)),
    );
    scene.label(ground, "ground");
    scene.remove_from(
        Material::pec(),
        Shape::cylinder(Axis3D::Z, [2e-3, 2e-3, 1e-3], 0.7e-3, 0.4e-3),
    );
    let barrel = scene.add(
        Material::pec(),
        Shape::cylinder(Axis3D::Z, [2e-3, 2e-3, 1e-3], 0.3e-3, 2e-3),
    );
    scene.label(barrel, "barrel");
    scene.add_resistor(
        Aabb::cuboid([0.5e-3, 0.5e-3, 0.0], [0.5e-3, 0.5e-3, 1e-3]),
        Axis3D::Z,
        50.0,
    );
    (scene, [ground, barrel])
}

#[test]
fn sheets_and_pec_boxes_group_under_their_shape_and_single_elements_stay_loose() {
    let (scene, [ground, barrel]) = via_scene();
    let (discrete, report) = Mesher::new(20e9)
        .resolution(0.1e-3)
        .padding(0.5e-3)
        .mesh(&scene)
        .unwrap();
    let mut overlay = SceneOverlay::from_setup(&discrete);
    overlay.group_by_declaration(&scene, &report);

    let find = |id| {
        overlay
            .groups
            .iter()
            .find(|g| g.id == SceneId::Shape(id))
            .unwrap_or_else(|| panic!("no group for {id:?}"))
    };
    let g_ground = find(ground);
    assert_eq!(g_ground.label, "ground");
    assert_eq!(g_ground.kind_label, "PEC sheet");
    assert!(
        g_ground.pec_sheets.len() >= 2,
        "the antipad splits the plane"
    );
    assert!(g_ground.lumped.is_empty());
    assert_eq!(g_ground.size[2], 0, "a sheet group is flat");

    let g_barrel = find(barrel);
    assert_eq!(g_barrel.label, "barrel");
    assert!(g_barrel.pec_sheets.is_empty());
    assert!(g_barrel.lumped.len() >= 3);
    assert_eq!(g_barrel.tag(), format!("barrel · PEC ×{}", g_barrel.len()));
    // The barrel's group spans the whole stack (it runs through the board top to bottom).
    let top = report
        .grid
        .cell_at(cgmath::Vector3::new(2e-3, 2e-3, 1.95e-3))
        .unwrap();
    assert!(g_barrel.offset[2] + g_barrel.size[2] > top.z);

    // Members point back at their group, and nothing else does.
    for (g, idx) in [
        (g_ground, &g_ground.pec_sheets),
        (g_barrel, &g_barrel.lumped),
    ] {
        for &i in idx {
            let group = if g.pec_sheets.is_empty() {
                overlay.lumped_elements[i].group
            } else {
                overlay.pec_sheets[i].group
            };
            assert_eq!(group, Some(g.index));
        }
    }
    // The resistor made one element: it stays a loose row.
    let loose: Vec<_> = overlay
        .lumped_elements
        .iter()
        .filter(|e| e.group.is_none())
        .collect();
    assert_eq!(loose.len(), 1);
    assert!(loose[0].kind_label.contains('Ω') || loose[0].kind_label.contains("50"));

    // Picking a group survives clamping; a stale group index is cleared.
    let mut vis = OverlayVisibility {
        highlighted: Some(OverlayHighlight::Group(g_barrel.index)),
        ..OverlayVisibility::default()
    };
    vis.clamp_highlight(&overlay);
    assert!(vis.highlighted.is_some());
    vis.highlighted = Some(OverlayHighlight::Group(overlay.groups.len()));
    vis.clamp_highlight(&overlay);
    assert_eq!(vis.highlighted, None);
}

#[test]
fn an_overlay_from_another_mesh_stays_ungrouped() {
    let (scene, _) = via_scene();
    let mesh = |r| {
        Mesher::new(20e9)
            .resolution(r)
            .padding(0.5e-3)
            .mesh(&scene)
            .unwrap()
    };
    let (fine, _) = mesh(0.05e-3);
    let (_, coarse_report) = mesh(0.2e-3);
    let mut overlay = SceneOverlay::from_setup(&fine);
    overlay.group_by_declaration(&scene, &coarse_report);
    assert!(overlay.groups.is_empty());
    assert!(overlay.pec_sheets.iter().all(|p| p.group.is_none()));
    assert!(overlay.lumped_elements.iter().all(|e| e.group.is_none()));
}
