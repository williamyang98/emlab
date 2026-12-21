# PCB & 3D Scene Visualisation Cleanup

Design notes and phased plan for evolving the `ContinuousScene` → `Mesher` → `DiscreteScene` / `MeshReport` → `visualiser_ui` pipeline after building the Gerber/Excellon PCB importer (`pcb_import`).

## Motivation

Building `pcb_import` (and scaling `via_3d` to multi-layer differential via transitions) surfaced several friction points in how 3D scenes are represented, inspected, and rendered in `visualiser_ui`:

1. **Monochrome copper across layers and vias**: `Material` bundles physical properties ($\varepsilon_r, \sigma, \mu_r$) with a single `MaterialVisual` colour, and `ContinuousScene::material_id` deduplicates identical materials. Every copper layer (`F.Cu`, `B.Cu`, `In1.Cu`, ...) and every PTH via barrel shares the same `MaterialId` and renders in the same colour.
2. **No first-class netlist / layer / role metadata**: `ContinuousScene` only stores a free-form `HashMap<SceneId, String>` label. Neither the Analytical Geometry view (`CsgGeomLayer`) nor the Meshed Yee Grid (`YeeGridLayer`) can colour by PCB layer (e.g., KiCad red/blue/green/purple + gold vias) or highlight a net (`/D+`, `/D-`, `GND`) across layers and vias.
3. **Solver-internal PEC packing leaks into the UI**: `Mesher` greedy-merges PEC sheet cells into `Vec<PecSheet>` and volumetric PEC cells into `Vec<LumpedElement>` (`LumpedKind::Pec`) so `DiscreteScene::bake_simulation` dispatches fewer GPU edge-override kernels. Exposing hundreds or thousands of those greedy strips in `MeshReport::Trace::elements` and `GeometryInspector` makes complex boards and via structures noisy and confusing.
4. **Thin boards are hard to inspect at 1:1 scale**: A $22\text{ mm} \times 11\text{ mm} \times 1.6\text{ mm}$ PCB with $35\ \mu\text{m}$ copper layers is visually flat at true 1:1 scale. `via_design` and `pcb_import::preview3d` each implemented bespoke Z-stretching, whereas `SceneViewport` has no general visual axis scaling.

---

## Current Architecture (Baseline)

- **`ec_fdtd_3d::ContinuousScene`**:
  - Painter's-order `Vec<CsgOp>` (`Add { shape, material }`, `Remove { shape, target, fill }`).
  - Supports 3D solids (`Box`, `Cylinder`, `Sphere`, `Frustum`, `Transformed`), rectangular planar sheets (`Sheet`), and arbitrary 2D-profile primitives (`Extruded2d`, `Sheet2d` with `Profile2d::{Polygon, Capsule, RoundedRect}`).
- **`ec_fdtd_3d::Mesher` & `MeshReport`**:
  - Already records per-cell ownership (`MeshReport::owners: Array3<Option<ShapeId>>`) and per-sheet-face ownership (`SheetPlane::owners: Vec<Option<ShapeId>>`).
  - Emits greedy-merged `PecSheet` rectangles and `LumpedElement::Pec` boxes into `DiscreteScene` for GPU baking.
- **`visualiser_ui::scene_pack::PackedYeeGrid`**:
  - Packs one `u32` per cell: bits `0..15` = `MaterialId`, bits `16..18` = `PEC_FACE_NEG_{X,Y,Z}` (3 boolean flags), bits `19..31` = currently unused.
  - Because PEC sheet faces only carry 3 boolean bits, `YeeGridLayer` renders every sheet face with one uniform `pec_color`.
- **`visualiser_ui::viewport_3d`**:
  - Shared `OrbitCamera3d`, basis-agnostic clickable spinning `draw_axis_triad`, and `MsaaBlitPipeline` / `MsaaOffscreenTarget` already unified across `SceneViewport`, `pcb_import::preview3d`, and `via_design::preview3d`.

---

## Architectural Decisions

### 1. Keep `Add`/`Remove` CSG in `ContinuousScene`
- **Decision**: Retain `CsgOp::Add` / `CsgOp::Remove` alongside `Shape::Extruded2d` and `Shape::Sheet2d`.
- **Rationale**:
  - Gerber itself is a painter's-order Dark/Clear (`Add`/`Remove`) format.
  - `ec_fdtd_3d` also models non-PCB 3D RF hardware (waveguides, horn/patch/slot antennas, coax transitions, phased arrays) where general 3D CSG is required.
  - `Extruded2d` and `Sheet2d` bridge PCB vector geometry into `ContinuousScene` without losing 3D generality.

### 2. Separate Semantic Metadata from Physical `Material`
- **Decision**: Introduce an optional lightweight `ShapeMeta` (or `TagId` palette) on `ContinuousScene`, indexed by `ShapeId`:
  - `label: Option<String>` (human-readable name, e.g. `"J1:2 Pad"`, `"Via (GND)"`)
  - `net: Option<String>` (electrical net, e.g. `"/D+"`, `"/D-"`, `"GND"`)
  - `layer: Option<String>` (PCB copper/dielectric layer, e.g. `"F.Cu"`, `"B.Cu"`, `"In1.Cu"`)
  - `role: Option<ShapeRole>` (`Trace`, `Pad`, `Pour`, `Via`, `Dielectric`, `Other`)
  - `color: Option<[f32; 4]>` (default display colour, e.g. KiCad layer palette + gold for vias)
- **Rationale**:
  - Physics stays minimal (1 PEC material, $N$ dielectrics).
  - Visualisation can switch colouring modes live with **zero re-meshing**:
    - **By Material** (classic EM view: copper + FR-4)
    - **By Layer** (KiCad-style: red `F.Cu`, blue `B.Cu`, green/purple inner layers, gold vias)
    - **By Net** (distinct colour per net + click-to-highlight across both analytical and meshed views)

### 3. Keep Greedy PEC Packing in `DiscreteScene`, Hide It from the Inspector
- **Decision**: Do **not** rewrite `DiscreteScene::bake_simulation` right away. Keep greedy `PecSheet` / `LumpedElement::Pec` merging as an internal solver compression, and decouple `GeometryInspector` from it.
- **Rationale**:
  - Greedy packing reduces ~50k cell edges to ~1k GPU kernel launches and is already covered by golden-hash tests.
  - What confused the UI was listing those internal greedy boxes as user-facing elements and drawing combined bboxes around them.
  - Instead, `GeometryInspector` should group and highlight directly by `ShapeId` / `net` / `layer` using `MeshReport::owners` and `SheetPlane::owners`, and only list real user-declared features (`Port`, `LinePort`, `Load`, `Source`, `Probe`, `FarField`) as elements.

### 4. Colour & Highlight Cells and Sheet Faces via Compact Tag IDs
- **Decision**: Pack a compact `tag_id` / `color_id` palette index in `PackedYeeGrid` (using the free bits in `cell_data` for solid cells, plus a compact per-sheet-face tag buffer or packed colour table for zero-thickness PEC sheets) so `shader_yee_dda.wgsl` and `shader_csg_raster.wgsl` both support:
  - Per-layer colours (red/blue/green/purple copper, gold vias)
  - Per-net highlighting / dimming of non-selected nets
  - Selection highlighting of the exact owned cells/faces without drawing noisy greedy-box wireframes.

### 5. General Visual Axis Scaling (`X× / Y× / Z×`)
- **Decision**: Add `axis_scale: [f32; 3]` (default `[1.0, 1.0, 1.0]`) to `WorldFrame` / `SceneViewport` as a pure rendering transform.
- **Rationale**:
  - Stretches all composable layers (`CsgGeomLayer`, `YeeGridLayer`, `VolumeLayer`, `Slice3DLayer`, `GizmoLayer`) consistently without mutating geometry, meshing, or simulation physics.
  - CPU ray picking simply unscales the ray by `1.0 / axis_scale` before intersecting scene coordinates.

---

## Phased Implementation Checklist

### Phase 1 — Semantic Metadata & Inspector Cleanup (Small, ~1 session)
- [x] Add `ShapeRole` and `ShapeMeta` (`net`, `layer`, `role`, `color`) to `ec_fdtd_3d::scene::ContinuousScene` (builder methods `set_meta` / `meta(ShapeId)`), keeping backwards compatibility with `scene.label(...)`.
- [x] Populate `ShapeMeta` in `pcb_import::build_fdtd_scene` (layer name, net name, `Trace`/`Pad`/`Pour`/`Via` role, KiCad-style layer & gold via default colours) and `via_design` (`ViaConfig::build_scene`).
- [x] Update `GeometryInspector` to hide internal greedy `PecSheet` / `LumpedElement::Pec` strips by default (`show_lowered_gizmos: false`), keeping only user-declared `Port`/`Load`/`Source`/`Probe`/`FarField` features visible unless toggled on.
- [x] Add a netlist / layer filter & highlight selector in `GeometryInspector` (mirroring `Board Inspector`).

### Phase 2 — Layer & Net Colouring in Analytical & Meshed Views (Medium, ~1–2 sessions)
- [x] Pass per-op effective colour (from `Material` / `Layer` / `Net` colour mode + highlight/dim state) into `GpuCsgOp::color_override` in `CsgGeomLayer` / `shader_csg_raster.wgsl`.
- [x] Extend `YeeGridLayer` and `shader_yee_dda.wgsl` (`cell_colors[N..2*N]` + `cell_colors_mode.y`) so both volumetric cells and zero-thickness PEC sheet faces resolve their colour from the active `ColorBy` mode (`Material`, `Layer`, `Net`) and highlight selected nets/layers cleanly.
- [x] Add a `Colour by: Material | PCB Layer | Netlist` switcher in `GeometryInspector` (switching instantaneously without re-meshing).
- [ ] **Visual Z-fighting follow-up**: Evaluate whether to add an optional visual-only depth/Z epsilon (or role-based Z hierarchy like `pcb_import::preview3d`) in `CsgGeomLayer` / `shader_csg_raster.wgsl` so coplanar copper features on the same layer (e.g. pour + traces + pads, or copper touching dielectric faces) never Z-fight in Analytical Geometry when viewed closely, without affecting solver physics.

### Phase 3 — Visual Axis Scaling in `SceneViewport` (Small–Medium, ~1 session)
- [x] Add `axis_scale: [f32; 3]` to `Camera3D` / `PhysicalView` / `SceneViewport` (with compact `X×` / `Y×` / `Z×` controls + `1:1` reset under Camera).
- [x] Apply `axis_scale` in `PhysicalView` projection/ray unprojection, `shader_csg_raster.wgsl`, and `shader_yee_dda.wgsl` so all layers and ray-picking stay aligned.
- [x] Add a unit test (`ray_project_and_view_proj_agree_with_nonuniform_axis_scale`) verifying agreement under non-uniform `axis_scale` (`[1.0, 1.0, 4.0]`).

### Phase 4 — Optional Solver Cleanup (Defer unless profiled as a bottleneck)
- [ ] Benchmark `DiscreteScene::bake_simulation` on large 4–8 layer cropped PCBs; only replace greedy `LumpedElement::Pec` boxes with a packed edge-PEC bitmask if `solid_pec_edges` or `kernel_apply_edge_overrides` becomes a measurable bottleneck.
