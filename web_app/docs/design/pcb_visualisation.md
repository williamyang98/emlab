# PCB & 3D Scene Visualisation

Architecture of the 3D PCB and EM scene visualisation stack across `ec_fdtd_3d`, `pcb_import`, `via_design`, and `visualiser_ui`.

## Two Complementary 3D Viewers

Both viewers share camera, triad, and MSAA helpers in `visualiser_ui::viewport_3d` (`OrbitCamera3d`, `draw_axis_triad`, `MsaaBlitPipeline`, `MsaaOffscreenTarget`), but serve distinct data models:

| Viewer | Input | Role |
| --- | --- | --- |
| `pcb_import::preview3d::BoardPreview3d` | Raw `PcbBoard` (Gerber/Excellon) | Fast full-board CAD inspection in 2 draw calls (opaque + translucent), 4× MSAA, native `CopperFeature` / `DrillHole` ray picking for the Entity Inspector, and projected 2D pad labels |
| `visualiser_ui::SceneComposer` (`SceneViewport`) | `ContinuousScene` + `DiscreteScene` + `MeshReport` | Cropped 3D FDTD simulation workbench: analytical CSG (`CsgGeomLayer`), meshed Yee grid (`YeeGridLayer`), 3D fields, radiation lobes, cutaways, and depth-tested gizmos (`GizmoLayer`) |

---

## Semantic Metadata & Live Colour Modes

Physical materials (`MaterialId`) remain minimal and deduplicated (one PEC, $N$ dielectrics). Visual semantics live separately in `ShapeMeta` on `ContinuousScene`, indexed by `ShapeId`:

- `label`: human-readable name (e.g. `"J1:2 Pad"`, `"Via (GND)"`)
- `net`: electrical net (e.g. `"/D+"`, `"/D-"`, `"GND"`)
- `layer`: PCB layer name (e.g. `"F.Cu"`, `"B.Cu"`, `"In1.Cu"`)
- `role`: `ShapeRole::{Trace, Pad, Pour, Via, Dielectric, Other}`
- `color`: default display colour (KiCad-style copper layer palette + gold vias)

Populated by `pcb_import::build_fdtd_scene` and `via_design::ViaConfig::build_scene`, this lets `GeometryInspector` switch colour modes instantaneously with **zero re-meshing**:

- **Material** — classic EM copper + dielectric view.
- **PCB Layer** — per-layer copper colours and gold vias (auto-selected when `ShapeMeta` is present).
- **Netlist** — distinct colour per net, with click-to-highlight and dimming of non-selected nets.

### GPU Colour Plumbing
- **Analytical Geometry (`CsgGeomLayer` / `shader_csg_raster.wgsl`)**: `GpuCsgOp::color_override` carries the active per-op RGBA (alpha `0` falls back to `MaterialVisual`).
- **Meshed Yee Grid (`YeeGridLayer` / `shader_yee_dda.wgsl`)**: `cell_colors` packs RGBA8 per volumetric cell in `[0..N]` and per zero-thickness PEC sheet face in `[N..2*N]` (activated by `cell_colors_mode.y != 0`), staying within WebGPU's 8-storage-buffer limit (`PIT-001`).
- **Inspector clutter suppression**: Greedy-merged `PecSheet` / `LumpedElement::Pec` strips remain an internal solver compression in `DiscreteScene::bake_simulation`, hidden by default in `GeometryInspector` (`show_lowered_gizmos: false`) so only user-declared features (`Port`, `Load`, `Source`, `Probe`, `FarField`) and net/layer highlights appear.

---

## Visual Axis Scaling (`X× / Y× / Z×`)

Thin PCBs ($22\text{ mm} \times 11\text{ mm} \times 1.6\text{ mm}$ with $35\ \mu\text{m}$ copper) are hard to inspect at 1:1. `Camera3D::axis_scale` (`[f32; 3]`, default `[1.0, 1.0, 1.0]`) applies a pure rendering transform through `PhysicalView` without mutating geometry, meshing, or physics:

- Vertex shaders (`shader_csg_raster.wgsl`) scale world positions by `axis_scale` before camera projection; raymarchers (`shader_yee_dda.wgsl`) and CPU ray picking (`PhysicalView::ray`) unscale rays by `1.0 / axis_scale`.
- Verified for exact agreement between `PhysicalView::project`, `PhysicalView::view_proj`, and `PhysicalView::ray` by `ray_project_and_view_proj_agree_with_nonuniform_axis_scale`.

---

## 4× MSAA in `SceneComposer`

`SceneComposer` defaults to `sample_count: 4` (`viewport_3d::MSAA_SAMPLES`) for resolvable colour formats (`Rgba8Unorm`, `Bgra8Unorm`, sRGB variants, `Rgba16Float`), falling back to `1` otherwise:

- Allocates a 4× MSAA colour attachment and a matching 4× shared `Depth32Float` buffer so `CsgGeomLayer`, `YeeGridLayer`, and `GizmoLayer` continue to depth-test against each other.
- Every layer pipeline (`ShaderCsgRaster`, `ShaderYeeDda`, `ShaderGizmoLines`, `ShaderVolumeRender`, `ShaderSlice3D`, `ShaderRadiationLobe`, and headless `OverlayLayer`) accepts `sample_count` so standalone/headless targets can still render at `1×`.
- Ends `SceneComposer::encode_render` with a zero-draw hardware MSAA resolve pass (`LoadOp::Load` + `StoreOp::Discard` + `resolve_target: Some(target_view)`).

---

## Preventing Z-Fighting with View-Space Depth Bias

PCB scenes have many **coplanar** surfaces: pads on traces, traces on pours, via barrels flush with copper layers, and copper flush with dielectric slabs. Both `shader_csg_raster.wgsl` and `pcb_import::preview3d::board3d.wgsl` resolve coplanar Z-fighting in the vertex shader without modifying physical vertex positions.

### Why Naive Offsets Fail
1. **World-space Z offsets** (e.g. shifting pads up by `eps` in Z) only separate horizontal (XY) faces — vertical coplanar sidewalls still fight, and thin features visibly bloat when viewed edge-on.
2. **Direct NDC-Z bias** (`clip_z -= eps * clip_w`) is amplified by the perspective depth derivative:
   $$\frac{\mathrm{d}z_{\text{ndc}}}{\mathrm{d}v_z} = \frac{f}{f - n}\frac{n}{v_z^2} \approx \frac{n}{v_z^2}$$
   Because $n \ll v_z$, subtracting even `5e-4` in NDC Z shifts view-space depth by $\Delta v_z \approx (v_z / n) \cdot 5\times 10^{-4} \cdot v_z$ — often **1–2 mm**, pulling vias *behind* a copper pour forward like an x-ray.

### The View-Space Depth Bias Formula
Instead of shifting $z_{\text{ndc}}$ directly, we assign each primitive a normalised priority $p \in [0, 1]$ and evaluate its depth as if it were at most a tiny fraction $\delta_{\max}$ closer along the view ray, **without changing $w_{\text{clip}} = v_z$** (so screen-space $(x, y)$ silhouettes never move):

$$v_{z,\text{depth}} = \max\!\bigl(v_z (1 - \delta_{\max}\, p),\; n\bigr)$$

$$z_{\text{clip}} = \frac{f}{f - n}\!\left(v_z - n\,\frac{v_z}{v_{z,\text{depth}}}\right)$$

After the GPU's perspective divide by $w_{\text{clip}} = v_z$:

$$z_{\text{ndc}} = \frac{z_{\text{clip}}}{v_z} = \frac{f}{f - n}\!\left(1 - \frac{n}{v_{z,\text{depth}}}\right)$$

This has four useful properties:
- **Bounded physical pull**: A surface is never pulled closer than $\delta_{\max}\, v_z$. With $\delta_{\max} = 4\times 10^{-4}$–$8\times 10^{-4}$, at $v_z = 30\text{ mm}$ the maximum shift is $12$–$24\ \mu\text{m}$ — smaller than a $35\ \mu\text{m}$ copper layer and $\sim 100\times$ smaller than a $1.6\text{ mm}$ board, so occluded vias never x-ray through pours.
- **Orientation-independent**: Works along the view ray, separating both horizontal faces and vertical sidewalls identically.
- **Zero silhouette distortion**: Because $x_{\text{clip}}$, $y_{\text{clip}}$, and $w_{\text{clip}} = v_z$ are untouched, projected pixel positions are exact.
- **Frustum-safe**: Guarded by `vz > near`, so vertices behind or crossing the near plane are clipped normally.

### Tight Near Plane + Translucent Hardware Bias
Because $\Delta z_{\text{ndc}} \approx (n / v_z)\,\delta_{\max}\, p$, the available `Depth32Float` resolution ($\text{ULP} \approx 6\times 10^{-8}$ near $z_{\text{ndc}} = 1$) scales directly with $n / v_z$:

- `Camera3D::physical_view` sets `near = (dist * 0.02).clamp(far * 1e-4, far * 2e-3)` ($20\times$ tighter than a naive `1e-4 * far` near plane), yielding $\sim 80$ ULPs of depth separation across the op list in `CsgGeomLayer`.
- `OrbitCamera3d::depth_range` uses `near = (dist * 0.05).max(1e-4)`, yielding $\sim 330$ ULPs in `BoardPreview3d`.
- Both renderers pair this with hardware `wgpu::DepthBiasState { constant: 2, slope_scale: 1.0, clamp: 0.0 }` on the **translucent** pass so translucent dielectrics step cleanly behind coplanar opaque copper at all viewing angles.

### Priority Assignment
- **`CsgGeomLayer` (`shader_csg_raster.wgsl`)**: Painter's order $p = \text{op\_index} / \text{op\_count}$ for `ROLE_ADD` ops ($\delta_{\max} = 8\times 10^{-4}$).
- **`BoardPreview3d` (`preview3d/mesh.rs` + `board3d.wgsl`)**: Semantic hierarchy `Pour` ($0.05\text{–}0.20$) $<$ `Trace` ($0.25\text{–}0.45$) $<$ `Pad` ($0.55\text{–}0.75$) $<$ `Via` ($0.85\text{–}1.00$) with a per-feature tie-breaker ($\delta_{\max} = 4\times 10^{-4}$), and $p = 0$ for translucent dielectric slabs.

---

## Deferred Note: Greedy PEC Packing in `DiscreteScene`

`DiscreteScene::bake_simulation` keeps greedy-merged `PecSheet` / `LumpedElement::Pec` boxes as an internal GPU-baking compression. Only replace them with a packed edge-PEC bitmask if profiling on large 4–8 layer cropped PCBs shows `solid_pec_edges` or `kernel_apply_edge_overrides` as a measurable bottleneck.
