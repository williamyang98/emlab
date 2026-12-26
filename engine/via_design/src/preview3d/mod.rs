//! [`Via3dPreview`]: a small, cheap 3D view of a via design, rasterised on the GPU with a depth
//! buffer and see-through layers, orbited with the mouse and annotated with egui.
//!
//! It draws [`ViaConfig::preview`]: the board the simulation is built from, with the layers
//! stretched so thin ones stay visible. The image is only rendered again when the design, the
//! camera, the size, the opacities or the background change; otherwise the last one is shown.
//!
//! [`Via3dPreview::edit`] also lets the return vias be dragged round their ring: pressing on one
//! turns the camera to look straight down for the drag, and back on release.
//!
//! [`Via3dPreview::set_editing`] puts the spotlight on the parameter being edited elsewhere on the
//! page (see [`Editing`]), until it is called with `None`.
//!
//! Call [`install`] once with egui's render state before showing a preview.

mod drawing;
mod gpu;
pub mod mesh;
mod spotlight;

use std::f64::consts::TAU;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use cgmath::{InnerSpace, Matrix4, Point3, SquareMatrix as _, Vector3, Vector4};
use egui::{
    Align, Align2, Color32, FontId, Layout, Pos2, Rect, Sense, Shape, Stroke, Ui, UiBuilder, Vec2, pos2, vec2,
};
use pcb_stackup::{LengthUnit, PcbTheme};
use visualiser_ui::ui::{checkbox, icon_text, icons, slider, toolbar_group};

use crate::{
    BoardSide, FeedEnd, ViaConfig,
    ring_drag::RingDrag,
    preview::{Annotation, Dimension, Features, ViaPreview, ZStretch},
};

use self::{
    gpu::{Frame, FrameKey, Globals, Renderer},
    mesh::{CpuMesh, build_mesh_with_theme},
    spotlight::{Glide, Shown},
};
pub use self::spotlight::Editing;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Installs the preview's pipelines into egui's renderer, for its own target format. Does
/// nothing if they are already there.
pub fn install(render_state: &egui_wgpu::RenderState) {
    let mut renderer = render_state.renderer.write();
    if renderer.callback_resources.get::<Renderer>().is_none() {
        let resources = Renderer::new(&render_state.device, render_state.target_format);
        renderer.callback_resources.insert(resources);
    }
}

/// How many times preview `id` has rendered its image (`None` before its first frame, or
/// without [`install`]).
pub fn render_count(render_state: &egui_wgpu::RenderState, id: u64) -> Option<u64> {
    render_state.renderer.read().callback_resources.get::<Renderer>()?.renders(id)
}

/// Frees the GPU buffers and textures of preview `id`, when the widget is dropped for good.
pub fn forget(render_state: &egui_wgpu::RenderState, id: u64) {
    if let Some(r) = render_state.renderer.write().callback_resources.get_mut::<Renderer>() {
        r.forget(id);
    }
}

/// A standard direction to look from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewView {
    /// From above the front left corner.
    Iso,
    /// Straight down.
    Top,
    /// From the front, across the traces.
    Front,
    /// From the port 1 end, along the traces.
    Side,
}

impl PreviewView {
    pub const ALL: [Self; 4] = [Self::Iso, Self::Top, Self::Front, Self::Side];

    pub fn label(self) -> &'static str {
        match self {
            Self::Iso => "Iso",
            Self::Top => "Top",
            Self::Front => "Front",
            Self::Side => "Side",
        }
    }

    fn angles(self) -> (f32, f32) {
        let deg = f32::to_radians;
        match self {
            Self::Iso => (deg(-115.0), deg(28.0)),
            Self::Top => (deg(-90.0), deg(89.5)),
            Self::Front => (deg(-90.0), 0.0),
            Self::Side => (deg(180.0), 0.0),
        }
    }
}

/// What the view focuses on: it zooms to fit it, draws it solid and everything else faint, and
/// shows only its dimensions and labels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Focus {
    /// The whole board, as it is.
    #[default]
    All,
    /// The traces.
    Signal,
    /// The planes and pour.
    Ground,
    /// The via, its stubs and pads, and its return vias.
    Vias,
    /// The stitching fence.
    Fence,
}

impl Focus {
    pub const ALL: [Self; 5] = [Self::All, Self::Signal, Self::Ground, Self::Vias, Self::Fence];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Signal => "Signal",
            Self::Ground => "Ground",
            Self::Vias => "Vias",
            Self::Fence => "Fence",
        }
    }

    /// The features it shows.
    pub fn features(self) -> Features {
        match self {
            Self::All => Features::ALL,
            Self::Signal => Features::SIGNAL,
            Self::Ground => Features::GROUND,
            Self::Vias => Features::VIAS,
            Self::Fence => Features::FENCE,
        }
    }
}
/// How faint what's out of focus is drawn.
const OUT_OF_FOCUS: f32 = 0.12;
/// How faint the layers are drawn while a parameter is edited: seen from above, they add up.
const SHEETS_OUT_OF_FOCUS: f32 = 0.025;

/// Orbits a point of the board with an orthographic camera, so sizes read the same across the
/// view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitCamera {
    /// Round `z`, from `+x` (radians).
    pub yaw: f32,
    /// Above the board's plane (radians).
    pub pitch: f32,
    /// 1 fits the whole board.
    pub zoom: f32,
    /// The point it looks at, in model units (the board in a unit sphere at the origin).
    pub target: [f32; 3],
}

impl OrbitCamera {
    /// Looking from `view` at the whole board.
    pub fn view(view: PreviewView) -> Self {
        let (yaw, pitch) = view.angles();
        Self { yaw, pitch, zoom: 1.0, target: [0.0; 3] }
    }

    /// Looking from `view`, keeping the framing.
    pub fn turned_to(self, view: PreviewView) -> Self {
        let (yaw, pitch) = view.angles();
        Self { yaw, pitch, ..self }
    }

    /// From the target towards the camera.
    pub fn eye_direction(&self) -> Vector3<f32> {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vector3::new(cp * cy, cp * sy, sp)
    }

    /// Model units to clip space, for a view `aspect` wide per unit height.
    pub fn view_proj(&self, aspect: f32) -> Matrix4<f32> {
        let eye = self.eye_direction();
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        // Square to the eye direction, so looking straight down still has an up.
        let up = Vector3::new(-sp * cy, -sp * sy, cp);
        let target = Point3::from(self.target);
        let view = Matrix4::look_at_rh(target + 3.0 * eye, target, up);
        let half = 1.05 / self.zoom.max(1e-3);
        let (hw, hh) = if aspect >= 1.0 { (half * aspect, half) } else { (half, half / aspect) };
        // Orthographic, depth to 0..1 as wgpu wants.
        let (near, far) = (0.5, 5.5);
        #[rustfmt::skip]
        let proj = Matrix4::new(
            1.0 / hw, 0.0, 0.0, 0.0,
            0.0, 1.0 / hh, 0.0, 0.0,
            0.0, 0.0, -1.0 / (far - near), 0.0,
            0.0, 0.0, -near / (far - near), 1.0,
        );
        proj * view
    }

    fn is_top(&self) -> bool {
        self.pitch > 1.5
    }
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self::view(PreviewView::Iso)
    }
}

/// How the preview looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreviewSettings {
    /// Of the dielectric, 0 (not drawn) to 1 (solid).
    pub dielectric_opacity: f32,
    /// See-through planes and pour, or solid copper.
    pub see_through_copper: bool,
    pub labels: bool,
    pub dimensions: bool,
    /// Dimensions as lengths, or as the symbols of the page's parameter fields.
    pub numeric: bool,
}

impl Default for PreviewSettings {
    fn default() -> Self {
        Self {
            dielectric_opacity: 0.22,
            see_through_copper: true,
            labels: true,
            dimensions: true,
            numeric: false,
        }
    }
}

impl PreviewSettings {
    /// Nothing but the board: for a thumbnail.
    pub fn bare() -> Self {
        Self { labels: false, dimensions: false, ..Self::default() }
    }

    fn opacity(&self) -> [f32; 4] {
        let (planes, pour) = if self.see_through_copper { (0.43, 0.5) } else { (1.0, 1.0) };
        [self.dielectric_opacity.clamp(0.0, 1.0), planes, pour, 0.0]
    }
}

/// The design last drawn, with the trace widths in use (a 2D solve landing changes them).
type DesignKey = (ViaConfig, [Option<f64>; 2], Option<ZStretch>);

/// What the last design drew.
struct Drawn {
    preview: ViaPreview,
    mesh: Arc<CpuMesh>,

    /// Each return via's centre on the top of its drill (drawn metres), with its half width.
    ring: Vec<(Vector3<f64>, f64)>,
    /// Each barrel's centre.
    barrels: Vec<(f64, f64)>,
}

/// A return via being dragged, and the camera to go back to on release.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ViaDrag {
    ring: RingDrag,
    camera: OrbitCamera,
}

/// A 3D preview of a via design. See the module docs.
pub struct Via3dPreview {
    id: u64,
    pub camera: OrbitCamera,
    pub settings: PreviewSettings,
    /// How the board's height is drawn; `None` for true scale.
    pub stretch: Option<ZStretch>,
    design: Option<DesignKey>,
    drawn: Result<Drawn, String>,
    generation: u64,
    /// Where the last frame was drawn, and its projection.
    last: Option<(Rect, Matrix4<f32>)>,
    drawn_labels: Vec<String>,
    drawn_rings: Vec<Vec<Pos2>>,
    drag: Option<ViaDrag>,
    /// The parameter in the spotlight.
    editing: Option<Editing>,
    /// The parameter whose dimension is marked where it is, without turning the camera or fading the rest.
    pub pointed: Option<Editing>,
    /// The user's own view, while the camera is in the spotlight or on its way back.
    own_camera: Option<OrbitCamera>,
    /// On its way to the spotlight or back; kept once it's there.
    glide: Option<Glide>,
    focus: Focus,
    /// Fit what's in focus to the view, from whatever direction it's seen: until zoomed.
    fitted: bool,
    /// Whether it has its buttons along the top (and keeps the picture clear of them).
    controls: bool,
    /// Active shared PCB colour theme used when building the preview mesh.
    pcb_theme: PcbTheme,
}

impl Default for Via3dPreview {
    fn default() -> Self {
        Self::new()
    }
}

impl Via3dPreview {
    pub fn new() -> Self {
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            camera: OrbitCamera::default(),
            settings: PreviewSettings::default(),
            stretch: Some(ZStretch::default()),
            design: None,
            drawn: Err("no design yet".to_owned()),
            generation: 0,
            last: None,
            drawn_labels: Vec::new(),
            drawn_rings: Vec::new(),
            drag: None,
            editing: None,
            pointed: None,
            own_camera: None,
            glide: None,
            focus: Focus::All,
            fitted: true,
            controls: true,
            pcb_theme: PcbTheme::default(),
        }
    }

    /// A still picture of the whole board from the isometric view, without buttons, labels or
    /// dimensions: for a thumbnail, drawn with [`Self::paint`].
    pub fn thumbnail() -> Self {
        Self { settings: PreviewSettings::bare(), controls: false, ..Self::new() }
    }

    /// The id [`render_count`] takes.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The drawn board, or why there is none.
    pub fn preview(&self) -> Result<&ViaPreview, &str> {
        self.drawn.as_ref().map(|d| &d.preview).map_err(String::as_str)
    }

    /// The labels and dimensions the last frame drew; those that would have overlapped one
    /// are left out.
    pub fn drawn_labels(&self) -> &[String] {
        &self.drawn_labels
    }

    /// The circles the return vias sit on, one per barrel, as points on the screen: those the last
    /// frame drew.
    pub fn drawn_rings(&self) -> &[Vec<Pos2>] {
        &self.drawn_rings
    }

    /// Whether a return via is being dragged.
    pub fn is_dragging_via(&self) -> bool {
        self.drag.is_some()
    }

    /// Draws `config` from now on. Cheap when nothing changed.
    pub fn set_config(&mut self, config: &ViaConfig) {
        let widths = [FeedEnd::Entry, FeedEnd::Exit].map(|end| config.trace_width_at(end).ok());
        let key = (config.clone(), widths, self.stretch);
        if self.design.as_ref() == Some(&key) {
            return;
        }
        self.drawn = config.preview(self.stretch).map(|preview| {
            let mesh = Arc::new(build_mesh_with_theme(&preview, self.pcb_theme));
            let ring = ring_tops(config, &preview);
            Drawn { preview, mesh, ring, barrels: config.barrel_centres() }
        });
        self.design = Some(key);
        self.generation += 1;
    }

    /// Puts the spotlight on the parameter being edited, or with `None` ends it. The camera glides
    /// there from the user's own view, and back to it.
    pub fn set_editing(&mut self, editing: Option<Editing>) {
        if self.editing == editing {
            return;
        }
        self.editing = editing;
        self.glide = None;
        if editing.is_some() {
            self.own_camera.get_or_insert(self.camera);
        }
    }

    /// The user's own view: where the camera is when nothing is being edited.
    pub fn own_camera(&self) -> OrbitCamera {
        self.own_camera.unwrap_or(self.camera)
    }

    /// Moves the camera along on its way to what is being edited, or back.
    fn follow_spotlight(&mut self, ui: &Ui, rect: Rect, unit: LengthUnit) {
        let (Some(own), Ok(_)) = (self.own_camera, &self.drawn) else {
            return;
        };
        let now = ui.input(|i| i.time);
        let to = match (self.editing, self.glide) {
            // Stay put while the value changes, so the change is what's seen, until it no longer
            // fits well.
            (Some(_), Some(glide))
                if (0.25..=0.98).contains(&self.reach(ui, rect, unit, glide.to)) =>
            {
                glide.to
            }
            (Some(editing), _) => self.fit(ui, rect, unit, own.turned_to(editing.view()), 0.7),
            (None, _) if self.fitted => self.fit(ui, rect, unit, own, 0.88),
            (None, _) => own,
        };
        let mut glide = match self.glide {
            // The way back follows a board still changing.
            Some(glide) if glide.to == to || self.editing.is_none() => Glide { to, ..glide },
            _ => {
                let inner = self.last.map_or_else(|| self.frame(ui, rect, unit, &self.camera).0, |(r, _)| r);
                let from_inner = inner.translate(-rect.min.to_vec2());
                Glide { from: self.camera, from_inner, to, started: now, progress: 0.0 }
            }
        };
        self.camera = glide.at(now);
        self.glide = Some(glide);
        if !glide.arrived() {
            ui.ctx().request_repaint();
        } else if self.editing.is_none() {
            self.end_spotlight(to);
        }
    }

    /// The user's view is `camera` again.
    fn end_spotlight(&mut self, camera: OrbitCamera) {
        self.camera = camera;
        self.editing = None;
        self.own_camera = None;
        self.glide = None;
    }

    /// What is drawn as usual, with the rest faint.
    fn shown(&self) -> Shown {
        self.editing.map_or(Shown::Focus(self.focus.features()), Shown::Edit)
    }

    /// Focuses on `focus`, keeping the direction, and fits it to the view.
    pub fn set_focus(&mut self, focus: Focus) {
        self.focus = focus;
        self.fitted = true;
    }

    pub fn focus(&self) -> Focus {
        self.focus
    }

    /// Where a point of the drawn board (metres, stretched) was on screen in the last frame.
    pub fn project(&self, point: Vector3<f64>) -> Option<Pos2> {
        let (rect, view_proj) = self.last?;
        let mesh = &self.drawn.as_ref().ok()?.mesh;
        Some(ndc_to_screen(rect, view_proj * mesh.to_model(point).extend(1.0)))
    }

    /// Shows the preview `size` big, without editing: drag to orbit, scroll to zoom,
    /// double-click for the isometric view again.
    pub fn show(&mut self, ui: &mut Ui, size: Vec2, unit: LengthUnit) -> egui::Response {
        self.show_inner(ui, size, unit, None).0
    }

    /// [`Self::show`] for `config`, whose return vias can also be dragged round their ring.
    /// Returns whether `config` changed.
    pub fn edit(&mut self, ui: &mut Ui, config: &mut ViaConfig, size: Vec2, unit: LengthUnit) -> (egui::Response, bool) {
        self.set_config(config);
        let out = self.show_inner(ui, size, unit, Some(config));
        if out.1 {
            self.set_config(config);
        }
        out
    }

    fn show_inner(
        &mut self,
        ui: &mut Ui,
        size: Vec2,
        unit: LengthUnit,
        mut config: Option<&mut ViaConfig>,
    ) -> (egui::Response, bool) {
        let theme = pcb_stackup::ui::active_pcb_theme(ui.ctx());
        if self.pcb_theme != theme {
            self.pcb_theme = theme;
            if let Ok(drawn) = &mut self.drawn {
                drawn.mesh = Arc::new(build_mesh_with_theme(&drawn.preview, theme));
                self.generation += 1;
            }
        }
        let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let mut changed = false;

        // Taking hold of the preview ends an edit elsewhere.
        if response.is_pointer_button_down_on()
            && let Some(own) = self.own_camera
        {
            ui.memory_mut(|m| {
                if let Some(id) = m.focused() {
                    m.surrender_focus(id);
                }
            });
            self.end_spotlight(own);
        }
        self.follow_spotlight(ui, rect, unit);

        // A press on a return via drags it, looking straight down.
        let hovered_via = response
            .hover_pos()
            .or(response.interact_pointer_pos())
            .and_then(|p| self.via_at(p));
        if response.drag_started()
            && config.is_some()
            && let (Some(i), Some(cfg)) = (hovered_via, config.as_deref())
            && let Ok(deg) = cfg.return_via_angles_deg()
        {
            let n_plus = if cfg.is_differential() { deg.len() } else { usize::MAX };
            let ring = RingDrag::start(&deg, i % n_plus.min(deg.len().max(1)), i >= n_plus);
            let saved = self.camera;
            if !self.camera.is_top() {
                self.camera = self.camera.turned_to(PreviewView::Top);
                self.refit(ui, rect, unit, true);
                // Keep the grabbed via under the pointer.
                if let (Some(p), Ok(d)) = (response.interact_pointer_pos(), &self.drawn) {
                    let (top, _) = d.ring[i];
                    let (inner, vp, _) = self.viewport(ui, rect, unit);
                    if let Some(under) = unproject(inner, vp, p, d.mesh.to_model(top).z) {
                        let via = d.mesh.to_model(top);
                        for k in 0..2 {
                            self.camera.target[k] += via[k] - under[k];
                        }
                    }
                }
            }
            self.drag = Some(ViaDrag { ring, camera: saved });
        }
        if let (Some(drag), Some(cfg), Some(p), Ok(d)) =
            (self.drag, config.as_deref_mut(), response.interact_pointer_pos(), &self.drawn)
            && response.dragged()
        {
            let (inner, vp, _) = self.viewport(ui, rect, unit);
            let plane = d.ring.first().map_or(0.0, |(top, _)| d.mesh.to_model(*top).z);
            if let Some(m) = unproject(inner, vp, p, plane) {
                let world = d.mesh.centre + m.cast::<f64>().unwrap() / d.mesh.scale;
                let (cx, cy) = d.barrels[usize::from(drag.ring.on_minus).min(d.barrels.len() - 1)];
                let mut deg = (world.y - cy).atan2(world.x - cx).to_degrees();
                if drag.ring.on_minus {
                    deg = -deg;
                }
                changed |= drag.ring.apply(cfg, (deg * 2.0).round() / 2.0);
            }
        }
        if response.drag_stopped()
            && let Some(drag) = self.drag.take()
        {
            self.camera = drag.camera;
        }

        // Otherwise drag orbits, scroll zooms.
        if self.drag.is_none() && self.own_camera.is_none() {
            if response.dragged() {
                let d = response.drag_delta();
                self.camera.yaw -= d.x * 0.01;
                self.camera.pitch = (self.camera.pitch + d.y * 0.01).clamp(-1.55, 1.55);
            }
            if response.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll != 0.0 {
                    self.camera.zoom = (self.camera.zoom * (scroll * 0.002).exp()).clamp(0.3, 60.0);
                    self.fitted = false;
                }
            }
            if response.double_clicked() {
                self.camera = OrbitCamera::view(PreviewView::Iso);
                self.fitted = true;
            }
        }
        if config.is_some() && (hovered_via.is_some() || self.drag.is_some()) {
            ui.ctx().set_cursor_icon(if self.drag.is_some() {
                egui::CursorIcon::Grabbing
            } else {
                egui::CursorIcon::Grab
            });
        }

        self.paint(ui, rect, unit);
        self.controls_ui(ui, rect);
        (response, changed)
    }

    /// Draws the preview into `rect` without taking any input: for a thumbnail, or a frame of
    /// [`Self::show`].
    pub fn paint(&mut self, ui: &Ui, rect: Rect, unit: LengthUnit) {
        let painter = ui.painter_at(rect);
        let visuals = ui.visuals().clone();
        let bg = visuals.extreme_bg_color;
        self.drawn_labels.clear();
        self.drawn_rings.clear();
        self.refit(ui, rect, unit, false);
        let (inner, view_proj, plan) = self.viewport(ui, rect, unit);
        match &self.drawn {
            Ok(d) => {
                painter.rect_filled(rect, 0.0, bg);
                let eye = self.camera.eye_direction();
                let mut order: Vec<usize> = (0..d.mesh.translucent.len()).collect();
                order.sort_by(|&a, &b| {
                    let depth = |k: usize| Vector3::from(d.mesh.translucent[k].centre).dot(eye);
                    depth(a).total_cmp(&depth(b))
                });
                let ppp = ui.ctx().pixels_per_point();
                let size_px = [
                    (inner.width() * ppp).round().max(1.0) as u32,
                    (inner.height() * ppp).round().max(1.0) as u32,
                ];
                let light = (eye + Vector3::new(0.3, -0.2, 0.6)).normalize();
                let key = FrameKey {
                    generation: self.generation,
                    size: size_px,
                    globals: Globals {
                        view_proj: view_proj.into(),
                        light: [light.x, light.y, light.z, 0.0],
                        opacity: self.settings.opacity(),
                        focus: match self.shown() {
                            // Everything at once is no focus at all.
                            Shown::Focus(Features::ALL) => [0.0; 4],
                            Shown::Focus(features) => {
                                [f32::from(features.bits()), OUT_OF_FOCUS, 0.0, OUT_OF_FOCUS]
                            }
                            Shown::Edit(editing) => [
                                f32::from(editing.features().bits()),
                                OUT_OF_FOCUS,
                                editing.layer().map_or(0.0, |l| l as f32 + 1.0),
                                SHEETS_OUT_OF_FOCUS,
                            ],
                        },
                    },
                    order,
                    // egui draws gamma-encoded values into a non-sRGB target.
                    clear: bg.to_normalized_gamma_f32(),
                };
                painter.add(egui_wgpu::Callback::new_paint_callback(
                    inner,
                    Frame { id: self.id, mesh: d.mesh.clone(), key },
                ));
                self.last = Some((inner, view_proj));
                self.drawn_rings = self.rings(d, inner, view_proj);
                let ink = visuals.text_color();
                for ring in &self.drawn_rings {
                    // On a faint band of the background, to stand out from copper of any colour.
                    let band = Stroke::new(3.0, bg.gamma_multiply(0.6));
                    painter.add(Shape::line(ring.clone(), band));
                    painter.extend(Shape::dashed_line(ring, Stroke::new(1.5, ink), 6.0, 4.0));
                }
                let mut annotate = Annotator::new(&painter, rect, inner, view_proj, &d.mesh, &visuals);
                if let (Some(pointed), None) = (self.pointed, self.editing) {
                    annotate.pointed(&d.preview, unit, pointed);
                }
                // A drawing's dimensions round the picture first, then the labels where there's
                // room: ports, stubs and the ring before the layers. Inside a drawing the layers
                // are named inside the board's edge, where the dimensions leave room.
                if let Some(plan) = &plan {
                    let (taken, drawn) =
                        drawing::draw(plan, &painter, &d.preview, &d.mesh, inner, view_proj, ink, bg);
                    annotate.taken.extend(taken);
                    annotate.drawn.extend(drawn);
                    annotate.inside = true;
                }
                if self.settings.labels {
                    annotate.labels(&d.preview, unit, self.settings.numeric, self.shown());
                }
                self.drawn_labels = annotate.drawn;
            }
            Err(e) => {
                painter.rect_filled(rect, 0.0, bg);
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    format!("Can't draw this design: {e}"),
                    FontId::proportional(12.0),
                    visuals.warn_fg_color,
                );
                self.last = None;
            }
        }
    }

    /// The circle round each barrel that the return vias sit on, on the screen, while its diameter
    /// is among the dimensions shown or one of the vias is dragged. The vias can be anywhere on it,
    /// so the diameter alone doesn't show what it measures. Empty when seen edge-on.
    fn rings(&self, d: &Drawn, inner: Rect, view_proj: Matrix4<f32>) -> Vec<Vec<Pos2>> {
        const POINTS: usize = 96;
        let mut dims = d.preview.dimensions.iter();
        let Some(dim) = dims.find(|dim| dim.dimension == Dimension::RingDiameter) else {
            return Vec::new();
        };
        let shown = self.settings.dimensions && self.shown().dimension(dim);
        if !(shown || self.drag.is_some()) || self.camera.eye_direction().z.abs() < 0.1 {
            return Vec::new();
        }
        let radius = 0.5 * dim.value_m;
        (d.barrels.iter())
            .map(|&(x, y)| {
                (0..=POINTS)
                    .map(|k| {
                        let (sin, cos) = (TAU * k as f64 / POINTS as f64).sin_cos();
                        let p = Vector3::new(x + radius * cos, y + radius * sin, dim.from.z);
                        ndc_to_screen(inner, view_proj * d.mesh.to_model(p).extend(1.0))
                    })
                    .collect()
            })
            .collect()
    }

    /// Centres and zooms on what's in focus, as seen now, while fitted. Leaves the camera be
    /// while a via is dragged, unless `force`d, and while a parameter is edited.
    fn refit(&mut self, ui: &Ui, rect: Rect, unit: LengthUnit, force: bool) {
        if !self.fitted || (self.drag.is_some() && !force) || self.own_camera.is_some() {
            return;
        }
        self.camera = self.fit(ui, rect, unit, self.camera, 0.88);
    }

    /// The corners of what should be in view, in model units: what is in focus, or round what is
    /// being edited.
    fn framed(&self, d: &Drawn) -> [Vector3<f32>; 8] {
        let features = self.editing.map_or(self.focus.features(), Editing::framed);
        let b = &d.preview.bounds;
        let mut boxes: Vec<[Vector3<f32>; 2]> = Vec::new();
        let mut dims = d.preview.dimensions.iter();
        let close_up = self.editing.filter(|e| e.is_close_up());
        if let Some(dim) = close_up.and_then(|e| dims.find(|dim| e.shows(&dim.dimension))) {
            let (p, q) = (d.mesh.to_model(dim.from), d.mesh.to_model(dim.to));
            let (centre, round) = (0.5 * (p + q), 3.0 * (q - p).magnitude());
            let round = Vector3::new(round, round, 0.0);
            boxes.push([centre - round, centre + round]);
        } else if features != Features::ALL {
            let bounds = Features::EACH.iter().zip(&d.mesh.feature_bounds);
            let in_focus = bounds.filter(|(f, _)| features.contains(**f)).filter_map(|(_, b)| *b);
            boxes.extend(in_focus.map(|b| b.map(Vector3::from)));
        }
        if let (Some(editing), false) = (self.editing, boxes.is_empty()) {
            let dims = d.preview.dimensions.iter().filter(|dim| editing.shows(&dim.dimension));
            boxes.extend(dims.map(|dim| {
                let (p, q) = (d.mesh.to_model(dim.from), d.mesh.to_model(dim.to));
                [p.zip(q, f32::min), p.zip(q, f32::max)]
            }));
        }
        let [lo, hi] = boxes
            .into_iter()
            .reduce(|[a, b], [c, e]| [a.zip(c, f32::min), b.zip(e, f32::max)])
            .unwrap_or([d.mesh.to_model(b.min), d.mesh.to_model(b.max)]);
        std::array::from_fn(|i| {
            Vector3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            )
        })
    }

    /// How far from the middle of the picture what should be in view gets, seen by `camera`: 1 is
    /// the edge.
    fn reach(&self, ui: &Ui, rect: Rect, unit: LengthUnit, camera: OrbitCamera) -> f32 {
        let Ok(d) = &self.drawn else { return 0.0 };
        let (inner, _) = self.frame(ui, rect, unit, &camera);
        let view_proj = camera.view_proj(inner.width() / inner.height().max(1.0));
        self.framed(d).into_iter().fold(0.0, |reach, corner| {
            let c = view_proj * corner.extend(1.0);
            reach.max((c.x / c.w).abs()).max((c.y / c.w).abs())
        })
    }

    /// `camera` centred and zoomed so what should be in view fills `share` of the picture.
    fn fit(&self, ui: &Ui, rect: Rect, unit: LengthUnit, camera: OrbitCamera, share: f32) -> OrbitCamera {
        let Ok(d) = &self.drawn else { return camera };
        let corners = self.framed(d);
        let centre = 0.5 * (corners[0] + corners[7]);
        let camera = OrbitCamera { zoom: 1.0, target: centre.into(), ..camera };
        let reach = self.reach(ui, rect, unit, camera);
        if reach > 1e-6 { OrbitCamera { zoom: share / reach, ..camera } } else { camera }
    }

    /// Where the picture goes in `rect`, its projection, and the drawing's plan when the view
    /// looks along an axis with dimensions on.
    fn viewport(&self, ui: &Ui, rect: Rect, unit: LengthUnit) -> (Rect, Matrix4<f32>, Option<drawing::Plan>) {
        let (inner, plan) = match &self.glide {
            // Between two drawings: the dimensions come once it has arrived.
            Some(glide) if !glide.arrived() => {
                let from = glide.from_inner.translate(rect.min.to_vec2());
                let (to, _) = self.frame(ui, rect, unit, &glide.to);
                let s = glide.progress;
                (Rect::from_min_max(from.min.lerp(to.min, s), from.max.lerp(to.max, s)), None)
            }
            _ => self.frame(ui, rect, unit, &self.camera),
        };
        let view_proj = self.camera.view_proj(inner.width() / inner.height().max(1.0));
        (inner, view_proj, plan)
    }

    /// Where `camera`'s picture goes in `rect`, with room round it for its dimensions.
    fn frame(&self, ui: &Ui, rect: Rect, unit: LengthUnit, camera: &OrbitCamera) -> (Rect, Option<drawing::Plan>) {
        let plan = match &self.drawn {
            Ok(d) if self.settings.dimensions => drawing::plan(
                camera,
                &d.preview.dimensions,
                ui.painter(),
                unit,
                self.settings.numeric,
                ui.visuals().text_color(),
                self.shown(),
            ),
            _ => None,
        };
        // Below the controls, at least.
        let top = if self.controls { drawing::TOP } else { 0.0 };
        let below = Rect::from_min_max(rect.min + vec2(0.0, top), rect.max);
        (plan.as_ref().map_or(below, |p| p.inner(rect)), plan)
    }

    /// Along the top: the camera's views and the focus, each a button group, then the settings.
    fn controls_ui(&mut self, ui: &mut Ui, rect: Rect) {
        let area = rect.shrink(6.0);
        let mut left = ui.new_child(UiBuilder::new().max_rect(area).layout(Layout::left_to_right(Align::Min)));
        left.spacing_mut().item_spacing.x = 4.0;
        let views = PreviewView::ALL.map(|v| (v, v.label()));
        let current = PreviewView::ALL
            .into_iter()
            .find(|&v| self.own_camera().turned_to(v) == self.own_camera());
        if let Some(view) = button_group(&mut left, &views, current) {
            // Picked during an edit, it's the view to go back to.
            let own = self.own_camera.as_mut().unwrap_or(&mut self.camera);
            *own = own.turned_to(view);
        }
        let focuses = Focus::ALL.map(|f| (f, f.label()));
        if let Some(focus) = button_group(&mut left, &focuses, Some(self.focus)) {
            self.set_focus(focus);
        }

        let settings = left
            .add(egui::Button::new(icon_text(icons::ICON_SETTINGS, "")).frame(true))
            .on_hover_text("View settings");
        egui::Popup::menu(&settings).show(|ui| {
            ui.set_min_width(190.0);
            ui.horizontal(|ui| {
                ui.add(slider(&mut self.settings.dielectric_opacity, 0.0..=1.0));
                ui.label("Dielectric");
            });
            checkbox(ui, &mut self.settings.see_through_copper, "See-through planes");
            checkbox(ui, &mut self.settings.labels, "Labels");
            checkbox(ui, &mut self.settings.dimensions, "Dimensions");
            ui.add_enabled_ui(self.settings.dimensions, |ui| {
                checkbox(ui, &mut self.settings.numeric, "Dimensions as lengths");
            });
        });
    }
    /// The return via under screen point `p` in the last frame.
    fn via_at(&self, p: Pos2) -> Option<usize> {
        let d = self.drawn.as_ref().ok()?;
        d.ring
            .iter()
            .enumerate()
            .filter_map(|(i, &(top, half))| {
                let c = self.project(top)?;
                let edge = self.project(top + Vector3::new(half, 0.0, 0.0))?;
                let reach = c.distance(edge).max(5.0) + 3.0;
                let dist = c.distance(p);
                (dist <= reach).then_some((i, dist))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }
}

/// Each return via's top centre, drawn, and its half width.
fn ring_tops(config: &ViaConfig, preview: &ViaPreview) -> Vec<(Vector3<f64>, f64)> {
    let (Some(spans), Some((a, _))) =
        (config.layer_z_spans(), config.return_via_span_indices())
    else {
        return Vec::new();
    };
    let z = preview.z_map.map(spans[a].1);
    config
        .return_via_positions()
        .into_iter()
        .map(|(x, y)| (Vector3::new(x, y, z), config.return_vias.via.half_width_m()))
        .collect()
}

/// Buttons side by side in one frame, the `current` one selected. Returns the one clicked.
fn button_group<T: Copy + PartialEq>(ui: &mut Ui, items: &[(T, &str)], current: Option<T>) -> Option<T> {
    let mut picked = None;
    toolbar_group(ui, |ui| {
        // Narrower than usual, to fit above the preview
        ui.spacing_mut().button_padding = vec2(4.0, 2.0);
        ui.spacing_mut().item_spacing.x = 1.0;
        for &(value, label) in items {
            if ui.selectable_label(current == Some(value), label).clicked() {
                picked = Some(value);
            }
        }
    });
    picked
}
fn ndc_to_screen(rect: Rect, clip: Vector4<f32>) -> Pos2 {
    let (x, y) = (clip.x / clip.w, clip.y / clip.w);
    pos2(rect.center().x + 0.5 * x * rect.width(), rect.center().y - 0.5 * y * rect.height())
}

/// Where screen point `p` lands on the plane `z` (model units).
fn unproject(rect: Rect, view_proj: Matrix4<f32>, p: Pos2, z: f32) -> Option<Vector3<f32>> {
    let inv = view_proj.invert()?;
    let x = 2.0 * (p.x - rect.center().x) / rect.width();
    let y = -2.0 * (p.y - rect.center().y) / rect.height();
    let at = |depth: f32| {
        let v = inv * Vector4::new(x, y, depth, 1.0);
        v.truncate() / v.w
    };
    let (a, b) = (at(0.0), at(1.0));
    let dz = b.z - a.z;
    if dz.abs() < 1e-9 {
        return None;
    }
    Some(a + (b - a) * ((z - a.z) / dz))
}

/// Draws labels and dimensions, most important first, skipping any that would overlap one
/// already drawn.
struct Annotator<'a> {
    painter: &'a egui::Painter,
    /// The picture, in the widget.
    inner: Rect,
    view_proj: Matrix4<f32>,
    mesh: &'a CpuMesh,
    visuals: &'a egui::Visuals,
    taken: Vec<Rect>,
    drawn: Vec<String>,
    /// Name the layers just inside the board's edge, as a drawing does, rather than outside it.
    inside: bool,
}

impl<'a> Annotator<'a> {
    fn new(
        painter: &'a egui::Painter,
        rect: Rect,
        inner: Rect,
        view_proj: Matrix4<f32>,
        mesh: &'a CpuMesh,
        visuals: &'a egui::Visuals,
    ) -> Self {
        // Keep clear of the buttons along the top.
        let bar = Rect::from_min_max(rect.min, pos2(rect.right(), rect.top() + 38.0));
        Self { painter, inner, view_proj, mesh, visuals, taken: vec![bar], drawn: Vec::new(), inside: false }
    }

    fn screen(&self, p: Vector3<f64>) -> Pos2 {
        ndc_to_screen(self.inner, self.view_proj * self.mesh.to_model(p).extend(1.0))
    }

    /// Places `text` at `at` by `align`, unless it would overlap or leave the picture.
    fn text(&mut self, text: String, at: Pos2, align: Align2, color: Color32) -> bool {
        let galley = self.painter.layout_no_wrap(text.clone(), FontId::proportional(11.0), color);
        let bounds = align.anchor_size(at, galley.size()).expand(1.0);
        if !self.inner.contains_rect(bounds) || self.taken.iter().any(|t| t.intersects(bounds)) {
            return false;
        }
        self.painter.rect_filled(bounds, 2.0, self.visuals.extreme_bg_color.gamma_multiply(0.75));
        self.painter.galley(bounds.min + vec2(1.0, 1.0), galley, color);
        self.taken.push(bounds);
        self.drawn.push(text);
        true
    }

    /// Marks the dimensions of `pointed` where they are on the board, with their symbol and value.
    fn pointed(&mut self, preview: &ViaPreview, unit: LengthUnit, pointed: Editing) {
        let (ink, band) = (self.visuals.selection.stroke.color, self.visuals.extreme_bg_color);
        for dim in preview.dimensions.iter().filter(|dim| pointed.shows(&dim.dimension)) {
            let [from, to] = [dim.from, dim.to].map(|p| self.screen(p));
            let along = to - from;
            // On a band of the background, to stand out from copper of any colour
            let strokes = [Stroke::new(5.0, band), Stroke::new(2.0, ink)];
            for stroke in strokes {
                self.painter.line_segment([from, to], stroke);
                let tick = if along.length() > 1.0 { 5.0 * along.normalized().rot90() } else { vec2(0.0, 5.0) };
                for end in [from, to] {
                    self.painter.line_segment([end - tick, end + tick], stroke);
                }
            }
            let text = format!("{} {}", dim.dimension.symbol(), unit.format(dim.value_m));
            let right = pos2(from.x.max(to.x) + 8.0, 0.5 * (from.y + to.y));
            let left = pos2(from.x.min(to.x) - 8.0, right.y);
            if !self.text(text.clone(), right, Align2::LEFT_CENTER, ink) {
                self.text(text, left, Align2::RIGHT_CENTER, ink);
            }
        }
    }

    /// The labels of what is `shown`.
    fn labels(&mut self, preview: &ViaPreview, unit: LengthUnit, numeric: bool, shown: Shown) {
        let rank = |a: &Annotation| match a {
            Annotation::Port { .. } => 0,
            Annotation::ReturnVias { problems, .. } if *problems > 0 => 0,
            Annotation::Stub { .. } | Annotation::Backdrill { .. } => 1,
            Annotation::ReturnVias { .. } | Annotation::Fence { .. } => 2,
            Annotation::CopperLayer { .. } => 3,
            Annotation::Dielectric { .. } => 4,
        };
        let mut labels: Vec<_> = preview
            .labels
            .iter()
            .filter(|l| match shown {
                Shown::Focus(features) => l.features.intersects(features),
                Shown::Edit(editing) => editing.shows_label(&l.annotation),
            })
            .collect();
        labels.sort_by_key(|l| rank(&l.annotation));
        let v = self.visuals;
        for label in labels {
            let at = self.screen(label.anchor);
            if self.inside {
                let at = pos2(at.x.max(self.inner.left()) + 6.0, at.y);
                match &label.annotation {
                    Annotation::CopperLayer { layer, name } => {
                        self.text(format!("L{layer} · {name}"), at - vec2(0.0, 2.0), Align2::LEFT_BOTTOM, v.text_color());
                        continue;
                    }
                    Annotation::Dielectric { layer, epsilon_r, .. } => {
                        let text = if numeric { format!("εr {epsilon_r}") } else { format!("ER{layer}") };
                        self.text(text, at, Align2::LEFT_CENTER, v.weak_text_color());
                        continue;
                    }
                    _ => {}
                }
            }
            let (text, color, align) = match &label.annotation {
                Annotation::CopperLayer { layer, name } => (format!("L{layer} · {name}"), v.text_color(), Align2::RIGHT_CENTER),
                Annotation::Dielectric { height_m, epsilon_r, .. } => (
                    format!("{} · εr {epsilon_r}", unit.format(*height_m)),
                    v.weak_text_color(),
                    Align2::RIGHT_CENTER,
                ),
                Annotation::Port { number } => (format!("P{number}"), v.strong_text_color(), Align2::CENTER_BOTTOM),
                Annotation::Stub { length_m, quarter_wave_hz, .. } => (
                    format!("stub {} · λ/4 {:.0} GHz", unit.format(*length_m), quarter_wave_hz / 1e9),
                    v.error_fg_color,
                    Align2::LEFT_CENTER,
                ),
                Annotation::Backdrill { side } => (
                    format!("backdrilled ({})", if *side == BoardSide::Top { "top" } else { "bottom" }),
                    v.text_color(),
                    Align2::LEFT_CENTER,
                ),
                Annotation::ReturnVias { count, problems: 0 } => {
                    (format!("{count} return vias"), v.text_color(), Align2::LEFT_BOTTOM)
                }
                Annotation::ReturnVias { count, problems } => (
                    format!("{problems} of {count} return vias misplaced"),
                    v.warn_fg_color,
                    Align2::LEFT_BOTTOM,
                ),
                Annotation::Fence { count, pitch_m } => (
                    format!("{count} fence vias at {}", unit.format(*pitch_m)),
                    v.text_color(),
                    Align2::LEFT_BOTTOM,
                ),
            };
            let offset = match align {
                Align2::RIGHT_CENTER => vec2(-6.0, 0.0),
                Align2::LEFT_CENTER => vec2(8.0, 0.0),
                Align2::CENTER_BOTTOM => vec2(0.0, -6.0),
                _ => vec2(6.0, -6.0),
            };
            self.text(text, at + offset, align, color);
        }
    }
}
