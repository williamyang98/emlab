//! [`DesignPreview3d`]: a small, cheap 3D view of a design, rasterised on the GPU with a depth
//! buffer and see-through layers, orbited with the mouse and annotated with egui.
//!
//! It draws a [`Preview`], with the layers stretched so thin ones stay visible. The image is only
//! rendered again when the design, the camera, the size, the opacities or the background change;
//! otherwise the last one is shown.
//!
//! [`DesignPreview3d::set_handles`] gives it points that can be dragged across the board: pressing
//! on one turns the camera to look straight down for the drag, and back on release.
//!
//! [`DesignPreview3d::set_editing`] puts the spotlight on the parameter being edited elsewhere on
//! the page (see [`Edited`]), until it is called with `None`.
//!
//! Call [`install`] once with egui's render state before showing a preview.
//!
//! @design(pcb_visualisation#three-3d-viewers)

mod drawing;
mod gpu;
pub mod mesh;
mod spotlight;

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use cgmath::{InnerSpace, Matrix4, Point3, SquareMatrix as _, Vector3, Vector4};
use ec_fdtd_3d::Aabb;
use egui::{
    Align, Align2, Color32, FontId, Layout, Pos2, Rect, Sense, Shape, Stroke, Ui, UiBuilder, Vec2, pos2, vec2,
};
use pcb_stackup::{LengthUnit, PcbTheme};
use visualiser_ui::ui::{checkbox, describe_view, icon_text, icons, slider, toolbar_group};

use crate::{
    DesignKind, Edited, Features, LayerName, Look, Measure, Note, NotePlace, NoteTone, Part as _, Preview, PreviewDimension, PreviewLabel,
    PreviewView, Size,
};

use self::{
    gpu::{Frame, FrameKey, Globals, Renderer},
    mesh::{CpuMesh, build_mesh},
    spotlight::{Glide, Shown},
};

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
    /// See-through planes and pour where they hide something, or solid copper.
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

    /// Of the dielectrics, planes, pour and solder mask.
    fn opacity(&self, mask: f32) -> [f32; 4] {
        let (planes, pour) = if self.see_through_copper { (0.43, 0.5) } else { (1.0, 1.0) };
        let dielectric = self.dielectric_opacity.clamp(0.0, 1.0);
        [dielectric, planes, pour, (mask * dielectric).min(1.0)]
    }
}

type PreviewOf<K> = Preview<<K as DesignKind>::Part, <K as DesignKind>::Size, <K as DesignKind>::Note>;

/// What the last design drew.
struct Drawn<K: DesignKind> {
    preview: PreviewOf<K>,
    mesh: Arc<CpuMesh>,
}

/// A point of the board that can be dragged at its height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Handle {
    /// In drawn (stretched) metres.
    pub at: Vector3<f64>,
    /// How far from it the pointer still takes hold of it (metres).
    pub reach_m: f64,
}

/// Where the pointer holds a [`Handle`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dragged {
    /// Its index.
    pub handle: usize,
    /// Under the pointer, at the height of the handle.
    pub to: Vector3<f64>,
}

/// A handle being dragged, and the camera to go back to on release.
#[derive(Clone, Copy, Debug, PartialEq)]
struct HandleDrag {
    handle: usize,
    camera: OrbitCamera,
}

/// A 3D preview of a design. See the module docs.
pub struct DesignPreview3d<K: DesignKind> {
    id: u64,
    pub camera: OrbitCamera,
    pub settings: PreviewSettings,
    drawn: Result<Drawn<K>, String>,
    generation: u64,
    /// Where the last frame was drawn, and its projection.
    last: Option<(Rect, Matrix4<f32>)>,
    drawn_labels: Vec<String>,
    drawn_outlines: Vec<Vec<Pos2>>,
    handles: Vec<Handle>,
    drag: Option<HandleDrag>,
    /// The parameter in the spotlight.
    editing: Option<K::Edited>,
    /// The parameter whose dimension is marked where it is, without turning the camera or fading the rest.
    pub pointed: Option<K::Edited>,
    /// The user's own view, while the camera is in the spotlight or on its way back.
    own_camera: Option<OrbitCamera>,
    /// On its way to the spotlight or back; kept once it's there.
    glide: Option<Glide>,
    focus: Features,
    /// The layer of the stackup that is outlined, by its index.
    pub selected_layer: Option<usize>,
    /// Fit what's in focus to the view, from whatever direction it's seen: until zoomed.
    fitted: bool,
    /// Whether it has its buttons along the top (and keeps the picture clear of them).
    controls: bool,
    /// Active shared PCB colour theme used when building the preview mesh.
    pcb_theme: PcbTheme,
}

impl<K: DesignKind> Default for DesignPreview3d<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: DesignKind> DesignPreview3d<K> {
    pub fn new() -> Self {
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            camera: OrbitCamera::default(),
            settings: PreviewSettings::default(),
            drawn: Err("no design yet".to_owned()),
            generation: 0,
            last: None,
            drawn_labels: Vec::new(),
            drawn_outlines: Vec::new(),
            handles: Vec::new(),
            drag: None,
            editing: None,
            pointed: None,
            own_camera: None,
            glide: None,
            focus: Features::ALL,
            selected_layer: None,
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
    pub fn preview(&self) -> Result<&PreviewOf<K>, &str> {
        self.drawn.as_ref().map(|d| &d.preview).map_err(String::as_str)
    }

    /// The labels and dimensions the last frame drew; those that would have overlapped one
    /// are left out.
    pub fn drawn_labels(&self) -> &[String] {
        &self.drawn_labels
    }

    /// The outlines the last frame drew, as points on the screen.
    pub fn drawn_outlines(&self) -> &[Vec<Pos2>] {
        &self.drawn_outlines
    }

    /// Whether a handle is being dragged.
    pub fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// Draws `preview` from now on, or says why there is none.
    pub fn set_preview(&mut self, preview: Result<PreviewOf<K>, String>) {
        self.drawn = preview.map(|preview| {
            let mesh = Arc::new(build_mesh(&preview, self.pcb_theme));
            Drawn { preview, mesh }
        });
        if !self.has(self.focus) {
            self.set_focus(Features::ALL);
        }
        self.generation += 1;
    }

    /// Whether anything drawn is one of `features`.
    fn has(&self, features: Features) -> bool {
        let Ok(d) = &self.drawn else { return true };
        let mut each = Features::EACH.iter().zip(&d.mesh.feature_bounds);
        each.any(|(feature, bounds)| bounds.is_some() && features.contains(*feature))
    }

    /// The points that can be dragged from now on.
    pub fn set_handles(&mut self, handles: Vec<Handle>) {
        self.handles = handles;
    }

    /// Puts the spotlight on the parameter being edited, or with `None` ends it. The camera glides
    /// there from the user's own view, and back to it.
    pub fn set_editing(&mut self, editing: Option<K::Edited>) {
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
    fn shown(&self) -> Shown<K::Edited> {
        self.editing.map_or(Shown::Focus(self.focus), Shown::Edit)
    }

    /// Focuses on `focus`, keeping the direction, and fits it to the view: it is drawn solid and
    /// everything else faint, and only its dimensions and labels show.
    pub fn set_focus(&mut self, focus: Features) {
        self.focus = focus;
        self.fitted = true;
    }

    pub fn focus(&self) -> Features {
        self.focus
    }

    /// Where a point of the drawn board (metres, stretched) was on screen in the last frame.
    pub fn project(&self, point: Vector3<f64>) -> Option<Pos2> {
        let (rect, view_proj) = self.last?;
        let mesh = &self.drawn.as_ref().ok()?.mesh;
        Some(ndc_to_screen(rect, view_proj * mesh.to_model(point).extend(1.0)))
    }

    /// Shows the preview `size` big: drag to orbit, scroll to zoom, double-click for the isometric
    /// view again. Also returns where one of the handles is being dragged.
    pub fn show(&mut self, ui: &mut Ui, size: Vec2, unit: LengthUnit) -> (egui::Response, Option<Dragged>) {
        let theme = pcb_stackup::ui::active_pcb_theme(ui.ctx());
        if self.pcb_theme != theme {
            self.pcb_theme = theme;
            if let Ok(drawn) = &mut self.drawn {
                drawn.mesh = Arc::new(build_mesh(&drawn.preview, theme));
                self.generation += 1;
            }
        }
        let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());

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

        // A press on a handle drags it, looking straight down.
        let hovered = response
            .hover_pos()
            .or(response.interact_pointer_pos())
            .and_then(|p| self.handle_at(p));
        if response.drag_started()
            && let Some(i) = hovered
        {
            let saved = self.camera;
            if !self.camera.is_top() {
                self.camera = self.camera.turned_to(PreviewView::Top);
                self.refit(ui, rect, unit, true);
                // Keep what was grabbed under the pointer.
                if let (Some(p), Ok(d)) = (response.interact_pointer_pos(), &self.drawn) {
                    let held = d.mesh.to_model(self.handles[i].at);
                    let (inner, vp, _) = self.viewport(ui, rect, unit);
                    if let Some(under) = unproject(inner, vp, p, held.z) {
                        for k in 0..2 {
                            self.camera.target[k] += held[k] - under[k];
                        }
                    }
                }
            }
            self.drag = Some(HandleDrag { handle: i, camera: saved });
        }
        let mut dragged = None;
        if let (Some(drag), Some(p), Ok(d)) = (self.drag, response.interact_pointer_pos(), &self.drawn)
            && response.dragged()
            && let Some(handle) = self.handles.get(drag.handle)
        {
            let (inner, vp, _) = self.viewport(ui, rect, unit);
            let under = unproject(inner, vp, p, d.mesh.to_model(handle.at).z);
            dragged = under.map(|m| {
                let to = d.mesh.centre + m.cast::<f64>().unwrap() / d.mesh.scale;
                Dragged { handle: drag.handle, to }
            });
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
        if hovered.is_some() || self.drag.is_some() {
            ui.ctx().set_cursor_icon(if self.drag.is_some() {
                egui::CursorIcon::Grabbing
            } else {
                egui::CursorIcon::Grab
            });
        }

        self.paint(ui, rect, unit);
        self.controls_ui(ui, rect);
        describe_view(ui, &response, "Design preview", || self.description(unit));
        (response, dragged)
    }

    /// The view, and the sizes and labels of what is in focus, also those that the picture has no room for.
    fn description(&self, unit: LengthUnit) -> String {
        let preview = match &self.drawn {
            Ok(drawn) => &drawn.preview,
            Err(e) => return format!("Can't draw this design: {e}"),
        };
        let is_seen_from = |view: &&PreviewView| view.angles() == (self.camera.yaw, self.camera.pitch);
        let view = K::VIEWS.iter().find(is_seen_from).map_or("turned by hand", |view| view.label());
        let mut text = format!("View: {view}");
        if let Some((_, name)) = K::FOCUSES.iter().find(|(features, _)| *features == self.focus) {
            text += &format!(". Focus: {name}");
        }
        let mut add = |title: &str, all: &mut dyn Iterator<Item = String>| {
            let mut once: Vec<String> = Vec::new();
            for one in all {
                if !once.contains(&one) {
                    once.push(one);
                }
            }
            if !once.is_empty() {
                text += &format!(". {title}: {}", once.join(", "));
            }
        };
        let sizes = preview.dimensions.iter().filter(|dim| self.shown().dimension(dim));
        add("Sizes", &mut sizes.map(|dim| format!("{} = {}", dim.dimension.symbol(), unit.format(dim.value_m))));
        let labels = preview.labels.iter().filter(|label| self.shown().label(label));
        add("Labels", &mut labels.filter_map(|label| Some(label.annotation.text(unit)?.text)));
        text
    }

    /// Draws the preview into `rect` without taking any input: for a thumbnail, or a frame of
    /// [`Self::show`].
    pub fn paint(&mut self, ui: &Ui, rect: Rect, unit: LengthUnit) {
        let painter = ui.painter_at(rect);
        let visuals = ui.visuals().clone();
        let bg = visuals.extreme_bg_color;
        self.drawn_labels.clear();
        self.drawn_outlines.clear();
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
                        opacity: self.settings.opacity(K::MASK_OPACITY),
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
                self.drawn_outlines = self.outlines(d, inner, view_proj);
                let ink = visuals.text_color();
                for ring in &self.drawn_outlines {
                    // On a faint band of the background, to stand out from copper of any colour.
                    let band = Stroke::new(3.0, bg.gamma_multiply(0.6));
                    painter.add(Shape::line(ring.clone(), band));
                    painter.extend(Shape::dashed_line(ring, Stroke::new(1.5, ink), 6.0, 4.0));
                }
                if let Some(outline) = self.selected_layer.and_then(|layer| layer_outline(d, layer)) {
                    let points = outline.iter().map(|p| ndc_to_screen(inner, view_proj * p.extend(1.0)));
                    let stroke = Stroke::new(1.5, visuals.selection.stroke.color);
                    painter.add(Shape::closed_line(hull(points.collect()), stroke));
                }
                let mut annotate = Annotator::new(&painter, rect, inner, view_proj, &d.mesh, &visuals);
                if let (Some(pointed), None) = (self.pointed, self.editing) {
                    annotate.mark(d.preview.dimensions.iter().filter(|dim| pointed.shows(&dim.dimension)), unit);
                }
                if let (Some(editing), Some(_)) = (self.editing, &plan) {
                    let edited = d.preview.dimensions.iter().filter(|dim| editing.shows(&dim.dimension));
                    annotate.mark(edited.filter(|dim| dim.measure == Measure::Straight), unit);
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
                    annotate.labels(&d.preview.labels, unit, self.settings.numeric, self.shown());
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

    /// The outlines on the screen, each while its dimension is among those shown or a handle is
    /// dragged. Empty when seen edge-on.
    fn outlines(&self, d: &Drawn<K>, inner: Rect, view_proj: Matrix4<f32>) -> Vec<Vec<Pos2>> {
        if self.camera.eye_direction().z.abs() < 0.1 {
            return Vec::new();
        }
        let is_shown = |size: &K::Size| {
            let mut dims = d.preview.dimensions.iter().filter(|dim| dim.dimension == *size);
            self.settings.dimensions && dims.any(|dim| self.shown().dimension(dim))
        };
        let outlines = d.preview.outlines.iter().filter(|o| self.drag.is_some() || is_shown(&o.dimension));
        let screen = |p: &Vector3<f64>| ndc_to_screen(inner, view_proj * d.mesh.to_model(*p).extend(1.0));
        outlines.map(|outline| outline.points.iter().map(screen).collect()).collect()
    }

    /// Centres and zooms on what's in focus, as seen now, while fitted. Leaves the camera be
    /// while a handle is dragged, unless `force`d, and while a parameter is edited.
    fn refit(&mut self, ui: &Ui, rect: Rect, unit: LengthUnit, force: bool) {
        if !self.fitted || (self.drag.is_some() && !force) || self.own_camera.is_some() {
            return;
        }
        self.camera = self.fit(ui, rect, unit, self.camera, 0.88);
    }

    /// The corners of what should be in view, in model units: what is in focus, or round what is
    /// being edited.
    fn framed(&self, d: &Drawn<K>) -> [Vector3<f32>; 8] {
        let features = self.editing.map_or(self.focus, Edited::framed);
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
        corners([lo, hi])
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
        let views: Vec<_> = K::VIEWS.iter().map(|&v| (v, v.label())).collect();
        let current = K::VIEWS
            .iter()
            .copied()
            .find(|&v| self.own_camera().turned_to(v) == self.own_camera());
        if let Some(view) = button_group(&mut left, &views, current, |_| true) {
            // Picked during an edit, it's the view to go back to.
            let own = self.own_camera.as_mut().unwrap_or(&mut self.camera);
            *own = own.turned_to(view);
        }
        let focus = button_group(&mut left, K::FOCUSES, Some(self.focus), |focus| self.has(focus));
        if let Some(focus) = focus {
            self.set_focus(focus);
        }

        let settings = left
            .add(egui::Button::new(icon_text(icons::ICON_SETTINGS, "")).frame(true))
            .accessible_name("View settings")
            .on_hover_text("View settings: how see-through the board is, and which labels and dimensions show");
        egui::Popup::menu(&settings).show(|ui| {
            ui.set_min_width(190.0);
            ui.horizontal(|ui| {
                ui
                    .add(slider(&mut self.settings.dielectric_opacity, 0.0..=1.0))
                    .accessible_name("Opacity of the dielectrics")
                    .on_hover_text("How see-through the board is, to look at the copper in it");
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

    /// The layer of the stackup under screen point `p` in the last frame, by its index: that of the nearest part, or of
    /// the copper just under a solder mask.
    pub fn layer_at(&self, p: Pos2) -> Option<usize> {
        let ((rect, view_proj), Ok(d)) = (self.last?, &self.drawn) else { return None };
        if !rect.contains(p) {
            return None;
        }
        let inverse = view_proj.invert()?;
        let near = from_screen(rect, inverse, p, 0.0);
        let along = from_screen(rect, inverse, p, 1.0) - near;
        let mut hits: Vec<(f32, Look, usize)> = (d.preview.solids.iter())
            .filter(|solid| solid.part.look() != Look::Cut)
            .filter_map(|solid| {
                let [lo, hi] = model_box(d, &solid.shape.aabb());
                // Where the line of sight goes into the box and out of it
                let (mut enter, mut leave) = (0.0f32, 1.0f32);
                for k in 0..3 {
                    if along[k].abs() < 1e-6 {
                        if near[k] < lo[k] || near[k] > hi[k] {
                            return None;
                        }
                        continue;
                    }
                    let (a, b) = ((lo[k] - near[k]) / along[k], (hi[k] - near[k]) / along[k]);
                    (enter, leave) = (enter.max(a.min(b)), leave.min(a.max(b)));
                }
                (enter <= leave).then_some((enter, solid.part.look(), solid.part.layer()?))
            })
            .collect();
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        let &(first, look, layer) = hits.first()?;
        let is_copper = |look: Look| !matches!(look, Look::Dielectric | Look::SolderMask);
        // Copper ends flush with the board, and is what is meant where a mask is over it
        let behind = if look == Look::SolderMask { 0.05 } else { 1e-4 };
        let copper = hits.iter().find(|hit| is_copper(hit.1) && hit.0 - first <= behind);
        Some(copper.map_or(layer, |hit| hit.2))
    }

    /// The handle under screen point `p` in the last frame.
    fn handle_at(&self, p: Pos2) -> Option<usize> {
        self.handles
            .iter()
            .enumerate()
            .filter_map(|(i, handle)| {
                let c = self.project(handle.at)?;
                let edge = self.project(handle.at + Vector3::new(handle.reach_m, 0.0, 0.0))?;
                let reach = c.distance(edge).max(5.0) + 3.0;
                let dist = c.distance(p);
                (dist <= reach).then_some((i, dist))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }
}

/// Buttons side by side in one frame, the `current` one selected. Returns the one clicked.
fn button_group<T: Copy + PartialEq>(
    ui: &mut Ui,
    items: &[(T, &str)],
    current: Option<T>,
    is_enabled: impl Fn(T) -> bool,
) -> Option<T> {
    let mut picked = None;
    toolbar_group(ui, |ui| {
        // Narrower than usual, to fit above the preview
        ui.spacing_mut().button_padding = vec2(4.0, 2.0);
        ui.spacing_mut().item_spacing.x = 1.0;
        for &(value, label) in items {
            let button = egui::Button::selectable(current == Some(value), label);
            if ui.add_enabled(is_enabled(value), button).clicked() {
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

/// The point at `depth` under screen point `p` (model units), 0 being the nearest and 1 the furthest that is drawn.
fn from_screen(rect: Rect, inverse_view_proj: Matrix4<f32>, p: Pos2, depth: f32) -> Vector3<f32> {
    let x = 2.0 * (p.x - rect.center().x) / rect.width();
    let y = -2.0 * (p.y - rect.center().y) / rect.height();
    let v = inverse_view_proj * Vector4::new(x, y, depth, 1.0);
    v.truncate() / v.w
}

/// The box that `aabb` is drawn in (model units). A sheet has the thickness that it is drawn with.
fn model_box<K: DesignKind>(d: &Drawn<K>, aabb: &Aabb) -> [Vector3<f32>; 2] {
    let thicker = Vector3::new(0.0, 0.0, if aabb.max.z > aabb.min.z { 0.0 } else { 0.5 * d.mesh.sheet_m });
    [d.mesh.to_model(aabb.min - thicker), d.mesh.to_model(aabb.max + thicker)]
}

/// The corners of the box round everything on `layer` (model units).
fn layer_outline<K: DesignKind>(d: &Drawn<K>, layer: usize) -> Option<[Vector3<f32>; 8]> {
    let on_layer = d.preview.solids.iter().filter(|s| s.part.look() != Look::Cut && s.part.layer() == Some(layer));
    let boxes = on_layer.map(|solid| model_box(d, &solid.shape.aabb()));
    boxes.reduce(|[a, b], [c, e]| [a.zip(c, f32::min), b.zip(e, f32::max)]).map(corners)
}

fn corners([lo, hi]: [Vector3<f32>; 2]) -> [Vector3<f32>; 8] {
    std::array::from_fn(|i| {
        Vector3::new(
            if i & 1 == 0 { lo.x } else { hi.x },
            if i & 2 == 0 { lo.y } else { hi.y },
            if i & 4 == 0 { lo.z } else { hi.z },
        )
    })
}

/// The convex outline round `points`.
fn hull(mut points: Vec<Pos2>) -> Vec<Pos2> {
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let half = |points: &mut dyn Iterator<Item = &Pos2>| {
        let mut out: Vec<Pos2> = Vec::new();
        for &p in points {
            while let [.., a, b] = out[..]
                && (b - a).x * (p - b).y - (b - a).y * (p - b).x <= 0.0
            {
                out.pop();
            }
            out.push(p);
        }
        out.pop();
        out
    };
    let mut outline = half(&mut points.iter());
    outline.extend(half(&mut points.iter().rev()));
    outline
}

/// Where screen point `p` lands on the plane `z` (model units).
fn unproject(rect: Rect, view_proj: Matrix4<f32>, p: Pos2, z: f32) -> Option<Vector3<f32>> {
    let inverse = view_proj.invert()?;
    let (a, b) = (from_screen(rect, inverse, p, 0.0), from_screen(rect, inverse, p, 1.0));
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

    /// Marks `dimensions` where they are on the board, with their symbol and value.
    fn mark<'d, S: Size + 'd>(
        &mut self,
        dimensions: impl Iterator<Item = &'d PreviewDimension<S>>,
        unit: LengthUnit,
    ) {
        let (ink, band) = (self.visuals.selection.stroke.color, self.visuals.extreme_bg_color);
        for dim in dimensions {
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

    /// The labels of what is `shown`: notes by their rank, then copper layers, then dielectrics.
    fn labels<N: Note, E: Edited>(
        &mut self,
        labels: &[PreviewLabel<N>],
        unit: LengthUnit,
        numeric: bool,
        shown: Shown<E>,
    ) {
        let v = self.visuals;
        let labels = || labels.iter().filter(|label| shown.label(label));
        let mut notes: Vec<_> =
            labels().filter_map(|label| Some((label.anchor, label.annotation.text(unit)?))).collect();
        notes.sort_by_key(|(_, note)| note.rank);
        for (anchor, note) in notes {
            let (align, offset) = match note.place {
                NotePlace::Above => (Align2::CENTER_BOTTOM, vec2(0.0, -6.0)),
                NotePlace::Right => (Align2::LEFT_CENTER, vec2(8.0, 0.0)),
                NotePlace::AboveRight => (Align2::LEFT_BOTTOM, vec2(6.0, -6.0)),
            };
            let color = match note.tone {
                NoteTone::Strong => v.strong_text_color(),
                NoteTone::Normal => v.text_color(),
                NoteTone::Warn => v.warn_fg_color,
                NoteTone::Error => v.error_fg_color,
            };
            self.text(note.text, self.screen(anchor) + offset, align, color);
        }

        let mut names: Vec<_> =
            labels().filter_map(|label| Some((label.anchor, label.annotation.layer_name()?))).collect();
        names.sort_by_key(|(_, name)| matches!(name, LayerName::Dielectric { .. }));
        for (anchor, name) in names {
            let at = self.screen(anchor);
            // Inside a drawing they are just inside the board's edge
            let inside = pos2(at.x.max(self.inner.left()) + 6.0, at.y);
            match name {
                LayerName::Copper { layer, name } => {
                    let text = format!("L{layer} · {name}");
                    if self.inside {
                        self.text(text, inside - vec2(0.0, 2.0), Align2::LEFT_BOTTOM, v.text_color());
                    } else {
                        self.text(text, at - vec2(6.0, 0.0), Align2::RIGHT_CENTER, v.text_color());
                    }
                }
                LayerName::Dielectric { layer, height_m, epsilon_r } => {
                    if self.inside {
                        let text = if numeric { format!("εr {epsilon_r}") } else { format!("ER{layer}") };
                        self.text(text, inside, Align2::LEFT_CENTER, v.weak_text_color());
                    } else {
                        let text = format!("{} · εr {epsilon_r}", unit.format(height_m));
                        self.text(text, at - vec2(6.0, 0.0), Align2::RIGHT_CENTER, v.weak_text_color());
                    }
                }
            }
        }
    }
}
