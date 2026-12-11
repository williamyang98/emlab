use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

pub trait EguiApp {
    /// Called once when `egui_wgpu::Renderer` is created with its colour target format.
    fn on_init(&mut self, renderer: &mut egui_wgpu::Renderer, target_format: wgpu::TextureFormat);
    /// Regular egui UI pass. Call `ui.ctx().request_repaint()` for continuous animation.
    fn on_ui(&mut self, ui: &mut egui::Ui);
    /// Custom pre-egui wgpu passes recorded into the frame's command encoder.
    fn on_command_encoder(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        renderer: &mut egui_wgpu::Renderer,
    );
}

/// Thin winit + wgpu + egui window host.
///
/// Simulation stepping is driven synchronously from the UI pass on this same thread, so
/// `surface.configure(...)`, compute submissions, and frame presentation are naturally serialized
/// without needing a cross-thread `wgpu` mutex.
pub struct WgpuWindow<'a> {
    window: Arc<winit::window::Window>,
    instance: wgpu::Instance,
    _adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface_config: wgpu::SurfaceConfiguration,
    surface: wgpu::Surface<'static>,
    egui_renderer: egui_wgpu::Renderer,
    egui_state: egui_winit::State,
    is_redraw_requested: bool,
    ui: Rc<RefCell<dyn EguiApp + 'a>>,
}

impl<'a> WgpuWindow<'a> {
    pub fn new(
        window: winit::window::Window,
        context: egui::Context,
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        ui: Rc<RefCell<dyn EguiApp + 'a>>,
    ) -> anyhow::Result<Self> {
        let window = Arc::new(window);
        let initial_window_size = window.inner_size();

        let surface = instance.create_surface(window.clone())?;
        let mut surface_config = surface
            .get_default_config(
                &adapter,
                initial_window_size.width.max(1),
                initial_window_size.height.max(1),
            )
            .ok_or(anyhow::Error::msg(
                "Failed to get default config for wgpu surface",
            ))?;
        surface_config.format = wgpu::TextureFormat::Bgra8Unorm;
        surface_config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &surface_config);

        let mut egui_renderer = egui_wgpu::Renderer::new(
            &device,
            surface_config.format,
            egui_wgpu::RendererOptions::default(),
        );
        let viewport_id = context.viewport_id();
        let native_pixels_per_point = context.native_pixels_per_point();
        let egui_state = egui_winit::State::new(
            context,
            viewport_id,
            &window,
            native_pixels_per_point,
            window.theme(),
            None,
        );
        ui.borrow_mut()
            .on_init(&mut egui_renderer, surface_config.format);

        Ok(Self {
            window,
            instance,
            device,
            _adapter: adapter,
            queue,
            surface_config,
            surface,
            egui_renderer,
            egui_state,
            is_redraw_requested: false,
            ui,
        })
    }

    pub fn on_window_event(&mut self, event: &winit::event::WindowEvent) -> bool {
        use winit::event::WindowEvent;

        if matches!(event, WindowEvent::RedrawRequested) {
            self.on_redraw_requested();
            return false;
        }

        let response = self.egui_state.on_window_event(&self.window, event);
        if response.repaint {
            self.trigger_redraw();
        }
        if response.consumed {
            return false;
        }

        match event {
            WindowEvent::CloseRequested => {
                return true;
            }
            WindowEvent::Resized(size) => self.on_resize(size.width, size.height),
            event => log::debug!("Unhandled window event: {0:?}", event),
        }
        false
    }

    pub fn on_resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
        self.trigger_redraw();
    }

    pub fn trigger_redraw(&mut self) {
        if !self.is_redraw_requested {
            self.is_redraw_requested = true;
            self.window.request_redraw();
        }
    }

    pub fn set_title(&self, title: &str) {
        self.window.set_title(title);
    }

    pub fn on_redraw_requested(&mut self) {
        self.is_redraw_requested = false;

        // step 1: egui pass (must use `run_ui` so built-in plugins such as
        // `LabelSelectionState` and `DragAndDrop` run their `on_begin_pass` / `on_end_pass` hooks)
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let context = self.egui_state.egui_ctx().clone();
        let mut full_output = context.run_ui(raw_input, |ui| {
            self.ui.borrow_mut().on_ui(ui);
        });
        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);
        let needs_repaint = full_output
            .viewport_output
            .values()
            .any(|out| out.repaint_delay.is_zero());
        let paint_jobs = context.tessellate(full_output.shapes, full_output.pixels_per_point);

        // https://docs.rs/wgpu/30.0.2/wgpu/enum.CurrentSurfaceTexture.html
        // step 2: handle surface texture
        use wgpu::CurrentSurfaceTexture;
        let surface_texture = match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(surface_texture) => surface_texture,
            CurrentSurfaceTexture::Suboptimal(_surface_texture) => {
                self.surface.configure(&self.device, &self.surface_config);
                self.trigger_redraw();
                return;
            }
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => {
                if needs_repaint {
                    self.trigger_redraw();
                }
                return;
            }
            CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.surface_config);
                self.trigger_redraw();
                return;
            }
            CurrentSurfaceTexture::Lost => {
                let surface = self.instance.create_surface(self.window.clone());
                let surface = match surface {
                    Ok(surface) => surface,
                    Err(err) => {
                        log::error!(
                            "Failed to recreate surface after losing original surface texture: {err:?}"
                        );
                        return;
                    }
                };
                self.surface = surface;
                self.surface.configure(&self.device, &self.surface_config);
                self.trigger_redraw();
                return;
            }
            CurrentSurfaceTexture::Validation => return,
        };

        // step 3: encode and submit egui render pass commands
        let texture_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let renderer = &mut self.egui_renderer;
        let window_size = self.window.inner_size();
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [window_size.width.max(1), window_size.height.max(1)],
            pixels_per_point: full_output.pixels_per_point,
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("main_window_command_encoder"),
            });
        // our own pre render-pass wgpu passes
        self.ui
            .borrow_mut()
            .on_command_encoder(&mut encoder, renderer);
        // update and free textures
        for (texture_id, image_deltas) in full_output.textures_delta.set.iter_mut() {
            while let Some(image_delta) = image_deltas.pop() {
                renderer.update_texture(&self.device, &self.queue, *texture_id, &image_delta);
            }
        }
        for texture_id in full_output.textures_delta.free.iter() {
            renderer.free_texture(texture_id);
        }
        full_output.textures_delta.clear();
        // start egui render pass
        let command_buffers = renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            paint_jobs.as_slice(),
            &screen_descriptor,
        );
        let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("egui_render_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &texture_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let mut render_pass = render_pass.forget_lifetime();
        renderer.render(&mut render_pass, paint_jobs.as_slice(), &screen_descriptor);
        // @NOTE: because of .forget_lifetime(), drop the render pass before finishing the encoder
        drop(render_pass);
        self.queue.submit(
            command_buffers
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );

        // step 4: present surface texture
        self.queue.present(surface_texture);

        if needs_repaint {
            self.trigger_redraw();
        }
    }
}

/// Wraps `WgpuWindow` since the window can be created/recreated across `resumed` events.
pub struct WinitApplication<'a> {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    title: String,
    initial_size: Option<[f32; 2]>,
    window: Option<WgpuWindow<'a>>,
    ui: Rc<RefCell<dyn EguiApp + 'a>>,
    pump_mode: bool,
    close_requested: bool,
}

impl<'a> WinitApplication<'a> {
    pub fn new(
        instance: wgpu::Instance,
        device: wgpu::Device,
        adapter: wgpu::Adapter,
        queue: wgpu::Queue,
        ui: Rc<RefCell<dyn EguiApp + 'a>>,
    ) -> Self {
        Self {
            instance,
            device,
            adapter,
            queue,
            title: "EC-FDTD 3D Visualiser".to_owned(),
            initial_size: None,
            window: None,
            ui,
            pump_mode: false,
            close_requested: false,
        }
    }

    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    pub fn with_initial_size(mut self, size: Option<[f32; 2]>) -> Self {
        self.initial_size = size;
        self
    }

    pub fn with_pump_mode(mut self, pump_mode: bool) -> Self {
        self.pump_mode = pump_mode;
        self
    }

    pub fn is_closed(&self) -> bool {
        self.close_requested
    }

    pub fn has_window(&self) -> bool {
        self.window.is_some()
    }

    pub fn request_redraw(&mut self) {
        if let Some(window) = self.window.as_mut() {
            window.trigger_redraw();
        }
    }

    pub fn set_window_title(&mut self, title: &str) {
        self.title = title.to_owned();
        if let Some(window) = self.window.as_ref() {
            window.set_title(title);
        }
    }

    pub fn close_window(&mut self) {
        self.close_requested = true;
        self.window = None;
    }
}

impl winit::application::ApplicationHandler for WinitApplication<'_> {
    fn resumed(&mut self, event_loop: &winit::event_loop::ActiveEventLoop) {
        if self.close_requested || self.window.is_some() {
            return;
        }
        let context = egui::Context::default();
        let mut viewport_builder = egui::ViewportBuilder::default().with_title(self.title.clone());
        if let Some([width, height]) = self.initial_size {
            viewport_builder = viewport_builder.with_inner_size([width, height]);
        }
        context.set_fonts(egui::FontDefinitions::default());
        context.set_theme(egui::ThemePreference::default());
        visualiser_ui::ui::theme::install(&context);
        let winit_window =
            egui_winit::create_window(&context, event_loop, &viewport_builder).unwrap();
        let wgpu_window = WgpuWindow::new(
            winit_window,
            context,
            self.instance.clone(),
            self.adapter.clone(),
            self.device.clone(),
            self.queue.clone(),
            self.ui.clone(),
        )
        .unwrap();
        log::debug!("Recreated wgpu window on resume");

        self.window = Some(wgpu_window);
    }

    fn window_event(
        &mut self,
        event_loop: &winit::event_loop::ActiveEventLoop,
        _id: winit::window::WindowId,
        event: winit::event::WindowEvent,
    ) {
        let Some(window) = self.window.as_mut() else {
            return;
        };
        let is_exit = window.on_window_event(&event);
        if is_exit {
            self.close_requested = true;
            self.window = None;
            if !self.pump_mode {
                event_loop.exit();
            }
        }
    }

    fn exiting(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop) {
        self.close_requested = true;
        self.window = None;
    }
}
