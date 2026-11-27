use std::sync::{Arc, Mutex};
use std::rc::Rc;
use std::cell::RefCell;

pub trait EguiApp {
    // egui initialisation
    fn on_init(&mut self, renderer: &mut egui_wgpu::Renderer);
    // regular egui ui
    fn on_ui(&mut self, ui: &mut egui::Ui);
    // custom shaders in components that need a command encoder
    fn on_command_encoder(&mut self, encoder: &mut wgpu::CommandEncoder, renderer: &mut egui_wgpu::Renderer);
    // prevent the egui app from doing surface.configure() when the compute thread is using the queue
    fn get_wgpu_lock(&self) -> Arc<Mutex<()>>;
}

// WgpuWindow allows us to control exactly when we want a ui redraw using a lock to interleave
// commands sent by the compute thread and the render thread without causing egui to panic because
// the device queue was busy
pub struct WgpuWindow {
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
    ui: Rc<RefCell<dyn EguiApp>>,
    wgpu_lock: Arc<Mutex<()>>,
}

impl WgpuWindow {
    pub fn new(
        window: winit::window::Window,
        context: egui::Context,
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        ui: Rc<RefCell<dyn EguiApp>>,
    ) -> anyhow::Result<Self> {
        let wgpu_lock = ui.borrow_mut().get_wgpu_lock();
        let window = Arc::new(window);
        let initial_window_size = window.inner_size();

        let surface = instance.create_surface(window.clone())?;
        let mut surface_config = surface
            .get_default_config(&adapter, initial_window_size.width, initial_window_size.height)
            .ok_or(anyhow::Error::msg("Failed to get default config for wgpu surface"))?;
        surface_config.format = wgpu::TextureFormat::Bgra8Unorm;
        surface_config.present_mode = wgpu::PresentMode::AutoVsync;

        let lock = wgpu_lock.lock().unwrap();
        surface.configure(&device, &surface_config);
        drop(lock);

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
        ui.borrow_mut().on_init(&mut egui_renderer);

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
            wgpu_lock,
        })
    }

    pub fn on_window_event(&mut self, event: &winit::event::WindowEvent) -> bool {
        let response = self.egui_state.on_window_event(&self.window, event);
        if response.repaint {
            self.trigger_redraw();
        }
        if response.consumed {
            return false;
        }

        use winit::event::WindowEvent;
        match event {
            WindowEvent::CloseRequested => {
                return true;
            },
            WindowEvent::RedrawRequested => self.on_redraw_requested(),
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

        let wgpu_guard = self.wgpu_lock.lock().unwrap();
        self.surface.configure(&self.device, &self.surface_config);
        drop(wgpu_guard);

        self.trigger_redraw();
    }

    pub fn trigger_redraw(&mut self) {
        if !self.is_redraw_requested {
            self.is_redraw_requested = true;
            self.window.request_redraw();
        }
    }

    pub fn on_redraw_requested(&mut self) {
        self.is_redraw_requested = false;

        // step 1: egui tessellation
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let context = self.egui_state.egui_ctx();
        context.begin_pass(raw_input);
        context.root_ui(|ui| {
            self.ui.borrow_mut().on_ui(ui);
        });
        let mut full_output = context.end_pass();
        let paint_jobs = context.tessellate(full_output.shapes, full_output.pixels_per_point);

        // https://docs.rs/wgpu/30.0.2/wgpu/enum.CurrentSurfaceTexture.html
        // step 2: handle surface texture
        let wgpu_guard = self.wgpu_lock.lock().unwrap();
        use wgpu::CurrentSurfaceTexture;
        let surface_texture = match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(surface_texture) => surface_texture,
            CurrentSurfaceTexture::Suboptimal(_surface_texture) => {
                // reconfiguure for optimal performance
                self.surface.configure(&self.device, &self.surface_config);
                return;
            },
            CurrentSurfaceTexture::Timeout => return, // recommended skip
            CurrentSurfaceTexture::Occluded => return, // recommended skip
            CurrentSurfaceTexture::Outdated => {
                // underlying surface changed and configuration outdated
                self.surface.configure(&self.device, &self.surface_config);
                return;
            },
            CurrentSurfaceTexture::Lost => {
                let surface = self.instance.create_surface(self.window.clone());
                let surface = match surface {
                    Ok(surface) => surface,
                    Err(err) => {
                        log::error!("Failed to recreate surface after losing original surface texture: {err:?}");
                        return;
                    },
                };
                self.surface = surface;
                self.surface.configure(&self.device, &self.surface_config);
                return;
            },
            CurrentSurfaceTexture::Validation => return, // recommended attend to error
        };
        drop(wgpu_guard);

        // step 3: encode and submit egui render pass commands
        let texture_view = surface_texture.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let renderer = &mut self.egui_renderer;
        let window_size = self.window.inner_size();
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [window_size.width.max(1), window_size.height.max(1)],
            pixels_per_point: full_output.pixels_per_point,
        };
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("main_window_command_encoder"),
        });
        // our own pre render-pass wgpu passes
        self.ui.borrow_mut().on_command_encoder(&mut encoder, renderer);
        // update and free textures
        for (texture_id, image_deltas) in full_output.textures_delta.set.iter_mut() {
            while let Some(image_delta) = image_deltas.pop() {
                renderer.update_texture(&self.device, &self.queue, *texture_id, &image_delta);
            }
        }
        for texture_id in full_output.textures_delta.free.iter() {
            renderer.free_texture(&texture_id);
        }
        full_output.textures_delta.clear();
        // start egui render pass
        let _command_buffers = renderer.update_buffers(&self.device, &self.queue, &mut encoder, paint_jobs.as_slice(), &screen_descriptor);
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
        // @NOTE: because of the stupid .forget_lifetime() call we need to manually drop this
        //        otherwise the renderpass will persist after its supposed to be moved into the encoder
        //        and cause a very confusing error about the renderpass not being finished
        drop(render_pass);
        self.queue.submit(Some(encoder.finish()));

        // step 4: present surface texture
        self.queue.present(surface_texture);
    }
}

// WinitApplication wraps around WgpuWindow since WgpuWindow can be destroyed/created while WinitApplication persists
pub struct WinitApplication {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    window: Option<WgpuWindow>,
    ui: Rc<RefCell<dyn EguiApp>>,
}

impl WinitApplication {
    pub fn new(
        instance: wgpu::Instance,
        device: wgpu::Device,
        adapter: wgpu::Adapter,
        queue: wgpu::Queue,
        ui: Rc<RefCell<dyn EguiApp>>,
    ) -> Self {
        Self {
            instance: instance.clone(),
            device: device.clone(),
            adapter: adapter.clone(),
            queue: queue.clone(),
            window: None,
            ui,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum UserEvent {
    ForceRefresh,
}

impl winit::application::ApplicationHandler<UserEvent> for WinitApplication {
        // Apparently windows can get destroyed/created on a whim for mobile platforms which necessitates this
    fn resumed(&mut self, event_loop: &winit::event_loop::ActiveEventLoop) {
        let context = egui::Context::default();
        let viewport_builder = egui::ViewportBuilder::default();
        context.set_fonts(egui::FontDefinitions::default());
        context.set_theme(egui::ThemePreference::default());
        let winit_window = egui_winit::create_window(&context, event_loop, &viewport_builder).unwrap();
        let wgpu_window = WgpuWindow::new(
            winit_window,
            context,
            self.instance.clone(),
            self.adapter.clone(),
            self.device.clone(),
            self.queue.clone(),
            self.ui.clone(),
        ).unwrap();
        log::debug!("Recreated wgpu window on resume");

        self.window = Some(wgpu_window);
    }

    fn window_event(&mut self, event_loop: &winit::event_loop::ActiveEventLoop, _id: winit::window::WindowId, event: winit::event::WindowEvent) {
        let window = self.window.as_mut().expect("Event loop shouldn't be able to exist without window");
        let is_exit = window.on_window_event(&event);
        if is_exit {
            event_loop.exit();
        }
    }

    fn user_event(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop, event: UserEvent) {
        let window = self.window.as_mut().expect("Event loop shouldn't be able to exist without window");
        match event {
            UserEvent::ForceRefresh => {
                window.trigger_redraw();
            },
        }
    }
}