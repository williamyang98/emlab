#![cfg(target_arch = "wasm32")]

use ec_fdtd_wasm::{
    WasmCamera3D, WasmCanvasRenderer, WasmFieldRenderer, WasmFieldStreamer, WasmGpuContext,
    WasmProbeSpec, WasmRenderTarget, WasmSetup, WasmVectorProbeSpec,
};
use js_sys::{Array, Float32Array, Float64Array, Function, Reflect, Uint8ClampedArray, Uint32Array};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::{wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_browser);

fn js_prop(obj: &JsValue, key: &str) -> JsValue {
    Reflect::get(obj, &JsValue::from_str(key))
        .unwrap_or_else(|e| panic!("failed to read JS property '{key}': {e:?}"))
}

fn js_call0(obj: &JsValue, method: &str) -> JsValue {
    let func: Function = js_prop(obj, method)
        .dyn_into()
        .unwrap_or_else(|_| panic!("JS property '{method}' is not a Function"));
    func.call0(obj)
        .unwrap_or_else(|e| panic!("JS method '{method}()' threw: {e:?}"))
}

fn js_call1(obj: &JsValue, method: &str, arg: &JsValue) -> JsValue {
    let func: Function = js_prop(obj, method)
        .dyn_into()
        .unwrap_or_else(|_| panic!("JS property '{method}' is not a Function"));
    func.call1(obj, arg)
        .unwrap_or_else(|e| panic!("JS method '{method}(arg)' threw: {e:?}"))
}

#[wasm_bindgen_test]
async fn context_stream_and_setup_validation() {
    // 1. Verify the JS-exported Promise constructor `GpuContext.create(true)` resolves with
    //    WebGPU's strict 8-storage-buffer limit.
    let js_ctx = JsFuture::from(WasmGpuContext::create(Some(true)))
        .await
        .expect("GpuContext.create(true) must resolve in headless Chrome WebGPU");
    let max_sb = js_prop(&js_ctx, "maxStorageBuffersPerShaderStage")
        .as_f64()
        .expect("maxStorageBuffersPerShaderStage must be a number") as u32;
    assert_eq!(max_sb, 8);

    // 2. Verify typed context + stream lifecycle & events.
    let ctx = WasmGpuContext::create_async(Some(true))
        .await
        .expect("WasmGpuContext::create_async must succeed");
    assert_eq!(ctx.max_storage_buffers_per_shader_stage(), 8);

    let stream = ctx.stream(Some("wasm_test_stream".to_owned()));
    stream.set_auto_flush_threshold(Some(16));
    assert_eq!(stream.auto_flush_threshold(), Some(16));

    let ev_val = JsFuture::from(stream.flush_with_event())
        .await
        .expect("flush_with_event must resolve");
    assert!(ev_val.is_undefined());

    // 3. Pure-CPU setup validation errors return Err(JsValue) without panicking.
    let mut setup = WasmSetup::new(8, 8, 8, Some(1e-3), Some(1e-3), Some(1e-3), Some(2))
        .expect("valid setup");
    assert!(setup.pml_enabled());
    assert!(setup.set_dt(-1.0).is_err());
    assert!(setup.set_courant_number(1.5).is_err());
    assert!(setup.set_grid_spacing(&[1e-3; 4], &[1e-3; 8], &[1e-3; 8]).is_err());
}

#[wasm_bindgen_test]
async fn simulation_step_write_read_and_reset() {
    let ctx = WasmGpuContext::create_async(Some(true))
        .await
        .expect("WebGPU context");
    let stream = ctx.stream(Some("step_io_stream".to_owned()));

    let mut setup = WasmSetup::new(12, 12, 12, Some(1e-3), Some(1e-3), Some(1e-3), Some(2))
        .expect("valid setup");
    setup.add_pec_sheet("z", 3, 2, 10, 2, 10).expect("pec sheet");
    setup
        .add_lumped_rlc(8, 6, 4, 1, 1, 2, "z", Some(50.0), None, None)
        .expect("lumped resistor");

    let mut sim = setup.bake_simulation(&stream).expect("bake_simulation");
    let src = sim
        .add_source(6, 6, 5, 1, 1, 2, "z", Some(1.0), Some("dipole".to_owned()))
        .expect("add_source");

    // 1. Runtime subvolume write -> read_data round-trip.
    let written = vec![1.25f32, -2.5, 3.75, 4.0, -5.5, 6.25];
    sim.write_data("Vz", &written, Some(4), Some(5), Some(6), Some(3), Some(2), Some(1))
        .expect("write_data subvolume");
    let snap = JsFuture::from(
        sim.read_data(
            "Vz",
            Some(4),
            Some(5),
            Some(6),
            Some(3),
            Some(2),
            Some(1),
            None,
            None,
            None,
        )
        .expect("read_data subvolume"),
    )
    .await
    .expect("read_data promise");
    let shape: Uint32Array = js_prop(&snap, "shape").dyn_into().expect("Uint32Array");
    assert_eq!(shape.to_vec(), vec![1, 2, 3]);
    let data: Float32Array = js_prop(&snap, "data").dyn_into().expect("Float32Array");
    assert_eq!(data.to_vec(), written);

    // 2. Step simulation and verify nonzero radiated 2D slice.
    for step in 0..16 {
        let amp = (-(step as f32 - 5.0).powi(2) / 9.0).exp();
        sim.update_source(&src, amp).expect("update_source");
        sim.step();
    }
    assert_eq!(sim.current_step(), 16);

    let slice = JsFuture::from(
        sim.read_slice("Vz", "z", 5, None, None)
            .expect("read_slice"),
    )
    .await
    .expect("read_slice promise");
    let slice_data: Float32Array = js_prop(&slice, "data").dyn_into().expect("Float32Array");
    let peak = slice_data
        .to_vec()
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
    assert!(peak > 1e-6, "expected nonzero radiated Vz, got peak={peak}");

    // 3. Reset clears fields and resets step counter to 0.
    sim.reset_fields();
    assert_eq!(sim.current_step(), 0);
    let after_reset = JsFuture::from(
        sim.read_slice("Vz", "z", 5, None, None)
            .expect("read_slice after reset"),
    )
    .await
    .expect("read_slice after reset promise");
    let after_data: Float32Array = js_prop(&after_reset, "data")
        .dyn_into()
        .expect("Float32Array");
    assert!(
        after_data.to_vec().iter().all(|&v| v == 0.0),
        "reset_fields must zero Vz"
    );
}

#[wasm_bindgen_test]
async fn probes_vector_probes_and_microstrip_port() {
    let ctx = WasmGpuContext::create_async(Some(true))
        .await
        .expect("WebGPU context");
    let stream = ctx.stream(Some("probes_stream".to_owned()));

    let mut setup = WasmSetup::new(20, 14, 12, Some(0.5e-3), Some(0.5e-3), Some(0.5e-3), Some(2))
        .expect("valid setup");
    setup.add_pec_sheet("z", 3, 2, 18, 2, 12).expect("gnd");
    setup.add_pec_sheet("z", 5, 2, 18, 6, 8).expect("trace");

    let mut sim = setup.bake_simulation(&stream).expect("bake_simulation");
    let src = sim
        .add_source(4, 6, 3, 1, 3, 2, "z", Some(1.0), Some("launch".to_owned()))
        .expect("add_source");

    let p_scalar = sim
        .add_probe(
            &WasmProbeSpec::point("vz_pt", "vz", 8, 7, 4)
                .expect("point spec")
                .with_batch_size(4)
                .with_allow_overwrite(false),
        )
        .expect("add_probe");
    let p_energy = sim
        .add_vector_probe(
            &WasmVectorProbeSpec::domain_energy("e_v", Some("v".to_owned()))
                .expect("domain_energy spec")
                .with_batch_size(4)
                .with_retain_history(false),
        )
        .expect("add_vector_probe");
    let port = sim
        .add_microstrip_port("port1", 10, 6, 8, 3, 5, 5, None, None, Some(true), Some(4))
        .expect("add_microstrip_port");

    let steps = 10usize;
    for step in 0..steps {
        let amp = (-(step as f32 - 3.0).powi(2) / 4.0).exp();
        sim.update_source(&src, amp).expect("update_source");
        sim.step();

        // Await any filled batch tickets along the way so the 3-slot probe ring never fills.
        let t_s = sim.sample_probe(&p_scalar).expect("sample_probe");
        let t_v = sim
            .sample_vector_probe(&p_energy)
            .expect("sample_vector_probe");
        let t_pv = sim.sample_probe(&port.v_probe()).expect("sample port V");
        let t_pi = sim.sample_probe(&port.i_probe()).expect("sample port I");
        if (step + 1) % 4 == 0 {
            sim.flush();
            let _ = JsFuture::from(t_s).await.expect("scalar batch");
            let _ = JsFuture::from(t_v).await.expect("vector batch");
            let _ = JsFuture::from(t_pv).await.expect("port V batch");
            let _ = JsFuture::from(t_pi).await.expect("port I batch");
        }
    }

    let _ = sim.flush_all_probes().expect("flush_all_probes");
    sim.flush();

    let scalar_hist = JsFuture::from(p_scalar.read_history())
        .await
        .expect("scalar read_history");
    let scalar_len = js_prop(&scalar_hist, "length").as_f64().unwrap() as usize;
    assert_eq!(scalar_len, steps);
    let scalar_vals: Float32Array = js_prop(&scalar_hist, "values").dyn_into().unwrap();
    assert!(scalar_vals.to_vec().iter().all(|v| v.is_finite()));

    let vi = JsFuture::from(port.read_vi()).await.expect("port read_vi");
    let v_arr: Float64Array = js_prop(&vi, "voltage").dyn_into().unwrap();
    let i_arr: Float64Array = js_prop(&vi, "current").dyn_into().unwrap();
    assert_eq!(v_arr.length() as usize, steps);
    assert_eq!(i_arr.length() as usize, steps);
    assert!(v_arr.to_vec().iter().all(|v| v.is_finite()));
    assert!(i_arr.to_vec().iter().all(|v| v.is_finite()));
}

#[wasm_bindgen_test]
async fn field_streamer_multichannel_capture_and_ticket() {
    let ctx = WasmGpuContext::create_async(Some(true))
        .await
        .expect("WebGPU context");
    let stream = ctx.stream(Some("streamer_test".to_owned()));
    let setup = WasmSetup::new(10, 10, 8, Some(1e-3), Some(1e-3), Some(1e-3), Some(2))
        .expect("valid setup");
    let mut sim = setup.bake_simulation(&stream).expect("bake_simulation");
    let _src = sim
        .add_source(5, 5, 4, 1, 1, 1, "z", Some(1.0), Some("src".to_owned()))
        .expect("add_source");

    let mut streamer = WasmFieldStreamer::new(
        &sim.field_data(),
        &sim.stream(),
        Some(4),
        Some("drop_oldest".to_owned()),
    )
    .expect("WasmFieldStreamer::new");
    streamer
        .add_slice("vz_mid", "Vz", "z", 4, Some(1), Some(1))
        .expect("add_slice");
    streamer
        .add_subvolume(
            "vz_sub",
            "Vz",
            2,
            2,
            2,
            Some(4),
            Some(4),
            Some(2),
            Some(1),
            Some(1),
            Some(1),
        )
        .expect("add_subvolume");

    for _ in 0..8 {
        sim.step();
    }
    let ticket = streamer
        .capture_ticket()
        .expect("capture_ticket")
        .expect("capture_ticket must return Some(Promise)");
    sim.flush();

    let frame = JsFuture::from(ticket).await.expect("StreamFrame promise");
    assert_eq!(js_prop(&frame, "step").as_f64().unwrap() as usize, 8);
    let names: Array = js_call0(&frame, "channelNames").dyn_into().unwrap();
    assert_eq!(names.length(), 2);

    let sub_snap = js_call1(&frame, "field", &JsValue::from_str("vz_sub"));
    assert!(!sub_snap.is_undefined());
    let sub_shape: Uint32Array = js_prop(&sub_snap, "shape").dyn_into().unwrap();
    assert_eq!(sub_shape.to_vec(), vec![2, 4, 4]);
    let sub_data: Float32Array = js_prop(&sub_snap, "data").dyn_into().unwrap();
    let max_val = sub_data
        .to_vec()
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
    assert!(max_val > 1e-6, "expected nonzero streamed Vz, got {max_val}");
}

#[wasm_bindgen_test]
async fn render_target_volume_and_slice_read_to_cpu() {
    let ctx = WasmGpuContext::create_async(Some(true))
        .await
        .expect("WebGPU context");
    let stream = ctx.stream(Some("render_target_test".to_owned()));
    let setup = WasmSetup::new(10, 10, 8, Some(1e-3), Some(1e-3), Some(1e-3), Some(2))
        .expect("valid setup");
    let mut sim = setup.bake_simulation(&stream).expect("bake_simulation");
    let _src = sim
        .add_source(5, 5, 4, 1, 1, 1, "z", Some(1.0), Some("src".to_owned()))
        .expect("add_source");
    for _ in 0..10 {
        sim.step();
    }

    let mut target = WasmRenderTarget::new(&ctx, 64, 48).expect("RenderTarget::new");
    let cam = WasmCamera3D::fit_to_grid(12, 12, 8);
    let mut vol = WasmFieldRenderer::volume(Some(cam.clone()), None);
    vol.configure_volume(None, None, Some(40.0), None, None)
        .expect("configure_volume");
    target.clear(&sim.stream(), None, None, None, None);
    sim.render(&mut vol, &target).expect("sim.render volume");

    let vol_pixels: Uint8ClampedArray = JsFuture::from(
        target
            .read_to_cpu(&sim.stream())
            .expect("read_to_cpu volume"),
    )
    .await
    .expect("read_to_cpu volume promise")
    .dyn_into()
    .expect("Uint8ClampedArray");
    assert_eq!(vol_pixels.length() as usize, 64 * 48 * 4);
    assert!(
        vol_pixels.to_vec().iter().any(|&b| b > 0),
        "volume render produced all-zero pixels"
    );

    // Resize target and render a head-on 2D slice via FieldData::render.
    target.resize(80, 40).expect("target.resize");
    assert_eq!(target.width(), 80);
    assert_eq!(target.height(), 40);

    let slc_cam =
        WasmCamera3D::fit_slice(12, 12, 8, Some("z".to_owned()), Some(4), Some(2.0), None)
            .expect("fit_slice");
    let mut slc = WasmFieldRenderer::slice(Some(slc_cam), Some("z".to_owned()), Some(4), Some(1.0))
        .expect("slice renderer");
    slc.configure_slice(None, None, None, None, Some(40.0), Some(false), None)
        .expect("configure_slice");
    target.clear(&sim.stream(), None, None, None, None);
    sim.field_data()
        .render(&sim.stream(), &mut slc, &target)
        .expect("field_data.render slice");

    let slc_pixels: Uint8ClampedArray = JsFuture::from(
        target
            .read_to_cpu(&sim.stream())
            .expect("read_to_cpu slice"),
    )
    .await
    .expect("read_to_cpu slice promise")
    .dyn_into()
    .expect("Uint8ClampedArray");
    assert_eq!(slc_pixels.length() as usize, 80 * 40 * 4);
    assert!(
        slc_pixels.to_vec().iter().any(|&b| b > 0),
        "slice render produced all-zero pixels"
    );
}

#[wasm_bindgen_test]
async fn canvas_renderer_renders_volume_and_slice_to_dom_canvas() {
    let ctx = WasmGpuContext::create_async(Some(true))
        .await
        .expect("WebGPU context");
    let stream = ctx.stream(Some("canvas_test".to_owned()));
    let setup = WasmSetup::new(10, 10, 8, Some(1e-3), Some(1e-3), Some(1e-3), Some(2))
        .expect("valid setup");
    let mut sim = setup.bake_simulation(&stream).expect("bake_simulation");
    let _src = sim
        .add_source(5, 5, 4, 1, 1, 1, "z", Some(1.0), Some("src".to_owned()))
        .expect("add_source");
    for _ in 0..6 {
        sim.step();
    }

    let document = web_sys::window()
        .expect("browser window")
        .document()
        .expect("browser document");
    let canvas: web_sys::HtmlCanvasElement = document
        .create_element("canvas")
        .expect("create canvas")
        .dyn_into()
        .expect("HtmlCanvasElement");
    canvas.set_width(64);
    canvas.set_height(48);
    if let Some(body) = document.body() {
        let _ = body.append_child(&canvas);
    }

    let mut canvas_renderer =
        WasmCanvasRenderer::new(&sim.field_data(), &sim.stream(), canvas)
            .expect("WasmCanvasRenderer::new");
    let cam = WasmCamera3D::fit_to_grid(10, 10, 8);
    let mut vol = WasmFieldRenderer::volume(Some(cam.clone()), None);
    let mut slc = WasmFieldRenderer::slice(Some(cam), Some("z".to_owned()), Some(4), Some(0.75))
        .expect("slice renderer");

    if canvas_renderer
        .begin_frame(None, None, None, None)
        .expect("begin_frame")
    {
        canvas_renderer.draw(&mut vol).expect("draw volume");
        canvas_renderer.draw(&mut slc).expect("draw slice");
        canvas_renderer.present().expect("present");
    }
    canvas_renderer.resize(80, 40).expect("canvas_renderer.resize");
    canvas_renderer
        .render(&mut slc)
        .expect("canvas_renderer.render(slice)");

    let _ = JsFuture::from(sim.sync()).await.expect("sim.sync");
}
