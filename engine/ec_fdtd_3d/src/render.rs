//! Stream-ordered field I/O specifications (`ReadSpec`, `WriteSpec`) and composable GPU texture
//! rendering primitives (`TextureSpec`, `RenderTarget`, `RgbaImage`, `FieldRenderShader`).

use gpu_common::memory::TrackedDevice as _;
use cgmath::Vector3;
use gpu_common::{GpuContext, GpuError, GpuReadback, GpuStream, ReadbackDecoder, primitives::Axis3D};
use ndarray::Array3;

use crate::{
    error::{FdtdError, FdtdResult},
    field_component::FieldTarget,
    grid::FieldData,
};

/// Specification for stream-ordered GPU-to-CPU field extraction via [`crate::simulation::Simulation::read_data`].
///
/// All 3D coordinates (`offset`, `size`, `stride`) use [`Vector3<usize>`] in `(x, y, z)` order;
/// extracted `ArrayD<f32>` outputs use C-order `(z, y, x)` (with the sliced axis squeezed for 2D slices).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadSpec {
    pub field: FieldTarget,
    /// Start index `(x, y, z)` inside the target field.
    pub offset: Vector3<usize>,
    /// Source box extent `(size_x, size_y, size_z)` (`None` spans from `offset` to the end of the field).
    pub size: Option<Vector3<usize>>,
    /// Sampling stride `(stride_x, stride_y, stride_z)` (each >= 1).
    pub stride: Vector3<usize>,
    /// Optional 2D slice axis to squeeze out of the returned `ArrayD<f32>` shape.
    pub squeeze_axis: Option<Axis3D>,
}

impl ReadSpec {
    /// Reads the entire 3D field contiguously (`shape = [nz, ny, nx]`, zero-compute fast path).
    pub fn full(field: FieldTarget) -> Self {
        Self {
            field,
            offset: Vector3::new(0, 0, 0),
            size: None,
            stride: Vector3::new(1, 1, 1),
            squeeze_axis: None,
        }
    }

    /// Reads an axis-aligned 3D subvolume `[offset .. offset + size)` with optional downsampling `stride`.
    pub fn subvolume(
        field: FieldTarget,
        offset: Vector3<usize>,
        size: Option<Vector3<usize>>,
        stride: Vector3<usize>,
    ) -> Self {
        Self {
            field,
            offset,
            size,
            stride,
            squeeze_axis: None,
        }
    }

    /// Reads a 2D slice along `axis` at `index` with 2D stride matching the 2D output shape:
    /// - `Z` slice -> shape `(out_y, out_x)`, `stride_2d = [stride_y, stride_x]`
    /// - `Y` slice -> shape `(out_z, out_x)`, `stride_2d = [stride_z, stride_x]`
    /// - `X` slice -> shape `(out_z, out_y)`, `stride_2d = [stride_z, stride_y]`
    pub fn slice(field: FieldTarget, axis: Axis3D, index: usize, stride_2d: [usize; 2]) -> Self {
        let [s0, s1] = stride_2d;
        let (offset, size, stride) = match axis {
            Axis3D::Z => (Vector3::new(0, 0, index), None, Vector3::new(s1, s0, 1)),
            Axis3D::Y => (Vector3::new(0, index, 0), None, Vector3::new(s1, 1, s0)),
            Axis3D::X => (Vector3::new(index, 0, 0), None, Vector3::new(1, s1, s0)),
        };
        Self {
            field,
            offset,
            size,
            stride,
            squeeze_axis: Some(axis),
        }
    }
}

/// Specification for stream-ordered runtime host-to-GPU writes via [`crate::simulation::Simulation::write_data`].
///
/// Coordinates `offset` and `size` use [`Vector3<usize>`] in `(x, y, z)` order; the input
/// `Array3<f32>` must have C-order shape `[size.z, size.y, size.x]` (or full field shape when
/// `size` is `None`).
///
/// Supports dynamic fields (`Vx..Iz`) and equivalent-circuit parameters (`Rx..Lz`). Mutating `R`
/// or `C` automatically re-bakes `alpha`/`beta` on that axis in stream order; mutating `L`
/// automatically re-bakes `phi` in stream order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteSpec {
    pub field: FieldTarget,
    /// Start index `(x, y, z)` inside the target field.
    pub offset: Vector3<usize>,
    /// Box extent `(size_x, size_y, size_z)` (`None` writes the full field starting at `offset`).
    pub size: Option<Vector3<usize>>,
}

impl WriteSpec {
    /// Overwrites the entire 3D field buffer (`offset = (0, 0, 0)`, full field shape).
    pub fn full(field: FieldTarget) -> Self {
        Self {
            field,
            offset: Vector3::new(0, 0, 0),
            size: None,
        }
    }

    /// Overwrites an axis-aligned 3D sub-box `[offset .. offset + size)` inside `field`.
    pub fn subvolume(field: FieldTarget, offset: Vector3<usize>, size: Vector3<usize>) -> Self {
        Self {
            field,
            offset,
            size: Some(size),
        }
    }
}

/// Descriptor for an offscreen 2D texture render target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureSpec {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
}

impl TextureSpec {
    pub fn rgba8(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            format: wgpu::TextureFormat::Rgba8Unorm,
        }
    }
}

/// Tightly packed 8-bit RGBA image returned by [`RenderTarget::read_to_cpu`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    /// Tightly packed row-major RGBA8 bytes (`width * height * 4`).
    pub pixels: Vec<u8>,
}

impl RgbaImage {
    /// Converts this image into an `(height, width, 4)` `u8` `ndarray::Array3`.
    pub fn into_array3(self) -> Array3<u8> {
        Array3::from_shape_vec((self.height as usize, self.width as usize, 4), self.pixels)
            .expect("RgbaImage pixels length must equal height * width * 4")
    }
}

/// Decodes a 256-byte-aligned GPU texture readback into a tightly packed [`RgbaImage`].
#[derive(Clone, Copy, Debug)]
pub struct RgbaImageDecoder {
    pub width: u32,
    pub height: u32,
    pub padded_bytes_per_row: u32,
}

impl ReadbackDecoder for RgbaImageDecoder {
    type Output = RgbaImage;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        let w = self.width as usize;
        let h = self.height as usize;
        let unpadded = w * 4;
        let padded = self.padded_bytes_per_row as usize;
        let expected_mapped = padded * h;
        if mapped.len() < expected_mapped {
            return Err(GpuError::Validation(format!(
                "Texture readback length {} < expected {}",
                mapped.len(),
                expected_mapped
            )));
        }
        let mut pixels = vec![0u8; unpadded * h];
        for row in 0..h {
            let src = row * padded;
            let dst = row * unpadded;
            pixels[dst..dst + unpadded].copy_from_slice(&mapped[src..src + unpadded]);
        }
        Ok(RgbaImage {
            width: self.width,
            height: self.height,
            pixels,
        })
    }
}

/// Pluggable GPU render/compute shader that renders [`FieldData`] into a 2D texture view.
///
/// Decouples `ec_fdtd_3d` from `visualiser_ui` so built-in volume/slice renderers and custom user
/// WGSL shaders all compose onto the same [`GpuStream`] (including stream-ordered uniform staging
/// and compute pre-passes) and return the exact same [`GpuReadback`] ticket semantics as
/// `read_data` and `sample_probes`.
pub trait FieldRenderShader {
    fn encode_render(
        &mut self,
        stream: &GpuStream,
        field_data: &FieldData,
        target_view: &wgpu::TextureView,
        spec: TextureSpec,
    ) -> FdtdResult<()>;
}

/// Borrowed GPU 2D texture view + dimensions/format passed to [`FieldData::render`] and
/// [`crate::simulation::Simulation::render`].
///
/// Accepts either `&RenderTarget` or a raw `(&wgpu::TextureView, TextureSpec)` (e.g. a swapchain
/// `<canvas>` frame or external texture).
#[derive(Clone, Copy)]
pub struct RenderView<'a> {
    pub view: &'a wgpu::TextureView,
    pub spec: TextureSpec,
}

impl<'a> RenderView<'a> {
    pub fn new(view: &'a wgpu::TextureView, spec: TextureSpec) -> Self {
        Self { view, spec }
    }
}

impl<'a> From<&'a RenderTarget> for RenderView<'a> {
    fn from(target: &'a RenderTarget) -> Self {
        Self {
            view: target.view(),
            spec: target.spec(),
        }
    }
}

impl<'a> From<(&'a wgpu::TextureView, TextureSpec)> for RenderView<'a> {
    fn from((view, spec): (&'a wgpu::TextureView, TextureSpec)) -> Self {
        Self { view, spec }
    }
}

/// Encodes `shader` zero-copy into `target` (`&RenderTarget` or `(&wgpu::TextureView, TextureSpec)`)
/// onto `stream`, without allocating a target texture or enqueuing a CPU readback.
pub fn encode_render<'a, S: FieldRenderShader>(
    field_data: &FieldData,
    stream: &GpuStream,
    shader: &mut S,
    target: impl Into<RenderView<'a>>,
) -> FdtdResult<()> {
    let target = target.into();
    if target.spec.width == 0 || target.spec.height == 0 {
        return Err(FdtdError::Render(format!(
            "TextureSpec dimensions must be > 0 (got {}x{})",
            target.spec.width, target.spec.height
        )));
    }
    shader.encode_render(stream, field_data, target.view, target.spec)
}

fn create_render_target_texture(
    device: &wgpu::Device,
    spec: TextureSpec,
) -> (wgpu::Texture, wgpu::TextureView, u32) {
    let texture = device.tracked_texture(&wgpu::TextureDescriptor {
        label: Some("field_render:target"),
        size: wgpu::Extent3d {
            width: spec.width,
            height: spec.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: spec.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let unpadded_bpr = spec.width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    (texture, view, padded_bpr)
}

/// Reusable GPU 2D texture render target that composes with [`FieldData::render`],
/// [`crate::simulation::Simulation::render`], and stream-ordered GPU-to-CPU readback via
/// [`Self::read_to_cpu`].
pub struct RenderTarget {
    device: wgpu::Device,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    spec: TextureSpec,
    padded_bytes_per_row: u32,
}

impl RenderTarget {
    /// Allocates a new GPU 2D render target with the given [`TextureSpec`].
    pub fn new(ctx: &GpuContext, spec: TextureSpec) -> FdtdResult<Self> {
        if spec.width == 0 || spec.height == 0 {
            return Err(FdtdError::Render(format!(
                "RenderTarget dimensions must be > 0 (got {}x{})",
                spec.width, spec.height
            )));
        }
        let (texture, view, padded_bytes_per_row) =
            create_render_target_texture(&ctx.device, spec);
        Ok(Self {
            device: ctx.device.clone(),
            texture,
            view,
            spec,
            padded_bytes_per_row,
        })
    }

    /// Allocates a new `Rgba8Unorm` GPU 2D render target of size `(width, height)`.
    pub fn rgba8(ctx: &GpuContext, width: u32, height: u32) -> FdtdResult<Self> {
        Self::new(ctx, TextureSpec::rgba8(width, height))
    }

    pub fn spec(&self) -> TextureSpec {
        self.spec
    }

    pub fn width(&self) -> u32 {
        self.spec.width
    }

    pub fn height(&self) -> u32 {
        self.spec.height
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.spec.format
    }

    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Resizes this render target in place, reallocating its GPU texture only if dimensions changed.
    pub fn resize(&mut self, width: u32, height: u32) -> FdtdResult<()> {
        if width == 0 || height == 0 {
            return Err(FdtdError::Render(format!(
                "RenderTarget dimensions must be > 0 (got {width}x{height})"
            )));
        }
        if width == self.spec.width && height == self.spec.height {
            return Ok(());
        }
        let new_spec = TextureSpec {
            width,
            height,
            format: self.spec.format,
        };
        let (texture, view, padded_bytes_per_row) =
            create_render_target_texture(&self.device, new_spec);
        self.texture = texture;
        self.view = view;
        self.spec = new_spec;
        self.padded_bytes_per_row = padded_bytes_per_row;
        Ok(())
    }

    /// Enqueues a stream-ordered clear of this render target to `rgba` (`[r, g, b, a]` in `0..=1`).
    pub fn clear(&self, stream: &GpuStream, rgba: [f32; 4]) {
        stream.with_encoder(|encoder| {
            let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("render_target:clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: rgba[0] as f64,
                            g: rgba[1] as f64,
                            b: rgba[2] as f64,
                            a: rgba[3] as f64,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        });
    }

    /// Enqueues a stream-ordered, pooled GPU-to-CPU readback of this render target's contents
    /// onto `stream`, returning a standalone [`GpuReadback<RgbaImage>`] ticket.
    pub fn read_to_cpu(&self, stream: &GpuStream) -> FdtdResult<GpuReadback<RgbaImage>> {
        Ok(stream.read_texture_2d(
            &self.texture,
            self.spec.width,
            self.spec.height,
            self.padded_bytes_per_row,
            RgbaImageDecoder {
                width: self.spec.width,
                height: self.spec.height,
                padded_bytes_per_row: self.padded_bytes_per_row,
            },
        )?)
    }
}
