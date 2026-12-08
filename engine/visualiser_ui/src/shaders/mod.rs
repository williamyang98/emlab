pub mod compute_copy_to_texture_3d_edge;
pub mod compute_copy_to_texture_3d_volume;
pub mod shader_csg_raymarch;
pub mod shader_gizmo_lines;
pub mod shader_radiation_lobe;
pub mod shader_render_component;
pub mod shader_render_edge_current;
pub mod shader_scene_blit;
pub mod shader_slice_3d;
pub mod shader_volume_render;
pub mod shader_yee_dda;

/// Depth format shared by every view that composites raymarched images with rasterised
/// geometry (gizmos, lobes): written by the raymarchers' depth pipelines, tested by the rest.
pub const VIEW_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
