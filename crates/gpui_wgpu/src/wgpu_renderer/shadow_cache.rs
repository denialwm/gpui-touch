//! Cached 9-slice quadrant atlas for uniform-radius blurred outer drop shadows.
//!
//! Each unique `(clamped_size, corner_radius, blur_radius)` shadow quadrant is
//! rasterized once on CPU into a small `R8Unorm` tile (at 1x, 1/2x, or 1/4x
//! resolution depending on blur radius) and cached across frames. Drawing a
//! shadow then requires only a single bilinear texture sample with symmetric
//! 9-slice UV folding and alpha-tightened bounds.

use crate::shader_modules::{self, ShaderModules};
use bytemuck::{Pod, Zeroable};
use gpui::{Bounds, ScaledPixels, Scene, Shadow};
use gpui_util::collections::FxHashMap;
use std::f32::consts::PI;

const ATLAS_SIZE: u32 = 512;
const ATLAS_PADDING: u32 = 1;
const INITIAL_INSTANCE_CAPACITY: usize = 64;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Must match `CachedShadowInstance` in `shadow_cache.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CachedShadowInstance {
    draw_bounds: [f32; 4],
    color: [f32; 4],
    center_and_outer_half_uv: [f32; 4],
    uv_min_and_max: [f32; 4],
    cutout_center_and_inner: [f32; 4],
    step_and_cutout_radius: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<CachedShadowInstance>() == 96);

/// Cache key for a symmetric uniform-radius blurred rounded rectangle.
/// `key_w == 0` / `key_h == 0` means that axis is wide enough to be 9-sliced
/// (invariant to actual width / height).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ShadowCacheKey {
    key_w: u16,
    key_h: u16,
    key_r_half: u16,
    key_sigma_half: u16,
}

#[derive(Clone, Copy, Debug)]
struct CachedTile {
    atlas_x: u32,
    atlas_y: u32,
    width: u32,
    height: u32,
    step: f32,
    expand: f32,
}

/// Resolution of a shadow in `scene.shadows` for the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShadowSlot {
    /// Drawn via the cached shadow atlas using `start..(start + count)` strip instances.
    Cached { start: u32, count: u32 },
    /// Fully culled (invisible / empty clipped bounds); skip drawing.
    Culled,
    /// Falls back to the analytic shadow pipelines.
    Fallback,
}

struct ShelfAllocator {
    cursor_x: u32,
    cursor_y: u32,
    shelf_height: u32,
}

impl ShelfAllocator {
    fn new() -> Self {
        Self {
            cursor_x: 0,
            cursor_y: 0,
            shelf_height: 0,
        }
    }

    fn clear(&mut self) {
        self.cursor_x = 0;
        self.cursor_y = 0;
        self.shelf_height = 0;
    }

    fn allocate(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        let padded_w = width + ATLAS_PADDING;
        let padded_h = height + ATLAS_PADDING;
        if padded_w > ATLAS_SIZE || padded_h > ATLAS_SIZE {
            return None;
        }
        if self.cursor_x + padded_w > ATLAS_SIZE {
            self.cursor_x = 0;
            self.cursor_y += self.shelf_height;
            self.shelf_height = 0;
        }
        if self.cursor_y + padded_h > ATLAS_SIZE {
            return None;
        }
        let pos = (self.cursor_x, self.cursor_y);
        self.cursor_x += padded_w;
        self.shelf_height = self.shelf_height.max(padded_h);
        Some(pos)
    }
}

/// Matches `erf7` in `shaders.wgsl`.
#[inline]
fn erf7(input: f32) -> f32 {
    let x = input.clamp(-10.0, 10.0) * (2.0 / PI.sqrt());
    let xx = x * x;
    let y = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
    y / (1.0 + y * y).sqrt()
}

/// Exact CPU mirror of `prepare_blurred_rounded_rect` + `blurred_rounded_rect`
/// for a uniform corner radius.
struct PreparedShadow {
    half_x: f32,
    half_y: f32,
    s_inv: f32,
    min_edge: f32,
    r1: f32,
    exponent: f32,
    inv_exponent: f32,
    scale: f32,
}

impl PreparedShadow {
    fn new(size_x: f32, size_y: f32, radius: f32, sigma: f32) -> Self {
        let s = (sigma * std::f32::consts::SQRT_2).max(1e-6);
        let s_inv = 1.0 / s;
        let min_edge = size_x.min(size_y);
        let r_max = 0.5 * min_edge;
        let r0 = (radius * radius + 1.15 * 1.15 * s * s).sqrt().min(r_max);
        let r1 = (radius * radius + 4.0 * s * s).sqrt().min(r_max);
        let half_extent_x = 0.5 * s_inv * size_x;
        let half_extent_y = 0.5 * s_inv * size_y;
        let delta =
            1.25 * s * ((-half_extent_x * half_extent_x).exp() - (-half_extent_y * half_extent_y).exp());
        let adjusted_x = size_x + delta.min(0.0);
        let adjusted_y = size_y - delta.max(0.0);
        let peak = s_inv * 0.5 * (adjusted_x.max(adjusted_y) - 0.5 * radius);
        let exponent = 2.0 * r1 / r0;
        Self {
            half_x: 0.5 * adjusted_x,
            half_y: 0.5 * adjusted_y,
            s_inv,
            min_edge,
            r1,
            exponent,
            inv_exponent: 1.0 / exponent,
            scale: 0.5 * erf7(peak),
        }
    }

    #[inline]
    fn eval(&self, abs_x: f32, abs_y: f32) -> f32 {
        let p0x = abs_x - (self.half_x - self.r1);
        let p0y = abs_y - (self.half_y - self.r1);
        let p1x = p0x.max(0.0);
        let p1y = p0y.max(0.0);
        let d_pos = if p1x > 0.0 && p1y > 0.0 {
            (p1x.powf(self.exponent) + p1y.powf(self.exponent)).powf(self.inv_exponent)
        } else {
            p1x + p1y
        };
        let d_neg = p0x.max(p0y).min(0.0);
        let d = d_pos + d_neg - self.r1;
        self.scale * (erf7(self.s_inv * (self.min_edge + d)) - erf7(self.s_inv * d))
    }
}

/// Conservative outer dilation in pixels where `0.5 * color_alpha * erfc(d / (sqrt(2) * sigma))`
/// stays above `0.25 / 255` (~0.00098), capped at `3.0 * sigma`.
#[inline]
fn tight_shadow_expand(sigma: f32, color_alpha: f32) -> f32 {
    if color_alpha >= 0.5 {
        return 3.0 * sigma;
    }
    let threshold = (0.25 / 255.0) / (0.5 * color_alpha.max(1e-6));
    if threshold >= 1.0 {
        return sigma;
    }
    let mut lo = 0.0f32;
    let mut hi = 3.0f32;
    for _ in 0..8 {
        let mid = 0.5 * (lo + hi);
        let erfc_val = 1.0 - erf7(mid * std::f32::consts::FRAC_1_SQRT_2);
        if erfc_val > threshold {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (hi.max(1.0) * sigma).min(3.0 * sigma)
}

#[inline]
fn tile_step(sigma: f32) -> f32 {
    if sigma >= 18.0 {
        4.0
    } else if sigma >= 6.0 {
        2.0
    } else {
        1.0
    }
}

pub(super) struct ShadowCache {
    atlas: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    bind_group_layout: wgpu::BindGroupLayout,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    bind_group: wgpu::BindGroup,
    shaders: ShaderModules,
    pipeline_no_depth: Option<wgpu::RenderPipeline>,
    pipeline_with_depth: Option<wgpu::RenderPipeline>,
    pipeline_format: wgpu::TextureFormat,
    pipeline_alpha_mode: wgpu::CompositeAlphaMode,
    allocator: ShelfAllocator,
    tiles: FxHashMap<ShadowCacheKey, CachedTile>,
    reset_next_frame: bool,
    instances: Vec<CachedShadowInstance>,
    slots: Vec<ShadowSlot>,
    raster_scratch: Vec<u8>,
}

impl ShadowCache {
    pub(super) fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) -> Self {
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow_cache_atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_SIZE,
                height: ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let atlas_view = atlas.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_cache_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow_cache_bind_group_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let instance_buffer = Self::create_instance_buffer(device, INITIAL_INSTANCE_CAPACITY);
        let bind_group =
            Self::create_bind_group(device, &bind_group_layout, &instance_buffer, &atlas_view, &sampler);
        let shaders = ShaderModules::new(
            device,
            "shadow_cache_shaders",
            include_str!("../shadow_cache.wgsl"),
            shader_modules::SHADOW_CACHE,
        );

        Self {
            atlas,
            atlas_view,
            sampler,
            bind_group_layout,
            instance_buffer,
            instance_capacity: INITIAL_INSTANCE_CAPACITY,
            bind_group,
            shaders,
            pipeline_no_depth: None,
            pipeline_with_depth: None,
            pipeline_format: surface_format,
            pipeline_alpha_mode: alpha_mode,
            allocator: ShelfAllocator::new(),
            tiles: FxHashMap::default(),
            reset_next_frame: false,
            instances: Vec::new(),
            slots: Vec::new(),
            raster_scratch: Vec::new(),
        }
    }

    fn create_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_cache_instances"),
            size: (capacity * std::mem::size_of::<CachedShadowInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffer: &wgpu::Buffer,
        atlas_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow_cache_bind_group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }

    pub(super) fn rebuild_pipelines(
        &mut self,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) {
        if self.pipeline_format != surface_format || self.pipeline_alpha_mode != alpha_mode {
            self.pipeline_format = surface_format;
            self.pipeline_alpha_mode = alpha_mode;
            self.pipeline_no_depth = None;
            self.pipeline_with_depth = None;
        }
    }

    pub(super) fn ensure_pipeline(
        &mut self,
        device: &wgpu::Device,
        globals_layout: &wgpu::BindGroupLayout,
        with_depth: bool,
    ) {
        let slot = if with_depth {
            &mut self.pipeline_with_depth
        } else {
            &mut self.pipeline_no_depth
        };
        if slot.is_some() {
            return;
        }
        let blend_mode = if self.pipeline_alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied {
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
        } else {
            wgpu::BlendState::ALPHA_BLENDING
        };
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cached_shadows_layout"),
            bind_group_layouts: &[Some(globals_layout), Some(&self.bind_group_layout)],
            immediate_size: 0,
        });
        *slot = Some(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cached_shadows"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: self.shaders.get("vs_cached_shadow"),
                entry_point: Some("vs_cached_shadow"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: self.shaders.get("fs_cached_shadow"),
                entry_point: Some("fs_cached_shadow"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.pipeline_format,
                    blend: Some(blend_mode),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: with_depth.then_some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        }));
    }

    pub(super) fn pipeline(&self, with_depth: bool) -> &wgpu::RenderPipeline {
        let slot = if with_depth {
            &self.pipeline_with_depth
        } else {
            &self.pipeline_no_depth
        };
        slot.as_ref().expect("cached shadow pipeline ensured before use")
    }

    pub(super) fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub(super) fn slots(&self) -> &[ShadowSlot] {
        &self.slots
    }

    #[cfg(test)]
    pub(super) fn cached_tile_count(&self) -> usize {
        self.tiles.len()
    }

    #[cfg(test)]
    pub(super) fn instance_count(&self) -> usize {
        self.instances.len()
    }

    fn get_or_rasterize(
        &mut self,
        queue: &wgpu::Queue,
        shape_w: f32,
        shape_h: f32,
        radius: f32,
        sigma: f32,
    ) -> Option<CachedTile> {
        let r1_uncapped = (radius * radius + 8.0 * sigma * sigma).sqrt();
        // Beyond `patch_reach` from the shape edge, the blurred profile is flat
        // (both `p1 == 0` and `erf_poly(sd) == -1`, including any `delta` shift).
        let patch_reach = (r1_uncapped.max(3.25 * sigma) + 0.9 * sigma).ceil();
        let expand = (3.0 * sigma).ceil();

        let key_w = if shape_w >= 2.0 * patch_reach {
            0u16
        } else {
            let rounded = (shape_w * 2.0).round();
            if !(1.0..=u16::MAX as f32).contains(&rounded) {
                return None;
            }
            rounded as u16
        };
        let key_h = if shape_h >= 2.0 * patch_reach {
            0u16
        } else {
            let rounded = (shape_h * 2.0).round();
            if !(1.0..=u16::MAX as f32).contains(&rounded) {
                return None;
            }
            rounded as u16
        };
        let key_r_half = (radius * 2.0).round();
        let key_sigma_half = (sigma * 2.0).round();
        if !(0.0..=u16::MAX as f32).contains(&key_r_half)
            || !(1.0..=u16::MAX as f32).contains(&key_sigma_half)
        {
            return None;
        }
        let key = ShadowCacheKey {
            key_w,
            key_h,
            key_r_half: key_r_half as u16,
            key_sigma_half: key_sigma_half as u16,
        };
        if let Some(&tile) = self.tiles.get(&key) {
            return Some(tile);
        }

        let q_r = key.key_r_half as f32 * 0.5;
        let q_sigma = key.key_sigma_half as f32 * 0.5;
        let q_r1_uncapped = (q_r * q_r + 8.0 * q_sigma * q_sigma).sqrt();
        let q_patch_reach = (q_r1_uncapped.max(3.25 * q_sigma) + 0.9 * q_sigma).ceil();
        let q_expand = (3.0 * q_sigma).ceil();
        let step = tile_step(q_sigma);

        let eval_w = if key_w == 0 {
            2.0 * q_patch_reach
        } else {
            key_w as f32 * 0.5
        };
        let eval_h = if key_h == 0 {
            2.0 * q_patch_reach
        } else {
            key_h as f32 * 0.5
        };
        let half_outer_x = 0.5 * eval_w + q_expand;
        let half_outer_y = 0.5 * eval_h + q_expand;
        let tw = (half_outer_x / step).ceil() as u32 + 1;
        let th = (half_outer_y / step).ceil() as u32 + 1;

        let Some((atlas_x, atlas_y)) = self.allocator.allocate(tw, th) else {
            if tw + ATLAS_PADDING <= ATLAS_SIZE && th + ATLAS_PADDING <= ATLAS_SIZE {
                self.reset_next_frame = true;
            }
            return None;
        };

        let prepared = PreparedShadow::new(eval_w, eval_h, q_r, q_sigma);
        let len = (tw * th) as usize;
        self.raster_scratch.clear();
        self.raster_scratch.resize(len, 0);
        for iy in 0..th {
            let oy = iy as f32 * step;
            let abs_y = if key_h == 0 {
                (half_outer_y - oy).max(0.0)
            } else {
                (half_outer_y - oy).abs()
            };
            let row_start = (iy * tw) as usize;
            for ix in 0..tw {
                let ox = ix as f32 * step;
                let abs_x = if key_w == 0 {
                    (half_outer_x - ox).max(0.0)
                } else {
                    (half_outer_x - ox).abs()
                };
                let alpha = prepared.eval(abs_x, abs_y).clamp(0.0, 1.0);
                self.raster_scratch[row_start + ix as usize] = (alpha * 255.0 + 0.5) as u8;
            }
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: atlas_x,
                    y: atlas_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &self.raster_scratch,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(tw),
                rows_per_image: Some(th),
            },
            wgpu::Extent3d {
                width: tw,
                height: th,
                depth_or_array_layers: 1,
            },
        );

        let tile = CachedTile {
            atlas_x,
            atlas_y,
            width: tw,
            height: th,
            step,
            expand: q_expand,
        };
        let _ = expand;
        self.tiles.insert(key, tile);
        Some(tile)
    }

    /// Finds the casting element (`BackdropBlur` or `Quad`) painted immediately
    /// after `shadow` so the shadow can be clipped to its exterior (CSS
    /// `box-shadow` semantics) and its interior punched out into 4 strips.
    fn find_casting_element(
        shadow: &Shadow,
        scene: &Scene,
        blur_cursor: &mut usize,
        quad_cursor: &mut usize,
    ) -> Option<(Bounds<ScaledPixels>, f32)> {
        let max_order = shadow.order.saturating_add(4);
        let sw = shadow.shape_bounds.size.width.0;
        let sh = shadow.shape_bounds.size.height.0;
        let sr = shadow.shape_corner_radii;

        while *blur_cursor < scene.backdrop_blurs.len()
            && scene.backdrop_blurs[*blur_cursor].order < shadow.order
        {
            *blur_cursor += 1;
        }
        for blur in &scene.backdrop_blurs[*blur_cursor..] {
            if blur.order > max_order {
                break;
            }
            if blur.content_mask == shadow.content_mask
                && blur.corner_radii == sr
                && (blur.bounds.size.width.0 - sw).abs() <= 2.0
                && (blur.bounds.size.height.0 - sh).abs() <= 2.0
                && !blur.bounds.intersect(&shadow.shape_bounds).is_empty()
            {
                let r = sr
                    .top_left
                    .0
                    .min(0.5 * blur.bounds.size.width.0.min(blur.bounds.size.height.0));
                return Some((blur.bounds, r));
            }
        }

        while *quad_cursor < scene.quads.len() && scene.quads[*quad_cursor].order < shadow.order {
            *quad_cursor += 1;
        }
        for quad in &scene.quads[*quad_cursor..] {
            if quad.order > max_order {
                break;
            }
            // Note: GPUI splits rounded quads into unrounded center + rounded
            // edge strips with tighter per-strip content masks, so match on
            // `corner_radii`, `bounds` size, and spatial overlap rather than
            // exact `content_mask` equality.
            if quad.corner_radii == sr
                && (quad.bounds.size.width.0 - sw).abs() <= 2.0
                && (quad.bounds.size.height.0 - sh).abs() <= 2.0
                && !quad.bounds.intersect(&shadow.shape_bounds).is_empty()
            {
                let r = sr
                    .top_left
                    .0
                    .min(0.5 * quad.bounds.size.width.0.min(quad.bounds.size.height.0));
                return Some((quad.bounds, r));
            }
        }
        None
    }

    /// Computes the largest axis-aligned rectangle strictly inside a rounded
    /// rectangle (`sdf <= -1.0` everywhere inside) so 4 perimeter strips omit
    /// all interior pixels without clipping any antialiased corner pixels.
    fn inner_cutout_hole(bounds: Bounds<ScaledPixels>, radius: f32) -> Option<[f32; 4]> {
        let e_l = bounds.origin.x.0;
        let e_t = bounds.origin.y.0;
        let e_r = e_l + bounds.size.width.0;
        let e_b = e_t + bounds.size.height.0;
        let inset_r = radius.ceil().max(1.0);
        let inset_1 = 1.0f32;

        // Choice A: full horizontal width (minus 1 px) between top/bottom corner arcs.
        let a_w = (e_r - e_l) - 2.0 * inset_1;
        let a_h = (e_b - e_t) - 2.0 * inset_r;
        let area_a = if a_w > 0.0 && a_h > 0.0 { a_w * a_h } else { 0.0 };

        // Choice B: full vertical height (minus 1 px) between left/right corner arcs.
        let b_w = (e_r - e_l) - 2.0 * inset_r;
        let b_h = (e_b - e_t) - 2.0 * inset_1;
        let area_b = if b_w > 0.0 && b_h > 0.0 { b_w * b_h } else { 0.0 };

        if area_a <= 0.0 && area_b <= 0.0 {
            return None;
        }
        if area_b >= area_a {
            Some([e_l + inset_r, e_t + inset_1, e_r - inset_r, e_b - inset_1])
        } else {
            Some([e_l + inset_1, e_t + inset_r, e_r - inset_1, e_b - inset_r])
        }
    }

    /// Prepares cached shadow instances for all eligible shadows in `scene`.
    /// Must be called before encoding render passes for the frame.
    pub(super) fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
    ) {
        if self.reset_next_frame {
            self.allocator.clear();
            self.tiles.clear();
            self.reset_next_frame = false;
        }
        self.instances.clear();
        self.slots.clear();
        self.slots.reserve(scene.shadows.len());

        let inv_atlas = 1.0 / ATLAS_SIZE as f32;
        let mut blur_cursor = 0usize;
        let mut quad_cursor = 0usize;

        for shadow in &scene.shadows {
            let eligible = !shadow.inset.as_bool()
                && shadow.blur_radius.0 >= 1.0
                && shadow.shape_corner_radii.top_left == shadow.shape_corner_radii.top_right
                && shadow.shape_corner_radii.top_left == shadow.shape_corner_radii.bottom_right
                && shadow.shape_corner_radii.top_left == shadow.shape_corner_radii.bottom_left;
            if !eligible {
                self.slots.push(ShadowSlot::Fallback);
                continue;
            }

            let rgba = shadow.color.to_rgb();
            if rgba.a <= 0.0 {
                self.slots.push(ShadowSlot::Culled);
                continue;
            }

            let sigma = shadow.blur_radius.0;
            let tight = tight_shadow_expand(sigma, rgba.a);
            let tight_bounds = shadow.shape_bounds.dilate(ScaledPixels(tight));
            let clipped: Bounds<ScaledPixels> = tight_bounds
                .intersect(&shadow.bounds)
                .intersect(&shadow.content_mask.bounds);
            if clipped.is_empty() {
                self.slots.push(ShadowSlot::Culled);
                continue;
            }

            let shape_w = shadow.shape_bounds.size.width.0;
            let shape_h = shadow.shape_bounds.size.height.0;
            if shape_w <= 0.0 || shape_h <= 0.0 {
                self.slots.push(ShadowSlot::Culled);
                continue;
            }

            let Some(tile) = self.get_or_rasterize(
                queue,
                shape_w,
                shape_h,
                shadow.shape_corner_radii.top_left.0,
                sigma,
            ) else {
                self.slots.push(ShadowSlot::Fallback);
                continue;
            };

            let inv_step_uv = inv_atlas / tile.step;
            let center_x = shadow.shape_bounds.origin.x.0 + 0.5 * shape_w;
            let center_y = shadow.shape_bounds.origin.y.0 + 0.5 * shape_h;
            let outer_half_x = 0.5 * shape_w + tile.expand;
            let outer_half_y = 0.5 * shape_h + tile.expand;
            let uv_min_x = (tile.atlas_x as f32 + 0.5) * inv_atlas;
            let uv_min_y = (tile.atlas_y as f32 + 0.5) * inv_atlas;
            let uv_max_x = (tile.atlas_x as f32 + tile.width as f32 - 0.5) * inv_atlas;
            let uv_max_y = (tile.atlas_y as f32 + tile.height as f32 - 0.5) * inv_atlas;

            let casting = Self::find_casting_element(
                shadow,
                scene,
                &mut blur_cursor,
                &mut quad_cursor,
            );
            let (cutout_center_and_inner, cutout_radius, hole) = match casting {
                Some((elem, r)) => {
                    let half_w = 0.5 * elem.size.width.0;
                    let half_h = 0.5 * elem.size.height.0;
                    let cci = [
                        elem.origin.x.0 + half_w,
                        elem.origin.y.0 + half_h,
                        half_w - r,
                        half_h - r,
                    ];
                    (cci, r, Self::inner_cutout_hole(elem, r))
                }
                None => ([0.0; 4], -1.0, None),
            };

            let base = CachedShadowInstance {
                draw_bounds: [0.0; 4],
                color: [rgba.r, rgba.g, rgba.b, rgba.a],
                center_and_outer_half_uv: [
                    center_x,
                    center_y,
                    outer_half_x * inv_step_uv,
                    outer_half_y * inv_step_uv,
                ],
                uv_min_and_max: [uv_min_x, uv_min_y, uv_max_x, uv_max_y],
                cutout_center_and_inner,
                step_and_cutout_radius: [inv_step_uv, cutout_radius, 0.0, 0.0],
            };

            let start = self.instances.len() as u32;
            let l = clipped.origin.x.0;
            let t = clipped.origin.y.0;
            let r = l + clipped.size.width.0;
            let b = t + clipped.size.height.0;

            let mut push_strip = |x0: f32, y0: f32, x1: f32, y1: f32| {
                let w = x1 - x0;
                let h = y1 - y0;
                if w > 0.0 && h > 0.0 {
                    self.instances.push(CachedShadowInstance {
                        draw_bounds: [x0, y0, w, h],
                        ..base
                    });
                }
            };

            if let Some([h_l, h_t, h_r, h_b]) = hole
                && h_r > l
                && h_l < r
                && h_b > t
                && h_t < b
            {
                let cl_l = h_l.clamp(l, r);
                let cl_r = h_r.clamp(l, r);
                let cl_t = h_t.clamp(t, b);
                let cl_b = h_b.clamp(t, b);
                // Top, bottom, left, and right non-overlapping perimeter strips.
                push_strip(l, t, r, cl_t);
                push_strip(l, cl_b, r, b);
                push_strip(l, cl_t, cl_l, cl_b);
                push_strip(cl_r, cl_t, r, cl_b);
            } else {
                push_strip(l, t, r, b);
            }

            let count = self.instances.len() as u32 - start;
            if count == 0 {
                self.slots.push(ShadowSlot::Culled);
            } else {
                self.slots.push(ShadowSlot::Cached { start, count });
            }
        }

        if self.instances.is_empty() {
            return;
        }
        if self.instances.len() > self.instance_capacity {
            self.instance_capacity = self.instances.len().next_power_of_two();
            self.instance_buffer = Self::create_instance_buffer(device, self.instance_capacity);
            self.bind_group = Self::create_bind_group(
                device,
                &self.bind_group_layout,
                &self.instance_buffer,
                &self.atlas_view,
                &self.sampler,
            );
        }
        queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&self.instances));
    }
}
