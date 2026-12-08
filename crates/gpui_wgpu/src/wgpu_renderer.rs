mod backdrop_blur;
mod shadow_cache;

use crate::shader_modules::{self, ShaderModules};
use crate::{CompositorGpuHint, DeviceErrorState, WgpuAtlas, WgpuContext};
use anyhow::{Context as _, Result};
use backdrop_blur::BackdropBlurs;
use shadow_cache::{ShadowCache, ShadowSlot};
use bytemuck::{Pod, Zeroable};
use gpui::{
    AtlasTextureId, Bounds, DevicePixels, GpuSpecs, PaintedPath, PrimitiveBatch, ScaledPixels,
    Scene, Size, get_gamma_correction_ratios, quad_depth, quad_depth_scale,
};
use gpui_util::collections::FxHashMap;
use log::warn;
#[cfg(not(target_family = "wasm"))]
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use smallvec::SmallVec;
use std::cell::RefCell;
use std::num::NonZeroU64;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

const MAX_INSTANCE_BUFFER_SIZE: u64 = 256 * 1024 * 1024;

const INSTANCE_TEXTURE_TEXEL_SIZE: u64 = 16;

/// Shader variant for backends with storage buffer support.
const STORAGE_BUFFER_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
);

/// Shader variant for adapters without storage buffers (WebGL2 and some OpenGL ES drivers).
const WEBGL_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
);

/// Subpixel text rendering requires dual-source blending, so it gets its own variants.
const SUBPIXEL_STORAGE_BUFFER_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

const SUBPIXEL_WEBGL_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

fn least_common_multiple(left: u64, right: u64) -> u64 {
    let mut first = left;
    let mut second = right;
    while second != 0 {
        let remainder = first % second;
        first = second;
        second = remainder;
    }
    left / first * right
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalParams {
    viewport_size: [f32; 2],
    path_paint_base: u32,
    path_curve_base: u32,
    depth_scale: f32,
    quad_count: u32,
    premultiplied_alpha: u32,
    disable_opaque_prepass: u32,
}

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

struct DepthTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PodBounds {
    origin: [f32; 2],
    size: [f32; 2],
}

impl From<Bounds<ScaledPixels>> for PodBounds {
    fn from(bounds: Bounds<ScaledPixels>) -> Self {
        Self {
            origin: [bounds.origin.x.0, bounds.origin.y.0],
            size: [bounds.size.width.0, bounds.size.height.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SurfaceParams {
    bounds: PodBounds,
    content_mask: PodBounds,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
struct GammaParams {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    _pad: u32,
}

pub struct WgpuSurfaceConfig {
    pub size: Size<DevicePixels>,
    pub transparent: bool,
    /// Preferred presentation mode. When `Some`, the renderer will use this
    /// mode if supported by the surface, falling back to `Fifo`.
    /// When `None`, defaults to `Fifo` (VSync).
    ///
    /// Mobile platforms may prefer `Mailbox` (triple-buffering) to avoid
    /// blocking in `get_current_texture()` during lifecycle transitions.
    pub preferred_present_mode: Option<wgpu::PresentMode>,
}

struct WgpuPipelines {
    quads: wgpu::RenderPipeline,
    simple_quads: wgpu::RenderPipeline,
    solid_rounded_noborder_quads: wgpu::RenderPipeline,
    solid_rounded_quads: wgpu::RenderPipeline,
    opaque_quads: Option<wgpu::RenderPipeline>,
    shadows: wgpu::RenderPipeline,
    drop_shadows: wgpu::RenderPipeline,
    path_tiles: wgpu::RenderPipeline,
    underlines: wgpu::RenderPipeline,
    mono_sprites: wgpu::RenderPipeline,
    subpixel_sprites: Option<wgpu::RenderPipeline>,
    poly_sprites: wgpu::RenderPipeline,
    #[allow(dead_code)]
    surfaces: wgpu::RenderPipeline,
}

/// One frame allocation of instance data within the shared instance buffer/texture.
#[derive(Clone, Copy, Default)]
struct InstanceBinding {
    /// Index of the allocation's first instance within the bound instance
    /// storage buffer or texture.
    first_instance: u32,
}

#[derive(Clone, Copy, Default)]
struct PathTileBinding {
    tiles: InstanceBinding,
    paint_base: u32,
    curve_base: u32,
}

/// Where one array of instance data was written this frame (texture transport).
struct InstanceAllocation {
    first_instance: u32,
}

struct InstanceBindings {
    quads: InstanceBinding,
    shadows: InstanceBinding,
    path_tiles: PathTileBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    subpixel_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
}

struct WgpuBindGroupLayouts {
    globals: wgpu::BindGroupLayout,
    instances: wgpu::BindGroupLayout,
    path_tiles: wgpu::BindGroupLayout,
    texture: wgpu::BindGroupLayout,
    surfaces: wgpu::BindGroupLayout,
}

/// Shared GPU context reference, used to coordinate device recovery across multiple windows.
pub type GpuContext = Rc<RefCell<Option<WgpuContext>>>;

enum InstanceData {
    Storage {
        buffer: wgpu::Buffer,
        instances_bind_group: wgpu::BindGroup,
        path_tiles_bind_group: wgpu::BindGroup,
    },
    // Used when storage buffers are unavailable. A uint texture keeps the records available to
    // both shader stages while preserving integer and floating-point bit patterns exactly.
    Texture {
        texture: wgpu::Texture,
        #[allow(dead_code)]
        view: wgpu::TextureView,
        width: u32,
        height: u32,
        instances_bind_group: wgpu::BindGroup,
        path_tiles_bind_group: wgpu::BindGroup,
    },
}

impl InstanceData {
    fn instances_bind_group(&self) -> &wgpu::BindGroup {
        match self {
            Self::Storage {
                instances_bind_group,
                ..
            }
            | Self::Texture {
                instances_bind_group,
                ..
            } => instances_bind_group,
        }
    }

    fn path_tiles_bind_group(&self) -> &wgpu::BindGroup {
        match self {
            Self::Storage {
                path_tiles_bind_group,
                ..
            }
            | Self::Texture {
                path_tiles_bind_group,
                ..
            } => path_tiles_bind_group,
        }
    }
}

/// GPU resources that must be dropped together during device recovery.
struct WgpuResources {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipelines_with_depth: Option<WgpuPipelines>,
    pipelines_no_depth: Option<WgpuPipelines>,
    alpha_mode: wgpu::CompositeAlphaMode,
    bind_group_layouts: WgpuBindGroupLayouts,
    atlas_sampler: wgpu::Sampler,
    atlas_texture_bind_groups: FxHashMap<AtlasTextureId, CachedTextureBindGroup>,
    globals_buffer: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    overlay_globals_bind_group: wgpu::BindGroup,
    instance_data: InstanceData,
    /// Made with the first frame that has a backdrop blur.
    backdrop_blurs: Option<BackdropBlurs>,
    /// Made with the first frame that has a drop shadow (storage-buffer path).
    shadow_cache: Option<ShadowCache>,
}

struct CachedTextureBindGroup {
    texture_generation: u64,
    bind_group: wgpu::BindGroup,
}

struct WgpuRendererCore {
    resources: WgpuResources,
    atlas: Arc<WgpuAtlas>,
    gamma_offset: u64,
    overlay_globals_offset: u64,
    instance_data_capacity: u64,
    max_instance_data_size: u64,
    instance_data_alignment: u64,
    uses_texture_instance_data: bool,
    rendering_params: RenderingParameters,
    is_bgr: bool,
    dual_source_blending: bool,
    transient_attachments: bool,
    supports_compute_blur: bool,
    adapter_info: wgpu::AdapterInfo,
    depth_texture: Option<DepthTexture>,
    overlay_color: Option<DepthTexture>,
    target_format: wgpu::TextureFormat,
    max_texture_size: u32,
    /// Reused CPU staging buffer for coalescing all instance arrays into a
    /// single `queue.write_buffer` upload on the storage-buffer path.
    instance_staging: Vec<u8>,
    /// Last `GammaParams` uploaded to `globals_buffer` so unchanged frames skip the write.
    last_gamma_params: Option<GammaParams>,
}

/// GPU resources of a windowed renderer. A surface is only ever configured against the
/// device that owns `core`, so it cannot outlive it: there is no surface-only state.
enum RendererState {
    /// Frames can be drawn.
    Ready {
        surface: wgpu::Surface<'static>,
        core: WgpuRendererCore,
    },
    /// The native surface is gone (Android `TerminateWindow`, browser context loss) but
    /// the device, pipelines, and atlas remain so `replace_surface` can resume without
    /// re-uploading cached textures.
    Unconfigured { core: WgpuRendererCore },
    /// Released by `destroy`, or dropped for a device recovery that has not succeeded yet.
    Released,
}

pub struct WgpuRenderer {
    /// Shared GPU context for device recovery coordination (unused on WASM).
    #[allow(dead_code)]
    context: Option<GpuContext>,
    /// Compositor GPU hint for adapter selection (unused on WASM).
    #[allow(dead_code)]
    compositor_gpu: Option<CompositorGpuHint>,
    state: RendererState,
    surface_config: wgpu::SurfaceConfiguration,
    atlas: Arc<WgpuAtlas>,
    transparent_alpha_mode: wgpu::CompositeAlphaMode,
    opaque_alpha_mode: wgpu::CompositeAlphaMode,
    max_texture_size: u32,
    is_bgr: bool,
    failed_frame_count: u32,
    device_errors: Arc<DeviceErrorState>,
    observed_error_generation: u64,
    last_surface_error: Option<String>,
    needs_redraw: bool,
}

impl WgpuRenderer {
    fn core(&self) -> Option<&WgpuRendererCore> {
        match &self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    fn core_mut(&mut self) -> Option<&mut WgpuRendererCore> {
        match &mut self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    /// Creates a new WgpuRenderer from raw window handles.
    ///
    /// The `gpu_context` is a shared reference that coordinates GPU context across
    /// multiple windows. The first window to create a renderer will initialize the
    /// context; subsequent windows will share it.
    ///
    /// # Safety
    /// The caller must ensure that the window handle remains valid for the lifetime
    /// of the returned renderer.
    #[cfg(not(target_family = "wasm"))]
    pub fn new<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        // The caller guarantees that the window handle is valid for the lifetime
        // of this renderer. In practice, the RawWindow struct is created from the
        // native window handles and the surface is dropped before the window.
        //
        // The surface must be created with the same instance that is used for
        // adapter selection, otherwise wgpu will panic: an existing context
        // lends its instance, a new one is created together with the surface.
        let mut ctx_ref = gpu_context.borrow_mut();
        let surface_configured = ctx_ref.is_none();
        let (context, surface) = match ctx_ref.as_mut() {
            Some(context) => {
                let surface = create_surface(&context.instance, window_handle.as_raw())
                    .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?;
                context.check_compatible_with_surface(&surface)?;
                (context, surface)
            }
            None => {
                let (context, surface) = create_context(
                    window,
                    window_handle.as_raw(),
                    &config,
                    compositor_gpu,
                    false,
                )?;
                (ctx_ref.insert(context), surface)
            }
        };

        let atlas = Arc::new(WgpuAtlas::from_context(context));

        Self::new_internal(
            Some(Rc::clone(&gpu_context)),
            context,
            surface,
            config,
            surface_configured,
            compositor_gpu,
            atlas,
        )
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_canvas(
        context: &WgpuContext,
        canvas: &web_sys::HtmlCanvasElement,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let surface = context
            .instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?;
        Self::new_from_surface(context, surface, config)
    }

    #[cfg(target_family = "wasm")]
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn new_from_surface(
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let atlas = Arc::new(WgpuAtlas::from_context(context));
        Self::new_internal(None, context, surface, config, false, None, atlas)
    }

    /// Returns the surface configuration for `config`, along with the transparent and
    /// opaque alpha modes that the surface supports.
    pub(crate) fn surface_configuration(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        config: &WgpuSurfaceConfig,
    ) -> anyhow::Result<(
        wgpu::SurfaceConfiguration,
        wgpu::CompositeAlphaMode,
        wgpu::CompositeAlphaMode,
    )> {
        let surface_caps = surface.get_capabilities(adapter);
        let preferred_formats = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        let surface_format = preferred_formats
            .iter()
            .find(|f| surface_caps.formats.contains(f))
            .copied()
            .or_else(|| {
                surface_caps
                    .formats
                    .iter()
                    .find(|format| !format.has_srgb_suffix())
                    .copied()
            })
            .or_else(|| surface_caps.formats.first().copied())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Surface reports no supported texture formats for adapter {:?}",
                    adapter.get_info().name
                )
            })?;

        let pick_alpha_mode =
            |preferences: &[wgpu::CompositeAlphaMode]| -> anyhow::Result<wgpu::CompositeAlphaMode> {
                preferences
                    .iter()
                    .find(|p| surface_caps.alpha_modes.contains(p))
                    .copied()
                    .or_else(|| surface_caps.alpha_modes.first().copied())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Surface reports no supported alpha modes for adapter {:?}",
                            adapter.get_info().name
                        )
                    })
            };

        let transparent_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::PreMultiplied,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let opaque_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::Opaque,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let alpha_mode = if config.transparent {
            transparent_alpha_mode
        } else {
            opaque_alpha_mode
        };

        let max_texture_size = device.limits().max_texture_dimension_2d;

        let requested_width = config.size.width.0 as u32;
        let requested_height = config.size.height.0 as u32;
        let clamped_width = requested_width.min(max_texture_size);
        let clamped_height = requested_height.min(max_texture_size);

        if clamped_width != requested_width || clamped_height != requested_height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                requested_width, requested_height, max_texture_size, clamped_width, clamped_height
            );
        }

        let surface_config = wgpu::SurfaceConfiguration {
            // Backdrop blurs sample the frame drawn so far; transfer usages let
            // small post-blur overlays (such as top bars) composite in a tiny
            // scratch target instead of reloading and storing the full frame.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | (surface_caps.usages
                    & (wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST)),
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: clamped_width.max(1),
            height: clamped_height.max(1),
            present_mode: config
                .preferred_present_mode
                .filter(|mode| surface_caps.present_modes.contains(mode))
                .unwrap_or(wgpu::PresentMode::Fifo),
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };

        Ok((surface_config, transparent_alpha_mode, opaque_alpha_mode))
    }

    fn new_internal(
        gpu_context: Option<GpuContext>,
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
        surface_configured: bool,
        compositor_gpu: Option<CompositorGpuHint>,
        atlas: Arc<WgpuAtlas>,
    ) -> anyhow::Result<Self> {
        let (surface_config, transparent_alpha_mode, opaque_alpha_mode) =
            Self::surface_configuration(&surface, &context.adapter, &context.device, &config)?;
        // Adapter selection configures the surface with this same configuration when it
        // creates the context, so only configure it here when that did not happen.
        if !surface_configured {
            surface.configure(&context.device, &surface_config);
        }

        let surface_format = surface_config.format;
        let alpha_mode = surface_config.alpha_mode;
        let max_texture_size = context.device.limits().max_texture_dimension_2d;
        let core = WgpuRendererCore::new(context, atlas.clone(), surface_format, alpha_mode);

        Ok(Self {
            context: gpu_context,
            compositor_gpu,
            state: RendererState::Ready { surface, core },
            surface_config,
            atlas,
            transparent_alpha_mode,
            opaque_alpha_mode,
            max_texture_size,
            is_bgr: false,
            failed_frame_count: 0,
            device_errors: Arc::clone(context.errors()),
            observed_error_generation: 0,
            last_surface_error: None,
            needs_redraw: false,
        })
    }
}

impl WgpuRendererCore {
    fn create_bind_group_layouts(
        device: &wgpu::Device,
        uses_texture_instance_data: bool,
    ) -> WgpuBindGroupLayouts {
        let globals =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("globals_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GlobalParams>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GammaParams>() as u64
                            ),
                        },
                        count: None,
                    },
                ],
            });

        let instance_data_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: if uses_texture_instance_data {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            } else {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            },
            count: None,
        };

        let instances = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instances_layout"),
            entries: &[instance_data_entry],
        });

        // Path tiles read their curves and paints too. The texture transport
        // reads all three from the one instance texture.
        let path_tiles = if uses_texture_instance_data {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[instance_data_entry],
            })
        } else {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[
                    instance_data_entry,
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        ..instance_data_entry
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        ..instance_data_entry
                    },
                ],
            })
        };

        let texture = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let surfaces = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surfaces_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<SurfaceParams>() as u64
                        ),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        WgpuBindGroupLayouts {
            globals,
            instances,
            path_tiles,
            texture,
            surfaces,
        }
    }

    fn create_instance_storage(
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        capacity: u64,
    ) -> InstanceData {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instance_buffer"),
            size: capacity,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instances_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("instances_bind_group"),
            layout: &layouts.instances,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        let path_tiles_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("path_tiles_bind_group"),
            layout: &layouts.path_tiles,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffer.as_entire_binding(),
                },
            ],
        });
        InstanceData::Storage {
            buffer,
            instances_bind_group,
            path_tiles_bind_group,
        }
    }

    fn create_instance_texture(
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        requested_capacity: u64,
        max_texture_dimension: u32,
    ) -> (InstanceData, u64) {
        let texel_count = requested_capacity.div_ceil(INSTANCE_TEXTURE_TEXEL_SIZE);
        let width = texel_count.min(u64::from(max_texture_dimension)).max(1) as u32;
        let height = texel_count
            .div_ceil(u64::from(width))
            .min(u64::from(max_texture_dimension))
            .max(1) as u32;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("instance_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let instances_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("instances_texture_bind_group"),
            layout: &layouts.instances,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        let path_tiles_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("path_tiles_texture_bind_group"),
            layout: &layouts.path_tiles,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        let capacity = u64::from(width) * u64::from(height) * INSTANCE_TEXTURE_TEXEL_SIZE;
        (
            InstanceData::Texture {
                texture,
                view,
                width,
                height,
                instances_bind_group,
                path_tiles_bind_group,
            },
            capacity,
        )
    }

    fn create_pipelines(
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        dual_source_blending: bool,
        uses_texture_instance_data: bool,
        with_depth: bool,
    ) -> WgpuPipelines {
        // Diagnostic guard: verify the device actually has
        // DUAL_SOURCE_BLENDING. We have a crash report (ZED-5G1) where a
        // feature mismatch caused a wgpu-hal abort, but we haven't
        // identified the code path that produces the mismatch. This
        // guard prevents the crash and logs more evidence.
        // Remove this check once:
        // a) We find and fix the root cause, or
        // b) There are no reports of this warning appearing for some time.
        let device_has_feature = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        if dual_source_blending && !device_has_feature {
            log::error!(
                "BUG: dual_source_blending flag is true but device does not \
                 have DUAL_SOURCE_BLENDING enabled (device features: {:?}). \
                 Falling back to mono text rendering. Please report this at \
                 https://github.com/zed-industries/zed/issues",
                device.features(),
            );
        }
        let dual_source_blending = dual_source_blending && device_has_feature;

        // SPIR-V is written only for the storage variants: the texture
        // transport is for GL, which takes WGSL.
        let (shader_source, subpixel_shader_source, spirv, subpixel_spirv) =
            if uses_texture_instance_data {
                (WEBGL_SHADERS, SUBPIXEL_WEBGL_SHADERS, &[][..], &[][..])
            } else {
                (
                    STORAGE_BUFFER_SHADERS,
                    SUBPIXEL_STORAGE_BUFFER_SHADERS,
                    shader_modules::STORAGE,
                    shader_modules::SUBPIXEL_STORAGE,
                )
            };
        let shader_module = ShaderModules::new(device, "gpui_shaders", shader_source, spirv);

        let subpixel_shader_module = dual_source_blending.then(|| {
            ShaderModules::new(
                device,
                "gpui_subpixel_shaders",
                subpixel_shader_source,
                subpixel_spirv,
            )
        });

        let premultiplied_alpha = alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied;
        let blend_mode = if premultiplied_alpha {
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
        } else {
            wgpu::BlendState::ALPHA_BLENDING
        };

        let color_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(blend_mode),
            write_mask: wgpu::ColorWrites::ALL,
        };

        let create_pipeline = |name: &str,
                               vs_entry: &str,
                               fs_entry: &str,
                               globals_layout: &wgpu::BindGroupLayout,
                               data_layout: &wgpu::BindGroupLayout,
                               texture_layout: Option<&wgpu::BindGroupLayout>,
                               topology: wgpu::PrimitiveTopology,
                               color_targets: &[Option<wgpu::ColorTargetState>],
                               depth_write_enabled: bool,
                               modules: &ShaderModules| {
            let mut bind_group_layouts = vec![Some(globals_layout), Some(data_layout)];
            bind_group_layouts.extend(texture_layout.map(Some));
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{name}_layout")),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            });

            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: modules.get(vs_entry),
                    entry_point: Some(vs_entry),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: modules.get(fs_entry),
                    entry_point: Some(fs_entry),
                    targets: color_targets,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: with_depth.then_some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write_enabled),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let quads = create_pipeline(
            "quads",
            "vs_quad",
            "fs_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let simple_quads = create_pipeline(
            "simple_quads",
            "vs_simple_quad",
            "fs_opaque_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let solid_rounded_noborder_quads = create_pipeline(
            "solid_rounded_noborder_quads",
            "vs_solid_rounded_noborder_quad",
            "fs_solid_rounded_noborder_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let solid_rounded_quads = create_pipeline(
            "solid_rounded_quads",
            "vs_solid_rounded_quad",
            "fs_solid_rounded_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let opaque_quads = with_depth.then(|| {
            create_pipeline(
                "opaque_quads",
                "vs_opaque_quad",
                "fs_opaque_quad",
                &layouts.globals,
                &layouts.instances,
                None,
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                true,
                &shader_module,
            )
        });

        let shadows = create_pipeline(
            "shadows",
            "vs_shadow",
            "fs_shadow",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let drop_shadows = create_pipeline(
            "drop_shadows",
            "vs_drop_shadow",
            "fs_drop_shadow",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let path_tiles = create_pipeline(
            "path_tiles",
            "vs_path_tile",
            "fs_path_tile",
            &layouts.globals,
            &layouts.path_tiles,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let underlines = create_pipeline(
            "underlines",
            "vs_underline",
            "fs_underline",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let mono_sprites = create_pipeline(
            "mono_sprites",
            "vs_mono_sprite",
            "fs_mono_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let subpixel_sprites = if let Some(subpixel_module) = &subpixel_shader_module {
            let subpixel_blend = wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Src1,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc1,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            };

            Some(create_pipeline(
                "subpixel_sprites",
                "vs_mono_sprite",
                "fs_subpixel_sprite",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(subpixel_blend),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
                false,
                subpixel_module,
            ))
        } else {
            None
        };

        let poly_sprites = create_pipeline(
            "poly_sprites",
            "vs_poly_sprite",
            "fs_poly_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let surfaces = create_pipeline(
            "surfaces",
            "vs_surface",
            "fs_surface",
            &layouts.globals,
            &layouts.surfaces,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target)],
            false,
            &shader_module,
        );

        WgpuPipelines {
            quads,
            simple_quads,
            solid_rounded_noborder_quads,
            solid_rounded_quads,
            opaque_quads,
            shadows,
            drop_shadows,
            path_tiles,
            underlines,
            mono_sprites,
            subpixel_sprites,
            poly_sprites,
            surfaces,
        }
    }
}

impl WgpuRenderer {
    /// Records the new drawable size and reconfigures the surface when one is present.
    /// The size is kept even without GPU resources so that recovery restores it.
    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;

        if width == self.surface_config.width && height == self.surface_config.height {
            return;
        }

        let clamped_width = width.min(self.max_texture_size);
        let clamped_height = height.min(self.max_texture_size);
        if clamped_width != width || clamped_height != height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                width, height, self.max_texture_size, clamped_width, clamped_height
            );
        }
        self.surface_config.width = clamped_width.max(1);
        self.surface_config.height = clamped_height.max(1);

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.is_bgr = is_bgr;
        if let Some(core) = self.core_mut() {
            core.is_bgr = is_bgr;
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        let new_alpha_mode = if transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        if new_alpha_mode == self.surface_config.alpha_mode {
            return;
        }
        self.surface_config.alpha_mode = new_alpha_mode;
        let format = self.surface_config.format;

        let Some(core) = self.core_mut() else {
            return;
        };
        core.rebuild_pipelines(format, new_alpha_mode);

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    #[allow(dead_code)]
    pub fn viewport_size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.surface_config.width as i32),
            height: DevicePixels(self.surface_config.height as i32),
        }
    }

    pub fn sprite_atlas(&self) -> &Arc<WgpuAtlas> {
        &self.atlas
    }

    pub fn supports_dual_source_blending(&self) -> bool {
        self.core().is_some_and(|core| core.dual_source_blending)
    }

    /// Returns `None` once GPU resources have been released by `destroy` or a pending
    /// device recovery.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        let adapter_info = &self.core()?.adapter_info;
        Some(GpuSpecs {
            is_software_emulated: adapter_info.device_type == wgpu::DeviceType::Cpu,
            device_name: adapter_info.name.clone(),
            driver_name: adapter_info.driver.clone(),
            driver_info: adapter_info.driver_info.clone(),
        })
    }

    pub fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    pub fn draw(&mut self, scene: &Scene) -> bool {
        #[cfg(target_family = "wasm")]
        if self.device_lost() {
            if matches!(self.state, RendererState::Ready { .. }) {
                log::error!(
                    "Browser graphics context was lost; rendering has stopped. Reload the page to recover."
                );
                self.unconfigure_surface();
            }
            return false;
        }

        // Bail out early if the surface has been unconfigured (e.g. during
        // Android background/rotation transitions).  Attempting to acquire
        // a texture from an unconfigured surface can block indefinitely on
        // some drivers (Adreno).
        let RendererState::Ready { surface, core } = &mut self.state else {
            return false;
        };

        if let Some(error) = self.last_surface_error.take().or_else(|| {
            self.device_errors
                .observe_error(&mut self.observed_error_generation)
        }) {
            self.failed_frame_count += 1;
            log::error!(
                "GPU error during frame (failure {} of 10): {error}",
                self.failed_frame_count
            );

            // TBD. Does retrying more actually help?
            if self.failed_frame_count > 10 {
                panic!("Too many consecutive GPU errors. Last error: {error}");
            } else if self.failed_frame_count > 5 {
                self.atlas.clear();
                self.needs_redraw = true;
                self.failed_frame_count = 0;
                return false;
            }
        } else {
            self.failed_frame_count = 0;
        }

        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // Textures must be destroyed before the surface can be reconfigured.
                drop(frame);
                surface.configure(&core.resources.device, &self.surface_config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                surface.configure(&core.resources.device, &self.surface_config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return false;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                self.last_surface_error = Some("Surface texture validation error".to_string());
                return false;
            }
        };

        // The acquired texture is the authority on frame dimensions; the surface
        // configuration is only a request.
        let size = Size {
            width: DevicePixels(frame.texture.width() as i32),
            height: DevicePixels(frame.texture.height() as i32),
        };
        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let readable = self
            .surface_config
            .usage
            .contains(wgpu::TextureUsages::TEXTURE_BINDING)
            .then_some(&frame.texture);
        if let Err(error) =
            core.render_frame(scene, &frame_view, readable, size, wgpu::Color::TRANSPARENT, None)
        {
            log::error!("{error:#}");
            return false;
        }

        core.resources.queue.present(frame);
        #[cfg(not(target_family = "wasm"))]
        if core.atlas.take_dropped_textures() {
            core.atlas.schedule_reclaim_poll();
        }
        true
    }
}

impl WgpuRendererCore {
    fn new(
        context: &WgpuContext,
        atlas: Arc<WgpuAtlas>,
        target_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) -> Self {
        let device = Arc::clone(&context.device);
        let queue = Arc::clone(&context.queue);
        let rendering_params = RenderingParameters::new();
        let uses_texture_instance_data = context.uses_texture_instance_data();
        log::info!(
            "GPUI instance data: {}",
            if uses_texture_instance_data {
                "texture-backed"
            } else {
                "storage-buffer-backed"
            }
        );
        let dual_source_blending =
            context.supports_dual_source_blending() && !uses_texture_instance_data;
        let bind_group_layouts =
            Self::create_bind_group_layouts(&device, uses_texture_instance_data);
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform_alignment = device.limits().min_uniform_buffer_offset_alignment as u64;
        let globals_size = std::mem::size_of::<GlobalParams>() as u64;
        let gamma_size = std::mem::size_of::<GammaParams>() as u64;
        let gamma_offset = globals_size.next_multiple_of(uniform_alignment);
        let overlay_globals_offset = (gamma_offset + gamma_size).next_multiple_of(uniform_alignment);
        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals_buffer"),
            size: overlay_globals_offset + globals_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (
            instance_data,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
        ) = if uses_texture_instance_data {
            let max_texture_dimension = device.limits().max_texture_dimension_2d;
            let max_instance_data_size = (u64::from(max_texture_dimension).pow(2)
                * INSTANCE_TEXTURE_TEXEL_SIZE)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = (2 * 1024 * 1024).min(max_instance_data_size);
            let (instance_data, capacity) = Self::create_instance_texture(
                &device,
                &bind_group_layouts,
                initial_capacity,
                max_texture_dimension,
            );
            (
                instance_data,
                capacity,
                max_instance_data_size,
                INSTANCE_TEXTURE_TEXEL_SIZE,
            )
        } else {
            let max_buffer_size = device
                .limits()
                .max_buffer_size
                .min(device.limits().max_storage_buffer_binding_size)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = (2 * 1024 * 1024).min(max_buffer_size);
            let instance_data =
                Self::create_instance_storage(&device, &bind_group_layouts, initial_capacity);
            (
                instance_data,
                initial_capacity,
                max_buffer_size,
                device.limits().min_storage_buffer_offset_alignment as u64,
            )
        };
        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals_bind_group"),
            layout: &bind_group_layouts.globals,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: 0,
                        size: NonZeroU64::new(globals_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: gamma_offset,
                        size: NonZeroU64::new(gamma_size),
                    }),
                },
            ],
        });
        let overlay_globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("overlay_globals_bind_group"),
            layout: &bind_group_layouts.globals,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: overlay_globals_offset,
                        size: NonZeroU64::new(globals_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: gamma_offset,
                        size: NonZeroU64::new(gamma_size),
                    }),
                },
            ],
        });
        let max_texture_size = device.limits().max_texture_dimension_2d;
        let supports_compute_blur = {
            let limits = device.limits();
            let format_features = context
                .adapter
                .get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
            // `cs_gaussian_hv` uses 9,216 bytes of workgroup shared memory;
            // `Limits::downlevel_defaults()` caps `max_compute_workgroup_storage_size` at 16,352.
            limits.max_compute_workgroup_storage_size >= 9216
                && limits.max_compute_invocations_per_workgroup >= 128
                && limits.max_compute_workgroup_size_x >= 16
                && limits.max_compute_workgroup_size_y >= 8
                && limits.max_storage_buffers_per_shader_stage >= 1
                && limits.max_storage_textures_per_shader_stage >= 1
                && format_features.allowed_usages.contains(
                    wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT,
                )
        };

        Self {
            resources: WgpuResources {
                device,
                queue,
                pipelines_with_depth: None,
                pipelines_no_depth: None,
                alpha_mode,
                bind_group_layouts,
                atlas_sampler,
                atlas_texture_bind_groups: FxHashMap::default(),
                globals_buffer,
                globals_bind_group,
                overlay_globals_bind_group,
                instance_data,
                backdrop_blurs: None,
                shadow_cache: None,
            },
            atlas,
            gamma_offset,
            overlay_globals_offset,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
            uses_texture_instance_data,
            rendering_params,
            is_bgr: false,
            dual_source_blending,
            transient_attachments: context.supports_transient_attachments(),
            supports_compute_blur,
            adapter_info: context.adapter.get_info(),
            depth_texture: None,
            overlay_color: None,
            target_format,
            max_texture_size,
            instance_staging: Vec::new(),
            last_gamma_params: None,
        }
    }

    fn resources(&self) -> &WgpuResources {
        &self.resources
    }

    fn ensure_pipelines(&mut self, with_depth: bool) {
        let slot = if with_depth {
            &mut self.resources.pipelines_with_depth
        } else {
            &mut self.resources.pipelines_no_depth
        };
        if slot.is_none() {
            *slot = Some(Self::create_pipelines(
                &self.resources.device,
                &self.resources.bind_group_layouts,
                self.target_format,
                self.resources.alpha_mode,
                self.dual_source_blending,
                self.uses_texture_instance_data,
                with_depth,
            ));
        }
    }

    fn pipelines(&self, with_depth: bool) -> &WgpuPipelines {
        let slot = if with_depth {
            &self.resources.pipelines_with_depth
        } else {
            &self.resources.pipelines_no_depth
        };
        slot.as_ref().expect("pipelines ensured before use")
    }

    fn rebuild_pipelines(
        &mut self,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) {
        if self.target_format != surface_format {
            self.target_format = surface_format;
            self.resources.backdrop_blurs = None;
            self.overlay_color = None;
        }
        self.resources.alpha_mode = alpha_mode;
        self.resources.pipelines_with_depth = None;
        self.resources.pipelines_no_depth = None;
        if let Some(shadow_cache) = self.resources.shadow_cache.as_mut() {
            shadow_cache.rebuild_pipelines(surface_format, alpha_mode);
        }
    }

    fn resources_mut(&mut self) -> &mut WgpuResources {
        &mut self.resources
    }

    /// `readable` is the target itself when it can be sampled, for backdrop
    /// blurs; without it they are left out.
    fn render_frame(
        &mut self,
        scene: &Scene,
        target_view: &wgpu::TextureView,
        readable: Option<&wgpu::Texture>,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.max_texture_size
                && size.height.0 as u32 <= self.max_texture_size,
            "render target size {size:?} exceeds maximum texture dimension {}",
            self.max_texture_size
        );

        self.atlas.before_frame();

        let gamma_params = GammaParams {
            gamma_ratios: self.rendering_params.gamma_ratios,
            grayscale_enhanced_contrast: self.rendering_params.grayscale_enhanced_contrast,
            subpixel_enhanced_contrast: self.rendering_params.subpixel_enhanced_contrast,
            is_bgr: self.is_bgr as u32,
            _pad: 0,
        };
        if self.last_gamma_params != Some(gamma_params) {
            self.resources.queue.write_buffer(
                &self.resources.globals_buffer,
                self.gamma_offset,
                bytemuck::bytes_of(&gamma_params),
            );
            self.last_gamma_params = Some(gamma_params);
        }

        self.record_frame(scene, target_view, readable, size, clear_color, queries)
            .inspect_err(|_| {
                // Queue writes are staged before encoding; flush them even if the frame fails.
                self.resources.queue.submit(std::iter::empty());
            })
    }

    fn record_frame(
        &mut self,
        scene: &Scene,
        frame_view: &wgpu::TextureView,
        readable: Option<&wgpu::Texture>,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        mut queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        let mut instance_offset = 0;
        let instance_bindings = self
            .write_instances(scene, &mut instance_offset)
            .with_context(|| {
                format!(
                    "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} monochrome sprites, {} subpixel sprites, {} polychrome sprites",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                )
            })?;
        // Half-float targets are unavailable on the GL instance transport.
        // Clipped-out or zero-opacity backdrop blurs need neither a pass break
        // nor disabling the opaque depth prepass.
        let has_visible_blur = scene.backdrop_blurs.iter().any(|blur| {
            blur.opacity > 0.0 && !blur.bounds.intersect(&blur.content_mask.bounds).is_empty()
        });
        let readable =
            readable.filter(|_| has_visible_blur && !self.uses_texture_instance_data);
        let batches: SmallVec<[PrimitiveBatch; 32]> = scene.batches().collect();

        // If the first primitive in the scene is a full-viewport, solid,
        // unrounded, unbordered quad painted over a transparent clear, fold it
        // into the render pass clear color to avoid blending a full-screen quad
        // across every pixel.
        let (effective_clear_color, folded_bg_quad) = if clear_color == wgpu::Color::TRANSPARENT
            && let Some(PrimitiveBatch::Quads(range)) = batches.first()
            && range.start == 0
            && !range.is_empty()
            && let Some(quad) = scene.quads.first()
            && let Some(solid) = quad.background.as_solid()
            && quad.corner_radii.top_left.0 == 0.0
            && quad.corner_radii.top_right.0 == 0.0
            && quad.corner_radii.bottom_right.0 == 0.0
            && quad.corner_radii.bottom_left.0 == 0.0
            && quad.border_widths.top.0 == 0.0
            && quad.border_widths.right.0 == 0.0
            && quad.border_widths.bottom.0 == 0.0
            && quad.border_widths.left.0 == 0.0
        {
            let clipped = quad.bounds.intersect(&quad.content_mask.bounds);
            let covers_viewport = clipped.origin.x.0 <= 0.0
                && clipped.origin.y.0 <= 0.0
                && clipped.right().0 >= size.width.0 as f32
                && clipped.bottom().0 >= size.height.0 as f32;
            if covers_viewport {
                let rgba = solid.to_rgb();
                let a = rgba.a.clamp(0.0, 1.0);
                (
                    wgpu::Color {
                        r: (rgba.r * a) as f64,
                        g: (rgba.g * a) as f64,
                        b: (rgba.b * a) as f64,
                        a: a as f64,
                    },
                    true,
                )
            } else {
                (clear_color, false)
            }
        } else {
            (clear_color, false)
        };

        // A blur must sample the scene in paint order and cannot see
        // later opaque quads before their turn. When there are no opaque
        // unrounded quads to prepass, skip the depth attachment entirely.
        let opaque_quad_slice = if folded_bg_quad {
            &scene.quads[1..]
        } else {
            &scene.quads[..]
        };
        let has_opaque_quad = readable.is_none()
            && opaque_quad_slice.iter().any(|q| {
                q.background.as_solid().is_some_and(|c| c.a >= 1.0)
                    && q.corner_radii.top_left.0 == 0.0
                    && q.corner_radii.top_right.0 == 0.0
                    && q.corner_radii.bottom_right.0 == 0.0
                    && q.corner_radii.bottom_left.0 == 0.0
                    && q.border_widths.top.0 == 0.0
                    && q.border_widths.right.0 == 0.0
                    && q.border_widths.bottom.0 == 0.0
                    && q.border_widths.left.0 == 0.0
            });

        let depth_scale = quad_depth_scale(scene.quads.len());
        let premultiplied_alpha =
            self.resources().alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied;
        let globals = GlobalParams {
            viewport_size: [size.width.0 as f32, size.height.0 as f32],
            path_paint_base: instance_bindings.path_tiles.paint_base,
            path_curve_base: instance_bindings.path_tiles.curve_base,
            depth_scale,
            quad_count: scene.quads.len() as u32,
            premultiplied_alpha: premultiplied_alpha as u32,
            disable_opaque_prepass: (!has_opaque_quad) as u32,
        };
        self.resources().queue.write_buffer(
            &self.resources().globals_buffer,
            0,
            bytemuck::bytes_of(&globals),
        );
        self.prepare_texture_bind_groups(&batches);
        self.ensure_pipelines(has_opaque_quad);
        if has_opaque_quad {
            self.ensure_depth_texture(size);
        }
        let scoped_overlay = readable.and_then(|frame| {
            if !frame.usage().contains(wgpu::TextureUsages::COPY_DST) {
                return None;
            }
            let (bi, rw, rh) = Self::scoped_overlay_region(scene, &batches, size)?;
            let (ow, oh) = self.ensure_overlay_textures(rw, rh, size);
            let overlay_globals = GlobalParams {
                viewport_size: [ow as f32, oh as f32],
                ..globals
            };
            self.resources().queue.write_buffer(
                &self.resources().globals_buffer,
                self.overlay_globals_offset,
                bytemuck::bytes_of(&overlay_globals),
            );
            Some((bi, ow, oh))
        });
        if readable.is_some() {
            let resources = &mut self.resources;
            let format = self.target_format;
            let use_compute = self.supports_compute_blur;
            resources
                .backdrop_blurs
                .get_or_insert_with(|| BackdropBlurs::new(&resources.device, format, use_compute))
                .begin_frame(&resources.device, scene.backdrop_blurs.len());
        }
        let use_shadow_cache = !self.uses_texture_instance_data && !scene.shadows.is_empty();
        if use_shadow_cache {
            let resources = &mut self.resources;
            let format = self.target_format;
            let alpha_mode = resources.alpha_mode;
            let cache = resources
                .shadow_cache
                .get_or_insert_with(|| ShadowCache::new(&resources.device, format, alpha_mode));
            cache.ensure_pipeline(
                &resources.device,
                &resources.bind_group_layouts.globals,
                has_opaque_quad,
            );
            cache.prepare_frame(&resources.device, &resources.queue, scene);
        }

        let depth_view = has_opaque_quad.then(|| {
            &self
                .depth_texture
                .as_ref()
                .expect("depth texture prepared when has_opaque_quad")
                .view
        });
        let overlay_target = scoped_overlay.map(|(bi, rw, rh)| {
            let color = self
                .overlay_color
                .as_ref()
                .expect("overlay color texture prepared");
            (bi, rw, rh, &color.texture, &color.view)
        });
        // Quads are written first, so their instance indices are their
        // indices in `scene.quads` on both transports, which the quad depths
        // rely on.
        debug_assert_eq!(instance_bindings.quads.first_instance, 0);

        let globals_bind_group = self.resources().globals_bind_group.clone();
        let overlay_globals_bind_group = self.resources().overlay_globals_bind_group.clone();
        let instances_bind_group = self.resources().instance_data.instances_bind_group().clone();
        let path_tiles_bind_group = self
            .resources()
            .instance_data
            .path_tiles_bind_group()
            .clone();
        let mut encoder =
            self.resources()
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("main_encoder"),
                });
        let mut overlay_copy_back: Option<(&wgpu::Texture, u32, u32)> = None;

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pass"),
                timestamp_writes: queries
                    .as_deref_mut()
                    .and_then(|queries| queries.timestamp_writes()),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(effective_clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: depth_view.map(|view| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }
                }),
                ..Default::default()
            });
            if let Some(queries) = queries.as_deref_mut() {
                queries.pass_began(&mut pass);
            }
            pass.set_bind_group(0, &globals_bind_group, &[]);
            pass.set_bind_group(1, &instances_bind_group, &[]);

            if has_opaque_quad {
                // `vs_opaque_quad` reverses instance order (`quad_count - 1 - instance_id`),
                // so dropping the last instance skips quad 0 when folded into clear.
                let opaque_count = scene.quads.len() - usize::from(folded_bg_quad);
                let opaque_pipeline = self
                    .pipelines(true)
                    .opaque_quads
                    .as_ref()
                    .expect("opaque_quads pipeline exists with depth");
                self.draw_instances(
                    &instance_bindings.quads,
                    opaque_pipeline,
                    instance_range(0..opaque_count),
                    &mut pass,
                );
            }

            let mut viewport_width = size.width.0 as f32;
            let mut viewport_height = size.height.0 as f32;
            let mut depth_range: Option<(f32, f32)> = None;
            let mut quad_cursor: u32 = 0;
            let mut path_tile_cursor = 0;
            for (batch_index, batch) in batches.into_iter().enumerate() {
                // Quad shaders assign each quad its own depth.
                // In every other batch type, the depth is fixed to the position of the quad cursor.
                // Without an opaque prepass, there is no depth attachment so the default viewport
                // suffices without per-batch `set_viewport` calls.
                if has_opaque_quad {
                    let wanted_depth = if matches!(&batch, PrimitiveBatch::Quads(_)) {
                        (0.0, 1.0)
                    } else {
                        let depth = quad_depth(quad_cursor, depth_scale);
                        (depth, depth)
                    };
                    if depth_range != Some(wanted_depth) {
                        pass.set_viewport(
                            0.0,
                            0.0,
                            viewport_width,
                            viewport_height,
                            wanted_depth.0,
                            wanted_depth.1,
                        );
                        depth_range = Some(wanted_depth);
                    }
                }

                match batch {
                    PrimitiveBatch::Quads(mut range) => {
                        quad_cursor += range.len() as u32;
                        if folded_bg_quad && batch_index == 0 {
                            range.start += 1;
                        }
                        if range.is_empty() {
                            continue;
                        }
                        let pipelines = self.pipelines(has_opaque_quad);
                        let quad_tier = |q: &gpui::Quad| -> u8 {
                            if q.background.as_solid().is_some() {
                                let unrounded = q.corner_radii.top_left.0 == 0.0
                                    && q.corner_radii.top_right.0 == 0.0
                                    && q.corner_radii.bottom_right.0 == 0.0
                                    && q.corner_radii.bottom_left.0 == 0.0;
                                let unbordered = q.border_widths.top.0 == 0.0
                                    && q.border_widths.right.0 == 0.0
                                    && q.border_widths.bottom.0 == 0.0
                                    && q.border_widths.left.0 == 0.0;
                                if unrounded && unbordered {
                                    0
                                } else if unbordered {
                                    1
                                } else if q.border_style == gpui::BorderStyle::Solid {
                                    2
                                } else {
                                    3
                                }
                            } else {
                                3
                            }
                        };
                        let mut run_start = range.start;
                        while run_start < range.end {
                            let tier = quad_tier(&scene.quads[run_start]);
                            let mut run_end = run_start + 1;
                            while run_end < range.end
                                && quad_tier(&scene.quads[run_end]) == tier
                            {
                                run_end += 1;
                            }
                            let pipeline = match tier {
                                0 => &pipelines.simple_quads,
                                1 => &pipelines.solid_rounded_noborder_quads,
                                2 => &pipelines.solid_rounded_quads,
                                _ => &pipelines.quads,
                            };
                            self.draw_instances(
                                &instance_bindings.quads,
                                pipeline,
                                instance_range(run_start..run_end),
                                &mut pass,
                            );
                            run_start = run_end;
                        }
                    }
                    PrimitiveBatch::Shadows(range) => {
                        let pipelines = self.pipelines(has_opaque_quad);
                        let is_drop = |s: &gpui::Shadow| {
                            !s.inset.as_bool()
                                && s.blur_radius.0 > 0.0
                                && s.shape_corner_radii.top_left == s.shape_corner_radii.top_right
                                && s.shape_corner_radii.top_left == s.shape_corner_radii.bottom_right
                                && s.shape_corner_radii.top_left == s.shape_corner_radii.bottom_left
                        };
                        let shadow_cache = use_shadow_cache
                            .then(|| self.resources.shadow_cache.as_ref())
                            .flatten();
                        let mut bound_cache = false;
                        let mut run_start = range.start;
                        while run_start < range.end {
                            if let Some(cache) = shadow_cache {
                                match cache.slots()[run_start] {
                                    ShadowSlot::Culled => {
                                        run_start += 1;
                                        continue;
                                    }
                                    ShadowSlot::Cached {
                                        start: first_start,
                                        count: first_count,
                                    } => {
                                        let mut total_instances = first_count;
                                        let mut run_end = run_start + 1;
                                        while run_end < range.end {
                                            if let ShadowSlot::Cached { count, .. } =
                                                cache.slots()[run_end]
                                            {
                                                total_instances += count;
                                                run_end += 1;
                                            } else {
                                                break;
                                            }
                                        }
                                        if !bound_cache {
                                            pass.set_bind_group(1, cache.bind_group(), &[]);
                                            bound_cache = true;
                                        }
                                        pass.set_pipeline(cache.pipeline(has_opaque_quad));
                                        pass.draw(
                                            0..4,
                                            first_start..(first_start + total_instances),
                                        );
                                        run_start = run_end;
                                        continue;
                                    }
                                    ShadowSlot::Fallback => {}
                                }
                            }
                            if bound_cache {
                                pass.set_bind_group(1, &instances_bind_group, &[]);
                                bound_cache = false;
                            }
                            let drop = is_drop(&scene.shadows[run_start]);
                            let mut run_end = run_start + 1;
                            while run_end < range.end
                                && shadow_cache.is_none_or(|c| {
                                    matches!(c.slots()[run_end], ShadowSlot::Fallback)
                                })
                                && is_drop(&scene.shadows[run_end]) == drop
                            {
                                run_end += 1;
                            }
                            let pipeline = if drop {
                                &pipelines.drop_shadows
                            } else {
                                &pipelines.shadows
                            };
                            self.draw_instances(
                                &instance_bindings.shadows,
                                pipeline,
                                instance_range(run_start..run_end),
                                &mut pass,
                            );
                            run_start = run_end;
                        }
                        if bound_cache {
                            pass.set_bind_group(1, &instances_bind_group, &[]);
                        }
                    }
                    PrimitiveBatch::Paths(range) => {
                        let tiles_start = path_tile_cursor;
                        path_tile_cursor += scene.paths[range]
                            .iter()
                            .map(PaintedPath::tile_count)
                            .sum::<usize>();
                        pass.set_bind_group(1, &path_tiles_bind_group, &[]);
                        self.draw_instances(
                            &instance_bindings.path_tiles.tiles,
                            &self.pipelines(has_opaque_quad).path_tiles,
                            instance_range(tiles_start..path_tile_cursor),
                            &mut pass,
                        );
                        pass.set_bind_group(1, &instances_bind_group, &[]);
                    }
                    PrimitiveBatch::Underlines(range) => self.draw_instances(
                        &instance_bindings.underlines,
                        &self.pipelines(has_opaque_quad).underlines,
                        instance_range(range),
                        &mut pass,
                    ),
                    PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                        self.draw_sprites(
                            &instance_bindings.monochrome_sprites,
                            texture_id,
                            &self.pipelines(has_opaque_quad).mono_sprites,
                            instance_range(range),
                            &mut pass,
                        )?;
                    }
                    PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                        let pipelines = self.pipelines(has_opaque_quad);
                        self.draw_sprites(
                            &instance_bindings.subpixel_sprites,
                            texture_id,
                            pipelines
                                .subpixel_sprites
                                .as_ref()
                                .unwrap_or(&pipelines.mono_sprites),
                            instance_range(range),
                            &mut pass,
                        )?;
                    }
                    PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                        self.draw_sprites(
                            &instance_bindings.polychrome_sprites,
                            texture_id,
                            &self.pipelines(has_opaque_quad).poly_sprites,
                            instance_range(range),
                            &mut pass,
                        )?;
                    }
                    // Surfaces are macOS-only for video playback and are not
                    // implemented by the WGPU renderer.
                    PrimitiveBatch::Surfaces(_surfaces) => {}
                    PrimitiveBatch::BackdropBlurs(range) => {
                        let Some(frame) = readable else {
                            continue;
                        };
                        if let Some((target_bi, rw, rh, o_tex, o_view)) = overlay_target
                            && batch_index == target_bi
                        {
                            let group = &scene.backdrop_blurs[range];
                            drop(pass);
                            let resources = &mut self.resources;
                            let backdrop_blurs = resources
                                .backdrop_blurs
                                .as_mut()
                                .context("backdrop blurs were not prepared")?;
                            let (blurred, frame_copy) = backdrop_blurs.blur(
                                &resources.device,
                                &mut encoder,
                                frame,
                                frame_view,
                                group,
                                [rw as f32, rh as f32],
                                Some([rw as f32, rh as f32]),
                            );
                            let frame_copy =
                                frame_copy.expect("copy_viewport was Some");
                            pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("overlay_pass"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: o_view,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        // `copy_frame` overwrites every pixel of `o_tex`
                                        // before any blur composite or overlay draw reads it.
                                        // SAFETY: all pixels in `(0..rw, 0..rh)` are overwritten.
                                        load: wgpu::LoadOp::DontCare(unsafe {
                                            wgpu::LoadOpDontCare::enabled()
                                        }),
                                        store: wgpu::StoreOp::Store,
                                    },
                                    depth_slice: None,
                                })],
                                depth_stencil_attachment: None,
                                ..Default::default()
                            });
                            backdrop_blurs.copy_frame(&frame_copy, &mut pass);
                            backdrop_blurs.composite(&blurred, &mut pass);
                            pass.set_bind_group(0, &overlay_globals_bind_group, &[]);
                            pass.set_bind_group(1, &instances_bind_group, &[]);
                            viewport_width = rw as f32;
                            viewport_height = rh as f32;
                            depth_range = None;
                            overlay_copy_back = Some((o_tex, rw, rh));
                            continue;
                        }
                        // Blurs of one order do not overlap, so they share a
                        // break in the main pass; a later order may read an
                        // earlier one's result.
                        let mut blurs = &scene.backdrop_blurs[range];
                        while let Some(first) = blurs.first() {
                            let same_order = blurs
                                .iter()
                                .take_while(|blur| blur.order == first.order)
                                .count();
                            let (group, rest) = blurs.split_at(same_order);
                            blurs = rest;
                            let any_visible = group.iter().any(|blur| {
                                blur.opacity > 0.0
                                    && !blur.bounds.intersect(&blur.content_mask.bounds).is_empty()
                            });
                            if !any_visible {
                                continue;
                            }

                            drop(pass);
                            let resources = &mut self.resources;
                            let backdrop_blurs = resources
                                .backdrop_blurs
                                .as_mut()
                                .context("backdrop blurs were not prepared")?;
                            let (blurred, _) = backdrop_blurs.blur(
                                &resources.device,
                                &mut encoder,
                                frame,
                                frame_view,
                                group,
                                [frame.width() as f32, frame.height() as f32],
                                None,
                            );
                            pass = continue_main_pass(&mut encoder, frame_view, None);
                            backdrop_blurs.composite(&blurred, &mut pass);
                            pass.set_bind_group(0, &globals_bind_group, &[]);
                            pass.set_bind_group(1, &instances_bind_group, &[]);
                            depth_range = None;
                        }
                    }
                    // Native views are only composited by the Metal renderer.
                    PrimitiveBatch::NativeViews(_) => {}
                }
            }
            if let Some(queries) = queries {
                queries.pass_ending(&mut pass);
            }
        }

        if let (Some(frame), Some((o_tex, rw, rh))) = (readable, overlay_copy_back) {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: o_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: frame,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: rw,
                    height: rh,
                    depth_or_array_layers: 1,
                },
            );
        }

        if readable.is_some()
            && let Some(backdrop_blurs) = self.resources.backdrop_blurs.as_mut()
        {
            backdrop_blurs.finish_frame(&self.resources.queue);
        }

        self.resources()
            .queue
            .submit(std::iter::once(encoder.finish()));
        Ok(())
    }

    fn ensure_depth_texture(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        if self.transient_attachments {
            usage |= wgpu::TextureUsages::TRANSIENT_ATTACHMENT;
        }
        if let Some(depth_texture) = &self.depth_texture
            && depth_texture.texture.width() == width
            && depth_texture.texture.height() == height
            && depth_texture.texture.usage() == usage
        {
            return;
        }
        let texture = self
            .resources()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("depth_texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.depth_texture = Some(DepthTexture { texture, view });
    }

    /// When a frame has a single same-order backdrop blur batch and everything
    /// painted from that batch onward fits in a top-left sub-rectangle of the
    /// frame (at most one third of its area), rendering the resumed pass into a
    /// smaller overlay texture avoids a full-target load/store across every GPU
    /// tile. Origin stays at `(0, 0)` so attachment-local `@builtin(position)`
    /// matches window pixel coordinates identically.
    fn scoped_overlay_region(
        scene: &Scene,
        batches: &[PrimitiveBatch],
        size: Size<DevicePixels>,
    ) -> Option<(usize, u32, u32)> {
        let mut blur_batch: Option<(usize, Range<usize>)> = None;
        for (index, batch) in batches.iter().enumerate() {
            if let PrimitiveBatch::BackdropBlurs(range) = batch {
                if blur_batch.is_some() {
                    return None;
                }
                blur_batch = Some((index, range.clone()));
            }
        }
        let (blur_index, blur_range) = blur_batch?;
        let blurs = &scene.backdrop_blurs[blur_range];
        let first_order = blurs.first()?.order;
        if blurs.iter().any(|blur| blur.order != first_order) {
            return None;
        }

        let mut max_x: f32 = 0.0;
        let mut max_y: f32 = 0.0;
        let mut include = |bounds: Bounds<ScaledPixels>| {
            if bounds.is_empty() {
                return;
            }
            let right = bounds.right().0;
            let bottom = bounds.bottom().0;
            if right > 0.0 && bottom > 0.0 {
                max_x = max_x.max(right + 1.0);
                max_y = max_y.max(bottom + 1.0);
            }
        };

        for blur in blurs {
            if blur.opacity > 0.0 {
                include(blur.bounds.intersect(&blur.content_mask.bounds));
            }
        }

        for batch in &batches[blur_index + 1..] {
            match batch {
                PrimitiveBatch::Quads(range) => {
                    for quad in &scene.quads[range.clone()] {
                        include(quad.bounds.intersect(&quad.content_mask.bounds));
                    }
                }
                PrimitiveBatch::Shadows(range) => {
                    for shadow in &scene.shadows[range.clone()] {
                        include(shadow.bounds.intersect(&shadow.content_mask.bounds));
                    }
                }
                PrimitiveBatch::Paths(range) => {
                    for path in &scene.paths[range.clone()] {
                        include(path.clipped_bounds());
                    }
                }
                PrimitiveBatch::Underlines(range) => {
                    for underline in &scene.underlines[range.clone()] {
                        include(underline.bounds.intersect(&underline.content_mask.bounds));
                    }
                }
                PrimitiveBatch::MonochromeSprites { range, .. } => {
                    for sprite in &scene.monochrome_sprites[range.clone()] {
                        if sprite.transformation != gpui::TransformationMatrix::unit() {
                            return None;
                        }
                        include(sprite.bounds.intersect(&sprite.content_mask.bounds));
                    }
                }
                PrimitiveBatch::SubpixelSprites { range, .. } => {
                    for sprite in &scene.subpixel_sprites[range.clone()] {
                        if sprite.transformation != gpui::TransformationMatrix::unit() {
                            return None;
                        }
                        include(sprite.bounds.intersect(&sprite.content_mask.bounds));
                    }
                }
                PrimitiveBatch::PolychromeSprites { range, .. } => {
                    for sprite in &scene.polychrome_sprites[range.clone()] {
                        include(sprite.bounds.intersect(&sprite.content_mask.bounds));
                    }
                }
                PrimitiveBatch::Surfaces(range) if !range.is_empty() => return None,
                PrimitiveBatch::NativeViews(range) if !range.is_empty() => return None,
                PrimitiveBatch::Surfaces(_) | PrimitiveBatch::NativeViews(_) => {}
                PrimitiveBatch::BackdropBlurs(_) => return None,
            }
        }

        if max_x <= 0.0 || max_y <= 0.0 {
            return None;
        }
        let frame_w = size.width.0 as u32;
        let frame_h = size.height.0 as u32;
        let rw = (max_x.ceil() as u32).next_multiple_of(64).min(frame_w);
        let rh = (max_y.ceil() as u32).next_multiple_of(64).min(frame_h);
        if rw == 0 || rh == 0 {
            return None;
        }
        if (rw as u64) * (rh as u64) * 3 > (frame_w as u64) * (frame_h as u64) {
            return None;
        }
        Some((blur_index, rw, rh))
    }

    fn ensure_overlay_textures(
        &mut self,
        min_width: u32,
        min_height: u32,
        frame_size: Size<DevicePixels>,
    ) -> (u32, u32) {
        let frame_w = frame_size.width.0 as u32;
        let frame_h = frame_size.height.0 as u32;
        let frame_area = (frame_w as u64) * (frame_h as u64);
        if let Some(color) = &self.overlay_color {
            let cw = color.texture.width();
            let ch = color.texture.height();
            if cw >= min_width
                && ch >= min_height
                && cw <= frame_w
                && ch <= frame_h
                && (cw as u64) * (ch as u64) * 3 <= frame_area
                && color.texture.format() == self.target_format
            {
                return (cw, ch);
            }
        }
        let color_texture = self
            .resources()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("overlay_color_texture"),
                size: wgpu::Extent3d {
                    width: min_width,
                    height: min_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.overlay_color = Some(DepthTexture {
            texture: color_texture,
            view: color_view,
        });
        (min_width, min_height)
    }

    fn stage_instance_slice<T>(staging: &mut Vec<u8>, instances: &[T]) -> Result<InstanceBinding> {
        if instances.is_empty() {
            return Ok(InstanceBinding { first_instance: 0 });
        }
        let stride = std::mem::size_of::<T>().max(1);
        let offset = staging.len().next_multiple_of(stride);
        staging.resize(offset, 0);
        let first_instance =
            u32::try_from(offset / stride).context("instance index exceeds u32 range")?;
        let data = unsafe { Self::instance_bytes(instances) };
        staging.extend_from_slice(data);
        Ok(InstanceBinding { first_instance })
    }

    fn write_instances(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<InstanceBindings> {
        if !self.uses_texture_instance_data {
            let mut staging = std::mem::take(&mut self.instance_staging);
            staging.clear();
            let result = (|| -> Result<InstanceBindings> {
                let quads = Self::stage_instance_slice(&mut staging, &scene.quads)?;
                let shadows = Self::stage_instance_slice(&mut staging, &scene.shadows)?;
                let underlines = Self::stage_instance_slice(&mut staging, &scene.underlines)?;
                let monochrome_sprites =
                    Self::stage_instance_slice(&mut staging, &scene.monochrome_sprites)?;
                let subpixel_sprites =
                    Self::stage_instance_slice(&mut staging, &scene.subpixel_sprites)?;
                let polychrome_sprites =
                    Self::stage_instance_slice(&mut staging, &scene.polychrome_sprites)?;
                let path_tiles = if scene.paths.is_empty() {
                    PathTileBinding::default()
                } else {
                    let mut paint_data = Vec::with_capacity(scene.paths.len());
                    let mut curve_data = Vec::new();
                    let mut tile_data = Vec::new();
                    for path in &scene.paths {
                        path.append_to(&mut paint_data, &mut curve_data, &mut tile_data);
                    }
                    let paints = Self::stage_instance_slice(&mut staging, &paint_data)?;
                    let curves = Self::stage_instance_slice(&mut staging, &curve_data)?;
                    let tiles = Self::stage_instance_slice(&mut staging, &tile_data)?;
                    PathTileBinding {
                        tiles,
                        paint_base: paints.first_instance,
                        curve_base: curves.first_instance,
                    }
                };
                if !staging.is_empty() {
                    let padded = staging.len().next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize);
                    staging.resize(padded, 0);
                    if staging.len() as u64 > self.instance_data_capacity {
                        self.grow_instance_data(staging.len() as u64)?;
                    }
                    if let InstanceData::Storage { buffer, .. } = &self.resources().instance_data {
                        self.resources().queue.write_buffer(buffer, 0, &staging);
                    }
                }
                *instance_offset = staging.len() as u64;
                Ok(InstanceBindings {
                    quads,
                    shadows,
                    path_tiles,
                    underlines,
                    monochrome_sprites,
                    subpixel_sprites,
                    polychrome_sprites,
                })
            })();
            self.instance_staging = staging;
            return result;
        }

        Ok(InstanceBindings {
            quads: self.write_instance_binding(instance_offset, &scene.quads)?,
            shadows: self.write_instance_binding(instance_offset, &scene.shadows)?,
            path_tiles: self.write_path_tiles(scene, instance_offset)?,
            underlines: self.write_instance_binding(instance_offset, &scene.underlines)?,
            monochrome_sprites: self
                .write_instance_binding(instance_offset, &scene.monochrome_sprites)?,
            subpixel_sprites: self
                .write_instance_binding(instance_offset, &scene.subpixel_sprites)?,
            polychrome_sprites: self
                .write_instance_binding(instance_offset, &scene.polychrome_sprites)?,
        })
    }

    fn create_texture_bind_group(
        &self,
        label: &str,
        texture_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let resources = self.resources();
        resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.texture,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&resources.atlas_sampler),
                    },
                ],
            })
    }

    fn prepare_texture_bind_groups(&mut self, batches: &[PrimitiveBatch]) {
        let mut texture_ids = SmallVec::<[AtlasTextureId; 8]>::new();
        for batch in batches {
            let texture_id = match *batch {
                PrimitiveBatch::MonochromeSprites { texture_id, .. }
                | PrimitiveBatch::SubpixelSprites { texture_id, .. }
                | PrimitiveBatch::PolychromeSprites { texture_id, .. } => texture_id,
                _ => continue,
            };
            if !texture_ids.contains(&texture_id) {
                texture_ids.push(texture_id);
            }
        }

        self.resources_mut()
            .atlas_texture_bind_groups
            .retain(|texture_id, _| texture_ids.contains(texture_id));

        for texture_id in texture_ids {
            let Some(texture_info) = self.atlas.get_texture_info(texture_id) else {
                self.resources_mut()
                    .atlas_texture_bind_groups
                    .remove(&texture_id);
                continue;
            };
            let is_current = self
                .resources()
                .atlas_texture_bind_groups
                .get(&texture_id)
                .is_some_and(|cached| cached.texture_generation == texture_info.generation);
            if is_current {
                continue;
            }

            let bind_group =
                self.create_texture_bind_group("atlas_texture_bind_group", &texture_info.view);
            self.resources_mut().atlas_texture_bind_groups.insert(
                texture_id,
                CachedTextureBindGroup {
                    texture_generation: texture_info.generation,
                    bind_group,
                },
            );
        }
    }

    fn draw_instances(
        &self,
        instances: &InstanceBinding,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.draw(
            0..4,
            instances.first_instance + range.start..instances.first_instance + range.end,
        );
    }

    fn draw_sprites(
        &self,
        sprite_instances: &InstanceBinding,
        texture_id: AtlasTextureId,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let resources = self.resources();
        // The atlas has released this texture; the batch belongs to a stale
        // paint that will be replaced once its view re-renders.
        let Some(texture) = resources.atlas_texture_bind_groups.get(&texture_id) else {
            return Ok(());
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(2, &texture.bind_group, &[]);
        pass.draw(
            0..4,
            sprite_instances.first_instance + range.start
                ..sprite_instances.first_instance + range.end,
        );
        Ok(())
    }

    unsafe fn instance_bytes<T>(instances: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                instances.as_ptr() as *const u8,
                std::mem::size_of_val(instances),
            )
        }
    }

    /// The alignment of an allocation of `byte_len` bytes of `stride`-sized
    /// records, and the bytes it takes up from that aligned offset.
    fn instance_allocation_layout(&self, stride: u64, byte_len: u64) -> (u64, u64) {
        // wgpu rejects zero-sized bindings, so empty primitive arrays still
        // reserve the 16-byte minimum.
        let size = byte_len.max(16);
        if self.uses_texture_instance_data {
            // The texture transport has no binding offset: the shader indexes
            // the instance texture absolutely, so each allocation must start on
            // a whole instance (a stride multiple) and a whole texel, and must
            // end on a texel boundary so the zero padding of its final partial
            // texel cannot overlap the next allocation.
            (
                least_common_multiple(self.instance_data_alignment, stride),
                size.next_multiple_of(INSTANCE_TEXTURE_TEXEL_SIZE),
            )
        } else {
            (self.instance_data_alignment.max(1), size)
        }
    }

    /// The most space `instances` can take up, including alignment padding.
    fn instance_allocation_bound<T>(&self, instances: &[T]) -> u64 {
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) =
            self.instance_allocation_layout(stride, std::mem::size_of_val(instances) as u64);
        alignment + allocation_size
    }

    /// Grows the instance data up front if `size` more bytes won't fit, so the
    /// allocations that follow land in the same buffer or texture.
    fn reserve_instance_data(&mut self, instance_offset: &mut u64, size: u64) -> Result<()> {
        if *instance_offset + size > self.instance_data_capacity {
            self.grow_instance_data(size)?;
            *instance_offset = 0;
        }
        Ok(())
    }

    fn write_instance_data<T>(
        &mut self,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceAllocation> {
        let data = unsafe { Self::instance_bytes(instances) };
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) =
            self.instance_allocation_layout(stride, data.len() as u64);
        let mut offset = (*instance_offset).next_multiple_of(alignment);
        if offset + allocation_size > self.instance_data_capacity {
            self.grow_instance_data(allocation_size)?;
            offset = 0;
        }
        *instance_offset = offset + allocation_size;

        let first_instance = if self.uses_texture_instance_data {
            u32::try_from(offset / stride).context("instance index exceeds u32 range")?
        } else {
            0
        };

        let resources = self.resources();
        if !data.is_empty() {
            match &resources.instance_data {
                InstanceData::Storage { buffer, .. } => {
                    resources.queue.write_buffer(buffer, offset, data)
                }
                InstanceData::Texture { .. } => {
                    Self::write_instance_texture(resources, offset, data)
                }
            }
        }
        Ok(InstanceAllocation { first_instance })
    }

    fn write_instance_binding<T>(
        &mut self,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceBinding> {
        let allocation = self.write_instance_data(instance_offset, instances)?;
        Ok(InstanceBinding {
            first_instance: allocation.first_instance,
        })
    }

    fn write_path_tiles(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<PathTileBinding> {
        if scene.paths.is_empty() {
            return Ok(PathTileBinding::default());
        }
        let mut paint_data = Vec::with_capacity(scene.paths.len());
        let mut curve_data = Vec::new();
        let mut tile_data = Vec::new();
        for path in &scene.paths {
            path.append_to(&mut paint_data, &mut curve_data, &mut tile_data);
        }

        // All three arrays are bound together, so they must not be split by a
        // grow partway through.
        let reserved = self.instance_allocation_bound(&paint_data)
            + self.instance_allocation_bound(&curve_data)
            + self.instance_allocation_bound(&tile_data);
        self.reserve_instance_data(instance_offset, reserved)?;

        let paints = self.write_instance_data(instance_offset, &paint_data)?;
        let curves = self.write_instance_data(instance_offset, &curve_data)?;
        let tiles = self.write_instance_data(instance_offset, &tile_data)?;

        Ok(PathTileBinding {
            tiles: InstanceBinding {
                first_instance: tiles.first_instance,
            },
            paint_base: paints.first_instance,
            curve_base: curves.first_instance,
        })
    }

    fn write_instance_texture(resources: &WgpuResources, offset: u64, data: &[u8]) {
        let InstanceData::Texture {
            texture,
            width,
            height,
            ..
        } = &resources.instance_data
        else {
            return;
        };
        let mut byte_offset = 0usize;
        let mut texel_offset = offset / INSTANCE_TEXTURE_TEXEL_SIZE;
        while byte_offset < data.len() {
            let x = (texel_offset % u64::from(*width)) as u32;
            let y = (texel_offset / u64::from(*width)) as u32;
            if y >= *height {
                // The capacity check in write_instance_binding should make this
                // unreachable. Truncating silently would leave stale bytes in the
                // texture and draw garbage for the remaining instances.
                debug_assert!(
                    false,
                    "instance texture write out of bounds: row {y} >= height {}",
                    *height
                );
                log::error!(
                    "instance texture write out of bounds; dropping {} bytes of instance data",
                    data.len() - byte_offset
                );
                return;
            }
            let available_texels = u64::from(*width - x);
            let remaining_bytes = data.len() - byte_offset;
            let complete_texels = remaining_bytes as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
            let texels = complete_texels.min(available_texels);
            if texels > 0 {
                let byte_count = (texels * INSTANCE_TEXTURE_TEXEL_SIZE) as usize;
                resources.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data[byte_offset..byte_offset + byte_count],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(byte_count as u32),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: texels as u32,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
                byte_offset += byte_count;
                texel_offset += texels;
                continue;
            }

            let mut final_texel = [0; INSTANCE_TEXTURE_TEXEL_SIZE as usize];
            final_texel[..remaining_bytes].copy_from_slice(&data[byte_offset..]);
            resources.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &final_texel,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(INSTANCE_TEXTURE_TEXEL_SIZE as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            break;
        }
    }

    fn grow_instance_data(&mut self, required: u64) -> Result<()> {
        let capacity = (self.instance_data_capacity * 2)
            .max(required.next_power_of_two())
            .min(self.max_instance_data_size);
        anyhow::ensure!(
            capacity >= required,
            "instance data needs {required} bytes, above the maximum of {}",
            self.max_instance_data_size
        );
        anyhow::ensure!(
            capacity > self.instance_data_capacity,
            "frame instance data exceeds the {}-byte maximum",
            self.max_instance_data_size
        );
        log::debug!(
            "instance data grown from {} to {capacity}",
            self.instance_data_capacity
        );
        // Bind groups created earlier in the frame keep the previous buffer or
        // texture alive, so allocations written before the grow remain valid;
        // only subsequent writes land in the new allocation.
        let uses_texture_instance_data = self.uses_texture_instance_data;
        let resources = self.resources_mut();
        if uses_texture_instance_data {
            let max_texture_dimension = resources.device.limits().max_texture_dimension_2d;
            let (instance_data, actual_capacity) = Self::create_instance_texture(
                &resources.device,
                &resources.bind_group_layouts,
                capacity,
                max_texture_dimension,
            );
            resources.instance_data = instance_data;
            self.instance_data_capacity = actual_capacity;
        } else {
            resources.instance_data = Self::create_instance_storage(
                &resources.device,
                &resources.bind_group_layouts,
                capacity,
            );
            self.instance_data_capacity = capacity;
        }
        Ok(())
    }
}

impl WgpuRenderer {
    /// Mark the surface as unconfigured so rendering is skipped until a new
    /// surface is provided via [`replace_surface`](Self::replace_surface).
    ///
    /// This does **not** drop the renderer — the device, queue, atlas, and
    /// pipelines stay alive.  Use this when the native window is destroyed
    /// (e.g. Android `TerminateWindow`) but you intend to re-create the
    /// surface later without losing cached atlas textures.
    pub fn unconfigure_surface(&mut self) {
        self.state = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready { core, surface } => {
                drop(surface);
                RendererState::Unconfigured { core }
            }
            state @ (RendererState::Unconfigured { .. } | RendererState::Released) => state,
        };
    }

    /// Replace the wgpu surface with a new one (e.g. after Android destroys
    /// and recreates the native window).  Keeps the device, queue, atlas, and
    /// all pipelines intact so cached `AtlasTextureId`s remain valid.
    ///
    /// The `instance` **must** be the same [`wgpu::Instance`] that was used to
    /// create the adapter and device (i.e. from the [`WgpuContext`]).  Using a
    /// different instance will cause a "Device does not exist" panic because
    /// the wgpu device is bound to its originating instance.
    #[cfg(not(target_family = "wasm"))]
    pub fn replace_surface<W: HasWindowHandle>(
        &mut self,
        window: &W,
        config: WgpuSurfaceConfig,
        instance: &wgpu::Instance,
    ) -> anyhow::Result<()> {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let surface = create_surface(instance, window_handle.as_raw())?;

        let width = (config.size.width.0 as u32).max(1);
        let height = (config.size.height.0 as u32).max(1);

        let alpha_mode = if config.transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        let alpha_mode_changed = alpha_mode != self.surface_config.alpha_mode;

        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface_config.alpha_mode = alpha_mode;
        if let Some(mode) = config.preferred_present_mode {
            self.surface_config.present_mode = mode;
        }

        let mut core = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready {
                core,
                surface: old_surface,
            } => {
                drop(old_surface);
                core
            }
            RendererState::Unconfigured { core } => core,
            RendererState::Released => {
                anyhow::bail!("Cannot replace the surface: GPU resources have been released")
            }
        };
        if alpha_mode_changed {
            core.rebuild_pipelines(self.surface_config.format, alpha_mode);
        }
        surface.configure(&core.resources.device, &self.surface_config);
        self.state = RendererState::Ready { surface, core };

        Ok(())
    }

    pub fn destroy(&mut self) {
        // Release surface-bound GPU resources eagerly so the underlying native
        // window can be destroyed before the renderer itself is dropped.
        self.state = RendererState::Released;
    }

    /// Returns true if the GPU device was lost and recovery is needed.
    pub fn device_lost(&self) -> bool {
        self.device_errors.device_lost()
    }

    /// Returns true if a redraw is needed because GPU state was cleared.
    /// Calling this method clears the flag.
    pub fn needs_redraw(&mut self) -> bool {
        std::mem::take(&mut self.needs_redraw)
    }

    /// Recovers from a lost GPU device by recreating the renderer with a new context.
    ///
    /// Call this after detecting `device_lost()` returns true.
    ///
    /// This method coordinates recovery across multiple windows:
    /// - The first window to call this will recreate the shared context
    /// - Subsequent windows will adopt the already-recovered context
    #[cfg(not(target_family = "wasm"))]
    pub fn recover<W>(&mut self, window: &W) -> anyhow::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let gpu_context = self.context.as_ref().expect("recover requires gpu_context");

        // Check if another window already recovered the context
        let needs_new_context = gpu_context
            .borrow()
            .as_ref()
            .is_none_or(|ctx| ctx.device_lost());

        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let config = WgpuSurfaceConfig {
            size: gpui::Size {
                width: gpui::DevicePixels(self.surface_config.width as i32),
                height: gpui::DevicePixels(self.surface_config.height as i32),
            },
            transparent: self.surface_config.alpha_mode != wgpu::CompositeAlphaMode::Opaque,
            preferred_present_mode: Some(self.surface_config.present_mode),
        };

        let surface = if needs_new_context {
            log::warn!("GPU device lost, recreating context...");

            // Drop old resources to release Arc<Device>/Arc<Queue> and GPU resources
            self.state = RendererState::Released;
            *gpu_context.borrow_mut() = None;

            // Wait briefly for the GPU driver to stabilize, then try to
            // recreate the context without software renderers. If this fails
            // the caller should request another frame and retry — the real GPU
            // may need more time to come back (e.g. after suspend/resume).
            std::thread::sleep(std::time::Duration::from_millis(350));

            let (new_context, surface) = create_context(
                window,
                window_handle.as_raw(),
                &config,
                self.compositor_gpu,
                true,
            )?;
            *gpu_context.borrow_mut() = Some(new_context);
            surface
        } else {
            let ctx_ref = gpu_context.borrow();
            let instance = &ctx_ref.as_ref().unwrap().instance;
            create_surface(instance, window_handle.as_raw())?
        };

        let gpu_context = Rc::clone(gpu_context);
        let ctx_ref = gpu_context.borrow();
        let context = ctx_ref.as_ref().expect("context should exist");

        self.state = RendererState::Released;
        self.atlas.handle_device_lost(context);

        let is_bgr = self.is_bgr;
        *self = Self::new_internal(
            Some(gpu_context.clone()),
            context,
            surface,
            config,
            needs_new_context,
            self.compositor_gpu,
            self.atlas.clone(),
        )?;
        self.set_subpixel_layout(is_bgr);

        log::info!("GPU recovery complete");
        Ok(())
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
struct HeadlessRenderTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl HeadlessRenderTarget {
    fn size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.texture.width() as i32),
            height: DevicePixels(self.texture.height() as i32),
        }
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
pub struct WgpuHeadlessRenderer {
    context: WgpuContext,
    core: WgpuRendererCore,
    render_target: Option<HeadlessRenderTarget>,
    observed_error_generation: u64,
    /// `None` when the device supports neither timestamp nor pipeline statistics queries.
    #[cfg(feature = "bench-support")]
    gpu_frame_profiler: Option<GpuFrameProfiler>,
}

/// Measures frames submitted by `render_scene` with GPU queries: a start and end
/// timestamp and the vertex and fragment shader invocations of each render pass,
/// summed per frame.
///
/// Query sets are added as frames are submitted, so rendering never waits on the
/// GPU; all pending queries are resolved and read back when stats are taken.
#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
struct GpuFrameProfiler {
    device: wgpu::Device,
    nanoseconds_per_tick: f64,
    /// `None` when the device doesn't support timestamp queries.
    timestamps: Option<QueryPool>,
    /// `None` when the device doesn't support pipeline statistics queries.
    pass_statistics: Option<QueryPool>,
    /// How many render passes each pending frame recorded.
    passes_per_frame: Vec<u32>,
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl GpuFrameProfiler {
    /// Results are written in flag declaration order: vertex, then fragment.
    const PASS_STATISTICS: wgpu::PipelineStatisticsTypes =
        wgpu::PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS
            .union(wgpu::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS);

    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        let features = device.features();
        let nanoseconds_per_tick = f64::from(queue.get_timestamp_period());
        let timestamps = (features.contains(wgpu::Features::TIMESTAMP_QUERY)
            && nanoseconds_per_tick > 0.0
            && nanoseconds_per_tick.is_finite())
        .then(|| QueryPool::new(wgpu::QueryType::Timestamp));
        let pass_statistics = features
            .contains(wgpu::Features::PIPELINE_STATISTICS_QUERY)
            .then(|| QueryPool::new(wgpu::QueryType::PipelineStatistics(Self::PASS_STATISTICS)));
        if timestamps.is_none() && pass_statistics.is_none() {
            return None;
        }
        Some(Self {
            device: device.clone(),
            nanoseconds_per_tick,
            timestamps,
            pass_statistics,
            passes_per_frame: Vec::new(),
        })
    }

    fn take_stats(&mut self, queue: &wgpu::Queue) -> anyhow::Result<gpui::GpuStats> {
        let mut stats = gpui::GpuStats::default();
        let passes_per_frame = std::mem::take(&mut self.passes_per_frame);
        if let Some(timestamps) = &mut self.timestamps {
            let values = timestamps.read(&self.device, queue)?;
            let mut passes = values.chunks_exact(2);
            for pass_count in &passes_per_frame {
                let ticks: u64 = passes
                    .by_ref()
                    .take(*pass_count as usize)
                    .map(|pass| pass[1].saturating_sub(pass[0]))
                    .sum();
                stats.frame_times.push(std::time::Duration::from_nanos(
                    (ticks as f64 * self.nanoseconds_per_tick) as u64,
                ));
            }
        }
        if let Some(pass_statistics) = &mut self.pass_statistics {
            let values = pass_statistics.read(&self.device, queue)?;
            let mut passes = values.chunks_exact(2);
            for pass_count in &passes_per_frame {
                let (vertex, fragment) = passes
                    .by_ref()
                    .take(*pass_count as usize)
                    .fold((0, 0), |(vertex, fragment), pass| {
                        (vertex + pass[0], fragment + pass[1])
                    });
                stats.vertex_shader_invocations.push(vertex);
                stats.fragment_shader_invocations.push(fragment);
            }
        }
        Ok(stats)
    }
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl FrameQueries for GpuFrameProfiler {
    fn timestamp_writes(&mut self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        if let Some(passes) = self.passes_per_frame.last_mut() {
            *passes += 1;
        }
        let timestamps = self.timestamps.as_mut()?;
        let (query_set, start_index) = timestamps.reserve(&self.device, 2);
        Some(wgpu::RenderPassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(start_index),
            end_of_pass_write_index: Some(start_index + 1),
        })
    }

    fn pass_began(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(pass_statistics) = &mut self.pass_statistics {
            let (query_set, query_index) = pass_statistics.reserve(&self.device, 1);
            pass.begin_pipeline_statistics_query(query_set, query_index);
        }
    }

    fn pass_ending(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if self.pass_statistics.is_some() {
            pass.end_pipeline_statistics_query();
        }
    }
}

/// Query sets of one type, filled in order and read back all at once.
#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
struct QueryPool {
    ty: wgpu::QueryType,
    sets: Vec<wgpu::QuerySet>,
    reserved: u32,
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl QueryPool {
    const QUERIES_PER_SET: u32 = wgpu::QUERY_SET_MAX_QUERIES;

    fn new(ty: wgpu::QueryType) -> Self {
        Self {
            ty,
            sets: Vec::new(),
            reserved: 0,
        }
    }

    /// Reserves `count` consecutive queries in one query set, returning the set and
    /// the first query's index. `count` must divide `QUERIES_PER_SET`.
    fn reserve(&mut self, device: &wgpu::Device, count: u32) -> (&wgpu::QuerySet, u32) {
        debug_assert_eq!(Self::QUERIES_PER_SET % count, 0);
        let set_index = (self.reserved / Self::QUERIES_PER_SET) as usize;
        if set_index == self.sets.len() {
            self.sets
                .push(device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("gpu_frame_profiler_queries"),
                    ty: self.ty,
                    count: Self::QUERIES_PER_SET,
                }));
        }
        let query_index = self.reserved % Self::QUERIES_PER_SET;
        self.reserved += count;
        (&self.sets[set_index], query_index)
    }

    /// Waits for every query reserved since the last call and returns their
    /// values in reservation order.
    fn read(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> anyhow::Result<Vec<u64>> {
        let reserved = std::mem::take(&mut self.reserved);
        if reserved == 0 {
            return Ok(Vec::new());
        }
        let values_per_query = match self.ty {
            wgpu::QueryType::PipelineStatistics(types) => types.bits().count_ones(),
            _ => 1,
        };
        let bytes_per_query = u64::from(values_per_query) * std::mem::size_of::<u64>() as u64;
        let size = u64::from(reserved) * bytes_per_query;
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_frame_profiler_resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_frame_profiler_readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_frame_profiler_encoder"),
        });
        let mut remaining = reserved;
        for (index, query_set) in self.sets.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            let queries = remaining.min(Self::QUERIES_PER_SET);
            let offset = index as u64 * u64::from(Self::QUERIES_PER_SET) * bytes_per_query;
            encoder.resolve_query_set(query_set, 0..queries, &resolve_buffer, offset);
            remaining -= queries;
        }
        encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &readback_buffer, 0, size);
        let submission = queue
            .submit(std::iter::once(encoder.finish()))
            .context("GPU frame query submission did not start")?;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).ok();
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .context("waiting for GPU frame queries")?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .context("receiving GPU frame queries")?
            .context("mapping GPU frame queries")?;
        let mapped = readback_buffer.slice(..).get_mapped_range()?;
        Ok(bytemuck::cast_slice(&mapped).to_vec())
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl WgpuHeadlessRenderer {
    pub fn new() -> anyhow::Result<Self> {
        let (context, target_format) = WgpuContext::new_headless()?;
        // The device may be shared with earlier renderers; observe only errors raised from
        // here on, including any while this renderer builds its pipelines.
        let observed_error_generation = context.errors().current_generation();
        #[cfg(feature = "bench-support")]
        let gpu_frame_profiler = GpuFrameProfiler::new(&context.device, &context.queue);
        let atlas = Arc::new(WgpuAtlas::from_context(&context));
        let core = WgpuRendererCore::new(
            &context,
            atlas,
            target_format,
            wgpu::CompositeAlphaMode::Opaque,
        );

        Ok(Self {
            context,
            core,
            render_target: None,
            observed_error_generation,
            #[cfg(feature = "bench-support")]
            gpu_frame_profiler,
        })
    }

    fn ensure_render_target(&mut self, size: Size<DevicePixels>) -> anyhow::Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid headless render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.core.max_texture_size
                && size.height.0 as u32 <= self.core.max_texture_size,
            "headless render target size {size:?} exceeds maximum texture dimension {}",
            self.core.max_texture_size
        );
        if self
            .render_target
            .as_ref()
            .is_some_and(|target| target.size() == size)
        {
            return Ok(());
        }

        let texture = self
            .core
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("headless_render_target"),
                size: wgpu::Extent3d {
                    width: size.width.0 as u32,
                    height: size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.core.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.render_target = Some(HeadlessRenderTarget { texture, view });
        Ok(())
    }

    fn check_gpu_errors(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.context.device_lost(),
            "GPU device was lost during headless rendering"
        );
        if let Some(error) = self
            .context
            .errors()
            .observe_error(&mut self.observed_error_generation)
        {
            anyhow::bail!("GPU error during headless rendering: {error}");
        }
        Ok(())
    }

    fn render(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        time_on_gpu: bool,
    ) -> anyhow::Result<()> {
        self.check_gpu_errors()?;
        self.ensure_render_target(size)?;
        let target = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?;
        let (texture, view) = (target.texture.clone(), target.view.clone());
        #[cfg(feature = "bench-support")]
        let recorded_frame = self.gpu_frame_profiler.is_some() && time_on_gpu;
        #[cfg(feature = "bench-support")]
        let queries = self
            .gpu_frame_profiler
            .as_mut()
            .filter(|_| time_on_gpu)
            .map(|profiler| {
                profiler.passes_per_frame.push(0);
                profiler as &mut (dyn FrameQueries + 'static)
            });
        #[cfg(not(feature = "bench-support"))]
        let queries = {
            _ = time_on_gpu;
            None
        };
        let result = self.core.render_frame(
            scene,
            &view,
            Some(&texture),
            size,
            wgpu::Color::BLACK,
            queries,
        );
        #[cfg(feature = "bench-support")]
        if result.is_err() && recorded_frame {
            if let Some(profiler) = &mut self.gpu_frame_profiler {
                profiler.passes_per_frame.pop();
            }
        }
        result?;
        Ok(())
    }

    /// Copies the current render target back to the CPU. Dimensions come from the
    /// target texture itself, so the copy can never disagree with what was rendered.
    fn read_image(&mut self) -> anyhow::Result<image::RgbaImage> {
        let target = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?;
        let width = target.texture.width();
        let height = target.texture.height();
        let bytes_per_row = width
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("Headless render target row size overflowed"))?;
        let padded_bytes_per_row = bytes_per_row
            .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            .ok_or_else(|| anyhow::anyhow!("Headless padded row size overflowed"))?;
        let buffer_size = u64::from(padded_bytes_per_row)
            .checked_mul(u64::from(height))
            .ok_or_else(|| anyhow::anyhow!("Headless readback buffer size overflowed"))?;
        anyhow::ensure!(
            buffer_size <= self.core.resources.device.limits().max_buffer_size,
            "Headless readback buffer size {buffer_size} exceeds maximum buffer size {}",
            self.core.resources.device.limits().max_buffer_size
        );
        let readback_buffer = self
            .core
            .resources
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("headless_readback_buffer"),
                size: buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        let mut encoder =
            self.core
                .resources
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("headless_readback_encoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let submission = self
            .core
            .resources
            .queue
            .submit(std::iter::once(encoder.finish()))
            .context("headless readback submission did not start")?;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if sender.send(result).is_err() {
                    log::error!("Headless readback receiver was dropped before mapping completed");
                }
            });
        self.core
            .resources
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .map_err(|error| anyhow::anyhow!("Failed to wait for headless rendering: {error}"))?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .map_err(|error| anyhow::anyhow!("Failed to receive headless mapping result: {error}"))?
            .map_err(|error| anyhow::anyhow!("Failed to map headless readback buffer: {error}"))?;
        self.check_gpu_errors()?;

        let mapped_data = readback_buffer.slice(..).get_mapped_range()?;
        let pixel_capacity = usize::try_from(u64::from(bytes_per_row) * u64::from(height))
            .map_err(|_| anyhow::anyhow!("Headless image size exceeds addressable memory"))?;
        let mut pixels = Vec::with_capacity(pixel_capacity);
        for row in mapped_data
            .chunks_exact(padded_bytes_per_row as usize)
            .take(height as usize)
        {
            pixels.extend_from_slice(&row[..bytes_per_row as usize]);
        }
        drop(mapped_data);
        readback_buffer.unmap();

        if self.core.target_format == wgpu::TextureFormat::Bgra8Unorm {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }

        image::RgbaImage::from_raw(width, height, pixels)
            .ok_or_else(|| anyhow::anyhow!("Failed to create image from headless pixel data"))
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    any(test, feature = "bench-support", feature = "test-support")
))]
impl gpui::PlatformHeadlessRenderer for WgpuHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<image::RgbaImage> {
        self.render(scene, size, false)?;
        self.read_image()
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.render(scene, size, true)
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.core.atlas.clone()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> anyhow::Result<gpui::GpuStats> {
        let Some(profiler) = &mut self.gpu_frame_profiler else {
            return Err(gpui::GpuStatsUnsupported.into());
        };
        let stats = profiler.take_stats(&self.context.queue)?;
        self.check_gpu_errors()?;
        Ok(stats)
    }
}

/// GPU queries a benchmark records around each render pass of a frame.
trait FrameQueries {
    /// Called before each render pass begins, for the pass's timestamp writes.
    fn timestamp_writes(&mut self) -> Option<wgpu::RenderPassTimestampWrites<'_>>;

    /// Called right after each of the frame's render passes begins.
    fn pass_began(&mut self, pass: &mut wgpu::RenderPass<'_>);

    /// Called right before each of the frame's render passes ends.
    fn pass_ending(&mut self, pass: &mut wgpu::RenderPass<'_>);
}

/// The main pass again, after a break to draw elsewhere.
fn continue_main_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    frame_view: &wgpu::TextureView,
    depth_view: Option<&wgpu::TextureView>,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("main_pass_continued"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: frame_view,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
            depth_slice: None,
        })],
        depth_stencil_attachment: depth_view.map(|view| wgpu::RenderPassDepthStencilAttachment {
            view,
            // The opaque depth prepass is disabled on frames that blur.
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.0),
                store: wgpu::StoreOp::Discard,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
}

fn instance_range(range: Range<usize>) -> Range<u32> {
    range.start as u32..range.end as u32
}

#[cfg(not(target_family = "wasm"))]
fn create_surface(
    instance: &wgpu::Instance,
    raw_window_handle: raw_window_handle::RawWindowHandle,
) -> anyhow::Result<wgpu::Surface<'static>> {
    unsafe {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                // Fall back to the display handle already provided via InstanceDescriptor::display.
                raw_display_handle: None,
                raw_window_handle,
            })
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

/// The instance, the window's surface and a context on a GPU that can show it.
///
/// Vulkan alone first. The GL backend opens a driver context of its own, and
/// that context holds GPU memory for as long as the instance lives, drawn with
/// or not. GL joins only when no Vulkan GPU can show the window.
#[cfg(not(target_family = "wasm"))]
fn create_context<W>(
    window: &W,
    raw_window_handle: raw_window_handle::RawWindowHandle,
    config: &WgpuSurfaceConfig,
    compositor_gpu: Option<CompositorGpuHint>,
    reject_software: bool,
) -> anyhow::Result<(WgpuContext, wgpu::Surface<'static>)>
where
    W: HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
{
    let create = |backends: wgpu::Backends, reject_software: bool| {
        let instance = WgpuContext::instance(backends, Some(Box::new(window.clone())));
        let surface = create_surface(&instance, raw_window_handle)?;
        let context = if reject_software {
            WgpuContext::new_rejecting_software(instance, &surface, config, compositor_gpu)?
        } else {
            WgpuContext::new(instance, &surface, config, compositor_gpu)?
        };
        anyhow::Ok((context, surface))
    };
    match create(wgpu::Backends::VULKAN, true) {
        Ok(created) => Ok(created),
        Err(error) => {
            log::info!("No Vulkan GPU can show this window ({error:#}); trying OpenGL as well");
            create(wgpu::Backends::VULKAN | wgpu::Backends::GL, reject_software)
        }
    }
}

struct RenderingParameters {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
}

impl RenderingParameters {
    fn new() -> Self {
        use std::env;

        let gamma = env::var("ZED_FONTS_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.8_f32)
            .clamp(1.0, 2.2);
        let gamma_ratios = get_gamma_correction_ratios(gamma);

        let grayscale_enhanced_contrast = env::var("ZED_FONTS_GRAYSCALE_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0_f32)
            .max(0.0);

        let subpixel_enhanced_contrast = env::var("ZED_FONTS_SUBPIXEL_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5_f32)
            .max(0.0);

        Self {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        BorderStyle, ColorSpace, ContentMask, Corners, Edges, Hsla, MonochromeSprite, PathCurve,
        PathPaint, PathTile, Point, PolychromeSprite, Quad, Shadow, Size, SubpixelSprite,
        Underline, linear_color_stop, linear_gradient,
    };
    #[cfg(target_os = "linux")]
    use gpui::{DevicePixels, PlatformHeadlessRenderer, Scene};

    #[cfg(target_os = "linux")]
    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    #[cfg(target_os = "linux")]
    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    /// Channels are compared with a small tolerance so the assertions hold across
    /// drivers without pinning exact rasterizer output.
    #[cfg(target_os = "linux")]
    fn assert_pixel(image: &image::RgbaImage, x: u32, y: u32, expected: [u8; 4]) {
        let actual = image.get_pixel(x, y).0;
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(actual, expected)| actual.abs_diff(expected) <= 3),
            "pixel ({x}, {y}) was {actual:?}, expected {expected:?}"
        );
    }

    #[cfg(target_os = "linux")]
    const RED: [u8; 4] = [255, 0, 0, 255];
    #[cfg(target_os = "linux")]
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    #[cfg(target_os = "linux")]
    const BLACK: [u8; 4] = [0, 0, 0, 255];

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_draws_quads_with_distinct_colors() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        scene.insert_primitive(solid_quad(32.0, 0.0, 32.0, 32.0, gpui::blue()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
        assert_eq!(image.dimensions(), (64, 32));
        assert_pixel(&image, 8, 16, RED);
        assert_pixel(&image, 24, 16, RED);
        assert_pixel(&image, 40, 16, BLUE);
        assert_pixel(&image, 56, 16, BLUE);
        Ok(())
    }

    #[cfg(all(target_os = "linux", feature = "bench-support"))]
    #[test]
    fn headless_renderer_measures_each_rendered_frame_on_the_gpu() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let Some(profiler) = &renderer.gpu_frame_profiler else {
            assert!(renderer.take_gpu_stats().is_err());
            return Ok(());
        };
        let has_timestamps = profiler.timestamps.is_some();
        let has_pass_statistics = profiler.pass_statistics.is_some();

        let mut quad_scene = Scene::default();
        quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        quad_scene.finish();

        let mut builder = gpui::PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(0.), gpui::px(0.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(0.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(16.)));
        builder.close();
        let path = builder.build()?;
        let content_mask = ContentMask {
            bounds: gpui::Bounds {
                origin: gpui::point(gpui::px(0.), gpui::px(0.)),
                size: gpui::size(gpui::px(32.), gpui::px(32.)),
            },
        };
        let mut path_scene = Scene::default();
        path_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        path_scene.insert_primitive(PaintedPath::new(
            path,
            1.,
            content_mask,
            gpui::blue().into(),
        ));
        path_scene.finish();

        // More frames than one query set holds, to cover adding query sets.
        let frame_count = QueryPool::QUERIES_PER_SET as usize + 3;
        for frame in 0..frame_count {
            let scene = if frame % 2 == 0 {
                &quad_scene
            } else {
                &path_scene
            };
            renderer.render_scene(scene, device_size(32, 32))?;
        }
        renderer.render_scene_to_image(&quad_scene, device_size(32, 32))?;

        let stats = renderer.take_gpu_stats()?;
        let expected_frames = |supported: bool| if supported { frame_count } else { 0 };
        assert_eq!(stats.frame_times.len(), expected_frames(has_timestamps));
        assert_eq!(
            stats.fragment_shader_invocations.len(),
            expected_frames(has_pass_statistics)
        );
        // Invocations are deterministic, and adding a path draws more fragments.
        for (frame, invocations) in stats.fragment_shader_invocations.iter().enumerate() {
            assert_eq!(invocations, &stats.fragment_shader_invocations[frame % 2]);
        }
        if let [quad_frame, path_frame, ..] = stats.fragment_shader_invocations.as_slice() {
            assert!(path_frame > quad_frame && *quad_frame > 0);
        }

        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_draws_a_tiled_path_over_a_quad() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let size = device_size(32, 32);
        let mut triangle = gpui::PathBuilder::fill();
        triangle.move_to(gpui::point(gpui::px(2.0), gpui::px(2.0)));
        triangle.line_to(gpui::point(gpui::px(30.0), gpui::px(2.0)));
        triangle.line_to(gpui::point(gpui::px(30.0), gpui::px(30.0)));
        triangle.close();
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        scene.insert_primitive(PaintedPath::new(
            triangle.build()?,
            1.0,
            ContentMask {
                bounds: Bounds {
                    origin: gpui::point(gpui::px(0.0), gpui::px(0.0)),
                    size: gpui::size(gpui::px(32.0), gpui::px(32.0)),
                },
            },
            gpui::blue().into(),
        ));
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, size)?;
        assert_pixel(&image, 24, 10, BLUE);
        assert_pixel(&image, 6, 26, RED);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_blurs_the_backdrop() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 64.0, gpui::red()));
        scene.insert_primitive(solid_quad(64.0, 0.0, 64.0, 64.0, gpui::blue()));
        let bounds = Bounds {
            origin: Point {
                x: 32.0.into(),
                y: 16.0.into(),
            },
            size: Size {
                width: 64.0.into(),
                height: 32.0.into(),
            },
        };
        scene.insert_primitive(gpui::BackdropBlur {
            order: 0,
            blur_radius: 16.0.into(),
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Corners::default(),
            opacity: 1.0,
        });
        scene.insert_primitive(solid_quad(88.0, 40.0, 4.0, 4.0, gpui::green()));
        scene.finish();

        let image = renderer.render_scene_to_image(&scene, device_size(128, 64))?;
        // Outside the blur nothing changes, even at the seam.
        assert_pixel(&image, 10, 32, RED);
        assert_pixel(&image, 64, 4, BLUE);
        // At the seam the two halves mix.
        let [red, green, blue, alpha] = image.get_pixel(64, 32).0;
        assert!(
            (90..=165).contains(&red) && (90..=165).contains(&blue) && green < 8 && alpha == 255,
            "the seam under the blur was {:?}",
            [red, green, blue, alpha]
        );
        // Far from the seam the blur keeps its colour.
        assert!(image.get_pixel(34, 32).0[0] > 235);
        // What is painted after the blur lies on it, sharp.
        assert_pixel(&image, 90, 42, [0, 128, 0, 255]);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn scoped_overlay_blur_matches_full_frame_continue_pass() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let size = device_size(256, 512);
        let mut scene = Scene::default();
        // Background spanning the whole frame, with color edges under the top bar.
        scene.insert_primitive(solid_quad(0.0, 0.0, 128.0, 512.0, gpui::red()));
        scene.insert_primitive(solid_quad(128.0, 0.0, 128.0, 512.0, gpui::blue()));
        scene.insert_primitive(solid_quad(0.0, 320.0, 256.0, 192.0, gpui::green()));

        // Top-of-frame glass overlay with backdrop blur, shadow, rounded quad, and path.
        let blur_bounds = Bounds {
            origin: Point {
                x: 16.0.into(),
                y: 12.0.into(),
            },
            size: Size {
                width: 224.0.into(),
                height: 76.0.into(),
            },
        };
        scene.insert_primitive(gpui::BackdropBlur {
            order: 0,
            blur_radius: 16.0.into(),
            bounds: blur_bounds,
            content_mask: ContentMask {
                bounds: blur_bounds,
            },
            corner_radii: Corners::all(20.0.into()),
            opacity: 1.0,
        });
        let shadow_bounds = Bounds {
            origin: Point {
                x: 8.0.into(),
                y: 4.0.into(),
            },
            size: Size {
                width: 240.0.into(),
                height: 92.0.into(),
            },
        };
        scene.insert_primitive(gpui::Shadow {
            order: 0,
            blur_radius: 8.0.into(),
            bounds: shadow_bounds,
            content_mask: ContentMask {
                bounds: shadow_bounds,
            },
            corner_radii: Corners::all(20.0.into()),
            shape_bounds: blur_bounds,
            shape_corner_radii: Corners::all(20.0.into()),
            color: Hsla {
                h: 0.0,
                s: 0.0,
                l: 0.0,
                a: 0.35,
            },
            inset: false.into(),
            pad: 0,
        });
        let mut pill = solid_quad(16.0, 12.0, 224.0, 76.0, Hsla {
            h: 0.6,
            s: 0.2,
            l: 0.9,
            a: 0.35,
        });
        pill.corner_radii = Corners::all(20.0.into());
        pill.border_widths = Edges::all(2.0.into());
        pill.border_color = Hsla {
            h: 0.0,
            s: 0.0,
            l: 1.0,
            a: 0.5,
        };
        scene.insert_primitive(pill);

        let mut icon = gpui::PathBuilder::fill();
        icon.move_to(gpui::point(gpui::px(40.0), gpui::px(36.0)));
        icon.line_to(gpui::point(gpui::px(64.0), gpui::px(36.0)));
        icon.line_to(gpui::point(gpui::px(52.0), gpui::px(62.0)));
        icon.close();
        scene.insert_primitive(PaintedPath::new(
            icon.build()?,
            1.0,
            ContentMask {
                bounds: Bounds {
                    origin: gpui::point(gpui::px(0.0), gpui::px(0.0)),
                    size: gpui::size(gpui::px(256.0), gpui::px(512.0)),
                },
            },
            gpui::white().into(),
        ));
        scene.finish();

        // Scoped path (default headless target has COPY_SRC | COPY_DST).
        let scoped_image = renderer.render_scene_to_image(&scene, size)?;
        let overlay = renderer
            .core
            .overlay_color
            .as_ref()
            .expect("scoped overlay texture should have been used");
        assert_eq!(overlay.texture.width(), 256);
        assert_eq!(overlay.texture.height(), 128);

        // Reference path: target without COPY_DST forces full-frame continue_main_pass.
        let ref_texture = renderer
            .core
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("reference_full_continue_target"),
                size: wgpu::Extent3d {
                    width: size.width.0 as u32,
                    height: size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: renderer.core.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let ref_view = ref_texture.create_view(&wgpu::TextureViewDescriptor::default());
        renderer.render_target = Some(HeadlessRenderTarget {
            texture: ref_texture.clone(),
            view: ref_view.clone(),
        });
        renderer.core.render_frame(
            &scene,
            &ref_view,
            Some(&ref_texture),
            size,
            wgpu::Color::BLACK,
            None,
        )?;
        let reference_image = renderer.read_image()?;

        assert_eq!(
            scoped_image.as_raw(),
            reference_image.as_raw(),
            "scoped overlay blur output must match full-frame continue_main_pass bit-for-bit"
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn direct_box_downsample_blurs_across_all_levels() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let size = device_size(256, 128);
        // Radii hitting levels 1 (2x), 2 (4x), 3 (8x), and 4 (4x + 4x = 16x).
        for radius in [8.0f32, 18.0, 40.0, 80.0] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0.0, 0.0, 128.0, 128.0, gpui::red()));
            scene.insert_primitive(solid_quad(128.0, 0.0, 128.0, 128.0, gpui::blue()));
            let blur_bounds = Bounds {
                origin: Point {
                    x: 16.0.into(),
                    y: 16.0.into(),
                },
                size: Size {
                    width: 224.0.into(),
                    height: 96.0.into(),
                },
            };
            scene.insert_primitive(gpui::BackdropBlur {
                order: 0,
                blur_radius: radius.into(),
                bounds: blur_bounds,
                content_mask: ContentMask {
                    bounds: blur_bounds,
                },
                corner_radii: Corners::all(8.0.into()),
                opacity: 1.0,
            });
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, size)?;
            let [r, g, b, a] = image.get_pixel(128, 64).0;
            assert!(
                (80..=175).contains(&r) && (80..=175).contains(&b) && g < 8 && a == 255,
                "radius={radius}: seam pixel {:?}",
                [r, g, b, a]
            );
            assert!(
                image.get_pixel(24, 64).0[0] > 200,
                "radius={radius}: left pixel {:?}",
                image.get_pixel(24, 64).0
            );
            assert!(
                image.get_pixel(232, 64).0[2] > 200,
                "radius={radius}: right pixel {:?}",
                image.get_pixel(232, 64).0
            );
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_captures_each_requested_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(2.0, 2.0, 4.0, 3.0, gpui::red()));
        scene.finish();

        // 13 px rows are 52 bytes, forcing readback to strip copy-row padding.
        let image = renderer.render_scene_to_image(&scene, device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert_pixel(&image, 0, 0, BLACK);
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 12, 6, BLACK);

        let image = renderer.render_scene_to_image(&scene, device_size(17, 9))?;
        assert_eq!(image.dimensions(), (17, 9));
        assert_pixel(&image, 3, 3, RED);
        assert_pixel(&image, 16, 8, BLACK);

        let image = renderer.render_scene_to_image(&Scene::default(), device_size(13, 7))?;
        assert_eq!(image.dimensions(), (13, 7));
        assert!(image.pixels().all(|pixel| pixel.0 == BLACK));
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let target_texture = |renderer: &WgpuHeadlessRenderer| {
            renderer
                .render_target
                .as_ref()
                .map(|target| target.texture.clone())
        };

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = target_texture(&renderer);
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(target_texture(&renderer), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(target_texture(&renderer), first);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_rejects_invalid_sizes() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let too_large = renderer.core.max_texture_size as i32 + 1;

        for size in [
            device_size(0, 8),
            device_size(8, 0),
            device_size(-1, 8),
            device_size(too_large, 8),
        ] {
            assert!(
                renderer.render_scene(&Scene::default(), size).is_err(),
                "{size:?} should be rejected"
            );
            assert!(
                renderer
                    .render_scene_to_image(&Scene::default(), size)
                    .is_err(),
                "{size:?} should be rejected"
            );
        }

        // Rejection must leave the renderer usable.
        let image = renderer.render_scene_to_image(&Scene::default(), device_size(4, 4))?;
        assert_eq!(image.dimensions(), (4, 4));
        Ok(())
    }

    #[test]
    fn webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(WEBGL_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(STORAGE_BUFFER_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn subpixel_storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(
            SUBPIXEL_STORAGE_BUFFER_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    #[test]
    fn subpixel_webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!SUBPIXEL_WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(
            SUBPIXEL_WEBGL_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    #[test]
    fn backdrop_blur_shaders_are_valid_wgsl() {
        validate_wgsl(
            include_str!("backdrop_blur.wgsl"),
            naga::valid::Capabilities::empty(),
        );
        validate_wgsl(
            include_str!("backdrop_blur_down.wgsl"),
            naga::valid::Capabilities::empty(),
        );
        validate_wgsl(
            include_str!("backdrop_blur_gauss.wgsl"),
            naga::valid::Capabilities::empty(),
        );
        validate_wgsl(
            include_str!("backdrop_composite.wgsl"),
            naga::valid::Capabilities::empty(),
        );
        validate_wgsl(
            include_str!("shadow_cache.wgsl"),
            naga::valid::Capabilities::empty(),
        );
    }

    fn validate_wgsl(source: &str, capabilities: naga::valid::Capabilities) {
        let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
            .validate(&module)
            .expect("shader should validate");
    }

    #[test]
    fn webgl_record_sizes_match_shader_word_strides() {
        assert_eq!(std::mem::size_of::<Quad>(), 40 * 4);
        assert_eq!(std::mem::size_of::<Shadow>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PathTile>(), 14 * 4);
        assert_eq!(std::mem::size_of::<PathCurve>(), 10 * 4);
        assert_eq!(std::mem::size_of::<PathPaint>(), 28 * 4);
        assert_eq!(std::mem::size_of::<Underline>(), 16 * 4);
        assert_eq!(std::mem::size_of::<MonochromeSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<SubpixelSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PolychromeSprite>(), 24 * 4);
    }

    #[test]
    fn webgl_quad_layout_matches_fixed_decoder() {
        let quad = Quad {
            order: 41,
            border_style: BorderStyle::Dashed,
            bounds: Bounds {
                origin: Point {
                    x: 1.0.into(),
                    y: 2.0.into(),
                },
                size: Size {
                    width: 3.0.into(),
                    height: 4.0.into(),
                },
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: Point {
                        x: 5.0.into(),
                        y: 6.0.into(),
                    },
                    size: Size {
                        width: 7.0.into(),
                        height: 8.0.into(),
                    },
                },
            },
            background: linear_gradient(
                11.0,
                linear_color_stop(
                    Hsla {
                        h: 12.0,
                        s: 13.0,
                        l: 14.0,
                        a: 15.0,
                    },
                    16.0,
                ),
                linear_color_stop(
                    Hsla {
                        h: 17.0,
                        s: 18.0,
                        l: 19.0,
                        a: 20.0,
                    },
                    21.0,
                ),
            )
            .color_space(ColorSpace::Oklab),
            border_color: Hsla {
                h: 22.0,
                s: 23.0,
                l: 24.0,
                a: 25.0,
            },
            corner_radii: Corners {
                top_left: 26.0.into(),
                top_right: 27.0.into(),
                bottom_right: 28.0.into(),
                bottom_left: 29.0.into(),
            },
            border_widths: Edges {
                top: 30.0.into(),
                right: 31.0.into(),
                bottom: 32.0.into(),
                left: 33.0.into(),
            },
        };

        let bytes = unsafe { WgpuRendererCore::instance_bytes(std::slice::from_ref(&quad)) };
        let words: &[u32] = bytemuck::cast_slice(bytes);
        assert_eq!(
            words,
            &[
                41,
                1,
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                4.0_f32.to_bits(),
                5.0_f32.to_bits(),
                6.0_f32.to_bits(),
                7.0_f32.to_bits(),
                8.0_f32.to_bits(),
                1,
                1,
                0,
                0,
                0,
                0,
                11.0_f32.to_bits(),
                12.0_f32.to_bits(),
                13.0_f32.to_bits(),
                14.0_f32.to_bits(),
                15.0_f32.to_bits(),
                16.0_f32.to_bits(),
                17.0_f32.to_bits(),
                18.0_f32.to_bits(),
                19.0_f32.to_bits(),
                20.0_f32.to_bits(),
                21.0_f32.to_bits(),
                0,
                22.0_f32.to_bits(),
                23.0_f32.to_bits(),
                24.0_f32.to_bits(),
                25.0_f32.to_bits(),
                26.0_f32.to_bits(),
                27.0_f32.to_bits(),
                28.0_f32.to_bits(),
                29.0_f32.to_bits(),
                30.0_f32.to_bits(),
                31.0_f32.to_bits(),
                32.0_f32.to_bits(),
                33.0_f32.to_bits(),
            ]
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn drop_shadow_fast_path_matches_general_shadow_shader() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let size = device_size(128, 128);

        let make_shadow = |radii: Corners<gpui::ScaledPixels>, blur: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0.0, 0.0, 128.0, 128.0, gpui::white()));
            let shadow_bounds = Bounds {
                origin: Point {
                    x: 0.0.into(),
                    y: 0.0.into(),
                },
                size: Size {
                    width: 128.0.into(),
                    height: 128.0.into(),
                },
            };
            let shape_bounds = Bounds {
                origin: Point {
                    x: 32.0.into(),
                    y: 32.0.into(),
                },
                size: Size {
                    width: 64.0.into(),
                    height: 64.0.into(),
                },
            };
            scene.insert_primitive(gpui::Shadow {
                order: 0,
                blur_radius: blur.into(),
                bounds: shadow_bounds,
                corner_radii: radii,
                shape_bounds,
                shape_corner_radii: radii,
                content_mask: ContentMask {
                    bounds: shadow_bounds,
                },
                color: Hsla {
                    h: 0.0,
                    s: 0.0,
                    l: 0.0,
                    a: 0.5,
                },
                inset: false.into(),
                pad: 0,
            });
            scene.finish();
            scene
        };

        for (radius, blur) in [(0.0f32, 16.0f32), (12.0, 16.0), (24.0, 20.0), (16.0, 4.0)] {
            let fast_scene = make_shadow(Corners::all(radius.into()), blur);
            // Tiny mismatch in one corner routes through the general `fs_shadow` shader.
            let ref_scene = make_shadow(
                Corners {
                    top_left: radius.into(),
                    top_right: (radius + 1e-4).into(),
                    bottom_right: radius.into(),
                    bottom_left: radius.into(),
                },
                blur,
            );
            let fast_img = renderer.render_scene_to_image(&fast_scene, size)?;
            let ref_img = renderer.render_scene_to_image(&ref_scene, size)?;
            let max_diff = fast_img
                .as_raw()
                .iter()
                .zip(ref_img.as_raw())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 3,
                "radius={radius} blur={blur}: max channel diff {max_diff} > 3"
            );
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn full_viewport_background_quad_folds_into_clear_color() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let size = device_size(64, 64);

        let bg = Hsla {
            h: 0.0,
            s: 1.0,
            l: 0.5,
            a: 0.5,
        };
        let mut folded_scene = Scene::default();
        folded_scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 64.0, bg));
        folded_scene.insert_primitive(gpui::Quad {
            corner_radii: Corners::all(8.0.into()),
            ..solid_quad(16.0, 16.0, 32.0, 32.0, gpui::blue())
        });
        folded_scene.finish();

        // A slightly smaller quad cannot fold into clear; compare interior pixels.
        let mut unfolded_scene = Scene::default();
        unfolded_scene.insert_primitive(solid_quad(1.0, 1.0, 62.0, 62.0, bg));
        unfolded_scene.insert_primitive(gpui::Quad {
            corner_radii: Corners::all(8.0.into()),
            ..solid_quad(16.0, 16.0, 32.0, 32.0, gpui::blue())
        });
        unfolded_scene.finish();

        let folded_img = renderer.render_scene_to_image(&folded_scene, size)?;
        let unfolded_img = renderer.render_scene_to_image(&unfolded_scene, size)?;
        for y in 2..62 {
            for x in 2..62 {
                let a = folded_img.get_pixel(x, y).0;
                let b = unfolded_img.get_pixel(x, y).0;
                for c in 0..4 {
                    assert!(
                        a[c].abs_diff(b[c]) <= 1,
                        "mismatch at ({x},{y}) channel {c}: folded={a:?} unfolded={b:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn renderer_switches_between_depthless_and_depth_passes() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let size = device_size(64, 64);

        // Depthless scene: rounded quad only (`has_opaque_quad == false`).
        let mut depthless = Scene::default();
        depthless.insert_primitive(gpui::Quad {
            corner_radii: Corners::all(8.0.into()),
            ..solid_quad(8.0, 8.0, 48.0, 48.0, gpui::green())
        });
        depthless.finish();

        // Depth-attached scene: two overlapping opaque unrounded quads (`has_opaque_quad == true`).
        let mut with_depth = Scene::default();
        with_depth.insert_primitive(solid_quad(0.0, 0.0, 64.0, 64.0, gpui::red()));
        with_depth.insert_primitive(solid_quad(16.0, 16.0, 32.0, 32.0, gpui::blue()));
        with_depth.finish();

        let img1 = renderer.render_scene_to_image(&depthless, size)?;
        assert_eq!(img1.get_pixel(32, 32).0, [0, 128, 0, 255]);

        let img2 = renderer.render_scene_to_image(&with_depth, size)?;
        assert_eq!(img2.get_pixel(4, 4).0, [255, 0, 0, 255]);
        assert_eq!(img2.get_pixel(32, 32).0, [0, 0, 255, 255]);

        let img3 = renderer.render_scene_to_image(&depthless, size)?;
        assert_eq!(img3.get_pixel(32, 32).0, [0, 128, 0, 255]);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn compute_backdrop_blur_matches_render_pass_blur() -> anyhow::Result<()> {
        let mut compute_renderer = WgpuHeadlessRenderer::new()?;
        assert!(
            compute_renderer.core.supports_compute_blur,
            "Linux Vulkan adapter should support compute backdrop blur"
        );
        let mut render_renderer = WgpuHeadlessRenderer::new()?;
        render_renderer.core.supports_compute_blur = false;

        let size = device_size(256, 256);
        for blur_radius in [8.0f32, 16.0, 32.0, 73.5] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0.0, 0.0, 256.0, 256.0, gpui::black()));
            scene.insert_primitive(solid_quad(0.0, 0.0, 128.0, 256.0, gpui::red()));
            scene.insert_primitive(solid_quad(128.0, 0.0, 128.0, 128.0, gpui::blue()));
            scene.insert_primitive(solid_quad(40.0, 40.0, 176.0, 90.0, gpui::white()));
            let blur_bounds = Bounds {
                origin: Point {
                    x: 16.0.into(),
                    y: 16.0.into(),
                },
                size: Size {
                    width: 224.0.into(),
                    height: 96.0.into(),
                },
            };
            scene.insert_primitive(gpui::BackdropBlur {
                order: 0,
                bounds: blur_bounds,
                content_mask: ContentMask {
                    bounds: Bounds {
                        origin: Point {
                            x: 0.0.into(),
                            y: 0.0.into(),
                        },
                        size: Size {
                            width: 256.0.into(),
                            height: 256.0.into(),
                        },
                    },
                },
                corner_radii: Corners::all(20.0.into()),
                blur_radius: blur_radius.into(),
                opacity: 1.0,
            });
            scene.finish();

            let compute_img = compute_renderer.render_scene_to_image(&scene, size)?;
            let render_img = render_renderer.render_scene_to_image(&scene, size)?;
            assert!(
                compute_renderer
                    .core
                    .resources
                    .backdrop_blurs
                    .as_ref()
                    .is_some_and(BackdropBlurs::uses_compute)
            );
            assert!(
                render_renderer
                    .core
                    .resources
                    .backdrop_blurs
                    .as_ref()
                    .is_some_and(|b| !b.uses_compute())
            );

            let max_diff = compute_img
                .as_raw()
                .iter()
                .zip(render_img.as_raw())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 2,
                "blur_radius={blur_radius}: max channel diff {max_diff} > 2"
            );
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cached_shadow_matches_analytic_shadow_and_reuses_tiles() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let size = device_size(512, 512);

        let make_scene = |shape: (f32, f32, f32, f32),
                          radii: Corners<gpui::ScaledPixels>,
                          blur: f32,
                          alpha: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0.0, 0.0, 512.0, 512.0, gpui::white()));
            let full = Bounds {
                origin: Point {
                    x: 0.0.into(),
                    y: 0.0.into(),
                },
                size: Size {
                    width: 512.0.into(),
                    height: 512.0.into(),
                },
            };
            let shape_bounds = Bounds {
                origin: Point {
                    x: shape.0.into(),
                    y: shape.1.into(),
                },
                size: Size {
                    width: shape.2.into(),
                    height: shape.3.into(),
                },
            };
            scene.insert_primitive(gpui::Shadow {
                order: 0,
                blur_radius: blur.into(),
                bounds: shape_bounds.dilate((blur * 3.0).into()),
                corner_radii: radii,
                shape_bounds,
                shape_corner_radii: radii,
                content_mask: ContentMask { bounds: full },
                color: Hsla {
                    h: 0.0,
                    s: 0.0,
                    l: 0.0,
                    a: alpha,
                },
                inset: false.into(),
                pad: 0,
            });
            scene.finish();
            scene
        };

        // Test small card, pill bar (wide X 9-sliced, short Y exact), large 9-sliced card,
        // and sharp/medium/Settings-scale blurs across dark-mode and high alphas.
        let cases = [
            ((120.0, 120.0, 64.0, 64.0), 12.0f32, 4.0f32, 0.5f32),
            ((120.0, 120.0, 140.0, 90.0), 16.0, 14.0, 0.35),
            ((20.0, 180.0, 472.0, 64.0), 22.0, 24.0, 0.18),
            ((40.0, 40.0, 432.0, 432.0), 44.0, 44.625, 0.18),
            ((60.0, 60.0, 392.0, 392.0), 44.0, 44.625, 0.5),
        ];
        for (shape, radius, blur, alpha) in cases {
            let cached_scene = make_scene(shape, Corners::all(radius.into()), blur, alpha);
            // Tiny mismatch in one corner routes through analytic `fs_shadow`.
            let ref_scene = make_scene(
                shape,
                Corners {
                    top_left: radius.into(),
                    top_right: (radius + 1e-4).into(),
                    bottom_right: radius.into(),
                    bottom_left: radius.into(),
                },
                blur,
                alpha,
            );
            let cached_img = renderer.render_scene_to_image(&cached_scene, size)?;
            let ref_img = renderer.render_scene_to_image(&ref_scene, size)?;
            let max_diff = cached_img
                .as_raw()
                .iter()
                .zip(ref_img.as_raw())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 2,
                "shape={shape:?} radius={radius} blur={blur} alpha={alpha}: max diff {max_diff} > 2"
            );
        }

        // Verify 9-slice reuse: two different large card sizes with the same
        // (radius, blur) must share the exact same single atlas tile.
        let count_before = renderer
            .core
            .resources
            .shadow_cache
            .as_ref()
            .expect("shadow cache created")
            .cached_tile_count();
        let big_card = make_scene(
            (30.0, 30.0, 450.0, 410.0),
            Corners::all(44.0.into()),
            44.625,
            0.18,
        );
        let _ = renderer.render_scene_to_image(&big_card, size)?;
        let count_after = renderer
            .core
            .resources
            .shadow_cache
            .as_ref()
            .unwrap()
            .cached_tile_count();
        assert_eq!(
            count_before, count_after,
            "large 9-sliced shadows with same (radius, blur) should reuse one cached tile"
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn hollow_cached_shadow_clips_interior_and_matches_exterior() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let size = device_size(512, 512);
        let full = Bounds {
            origin: Point {
                x: 0.0.into(),
                y: 0.0.into(),
            },
            size: Size {
                width: 512.0.into(),
                height: 512.0.into(),
            },
        };
        let elem_bounds = Bounds {
            origin: Point {
                x: 80.0.into(),
                y: 120.0.into(),
            },
            size: Size {
                width: 352.0.into(),
                height: 240.0.into(),
            },
        };
        // Shadow shifted down 10 px, matching denial-look's vertical offset.
        let shape_bounds = Bounds {
            origin: Point {
                x: 80.0.into(),
                y: 130.0.into(),
            },
            size: elem_bounds.size,
        };
        let blur = 32.0f32;
        let radius = 36.0f32;
        let radii = Corners::all(radius.into());

        // Hollow scene: shadow followed by its casting translucent element quad.
        let mut hollow_scene = Scene::default();
        hollow_scene.insert_primitive(solid_quad(0.0, 0.0, 512.0, 512.0, gpui::white()));
        hollow_scene.insert_primitive(gpui::Shadow {
            order: 0,
            blur_radius: blur.into(),
            bounds: shape_bounds.dilate((blur * 3.0).into()),
            corner_radii: Corners::default(),
            shape_bounds,
            shape_corner_radii: radii,
            content_mask: ContentMask { bounds: full },
            color: Hsla {
                h: 0.0,
                s: 0.0,
                l: 0.0,
                a: 0.4,
            },
            inset: false.into(),
            pad: 0,
        });
        // Transparent fill + thin border so interior stays white if shadow is clipped out.
        hollow_scene.insert_primitive(gpui::Quad {
            order: 0,
            bounds: elem_bounds,
            content_mask: ContentMask { bounds: full },
            background: Hsla {
                h: 0.0,
                s: 0.0,
                l: 1.0,
                a: 0.01,
            }
            .into(),
            border_color: gpui::transparent_black(),
            corner_radii: radii,
            border_widths: Edges::default(),
            border_style: gpui::BorderStyle::Solid,
        });
        hollow_scene.finish();

        // Reference scene without casting quad: renders the unclipped cached shadow.
        let mut unclipped_scene = Scene::default();
        unclipped_scene.insert_primitive(solid_quad(0.0, 0.0, 512.0, 512.0, gpui::white()));
        unclipped_scene.insert_primitive(gpui::Shadow {
            order: 0,
            blur_radius: blur.into(),
            bounds: shape_bounds.dilate((blur * 3.0).into()),
            corner_radii: Corners::default(),
            shape_bounds,
            shape_corner_radii: radii,
            content_mask: ContentMask { bounds: full },
            color: Hsla {
                h: 0.0,
                s: 0.0,
                l: 0.0,
                a: 0.4,
            },
            inset: false.into(),
            pad: 0,
        });
        unclipped_scene.finish();

        let hollow_img = renderer.render_scene_to_image(&hollow_scene, size)?;
        assert_eq!(
            renderer
                .core
                .resources
                .shadow_cache
                .as_ref()
                .expect("shadow cache active")
                .instance_count(),
            4,
            "hollow shadow should emit 4 perimeter strips"
        );
        let unclipped_img = renderer.render_scene_to_image(&unclipped_scene, size)?;

        // Interior of the casting element must remain untouched white (no shadow bleed).
        assert_eq!(hollow_img.get_pixel(256, 240).0, [255, 255, 255, 255]);
        assert_eq!(hollow_img.get_pixel(130, 170).0, [255, 255, 255, 255]);
        assert!(
            unclipped_img.get_pixel(256, 240).0[0] < 180,
            "unclipped reference should be darkened inside"
        );

        // Exterior pixels (outside elem_bounds by >= 2 px) must match unclipped shadow exactly.
        let mut max_ext_diff = 0u8;
        for y in 0..512u32 {
            for x in 0..512u32 {
                let outside = x < 78 || x > 434 || y < 118 || y > 362;
                if outside {
                    let a = hollow_img.get_pixel(x, y).0;
                    let b = unclipped_img.get_pixel(x, y).0;
                    for c in 0..4 {
                        max_ext_diff = max_ext_diff.max(a[c].abs_diff(b[c]));
                    }
                }
            }
        }
        assert!(
            max_ext_diff <= 1,
            "hollow shadow exterior differed from unclipped shadow by {max_ext_diff}"
        );
        Ok(())
    }
}
