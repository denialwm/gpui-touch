//! Backdrop blurs: what the frame holds under a rounded rectangle, halved a
//! few times, blurred with a separable Gaussian at the smallest size and put
//! back. The frame must be sampleable; the main pass breaks around each
//! group of blurs, as it does around paths.

use crate::shader_modules::{self, ShaderModules};
use bytemuck::{Pod, Zeroable};
use gpui::BackdropBlur;
use std::num::NonZeroU64;

/// The blurred texture is at most this many halvings below the frame.
const MAX_LEVELS: usize = 4;
/// Half floats keep dark gradients from banding once blurred.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Pooled textures grow in these steps, so a blur that moves or resizes
/// every frame does not reallocate every frame.
const POOL_STEP: u32 = 64;

/// Must match `BlurPass` in backdrop_blur.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlurPass {
    uv_origin: [f32; 2],
    uv_scale: [f32; 2],
    min_uv: [f32; 2],
    max_uv: [f32; 2],
    step_uv: [f32; 2],
    viewport_size: [f32; 2],
    center_weight: f32,
    tap_count: u32,
    _pad: [u32; 2],
    taps: [[f32; 4]; 4],
}

const _: () = assert!(std::mem::size_of::<BlurPass>() == 128);

/// Precomputes normalized center weight and paired bilinear Gaussian taps
/// (offset, weight) out to two standard deviations, halving texture fetches
/// and removing per-pixel `exp()` calls from `fs_gaussian`.
fn gaussian_taps(sigma: f32) -> (f32, u32, [[f32; 4]; 4]) {
    if !(sigma > 0.0) {
        return (1.0, 0, [[0.0; 4]; 4]);
    }
    let reach = ((sigma * 2.0).ceil() as usize).min(16);
    let inv_2s2 = -0.5 / (sigma * sigma);
    let mut raw = [(0.0f32, 0.0f32); 16];
    let mut total = 1.0f32;
    for i in 1..=reach {
        let d = i as f32;
        let w = (inv_2s2 * d * d).exp();
        raw[i - 1] = (d, w);
        total += w * 2.0;
    }
    let inv_total = 1.0 / total;
    let mut taps = [[0.0f32; 4]; 4];
    let mut pair_idx = 0usize;
    let mut idx = 0usize;
    while idx < reach {
        let (d1, w1) = raw[idx];
        let (offset, weight) = if idx + 1 < reach {
            let (d2, w2) = raw[idx + 1];
            let w = w1 + w2;
            idx += 2;
            ((d1 * w1 + d2 * w2) / w, w * inv_total)
        } else {
            idx += 1;
            (d1, w1 * inv_total)
        };
        let slot = pair_idx / 2;
        if pair_idx % 2 == 0 {
            taps[slot][0] = offset;
            taps[slot][1] = weight;
        } else {
            taps[slot][2] = offset;
            taps[slot][3] = weight;
        }
        pair_idx += 1;
    }
    (inv_total, pair_idx.div_ceil(2) as u32, taps)
}

/// Must match `Composite` in backdrop_composite.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Composite {
    viewport_size: [f32; 2],
    origin: [f32; 2],
    min_texel: [f32; 2],
    max_texel: [f32; 2],
    texel_size: [f32; 2],
    scale: f32,
    opacity: f32,
    bounds_origin: [f32; 2],
    bounds_size: [f32; 2],
    draw_origin: [f32; 2],
    draw_size: [f32; 2],
    corner_radii: [f32; 4],
}

struct PooledTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl PooledTexture {
    /// A texture of at least `width` by `height`, kept in `slot`.
    fn fit<'a>(
        slot: &'a mut Option<PooledTexture>,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> &'a PooledTexture {
        let fits = slot.as_ref().is_some_and(|pooled| {
            pooled.texture.width() >= width && pooled.texture.height() >= height
        });
        if !fits {
            let (old_width, old_height) = slot.as_ref().map_or((0, 0), |pooled| {
                (pooled.texture.width(), pooled.texture.height())
            });
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("backdrop_blur_texture"),
                size: wgpu::Extent3d {
                    width: width.max(old_width).next_multiple_of(POOL_STEP),
                    height: height.max(old_height).next_multiple_of(POOL_STEP),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            *slot = Some(PooledTexture { texture, view });
        }
        slot.as_ref().expect("the slot was just filled")
    }
}

/// Uniform bytes one blur takes: up to two box-downsample passes and two
/// Gaussian passes, then the composite, each record starting on `alignment`.
fn bytes_per_blur(alignment: u64) -> u64 {
    let record = |size: usize| (size as u64).next_multiple_of(alignment);
    4 * record(std::mem::size_of::<BlurPass>()) + record(std::mem::size_of::<Composite>())
}

fn texel_size(texture: &wgpu::Texture) -> [f32; 2] {
    [1.0 / texture.width() as f32, 1.0 / texture.height() as f32]
}

/// The textures of one blur in a group: at most two downsample targets (one
/// for levels 1..=3, two 4x steps for level 4) and one for the Gaussian's
/// first direction.
#[derive(Default)]
struct Slot {
    levels: [Option<PooledTexture>; 2],
    scratch: Option<PooledTexture>,
}

/// A blur ready under the frame, put back once the main pass resumes.
pub(super) struct Blurred(wgpu::BindGroup);

/// Bound frame texture ready for an in-pass `fs_copy` blit into the scoped
/// overlay target.
pub(super) struct FrameCopy(wgpu::BindGroup);

pub(super) struct BackdropBlurs {
    layout: wgpu::BindGroupLayout,
    down: wgpu::RenderPipeline,
    gaussian: wgpu::RenderPipeline,
    copy: wgpu::RenderPipeline,
    clear: wgpu::RenderPipeline,
    add: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    uniforms: wgpu::Buffer,
    alignment: u64,
    /// This frame's uniform records, written before it is submitted.
    staged: Vec<u8>,
    slots: Vec<Slot>,
}

impl BackdropBlurs {
    pub(super) fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("backdrop_blur_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("backdrop_blur_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let passes = ShaderModules::new(
            device,
            "backdrop_blur_shaders",
            include_str!("../backdrop_blur.wgsl"),
            shader_modules::BACKDROP_BLUR,
        );
        let composite = ShaderModules::new(
            device,
            "backdrop_composite_shaders",
            include_str!("../backdrop_composite.wgsl"),
            shader_modules::BACKDROP_COMPOSITE,
        );

        let pipeline = |name: &str,
                        modules: &ShaderModules,
                        vs_entry: &str,
                        fs_entry: &str,
                        format: wgpu::TextureFormat,
                        blend: Option<wgpu::BlendComponent>,
                        topology: wgpu::PrimitiveTopology,
                        depth_stencil: Option<wgpu::DepthStencilState>| {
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
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: blend.map(|component| wgpu::BlendState {
                            color: component,
                            alpha: component,
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let triangles = wgpu::PrimitiveTopology::TriangleList;
        let strip = wgpu::PrimitiveTopology::TriangleStrip;
        let down = pipeline(
            "backdrop_blur_down",
            &passes,
            "vs_fullscreen",
            "fs_down",
            FORMAT,
            None,
            triangles,
            None,
        );
        let gaussian = pipeline(
            "backdrop_blur_gaussian",
            &passes,
            "vs_fullscreen",
            "fs_gaussian",
            FORMAT,
            None,
            triangles,
            None,
        );
        // Composite inside the resumed main pass so the frame does not pay for
        // an extra full-target LOAD/STORE render pass just to drop depth.
        let main_pass_depth = || {
            Some(wgpu::DepthStencilState {
                format: super::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            })
        };
        let copy = pipeline(
            "backdrop_blur_copy",
            &passes,
            "vs_fullscreen",
            "fs_copy",
            surface_format,
            None,
            triangles,
            main_pass_depth(),
        );
        // The frame keeps what the blur does not cover...
        let clear = pipeline(
            "backdrop_blur_clear",
            &composite,
            "vs_composite",
            "fs_composite_clear",
            surface_format,
            Some(wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            }),
            strip,
            main_pass_depth(),
        );
        // ...and takes the blur where it does.
        let add = pipeline(
            "backdrop_blur_add",
            &composite,
            "vs_composite",
            "fs_composite_add",
            surface_format,
            Some(wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            }),
            strip,
            main_pass_depth(),
        );

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("backdrop_blur_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment);

        Self {
            layout,
            down,
            gaussian,
            copy,
            clear,
            add,
            sampler,
            uniforms: Self::create_uniforms(device, bytes_per_blur(alignment) * 4),
            alignment,
            staged: Vec::new(),
            slots: Vec::new(),
        }
    }

    fn create_uniforms(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("backdrop_blur_uniforms"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Makes room for the uniform records of `count` blurs plus one optional
    /// scoped-overlay frame copy.
    pub(super) fn begin_frame(&mut self, device: &wgpu::Device, count: usize) {
        self.staged.clear();
        let copy_bytes = (std::mem::size_of::<BlurPass>() as u64).next_multiple_of(self.alignment);
        let needed = count as u64 * bytes_per_blur(self.alignment) + copy_bytes;
        if self.uniforms.size() < needed {
            self.uniforms = Self::create_uniforms(device, needed.next_power_of_two());
        }
    }

    /// Writes this frame's uniform records; call before submitting it.
    pub(super) fn finish_frame(&mut self, queue: &wgpu::Queue) {
        if !self.staged.is_empty() {
            queue.write_buffer(&self.uniforms, 0, &self.staged);
            self.staged.clear();
        }
    }

    fn push<T: Pod>(&mut self, record: &T) -> u64 {
        let offset = self.staged.len() as u64;
        self.staged.extend_from_slice(bytemuck::bytes_of(record));
        self.staged.resize(
            self.staged.len().next_multiple_of(self.alignment as usize),
            0,
        );
        debug_assert!(self.staged.len() as u64 <= self.uniforms.size());
        offset
    }

    fn bind_group<T>(
        &self,
        device: &wgpu::Device,
        offset: u64,
        source: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("backdrop_blur_bind_group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.uniforms,
                        offset,
                        size: NonZeroU64::new(std::mem::size_of::<T>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        down: bool,
        record: BlurPass,
        source: &wgpu::TextureView,
        target: &wgpu::TextureView,
        (width, height): (u32, u32),
    ) {
        let offset = self.push(&record);
        let bind_group = self.bind_group::<BlurPass>(device, offset, source);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("backdrop_blur_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    // The fullscreen pass writes every pixel in `(0..width, 0..height)`,
                    // and later passes clamp reads to `(0.5..width-0.5, 0.5..height-0.5)`.
                    // SAFETY: all sampled pixels in the target are overwritten before read.
                    load: wgpu::LoadOp::DontCare(unsafe { wgpu::LoadOpDontCare::enabled() }),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, width, height);
        pass.set_pipeline(if down { &self.down } else { &self.gaussian });
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Blurs what `frame` holds under each of `blurs`, which must not
    /// overlap one another: one order of the scene. `composite_viewport` is
    /// the size of the target attachment the composite pass draws into.
    pub(super) fn blur(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::Texture,
        blurs: &[BackdropBlur],
        composite_viewport: [f32; 2],
    ) -> Vec<Blurred> {
        let frame_size = [frame.width() as f32, frame.height() as f32];
        let frame_view = frame.create_view(&wgpu::TextureViewDescriptor::default());
        let mut slots = std::mem::take(&mut self.slots);
        slots.resize_with(slots.len().max(blurs.len()), Slot::default);

        let mut blurred = Vec::with_capacity(blurs.len());
        for (blur, slot) in blurs.iter().zip(&mut slots) {
            let shown = blur.bounds.intersect(&blur.content_mask.bounds);
            if shown.is_empty() || blur.opacity <= 0.0 {
                continue;
            }
            // The Gaussian reaches two standard deviations: the radius.
            let reach = blur.blur_radius.0;
            let sigma = reach / 2.0;
            let left = (shown.origin.x.0 - reach).floor().max(0.0);
            let top = (shown.origin.y.0 - reach).floor().max(0.0);
            let right = (shown.right().0 + reach).ceil().min(frame_size[0]);
            let bottom = (shown.bottom().0 + reach).ceil().min(frame_size[1]);
            if right <= left || bottom <= top {
                continue;
            }
            // Halve until the Gaussian left is a few texels wide.
            let levels = (sigma / 2.0).log2().floor().clamp(1.0, MAX_LEVELS as f32) as usize;

            // Collapse sequential 2x halvings into direct box downsamples:
            // levels 1 -> 2x (1 pass), 2 -> 4x (1 pass), 3 -> 8x (1 pass),
            // 4 -> 4x then 4x (2 passes).
            let steps: &[(u32, u32)] = match levels {
                1 => &[(2, 0)],
                2 => &[(4, 2)],
                3 => &[(8, 4)],
                _ => &[(4, 2), (4, 2)],
            };

            let mut size = ((right - left) as u32, (bottom - top) as u32);
            let mut source = frame_view.clone();
            let mut src_origin = [left, top];
            let mut src_min_texel = [0.5f32, 0.5f32];
            let mut src_max_texel = [frame_size[0] - 0.5, frame_size[1] - 0.5];
            let mut src_texel_size = texel_size(frame);
            for (&(factor, tap_count), level) in steps.iter().zip(&mut slot.levels[..steps.len()]) {
                size = (size.0.div_ceil(factor), size.1.div_ceil(factor));
                let target = PooledTexture::fit(level, device, size.0, size.1);
                let f = factor as f32;
                let record = BlurPass {
                    uv_origin: [
                        src_origin[0] * src_texel_size[0],
                        src_origin[1] * src_texel_size[1],
                    ],
                    uv_scale: [f * src_texel_size[0], f * src_texel_size[1]],
                    min_uv: [
                        src_min_texel[0] * src_texel_size[0],
                        src_min_texel[1] * src_texel_size[1],
                    ],
                    max_uv: [
                        src_max_texel[0] * src_texel_size[0],
                        src_max_texel[1] * src_texel_size[1],
                    ],
                    step_uv: src_texel_size,
                    viewport_size: [size.0 as f32, size.1 as f32],
                    center_weight: 0.0,
                    tap_count,
                    _pad: [0; 2],
                    taps: [[0.0; 4]; 4],
                };
                self.run(device, encoder, true, record, &source, &target.view, size);
                source = target.view.clone();
                src_origin = [0.0, 0.0];
                src_min_texel = [0.5, 0.5];
                src_max_texel = [size.0 as f32 - 0.5, size.1 as f32 - 0.5];
                src_texel_size = texel_size(&target.texture);
            }
            let smallest = slot.levels[steps.len() - 1]
                .as_ref()
                .expect("every downsample step has its texture");
            let scratch = PooledTexture::fit(&mut slot.scratch, device, size.0, size.1);
            let shrink = (1u32 << levels) as f32;
            let (center_weight, tap_count, taps) = gaussian_taps(sigma / shrink);
            let across = BlurPass {
                uv_origin: [0.0, 0.0],
                uv_scale: src_texel_size,
                min_uv: [
                    src_min_texel[0] * src_texel_size[0],
                    src_min_texel[1] * src_texel_size[1],
                ],
                max_uv: [
                    src_max_texel[0] * src_texel_size[0],
                    src_max_texel[1] * src_texel_size[1],
                ],
                step_uv: [src_texel_size[0], 0.0],
                viewport_size: [size.0 as f32, size.1 as f32],
                center_weight,
                tap_count,
                _pad: [0; 2],
                taps,
            };
            self.run(device, encoder, false, across, &source, &scratch.view, size);
            let scratch_texel_size = texel_size(&scratch.texture);
            let down = BlurPass {
                uv_origin: [0.0, 0.0],
                uv_scale: scratch_texel_size,
                min_uv: [
                    src_min_texel[0] * scratch_texel_size[0],
                    src_min_texel[1] * scratch_texel_size[1],
                ],
                max_uv: [
                    src_max_texel[0] * scratch_texel_size[0],
                    src_max_texel[1] * scratch_texel_size[1],
                ],
                step_uv: [0.0, scratch_texel_size[1]],
                viewport_size: [size.0 as f32, size.1 as f32],
                center_weight,
                tap_count,
                _pad: [0; 2],
                taps,
            };
            self.run(
                device,
                encoder,
                false,
                down,
                &scratch.view,
                &smallest.view,
                size,
            );

            let radii = blur.corner_radii;
            let offset = self.push(&Composite {
                viewport_size: composite_viewport,
                origin: [left, top],
                min_texel: src_min_texel,
                max_texel: src_max_texel,
                texel_size: src_texel_size,
                scale: 1.0 / shrink,
                opacity: blur.opacity,
                bounds_origin: [blur.bounds.origin.x.0, blur.bounds.origin.y.0],
                bounds_size: [blur.bounds.size.width.0, blur.bounds.size.height.0],
                draw_origin: [shown.origin.x.0, shown.origin.y.0],
                draw_size: [shown.size.width.0, shown.size.height.0],
                corner_radii: [
                    radii.top_left.0,
                    radii.top_right.0,
                    radii.bottom_right.0,
                    radii.bottom_left.0,
                ],
            });
            blurred.push(Blurred(self.bind_group::<Composite>(
                device,
                offset,
                &smallest.view,
            )));
        }

        self.slots = slots;
        blurred
    }

    /// Prepares a bind group that copies `(0..viewport)` from `frame` into
    /// the scoped overlay pass via `copy_frame` under `LoadOp::DontCare`.
    pub(super) fn prepare_copy(
        &mut self,
        device: &wgpu::Device,
        frame: &wgpu::Texture,
        viewport: [f32; 2],
    ) -> FrameCopy {
        let frame_view = frame.create_view(&wgpu::TextureViewDescriptor::default());
        let record = BlurPass {
            uv_origin: [0.0, 0.0],
            uv_scale: [0.0, 0.0],
            min_uv: [0.0, 0.0],
            max_uv: [0.0, 0.0],
            step_uv: [0.0, 0.0],
            viewport_size: viewport,
            center_weight: 0.0,
            tap_count: 0,
            _pad: [0; 2],
            taps: [[0.0; 4]; 4],
        };
        let offset = self.push(&record);
        FrameCopy(self.bind_group::<BlurPass>(device, offset, &frame_view))
    }

    /// Blits the top-left overlay region from `frame` into the current render
    /// pass, replacing `copy_texture_to_texture` + `LoadOp::Load`.
    pub(super) fn copy_frame(&self, copy: &FrameCopy, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.copy);
        pass.set_bind_group(0, &copy.0, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Puts `blurred` back into the frame the main pass draws to.
    pub(super) fn composite(&self, blurred: &[Blurred], pass: &mut wgpu::RenderPass<'_>) {
        for Blurred(bind_group) in blurred {
            pass.set_bind_group(0, bind_group, &[]);
            pass.set_pipeline(&self.clear);
            pass.draw(0..4, 0..1);
            pass.set_pipeline(&self.add);
            pass.draw(0..4, 0..1);
        }
    }
}
