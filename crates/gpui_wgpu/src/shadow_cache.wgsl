// Cached drop-shadow renderer: samples a pre-rasterized 9-slice quadrant from
// an R8Unorm atlas with hardware bilinear filtering, and optionally clips to
// the exterior of the casting element's rounded rectangle (CSS box-shadow
// outer-only cutout) so 4 perimeter strips replace a full-interior quad.

struct GlobalParams {
    viewport_size: vec2<f32>,
    path_paint_base: u32,
    path_curve_base: u32,
    depth_scale: f32,
    quad_count: u32,
    premultiplied_alpha: u32,
    disable_opaque_prepass: u32,
}

struct CachedShadowInstance {
    // Tightly clipped strip quad in device pixels: (origin.x, origin.y, size.x, size.y).
    draw_bounds: vec4<f32>,
    // Straight RGBA color (converted from Hsla on CPU).
    color: vec4<f32>,
    // xy = shape center in device pixels, zw = outer_half * inv_step_uv.
    center_and_outer_half_uv: vec4<f32>,
    // xy = atlas uv_min (texel 0 center), zw = atlas uv_max (last texel center).
    uv_min_and_max: vec4<f32>,
    // xy = casting element center, zw = element half-size minus cutout corner radius.
    cutout_center_and_inner: vec4<f32>,
    // x = 1.0 / (step * atlas_size), y = cutout corner radius (< 0 disables cutout).
    step_and_cutout_radius: vec4<f32>,
}

@group(0) @binding(0) var<uniform> globals: GlobalParams;
@group(1) @binding(0) var<storage, read> cached_shadows: array<CachedShadowInstance>;
@group(1) @binding(1) var t_shadow_atlas: texture_2d<f32>;
@group(1) @binding(2) var s_shadow_atlas: sampler;

struct CachedShadowVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) rel_uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    // xy = uv_min + outer_half_uv, zw = uv_min.
    @location(2) @interpolate(flat) uv_base_and_min: vec4<f32>,
    @location(3) @interpolate(flat) uv_max: vec2<f32>,
    @location(4) @interpolate(flat) cutout_center_and_inner: vec4<f32>,
    @location(5) @interpolate(flat) cutout_radius: f32,
}

@vertex
fn vs_cached_shadow(
    @builtin(vertex_index) vertex_id: u32,
    @builtin(instance_index) instance_id: u32,
) -> CachedShadowVarying {
    let unit = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let s = cached_shadows[instance_id];
    let pos = s.draw_bounds.xy + unit * s.draw_bounds.zw;

    var out: CachedShadowVarying;
    out.position = vec4<f32>(
        pos / globals.viewport_size * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0),
        0.0,
        1.0,
    );
    out.rel_uv = (pos - s.center_and_outer_half_uv.xy) * s.step_and_cutout_radius.x;
    out.color = s.color;
    out.uv_base_and_min = vec4<f32>(
        s.uv_min_and_max.xy + s.center_and_outer_half_uv.zw,
        s.uv_min_and_max.xy,
    );
    out.uv_max = s.uv_min_and_max.zw;
    out.cutout_center_and_inner = s.cutout_center_and_inner;
    out.cutout_radius = s.step_and_cutout_radius.y;
    return out;
}

@fragment
fn fs_cached_shadow(input: CachedShadowVarying) -> @location(0) vec4<f32> {
    let uv = clamp(
        input.uv_base_and_min.xy - abs(input.rel_uv),
        input.uv_base_and_min.zw,
        input.uv_max,
    );
    var alpha = textureSampleLevel(t_shadow_atlas, s_shadow_atlas, uv, 0.0).r;
    if (input.cutout_radius >= 0.0) {
        let q = abs(input.position.xy - input.cutout_center_and_inner.xy)
            - input.cutout_center_and_inner.zw;
        let sdf = length(max(q, vec2<f32>(0.0)))
            + min(max(q.x, q.y), 0.0)
            - input.cutout_radius;
        alpha *= saturate(0.5 + sdf);
    }
    let out_alpha = input.color.a * alpha;
    let multiplier = select(1.0, out_alpha, globals.premultiplied_alpha != 0u);
    return vec4<f32>(input.color.rgb * multiplier, out_alpha);
}
