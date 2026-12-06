// Backdrop blur: what the frame holds under a rectangle, halved a few times,
// blurred with a separable Gaussian at the smallest size and put back inside
// the rounded rectangle.

struct BlurPass {
    // Vertex shader maps pass pixel coordinates to source UVs:
    // uv = uv_origin + pos * uv_scale.
    uv_origin: vec2<f32>,
    uv_scale: vec2<f32>,
    // Reads are clamped to these UVs, so nothing past the used part of a
    // pooled texture leaks in.
    min_uv: vec2<f32>,
    max_uv: vec2<f32>,
    // Texel step in UV space: source texel size for downsampling, or
    // direction * source texel size for separable Gaussian passes.
    step_uv: vec2<f32>,
    viewport_size: vec2<f32>,
    center_weight: f32,
    tap_count: u32,
    _pad0: u32,
    _pad1: u32,
    // Up to 8 precomputed paired bilinear taps, packed 2 per vec4:
    // (offset0, weight0, offset1, weight1).
    taps: array<vec4<f32>, 4>,
}

@group(0) @binding(0) var<uniform> blur_pass: BlurPass;
@group(0) @binding(1) var t_source: texture_2d<f32>;
@group(0) @binding(2) var s_source: sampler;

struct BlurVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vertex_id: u32) -> BlurVarying {
    let unit = vec2<f32>(f32((vertex_id << 1u) & 2u), f32(vertex_id & 2u));
    var out: BlurVarying;
    out.position = vec4<f32>(unit * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    out.uv = blur_pass.uv_origin + (unit * blur_pass.viewport_size) * blur_pass.uv_scale;
    return out;
}

fn read(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(t_source, s_source, clamp(uv, blur_pass.min_uv, blur_pass.max_uv), 0.0);
}

// Halves: each destination pixel covers 2x2 source texels. Five bilinear
// reads (dual Kawase) weigh a 4x4 neighbourhood, which keeps content that
// scrolls under a still rectangle from shimmering.
@fragment
fn fs_down(input: BlurVarying) -> @location(0) vec4<f32> {
    let d = blur_pass.step_uv;
    let sum = read(input.uv) * 4.0
        + read(input.uv + vec2<f32>(-d.x, -d.y))
        + read(input.uv + vec2<f32>(d.x, -d.y))
        + read(input.uv + vec2<f32>(-d.x, d.y))
        + read(input.uv + vec2<f32>(d.x, d.y));
    return sum * 0.125;
}

// One direction of the Gaussian, using CPU-precomputed paired bilinear taps
// out to two standard deviations (zero exp() in fragment, half the fetches).
@fragment
fn fs_gaussian(input: BlurVarying) -> @location(0) vec4<f32> {
    let uv = input.uv;
    let dir = blur_pass.step_uv;
    var sum = read(uv) * blur_pass.center_weight;
    let count = blur_pass.tap_count;
    for (var i = 0u; i < count; i += 1u) {
        let tap = blur_pass.taps[i];
        let step0 = dir * tap.x;
        sum += (read(uv + step0) + read(uv - step0)) * tap.y;
        if (tap.w > 0.0) {
            let step1 = dir * tap.z;
            sum += (read(uv + step1) + read(uv - step1)) * tap.w;
        }
    }
    return sum;
}
