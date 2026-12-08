// Fused separable horizontal + vertical Gaussian blur in workgroup shared
// memory, reading packed f16 downsampled texels and writing directly to the
// Rgba16Float output storage texture. Supports radius 0..=8 with 9 KB shared
// memory per 16x8 output tile.

struct ComputeGaussParams {
    out_size: vec2<u32>,
    radius: u32,
    buf_offset: u32,
    // Normalized discrete Gaussian weights w[0..=8], packed into 3 vec4s.
    weights: array<vec4<f32>, 3>,
}

@group(0) @binding(0) var<uniform> gauss_params: ComputeGaussParams;
@group(0) @binding(1) var<storage, read> down_in: array<vec2<u32>>;
@group(0) @binding(2) var t_out: texture_storage_2d<rgba16float, write>;

// 32x24 padded input tile (16+16 by 8+16) = 768 packed f16 texels (6 KB).
var<workgroup> smem_in: array<vec2<u32>, 768>;
// 16x24 horizontally blurred tile = 384 packed f16 texels (3 KB).
var<workgroup> smem_h: array<vec2<u32>, 384>;

fn pack_rgba16f(v: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}

fn unpack_rgba16f(p: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn gauss_weight(k: u32) -> f32 {
    let v = gauss_params.weights[k >> 2u];
    switch (k & 3u) {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

@compute @workgroup_size(16, 8, 1)
fn cs_gaussian_hv(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.y * 16u + lid.x;
    let out_w = i32(gauss_params.out_size.x);
    let out_h = i32(gauss_params.out_size.y);
    let base_x = i32(wg_id.x * 16u) - 8;
    let base_y = i32(wg_id.y * 8u) - 8;

    // Load 32x24 padded tile from L2-cached storage buffer into shared memory.
    for (var i = tid; i < 768u; i += 128u) {
        let sx = i32(i & 31u);
        let sy = i32(i >> 5u);
        let gx = clamp(base_x + sx, 0, out_w - 1);
        let gy = clamp(base_y + sy, 0, out_h - 1);
        let idx = gauss_params.buf_offset + u32(gy) * gauss_params.out_size.x + u32(gx);
        smem_in[i] = down_in[idx];
    }
    workgroupBarrier();

    // Horizontal Gaussian pass: 32x24 -> 16x24.
    let w0 = gauss_weight(0u);
    let radius = gauss_params.radius;
    for (var i = tid; i < 384u; i += 128u) {
        let hx = i & 15u;
        let hy = i >> 4u;
        let center = hy * 32u + hx + 8u;
        var acc = unpack_rgba16f(smem_in[center]) * w0;
        for (var k = 1u; k <= radius; k += 1u) {
            let w = gauss_weight(k);
            acc += (unpack_rgba16f(smem_in[center - k]) + unpack_rgba16f(smem_in[center + k])) * w;
        }
        smem_h[i] = pack_rgba16f(acc);
    }
    workgroupBarrier();

    // Vertical Gaussian pass: 16x24 -> 16x8 output tile.
    let ox = wg_id.x * 16u + lid.x;
    let oy = wg_id.y * 8u + lid.y;
    if (ox < gauss_params.out_size.x && oy < gauss_params.out_size.y) {
        let center = (lid.y + 8u) * 16u + lid.x;
        var acc = unpack_rgba16f(smem_h[center]) * w0;
        for (var k = 1u; k <= radius; k += 1u) {
            let w = gauss_weight(k);
            acc += (unpack_rgba16f(smem_h[center - k * 16u])
                + unpack_rgba16f(smem_h[center + k * 16u])) * w;
        }
        textureStore(t_out, vec2<i32>(i32(ox), i32(oy)), acc);
    }
}
