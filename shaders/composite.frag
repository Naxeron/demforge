#version 460

layout(set = 0, binding = 0) uniform sampler2D u_hdr;
layout(set = 0, binding = 1) uniform sampler2D u_bloom;
layout(set = 0, binding = 2) uniform sampler3D u_color_lut;
layout(set = 0, binding = 3) uniform sampler2D u_invuln_normal;
layout(set = 0, binding = 4) uniform sampler2D u_invuln_tint;

layout(push_constant) uniform CompositePush {
    vec4 uv_bounds;     // xy = vp_uv_min, zw = vp_uv_max
    vec4 params;        // x = bloom_strength, y = fallback_exposure, z = color_lut_weight, w = 0
    vec4 overlay;       // x = pov_invuln_overlay (0=none, 1=RED, 2=BLU), y = time_secs, z = tonemap_min, w = tonemap_max
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

// Authentic Source Engine HDR tonemap (`floatcombine_ps2x` linear pass-through up to ~0.86,
// with a smooth photographic highlight shoulder above 0.86 so bright skies stay crisp while explosions never hard-clip!).
vec3 tonemap_source_hdr(vec3 x) {
    vec3 c = max(x, vec3(0.0));
    const float shoulder = 0.86;
    const float knee = 1.0 - shoulder; // 0.14
    vec3 over = max(c - vec3(shoulder), vec3(0.0));
    vec3 rolled = vec3(shoulder) + (over * knee) / (over + vec3(knee));
    return mix(c, rolled, step(vec3(shoulder), c));
}

vec3 linear_to_srgb(vec3 c) {
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}

vec3 srgb_to_linear(vec3 c) {
    return pow(clamp(c, 0.0, 1.0), vec3(2.2));
}

void main() {
    vec2 hdr_uv = mix(pc.uv_bounds.xy, pc.uv_bounds.zw, v_uv);
    vec3 hdr = texture(u_hdr, hdr_uv).rgb;

    // Exact Valve first-person Ubercharge screen overlay (`effects/invuln_overlay_{red,blue}.vmt`,
    // `refract_ps2x.fxc` `$bluramount 1`, `Sine(period=0.81, min=-0.1, max=0.1)`):
    if (pc.overlay.x > 0.5) {
        vec4 n_sample = texture(u_invuln_normal, v_uv);
        float ov_alpha = n_sample.a;
        if (ov_alpha > 0.002) {
            vec2 n_xy = n_sample.xy * 2.0 - 1.0;
            float s01 = sin(6.28318530718 * (max(pc.overlay.y, 0.0) / 0.81)) * 0.5 + 0.5;
            float refr_amt = mix(-0.1, 0.1, s01);
            vec2 vp_size = max(pc.uv_bounds.zw - pc.uv_bounds.xy, vec2(1e-4));
            vec2 refr_vuv = clamp(v_uv + n_xy * (ov_alpha * refr_amt), vec2(0.002), vec2(0.998));
            vec2 refr_uv = mix(pc.uv_bounds.xy, pc.uv_bounds.zw, refr_vuv);
            vec2 bf = vp_size / 512.0;
            vec2 hbf = bf * 0.5;
            vec2 uv_lo = pc.uv_bounds.xy + vec2(0.0005);
            vec2 uv_hi = pc.uv_bounds.zw - vec2(0.0005);
            vec3 refr = texture(u_hdr, clamp(refr_uv - hbf, uv_lo, uv_hi)).rgb * 0.4444444
                      + texture(u_hdr, clamp(refr_uv + vec2(bf.x, -hbf.y), uv_lo, uv_hi)).rgb * 0.2222222
                      + texture(u_hdr, clamp(refr_uv + vec2(-hbf.x, bf.y), uv_lo, uv_hi)).rgb * 0.2222222
                      + texture(u_hdr, clamp(refr_uv + bf, uv_lo, uv_hi)).rgb * 0.1111111;
            // `$refracttint` GammaToLinear: RED `{255 115 15}`, BLU `{55 155 255}`
            vec3 base_tint = (pc.overlay.x > 1.5)
                ? vec3(0.0342, 0.3344, 1.0)
                : vec3(1.0, 0.1726, 0.0019);
            vec3 tint_tex = texture(u_invuln_tint, v_uv).rgb;
            vec3 refr_tint = 2.0 * base_tint * tint_tex;
            hdr = mix(hdr, refr * refr_tint, ov_alpha);
        }
    }

    if (pc.params.x > 0.001) {
        vec3 bloom = texture(u_bloom, clamp(v_uv, vec2(0.002), vec2(0.998))).rgb;
        hdr += bloom * pc.params.x;
    }

    // Authentic Valve Source HDR auto-exposure (`viewpostprocess.cpp` `mat_tonemap_algorithm 1`):
    // sample a fixed 6x4 grid of the Gaussian-blurred HDR luminance field in `u_bloom.a`
    // (24 L0-cached texels shared across every fragment!) and clamp strictly inside
    // `[AutoExposureMin, AutoExposureMax]` (`pc.overlay.zw`).
    float exposure = pc.params.y;
    if (pc.params.x > 0.001 && pc.overlay.w > pc.overlay.z + 1e-4) {
        float top1 = 0.0;
        float top2 = 0.0;
        float lum_sum = 0.0;
        for (int iy = 0; iy < 4; ++iy) {
            float sy = (float(iy) + 0.5) * 0.25;
            for (int ix = 0; ix < 6; ++ix) {
                float sx = (float(ix) + 0.5) * (1.0 / 6.0);
                float l = texture(u_bloom, vec2(sx, sy)).a;
                lum_sum += l;
                if (l > top1) {
                    top2 = top1;
                    top1 = l;
                } else if (l > top2) {
                    top2 = l;
                }
            }
        }
        float p95_lum = max(0.5 * (top1 + top2), 0.01);
        float avg_lum = max(lum_sum * (1.0 / 24.0), 0.004);
        // Valve `mat_tonemap_percent_target = 60%` sRGB (`0.325` linear on raw pixels ≈ `0.42` after
        // 64px Gaussian blur) + `mat_tonemap_min_avglum` floor so dark rooms never under-expose!
        float exp_bright = 0.42 / p95_lum;
        float exp_floor = 0.085 / avg_lum;
        exposure = clamp(max(exp_bright, exp_floor), pc.overlay.z, pc.overlay.w);
    }

    vec3 mapped = tonemap_source_hdr(hdr * exposure);

    // Optional map-authentic `color_correction` 32x32x32 `.raw` 3D LUT (applied in sRGB space like Source!)
    if (pc.params.z > 0.001) {
        vec3 srgb = linear_to_srgb(mapped);
        vec3 lut_uv = (srgb * 31.0 + 0.5) / 32.0;
        vec3 graded_srgb = texture(u_color_lut, lut_uv).rgb;
        mapped = mix(mapped, srgb_to_linear(graded_srgb), pc.params.z);
    }

    out_color = vec4(mapped, 1.0);
}
