#version 460
#extension GL_KHR_shader_subgroup_vote : require

layout(set = 0, binding = 0) uniform sampler2D u_glow_mask;

layout(push_constant) uniform GlowCompositePush {
    vec4 uv_bounds;  // xy = vp_uv_min, zw = vp_uv_max
    vec4 params;     // xy = inv_fb_size, z = radius_scale, w = intensity
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

vec3 srgb_to_linear(vec3 c) {
    return pow(clamp(c, 0.0, 1.0), vec3(2.2));
}

void main() {
    vec2 uv = mix(pc.uv_bounds.xy, pc.uv_bounds.zw, v_uv);
    vec4 center = textureLod(u_glow_mask, uv, 0.0);
    // Cut out BOTH glowing entity interiors (`a = 1.0`) AND the first-person viewmodel (`a = 0.4`)!
    if (center.a > 0.25) {
        discard;
    }

    vec2 step_px = pc.params.xy * pc.params.z;
    vec2 uv_lo = pc.uv_bounds.xy + pc.params.xy * 0.5;
    vec2 uv_hi = pc.uv_bounds.zw - pc.params.xy * 0.5;

    // Match Valve `CGlowObjectManager::ApplyEntityGlowEffects` (`glow_outline_effect.cpp` ->
    // 1/4-res Gaussian-blurred `_rt_SmallFB1` + `dev/halo_add_to_screen` `$ALPHA_BLEND_COLOR_OVERLAY`
    // `$linearwrite 1`): crisp ~2px vivid team-colored border with a soft 2nd-pixel outer feather.
    // Because `glow_mask.frag` writes premultiplied `rgb <= a` (all in `[0,1]`), `clamp(s.rgb/s.a, 0, 1) * (s.a * w)`
    // simplifies algebraically to `s.rgb * w` (eliminating 16 `v_rcp_f32` divisions per pixel!).
    const vec2 offsets[16] = vec2[16](
        vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
        vec2( 1.0,  1.0), vec2( 1.0, -1.0), vec2(-1.0,  1.0), vec2(-1.0, -1.0),
        vec2( 2.0,  0.0), vec2(-2.0,  0.0), vec2( 0.0,  2.0), vec2( 0.0, -2.0),
        vec2( 1.8,  1.8), vec2( 1.8, -1.8), vec2(-1.8,  1.8), vec2(-1.8, -1.8)
    );
    const float ring_w[4] = float[4](1.0, 0.85, 0.65, 0.50);

    vec3 acc_rgb = vec3(0.0);
    float acc_w = 0.0;
    float inner_w = 0.0;
    float outer_w = 0.0;

    for (int g = 0; g < 4; ++g) {
        int b = g * 4;
        vec4 s0 = textureLod(u_glow_mask, clamp(uv + offsets[b    ] * step_px, uv_lo, uv_hi), 0.0);
        vec4 s1 = textureLod(u_glow_mask, clamp(uv + offsets[b + 1] * step_px, uv_lo, uv_hi), 0.0);
        vec4 s2 = textureLod(u_glow_mask, clamp(uv + offsets[b + 2] * step_px, uv_lo, uv_hi), 0.0);
        vec4 s3 = textureLod(u_glow_mask, clamp(uv + offsets[b + 3] * step_px, uv_lo, uv_hi), 0.0);
        if (subgroupAny(max(max(s0.a, s1.a), max(s2.a, s3.a)) > 0.12)) {
            float w = ring_w[g];
            vec4 taps[4] = vec4[4](s0, s1, s2, s3);
            float g_w = 0.0;
            for (int k = 0; k < 4; ++k) {
                vec4 s = taps[k];
                float smax = max(s.r, max(s.g, s.b));
                if (s.a > 0.12 && smax > 0.45 * s.a) {
                    acc_rgb += s.rgb * w;
                    float contrib = s.a * w;
                    acc_w += contrib;
                    g_w += contrib;
                }
            }
            if (g < 2) {
                inner_w += g_w;
            } else {
                outer_w += g_w;
            }
        }
    }

    if (acc_w < 0.45) {
        discard;
    }

    vec3 base_srgb = clamp(acc_rgb / acc_w, 0.0, 1.0);
    float core = smoothstep(0.25, 1.55, inner_w);
    float halo = smoothstep(0.30, 1.85, outer_w);
    float cov = clamp(max(core * 0.94, halo * 0.52) * pc.params.w, 0.0, 0.96);
    out_color = vec4(srgb_to_linear(base_srgb) * cov, cov);
}
