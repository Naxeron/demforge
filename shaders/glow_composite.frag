#version 460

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
    // `$linearwrite 1`): crisp ~2px vivid team-colored border with a soft 2nd-pixel outer feather,
    // high opacity (`cov` up to ~0.94) so RED stays vivid over snow/sandstone and BLU stays sky-blue
    // over warm barn walls, while suppressing subpixel MSAA noise specks on unoccluded cutouts.
    const vec2 offsets[16] = vec2[16](
        // Inner ring (1.0..1.4px): crisp core outline
        vec2( 1.0,  0.0),
        vec2(-1.0,  0.0),
        vec2( 0.0,  1.0),
        vec2( 0.0, -1.0),
        vec2( 1.0,  1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2(-1.0, -1.0),
        // Outer ring (2.0..2.5px): soft blurred feather matching `_rt_SmallFB1`
        vec2( 2.0,  0.0),
        vec2(-2.0,  0.0),
        vec2( 0.0,  2.0),
        vec2( 0.0, -2.0),
        vec2( 1.8,  1.8),
        vec2( 1.8, -1.8),
        vec2(-1.8,  1.8),
        vec2(-1.8, -1.8)
    );
    const float weights[16] = float[16](
        1.0, 1.0, 1.0, 1.0,
        0.85, 0.85, 0.85, 0.85,
        0.65, 0.65, 0.65, 0.65,
        0.50, 0.50, 0.50, 0.50
    );

    vec3 acc_rgb = vec3(0.0);
    float acc_w = 0.0;
    float inner_w = 0.0;
    float outer_w = 0.0;

    for (int i = 0; i < 16; ++i) {
        vec2 suv = clamp(uv + offsets[i] * step_px, uv_lo, uv_hi);
        vec4 s = textureLod(u_glow_mask, suv, 0.0);
        float w = weights[i];
        float smax = max(s.r, max(s.g, s.b));
        // Reject unoccluded cutouts (`rgb == 0, a == 1`) and cutout-dominated MSAA mixes.
        if (s.a > 0.12 && smax > 0.45 * s.a) {
            vec3 col_unpremul = clamp(s.rgb / s.a, 0.0, 1.0);
            float contrib = s.a * w;
            acc_rgb += col_unpremul * contrib;
            acc_w += contrib;
            if (i < 8) {
                inner_w += contrib;
            } else {
                outer_w += contrib;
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
