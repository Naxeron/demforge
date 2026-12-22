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

    // Exact Valve `materials/dev/halo_add_to_screen.vmt` (`$PIXSHADER "haloaddoutline_ps20"`,
    // `$ALPHA_BLEND_COLOR_OVERLAY 1` -> `ONE, ONE_MINUS_SRC_ALPHA`): crisp 2px outline taking
    // the max of offset taps around the stenciled silhouette. Include cardinal + 1px inner taps
    // alongside the 4 diagonal `(±2, ±2)` taps so 1px-thin dropped weapons never break into dots.
    const vec2 offsets[12] = vec2[12](
        vec2( 2.0,  2.0),
        vec2( 2.0, -2.0),
        vec2(-2.0,  2.0),
        vec2(-2.0, -2.0),
        vec2( 2.0,  0.0),
        vec2(-2.0,  0.0),
        vec2( 0.0,  2.0),
        vec2( 0.0, -2.0),
        vec2( 1.0,  1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2(-1.0, -1.0)
    );

    vec3 best_rgb = vec3(0.0);
    float best_a = 0.0;
    float best_score = 0.0;

    for (int i = 0; i < 12; ++i) {
        vec2 suv = clamp(uv + offsets[i] * step_px, uv_lo, uv_hi);
        vec4 s = textureLod(u_glow_mask, suv, 0.0);
        float smax = max(s.r, max(s.g, s.b));
        // Accept even 1/4-MSAA glowing edges (`s.a >= 0.05`, `smax/s.a > 0.42`) while cleanly
        // rejecting unoccluded cutouts (`rgb == 0, a == 1`) and cutout-dominated MSAA mixes.
        if (s.a > 0.05 && smax > 0.42 * s.a) {
            if (smax > best_score) {
                best_score = smax;
                best_rgb = s.rgb;
                best_a = s.a;
            }
        }
    }

    if (best_a < 0.05) {
        discard;
    }

    // Valve `haloaddoutline_ps2x.fxc` (`ONE, ONE_MINUS_SRC_ALPHA`):
    // `flLuminance = max(r, g, b); result.a = flLuminance;`
    // Un-premultiply color by MSAA coverage before linearizing so thin-prop edges stay vivid.
    vec3 base_srgb = clamp(best_rgb / best_a, 0.0, 1.0);
    float cov = clamp(best_a * pc.params.w, 0.0, 1.0);
    float lum = max(base_srgb.r, max(base_srgb.g, base_srgb.b));
    out_color = vec4(srgb_to_linear(base_srgb) * cov, lum * cov);
}
