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

    const vec2 dirs[8] = vec2[8](
        vec2( 1.0,  0.0),
        vec2(-1.0,  0.0),
        vec2( 0.0,  1.0),
        vec2( 0.0, -1.0),
        vec2( 0.70710678,  0.70710678),
        vec2(-0.70710678,  0.70710678),
        vec2( 0.70710678, -0.70710678),
        vec2(-0.70710678, -0.70710678)
    );

    vec3 col_acc = vec3(0.0);
    float w_acc = 0.0;
    float total_kw = 0.0;

    // Smooth 4-ring 32-tap 2D Gaussian halo reproducing Valve's `_rt_SmallFB0 -> _rt_SmallFB1`
    // quarter-res separable Gaussian blur (`glow_outline_effect.cpp` `halo_add_to_screen`):
    // Pure Gaussian weighting (no `max_cov` step dilation!) gives TF2's delicate, feathered
    // pure-team-color rim that never clips to harsh white-pink or white-cyan!
    const float radii[4] = float[4](0.95, 1.95, 3.10, 4.35);
    const float weights[4] = float[4](0.86, 0.54, 0.25, 0.09);

    for (int r = 0; r < 4; ++r) {
        float rad = radii[r];
        float rw = weights[r];
        total_kw += rw * 8.0;
        for (int i = 0; i < 8; ++i) {
            vec2 suv = clamp(uv + dirs[i] * (step_px * rad), uv_lo, uv_hi);
            vec4 s = textureLod(u_glow_mask, suv, 0.0);
            // Only true glowing silhouettes (`rgb > 0.05`) emit halo; viewmodel/unoccluded cutouts (`rgb == 0`) are ignored.
            if (max(s.r, max(s.g, s.b)) > 0.05 && s.a > 0.12) {
                vec3 straight = s.rgb / max(s.a, 0.25);
                col_acc += straight * (s.a * rw);
                w_acc += s.a * rw;
            }
        }
    }

    if (w_acc < 0.001) {
        discard;
    }

    vec3 glow_srgb = clamp(col_acc / w_acc, 0.0, 1.0);
    float cov = clamp(w_acc / max(total_kw * 0.48, 1e-4), 0.0, 1.0);
    float halo = pow(cov, 0.85) * pc.params.w;
    vec3 glow_lin = srgb_to_linear(glow_srgb) * halo;
    out_color = vec4(glow_lin, 0.0);
}
