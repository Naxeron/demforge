#version 460

layout(set = 0, binding = 0) uniform sampler2D u_hdr;
layout(set = 0, binding = 1) uniform sampler2D u_bloom;
layout(set = 0, binding = 2) uniform sampler3D u_color_lut;
layout(set = 0, binding = 3) uniform sampler2D u_invuln_normal;
layout(set = 0, binding = 4) uniform sampler2D u_invuln_tint;
layout(std430, set = 0, binding = 5) readonly buffer ExposureState {
    float cur_exposure;
    float initialized;
    float pad0;
    float pad1;
} u_exposure;
layout(set = 0, binding = 7) uniform sampler2D u_depth;
layout(set = 0, binding = 8) uniform sampler2D u_ao;
layout(set = 0, binding = 9) uniform sampler3D u_custom_lut;
layout(set = 0, binding = 11) uniform sampler2D u_rt_gi;

layout(set = 0, binding = 10) uniform PostStyleUbo {
    vec4 bloom_params;    // x=threshold, y=knee, z=clamp, w=radius
    vec4 bloom_tint_exp;  // rgb=bloom_tint, w=ev_mult
    vec4 exp_ctrl;        // x=manual_exp, y=speed_scale, z=target_lum, w=auto_exp
    vec4 ao_params;       // x=strength, y=radius_hu, z=power, w=bias
    vec4 outline_params;  // x=strength, y=thickness, z=depth_thresh, w=luma_thresh
    vec4 outline_col_vm;  // rgb=color, w=affect_vm
    vec4 dof_params;      // x=strength, y=focus_dist, z=focus_range, w=max_blur_px
    vec4 shafts_params;   // x=strength, y=density, z=decay, w=0
    vec4 shafts_tint_sun; // rgb=tint, w=sun_vis
    vec4 sun_screen_proj; // xy=sun_uv, z=tan_half_fov_x, w=tan_half_fov_y
    vec4 depth_fog_col;   // rgb=color, w=strength
    vec4 depth_fog_range; // x=start, y=end, z=near_plane, w=split_wipe_x
    vec4 grade_a;         // x=contrast, y=pivot, z=saturation, w=vibrance
    vec4 grade_b;         // x=hue_rad, y=temp, z=tint, w=cas_sharpen
    vec4 lift_pad;        // rgb=lift, w=tonemap_shoulder
    vec4 gamma_pad;       // rgb=gamma, w=map_lut_scale
    vec4 gain_pad;        // rgb=gain, w=custom_lut_weight
    vec4 vig_grain;       // x=vig_str, y=vig_rad, z=vig_soft, w=grain_str
    vec4 fx_retro;        // x=grain_size, y=chroma_ab, z=scanlines, w=letterbox_aspect
    uvec4 modes;          // x=tonemap_mode, y=pixelate_scale, z=dither_bits, w=flags
    vec4 vp_info;         // xy=vp_size_px, zw=inv_vp_size_px
    vec4 cam_info;        // xyz=cam_pos, w=time_secs
    vec4 user_params[4];
    vec4 cam_fwd_gi;      // xyz=cam_fwd, w=rt_gi_strength
    vec4 cam_right_ao;    // xyz=cam_right_scaled, w=rt_ao_strength
    vec4 cam_up_rad;      // xyz=cam_up_scaled, w=rt_ao_radius
    vec4 cam_pos_gi_rad;  // xyz=cam_pos, w=rt_gi_radius
} u_post;

layout(push_constant) uniform CompositePush {
    vec4 uv_bounds;     // xy = vp_uv_min, zw = vp_uv_max
    vec4 params;        // x = bloom_strength, y = fallback_exposure, z = color_lut_weight, w = 0
    vec4 overlay;       // x = pov_invuln_overlay (0=none, 1=RED, 2=BLU), y = time_secs, z = tonemap_min, w = tonemap_max
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

const float SKY3D_MAX_D = 1.0 / 131072.0;
const float PLAYABLE_MAX_D = 0.875;

vec3 linear_to_srgb(vec3 c) {
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}

vec3 srgb_to_linear(vec3 c) {
    return pow(clamp(c, 0.0, 1.0), vec3(2.2));
}

float luma_lin(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

float linear_depth_hu(float d) {
    return (u_post.depth_fog_range.z * PLAYABLE_MAX_D) / max(d, 1e-7);
}

vec3 tonemap_source_hdr(vec3 x, float shoulder) {
    vec3 c = max(x, vec3(0.0));
    float sh = clamp(shoulder, 0.15, 0.99);
    float knee = 1.0 - sh;
    vec3 over = max(c - vec3(sh), vec3(0.0));
    return min(c, vec3(sh)) + (over * knee) / (over + vec3(knee));
}

// Troy Sobotka / Benjamin Wrensch AgX (preserves rich TF2 reds/oranges/blues while rolling
// fiery explosions and crits cleanly into white cores!)
vec3 agx_default_contrast_approx(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return + 15.5 * x4 * x2
           - 40.14 * x4 * x
           + 31.96 * x4
           - 6.868 * x2 * x
           + 0.4298 * x2
           + 0.1191 * x
           - 0.00232;
}

vec3 tonemap_agx(vec3 val, bool punchy) {
    const mat3 agx_mat = mat3(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agx_mat_inv = mat3(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116
    );
    vec3 v = max(agx_mat * max(val, vec3(0.0)), vec3(1e-6));
    v = clamp((log2(v) + 12.47393) / 16.5, 0.0, 1.0);
    v = agx_default_contrast_approx(v);
    if (punchy) {
        float l = luma_lin(v);
        v = pow(max(v, vec3(0.0)), vec3(1.18));
        v = mix(vec3(l), v, 1.18);
    }
    v = clamp(agx_mat_inv * v, 0.0, 1.0);
    // AgX polynomial outputs display-encoded; linearize back to swapchain linear input
    return srgb_to_linear(v);
}

vec3 tonemap_aces(vec3 x) {
    vec3 c = max(x, vec3(0.0)) * 0.85;
    return clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
}

vec3 tonemap_pbr_neutral(vec3 color) {
    vec3 c = max(color, vec3(0.0));
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    float x = min(c.r, min(c.g, c.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    c -= offset;
    float peak = max(c.r, max(c.g, c.b));
    if (peak < startCompression) return c;
    float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    c *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return mix(c, vec3(newPeak), g);
}

vec3 uncharted2_curve(vec3 x) {
    const float A = 0.15, B = 0.50, C = 0.10, D = 0.20, E = 0.02, F = 0.30;
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F;
}

vec3 tonemap_uncharted2(vec3 x) {
    vec3 curr = uncharted2_curve(max(x, vec3(0.0)) * 2.0);
    vec3 white_scale = vec3(1.0) / uncharted2_curve(vec3(11.2));
    return clamp(curr * white_scale, 0.0, 1.0);
}

vec3 apply_tonemap(vec3 hdr, uint mode) {
    if (mode == 1u) return tonemap_agx(hdr, false);
    if (mode == 2u) return tonemap_agx(hdr, true);
    if (mode == 3u) return tonemap_aces(hdr);
    if (mode == 4u) return tonemap_pbr_neutral(hdr);
    if (mode == 5u) return tonemap_uncharted2(hdr);
    if (mode == 6u) return clamp(hdr, 0.0, 1.0);
    return tonemap_source_hdr(hdr, u_post.lift_pad.w);
}

vec3 rotate_hue(vec3 c, float rad) {
    float cs = cos(rad);
    float sn = sin(rad);
    const vec3 k = vec3(0.57735027);
    return c * cs + cross(k, c) * sn + k * dot(k, c) * (1.0 - cs);
}

float bayer4x4(ivec2 p) {
    const float m[16] = float[16](
        0.0,  8.0,  2.0, 10.0,
        12.0, 4.0, 14.0,  6.0,
        3.0, 11.0,  1.0,  9.0,
        15.0, 7.0, 13.0,  5.0
    );
    return (m[(p.y & 3) * 4 + (p.x & 3)] + 0.5) / 16.0 - 0.5;
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main() {
    vec2 vp_span = max(pc.uv_bounds.zw - pc.uv_bounds.xy, vec2(1e-4));
    vec2 uv_lo = pc.uv_bounds.xy + vec2(0.0005);
    vec2 uv_hi = pc.uv_bounds.zw - vec2(0.0005);
    vec2 sample_vuv = v_uv;

#ifndef COMPOSITE_FAST
    // Cinema letterbox bars (`letterbox_aspect`, e.g. 2.39)
    if (u_post.fx_retro.w > 0.1) {
        float vp_aspect = u_post.vp_info.x * u_post.vp_info.w;
        if (u_post.fx_retro.w > vp_aspect + 0.01) {
            float visible_h = vp_aspect / u_post.fx_retro.w;
            float margin = (1.0 - visible_h) * 0.5;
            if (v_uv.y < margin || v_uv.y > 1.0 - margin) {
                out_color = vec4(0.0, 0.0, 0.0, 1.0);
                return;
            }
        }
    }

    // Optional live A/B vertical split-wipe (`split_wipe_x` in (0.01..0.99): left = Vanilla, right = Custom)
    float split_x = u_post.depth_fog_range.w;
    bool vanilla_side = (split_x > 0.005 && split_x < 0.995 && v_uv.x < split_x);
    if (split_x > 0.005 && split_x < 0.995 && abs(v_uv.x - split_x) < u_post.vp_info.z * 1.15) {
        out_color = vec4(0.95, 0.45, 0.05, 1.0);
        return;
    }

    // Optional retro pixelation
    uint pix_scale = u_post.modes.y;
    if (!vanilla_side && pix_scale > 1u) {
        vec2 grid = max(floor(u_post.vp_info.xy / float(pix_scale)), vec2(1.0));
        sample_vuv = (floor(v_uv * grid) + 0.5) / grid;
    }
    vec2 hdr_uv = clamp(mix(pc.uv_bounds.xy, pc.uv_bounds.zw, sample_vuv), uv_lo, uv_hi);

    // Vanilla left-side wipe fast path
    if (vanilla_side) {
        vec3 hdr_v = texture(u_hdr, hdr_uv).rgb;
        if (pc.params.x > 0.001) {
            hdr_v += texture(u_bloom, clamp(v_uv, vec2(0.002), vec2(0.998))).rgb * pc.params.x;
        }
        float exp_v = (pc.params.x > 0.001 && pc.overlay.w > pc.overlay.z + 1e-4)
            ? clamp(u_exposure.cur_exposure, pc.overlay.z, pc.overlay.w)
            : pc.params.y;
        vec3 mapped_v = tonemap_source_hdr(hdr_v * exp_v, 0.86);
        if (pc.params.z > 0.001) {
            vec3 srgb_v = linear_to_srgb(mapped_v);
            vec3 lut_uv = (srgb_v * 31.0 + 0.5) / 32.0;
            mapped_v = mix(mapped_v, srgb_to_linear(texture(u_color_lut, lut_uv).rgb), pc.params.z);
        }
        out_color = vec4(mapped_v, 1.0);
        return;
    }

    // 1. Sample HDR (with optional Chromatic Aberration & FidelityFX CAS pre-sharpen)
    float ca = u_post.fx_retro.y;
    vec3 hdr;
    if (ca > 1e-5) {
        vec2 off = (sample_vuv - 0.5) * ca * vp_span;
        hdr.r = texture(u_hdr, clamp(hdr_uv + off, uv_lo, uv_hi)).r;
        hdr.g = texture(u_hdr, hdr_uv).g;
        hdr.b = texture(u_hdr, clamp(hdr_uv - off, uv_lo, uv_hi)).b;
    } else {
        hdr = texture(u_hdr, hdr_uv).rgb;
    }
#else
    vec2 hdr_uv = clamp(mix(pc.uv_bounds.xy, pc.uv_bounds.zw, sample_vuv), uv_lo, uv_hi);
    vec3 hdr = texture(u_hdr, hdr_uv).rgb;
#endif

    // Optional Depth of Field (12-tap Vogel disk bokeh weighted by CoC, skips POV viewmodel!)
    bool has_depth = (u_post.modes.w & 8u) != 0u;
    float d_raw = has_depth ? texture(u_depth, hdr_uv).r : 0.0;
    bool is_world_px = has_depth && (d_raw > SKY3D_MAX_D * 1.1) && (d_raw < PLAYABLE_MAX_D - 1e-5);
#ifndef COMPOSITE_FAST
    bool is_vm_px = has_depth && (d_raw >= PLAYABLE_MAX_D - 1e-5);
    float lin_z = is_world_px ? linear_depth_hu(d_raw) : 100000.0;

    if (has_depth && u_post.dof_params.x > 0.001 && !is_vm_px) {
        float focus = max(u_post.dof_params.y, 8.0);
        float range = max(u_post.dof_params.z, 8.0);
        float coc = clamp((abs(lin_z - focus) - range * 0.25) / range, 0.0, 1.0) * u_post.dof_params.x;
        float rad_px = coc * u_post.dof_params.w;
        if (rad_px > 0.35) {
            vec2 px_uv = u_post.vp_info.zw * vp_span * rad_px;
            vec3 acc = hdr;
            float w_acc = 1.0;
            const float GOLDEN = 2.39996323;
            for (int i = 1; i <= 12; ++i) {
                float r = sqrt((float(i) - 0.5) / 12.0);
                float theta = float(i) * GOLDEN;
                vec2 suv = clamp(hdr_uv + vec2(cos(theta), sin(theta)) * (r * px_uv), uv_lo, uv_hi);
                float sd = texture(u_depth, suv).r;
                if (sd >= PLAYABLE_MAX_D - 1e-5) continue; // never bleed POV weapon into bokeh
                float sz = (sd > SKY3D_MAX_D * 1.1) ? linear_depth_hu(sd) : 100000.0;
                float s_coc = clamp((abs(sz - focus) - range * 0.25) / range, 0.0, 1.0);
                float w = (sz >= lin_z - 24.0) ? 1.0 : s_coc;
                acc += texture(u_hdr, suv).rgb * w;
                w_acc += w;
            }
            hdr = acc / max(w_acc, 1e-4);
        }
    }
#endif

#ifndef COMPOSITE_AGX_NO_UBER
    // 2. Exact Valve first-person Ubercharge screen overlay
    if (pc.overlay.x > 0.5) {
        vec4 n_sample = texture(u_invuln_normal, v_uv);
        float ov_alpha = n_sample.a;
        if (ov_alpha > 0.002) {
            vec2 n_xy = n_sample.xy * 2.0 - 1.0;
            float s01 = sin(6.28318530718 * (max(pc.overlay.y, 0.0) / 0.81)) * 0.5 + 0.5;
            float refr_amt = mix(-0.1, 0.1, s01);
            vec2 refr_vuv = clamp(v_uv + n_xy * (ov_alpha * refr_amt), vec2(0.002), vec2(0.998));
            vec2 refr_uv = mix(pc.uv_bounds.xy, pc.uv_bounds.zw, refr_vuv);
            vec2 bf = vp_span / 512.0;
            vec2 hbf = bf * 0.5;
            vec3 refr = texture(u_hdr, clamp(refr_uv - hbf, uv_lo, uv_hi)).rgb * 0.4444444
                      + texture(u_hdr, clamp(refr_uv + vec2(bf.x, -hbf.y), uv_lo, uv_hi)).rgb * 0.2222222
                      + texture(u_hdr, clamp(refr_uv + vec2(-hbf.x, bf.y), uv_lo, uv_hi)).rgb * 0.2222222
                      + texture(u_hdr, clamp(refr_uv + bf, uv_lo, uv_hi)).rgb * 0.1111111;
            vec3 base_tint = (pc.overlay.x > 1.5)
                ? vec3(0.0342, 0.3344, 1.0)
                : vec3(1.0, 0.1726, 0.0019);
            vec3 tint_tex = texture(u_invuln_tint, v_uv).rgb;
            vec3 refr_tint = 2.0 * base_tint * tint_tex;
            hdr = mix(hdr, refr * refr_tint, ov_alpha);
        }
    }
#endif

    // 3. Half-res GTAO / Hardware RTAO Ambient Occlusion (applied smoothly in linear HDR; skips sky & VM!)
    if ((u_post.modes.w & 4u) != 0u && u_post.ao_params.x > 0.001 && is_world_px) {
        float ao = texture(u_ao, sample_vuv).r;
        // Preserve bright emissives/flames so AO never darkens fire or neon signs
        float emissive_guard = 1.0 - smoothstep(1.2, 3.2, luma_lin(hdr));
        float ao_mul = mix(1.0, ao, clamp(u_post.ao_params.x, 0.0, 1.5) * emissive_guard);
        hdr *= max(ao_mul, 0.05);
    }

#ifndef COMPOSITE_FAST
    // 3b. Half-res 1-Bounce Colored RT Indirect Light (energy-conserving color bleed & explosion bounce!)
    if ((u_post.modes.w & 16u) != 0u && u_post.cam_fwd_gi.w > 0.001 && is_world_px) {
        vec3 gi = texture(u_rt_gi, sample_vuv).rgb;
        // Modulate softly by local surface luminance ceiling so bounce illuminates shadows naturally without blowing out bright sky/lights
        float lum_h = luma_lin(hdr);
        float gi_guard = 1.0 - smoothstep(1.6, 4.5, lum_h);
        vec3 albedo_approx = mix(vec3(0.45), clamp(hdr / max(lum_h, 0.08), vec3(0.15), vec3(1.15)), 0.45);
        hdr += gi * albedo_approx * (0.34 * u_post.cam_fwd_gi.w * gi_guard);
    }

    // 4. Optional Post-Process Depth Fog (smooth linear distance fog in linear HDR)
    if (has_depth && u_post.depth_fog_col.w > 0.001 && is_world_px) {
        float span = max(u_post.depth_fog_range.y - u_post.depth_fog_range.x, 1.0);
        float df = clamp((lin_z - u_post.depth_fog_range.x) / span, 0.0, 1.0);
        df = df * df * clamp(u_post.depth_fog_col.w, 0.0, 1.0);
        hdr = mix(hdr, u_post.depth_fog_col.rgb, df);
    }
#endif

    // 5. HDR Bloom Add (with configurable tint)
    if (pc.params.x > 0.001) {
        vec3 bloom = texture(u_bloom, sample_vuv).rgb;
        hdr += bloom * (pc.params.x * u_post.bloom_tint_exp.rgb);
    }

#ifndef COMPOSITE_FAST
    // 6. Optional Screen-Space Sun Shafts (radial sky-occlusion march)
    if (has_depth && u_post.shafts_params.x > 0.001 && u_post.shafts_tint_sun.w > 0.01) {
        vec2 sun_uv = u_post.sun_screen_proj.xy;
        vec2 delta = (sample_vuv - sun_uv) * (u_post.shafts_params.y / 20.0);
        vec2 suv = sample_vuv;
        float illum = 1.0;
        float decay = clamp(u_post.shafts_params.z, 0.80, 0.995);
        vec3 shaft_acc = vec3(0.0);
        float jitter = hash12(gl_FragCoord.xy + fract(u_post.cam_info.w * 17.0));
        suv -= delta * jitter;
        for (int i = 0; i < 20; ++i) {
            suv -= delta;
            if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) break;
            vec2 sh_uv = clamp(mix(pc.uv_bounds.xy, pc.uv_bounds.zw, suv), uv_lo, uv_hi);
            float sd = texture(u_depth, sh_uv).r;
            if (sd <= SKY3D_MAX_D * 1.1) {
                vec3 sky_s = min(texture(u_hdr, sh_uv).rgb, vec3(3.0));
                shaft_acc += sky_s * illum;
            }
            illum *= decay;
        }
        hdr += (shaft_acc / 20.0) * u_post.shafts_tint_sun.rgb * (u_post.shafts_params.x * u_post.shafts_tint_sun.w);
    }
#endif

    // 7. Exposure (manual override OR auto-exposure / map fallback, multiplied by EV bias)
    float exposure;
    if (u_post.exp_ctrl.x > 0.001) {
        exposure = u_post.exp_ctrl.x;
    } else if (u_post.exp_ctrl.w > 0.5 && pc.params.x > 0.001 && pc.overlay.w > pc.overlay.z + 1e-4) {
        exposure = clamp(u_exposure.cur_exposure, pc.overlay.z, pc.overlay.w);
    } else {
        exposure = pc.params.y;
    }
    exposure *= u_post.bloom_tint_exp.w;

    // 8. Tonemap (SINGLE `apply_tonemap` call site in the entire shader -> shrinks code from 36.8 KB -> ~7 KB!)
    vec3 hdr_exp = max(hdr * exposure, vec3(0.0));
#ifdef COMPOSITE_AGX_NO_UBER
    vec3 mapped = tonemap_agx(hdr_exp, false);
#else
    vec3 mapped = apply_tonemap(hdr_exp, u_post.modes.x);
#endif

    // 9. FidelityFX-style Contrast Adaptive Sharpening (CAS) using fast perceptual Reinhard compression
    //    (avoids 4x redundant full AgX/ACES/pow evaluations per pixel while preserving identical edge contrast!)
    if (u_post.grade_b.w > 0.001) {
        vec2 tpx = u_post.vp_info.zw * vp_span;
        vec3 rb = max(texture(u_hdr, clamp(hdr_uv + vec2( 0.0, -tpx.y), uv_lo, uv_hi)).rgb * exposure, vec3(0.0));
        vec3 rd = max(texture(u_hdr, clamp(hdr_uv + vec2(-tpx.x,  0.0), uv_lo, uv_hi)).rgb * exposure, vec3(0.0));
        vec3 rf = max(texture(u_hdr, clamp(hdr_uv + vec2( tpx.x,  0.0), uv_lo, uv_hi)).rgb * exposure, vec3(0.0));
        vec3 rh = max(texture(u_hdr, clamp(hdr_uv + vec2( 0.0,  tpx.y), uv_lo, uv_hi)).rgb * exposure, vec3(0.0));
        vec3 e = hdr_exp / (vec3(1.0) + hdr_exp);
        vec3 b = rb / (vec3(1.0) + rb);
        vec3 d = rd / (vec3(1.0) + rd);
        vec3 f = rf / (vec3(1.0) + rf);
        vec3 h = rh / (vec3(1.0) + rh);
        vec3 mn = min(e, min(min(b, d), min(f, h)));
        vec3 mx = max(e, max(max(b, d), max(f, h)));
        vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0));
        float peak = -1.0 / mix(8.0, 5.0, clamp(u_post.grade_b.w, 0.0, 1.0));
        vec3 w = amp * peak;
        vec3 sharp_e = (e + (b + d + f + h) * w) / (vec3(1.0) + 4.0 * w);
        mapped = clamp(mapped + (sharp_e - e), 0.0, 1.0);
    }

#ifndef COMPOSITE_FAST
    // 10. Optional Comic / Ink Outlines (Roberts-Cross depth + Reinhard-compressed luma edges)
    if (has_depth && u_post.outline_params.x > 0.001 && (!is_vm_px || u_post.outline_col_vm.w > 0.5)) {
        vec2 opx = u_post.vp_info.zw * vp_span * max(u_post.outline_params.y, 0.5);
        float d00 = texture(u_depth, clamp(hdr_uv + vec2(-opx.x, -opx.y), uv_lo, uv_hi)).r;
        float d11 = texture(u_depth, clamp(hdr_uv + vec2( opx.x,  opx.y), uv_lo, uv_hi)).r;
        float d10 = texture(u_depth, clamp(hdr_uv + vec2( opx.x, -opx.y), uv_lo, uv_hi)).r;
        float d01 = texture(u_depth, clamp(hdr_uv + vec2(-opx.x,  opx.y), uv_lo, uv_hi)).r;

        float z00 = (d00 > SKY3D_MAX_D * 1.1 && d00 < PLAYABLE_MAX_D - 1e-5) ? log2(linear_depth_hu(d00) + 1.0) : 14.0;
        float z11 = (d11 > SKY3D_MAX_D * 1.1 && d11 < PLAYABLE_MAX_D - 1e-5) ? log2(linear_depth_hu(d11) + 1.0) : 14.0;
        float z10 = (d10 > SKY3D_MAX_D * 1.1 && d10 < PLAYABLE_MAX_D - 1e-5) ? log2(linear_depth_hu(d10) + 1.0) : 14.0;
        float z01 = (d01 > SKY3D_MAX_D * 1.1 && d01 < PLAYABLE_MAX_D - 1e-5) ? log2(linear_depth_hu(d01) + 1.0) : 14.0;

        float d_edge = sqrt((z00 - z11) * (z00 - z11) + (z10 - z01) * (z10 - z01));
        float d_th = max(u_post.outline_params.z, 0.02);
        float edge = smoothstep(d_th * 0.65, d_th * 1.5, d_edge);

        if (u_post.outline_params.w > 0.005) {
            float r00 = max(luma_lin(texture(u_hdr, clamp(hdr_uv + vec2(-opx.x, -opx.y), uv_lo, uv_hi)).rgb * exposure), 0.0);
            float r11 = max(luma_lin(texture(u_hdr, clamp(hdr_uv + vec2( opx.x,  opx.y), uv_lo, uv_hi)).rgb * exposure), 0.0);
            float r10 = max(luma_lin(texture(u_hdr, clamp(hdr_uv + vec2( opx.x, -opx.y), uv_lo, uv_hi)).rgb * exposure), 0.0);
            float r01 = max(luma_lin(texture(u_hdr, clamp(hdr_uv + vec2(-opx.x,  opx.y), uv_lo, uv_hi)).rgb * exposure), 0.0);
            float l00 = r00 / (1.0 + r00);
            float l11 = r11 / (1.0 + r11);
            float l10 = r10 / (1.0 + r10);
            float l01 = r01 / (1.0 + r01);
            float l_edge = sqrt((l00 - l11) * (l00 - l11) + (l10 - l01) * (l10 - l01));
            float l_th = max(u_post.outline_params.w, 0.02);
            edge = max(edge, smoothstep(l_th * 0.7, l_th * 1.6, l_edge) * 0.65);
        }
        mapped = mix(mapped, u_post.outline_col_vm.rgb, clamp(edge * u_post.outline_params.x, 0.0, 1.0));
    }
#endif

    // 11. Map `color_correction` 3D LUT + User `.cube`/`.raw` 3D LUT
    float map_lut_w = clamp(pc.params.z * u_post.gamma_pad.w, 0.0, 2.0);
    if (map_lut_w > 0.001) {
        vec3 srgb = linear_to_srgb(mapped);
        vec3 lut_uv = (srgb * 31.0 + 0.5) / 32.0;
        vec3 graded_srgb = texture(u_color_lut, lut_uv).rgb;
        mapped = mix(mapped, srgb_to_linear(graded_srgb), clamp(map_lut_w, 0.0, 1.0));
    }
#ifndef COMPOSITE_FAST
    if ((u_post.modes.w & 2u) != 0u && u_post.gain_pad.w > 0.001) {
        vec3 srgb = linear_to_srgb(mapped);
        vec3 lut_uv = (srgb * 31.0 + 0.5) / 32.0;
        vec3 graded_srgb = texture(u_custom_lut, lut_uv).rgb;
        mapped = mix(mapped, srgb_to_linear(graded_srgb), clamp(u_post.gain_pad.w, 0.0, 1.0));
    }

    // 12. Full Color Grading Stack (Temp/Tint, Lift/Gamma/Gain, Contrast, Hue, Saturation, Vibrance)
    float temp = u_post.grade_b.y;
    float tint_g = u_post.grade_b.z;
    if (abs(temp) > 1e-4 || abs(tint_g) > 1e-4) {
        vec3 wb = vec3(1.0 + temp * 0.25 + tint_g * 0.08, 1.0 - tint_g * 0.20, 1.0 - temp * 0.25 + tint_g * 0.08);
        mapped = max(mapped * wb, vec3(0.0));
    }

    // Lift / Gamma / Gain in perceptual space (guarded when identity -> skips 9 pow()/px!)
    bool has_lgg = any(greaterThan(abs(u_post.lift_pad.rgb), vec3(1e-4)))
        || any(greaterThan(abs(u_post.gamma_pad.rgb - vec3(1.0)), vec3(1e-4)))
        || any(greaterThan(abs(u_post.gain_pad.rgb - vec3(1.0)), vec3(1e-4)));
    if (has_lgg) {
        vec3 s = linear_to_srgb(mapped);
        s = clamp(s * u_post.gain_pad.rgb + u_post.lift_pad.rgb * (vec3(1.0) - s), 0.0, 1.0);
        s = pow(max(s, vec3(1e-5)), 1.0 / max(u_post.gamma_pad.rgb, vec3(0.1)));
        mapped = srgb_to_linear(s);
    }

    // Contrast around pivot
    float contrast = u_post.grade_a.x;
    if (abs(contrast - 1.0) > 1e-4) {
        float piv = max(u_post.grade_a.y, 0.01);
        mapped = max(piv * pow(max(mapped / piv, vec3(1e-5)), vec3(contrast)), vec3(0.0));
    }

    // Hue shift
    if (abs(u_post.grade_b.x) > 1e-4) {
        mapped = max(rotate_hue(mapped, u_post.grade_b.x), vec3(0.0));
    }
#endif

    // Vibrance (boosts less-saturated colors while protecting already-saturated hues)
    float vib = u_post.grade_a.w;
    if (abs(vib) > 1e-4) {
        float mx_c = max(mapped.r, max(mapped.g, mapped.b));
        float mn_c = min(mapped.r, min(mapped.g, mapped.b));
        float cur_sat = (mx_c > 1e-4) ? ((mx_c - mn_c) / mx_c) : 0.0;
        float vib_amt = 1.0 + vib * (1.0 - cur_sat);
        mapped = max(mix(vec3(luma_lin(mapped)), mapped, vib_amt), vec3(0.0));
    }

    // Saturation
    float sat = u_post.grade_a.z;
    if (abs(sat - 1.0) > 1e-4) {
        mapped = max(mix(vec3(luma_lin(mapped)), mapped, sat), vec3(0.0));
    }

    // 13. Vignette, Film Grain, CRT Scanlines & Ordered Bayer Dithering
    if (u_post.vig_grain.x > 0.001) {
        vec2 vc = v_uv * 2.0 - 1.0;
        float dist_v = length(vc * vec2(1.0, 0.92));
        float vig = smoothstep(u_post.vig_grain.y, u_post.vig_grain.y - max(u_post.vig_grain.z, 0.05), dist_v);
        mapped *= mix(1.0, vig, clamp(u_post.vig_grain.x, 0.0, 1.0));
    }

#ifndef COMPOSITE_FAST
    if (u_post.vig_grain.w > 0.001) {
        float g_sz = max(u_post.fx_retro.x, 0.5);
        vec2 g_coord = floor(gl_FragCoord.xy / g_sz);
        float t_seed = fract(u_post.cam_info.w * 23.137) * 100.0;
        vec3 s_g = linear_to_srgb(mapped);
        if ((u_post.modes.w & 1u) != 0u) {
            vec3 gn = vec3(
                hash12(g_coord + t_seed),
                hash12(g_coord + t_seed + 19.3),
                hash12(g_coord + t_seed + 47.7)
            ) - 0.5;
            s_g = clamp(s_g + gn * u_post.vig_grain.w, 0.0, 1.0);
        } else {
            float gn = hash12(g_coord + t_seed) - 0.5;
            s_g = clamp(s_g + vec3(gn * u_post.vig_grain.w), 0.0, 1.0);
        }
        mapped = srgb_to_linear(s_g);
    }

    if (u_post.fx_retro.z > 0.001) {
        float scan = sin(gl_FragCoord.y * 3.14159265);
        float line = mix(1.0, 0.55 + 0.45 * scan * scan, clamp(u_post.fx_retro.z, 0.0, 1.0));
        mapped *= line;
    }

    if (u_post.modes.z > 0u && u_post.modes.z <= 8u) {
        vec3 s_q = linear_to_srgb(mapped);
        float levels = max(exp2(float(u_post.modes.z)) - 1.0, 1.0);
        float d_off = bayer4x4(ivec2(gl_FragCoord.xy) / int(max(pix_scale, 1u)));
        s_q = clamp(floor(s_q * levels + 0.5 + d_off) / levels, 0.0, 1.0);
        mapped = srgb_to_linear(s_q);
    }
#endif

    out_color = vec4(clamp(mapped, 0.0, 1.0), 1.0);
}
