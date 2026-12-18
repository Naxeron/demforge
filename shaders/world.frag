#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform sampler u_world_sampler;
layout(set = 0, binding = 1) uniform sampler2D u_lightmap;
layout(set = 0, binding = 2) uniform texture2D u_textures[];
layout(set = 0, binding = 4) uniform sampler u_clamp_sampler;

layout(set = 0, binding = 3) uniform SceneUniforms {
    vec4 sun_dir_has_sky;      // xyz = sun_dir, w = has_skybox
    vec4 sun_color_fog_start;  // rgb = sun_color, w = fog_start
    vec4 ambient_fog_end;      // rgb = ambient_color, w = fog_end
    vec4 fog_color_density;    // rgb = fog_color, w = fog_max_density
    uvec4 sky_ids_0;           // rt, bk, lf, ft
    uvec4 sky_ids_1;           // up, dn, 0, 0
    vec4 sky_vscale_0;         // rt, bk, lf, ft
    vec4 sky_vscale_1;         // up, dn, 0, 0
    vec4 cam_pos_pad;          // xyz = cam_pos, w = time_secs
    mat4 view_proj;
    uvec4 dlight_info;         // x = active dlight count (<= 16)
    vec4 dlight_pos_rad[16];   // xyz = world pos, w = inv_radius (1.0 / radius)
    vec4 dlight_col[16];       // rgb = linear HDR radiance
} u_scene;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec2 v_lm_uv;
layout(location = 4) in vec3 v_color;
layout(location = 5) in flat uint v_tex_id;
layout(location = 6) in flat uint v_tex_id2;
layout(location = 7) in float v_blend;
layout(location = 8) in flat uint v_flags;

layout(location = 0) out vec4 out_color;

vec3 sample_skybox(vec3 dir) {
    vec3 d = normalize(dir);
    if (u_scene.sun_dir_has_sky.w < 0.5) {
        vec3 horizon = u_scene.fog_color_density.rgb;
        vec3 zenith = max(u_scene.ambient_fog_end.rgb * 0.7, horizon * 0.45);
        return mix(horizon, zenith, clamp(d.z * 0.85 + 0.15, 0.0, 1.0));
    }
    vec3 ad = abs(d);
    uint tex_id;
    float v_scale;
    vec2 uv;
    if (ad.y >= ad.x && ad.y >= ad.z) {
        if (d.y > 0.0) {
            tex_id = u_scene.sky_ids_0.x;
            v_scale = u_scene.sky_vscale_0.x;
            uv = vec2((d.x / d.y) * 0.5 + 0.5, (-d.z / d.y) * 0.5 + 0.5);
        } else {
            tex_id = u_scene.sky_ids_0.z;
            v_scale = u_scene.sky_vscale_0.z;
            uv = vec2((d.x / d.y) * 0.5 + 0.5, (d.z / d.y) * 0.5 + 0.5);
        }
    } else if (ad.x >= ad.y && ad.x >= ad.z) {
        if (d.x > 0.0) {
            tex_id = u_scene.sky_ids_0.y;
            v_scale = u_scene.sky_vscale_0.y;
            uv = vec2((-d.y / d.x) * 0.5 + 0.5, (-d.z / d.x) * 0.5 + 0.5);
        } else {
            tex_id = u_scene.sky_ids_0.w;
            v_scale = u_scene.sky_vscale_0.w;
            uv = vec2((-d.y / d.x) * 0.5 + 0.5, (d.z / d.x) * 0.5 + 0.5);
        }
    } else {
        if (d.z > 0.0) {
            tex_id = u_scene.sky_ids_1.x;
            v_scale = u_scene.sky_vscale_1.x;
            uv = vec2((d.x / d.z) * 0.5 + 0.5, (d.y / d.z) * 0.5 + 0.5);
        } else {
            tex_id = u_scene.sky_ids_1.y;
            v_scale = u_scene.sky_vscale_1.y;
            uv = vec2((-d.x / d.z) * 0.5 + 0.5, (d.y / d.z) * 0.5 + 0.5);
        }
    }
    uv.x = clamp(uv.x, 0.004, 0.996);
    uv.y = clamp(uv.y * v_scale, 0.004, 0.996);
    return texture(sampler2D(u_textures[nonuniformEXT(tex_id)], u_clamp_sampler), uv).rgb;
}

vec3 perturb_normal_from_uv(vec3 N, vec3 world_pos, vec2 uv, vec3 ts_n, float strength) {
    vec3 dp1 = dFdx(world_pos);
    vec3 dp2 = dFdy(world_pos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    float det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(det) < 1e-8) {
        return N;
    }
    float inv_det = 1.0 / det;
    vec3 T = (dp1 * duv2.y - dp2 * duv1.y) * inv_det;
    vec3 B = (dp2 * duv1.x - dp1 * duv2.x) * inv_det;
    float tl = length(T);
    float bl = length(B);
    if (tl < 1e-5 || bl < 1e-5) {
        return N;
    }
    T = normalize(T - N * dot(N, T));
    B = normalize(B - N * dot(N, B));
    vec3 perturbed = normalize(T * (ts_n.x * strength) + B * (ts_n.y * strength) + N * max(ts_n.z, 0.15));
    return perturbed;
}

// Lift SDR skybox/fog colors smoothly into pre-tonemap linear HDR space
vec3 sdr_to_hdr(vec3 c) {
    float lum = dot(c, vec3(0.299, 0.587, 0.114));
    return c * (1.02 + 0.32 * lum);
}

// Evaluate up to 16 live combat dynamic point lights (explosions, rockets, medibeams, muzzle flashes)
vec3 eval_dlights(vec3 world_pos, vec3 n) {
    uint count = min(u_scene.dlight_info.x, 16u);
    if (count == 0u) {
        return vec3(0.0);
    }
    vec3 acc = vec3(0.0);
    for (uint i = 0u; i < count; ++i) {
        vec3 to_l = u_scene.dlight_pos_rad[i].xyz - world_pos;
        float inv_r = u_scene.dlight_pos_rad[i].w;
        float dist = length(to_l);
        float norm_d = dist * inv_r;
        if (norm_d < 1.0) {
            float atten = 1.0 - norm_d;
            atten = atten * atten;
            vec3 ldir = to_l / max(dist, 0.001);
            float ndl = clamp(dot(n, ldir) * 0.65 + 0.35, 0.12, 1.0);
            acc += u_scene.dlight_col[i].rgb * (atten * ndl);
        }
    }
    return acc;
}

void main() {
    bool is_alphatest   = (v_flags &     1u) != 0u;
    bool is_prop        = (v_flags &     2u) != 0u;
    bool is_nocull      = (v_flags &     4u) != 0u;
    bool is_selfillum   = (v_flags &     8u) != 0u;
    bool is_unlit       = (v_flags &    16u) != 0u;
    bool is_water       = (v_flags &    32u) != 0u;
    bool is_translucent = (v_flags &    64u) != 0u;
    bool is_overlay     = (v_flags &   128u) != 0u;
    bool is_additive    = (v_flags &   256u) != 0u;
    bool is_ssbump      = (v_flags &   512u) != 0u;
    bool has_phong      = (v_flags &  1024u) != 0u;
    bool has_envmap     = (v_flags &  2048u) != 0u;
    bool has_scroll     = (v_flags &  4096u) != 0u;
    bool detail_soft    = (v_flags &  8192u) != 0u;
    bool detail_add     = (v_flags & 16384u) != 0u;

    uint albedo_id  = v_tex_id & 0xFFFFu;
    uint bump_id    = v_tex_id >> 16u;
    uint albedo2_id = v_tex_id2 & 0xFFFFu;
    uint detail_id  = (v_tex_id2 >> 16u) & 0xFFFu;
    uint detail_sc  = (v_tex_id2 >> 28u) & 0xFu;
    float t_sec     = u_scene.cam_pos_pad.w;

    vec2 uv = v_uv;
    if (has_scroll) {
        uv.y -= t_sec * 0.34;
    }

    vec4 albedo = texture(sampler2D(u_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv);

    // 2-texture displacement blending (`WorldVertexTransition`: grass/dirt/rock/snow paths)
    if (albedo2_id != 0u && v_blend > 0.001) {
        vec4 albedo2 = texture(sampler2D(u_textures[nonuniformEXT(albedo2_id)], u_world_sampler), uv);
        albedo = mix(albedo, albedo2, v_blend);
    }

    // Authentic Source `$detail` painterly brushstroke surface grain (`overlays/detail001..006`)!
    if (detail_id != 0u && !is_water) {
        const float DETAIL_SCALES[16] = float[16](
            1.0, 1.2, 1.5, 1.9, 2.0, 2.5, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0, 0.5
        );
        vec2 duv = uv * DETAIL_SCALES[detail_sc];
        vec3 det = texture(sampler2D(u_textures[nonuniformEXT(detail_id)], u_world_sampler), duv).rgb;
        float dfac = detail_soft ? 0.48 : 0.88;
        if (detail_add) {
            albedo.rgb += det * (dfac * 0.45);
        } else {
            // Source `TCOMBINE_RGB_EQUALS_BASE_x_DETAILx2`: linear UNORM 0.5 * 2.0 = 1.0 neutral!
            albedo.rgb *= mix(vec3(1.0), det * 2.0, dfac);
        }
    }

    // Strict alpha-test discard ONLY when VMT sets $alphatest (or opaque prop with cutout)
    if (is_alphatest && !is_translucent && albedo.a < 0.35) {
        discard;
    }

    vec3 geo_n = normalize(v_normal);
    if ((is_nocull || is_translucent) && !gl_FrontFacing) {
        geo_n = -geo_n;
    }

    // Real VMT $bumpmap / $ssbump normal perturbation + specular mask!
    vec3 n = geo_n;
    float spec_mask = has_phong ? 0.45 : (has_envmap ? 0.35 : 0.0);
    float ssbump_ao = 1.0;
    if (bump_id != 0u && !is_water && !is_unlit) {
        vec4 bsample = texture(sampler2D(u_textures[nonuniformEXT(bump_id)], u_world_sampler), uv);
        if (is_ssbump) {
            const vec3 b0 = vec3( 0.81649658,  0.0,        0.57735027);
            const vec3 b1 = vec3(-0.40824829,  0.70710678, 0.57735027);
            const vec3 b2 = vec3(-0.40824829, -0.70710678, 0.57735027);
            vec3 ts_n = normalize(bsample.r * b0 + bsample.g * b1 + bsample.b * b2 + vec3(0.0, 0.0, 0.001));
            n = perturb_normal_from_uv(geo_n, v_world_pos, uv, ts_n, 0.65);
            ssbump_ao = clamp(dot(bsample.rgb, vec3(0.57735)) * 1.18, 0.62, 1.12);
        } else {
            vec3 ts_n = vec3(bsample.x * 2.0 - 1.0, -(bsample.y * 2.0 - 1.0), max(bsample.z * 2.0 - 1.0, 0.1));
            n = perturb_normal_from_uv(geo_n, v_world_pos, uv, normalize(ts_n), 0.72);
            if (has_phong || has_envmap) {
                spec_mask = clamp(bsample.a, 0.12, 1.0);
            }
        }
    }

    vec3 sun_dir = normalize(u_scene.sun_dir_has_sky.xyz);
    vec3 sun_col = u_scene.sun_color_fog_start.rgb;
    vec3 amb_col = u_scene.ambient_fog_end.rgb;
    vec3 view_dir = normalize(u_scene.cam_pos_pad.xyz - v_world_pos);
    vec3 half_v = normalize(sun_dir + view_dir);

    float mat_alpha = (albedo2_id == 0u) ? v_blend : 1.0;
    float out_alpha = 1.0;
    vec3 lit;
    vec3 dlight = is_unlit ? vec3(0.0) : eval_dlights(v_world_pos, n);

    if (is_water) {
        // Stylized TF2 water: animated dual-frequency ripples + REAL 6-face TF2 skybox reflection!
        float w1 = sin(v_world_pos.x * 0.042 + v_world_pos.y * 0.028 + t_sec * 1.65) * 0.042;
        float w2 = cos(v_world_pos.y * 0.056 - v_world_pos.x * 0.031 - t_sec * 1.35) * 0.034;
        float w3 = sin((v_world_pos.x + v_world_pos.y) * 0.095 + t_sec * 2.4) * 0.018;
        vec3 wn = normalize(geo_n + vec3(w1 + w3, w2 - w3 * 0.7, 0.0));
        float fresnel = pow(1.0 - max(dot(wn, view_dir), 0.0), 3.2);
        vec3 refl_dir = reflect(-view_dir, wn);
        refl_dir.z = max(refl_dir.z, 0.04);
        vec3 sky_refl = sdr_to_hdr(sample_skybox(refl_dir));
        float spec = pow(max(dot(wn, half_v), 0.0), 64.0);
        vec3 deep = v_color * (amb_col * 0.65 + sun_col * 0.32 + vec3(0.07) + dlight * 0.6);
        lit = mix(deep, sky_refl * 1.05, clamp(0.16 + fresnel * 0.76, 0.0, 0.88))
            + sun_col * (spec * 1.15) + dlight * 0.28;
        out_alpha = clamp(0.72 + fresnel * 0.24, 0.60, 0.94);
    } else if (is_unlit) {
        // Unlit decals/waterfalls/signs lifted into HDR space
        lit = sdr_to_hdr(albedo.rgb * v_color) * (has_scroll ? 0.82 : 0.94);
        if (is_translucent) {
            out_alpha = clamp(albedo.a * mat_alpha, 0.0, 1.0);
            if (out_alpha < 0.02) {
                discard;
            }
        }
    } else if (is_prop || is_overlay) {
        // Static prop or map overlay: `v_color` carries baked VRAD 6-sided leaf ambient cube * VMT tint!
        float hl = dot(n, sun_dir) * 0.5 + 0.5;
        hl = hl * hl;
        float bump_contrast = (bump_id != 0u) ? (0.88 + 0.24 * clamp(dot(n, sun_dir) * 0.5 + 0.5, 0.0, 1.0)) : 1.0;
        float rim = is_overlay ? 0.0 : pow(1.0 - max(dot(n, view_dir), 0.0), 3.5) * max(n.z * 0.5 + 0.5, 0.15);
        vec3 prop_light = v_color * (0.94 + 0.26 * hl) * bump_contrast * ssbump_ao
                        + sun_col * (0.10 * hl)
                        + amb_col * (0.14 * rim)
                        + dlight;
        lit = albedo.rgb * prop_light;

        // Crisp Phong / Envmap specular on metallic or glossy TF2 props (tanks, rails, lamps, glass)
        if ((has_phong || has_envmap) && !is_overlay) {
            float fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 4.0);
            float spec = pow(max(dot(n, half_v), 0.0), has_phong ? 24.0 : 32.0);
            float lum_gate = clamp(dot(v_color, vec3(0.3, 0.6, 0.1)), 0.12, 1.2);
            lit += sun_col * (spec * spec_mask * 0.48 * lum_gate);
            if (has_envmap) {
                vec3 sky_refl = sdr_to_hdr(sample_skybox(reflect(-view_dir, n)));
                lit += sky_refl * (spec_mask * (0.06 + 0.22 * fresnel) * lum_gate);
            }
        }

        if (is_selfillum) {
            float glow = clamp(albedo.a, 0.15, 1.0);
            lit = mix(lit, albedo.rgb * 1.95, glow);
        }
        if (is_translucent || is_overlay) {
            out_alpha = clamp(albedo.a * mat_alpha, 0.0, 1.0);
            if (out_alpha < 0.02) {
                discard;
            }
        }
    } else {
        // Brush & displacement surfaces: baked VRAD HDR lightmap + normal-map directional micro-relief + dlights!
        vec3 lm = texture(u_lightmap, v_lm_uv).rgb;
        float hemi = mix(0.86, 1.08, n.z * 0.5 + 0.5);
        float sun = max(dot(n, sun_dir), 0.0);
        // Subtle normal relief modulation relative to geometric normal so flat lightmapped wood/brick pops!
        float n_diff = (bump_id != 0u) ? clamp(1.0 + (dot(n, sun_dir) - dot(geo_n, sun_dir)) * 0.55, 0.65, 1.35) : 1.0;
        vec3 light = (lm * 1.72 * ssbump_ao * n_diff) + amb_col * (0.11 * hemi) + sun_col * (0.10 * sun) + dlight;
        lit = albedo.rgb * v_color * light;

        // Subtle Phong/Envmap sheen on metal walls, glass windows, & wet stone
        if (has_phong || has_envmap) {
            float lm_gate = clamp(dot(lm, vec3(0.3, 0.6, 0.1)) * 1.4, 0.08, 1.2);
            float fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 3.8);
            float spec = pow(max(dot(n, half_v), 0.0), 28.0);
            lit += sun_col * (spec * max(spec_mask, 0.22) * 0.38 * lm_gate);
            if (has_envmap) {
                vec3 sky_refl = sdr_to_hdr(sample_skybox(reflect(-view_dir, n)));
                float env_w = is_translucent ? (0.18 + 0.45 * fresnel) : (0.05 + 0.18 * fresnel);
                lit += sky_refl * (max(spec_mask, 0.25) * env_w * lm_gate);
            }
        }

        if (is_selfillum) {
            float glow = clamp(albedo.a, 0.25, 1.0);
            lit = mix(lit, albedo.rgb * 2.05, glow);
        }
        if (is_translucent) {
            out_alpha = (albedo_id == 0u) ? mat_alpha : clamp(albedo.a * mat_alpha, 0.0, 1.0);
            if (out_alpha < 0.02) {
                discard;
            }
        }
    }

    if (is_additive) {
        float lum = max(lit.r, max(lit.g, lit.b));
        out_alpha = clamp(lum * mat_alpha, 0.0, 0.85);
    }

    // Map-authentic atmospheric fog from `env_fog_controller` (tonemapped cleanly in final HDR composite pass!)
    float dist = length(v_world_pos - u_scene.cam_pos_pad.xyz);
    float fog_start = u_scene.sun_color_fog_start.w;
    float fog_end = max(u_scene.ambient_fog_end.w, fog_start + 500.0);
    float fog_max = u_scene.fog_color_density.w;
    float fog = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 1.0) * fog_max;
    vec3 fog_hdr = sdr_to_hdr(u_scene.fog_color_density.rgb);
    out_color = vec4(mix(lit, fog_hdr, fog), out_alpha);
}
