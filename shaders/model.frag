#version 460
#extension GL_EXT_nonuniform_qualifier : require
#ifdef RT_HYBRID
#extension GL_EXT_ray_query : require
#extension GL_GOOGLE_include_directive : require
#endif

layout(set = 0, binding = 0) uniform sampler u_world_sampler;
#ifdef RT_HYBRID
layout(set = 0, binding = 1) uniform sampler2DArray u_lightmap;
#endif
layout(set = 0, binding = 2) uniform texture2D u_textures[];
layout(set = 0, binding = 4) uniform sampler u_clamp_sampler;
layout(set = 0, binding = 5) uniform textureCube u_cubemaps[];
#ifdef STYLE_CUSTOM
float ign_model(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}
#endif

layout(set = 0, binding = 3) uniform SceneUniforms {
    vec4 sun_dir_has_sky;
    vec4 sun_color_fog_start;
    vec4 ambient_fog_end;
    vec4 fog_color_density;
    uvec4 sky_ids_0;
    uvec4 sky_ids_1;
    vec4 sky_vscale_0;
    vec4 sky_vscale_1;
    vec4 cam_pos_pad;
    mat4 view_proj;
    uvec4 dlight_info;
    vec4 dlight_pos_rad[16];
    vec4 dlight_col[16];
    uvec4 fx_tex_ids;
    vec4 shadow_col_exposure;
    vec4 cubemap_probes[16];
#ifdef STYLE_CUSTOM
    vec4 st_world_albedo;
    vec4 st_world_clay;
    vec4 st_world_lm;
    vec4 st_world_surf;
    vec4 st_world_misc;     // z = fog_power, w = fog_enabled
    vec4 st_water_params;
    vec4 st_water_extra;    // y = shadow_opacity, z = shadow_filter_scale, w = shadow_bias_scale
    vec4 st_model_albedo;   // xyz = tint, w = sat
    vec4 st_model_light;    // x = amb_scale, y = sun_scale, z = key_scale, w = lightwarp_mix
    vec4 st_model_spec;     // x = phong_boost, y = phong_exp, z = rim_boost, w = rim_exp
    vec4 st_model_rim_tint; // xyz = rim_tint, w = rim_ambient_add
    vec4 st_model_misc;     // x = env_scale, y = lod_bias, z = albedo_scale, w = cel_softness
    vec4 st_model_fx;       // x = uber_scale, y = burn_scale, z = vm_brightness, w = vm_sat
    vec4 st_fx_params;
    vec4 st_sky_params;
    vec4 st_sky_extra;
    uvec4 st_flags;         // x = bit0: sky_solid, bit1: shadow_9tap; y = cel_bands
    vec4 st_rt_refl;        // x = refl_str, y = refl_rough, z = water_refl, w = uber_refl
    vec4 st_rt_shadow;      // x = sun_shadows, y = cone_tan, z = dlight_shadows, w = wetness
    vec4 st_rt_ao_gi;       // x = ao_str, y = ao_rad, z = gi_str, w = gi_rad
    uvec4 st_rt_flags;      // x = bit0: rt_active, bit1: dyn_models; y = shadow_samples, z = ao_samples, w = frame
#endif
} u_scene;

layout(set = 1, binding = 0) uniform texture2D u_char_textures[];

struct GpuModelMaterial {
    vec4 phong_params;   // x = phong_exp, y = phong_boost, z = phong_exp_factor, w = phong_albedo_tint
    vec4 fresnel_rim;    // xyz = phong_fresnel_ranges, w = rimlight_exponent
    vec4 env_rim_tint;   // xyz = envmap_tint, w = rimlight_boost
    uvec4 tex_slots;     // x = lightwarp_slot, y = phong_exp_tex_slot, z = extra_flags, w = selfillum_tint_rgb8 | (detail_scale_q4 << 24)
    vec4 scroll_vel;     // xy = $basetexturetransform scroll vel, zw = $texture2transform scroll vel
    vec4 fx_params;      // x = sine_period (or sif_min), y = sine_min (or sif_max), z = sine_max (or sif_exp), w = base $alpha
    vec4 fx_color;       // xyz = VMT $color/$color2 tint, w = $detailblendfactor
    uvec4 fx_slots;      // x = $texture2 / $detail / anim_bump meta, y = char_cubemap_slot, z = packed_tex, w = packed_flags
};

layout(set = 1, binding = 2, std430) readonly buffer ModelMaterials {
    GpuModelMaterial u_materials[];
};

layout(set = 1, binding = 3) uniform textureCube u_char_cubemaps[];
#ifdef MODEL_CLOAK
layout(set = 1, binding = 4) uniform sampler2D u_refract_bg;
#endif

#ifdef RT_HYBRID
#define RT_SET 3
#include "rt_common.glsl"
#endif

layout(push_constant) uniform ModelPush {
    mat4 model;           // 64B
    vec4 tint_uber;       // 16B: rgb = tint multiplier, a = crit/ready glow (0.0 for invuln)
    vec4 amb_top_sun;     // 16B: rgb = VRAD leaf upper ambient, a = sun visibility [0..1]
    vec4 amb_bot_burn;    // 16B: rgb = VRAD leaf lower ambient, a = BurnLevel [0..1]
    uint bone_offset;     // 4B:  0xFFFFFFFF = rigid unskinned model
    uint cubemap_id;      // 4B:  nearest baked BSP env_cubemap slot + packed local key light
    uint burn_packed;     // 4B:  (burn_tex_id & 0xFFF) | ((cols & 0x3F) << 12) | ((frames & 0xFF) << 18) | (paint << 26)
    uint override_invuln; // 4B:  (override_mat_id & 0xFFFF) | ((invuln_state & 0xFF) << 16) | (shadow_slot << 24)
} pc;

// Per-player hardware depth shadow atlas + 32x32 XY bitmask grid (allows payload carts,
// buildings, dynamic props, & other players to receive shadows with zero self-shadowing).
struct GpuPlayerShadow {
    vec4 row_u;
    vec4 row_v;
    vec4 row_z;
    vec4 tile_falloff;
    vec4 params;
};

layout(set = 2, binding = 0) uniform sampler2DShadow u_shadow_atlas;
layout(set = 2, binding = 1, std430) readonly buffer ShadowData {
    uvec4 header;
    vec4 shadow_dir_pad;
    vec4 shadow_col_pad;
    vec4 grid_bounds;
    vec4 union_z_max;
    GpuPlayerShadow shadows[32];
    uint grid[1024];
} u_shadows;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in flat uint v_tex_id;
layout(location = 4) in flat uint v_flags;

layout(location = 0) out vec4 out_color;

vec3 perturb_normal_from_uv(vec3 N, vec3 world_pos, vec2 uv, vec3 ts_n, float strength) {
    vec3 dp1 = dFdx(world_pos);
    vec3 dp2 = dFdy(world_pos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    float det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(det) < 1e-8) {
        return N;
    }
    float s = (det >= 0.0) ? 1.0 : -1.0;
    vec3 T = (dp1 * duv2.y - dp2 * duv1.y) * s;
    vec3 B = (dp2 * duv1.x - dp1 * duv2.x) * s;
    T -= N * dot(N, T);
    B -= N * dot(N, B);
    float t2 = dot(T, T);
    float b2 = dot(B, B);
    if (t2 < 1e-12 || b2 < 1e-12) {
        return N;
    }
    T *= inversesqrt(t2);
    B *= inversesqrt(b2);
    return normalize(T * (ts_n.x * strength) + B * (ts_n.y * strength) + N * max(ts_n.z, 0.15));
}

vec3 sample_skybox_fallback(vec3 dir) {
    if (u_scene.sun_dir_has_sky.w < 0.5) {
        vec3 d = normalize(dir);
        return mix(u_scene.fog_color_density.rgb, u_scene.ambient_fog_end.rgb, clamp(d.z * 0.5 + 0.5, 0.0, 1.0));
    }
    vec3 d = dir;
    vec3 ad = abs(d);
    uint tex_id;
    float v_scale;
    vec2 uv;
    if (ad.x >= ad.y && ad.x >= ad.z) {
        if (d.x > 0.0) {
            tex_id = u_scene.sky_ids_0.x; v_scale = u_scene.sky_vscale_0.x;
            uv = vec2((-d.y / d.x) * 0.5 + 0.5, (-d.z / d.x) * 0.5 + 0.5);
        } else {
            tex_id = u_scene.sky_ids_0.z; v_scale = u_scene.sky_vscale_0.z;
            uv = vec2((-d.y / d.x) * 0.5 + 0.5, (d.z / d.x) * 0.5 + 0.5);
        }
    } else if (ad.y >= ad.x && ad.y >= ad.z) {
        if (d.y > 0.0) {
            tex_id = u_scene.sky_ids_0.y; v_scale = u_scene.sky_vscale_0.y;
            uv = vec2((d.x / d.y) * 0.5 + 0.5, (-d.z / d.y) * 0.5 + 0.5);
        } else {
            tex_id = u_scene.sky_ids_0.w; v_scale = u_scene.sky_vscale_0.w;
            uv = vec2((d.x / d.y) * 0.5 + 0.5, (d.z / d.y) * 0.5 + 0.5);
        }
    } else {
        if (d.z > 0.0) {
            tex_id = u_scene.sky_ids_1.x; v_scale = u_scene.sky_vscale_1.x;
            uv = vec2((-d.y / d.z) * 0.5 + 0.5, (d.x / d.z) * 0.5 + 0.5);
        } else {
            tex_id = u_scene.sky_ids_1.y; v_scale = u_scene.sky_vscale_1.y;
            uv = vec2((d.y / d.z) * 0.5 + 0.5, (d.x / d.z) * 0.5 + 0.5);
        }
    }
    uv.x = clamp(uv.x, 0.002, 0.998);
    uv.y = clamp(uv.y * v_scale, 0.002, 0.998);
    return textureLod(sampler2D(u_textures[nonuniformEXT(tex_id)], u_clamp_sampler), uv, 0.0).rgb;
}

vec3 sample_entity_env(vec3 refl_dir, float lod) {
#ifdef MODEL_PORTRAIT
    vec3 d = normalize(refl_dir);
    return mix(u_scene.fog_color_density.rgb, u_scene.ambient_fog_end.rgb, clamp(d.z * 0.5 + 0.5, 0.0, 1.0));
#else
    if (u_scene.dlight_info.z != 0u) {
        uint cm_slot = pc.cubemap_id & 0xFFu;
        vec3 c = textureLod(samplerCube(u_cubemaps[cm_slot], u_clamp_sampler), refl_dir, lod).rgb;
        return min(c, vec3(6.0));
    }
    return sample_skybox_fallback(refl_dir);
#endif
}

// Decode 16-bit octahedral unit direction stored in `v_cubemap_id` bits 8..23.
vec3 decode_oct_dir(uint packed_u16) {
    float ex = (float(packed_u16 & 0xFFu) * (2.0 / 255.0)) - 1.0;
    float ey = (float((packed_u16 >> 8u) & 0xFFu) * (2.0 / 255.0)) - 1.0;
    vec3 v = vec3(ex, ey, 1.0 - abs(ex) - abs(ey));
    if (v.z < 0.0) {
        vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

vec3 eval_lightwarp(uint lightwarp_id, bool use_halflambert, float ndotl_raw) {
    float ndotl_pos = max(ndotl_raw, 0.0);
    float warp_u = use_halflambert ? clamp(ndotl_raw * 0.5 + 0.5, 0.0, 1.0) : ndotl_pos;
    if (lightwarp_id != 0u) {
        return 2.0 * textureLod(
            sampler2D(u_char_textures[nonuniformEXT(lightwarp_id)], u_clamp_sampler),
            vec2(clamp(warp_u, 0.004, 0.996), 0.5),
            0.0
        ).rgb;
    } else if (use_halflambert) {
        return vec3(warp_u * warp_u);
    }
    return vec3(ndotl_pos);
}

// Exact Valve piecewise quadratic Fresnel (`common_vertexlitgeneric_dx9.h` `Fresnel(N, V, ranges)`)
float valve_fresnel(float ndotv, vec3 ranges) {
    float f = 1.0 - ndotv;
    f = f * f;
    return (f > 0.5) ? mix(ranges.y, ranges.z, 2.0 * f - 1.0) : mix(ranges.x, ranges.y, 2.0 * f);
}

vec3 eval_dlights(vec3 world_pos, vec3 n) {
    uint count = min(u_scene.dlight_info.x, 16u);
    if (count == 0u) {
        return vec3(0.0);
    }
    if (world_pos.x < u_scene.dlight_col[0].w || world_pos.x > u_scene.dlight_col[3].w ||
        world_pos.y < u_scene.dlight_col[1].w || world_pos.y > u_scene.dlight_col[4].w ||
        world_pos.z < u_scene.dlight_col[2].w || world_pos.z > u_scene.dlight_col[5].w) {
        return vec3(0.0);
    }
#ifdef RT_HYBRID
    bool is_vm = (u_scene.dlight_info.w & 0x40000000u) != 0u;
    bool rt_dl_ok = ((u_scene.st_rt_flags.x & 1u) != 0u) && !is_vm && (u_scene.st_rt_shadow.z > 0.001);
    float rt_dl_str = clamp(u_scene.st_rt_shadow.z, 0.0, 1.0);
#endif
    vec3 acc = vec3(0.0);
    for (uint i = 0u; i < count; ++i) {
        vec3 to_l = u_scene.dlight_pos_rad[i].xyz - world_pos;
        float inv_r = u_scene.dlight_pos_rad[i].w;
        float d2 = dot(to_l, to_l);
        if (d2 * (inv_r * inv_r) < 1.0) {
            float inv_d = inversesqrt(max(d2, 1e-6));
            float dist = d2 * inv_d;
            float atten = 1.0 - dist * inv_r;
            atten = atten * atten;
            vec3 ldir = to_l * inv_d;
            float ndl = clamp(dot(n, ldir) * 0.65 + 0.35, 0.15, 1.0);
#ifdef RT_HYBRID
            float vis = 1.0;
            if (rt_dl_ok && dist > 10.0) {
                // World & moving doors block explosions through walls cleanly without self-shadowing muzzle flashes
                bool occ = rt_trace_occluded(
                    world_pos + n * 1.5,
                    ldir,
                    0.5,
                    max(dist - 5.0, 1.0),
                    RT_MASK_WORLD | RT_MASK_SUBMODEL
                );
                vis = occ ? (1.0 - rt_dl_str) : 1.0;
            }
            acc += u_scene.dlight_col[i].rgb * (atten * ndl * vis);
#else
            acc += u_scene.dlight_col[i].rgb * (atten * ndl);
#endif
        }
    }
    return acc;
}

vec3 eval_player_shadows(vec3 wp, vec3 geo_n, uint skip_slot) {
    if (u_shadows.header.x == 0u || skip_slot == 0xFFu) {
        return vec3(1.0);
    }
    float ndotl_s = dot(geo_n, -u_shadows.shadow_dir_pad.xyz);
    if (ndotl_s <= 0.02) {
        return vec3(1.0);
    }
    if (wp.x < u_shadows.grid_bounds.x || wp.x > u_shadows.union_z_max.z ||
        wp.y < u_shadows.grid_bounds.y || wp.y > u_shadows.union_z_max.w ||
        wp.z < u_shadows.union_z_max.x || wp.z > u_shadows.union_z_max.y) {
        return vec3(1.0);
    }
    int gx = clamp(int((wp.x - u_shadows.grid_bounds.x) * u_shadows.grid_bounds.z), 0, 31);
    int gy = clamp(int((wp.y - u_shadows.grid_bounds.y) * u_shadows.grid_bounds.w), 0, 31);
    uint mask = u_shadows.grid[(gy << 5) + gx];
    if (skip_slot != 0u && skip_slot <= 32u) {
        mask &= ~(1u << (skip_slot - 1u));
    }
    if (mask == 0u) {
        return vec3(1.0);
    }

    vec2 tile_scale = vec2(u_shadows.shadow_dir_pad.w, u_shadows.shadow_col_pad.w);
    const float inv_tile = 1.0 / 256.0;
    float slope_bias = 1.0 + 1.25 * (1.0 - ndotl_s);
    float max_cov = 0.0;

    while (mask != 0u) {
        uint si = findLSB(mask);
        mask &= mask - 1u;
        vec4 sp = u_shadows.shadows[si].params;
        if (wp.z < sp.z || wp.z > sp.w) {
            continue;
        }
        vec4 row_u = u_shadows.shadows[si].row_u;
        vec4 row_v = u_shadows.shadows[si].row_v;
        float u = dot(row_u.xyz, wp) + row_u.w;
        float v = dot(row_v.xyz, wp) + row_v.w;
        if (u <= 0.01 || u >= 0.99 || v <= 0.01 || v >= 0.99) {
            continue;
        }
        vec4 row_z = u_shadows.shadows[si].row_z;
        float z_ndc = dot(row_z.xyz, wp) + row_z.w;
        if (z_ndc <= 0.0 || z_ndc >= 1.0) {
            continue;
        }
        vec4 tf = u_shadows.shadows[si].tile_falloff;
        float falloff = 1.0 - clamp((z_ndc - tf.z) * tf.w, 0.0, 1.0);
        if (falloff <= 0.002) {
            continue;
        }
        float ref_z = z_ndc - sp.x * slope_bias;
        float r = mix(1.75, 0.85, falloff) * inv_tile;
        vec2 t0 = tf.xy;
        vec2 auv = t0 + vec2(u, v) * tile_scale;
        vec2 lo = t0 + vec2(0.006) * tile_scale;
        vec2 hi = t0 + vec2(0.994) * tile_scale;

#ifdef STYLE_CUSTOM
        ref_z = z_ndc - sp.x * slope_bias * max(u_scene.st_water_extra.w, 0.1);
        r *= max(u_scene.st_water_extra.z, 0.15);
        float lit;
        if ((u_scene.st_flags.x & 2u) != 0u) {
            float rot = ign_model(gl_FragCoord.xy) * 6.2831853;
            float s_acc = 0.0;
            const float GOLDEN = 2.39996323;
            for (int ti = 0; ti < 9; ++ti) {
                float vr = sqrt((float(ti) + 0.5) / 9.0) * (r * 1.45);
                float va = float(ti) * GOLDEN + rot;
                vec2 off = vec2(cos(va), sin(va)) * (vr * tile_scale);
                s_acc += texture(u_shadow_atlas, vec3(clamp(auv + off, lo, hi), ref_z));
            }
            lit = s_acc * (1.0 / 9.0);
        } else {
            vec2 ao1 = vec2(0.95, 0.35) * (r * tile_scale);
            vec2 ao2 = vec2(-0.35, 0.95) * (r * tile_scale);
            lit = texture(u_shadow_atlas, vec3(clamp(auv,       lo, hi), ref_z));
            lit += texture(u_shadow_atlas, vec3(clamp(auv + ao1, lo, hi), ref_z));
            lit += texture(u_shadow_atlas, vec3(clamp(auv - ao1, lo, hi), ref_z));
            lit += texture(u_shadow_atlas, vec3(clamp(auv + ao2, lo, hi), ref_z));
            lit += texture(u_shadow_atlas, vec3(clamp(auv - ao2, lo, hi), ref_z));
            lit *= 0.2;
        }
        float cov = (1.0 - lit) * falloff * sp.y;
#else
        vec2 ao1 = vec2(0.95, 0.35) * (r * tile_scale);
        vec2 ao2 = vec2(-0.35, 0.95) * (r * tile_scale);

        float lit = texture(u_shadow_atlas, vec3(clamp(auv,       lo, hi), ref_z));
        lit +=      texture(u_shadow_atlas, vec3(clamp(auv + ao1, lo, hi), ref_z));
        lit +=      texture(u_shadow_atlas, vec3(clamp(auv - ao1, lo, hi), ref_z));
        lit +=      texture(u_shadow_atlas, vec3(clamp(auv + ao2, lo, hi), ref_z));
        lit +=      texture(u_shadow_atlas, vec3(clamp(auv - ao2, lo, hi), ref_z));

        float cov = (1.0 - lit * 0.2) * falloff * sp.y;
#endif
        max_cov = max(max_cov, cov);
        if (max_cov >= 0.995) {
            break;
        }
    }

    if (max_cov <= 0.001) {
        return vec3(1.0);
    }
    float n_fade = smoothstep(0.02, 0.22, ndotl_s);
#ifdef STYLE_CUSTOM
    float sh_cov = clamp(max_cov * n_fade * u_scene.st_water_extra.y, 0.0, 1.0);
    return mix(vec3(1.0), u_shadows.shadow_col_pad.rgb, sh_cov);
#else
    return mix(vec3(1.0), u_shadows.shadow_col_pad.rgb, max_cov * n_fade);
#endif
}

void main() {
    uint burn_packed     = pc.burn_packed;
    uint override_invuln = pc.override_invuln;
#ifdef MODEL_FAST
    const uint override_mat_id = 0u;
    const uint invuln_state    = 0u;
#else
    uint override_mat_id = override_invuln & 0xFFFFu;
    uint invuln_state    = (override_invuln >> 16u) & 0xFFu;
#endif
    uint shadow_slot     = (override_invuln >> 24u) & 0xFFu;

    uint tex_packed   = v_tex_id;
    uint flags_packed = v_flags;
#ifndef MODEL_FAST
    if (override_mat_id != 0u) {
        // Exact Valve `modelrender->ForcedMaterialOverride(*pOwner->GetInvulnMaterialRef())`
        // for Ubered third-person weapons, wearables/cosmetics, and POV viewmodels!
        uvec2 ov_tf = u_materials[override_mat_id].fx_slots.zw;
        tex_packed   = ov_tf.x;
        flags_packed = ov_tf.y;
    }
#endif

    uint albedo_id = tex_packed & 0xFFFFu;
    uint bump_id   = tex_packed >> 16u;
    uint flags     = flags_packed & 0xFFFFu;
    uint mat_id    = flags_packed >> 16u;

    // Lazy field loads from `u_materials[mat_id]` instead of loading all 128B into VGPRs upfront!
    uvec4 tex_slots   = u_materials[mat_id].tex_slots;
    uint lightwarp_id = tex_slots.x;
    uint phong_exp_id = tex_slots.y;
    uint extra_flags  = tex_slots.z;

#ifdef OPAQUE_ONLY
    const bool is_alphatest        = false;
    const bool is_nocull           = false;
    const bool is_additive         = false;
    const bool is_translucent      = false;
    const bool is_modulate         = false;
    const bool is_mod2x            = false;
    const bool is_refract_glass    = false;
#elif defined(MODEL_NOCULL)
    bool is_alphatest              = (flags &   1u) != 0u;
    bool is_nocull                 = (flags &   4u) != 0u;
    const bool is_additive         = false;
    const bool is_translucent      = false;
    const bool is_modulate         = false;
    const bool is_mod2x            = false;
    const bool is_refract_glass    = false;
#else
    bool is_alphatest        = (flags &   1u) != 0u;
    bool is_nocull           = (flags &   4u) != 0u;
    bool is_additive         = (extra_flags &  128u) != 0u;
    bool is_translucent      = (extra_flags &  256u) != 0u;
    bool is_modulate         = (extra_flags &  512u) != 0u;
    bool is_mod2x            = (extra_flags & 1024u) != 0u;
    bool is_refract_glass    = (extra_flags & 262144u) != 0u;
#endif
    bool is_selfillum        = (flags &   2u) != 0u;
    bool has_phong           = (flags &   8u) != 0u;
    bool basemap_phong       = (flags &  16u) != 0u;
    bool has_rimlight        = (flags &  32u) != 0u;
    bool has_envmap          = (flags &  64u) != 0u;
    bool blend_tint_a        = (flags & 128u) != 0u;

    bool use_halflambert     = (extra_flags &     1u) != 0u;
    bool use_rimmask         = (extra_flags &     2u) != 0u;
    bool norm_alpha_envmask  = (extra_flags &     4u) != 0u;
    bool base_alpha_envmask  = (extra_flags &     8u) != 0u;
#ifdef MODEL_FAST
    const bool has_burn_detail       = false;
    const bool is_unlit              = false;
    const bool is_two_texture        = false;
    const bool sine_color            = false;
    const bool sine_alpha            = false;
    const bool has_selfillum_fresnel = false;
    const bool has_invuln_proxy      = false;
    const bool has_anim_bump         = false;
    const bool has_detail_add_si     = false;
    const bool has_anim_base         = false;
#else
    bool has_burn_detail     = (extra_flags &    16u) != 0u;
    bool is_unlit            = (extra_flags &    32u) != 0u;
    bool is_two_texture      = (extra_flags &    64u) != 0u;
    bool sine_color          = (extra_flags &  2048u) != 0u;
    bool sine_alpha          = (extra_flags &  4096u) != 0u;
    bool has_selfillum_fresnel = (extra_flags &  8192u) != 0u;
    bool has_invuln_proxy      = (extra_flags & 16384u) != 0u;
    bool has_anim_bump         = (extra_flags &  32768u) != 0u;
    bool has_detail_add_si     = (extra_flags &  65536u) != 0u;
    bool has_anim_base         = (extra_flags & 2097152u) != 0u;
#endif
    bool clamp_uv              = (extra_flags & 131072u) != 0u;
    bool has_item_tint         = (extra_flags & 524288u) != 0u;
    bool has_selfillum_mask    = (extra_flags & 1048576u) != 0u;
    bool has_item_paint        = (burn_packed & 0x04000000u) != 0u;

#if !defined(OPAQUE_ONLY) && !defined(MODEL_NOCULL)
    // Exact Source Engine backface culling on blended passes (`$nocull 0` culls inward faces
    // so additive/mod2x holograms & glass never double-draw their backfaces!).
    if ((is_translucent || is_additive || is_modulate) && !is_nocull && !gl_FrontFacing) {
        discard;
    }
#endif

#ifdef MODEL_FAST
    const float cur_time = 0.0;
    const vec4 scroll_vel = vec4(0.0);
    vec2 uv1 = v_uv;
#else
    float cur_time = max(u_scene.cam_pos_pad.w, 0.0);
    vec4 scroll_vel = u_materials[mat_id].scroll_vel;
    vec2 uv1 = v_uv + scroll_vel.xy * cur_time;
#endif

    // Exact Valve `CSineProxy` (`mathproxy.cpp:412-414`) — only evaluated when sine_color/sine_alpha is active!
    float sine_val = 1.0;
    if ((sine_color || sine_alpha) && !has_selfillum_fresnel) {
        vec3 s_params = u_materials[mat_id].fx_params.xyz;
        if (s_params.x > 0.0001) {
            float s01 = sin(6.28318530718 * (cur_time / s_params.x)) * 0.5 + 0.5;
            sine_val = mix(s_params.y, s_params.z, s01);
        }
    }
    vec3 mat_col = (is_modulate || is_unlit || is_refract_glass || has_item_tint || blend_tint_a)
        ? u_materials[mat_id].fx_color.rgb
        : vec3(1.0);
    float mat_alpha = (is_modulate || is_unlit || is_additive || is_translucent)
        ? u_materials[mat_id].fx_params.w
        : 1.0;
    if (sine_color) {
        // Valve `SetModulationPixelShaderDynamicState_LinearColorSpace`: GammaToLinear
        mat_col *= pow(clamp(sine_val, 0.0, 2.0), 2.2);
    }
    if (sine_alpha) {
        mat_alpha = clamp(sine_val, 0.0, 1.0);
    }

#ifndef MODEL_FAST
    // Exact Valve PS2b range fog (`common_ps_fxc.h:234-272` + `shaderapidx8.cpp:5870`):
    // `proj_z = 1 / gl_FragCoord.w` is view-space depth `-z_eye`; squared factor `fog_f * fog_f`!
    vec3 to_cam = u_scene.cam_pos_pad.xyz - v_world_pos;
    float cam_d2 = dot(to_cam, to_cam);
    float inv_cam_d = inversesqrt(max(cam_d2, 1e-8));
    vec3 view_dir = to_cam * inv_cam_d;
    float proj_z = 1.0 / max(gl_FragCoord.w, 1e-6);
    float fog_start = u_scene.sun_color_fog_start.w;
    float fog_f = clamp(min(u_scene.fog_color_density.w, (proj_z - fog_start) * u_scene.ambient_fog_end.w), 0.0, 1.0);
#ifdef STYLE_CUSTOM
    float fog = (u_scene.st_world_misc.w > 0.5) ? pow(fog_f, max(u_scene.st_world_misc.z, 0.1)) : 0.0;
#else
    float fog = fog_f * fog_f;
#endif
    float inv_exp = u_scene.sky_vscale_1.w;
#endif

#if !defined(OPAQUE_ONLY) && !defined(MODEL_NOCULL)
    // Exact Valve `Modulate` shader (`modulate_dx9.cpp` + `modulate_ps2x.fxc`):
    // Hardware blend is `(DST_COLOR, SRC_COLOR)` => `FB = 2 * out_rgb * FB` (`0.5` = identity).
    // Texture is loaded UNORM (non-sRGB) matching Valve's `LoadTexture(BASETEXTURE)`!
    if (is_modulate) {
        vec4 tex = texture(sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv1);
        vec4 mod_c = clamp(tex * vec4(mat_col * pc.tint_uber.rgb, mat_alpha), 0.0, 1.0);
        vec3 mod_srgb = is_mod2x
            ? mix(vec3(0.5), mod_c.rgb, mod_c.a)
            : (0.5 * mix(vec3(1.0), mod_c.rgb, mod_c.a));
        // Valve `FogToGrey()` for mod2x / neutral 0.5 for shared mod2x pipeline
        vec3 fogged = mix(mod_srgb, vec3(0.5), fog);
        // Valve `Modulate_DX9` (`modulate_dx9.cpp:144-156`) leaves `EnableSRGBWrite` OFF, so `2 * fogged`
        // multiplies the gamma-encoded framebuffer; equivalent linear HDR multiplier is `(2 * fogged)^2.2`.
        vec3 out_rgb = 0.5 * pow(clamp(2.0 * fogged, 0.0, 2.0), vec3(2.2));
        out_color = vec4(out_rgb, 1.0);
        return;
    }
#endif

#ifndef MODEL_FAST
    // Exact Valve `UnlitGeneric` / `UnLitTwoTexture` shader (`unlittwotexture_dx9.cpp` + `unlittwotexture_ps2x.fxc`)!
    if (is_unlit) {
        vec4 t0 = texture(sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv1);
        vec3 unlit_tint = has_item_paint
            ? ((has_item_tint || blend_tint_a) ? pc.tint_uber.rgb : mat_col)
            : (mat_col * pc.tint_uber.rgb);
        vec3 rgb = t0.rgb * unlit_tint;
        float a = t0.a * mat_alpha;
        if (is_two_texture) {
            uint tex2_id = u_materials[mat_id].fx_slots.x;
            if (tex2_id != 0u) {
                vec2 uv2 = v_uv + scroll_vel.zw * cur_time;
                vec4 t1 = texture(sampler2D(u_char_textures[nonuniformEXT(tex2_id)], u_world_sampler), uv2);
                rgb *= t1.rgb;
            }
            // Exact Valve `unlittwotexture_ps2x.fxc:70`: `float alpha = 1.0f;`
            a = 1.0;
        }
        // Compensate map tonemap exposure (`TONEMAP_SCALE_LINEAR` parity with `fx.frag`!)
        rgb *= inv_exp;
#ifdef OPAQUE_ONLY
        vec3 fog_hdr = u_scene.fog_color_density.rgb;
        out_color = vec4(mix(rgb, fog_hdr, fog), 1.0);
#elif defined(MODEL_NOCULL)
        if (is_alphatest && a < 0.35) {
            discard;
        }
        vec3 fog_hdr = u_scene.fog_color_density.rgb;
        out_color = vec4(mix(rgb, fog_hdr, fog), 1.0);
#else
        if (is_additive) {
            // Exact Valve `DefaultFog()`: additive fogs to BLACK `(0, 0, 0)`!
            rgb *= clamp(a, 0.0, 1.0) * (1.0 - fog);
            if (max(rgb.r, max(rgb.g, rgb.b)) < 0.001) {
                discard;
            }
            out_color = vec4(rgb, 1.0);
        } else {
            if (is_alphatest && a < 0.35) {
                discard;
            }
            float out_a = is_translucent ? clamp(a, 0.0, 1.0) : 1.0;
            if (is_translucent && out_a < 0.01) {
                discard;
            }
            vec3 fog_hdr = u_scene.fog_color_density.rgb;
            out_color = vec4(mix(rgb, fog_hdr, fog), out_a);
        }
#endif
        return;
    }
#endif // !MODEL_FAST

#ifdef MODEL_CLOAK
    // Full cloak fast path (`cloak_q == 63` => `cloak_factor == 1.0`, `refr_scale == 0.0`, `blur_amt == 0.0`):
    // Output is exact 1-tap `u_refract_bg` with zero lighting, bump, or 9-tap blur overhead!
    uint cloak_q_pre = (invuln_state >= 16u && invuln_state < 208u) ? ((invuln_state - 16u) % 64u) : 0u;
    bool cloak_full_refract = (invuln_state >= 16u && invuln_state < 208u && cloak_q_pre >= 28u);
    if (cloak_q_pre == 63u && invuln_state >= 16u && invuln_state < 208u && !(is_alphatest && !blend_tint_a)) {
        vec2 bg_sz = max(vec2(textureSize(u_refract_bg, 0)), vec2(1.0));
        vec2 refr_uv = clamp(gl_FragCoord.xy / bg_sz, vec2(0.002), vec2(0.998));
        out_color = vec4(textureLod(u_refract_bg, refr_uv, 0.0).rgb, 1.0);
        return;
    }
#endif

    vec4 albedo = vec4(1.0);
#ifdef MODEL_CLOAK
    bool need_albedo = !cloak_full_refract || (is_alphatest && !blend_tint_a);
    if (need_albedo) {
#endif
    if (is_refract_glass) {
        albedo = vec4(mat_col, 1.0);
    } else if (has_anim_base) {
        uint ab_meta = u_materials[mat_id].fx_slots.x;
        uint n_frames = max(ab_meta & 0xFFu, 1u);
        uint cols = max((ab_meta >> 8u) & 0xFFu, 1u);
        float fps = float(max((ab_meta >> 16u) & 0xFFFFu, 1u)) * (1.0 / 16.0);
        uint rows = (n_frames + cols - 1u) / cols;
        uint fi = uint(mod(floor(cur_time * fps), float(n_frames)));
        uint col = fi % cols;
        uint row = fi / cols;
        vec2 tex_sz = vec2(textureSize(sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_clamp_sampler), 0));
        vec2 cell_px = tex_sz / vec2(float(cols), float(rows));
        vec2 tile_px = max(cell_px - vec2(4.0), vec2(1.0));
        vec2 tile_uv = fract(uv1);
        vec2 atlas_uv = (vec2(float(col), float(row)) * cell_px + vec2(2.0) + tile_uv * tile_px) / tex_sz;
        albedo = textureLod(sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_clamp_sampler), atlas_uv, 0.0);
    } else if (clamp_uv) {
        albedo = texture(sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_clamp_sampler), uv1);
    } else {
#ifdef STYLE_CUSTOM
        float m_lod_b = u_scene.st_model_misc.y;
        if (abs(m_lod_b) > 1e-4) {
            albedo = texture(sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv1, m_lod_b);
        } else {
            albedo = texture(sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv1);
        }
#else
        albedo = texture(sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv1);
#endif
    }

#ifndef OPAQUE_ONLY
    if (is_alphatest && !blend_tint_a && albedo.a < 0.35) {
        discard;
    }
#endif
#ifdef MODEL_CLOAK
    }
#endif

    vec3 geo_n = normalize(v_normal);
#ifndef OPAQUE_ONLY
    if (is_nocull && !gl_FrontFacing) {
        geo_n = -geo_n;
    }
#endif

    // Real VMT $bumpmap tangent-space normal perturbation + Phong/Envmap mask!
    // Supports both static normal maps and animated multi-frame normal atlases
    // (e.g. Ubercharge 60-frame 70 FPS `water/tfwater001_normal.vtf`)!
    vec3 n = geo_n;
    float bump_alpha = 1.0;
    if (bump_id != 0u) {
        vec4 bsample;
        float bump_strength = (invuln_state >= 16u && invuln_state < 208u) ? 1.0 : 0.78;
        if (has_anim_bump) {
            uint ab_meta = u_materials[mat_id].fx_slots.x;
            uint n_frames = max(ab_meta & 0xFFu, 1u);
            uint cols = max((ab_meta >> 8u) & 0xFFu, 1u);
            float fps = float(max((ab_meta >> 16u) & 0xFFu, 1u));
            uint rows = (n_frames + cols - 1u) / cols;
            uint fi = uint(mod(floor(cur_time * fps), float(n_frames)));
            uint col = fi % cols;
            uint row = fi / cols;
            vec2 tex_sz = vec2(textureSize(sampler2D(u_char_textures[nonuniformEXT(bump_id)], u_clamp_sampler), 0));
            vec2 cell_px = tex_sz / vec2(float(cols), float(rows));
            vec2 tile_px = max(cell_px - vec2(4.0), vec2(1.0));
            vec2 tile_uv = fract(uv1);
            vec2 atlas_uv = (vec2(float(col), float(row)) * cell_px + vec2(2.0) + tile_uv * tile_px) / tex_sz;
            bsample = textureLod(sampler2D(u_char_textures[nonuniformEXT(bump_id)], u_clamp_sampler), atlas_uv, 0.0);
            bump_strength = 1.0;
        } else {
            bsample = texture(sampler2D(u_char_textures[nonuniformEXT(bump_id)], u_world_sampler), uv1);
        }
        vec3 ts_n = vec3(bsample.x * 2.0 - 1.0, -(bsample.y * 2.0 - 1.0), max(bsample.z * 2.0 - 1.0, 0.12));
        n = perturb_normal_from_uv(geo_n, v_world_pos, uv1, normalize(ts_n), bump_strength);
        bump_alpha = bsample.a;
    }

#ifdef MODEL_CLOAK
    // When `cloak_q >= 28` (`cloak_factor >= 29/64`), `fl_lerp == 1.0` for ALL normals/view angles,
    // so skip 100% of lightwarps, shadows, dlights, Phong, rim, cubemaps, selfillum, & burn detail!
    if (cloak_full_refract) {
        uint cloak_mode = (invuln_state - 16u) / 64u;
        float cloak_factor = clamp(float(cloak_q_pre + 1u) * (1.0 / 64.0), 0.0, 1.0);
        vec3 cloak_tint = (cloak_mode == 0u)
            ? vec3(1.0, 0.5, 0.4)
            : ((cloak_mode == 1u) ? vec3(0.4, 0.5, 1.0) : vec3(1.0, 1.0, 1.0));
        vec2 bg_sz = max(vec2(textureSize(u_refract_bg, 0)), vec2(1.0));
        vec2 base_uv = gl_FragCoord.xy / bg_sz;
        vec3 c_refr;
        if (cloak_q_pre == 63u) {
            c_refr = textureLod(u_refract_bg, clamp(base_uv, vec2(0.002), vec2(0.998)), 0.0).rgb;
        } else {
            vec2 vp_nrm = vec2(
                 dot(n, vec3(u_scene.view_proj[0][0], u_scene.view_proj[1][0], u_scene.view_proj[2][0])),
                -dot(n, vec3(u_scene.view_proj[0][1], u_scene.view_proj[1][1], u_scene.view_proj[2][1]))
            );
            float refr_scale = mix(0.10, 0.0, cloak_factor);
            vec2 refr_uv = clamp(base_uv + vp_nrm * refr_scale, vec2(0.002), vec2(0.998));
            float blur_amt = mix(0.05, 0.0, cloak_factor);
            vec2 blur_xy = vec2(blur_amt);
            c_refr = textureLod(u_refract_bg, refr_uv, 0.0).rgb;
            c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2(-0.0876,  0.9703) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
            c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2( 0.5651,  0.4802) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
            c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2( 0.1851,  0.1580) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
            c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2(-0.0617, -0.2616) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
            c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2(-0.5477, -0.6603) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
            c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2( 0.0711, -0.5325) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
            c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2(-0.0751, -0.8954) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
            c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2( 0.4054,  0.6384) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
            c_refr *= (1.0 / 9.0);
            float fl_fresnel = 1.0 - clamp(dot(geo_n, view_dir), 0.0, 1.0);
            c_refr *= mix(fl_fresnel * 0.4 + 0.8, 1.0, cloak_factor * cloak_factor);
            float tint_str = clamp((cloak_factor - 0.75) * 4.0, 0.0, 1.0);
            c_refr *= mix(cloak_tint, vec3(1.0), tint_str);
        }
        out_color = vec4(c_refr, 1.0);
        return;
    }
#endif

    float phong_mask = basemap_phong ? albedo.a : (bump_id != 0u ? bump_alpha : 1.0);

    // Exact Valve `InvulnLevel` + `Sine(period=0.3)` phong boost (selfillum Fresnel params
    // deferred to Step 6 so 3 VGPRs aren't held live across shadows/dlights/Phong/rim/envmap!)
    float eff_phong_boost = has_phong ? u_materials[mat_id].phong_params.y : 0.0;
    if (has_invuln_proxy) {
        eff_phong_boost = (invuln_state == 2u)
            ? (sin(6.28318530718 * (cur_time / 0.3)) * 0.5 + 0.5)
            : 1.0;
    }

    // Exact Valve `ItemTintColor` + `SelectFirstIfNonZero` + `$blendtintbybasealpha` +
    // `$blendtintcoloroverbase` (`econ_wearable.cpp:465`, `vertexlit_and_unlit_generic_ps2x.fxc:340-350`)!
    vec3 eff_tint;
    if (has_item_paint) {
        // Painted cosmetic: override ONLY materials with `ItemTintColor` proxy or `$blendtintbybasealpha`.
        // Non-paintable submeshes (metal clasps, lenses, glowing eyes) keep their own VMT color!
        eff_tint = (has_item_tint || blend_tint_a) ? pc.tint_uber.rgb : vec3(1.0);
    } else {
        // Unpainted / normal: apply per-material linearized `$colortint_base`/`$color2` on tintable
        // cosmetics (including per-skin RED/BLU tints) multiplied by draw tint (`1.0` or crit tint).
        vec3 base_mat_tint = (has_item_tint || blend_tint_a) ? mat_col : vec3(1.0);
        eff_tint = base_mat_tint * pc.tint_uber.rgb;
    }
    vec3 base_rgb;
    if (blend_tint_a) {
        float over_base = float((extra_flags >> 24u) & 0xFFu) * (1.0 / 255.0);
        vec3 tinted = mix(albedo.rgb * eff_tint, eff_tint, over_base);
        base_rgb = mix(albedo.rgb, tinted, albedo.a);
    } else {
        base_rgb = albedo.rgb * eff_tint;
    }
#ifdef STYLE_CUSTOM
    bool is_vm_pass = (u_scene.dlight_info.w & 0x40000000u) != 0u;
    float m_sat = u_scene.st_model_albedo.w * (is_vm_pass ? u_scene.st_model_fx.w : 1.0);
    float m_scl = u_scene.st_model_misc.z * (is_vm_pass ? u_scene.st_model_fx.z : 1.0);
    float m_lum = dot(base_rgb, vec3(0.2126, 0.7152, 0.0722));
    base_rgb = max(mix(vec3(m_lum), base_rgb, m_sat), vec3(0.0)) * u_scene.st_model_albedo.rgb * m_scl;
#endif

    // Evaluate dlights & player/RT shadows BEFORE `view_dir`/key-light/lightwarp/ambient terms
    // to cut ~12 live VGPRs across shadow PCF & dlight traversal (100% identical FP results!)
    float sun_vis = pc.amb_top_sun.a;
#ifdef MODEL_PORTRAIT
    const vec3 dlight = vec3(0.0);
#else
    vec3 dlight = eval_dlights(v_world_pos, n);
#endif
#ifdef NO_PLAYER_SHADOWS
    const vec3 shadow_mul = vec3(1.0);
#elif defined(RT_HYBRID)
    vec3 sun_dir_rt = u_scene.sun_dir_has_sky.xyz;
    float ndotl_pos_rt = max(dot(n, sun_dir_rt), 0.0);
    bool rt_model_ok = (u_scene.st_rt_flags.x & 1u) != 0u;
    vec3 shadow_mul = vec3(1.0);
    if (rt_model_ok && u_scene.st_rt_shadow.x > 0.001 && !is_vm_pass && invuln_state == 0u && shadow_slot != 0xFFu) {
        // True pixel-accurate world + door + player RT shadows across mercenaries & carts!
        if (sun_vis > 0.01 && ndotl_pos_rt > 0.02) {
            float rt_sun_occ = rt_eval_soft_shadow(
                v_world_pos,
                geo_n,
                sun_dir_rt,
                u_scene.st_rt_shadow.y,
                u_scene.st_rt_flags.y,
                RT_MASK_ALL,
                2.0,
                6000.0,
                gl_FragCoord.xy
            );
            sun_vis *= (1.0 - clamp(rt_sun_occ * u_scene.st_rt_shadow.x * u_scene.st_water_extra.y, 0.0, 0.92));
        }
        if (u_scene.st_rt_shadow.x < 0.99) {
            shadow_mul = eval_player_shadows(v_world_pos, geo_n, shadow_slot);
        }
    } else if (invuln_state == 0u && shadow_slot != 0xFFu) {
        shadow_mul = eval_player_shadows(v_world_pos, geo_n, shadow_slot);
    }
#else
    vec3 shadow_mul = (invuln_state == 0u && shadow_slot != 0xFFu)
        ? eval_player_shadows(v_world_pos, geo_n, shadow_slot)
        : vec3(1.0);
#endif

#ifdef MODEL_FAST
    vec3 to_cam = u_scene.cam_pos_pad.xyz - v_world_pos;
    float cam_d2 = dot(to_cam, to_cam);
    vec3 view_dir = to_cam * inversesqrt(max(cam_d2, 1e-8));
#endif
    vec3 sun_dir = u_scene.sun_dir_has_sky.xyz;
    float ndotv = max(dot(n, view_dir), 0.0);
    float ndotl_raw = dot(n, sun_dir);
    float ndotl_pos = max(ndotl_raw, 0.0);

    // Unpack dominant local visible worldlight (direction + linear radiance) from `pc.cubemap_id` bits 8..31
    // so indoor viewmodels, players, and dynamic props get authentic TF2 directional `$lightwarptexture`
    // contrast, `$phong` highlights, and `$rimlight` from real ceiling/wall lamps!
#ifdef MODEL_PORTRAIT
    const float local_key_luma = 0.0;
    const vec3 local_key_dir = vec3(0.0, 0.0, 1.0);
    const float k_ndotl_raw = 0.0;
    const float k_ndotl_pos = 0.0;
#else
    float local_key_luma = float((pc.cubemap_id >> 24u) & 0xFFu) * (4.0 / 255.0);
    vec3 local_key_dir = (local_key_luma > 0.004)
        ? decode_oct_dir((pc.cubemap_id >> 8u) & 0xFFFFu)
        : vec3(0.0, 0.0, 1.0);
    float k_ndotl_raw = dot(n, local_key_dir);
    float k_ndotl_pos = max(k_ndotl_raw, 0.0);
#endif

    // 1. Per-entity linear HDR VRAD Leaf Ambient Hemisphere (exact 1.0x Valve HDR scale!)
    float lm_scale = max(u_scene.sky_vscale_1.z, 1.0);
    vec3 vrad_amb = mix(pc.amb_bot_burn.rgb, pc.amb_top_sun.rgb, n.z * 0.5 + 0.5);

    // Derive local key lamp tint softly from room upper ambient chroma (warm indoor lamps, neutral outdoor)
    vec3 top_c = max(pc.amb_top_sun.rgb, vec3(0.02));
    float top_y = max(dot(top_c, vec3(0.299, 0.587, 0.114)), 0.02);
    vec3 key_tint = mix(vec3(1.0, 0.96, 0.90), clamp(top_c / top_y, vec3(0.65), vec3(1.35)), 0.55);
    vec3 local_key_col = key_tint * local_key_luma;

    // 2. Exact Valve TF2 Illustrative Rendering (`$lightwarptexture` VTF sampled linearly at LOD 0 * 2.0!)
    vec3 diffuse_warp = (sun_vis > 0.0)
        ? eval_lightwarp(lightwarp_id, use_halflambert, ndotl_raw)
        : vec3(0.0);
    vec3 local_warp = (local_key_luma > 0.004)
        ? eval_lightwarp(lightwarp_id, use_halflambert, k_ndotl_raw)
        : vec3(0.0);
#ifdef STYLE_CUSTOM
    if (u_scene.st_model_light.w < 0.999) {
        float lw_mix = clamp(u_scene.st_model_light.w, 0.0, 1.0);
        diffuse_warp = mix(vec3(ndotl_pos), diffuse_warp, lw_mix);
        local_warp = mix(vec3(k_ndotl_pos), local_warp, lw_mix);
    }
#endif

    // Exact VRAD `emit_skylight` linear HDR radiance (`lm_scale = 1.0` on HDR maps):
    // combined with TF2's `2.0 * lightwarp` (peaking ~1.5x on lit side), matches Valve `skin_ps20b.fxc`!
    vec3 sun_col = u_scene.sun_color_fog_start.rgb * lm_scale;
#ifdef STYLE_CUSTOM
    vec3 diffuse_light = (
        vrad_amb * u_scene.st_model_light.x
        + sun_col * (diffuse_warp * sun_vis * u_scene.st_model_light.y)
        + local_key_col * (local_warp * u_scene.st_model_light.z)
    ) * shadow_mul + dlight;
    if (u_scene.st_flags.y >= 2u) {
        float bands = float(u_scene.st_flags.y);
        float soft = clamp(u_scene.st_model_misc.w, 0.005, 0.45);
        float dl = max(dot(diffuse_light, vec3(0.2126, 0.7152, 0.0722)), 1e-4);
        float scaled = dl * bands;
        float lo_b = floor(scaled);
        float frac_b = fract(scaled);
        float q = (lo_b + smoothstep(0.5 - soft, 0.5 + soft, frac_b)) / bands;
        diffuse_light *= max(q / dl, 0.0);
    }
#else
    vec3 diffuse_light = (vrad_amb + sun_col * (diffuse_warp * sun_vis) + local_key_col * local_warp) * shadow_mul + dlight;
#endif

    // 3. Exact Valve Phong Specular (`$phong` + `$phongexponenttexture` + `$phongfresnelranges` + `$phongalbedotint`)
    //    Driven ONLY by real directional lights (sun + dominant local worldlight + dynamic lights),
    //    matching Valve `skin_ps20b.fxc:279-305` (no artificial isotropic ambient grey wash!).
#ifdef MODEL_FAST
    const uint char_cm_slot = 0u;
#else
    uint char_cm_slot = (has_phong || has_rimlight || has_envmap) ? u_materials[mat_id].fx_slots.y : 0u;
#endif
    vec3 specular = vec3(0.0);
    vec3 spec_tint = vec3(1.0);
    float rim_mask = 1.0;
    vec3 refl_v = vec3(0.0);
    float ldotr = 0.0;
    float k_ldotr = 0.0;
    if (has_phong || has_rimlight || has_envmap) {
        refl_v = reflect(-view_dir, n);
        if (has_phong || has_rimlight) {
            ldotr = max(dot(refl_v, sun_dir), 0.0);
            k_ldotr = max(dot(refl_v, local_key_dir), 0.0);
        }
    }

    if (has_phong) {
        vec4 p_params = u_materials[mat_id].phong_params;
        float phong_exp = max(p_params.x, 1.0);
        float albedo_tint_mask = p_params.w;
        if (phong_exp_id != 0u) {
            vec4 exp_s = texture(sampler2D(u_char_textures[nonuniformEXT(phong_exp_id)], u_world_sampler), v_uv);
            phong_exp = max(exp_s.r * p_params.z, 1.0);
            albedo_tint_mask = p_params.w * exp_s.g;
            if (use_rimmask) {
                rim_mask = exp_s.a;
            }
        }
#ifdef STYLE_CUSTOM
        phong_exp = max(phong_exp * max(u_scene.st_model_spec.y, 0.05), 1.0);
#endif
        float f_term = valve_fresnel(ndotv, u_materials[mat_id].fresnel_rim.xyz);
        float sun_spec_pow = (sun_vis > 0.0 && ndotl_pos > 0.0 && ldotr > 0.0)
            ? (pow(ldotr, phong_exp) * ndotl_pos)
            : 0.0;
        float key_spec_pow = (local_key_luma > 0.004 && k_ndotl_pos > 0.0 && k_ldotr > 0.0)
            ? (pow(k_ldotr, phong_exp) * k_ndotl_pos)
            : 0.0;
        spec_tint = mix(vec3(1.0), base_rgb, clamp(albedo_tint_mask, 0.0, 1.0));
        vec3 sun_spec_col = (char_cm_slot != 0u)
            ? (u_scene.sun_color_fog_start.rgb * (sun_vis * 0.50))
            : (sun_col * sun_vis * shadow_mul);
        vec3 key_spec_col = (char_cm_slot != 0u)
            ? (local_key_col * 0.50)
            : (local_key_col * shadow_mul);
#ifdef STYLE_CUSTOM
        specular = (sun_spec_col * sun_spec_pow + key_spec_col * key_spec_pow)
            * spec_tint * (phong_mask * f_term * eff_phong_boost * 0.90 * u_scene.st_model_spec.x);
#else
        specular = (sun_spec_col * sun_spec_pow + key_spec_col * key_spec_pow)
            * spec_tint * (phong_mask * f_term * eff_phong_boost * 0.90);
#endif
    }

    // 4. Exact Valve TF2 Dedicated Rim Lighting (`skin_ps20b.fxc:341-355`) + Crit/Ready Glow (non-invuln only)
    float glow_amt = (invuln_state == 0u) ? clamp(pc.tint_uber.a, 0.0, 1.0) : 0.0;
    float f1 = 1.0 - ndotv;
    float fresnel4 = f1 * f1 * f1 * f1;
    vec3 rim = vec3(0.0);
    float rim_up = max(n.z, 0.0);
    if (has_rimlight) {
#ifdef STYLE_CUSTOM
        float rim_exp = max(u_materials[mat_id].fresnel_rim.w * max(u_scene.st_model_spec.w, 0.05), 1.0);
        float rim_boost = u_materials[mat_id].env_rim_tint.w * max(u_scene.st_model_spec.z, 0.0);
#else
        float rim_exp = max(u_materials[mat_id].fresnel_rim.w, 1.0);
        float rim_boost = u_materials[mat_id].env_rim_tint.w;
#endif
        // Valve folds directional rim into specular via `max()` (no `$phongmask` attenuation!),
        // then adds upward-masked view-ray ambient cube rim (`vRimAmbientCubeColor * $rimlightboost`).
        vec3 dir_rim = vec3(0.0);
        if (sun_vis > 0.0 && ndotl_pos > 0.0 && ldotr > 0.0) {
            vec3 rim_sun = (char_cm_slot != 0u)
                ? (u_scene.sun_color_fog_start.rgb * 0.50)
                : sun_col;
            dir_rim = rim_sun * (pow(ldotr, rim_exp) * ndotl_pos * fresnel4 * sun_vis * rim_mask) * spec_tint;
        }
        if (local_key_luma > 0.004 && k_ndotl_pos > 0.0 && k_ldotr > 0.0) {
            vec3 rim_key = (char_cm_slot != 0u) ? (local_key_col * 0.50) : local_key_col;
            dir_rim += rim_key * (pow(k_ldotr, rim_exp) * k_ndotl_pos * fresnel4 * rim_mask) * spec_tint;
        }
#ifdef STYLE_CUSTOM
        dir_rim *= u_scene.st_model_rim_tint.rgb * max(u_scene.st_model_spec.z, 0.0);
#endif
        specular = max(specular, dir_rim);
        vec3 rim_amb_col = mix(pc.amb_bot_burn.rgb, pc.amb_top_sun.rgb, view_dir.z * 0.5 + 0.5);
        if (char_cm_slot != 0u) {
            rim_amb_col /= max(lm_scale, 1.0);
            rim_amb_col = rim_amb_col / (vec3(1.0) + rim_amb_col * 2.0);
            rim = rim_amb_col * (fresnel4 * rim_up * rim_boost * rim_mask * 0.45) * spec_tint;
        } else {
            rim = rim_amb_col * (fresnel4 * rim_up * rim_boost * rim_mask * 0.85) * spec_tint;
        }
#ifdef STYLE_CUSTOM
        rim *= u_scene.st_model_rim_tint.rgb;
#endif
    }
#ifdef STYLE_CUSTOM
    if (u_scene.st_model_rim_tint.w > 0.001) {
        rim += u_scene.st_model_rim_tint.rgb * (fresnel4 * (0.4 + 0.6 * rim_up) * u_scene.st_model_rim_tint.w);
    }
#endif
    if (glow_amt > 0.01) {
        rim += vec3(1.65, 1.30, 0.35) * (fresnel4 * (0.35 + 0.65 * rim_up) * glow_amt * 1.35);
    }

    // 5. Real baked BSP `env_cubemap` OR dedicated Uber studio cubemap (`effects/invun_red`, `effects/cubemapper`)
    //    Merged into ONE single `rt_trace_radiance` call site in `RT_HYBRID` (halves code size & VRAM scratch!)
    vec3 env_spec = vec3(0.0);
    if (has_envmap) {
        vec3 env_tint = u_materials[mat_id].env_rim_tint.rgb;
        vec3 env_refl = (char_cm_slot != 0u)
            ? textureLod(
                samplerCube(u_char_cubemaps[nonuniformEXT(char_cm_slot)], u_clamp_sampler),
                refl_v,
                0.0
            ).rgb
            : sample_entity_env(refl_v, 1.0);
#ifdef RT_HYBRID
        float rt_str = (char_cm_slot != 0u) ? u_scene.st_rt_refl.w : u_scene.st_rt_refl.x;
        if (rt_model_ok && rt_str > 0.001) {
            vec3 rdir = refl_v;
            float rt_lod = 0.5;
            if (char_cm_slot == 0u) {
                rt_lod = 1.0;
                float rough = u_scene.st_rt_refl.y;
                if (rough > 0.002) {
                    vec3 tang, bitang;
                    rt_make_onb(refl_v, tang, bitang);
                    float a = rt_ign(gl_FragCoord.xy) * 6.2831853;
                    float r = sqrt(rt_ign(gl_FragCoord.xy + vec2(17.0, 31.0))) * rough;
                    rdir = normalize(refl_v + (tang * cos(a) + bitang * sin(a)) * r);
                }
            }
            float hit_t;
            vec3 rt_orig = is_vm_pass ? v_world_pos : (v_world_pos + geo_n * 1.8);
            vec3 rt_r = rt_trace_radiance(rt_orig, rdir, is_vm_pass ? 10.0 : 0.75, 8000.0, RT_MASK_ALL, rt_lod, hit_t);
            if (char_cm_slot != 0u) {
                rt_r = rt_r * 1.45 + vec3(0.12);
            }
            env_refl = mix(env_refl, rt_r, clamp(rt_str, 0.0, 1.0));
            if (rt_str > 1.0) {
                env_refl *= rt_str;
            }
        }
#endif
        if (char_cm_slot != 0u) {
            float env_mask = has_selfillum_fresnel
                ? (norm_alpha_envmask ? 0.0 : albedo.a)
                : (norm_alpha_envmask && bump_id != 0u ? bump_alpha : (base_alpha_envmask ? albedo.a : 1.0));
#ifdef STYLE_CUSTOM
            env_spec = env_refl * env_tint * (env_mask * u_scene.st_model_fx.x);
#else
            env_spec = env_refl * env_tint * env_mask;
#endif
        } else {
            float env_mask = 1.0;
            if (norm_alpha_envmask && bump_id != 0u) {
                env_mask = bump_alpha;
            } else if (base_alpha_envmask) {
                env_mask = albedo.a;
            } else if (has_phong) {
                env_mask = phong_mask;
            }
#ifdef STYLE_CUSTOM
            env_spec = env_refl * env_tint * (env_mask * (0.12 + 0.38 * fresnel4) * u_scene.st_model_misc.x);
#else
            env_spec = env_refl * env_tint * (env_mask * (0.12 + 0.38 * fresnel4));
#endif
        }
    }

    vec3 diffuse_component = base_rgb * diffuse_light;
    if (is_refract_glass) {
        // Clear refractive lens (e.g. Bazaar Bargain scope): suppress milky opaque diffuse scatter
        // so the world shows crisply through the lens while Fresnel envmap/specular glint remains.
        diffuse_component *= 0.18;
    }

    // 6. Exact Valve `$selfillum` & `$selfIllumFresnel` (`skin_ps20b.fxc:315-329`, `skin_dx9_helper.cpp:760-771`):
    //    Applied to `diffuse_component` BEFORE adding `specular + rim + env_spec` so metallic chrome
    //    cubemaps & rim highlights stay intact even during negative-fmax wearoff flash troughs!
    if (is_selfillum) {
        uint sip = tex_slots.w;
        vec3 si_tint = vec3(float(sip & 0xFFu), float((sip >> 8u) & 0xFFu), float((sip >> 16u) & 0xFFu)) / 127.0;
        if (has_selfillum_fresnel) {
            float sif_min;
            float sif_max;
            float sif_exp;
            if (has_invuln_proxy) {
                if (invuln_state == 2u) {
                    float s01 = sin(6.28318530718 * (cur_time / 0.3)) * 0.5 + 0.5;
                    sif_min = 0.0;
                    sif_max = mix(-31.0, 18.0, s01);
                    sif_exp = mix(1.0, 13.0, s01);
                } else {
                    sif_min = 0.0;
                    sif_max = 18.0;
                    sif_exp = 13.0;
                }
            } else {
                vec3 fp = u_materials[mat_id].fx_params.xyz;
                sif_min = fp.x;
                sif_max = fp.y;
                sif_exp = fp.z;
            }
            // Uses UNBUMPED smooth vertex normal `geo_n` (`skin_ps20b.fxc:318`)!
            float fl_bias = (abs(sif_max) > 1e-5) ? (sif_min / sif_max) : 0.0;
            float fl_scale = 1.0 - fl_bias;
            float v_ndotv = clamp(dot(geo_n, view_dir), 0.0, 1.0);
            float fl_sif = clamp(pow(v_ndotv, max(sif_exp, 0.01)) * fl_scale + fl_bias, 0.0, 1.0);
            diffuse_component = mix(diffuse_component, base_rgb * si_tint * sif_max, albedo.a * fl_sif);
            diffuse_component = max(vec3(0.0), diffuse_component);
        } else if (has_selfillum_mask) {
            uint sim_id = u_materials[mat_id].fx_slots.x;
            if (sim_id != 0u) {
                vec3 glow = clamp(
                    texture(sampler2D(u_char_textures[nonuniformEXT(sim_id)], u_world_sampler), uv1).rgb,
                    0.0,
                    1.0
                );
                diffuse_component = mix(diffuse_component, base_rgb * si_tint * 1.65, glow);
            } else {
                float glow = clamp(albedo.a, 0.0, 1.0);
                diffuse_component = mix(diffuse_component, base_rgb * si_tint * 1.65, glow);
            }
        } else {
            float glow = clamp(albedo.a, 0.0, 1.0);
            diffuse_component = mix(diffuse_component, base_rgb * si_tint * 1.65, glow);
        }
    }

    // 7a. Exact Valve `$detailblendmode 5` (`TCOMBINE_RGB_ADDITIVE_SELFILLUM`, `common_ps_fxc.h:730-731`):
    //     Makes Ubered mercenary eyes (`eyeball_invun.vmt`) glow iconic bright golden-yellow!
    if (has_detail_add_si) {
        uint det_id = u_materials[mat_id].fx_slots.x;
        if (det_id != 0u) {
            float detail_scale = max(float(tex_slots.w >> 24u) / 16.0, 0.25);
            vec3 detail_col = texture(
                sampler2D(u_char_textures[nonuniformEXT(det_id)], u_world_sampler),
                v_uv * detail_scale
            ).rgb;
            diffuse_component += detail_col * u_materials[mat_id].fx_color.w;
        }
    }

    // 7b. Exact Valve TF2 burning skin & cosmetic `$detail` overlay (`fireLayeredSlowTiled512.vtf` @ 30 FPS,
    //     `$detailblendmode 6` = `TCOMBINE_RGB_ADDITIVE_SELFILLUM_THRESHOLD_FADE` in `common_ps_fxc.h:732-745`,
    //     driven by `CProxyBurnLevel`!)
    float burn_level = clamp(pc.amb_bot_burn.a, 0.0, 1.0);
    uint burn_tex = burn_packed & 0xFFFu;
    uint burn_cols = (burn_packed >> 12u) & 0x3Fu;
    uint burn_frames = (burn_packed >> 18u) & 0xFFu;
    if (has_burn_detail && burn_level > 0.001 && invuln_state == 0u && burn_tex != 0u && burn_frames != 0u) {
        uint cols = max(burn_cols, 1u);
        uint n_frames = max(burn_frames, 1u);
        uint rows = (n_frames + cols - 1u) / cols;
        uint fi = uint(mod(floor(cur_time * 30.0), float(n_frames)));
        uint col = fi % cols;
        uint row = fi / cols;
        vec2 tex_sz = vec2(textureSize(sampler2D(u_char_textures[burn_tex], u_clamp_sampler), 0));
        vec2 cell_px = tex_sz / vec2(float(cols), float(rows));
        vec2 tile_px = max(cell_px - vec2(4.0), vec2(1.0));
        float detail_scale = max(float(tex_slots.w >> 24u) / 16.0, 0.25);
        vec2 tile_uv = fract(v_uv * detail_scale);
        vec2 atlas_uv = (vec2(float(col), float(row)) * cell_px + vec2(2.0) + tile_uv * tile_px) / tex_sz;
        vec3 detail_col = textureLod(sampler2D(u_char_textures[burn_tex], u_clamp_sampler), atlas_uv, 0.0).rgb;
        float f = burn_level - 0.5;
        float f_mult = (f >= 0.0) ? (1.0 / max(burn_level, 0.001)) : (4.0 * burn_level);
        float f_add = (f >= 0.0) ? (1.0 - f_mult) : (-0.5 * f_mult);
#ifdef STYLE_CUSTOM
        diffuse_component += clamp(f_mult * detail_col + vec3(f_add), 0.0, 1.0) * u_scene.st_model_fx.y;
#else
        diffuse_component += clamp(f_mult * detail_col + vec3(f_add), 0.0, 1.0);
#endif
    }

    vec3 lit = diffuse_component + specular + rim + env_spec;

#ifdef MODEL_PORTRAIT
    out_color = vec4(lit, 1.0);
#else
#ifdef MODEL_FAST
    float proj_z = 1.0 / max(gl_FragCoord.w, 1e-6);
    float fog_start = u_scene.sun_color_fog_start.w;
    float fog_f = clamp(min(u_scene.fog_color_density.w, (proj_z - fog_start) * u_scene.ambient_fog_end.w), 0.0, 1.0);
#ifdef STYLE_CUSTOM
    float fog = (u_scene.st_world_misc.w > 0.5) ? pow(fog_f, max(u_scene.st_world_misc.z, 0.1)) : 0.0;
#else
    float fog = fog_f * fog_f;
#endif
#endif
    vec3 fog_hdr = u_scene.fog_color_density.rgb;

#if defined(OPAQUE_ONLY) || defined(MODEL_NOCULL)
    out_color = vec4(mix(lit, fog_hdr, fog), 1.0);
#elif defined(MODEL_CLOAK)
    if (invuln_state >= 16u && invuln_state < 208u) {
        // Exact Valve TF2 `cloak_blended_pass_ps2x.fxc` (`materialsystem/stdshaders/cloak_blended_pass_ps2x.fxc:54-101`):
        // - `16..=79`  -> RED body (`tint = 1.0, 0.5, 0.4`)
        // - `80..=143` -> BLU body (`tint = 0.4, 0.5, 1.0`)
        // - `144..=207`-> Neutral weapons / wearables / POV Spy viewmodel (`tint = 1.0, 1.0, 1.0`)
        uint cloak_mode = (invuln_state - 16u) / 64u;
        uint cloak_q = (invuln_state - 16u) % 64u;
        float cloak_factor = clamp(float(cloak_q + 1u) * (1.0 / 64.0), 0.0, 1.0);
        vec3 cloak_tint = (cloak_mode == 0u)
            ? vec3(1.0, 0.5, 0.4)
            : ((cloak_mode == 1u) ? vec3(0.4, 0.5, 1.0) : vec3(1.0, 1.0, 1.0));

        vec2 vp_nrm = vec2(
             dot(n, vec3(u_scene.view_proj[0][0], u_scene.view_proj[1][0], u_scene.view_proj[2][0])),
            -dot(n, vec3(u_scene.view_proj[0][1], u_scene.view_proj[1][1], u_scene.view_proj[2][1]))
        );
        vec2 bg_sz = max(vec2(textureSize(u_refract_bg, 0)), vec2(1.0));
        vec2 base_uv = gl_FragCoord.xy / bg_sz;
        float refr_scale = mix(0.10, 0.0, cloak_factor);
        vec2 refr_uv = clamp(base_uv + vp_nrm * refr_scale, vec2(0.002), vec2(0.998));

        float blur_amt = mix(0.05, 0.0, cloak_factor);
        vec2 blur_xy = vec2(blur_amt);
        vec3 c_refr = textureLod(u_refract_bg, refr_uv, 0.0).rgb;
        c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2(-0.0876,  0.9703) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
        c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2( 0.5651,  0.4802) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
        c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2( 0.1851,  0.1580) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
        c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2(-0.0617, -0.2616) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
        c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2(-0.5477, -0.6603) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
        c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2( 0.0711, -0.5325) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
        c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2(-0.0751, -0.8954) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
        c_refr += textureLod(u_refract_bg, clamp(refr_uv + vec2( 0.4054,  0.6384) * blur_xy, vec2(0.002), vec2(0.998)), 0.0).rgb;
        c_refr *= (1.0 / 9.0);

        float fl_fresnel = 1.0 - clamp(dot(geo_n, view_dir), 0.0, 1.0);
        float fl_lerp = clamp(mix(1.0, fl_fresnel - 1.35, cloak_factor), 0.0, 1.0);
        fl_lerp = 1.0 - smoothstep(0.4, 0.425, fl_lerp);
        c_refr *= mix(fl_fresnel * 0.4 + 0.8, 1.0, cloak_factor * cloak_factor);
        float tint_str = clamp((cloak_factor - 0.75) * 4.0, 0.0, 1.0);
        c_refr *= mix(cloak_tint, vec3(1.0), tint_str);

        vec3 lit_fog = mix(lit, fog_hdr, fog);
        out_color = vec4(mix(lit_fog, c_refr, fl_lerp), 1.0);
    } else {
        out_color = vec4(mix(lit, fog_hdr, fog), 1.0);
    }
#else
    if (is_additive) {
        vec3 add_rgb = lit * clamp(albedo.a * mat_alpha, 0.0, 1.0) * (1.0 - fog);
        if (max(add_rgb.r, max(add_rgb.g, add_rgb.b)) < 0.001) {
            discard;
        }
        out_color = vec4(add_rgb, 1.0);
    } else if (is_translucent) {
        // Valve `vertexlit_and_unlit_generic_ps2x.fxc:353`: `$blendtintbybasealpha` uses
        // `baseColor.a` as the paint mask, NOT translucency alpha!
        float out_a = is_refract_glass
            ? clamp(0.06 + mat_alpha * (0.20 + 1.15 * fresnel4), 0.06, 0.58)
            : (blend_tint_a ? clamp(mat_alpha, 0.0, 1.0) : clamp(albedo.a * mat_alpha, 0.0, 1.0));
        if (out_a < 0.01) {
            discard;
        }
        out_color = vec4(mix(lit, fog_hdr, fog), out_a);
    } else {
        out_color = vec4(mix(lit, fog_hdr, fog), 1.0);
    }
#endif
#endif // !MODEL_PORTRAIT
}
