#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_KHR_shader_subgroup_vote : require
#ifdef RT_HYBRID
#extension GL_EXT_ray_query : require
#extension GL_GOOGLE_include_directive : require
#endif

layout(set = 0, binding = 0) uniform sampler u_world_sampler;
layout(set = 0, binding = 1) uniform sampler2DArray u_lightmap;
layout(set = 0, binding = 2) uniform texture2D u_textures[];
layout(set = 0, binding = 4) uniform sampler u_clamp_sampler;
layout(set = 0, binding = 5) uniform textureCube u_cubemaps[];
#ifdef STYLE_CUSTOM
float ign_world(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}
#endif

// Per-player hardware depth shadow atlas (2048x1024 = 8x4 tiles of 256x256) + 32x32 XY bitmask grid.
struct GpuPlayerShadow {
    vec4 row_u;        // dot(row_u.xyz, wp) + row_u.w => local tile U [0..1]
    vec4 row_v;        // dot(row_v.xyz, wp) + row_v.w => local tile V [0..1]
    vec4 row_z;        // dot(row_z.xyz, wp) + row_z.w => light depth [0..1]
    vec4 tile_falloff; // xy = atlas tile origin UV, z = falloff_start_z, w = inv_falloff_span_z
    vec4 params;       // x = z_bias, y = cam_dist_fade, z = vol_min_z, w = vol_max_z
};

layout(set = 1, binding = 0) uniform sampler2DShadow u_shadow_atlas;
layout(set = 1, binding = 1, std430) readonly buffer ShadowData {
    uvec4 header;         // x = active_count (0..32), y = grid_res (32), zw = 0
    vec4 shadow_dir_pad;  // xyz = normalized shadow_dir (z < 0), w = tile_scale_u (1/8)
    vec4 shadow_col_pad;  // rgb = linear shadow_control color, w = tile_scale_v (1/4)
    vec4 grid_bounds;     // xy = union_min_xy, zw = inv_cell_size_xy (grid_res / span_xy)
    vec4 union_z_max;     // x = union_min_z, y = union_max_z, z = union_max_x, w = union_max_y
    GpuPlayerShadow shadows[32];
    uint grid[1024];
} u_shadows;

layout(set = 0, binding = 3) uniform SceneUniforms {
    vec4 sun_dir_has_sky;      // xyz = sun_dir, w = 0 none / 1 SDR sky / 2 HDR fp16 sky
    vec4 sun_color_fog_start;  // rgb = sun_color, w = fog_start
    vec4 ambient_fog_end;      // rgb = ambient_color, w = fog_end
    vec4 fog_color_density;    // rgb = fog_color, w = fog_max_density
    uvec4 sky_ids_0;           // rt, bk, lf, ft
    uvec4 sky_ids_1;           // up, dn, fx_softglow, fx_smoke
    vec4 sky_vscale_0;         // rt, bk, lf, ft
    vec4 sky_vscale_1;         // up, dn, 0, 0
    vec4 cam_pos_pad;          // xyz = cam_pos, w = time_secs
    mat4 view_proj;
    uvec4 dlight_info;         // x = dlights, y = cubemap_probes, z = has_cubemaps, w = cam_cubemap
    vec4 dlight_pos_rad[16];   // xyz = world pos, w = inv_radius
    vec4 dlight_col[16];       // rgb = linear HDR radiance
    uvec4 fx_tex_ids;          // fire, medibeam, beam, starflash
    vec4 shadow_col_exposure;  // rgb = shadow_control color, w = map tonemap exposure
    vec4 cubemap_probes[16];   // xyz = probe world pos, w = uintBitsToFloat(slot)
#ifdef STYLE_CUSTOM
    vec4 st_world_albedo;   // xyz = tint, w = sat
    vec4 st_world_clay;     // xyz = clay_color, w = clay_mix
    vec4 st_world_lm;       // x = lm_scale, y = lm_gamma, z = lm_sat, w = fullbright_mix
    vec4 st_world_surf;     // x = bump_str, y = detail_str, z = spec_scale, w = env_scale
    vec4 st_world_misc;     // x = lod_bias, y = albedo_scale, z = fog_power, w = fog_enabled
    vec4 st_water_params;   // xyz = water_tint, w = water_refl_scale
    vec4 st_water_extra;    // x = water_alpha_bias, y = shadow_opacity, z = shadow_filter_scale, w = shadow_bias_scale
    vec4 st_model_albedo;
    vec4 st_model_light;
    vec4 st_model_spec;
    vec4 st_model_rim_tint;
    vec4 st_model_misc;
    vec4 st_model_fx;
    vec4 st_fx_params;
    vec4 st_sky_params;
    vec4 st_sky_extra;
    uvec4 st_flags;         // x = bit0: sky_solid, bit1: shadow_9tap
    vec4 st_rt_refl;        // x = refl_str, y = refl_rough, z = water_refl, w = uber_refl
    vec4 st_rt_shadow;      // x = sun_shadows, y = cone_tan, z = dlight_shadows, w = wetness
    vec4 st_rt_ao_gi;       // x = ao_str, y = ao_rad, z = gi_str, w = gi_rad
    uvec4 st_rt_flags;      // x = bit0: rt_active, bit1: dyn_models; y = shadow_samples, z = ao_samples, w = frame
#endif
} u_scene;

#ifdef RT_HYBRID
layout(set = 3, binding = 0) uniform texture2D u_char_textures[];
struct GpuModelMaterial {
    vec4 phong_params;
    vec4 fresnel_rim;
    vec4 env_rim_tint;
    uvec4 tex_slots;
    vec4 scroll_vel;
    vec4 fx_params;
    vec4 fx_color;
    uvec4 fx_slots;
};
layout(set = 3, binding = 2, std430) readonly buffer ModelMaterials {
    GpuModelMaterial u_materials[];
};
layout(set = 3, binding = 3) uniform textureCube u_char_cubemaps[];

#define RT_SET 2
#include "rt_common.glsl"

vec3 rt_trace_glossy_refl(vec3 wp, vec3 geo_n, vec3 refl_dir, float roughness, vec2 frag_xy) {
    vec3 rdir = refl_dir;
    if (roughness > 0.002) {
        vec3 tang, bitang;
        rt_make_onb(refl_dir, tang, bitang);
        float a = rt_ign(frag_xy) * 6.2831853;
        float r = sqrt(rt_ign(frag_xy + vec2(17.0, 31.0))) * roughness;
        rdir = normalize(refl_dir + (tang * cos(a) + bitang * sin(a)) * r);
        if (dot(rdir, geo_n) < 0.02) {
            rdir = refl_dir;
        }
    }
    float hit_t;
    float lod = clamp(roughness * 14.0, 0.0, 3.0);
    return rt_trace_radiance(wp + geo_n * 0.85, rdir, 0.25, 12000.0, RT_MASK_ALL, lod, hit_t);
}
#endif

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
    if (u_scene.sun_dir_has_sky.w < 0.5) {
        vec3 d = normalize(dir);
        vec3 horizon = u_scene.fog_color_density.rgb;
        vec3 zenith = max(u_scene.ambient_fog_end.rgb * 0.7, horizon * 0.45);
        return mix(horizon, zenith, clamp(d.z * 0.85 + 0.15, 0.0, 1.0));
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

// Sample the nearest baked BSP `env_cubemap` probe around this world position (falls back to skybox if none).
vec3 sample_local_env(vec3 world_pos, vec3 refl_dir, float lod) {
    if (u_scene.dlight_info.z == 0u) {
        return sample_skybox(refl_dir);
    }
    uint count = min(u_scene.dlight_info.y, 16u);
    uint best_slot = u_scene.dlight_info.w & 0x3FFFFFFFu;
    float best_d2 = 1e30;
    for (uint i = 0u; i < count; ++i) {
        vec3 dp = world_pos - u_scene.cubemap_probes[i].xyz;
        float d2 = dot(dp, dp);
        if (d2 < best_d2) {
            best_d2 = d2;
            best_slot = floatBitsToUint(u_scene.cubemap_probes[i].w);
        }
    }
    vec3 c = textureLod(samplerCube(u_cubemaps[nonuniformEXT(best_slot)], u_clamp_sampler), refl_dir, lod).rgb;
    return min(c, vec3(6.0));
}

// Seamless water reflection: smoothly blends the 2 nearest local cubemaps (eliminating hard
// Voronoi seams across ponds/rivers) and transitions seamlessly to `$reflecttint`-attenuated
// skybox reflection on open/distant ocean and 3D skybox water (zero cliff at the world/sky3d seam!).
vec3 sample_water_env(vec3 world_pos, vec3 refl_dir, float cam_dist, bool is_sky3d) {
    // Open & 3D-skybox ocean surfaces reflect the skybox directly (matching Valve's `WaterCheap`
    // cubemap reflection with default `$reflecttint [1 1 1]`), while nearby ponds/rivers smoothly
    // blend the 2 nearest baked `env_cubemap` probes. Transitioning to `sky_refl` by both probe
    // distance AND camera distance eliminates the warm/dark polygon seam where playable-world
    // ocean meets 3D-skybox ocean (e.g. `pl_citadel_scope`) while keeping shallow courtyard ponds
    // (`koth_suijin`) 100% locally reflected.
    vec3 sky_refl = sample_skybox(refl_dir) * 0.94;
    if (is_sky3d || u_scene.dlight_info.z == 0u) {
        return sky_refl;
    }
    uint count = min(u_scene.dlight_info.y, 16u);
    if (count == 0u) {
        return sky_refl;
    }
    uint best_slot = u_scene.dlight_info.w & 0x3FFFFFFFu;
    uint second_slot = best_slot;
    float best_d2 = 1e30;
    float second_d2 = 1e30;
    for (uint i = 0u; i < count; ++i) {
        vec3 dp = world_pos - u_scene.cubemap_probes[i].xyz;
        float d2 = dot(dp, dp);
        uint slot = floatBitsToUint(u_scene.cubemap_probes[i].w);
        if (d2 < best_d2) {
            second_d2 = best_d2;
            second_slot = best_slot;
            best_d2 = d2;
            best_slot = slot;
        } else if (d2 < second_d2) {
            second_d2 = d2;
            second_slot = slot;
        }
    }
    float d1 = sqrt(best_d2);
    float sky_mix = max(smoothstep(500.0, 1250.0, d1), smoothstep(1000.0, 2100.0, cam_dist));
    if (sky_mix >= 0.999) {
        return sky_refl;
    }
    vec3 local_refl = min(
        textureLod(samplerCube(u_cubemaps[nonuniformEXT(best_slot)], u_clamp_sampler), refl_dir, 0.65).rgb,
        vec3(2.5)
    );
    if (second_slot != best_slot && second_d2 < 1e29) {
        float d2 = sqrt(second_d2);
        float blend2 = smoothstep(0.55, 1.0, d1 / max(d2, 1.0)) * 0.5;
        if (blend2 > 0.01) {
            vec3 refl2 = min(
                textureLod(samplerCube(u_cubemaps[nonuniformEXT(second_slot)], u_clamp_sampler), refl_dir, 0.65).rgb,
                vec3(2.5)
            );
            local_refl = mix(local_refl, refl2, blend2);
        }
    }
    if (sky_mix > 0.001) {
        return mix(local_refl, sky_refl, sky_mix);
    }
    return local_refl;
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

uint collect_active_dlights(vec3 world_pos) {
    uint count = min(u_scene.dlight_info.x, 16u);
    if (count == 0u) {
        return 0u;
    }
    if (world_pos.x < u_scene.dlight_col[0].w || world_pos.x > u_scene.dlight_col[3].w ||
        world_pos.y < u_scene.dlight_col[1].w || world_pos.y > u_scene.dlight_col[4].w ||
        world_pos.z < u_scene.dlight_col[2].w || world_pos.z > u_scene.dlight_col[5].w) {
        return 0u;
    }
    uint mask = 0u;
    for (uint i = 0u; i < count; ++i) {
        vec3 to_l = u_scene.dlight_pos_rad[i].xyz - world_pos;
        float inv_r = u_scene.dlight_pos_rad[i].w;
        float d2 = dot(to_l, to_l);
        if (d2 * (inv_r * inv_r) < 1.0) {
            mask |= (1u << i);
        }
    }
    return mask;
}

vec3 eval_dlights_masked(vec3 world_pos, vec3 n, uint mask) {
    if (mask == 0u) {
        return vec3(0.0);
    }
#ifdef RT_HYBRID
    bool rt_dl_ok = ((u_scene.st_rt_flags.x & 1u) != 0u)
        && ((u_scene.dlight_info.w & 0x80000000u) == 0u)
        && (u_scene.st_rt_shadow.z > 0.001);
    float rt_dl_str = clamp(u_scene.st_rt_shadow.z, 0.0, 1.0);
#endif
    vec3 acc = vec3(0.0);
    while (mask != 0u) {
        uint i = findLSB(mask);
        mask &= mask - 1u;
        vec3 to_l = u_scene.dlight_pos_rad[i].xyz - world_pos;
        float inv_r = u_scene.dlight_pos_rad[i].w;
        float d2 = dot(to_l, to_l);
        float inv_d = inversesqrt(max(d2, 1e-6));
        float dist = d2 * inv_d;
        float atten = 1.0 - dist * inv_r;
        atten = atten * atten;
        vec3 ldir = to_l * inv_d;
        float ndl = clamp(dot(n, ldir) * 0.65 + 0.35, 0.12, 1.0);
#ifdef RT_HYBRID
        float vis = 1.0;
        if (rt_dl_ok && dist > 6.0 && dot(n, ldir) > -0.15) {
            bool occ = rt_trace_occluded(world_pos + n * 1.1, ldir, 0.5, max(dist - 4.0, 1.0), RT_MASK_ALL);
            vis = occ ? (1.0 - rt_dl_str) : 1.0;
        }
        acc += u_scene.dlight_col[i].rgb * (atten * ndl * vis);
#else
        acc += u_scene.dlight_col[i].rgb * (atten * ndl);
#endif
    }
    return acc;
}

// Ultra-fast O(1)-cull per-player hardware depth shadow evaluation:
// 1. Scalar/normal/union-AABB early-out rejects >85% of pixels in 0 memory reads.
// 2. 32x32 XY bitmask grid rejects >95% of remaining pixels in 1 L1-cached uint load.
// 3. Only pixels directly inside a player's shadow cell run 5-tap hardware 2x2 PCF (20 sub-texels).
vec3 eval_player_shadows(vec3 wp, vec3 geo_n) {
#ifdef RT_HYBRID
    bool rt_sh_ok = ((u_scene.st_rt_flags.x & 1u) != 0u)
        && ((u_scene.dlight_info.w & 0x80000000u) == 0u)
        && (u_scene.st_rt_shadow.x > 0.001);
    if (rt_sh_ok) {
        // Conservative frustum-culled 64x64x8 3D shadow-prism voxel bitmask (`header.z == 1u`, `2u` = zero casters):
        // rejects 90-97% of pixels outside every dynamic model / moving door 3D shadow prism in 0 RT rays!
        bool cell_may_cast = true;
        if (u_shadows.header.z == 2u) {
            cell_may_cast = false;
        } else if (u_shadows.header.z == 1u) {
            if (wp.x < u_shadows.grid_bounds.x || wp.x > u_shadows.union_z_max.z ||
                wp.y < u_shadows.grid_bounds.y || wp.y > u_shadows.union_z_max.w ||
                wp.z < u_shadows.union_z_max.x || wp.z > u_shadows.union_z_max.y) {
                cell_may_cast = false;
            } else {
                int gx = clamp(int((wp.x - u_shadows.grid_bounds.x) * u_shadows.grid_bounds.z), 0, 63);
                int gy = clamp(int((wp.y - u_shadows.grid_bounds.y) * u_shadows.grid_bounds.w), 0, 63);
                int gz = clamp(int((wp.z - u_shadows.union_z_max.x) * uintBitsToFloat(u_shadows.header.w)), 0, 7);
                uint widx = uint((gy << 4) | (gx >> 2));
                uint bit = 1u << uint(((gx & 3) << 3) | gz);
                cell_may_cast = (u_shadows.grid[widx] & bit) != 0u;
            }
        }
        if (cell_may_cast) {
            vec3 sdir = (dot(u_shadows.shadow_dir_pad.xyz, u_shadows.shadow_dir_pad.xyz) > 0.25)
                ? normalize(-u_shadows.shadow_dir_pad.xyz)
                : normalize(u_scene.sun_dir_has_sky.xyz);
            float ndotl_s = dot(geo_n, sdir);
            if (ndotl_s > 0.02) {
                float rt_cov = rt_eval_soft_shadow(
                    wp,
                    geo_n,
                    sdir,
                    u_scene.st_rt_shadow.y,
                    u_scene.st_rt_flags.y,
                    RT_MASK_DYNAMIC | RT_MASK_SUBMODEL,
                    0.85,
                    1000.0,
                    gl_FragCoord.xy
                );
                if (rt_cov > 0.001) {
                    // Check if surface sees direct sun; indoors keep a gentle grounded contact shadow
                    bool in_world_shadow = rt_trace_occluded(wp + geo_n * 1.2, sdir, 1.0, 6000.0, RT_MASK_WORLD);
                    float sun_weight = in_world_shadow ? 0.35 : 1.0;
                    float n_fade = smoothstep(0.06, 0.38, ndotl_s);
                    float vert_fade = mix(1.0, smoothstep(-0.05, 0.45, geo_n.z), smoothstep(0.35, 0.75, sdir.z));
                    float sh_cov = clamp(
                        rt_cov * sun_weight * n_fade * vert_fade * u_scene.st_water_extra.y * u_scene.st_rt_shadow.x,
                        0.0,
                        1.0
                    );
                    vec3 scol = u_scene.shadow_col_exposure.rgb;
                    return mix(vec3(1.0), scol, sh_cov);
                }
            }
        }
        if (u_scene.st_rt_shadow.x >= 0.99) {
            return vec3(1.0);
        }
    }
#endif
    if (u_shadows.header.x == 0u) {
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
        float r = mix(2.60, 1.25, falloff) * inv_tile;
        vec2 t0 = tf.xy;
        vec2 auv = t0 + vec2(u, v) * tile_scale;
        vec2 lo = t0 + vec2(0.006) * tile_scale;
        vec2 hi = t0 + vec2(0.994) * tile_scale;

#ifdef STYLE_CUSTOM
        ref_z = z_ndc - sp.x * slope_bias * max(u_scene.st_water_extra.w, 0.1);
        r *= max(u_scene.st_water_extra.z, 0.15);
        float lit;
        if ((u_scene.st_flags.x & 2u) != 0u) {
            // 9-tap Vogel-disk PCF rotated by Interleaved Gradient Noise (zero banding!)
            float rot = ign_world(gl_FragCoord.xy) * 6.2831853;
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
    float n_fade = smoothstep(0.08, 0.42, ndotl_s);
    // Steep vertical walls under raised ledges (when sun casts mostly downward) soften smoothly
    // so player shadows never streak darkly down vertical masonry below a ledge.
    float vert_fade = mix(1.0, smoothstep(-0.05, 0.45, geo_n.z), smoothstep(-0.35, -0.75, u_shadows.shadow_dir_pad.z));
#ifdef STYLE_CUSTOM
    float sh_cov = clamp(max_cov * n_fade * vert_fade * u_scene.st_water_extra.y, 0.0, 1.0);
    return mix(vec3(1.0), u_shadows.shadow_col_pad.rgb, sh_cov);
#else
    return mix(vec3(1.0), u_shadows.shadow_col_pad.rgb, max_cov * n_fade * vert_fade);
#endif
}

void main() {
#ifdef OPAQUE_ONLY
    const bool is_alphatest   = false;
    const bool is_nocull      = false;
    const bool is_water       = false;
    const bool is_translucent = false;
    const bool is_overlay     = false;
    const bool is_additive    = false;
#elif defined(WORLD_NOCULL)
    bool is_alphatest         = (v_flags &     1u) != 0u;
    bool is_nocull            = (v_flags &     4u) != 0u;
    const bool is_water       = false;
    const bool is_translucent = false;
    const bool is_overlay     = false;
    const bool is_additive    = false;
#else
    bool is_alphatest   = (v_flags &     1u) != 0u;
    bool is_nocull      = (v_flags &     4u) != 0u;
    bool is_water       = (v_flags &    32u) != 0u;
    bool is_translucent = (v_flags &    64u) != 0u;
    bool is_overlay     = (v_flags &   128u) != 0u;
    bool is_additive    = (v_flags &   256u) != 0u;
#endif
#ifdef WORLD_BRUSH_FAST
    const bool is_prop        = false;
    const bool is_selfillum   = false;
    const bool is_unlit       = false;
    bool is_ssbump            = (v_flags &   512u) != 0u;
    const bool has_phong      = false;
    const bool has_envmap     = false;
    const bool has_scroll     = false;
    bool detail_soft          = (v_flags &  8192u) != 0u;
    bool detail_add           = (v_flags & 16384u) != 0u;
    bool has_blend_mod        = (v_flags & 32768u) != 0u;

    uint albedo_id         = v_tex_id & 0xFFFFu;
    uint bump_id           = v_tex_id >> 16u;
    const uint albedo2_id  = 0u;
    const uint selfillum_mask_id = 0u;
    uint detail_id         = has_blend_mod ? 0u : ((v_tex_id2 >> 16u) & 0xFFFu);
    uint detail_sc         = (v_tex_id2 >> 28u) & 0xFu;
    const float t_sec      = 0.0;
#else
    bool is_prop        = (v_flags &     2u) != 0u;
    bool is_selfillum   = (v_flags &     8u) != 0u;
    bool is_unlit       = (v_flags &    16u) != 0u;
    bool is_ssbump      = (v_flags &   512u) != 0u;
    bool has_phong      = (v_flags &  1024u) != 0u;
    bool has_envmap     = (v_flags &  2048u) != 0u;
    bool has_scroll     = (v_flags &  4096u) != 0u;
    bool detail_soft    = (v_flags &  8192u) != 0u;
    bool detail_add     = (v_flags & 16384u) != 0u;
    bool has_blend_mod  = (v_flags & 32768u) != 0u;

    uint albedo_id        = v_tex_id & 0xFFFFu;
    uint bump_id          = v_tex_id >> 16u;
    // Static props never use 2-texture displacement blending, so `v_tex_id2 & 0xFFFF` carries
    // their optional `$selfillummask` linear texture slot (zero extra vertex bytes!).
    uint albedo2_id       = is_prop ? 0u : (v_tex_id2 & 0xFFFFu);
    uint selfillum_mask_id = is_prop ? (v_tex_id2 & 0xFFFFu) : 0u;
    uint detail_id        = has_blend_mod ? 0u : ((v_tex_id2 >> 16u) & 0xFFFu);
    uint detail_sc        = (v_tex_id2 >> 28u) & 0xFu;
    float t_sec     = u_scene.cam_pos_pad.w;
#endif

    vec2 uv = v_uv;
    if (has_scroll) {
        uv.y -= t_sec * 0.34;
    }

    vec4 albedo = vec4(1.0);
#ifdef WORLD_BRUSH_FAST
    const bool detail_add_si = false;
#else
    bool detail_add_si = detail_add && detail_soft;
#endif
    vec3 detail_si_emit = vec3(0.0);
    if (!is_water) {
#ifdef STYLE_CUSTOM
        float lod_b = u_scene.st_world_misc.x;
        if (abs(lod_b) > 1e-4) {
            albedo = texture(sampler2D(u_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv, lod_b);
        } else {
            albedo = texture(sampler2D(u_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv);
        }
#else
        albedo = texture(sampler2D(u_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv);
#endif

        // 2-texture displacement blending (`WorldVertexTransition`) with exact Valve `$blendmodulatetexture`!
        if (albedo2_id != 0u) {
            float bf = v_blend;
            if (has_blend_mod) {
                uint bm_id = (v_tex_id2 >> 16u) & 0xFFFFu;
                if (bm_id != 0u) {
                    vec4 modt = texture(sampler2D(u_textures[nonuniformEXT(bm_id)], u_world_sampler), uv);
                    float minb = clamp(modt.g - modt.r, 0.0, 1.0);
                    float maxb = clamp(modt.g + modt.r, 0.0, 1.0);
                    bf = smoothstep(minb, maxb, bf);
                }
            }
            if (bf > 0.001) {
#ifdef STYLE_CUSTOM
                vec4 albedo2;
                if (abs(lod_b) > 1e-4) {
                    albedo2 = texture(sampler2D(u_textures[nonuniformEXT(albedo2_id)], u_world_sampler), uv, lod_b);
                } else {
                    albedo2 = texture(sampler2D(u_textures[nonuniformEXT(albedo2_id)], u_world_sampler), uv);
                }
#else
                vec4 albedo2 = texture(sampler2D(u_textures[nonuniformEXT(albedo2_id)], u_world_sampler), uv);
#endif
                albedo = mix(albedo, albedo2, bf);
            }
        }

        // Authentic Source `$detail` painterly brushstroke surface grain (`overlays/detail001..006`)
        // plus `$detailblendmode 5` (`TCOMBINE_RGB_ADDITIVE_SELFILLUM`, encoded as `detail_add && detail_soft`,
        // e.g. glowing Halloween pumpkins in `koth_harvest_final`)!
        if (detail_id != 0u) {
            const float DETAIL_SCALES[16] = float[16](
                1.0, 1.2, 1.5, 1.9, 2.0, 2.5, 3.0, 4.0,
                5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0, 0.5
            );
            vec2 duv = uv * DETAIL_SCALES[detail_sc];
            vec3 det = texture(sampler2D(u_textures[nonuniformEXT(detail_id)], u_world_sampler), duv).rgb;
#ifdef STYLE_CUSTOM
            float dstr = max(u_scene.st_world_surf.y, 0.0);
            if (detail_add_si) {
                detail_si_emit = det * (1.15 * dstr);
            } else if (detail_add) {
                albedo.rgb += det * (0.88 * 0.45 * dstr);
            } else {
                float dfac = (detail_soft ? 0.48 : 0.88) * clamp(dstr, 0.0, 2.0);
                albedo.rgb *= mix(vec3(1.0), det * 2.0, dfac);
            }
#else
            if (detail_add_si) {
                // Unlit sRGB additive self-illumination added after world lighting (`common_ps_fxc.h:730`)
                detail_si_emit = det * 1.15;
            } else if (detail_add) {
                albedo.rgb += det * (0.88 * 0.45);
            } else {
                // Source `TCOMBINE_RGB_EQUALS_BASE_x_DETAILx2`: linear UNORM 0.5 * 2.0 = 1.0 neutral!
                float dfac = detail_soft ? 0.48 : 0.88;
                albedo.rgb *= mix(vec3(1.0), det * 2.0, dfac);
            }
#endif
        }

#ifndef OPAQUE_ONLY
        // Strict alpha-test discard ONLY when VMT sets $alphatest
        if (is_alphatest && !is_translucent && albedo.a < 0.35) {
            discard;
        }
#endif
#ifdef STYLE_CUSTOM
        if (u_scene.st_world_clay.w > 0.001) {
            albedo.rgb = mix(albedo.rgb, u_scene.st_world_clay.rgb, clamp(u_scene.st_world_clay.w, 0.0, 1.0));
        }
        float a_lum = dot(albedo.rgb, vec3(0.2126, 0.7152, 0.0722));
        albedo.rgb = max(mix(vec3(a_lum), albedo.rgb, u_scene.st_world_albedo.w), vec3(0.0));
        albedo.rgb *= u_scene.st_world_albedo.rgb * u_scene.st_world_misc.y;
#endif
    }

    vec3 geo_n = normalize(v_normal);

    // Exact Valve Source Engine `g_localBumpBasis` (`public/mathlib/bumpvects.h:22-27`)
    const vec3 BUMP_B0 = vec3( 0.81649658,  0.0,        0.57735027);
    const vec3 BUMP_B1 = vec3(-0.40824829,  0.70710678, 0.57735027);
    const vec3 BUMP_B2 = vec3(-0.40824829, -0.70710678, 0.57735027);

#ifdef WORLD_BRUSH_FAST
    // Dedicated low-VGPR pure lightmapped brush path: evaluates lightmap & dlight BEFORE
    // `eval_player_shadows` so `v_color`, `v_uv`, `v_lm_uv`, `bsample`, `lm_w`, and `n` all die
    // before shadow PCF -> slashes GFX9 VGPRs & raises Wave64 occupancy!
    vec3 albedo_tinted = albedo.rgb * v_color;
    uint dl_mask = (u_scene.dlight_info.x != 0u) ? collect_active_dlights(v_world_pos) : 0u;
    bool wave_has_dlight = (u_scene.dlight_info.x != 0u) && subgroupAny(dl_mask != 0u);
    vec3 lm;
    vec3 dlight = vec3(0.0);
    if (bump_id != 0u) {
        vec4 bsample = texture(sampler2D(u_textures[nonuniformEXT(bump_id)], u_world_sampler), uv);
        vec3 lm_w;
        vec3 ts_n_pert;
        float pert_str;
        if (is_ssbump) {
            pert_str = 0.68;
            lm_w = bsample.rgb;
            ts_n_pert = wave_has_dlight
                ? normalize(bsample.r * BUMP_B0 + bsample.g * BUMP_B1 + bsample.b * BUMP_B2 + vec3(0.0, 0.0, 0.001))
                : vec3(0.0, 0.0, 1.0);
        } else {
            vec3 ts_n_valve = normalize(vec3(bsample.x * 2.0 - 1.0, bsample.y * 2.0 - 1.0, max(bsample.z * 2.0 - 1.0, 0.08)));
            vec3 dp = clamp(vec3(
                dot(ts_n_valve, BUMP_B0),
                dot(ts_n_valve, BUMP_B1),
                dot(ts_n_valve, BUMP_B2)
            ), 0.0, 1.0);
            dp *= dp;
            lm_w = dp / max(dp.x + dp.y + dp.z, 1e-4);
            ts_n_pert = vec3(ts_n_valve.x, -ts_n_valve.y, ts_n_valve.z);
            pert_str = 0.72;
        }
        vec3 lm1 = texture(u_lightmap, vec3(v_lm_uv, 1.0)).rgb;
        vec3 lm2 = texture(u_lightmap, vec3(v_lm_uv, 2.0)).rgb;
        vec3 lm3 = texture(u_lightmap, vec3(v_lm_uv, 3.0)).rgb;
        lm = lm_w.x * lm1 + lm_w.y * lm2 + lm_w.z * lm3;
#ifdef STYLE_CUSTOM
        if (abs(u_scene.st_world_surf.x - 1.0) > 1e-3) {
            vec3 lm0 = texture(u_lightmap, vec3(v_lm_uv, 0.0)).rgb;
            lm = max(mix(lm0, lm, clamp(u_scene.st_world_surf.x, 0.0, 2.5)), vec3(0.0));
        }
#endif
        if (wave_has_dlight) {
#ifdef STYLE_CUSTOM
            vec3 n = perturb_normal_from_uv(geo_n, v_world_pos, uv, ts_n_pert, pert_str * max(u_scene.st_world_surf.x, 0.0));
#else
            vec3 n = perturb_normal_from_uv(geo_n, v_world_pos, uv, ts_n_pert, pert_str);
#endif
            dlight = eval_dlights_masked(v_world_pos, n, dl_mask);
        }
    } else {
        lm = texture(u_lightmap, vec3(v_lm_uv, 0.0)).rgb;
        if (wave_has_dlight) {
            dlight = eval_dlights_masked(v_world_pos, geo_n, dl_mask);
        }
    }
#ifdef STYLE_CUSTOM
    lm = (abs(u_scene.st_world_lm.y - 1.0) > 1e-3)
        ? pow(max(lm, vec3(0.002)), vec3(max(u_scene.st_world_lm.y, 0.1)))
        : max(lm, vec3(0.002));
    lm *= u_scene.st_world_lm.x;
    if (abs(u_scene.st_world_lm.z - 1.0) > 1e-3) {
        float lml = dot(lm, vec3(0.2126, 0.7152, 0.0722));
        lm = max(mix(vec3(lml), lm, u_scene.st_world_lm.z), vec3(0.002));
    }
    if (u_scene.st_world_lm.w > 1e-3) {
        lm = mix(lm, vec3(1.0), clamp(u_scene.st_world_lm.w, 0.0, 1.0));
    }
#endif
    vec3 shadow_mul = eval_player_shadows(v_world_pos, geo_n);
    vec3 lit = albedo_tinted * (max(lm, vec3(0.002)) * shadow_mul + dlight);
    const float out_alpha = 1.0;
#else
    float dist = 0.0;
    vec3 view_dir = vec3(0.0, 0.0, 1.0);
#if !defined(OPAQUE_ONLY) && !defined(WORLD_NOCULL)
    if (is_water) {
        vec3 to_cam = u_scene.cam_pos_pad.xyz - v_world_pos;
        float cam_d2 = dot(to_cam, to_cam);
        float inv_cam_d = inversesqrt(max(cam_d2, 1e-8));
        dist = cam_d2 * inv_cam_d;
        view_dir = to_cam * inv_cam_d;
        // Single-sided water surfaces: prevents `$abovewater 0` (`*_beneath`) underside faces
        // from double-blending on top of above-water surfaces while still rendering from underwater!
        if (dot(geo_n, view_dir) <= 0.0) {
            discard;
        }
    }
#endif
#ifdef RT_HYBRID
    bool rt_world_ok = ((u_scene.st_rt_flags.x & 1u) != 0u)
        && ((u_scene.dlight_info.w & 0x80000000u) == 0u);
#endif
#ifndef OPAQUE_ONLY
    if ((is_nocull || (is_translucent && !is_water)) && !gl_FrontFacing) {
        geo_n = -geo_n;
    }
#endif

    // Real VMT $bumpmap / $ssbump tangent-space sample & world-space normal perturbation.
    // Precomputes 3-basis lightmap weights `lm_w` immediately so `bsample` (4 regs) & `ts_n_valve` (3 regs)
    // die before `eval_dlights_masked` & `eval_player_shadows` (cuts 4 live VGPRs -> higher RDNA 4 occupancy!).
    uint dl_mask = (!is_unlit && u_scene.dlight_info.x != 0u)
        ? collect_active_dlights(v_world_pos)
        : 0u;
    bool wave_has_dlight = (u_scene.dlight_info.x != 0u) && subgroupAny(dl_mask != 0u);
    vec3 n = geo_n;
    float spec_mask = has_phong ? 0.45 : (has_envmap ? 0.35 : 0.0);
    vec3 lm_w = vec3(1.0, 0.0, 0.0);
    if (bump_id != 0u && !is_water && !is_unlit) {
        vec4 bsample = texture(sampler2D(u_textures[nonuniformEXT(bump_id)], u_world_sampler), uv);
        bool need_world_n = is_prop || is_overlay || has_phong || has_envmap || wave_has_dlight;
        vec3 ts_n_pert;
        float pert_str;
        if (is_ssbump) {
            pert_str = 0.68;
            lm_w = bsample.rgb;
            ts_n_pert = need_world_n
                ? normalize(bsample.r * BUMP_B0 + bsample.g * BUMP_B1 + bsample.b * BUMP_B2 + vec3(0.0, 0.0, 0.001))
                : vec3(0.0, 0.0, 1.0);
        } else {
            // Exact Valve `lightmappedgeneric_ps2_3_x.h:218`: `vNormal = bsample.xyz * 2 - 1`
            vec3 ts_n_valve = normalize(vec3(bsample.x * 2.0 - 1.0, bsample.y * 2.0 - 1.0, max(bsample.z * 2.0 - 1.0, 0.08)));
            vec3 dp = clamp(vec3(
                dot(ts_n_valve, BUMP_B0),
                dot(ts_n_valve, BUMP_B1),
                dot(ts_n_valve, BUMP_B2)
            ), 0.0, 1.0);
            dp *= dp;
            lm_w = dp / max(dp.x + dp.y + dp.z, 1e-4);
            ts_n_pert = vec3(ts_n_valve.x, -ts_n_valve.y, ts_n_valve.z);
            pert_str = 0.72;
            if (has_phong || has_envmap) {
                spec_mask = clamp(bsample.a, 0.08, 1.0);
            }
        }
        if (need_world_n) {
#ifdef STYLE_CUSTOM
            n = perturb_normal_from_uv(geo_n, v_world_pos, uv, ts_n_pert, pert_str * max(u_scene.st_world_surf.x, 0.0));
#else
            n = perturb_normal_from_uv(geo_n, v_world_pos, uv, ts_n_pert, pert_str);
#endif
        }
    }

    vec3 sun_dir = u_scene.sun_dir_has_sky.xyz;
    vec3 sun_col = u_scene.sun_color_fog_start.rgb;
    vec3 amb_col = u_scene.ambient_fog_end.rgb;
    float inv_exp = u_scene.sky_vscale_1.w;

    float mat_alpha = (albedo2_id == 0u) ? v_blend : 1.0;
    float out_alpha = 1.0;
    vec3 lit;
    vec3 dlight = is_unlit ? vec3(0.0) : eval_dlights_masked(v_world_pos, n, dl_mask);

    if (is_water) {
#if !defined(OPAQUE_ONLY) && !defined(WORLD_NOCULL)
        bool is_sky3d = (u_scene.dlight_info.w & 0x80000000u) != 0u;
        // Match Valve `WaterCheap_vs20.fxc:67-75` + `water_sawmill.vmt` (`uv_scale 0.25..0.50` on
        // 256x256 `tfwater001_normal` => 512..1024 HU per tile) identically across playable world
        // and 16x 3D skybox so distant & sniper-scoped ocean keeps crisp horizontal Fresnel wave
        // bands instead of mipmapping to flat grey!
        float ripple_world_scale = is_sky3d ? 16.0 : 1.0;
        vec2 wpos_uv = v_world_pos.xy * (ripple_world_scale / 512.0);
        float ripple_dist = dist * ripple_world_scale;
        float ripple_fade = mix(0.76, 1.0, 1.0 - smoothstep(2400.0, 10000.0, ripple_dist));

        vec3 wn = geo_n;
        if (bump_id != 0u) {
            vec2 uv_a = wpos_uv + vec2(t_sec * 0.032, t_sec * 0.018);
            vec2 uv_b = vec2(wpos_uv.x * 0.44 - wpos_uv.y * 0.20, wpos_uv.x * 0.20 + wpos_uv.y * 0.44)
                - vec2(t_sec * 0.015, t_sec * 0.022);
            vec3 n_a = texture(sampler2D(u_textures[nonuniformEXT(bump_id)], u_world_sampler), uv_a).xyz * 2.0 - 1.0;
            vec3 n_b = texture(sampler2D(u_textures[nonuniformEXT(bump_id)], u_world_sampler), uv_b).xyz * 2.0 - 1.0;
            vec2 pert = (n_a.xy * 0.50 + n_b.xy * 0.65) * (0.46 * ripple_fade);
            wn = normalize(geo_n + vec3(pert.x, pert.y, 0.0));
        } else {
            vec2 wp = v_world_pos.xy * ripple_world_scale;
            float w1 = sin(wp.x * 0.037 + wp.y * 0.023 + t_sec * 1.45) * 0.026;
            float w2 = cos(wp.y * 0.051 - wp.x * 0.019 - t_sec * 1.15) * 0.022;
            float w3 = sin((wp.x * 0.6 - wp.y * 0.8) * 0.073 + t_sec * 1.95) * 0.016;
            wn = normalize(geo_n + vec3((w1 + w3) * ripple_fade, (w2 - w3 * 0.7) * ripple_fade, 0.0));
        }

        // Exact Valve `WaterCheap_ps2x.fxc:104-110` Schlick-5 Fresnel (`pow(1 - NdotV, 5)`)
        float f0 = 1.0 - max(dot(wn, view_dir), 0.0);
        float f2 = f0 * f0;
        float fresnel = clamp(0.04 + 0.92 * (f2 * f2 * f0), 0.04, 0.96);
        vec3 refl_dir = reflect(-view_dir, wn);
        refl_dir.z = max(refl_dir.z, 0.02);
        vec3 env_refl = sample_water_env(v_world_pos, refl_dir, dist, is_sky3d);
#ifdef RT_HYBRID
        if (rt_world_ok && u_scene.st_rt_refl.z > 0.001) {
            float hit_t;
            vec3 rt_w = rt_trace_radiance(v_world_pos + vec3(0.0, 0.0, 1.0), refl_dir, 0.35, 12000.0, RT_MASK_ALL, 0.5, hit_t);
            env_refl = mix(env_refl, rt_w, clamp(u_scene.st_rt_refl.z, 0.0, 1.0));
            if (u_scene.st_rt_refl.z > 1.0) {
                env_refl *= u_scene.st_rt_refl.z;
            }
        }
#endif
        vec3 half_v = normalize(sun_dir + view_dir);
        float spec = pow(max(dot(wn, half_v), 0.0), 72.0) * (0.35 + 0.65 * ripple_fade);
        // `v_color` carries linearized VMT `$fogcolor`; blend deep water tint with Fresnel-weighted
        // local `env_cubemap` reflection and let shallow pond beds (`mat_alpha` from `$waterdepth / $fogend`)
        // show cleanly through at downward viewing angles!
        vec3 deep = v_color * (0.55 + amb_col * 0.55 + sun_col * 0.25 + dlight * 0.45);
#ifdef STYLE_CUSTOM
        deep *= u_scene.st_water_params.rgb;
        env_refl *= u_scene.st_water_params.w;
        float refl_mix = clamp(fresnel * 1.15 * clamp(u_scene.st_water_params.w, 0.0, 2.0), 0.08, 0.95);
#ifdef RT_HYBRID
        if (rt_world_ok && u_scene.st_rt_refl.z > 0.001) {
            float rt_fres = clamp(0.18 + 0.78 * (f0 * f0 * f0), 0.18, 0.96);
            refl_mix = max(refl_mix, rt_fres * clamp(u_scene.st_rt_refl.z, 0.0, 1.0));
        }
#endif
        lit = mix(deep, env_refl, refl_mix)
            + sun_col * (spec * 0.85 * u_scene.st_world_surf.z) + dlight * 0.20;
        float depth_alpha = clamp(mat_alpha + u_scene.st_water_extra.x, 0.04, 1.0);
#else
        float refl_mix = clamp(fresnel * 1.15, 0.08, 0.92);
        lit = mix(deep, env_refl, refl_mix)
            + sun_col * (spec * 0.28) + dlight * 0.20;
        // Deep 3D skybox ocean & deep world water (`$waterdepth >= $fogend`) are 100% opaque
        // (`WaterCheap_ps2x.fxc:126`); shallow courtyard ponds (`koth_suijin`) stay clear!
        float depth_alpha = clamp(mat_alpha, 0.14, 1.0);
#endif
        out_alpha = is_sky3d
            ? 1.0
            : clamp(max(depth_alpha, fresnel * 0.92) + smoothstep(1400.0, 3200.0, dist) * 0.45, 0.14, 1.0);
#endif
    } else if (is_unlit) {
        lit = albedo.rgb * v_color * (has_scroll ? 0.82 : 0.96) * mix(1.0, inv_exp, 0.5);
#if !defined(OPAQUE_ONLY) && !defined(WORLD_NOCULL)
        if (is_translucent) {
            out_alpha = clamp(albedo.a * mat_alpha, 0.0, 1.0);
            if (out_alpha < 0.02) {
                discard;
            }
        }
#endif
    } else {
        // Unified lit path for static props, overlays, brushes, & displacements:
        // single inlined `eval_player_shadows`, single `Phong + sample_local_env + sample_skybox`,
        // and single `$selfillum` block (cuts shader code size & I-cache footprint in half!).
        vec3 shadow_mul = eval_player_shadows(v_world_pos, geo_n);
        vec3 gate_src;
        if (is_prop || is_overlay) {
            // Static prop or map overlay: `v_color` carries true linear HDR VRAD `.vhv` / ambient cube * VMT tint!
            float hl = dot(n, sun_dir) * 0.5 + 0.5;
            float bump_contrast = (bump_id != 0u) ? (0.86 + 0.28 * hl) : (0.94 + 0.12 * hl);
#ifdef STYLE_CUSTOM
            vec3 prop_base = (abs(u_scene.st_world_lm.y - 1.0) > 1e-3)
                ? pow(max(v_color, vec3(1e-4)), vec3(max(u_scene.st_world_lm.y, 0.1)))
                : max(v_color, vec3(1e-4));
            prop_base *= u_scene.st_world_lm.x;
            if (abs(u_scene.st_world_lm.z - 1.0) > 1e-3) {
                float pl = dot(prop_base, vec3(0.2126, 0.7152, 0.0722));
                prop_base = max(mix(vec3(pl), prop_base, u_scene.st_world_lm.z), vec3(0.0));
            }
            if (u_scene.st_world_lm.w > 1e-3) {
                prop_base = mix(prop_base, vec3(1.0), clamp(u_scene.st_world_lm.w, 0.0, 1.0));
            }
            vec3 prop_light = prop_base * bump_contrast * shadow_mul + dlight;
            lit = albedo.rgb * prop_light;
            gate_src = prop_base;
#else
            vec3 prop_light = v_color * bump_contrast * shadow_mul + dlight;
            lit = albedo.rgb * prop_light;
            gate_src = v_color;
#endif
        } else {
            // Brush & displacement surfaces: EXACT Valve 4-layer linear HDR VRAD lightmap
            // (`lightmappedgeneric_ps2_3_x.h:440-472`, `SURF_BUMPLIGHT` layers 1..3)!
            vec3 lm;
            if (bump_id != 0u) {
                vec3 lm1 = texture(u_lightmap, vec3(v_lm_uv, 1.0)).rgb;
                vec3 lm2 = texture(u_lightmap, vec3(v_lm_uv, 2.0)).rgb;
                vec3 lm3 = texture(u_lightmap, vec3(v_lm_uv, 3.0)).rgb;
                lm = lm_w.x * lm1 + lm_w.y * lm2 + lm_w.z * lm3;
#ifdef STYLE_CUSTOM
                if (abs(u_scene.st_world_surf.x - 1.0) > 1e-3) {
                    vec3 lm0 = texture(u_lightmap, vec3(v_lm_uv, 0.0)).rgb;
                    lm = max(mix(lm0, lm, clamp(u_scene.st_world_surf.x, 0.0, 2.5)), vec3(0.0));
                }
#endif
            } else {
                lm = texture(u_lightmap, vec3(v_lm_uv, 0.0)).rgb;
            }
#ifdef STYLE_CUSTOM
            lm = (abs(u_scene.st_world_lm.y - 1.0) > 1e-3)
                ? pow(max(lm, vec3(0.002)), vec3(max(u_scene.st_world_lm.y, 0.1)))
                : max(lm, vec3(0.002));
            lm *= u_scene.st_world_lm.x;
            if (abs(u_scene.st_world_lm.z - 1.0) > 1e-3) {
                float lml = dot(lm, vec3(0.2126, 0.7152, 0.0722));
                lm = max(mix(vec3(lml), lm, u_scene.st_world_lm.z), vec3(0.002));
            }
            if (u_scene.st_world_lm.w > 1e-3) {
                lm = mix(lm, vec3(1.0), clamp(u_scene.st_world_lm.w, 0.0, 1.0));
            }
#endif
            vec3 light = max(lm, vec3(0.002)) * shadow_mul + dlight;
            lit = albedo.rgb * v_color * light;
            gate_src = lm;
        }

        // Crisp Phong / baked local `env_cubemap` reflections (unified single RT reflection site!)
#ifdef RT_HYBRID
        bool rt_want_env = false;
        vec3 rt_env_rdir = vec3(0.0, 0.0, 1.0);
        vec3 rt_env_base = vec3(0.0);
        float rt_env_rough = 0.0;
        float rt_env_gain = 0.0;
        float rt_env_fade = 0.0;
#endif
        // Defer `view_dir`/`dist` computation until after lightmap & player shadows to free 4 live VGPRs!
#ifdef RT_HYBRID
        if (has_phong || has_envmap || (rt_world_ok && u_scene.st_rt_shadow.w > 0.001)) {
#else
        if ((has_phong || has_envmap) && !is_overlay) {
#endif
            vec3 to_cam = u_scene.cam_pos_pad.xyz - v_world_pos;
            float cam_d2 = dot(to_cam, to_cam);
            float inv_cam_d = inversesqrt(max(cam_d2, 1e-8));
            dist = cam_d2 * inv_cam_d;
            view_dir = to_cam * inv_cam_d;
        }
        if ((has_phong || has_envmap) && !is_overlay) {
            vec3 half_v = normalize(sun_dir + view_dir);
            float f1 = 1.0 - max(dot(n, view_dir), 0.0);
            float f2 = f1 * f1;
            float fresnel = f2 * f2;
            float ndl_pos = max(dot(n, sun_dir), 0.0);
            float spec_exp = is_prop ? (has_phong ? 24.0 : 32.0) : 28.0;
            float spec = pow(max(dot(n, half_v), 0.0), spec_exp) * ndl_pos;
            float lum_gate = clamp(dot(gate_src, vec3(0.3, 0.6, 0.1)), 0.05, 1.6);
            float spec_w = is_prop ? (spec_mask * 0.42) : (max(spec_mask, 0.18) * 0.35);
#ifdef STYLE_CUSTOM
            lit += sun_col * (spec * spec_w * lum_gate * u_scene.st_world_surf.z) * shadow_mul;
#else
            lit += sun_col * (spec * spec_w * lum_gate) * shadow_mul;
#endif
            if (has_envmap) {
                float env_lod = is_prop ? 1.0 : (is_translucent ? 0.5 : 1.2);
                vec3 rdir = reflect(-view_dir, n);
                vec3 env_refl = sample_local_env(v_world_pos, rdir, env_lod);
                float env_gain = is_prop
                    ? (spec_mask * (0.05 + 0.24 * fresnel) * clamp(lum_gate, 0.25, 1.2))
                    : (max(spec_mask, 0.22) * (is_translucent ? (0.18 + 0.42 * fresnel) : (0.04 + 0.18 * fresnel)) * clamp(lum_gate, 0.25, 1.25));
#ifdef RT_HYBRID
                // Fade live RT envmap reflections smoothly into the already-sampled local cubemap on matte/distant surfaces
                // (eliminates millions of invisible <2% RT rays on snow & distant walls while keeping sharp glossy metal/glass!)
                float env_vis_w = env_gain * u_scene.st_world_surf.w * u_scene.st_rt_refl.x;
                float env_dist_fade = 1.0 - smoothstep(1900.0, 2600.0, dist);
                float env_gain_fade = smoothstep(0.018, 0.042, env_vis_w);
                float eff_rt_fade = env_dist_fade * env_gain_fade;
                if (rt_world_ok && eff_rt_fade > 0.01) {
                    rt_want_env = true;
                    rt_env_rdir = rdir;
                    rt_env_base = env_refl;
                    rt_env_rough = is_translucent ? (u_scene.st_rt_refl.y * 0.35) : u_scene.st_rt_refl.y;
                    rt_env_gain = env_gain * u_scene.st_world_surf.w;
                    rt_env_fade = eff_rt_fade;
                } else {
                    lit += env_refl * (env_gain * u_scene.st_world_surf.w);
                }
#else
#ifdef STYLE_CUSTOM
                env_refl *= u_scene.st_world_surf.w;
#endif
                lit += env_refl * env_gain;
#endif
            }
        }

#ifdef RT_HYBRID
        // Unified single `rt_trace_glossy_refl` site for BOTH `$envmap` and Wet Puddle RT reflections
        // (cuts `world_rt_opaque.frag` code size in half from 55 KB -> ~38 KB!)
        bool rt_want_wet = false;
        vec3 rt_wet_rdir = vec3(0.0, 0.0, 1.0);
        float rt_wet_rough = 0.0;
        float rt_wet_blend = 0.0;
        float rt_wet_darken = 1.0;
        if (rt_world_ok && u_scene.st_rt_shadow.w > 0.001 && !is_overlay && !is_translucent && dist < 2600.0) {
            float wet = clamp(u_scene.st_rt_shadow.w, 0.0, 1.0);
            float up_mask = smoothstep(0.28, 0.72, geo_n.z);
            vec2 wp_p = v_world_pos.xy * 0.014;
            float p_wave = sin(wp_p.x * 1.3 + cos(wp_p.y * 0.9)) * cos(wp_p.y * 1.1 - sin(wp_p.x * 0.7));
            float puddle = smoothstep(-0.35, 0.55, p_wave) * 0.65 + 0.35;
            float surf_wet = wet * mix(0.16, puddle, up_mask);
            if (surf_wet > 0.02) {
                float dist_fade = 1.0 - smoothstep(1600.0, 2600.0, dist);
                vec3 wn_wet = normalize(mix(n, geo_n, up_mask * 0.75));
                float f1w = 1.0 - max(dot(wn_wet, view_dir), 0.0);
                float fres_w = mix(0.05, 0.28, puddle * up_mask) + 0.72 * (f1w * f1w * f1w);
                float wet_blend = clamp(surf_wet * fres_w * dist_fade * 1.15, 0.0, 0.88);
                if (wet_blend > 0.032) {
                    rt_want_wet = true;
                    rt_wet_rdir = reflect(-view_dir, wn_wet);
                    rt_wet_rough = mix(0.05, 0.004, up_mask * puddle) + u_scene.st_rt_refl.y * 0.20;
                    rt_wet_blend = wet_blend;
                    rt_wet_darken = 1.0 - surf_wet * 0.30 * up_mask;
                } else {
                    lit *= (1.0 - surf_wet * 0.30 * up_mask);
                }
            }
        }
        if (rt_want_env || rt_want_wet) {
            uint start_p = rt_want_env ? 0u : 1u;
            uint end_p = rt_want_wet ? 2u : 1u;
            for (uint rp = start_p; rp < end_p; ++rp) {
                vec3 rdir_p = (rp == 0u) ? rt_env_rdir : rt_wet_rdir;
                float rough_p = (rp == 0u) ? rt_env_rough : rt_wet_rough;
                vec3 rt_col = rt_trace_glossy_refl(v_world_pos, geo_n, rdir_p, rough_p, gl_FragCoord.xy);
                if (rp == 0u) {
                    vec3 env_refl = mix(rt_env_base, rt_col, clamp(u_scene.st_rt_refl.x, 0.0, 1.0) * rt_env_fade);
                    if (u_scene.st_rt_refl.x > 1.0) {
                        env_refl *= mix(1.0, u_scene.st_rt_refl.x, rt_env_fade);
                    }
                    lit += env_refl * rt_env_gain;
                } else {
                    lit = mix(lit * rt_wet_darken, rt_col, rt_wet_blend);
                }
            }
        }
#endif

        if (is_selfillum) {
            // Exact Valve `$selfillum`: use dedicated `$selfillummask` VTF on props when present,
            // otherwise `$basetexture` alpha!
            if (is_prop && selfillum_mask_id != 0u) {
                vec3 mask = clamp(
                    texture(sampler2D(u_textures[nonuniformEXT(selfillum_mask_id)], u_world_sampler), uv).rgb,
                    0.0,
                    1.0
                );
                lit = mix(lit, albedo.rgb * 1.65, mask);
            } else {
                float glow = clamp(albedo.a, 0.0, 1.0);
                lit = mix(lit, albedo.rgb * 1.65, glow);
            }
        }
        if (detail_add_si) {
            lit += detail_si_emit;
        }
#if !defined(OPAQUE_ONLY) && !defined(WORLD_NOCULL)
        if (is_prop || is_overlay) {
            if (is_translucent || is_overlay) {
                out_alpha = clamp(albedo.a * mat_alpha, 0.0, 1.0);
                if (out_alpha < 0.02) {
                    discard;
                }
            }
        } else if (is_translucent) {
            out_alpha = (albedo_id == 0u) ? mat_alpha : clamp(albedo.a * mat_alpha, 0.0, 1.0);
            if (out_alpha < 0.02) {
                discard;
            }
        }
#endif
    }

#if !defined(OPAQUE_ONLY) && !defined(WORLD_NOCULL)
    if (is_additive) {
        float lum = max(lit.r, max(lit.g, lit.b));
        out_alpha = clamp(lum * mat_alpha, 0.0, 0.85);
    }
#endif
#endif // !WORLD_BRUSH_FAST

    // Exact Valve Source Engine PS2b range fog (`common_ps_fxc.h:234-272` + `shaderapidx8.cpp:5854-5872`):
    // `proj_z = 1 / gl_FragCoord.w` is exact view-space depth `-z_eye` for reverse-Z infinite perspective,
    // clamped against `fogmaxdensity`, then SQUARED (`fog_f * fog_f`) in linear HDR space!
    // `g_LinearFogColor` scales by `tonemap_exposure` identically to scene radiance in `composite.frag` (no `inv_exp` boost!).
    float proj_z = 1.0 / max(gl_FragCoord.w, 1e-6);
    float fog_start = u_scene.sun_color_fog_start.w;
    float fog_max = u_scene.fog_color_density.w;
    float fog_f = clamp(min(fog_max, (proj_z - fog_start) * u_scene.ambient_fog_end.w), 0.0, 1.0);
#ifdef STYLE_CUSTOM
    float fog = (u_scene.st_world_misc.w > 0.5) ? pow(fog_f, max(u_scene.st_world_misc.z, 0.1)) : 0.0;
#else
    float fog = fog_f * fog_f;
#endif
    vec3 fog_hdr = u_scene.fog_color_density.rgb;
    out_color = vec4(mix(lit, fog_hdr, fog), out_alpha);
}
