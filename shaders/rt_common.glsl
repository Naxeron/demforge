// Shared Vulkan 1.3 inline hardware ray-tracing utilities (`VK_KHR_ray_query`).
//
// Expects the including shader to define:
//   - `#extension GL_EXT_ray_query : require`
//   - `RT_SET` (descriptor set index for `VkRtContext::rt_desc_layout`)
//   - `u_world_sampler`, `u_clamp_sampler`, `u_lightmap`, `u_textures[]`, `u_scene` (with `STYLE_CUSTOM` fields)
//   - `u_char_textures[]`, `u_materials[]`, `u_char_cubemaps[]`

const uint RT_MASK_WORLD    = 0x01u;
const uint RT_MASK_SUBMODEL = 0x02u;
const uint RT_MASK_DYNAMIC  = 0x04u;
const uint RT_MASK_ALL      = 0x07u;
const uint RT_MASK_TRANS    = 0x08u;
const uint RT_MASK_PT       = 0x0Fu;

struct GpuWorldVertRaw {
    vec4 a; // pos.xyz, normal.x
    vec4 b; // normal.yz, uv.xy
    vec4 c; // lm_uv.xy, color.rg
    vec4 d; // color.b, tex_id, tex_id2, blend_flags
};

struct RtGeoEntry {
    uint first_index;
    uint flags; // bit 0: dynamic model, bit 1: alphatest check, bit 2: submodel
    uint pad0;
    uint pad1;
};

struct RtDynVertAttr {
    vec4 nrm_u; // xyz = world normal, w = uv.x
    uvec4 meta; // x = floatBitsToUint(uv.y), y = tex_id, z = flags, w = draw_idx
};

struct RtDynDrawDesc {
    mat4 model;
    vec4 tint_uber;
    vec4 amb_top_sun;
    vec4 amb_bot_burn;
    uvec4 meta;  // x = first_index, y = tri_count, z = dst_tri_offset, w = bone_offset
    uvec4 extra; // x = override_mat_id | (invuln_state<<16), y = has_item_paint, z = cubemap_id, w = 0
};

struct RtWorldLight {
    vec4 origin_radius;
    vec4 intensity_type;
    vec4 normal_stop;
    vec4 attn_spot;
};

layout(set = RT_SET, binding = 0) uniform accelerationStructureEXT u_tlas;
layout(set = RT_SET, binding = 1, std430) readonly buffer RtWorldVb {
    GpuWorldVertRaw u_rt_world_vb[];
};
layout(set = RT_SET, binding = 2, std430) readonly buffer RtWorldIb {
    uint u_rt_world_ib[];
};
layout(set = RT_SET, binding = 3, std430) readonly buffer RtGeoTable {
    RtGeoEntry u_rt_geo[];
};
layout(set = RT_SET, binding = 4, std430) readonly buffer RtDynAttrs {
    RtDynVertAttr u_rt_dyn_attr[];
};
layout(set = RT_SET, binding = 5, std430) readonly buffer RtDynDraws {
    RtDynDrawDesc u_rt_dyn_draws[];
};
layout(set = RT_SET, binding = 6, std430) readonly buffer RtWorldLights {
    RtWorldLight u_rt_world_lights[];
};

float rt_ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void rt_make_onb(vec3 n, out vec3 t, out vec3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bx = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * bx, -s * n.x);
    b = vec3(bx, s + n.y * n.y * a, -n.y);
}

vec3 rt_sample_skybox(vec3 dir) {
    vec3 c;
    if ((u_scene.st_flags.x & 1u) != 0u) {
        c = u_scene.st_sky_extra.rgb;
    } else if (u_scene.sun_dir_has_sky.w < 0.5) {
        vec3 d = normalize(dir);
        vec3 horizon = u_scene.fog_color_density.rgb;
        vec3 zenith = max(u_scene.ambient_fog_end.rgb * 0.7, horizon * 0.45);
        c = mix(horizon, zenith, clamp(d.z * 0.85 + 0.15, 0.0, 1.0));
    } else {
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
        c = textureLod(sampler2D(u_textures[nonuniformEXT(tex_id)], u_clamp_sampler), uv, 0.0).rgb;
        float sky_lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
        c = max(mix(vec3(sky_lum), c, u_scene.st_sky_extra.w), vec3(0.0));
        c *= u_scene.st_sky_params.rgb * u_scene.st_sky_params.w;
    }
    return c;
}

bool rt_candidate_opaque(rayQueryEXT rq) {
    uint custom = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
    uint geom = rayQueryGetIntersectionGeometryIndexEXT(rq, false);
    RtGeoEntry ge = u_rt_geo[custom + geom];
    if ((ge.flags & 2u) == 0u) {
        return true;
    }
    uint prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
    vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, false);
    float w0 = 1.0 - bary.x - bary.y;

    if ((ge.flags & 1u) == 0u) {
        uint ib = ge.first_index + prim * 3u;
        GpuWorldVertRaw v0 = u_rt_world_vb[u_rt_world_ib[ib]];
        uint bflags = floatBitsToUint(v0.d.w) >> 16u;
        if ((bflags & 1u) == 0u) {
            return true; // $nocull without $alphatest is solid
        }
        GpuWorldVertRaw v1 = u_rt_world_vb[u_rt_world_ib[ib + 1u]];
        GpuWorldVertRaw v2 = u_rt_world_vb[u_rt_world_ib[ib + 2u]];
        vec2 uv = v0.b.zw * w0 + v1.b.zw * bary.x + v2.b.zw * bary.y;
        uint albedo_id = floatBitsToUint(v0.d.y) & 0xFFFFu;
        float a = textureLod(sampler2D(u_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv, 0.0).a;
        return a >= 0.35;
    } else {
        uint vb = ge.first_index + prim * 3u;
        RtDynVertAttr a0 = u_rt_dyn_attr[vb];
        uint mflags = a0.meta.z & 0xFFFFu;
        if ((mflags & 1u) == 0u) {
            return true;
        }
        RtDynVertAttr a1 = u_rt_dyn_attr[vb + 1u];
        RtDynVertAttr a2 = u_rt_dyn_attr[vb + 2u];
        vec2 uv0 = vec2(a0.nrm_u.w, uintBitsToFloat(a0.meta.x));
        vec2 uv1 = vec2(a1.nrm_u.w, uintBitsToFloat(a1.meta.x));
        vec2 uv2 = vec2(a2.nrm_u.w, uintBitsToFloat(a2.meta.x));
        vec2 uv = uv0 * w0 + uv1 * bary.x + uv2 * bary.y;
        uint albedo_id = a0.meta.y & 0xFFFFu;
        float a = textureLod(sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv, 0.0).a;
        return a >= 0.35;
    }
}

bool rt_trace_occluded(vec3 origin, vec3 dir, float t_min, float t_max, uint cull_mask) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq,
        u_tlas,
        gl_RayFlagsTerminateOnFirstHitEXT,
        cull_mask,
        origin,
        t_min,
        dir,
        t_max
    );
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            if (rt_candidate_opaque(rq)) {
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
    }
    return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}

// Fast approximate dynamic point-light accumulation at a secondary ray hit point (so rockets,
// explosions, and Medigun beams illuminate reflected walls, floors, and GI bounces!).
vec3 rt_eval_hit_dlights(vec3 wp, vec3 n) {
    uint count = min(u_scene.dlight_info.x, 16u);
    vec3 acc = vec3(0.0);
    for (uint i = 0u; i < count; ++i) {
        vec3 to_l = u_scene.dlight_pos_rad[i].xyz - wp;
        float inv_r = u_scene.dlight_pos_rad[i].w;
        float d2 = dot(to_l, to_l);
        if (d2 * (inv_r * inv_r) < 1.0) {
            float inv_d = inversesqrt(max(d2, 1e-6));
            float atten = 1.0 - (d2 * inv_d) * inv_r;
            atten *= atten;
            float ndl = clamp(dot(n, to_l * inv_d) * 0.65 + 0.35, 0.15, 1.0);
            acc += u_scene.dlight_col[i].rgb * (atten * ndl);
        }
    }
    return acc;
}

// Soft cone-jittered Vogel-disk hardware RT shadow evaluation (1..4 taps, zero banding!).
// Returns shadow occlusion factor in `[0..1]` (`0` = lit, `1` = fully occluded).
float rt_eval_soft_shadow(
    vec3 wp,
    vec3 geo_n,
    vec3 l_dir,
    float cone_tan,
    uint samples,
    uint cull_mask,
    float t_min,
    float t_max,
    vec2 frag_xy
) {
    uint n_tap = clamp(samples, 1u, 4u);
    vec3 orig = wp + geo_n * t_min;
    if (n_tap == 1u || cone_tan <= 1e-4) {
        return rt_trace_occluded(orig, l_dir, 0.05, t_max, cull_mask) ? 1.0 : 0.0;
    }
    vec3 tang, bitang;
    rt_make_onb(l_dir, tang, bitang);
    float rot = rt_ign(frag_xy) * 6.2831853;
    const float GOLDEN = 2.39996323;
    float occ = 0.0;
    for (uint i = 0u; i < n_tap; ++i) {
        float r = sqrt((float(i) + 0.5) / float(n_tap)) * cone_tan;
        float a = float(i) * GOLDEN + rot;
        vec3 d = normalize(l_dir + (tang * cos(a) + bitang * sin(a)) * r);
        if (dot(d, geo_n) > 0.01) {
            occ += rt_trace_occluded(orig, d, 0.05, t_max, cull_mask) ? 1.0 : 0.0;
        }
    }
    return occ / float(n_tap);
}

// Trace a radiance ray through the full TF2 scene (static BSP world + moving doors/trains +
// live GPU-skinned players/weapons/hats/Übercharge + 6-face HDR skybox on miss).
vec3 rt_trace_radiance(vec3 origin, vec3 dir, float t_min, float t_max, uint cull_mask, float tex_lod, out float hit_t) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq,
        u_tlas,
        gl_RayFlagsNoneEXT,
        cull_mask,
        origin,
        t_min,
        dir,
        t_max
    );
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            if (rt_candidate_opaque(rq)) {
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
        hit_t = -1.0;
        return rt_sample_skybox(dir);
    }

    hit_t = rayQueryGetIntersectionTEXT(rq, true);
    uint custom = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
    uint geom = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
    uint prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
    vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
    float w0 = 1.0 - bary.x - bary.y;
    vec3 hit_pos = origin + dir * hit_t;
    RtGeoEntry ge = u_rt_geo[custom + geom];

    vec3 lit;
    if ((ge.flags & 1u) == 0u) {
        // Static BSP world / displacements / static props / moving brush submodels
        uint ib = ge.first_index + prim * 3u;
        GpuWorldVertRaw v0 = u_rt_world_vb[u_rt_world_ib[ib]];
        GpuWorldVertRaw v1 = u_rt_world_vb[u_rt_world_ib[ib + 1u]];
        GpuWorldVertRaw v2 = u_rt_world_vb[u_rt_world_ib[ib + 2u]];

        vec3 n_local = normalize(
            vec3(v0.a.w, v0.b.xy) * w0
            + vec3(v1.a.w, v1.b.xy) * bary.x
            + vec3(v2.a.w, v2.b.xy) * bary.y
        );
        vec3 n = n_local;
        if ((ge.flags & 4u) != 0u) {
            mat4x3 o2w = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
            n = normalize(mat3(o2w) * n_local);
        }
        if (dot(n, dir) > 0.0) {
            n = -n;
        }
        vec2 uv = v0.b.zw * w0 + v1.b.zw * bary.x + v2.b.zw * bary.y;
        vec2 lm_uv = v0.c.xy * w0 + v1.c.xy * bary.x + v2.c.xy * bary.y;
        vec3 vcol = vec3(v0.c.zw, v0.d.x) * w0
            + vec3(v1.c.zw, v1.d.x) * bary.x
            + vec3(v2.c.zw, v2.d.x) * bary.y;

        uint tex_id = floatBitsToUint(v0.d.y);
        uint tex_id2 = floatBitsToUint(v0.d.z);
        uint bf_raw = floatBitsToUint(v0.d.w);
        uint bflags = bf_raw >> 16u;
        bool is_prop = (bflags & 2u) != 0u;
        bool is_selfillum = (bflags & 8u) != 0u;
        bool is_unlit = (bflags & 16u) != 0u;
        bool is_overlay = (bflags & 128u) != 0u;
        uint albedo_id = tex_id & 0xFFFFu;
        uint albedo2_id = is_prop ? 0u : (tex_id2 & 0xFFFFu);

        vec4 albedo = textureLod(
            sampler2D(u_textures[nonuniformEXT(albedo_id)], u_world_sampler),
            uv,
            tex_lod
        );
        if (albedo2_id != 0u) {
            float b0 = float(bf_raw & 0xFFFFu) * (1.0 / 65535.0);
            float b1 = float(floatBitsToUint(v1.d.w) & 0xFFFFu) * (1.0 / 65535.0);
            float b2 = float(floatBitsToUint(v2.d.w) & 0xFFFFu) * (1.0 / 65535.0);
            float bf = b0 * w0 + b1 * bary.x + b2 * bary.y;
            if (bf > 0.005) {
                vec4 a2 = textureLod(
                    sampler2D(u_textures[nonuniformEXT(albedo2_id)], u_world_sampler),
                    uv,
                    tex_lod
                );
                albedo = mix(albedo, a2, bf);
            }
        }
        if (u_scene.st_world_clay.w > 0.001) {
            albedo.rgb = mix(albedo.rgb, u_scene.st_world_clay.rgb, clamp(u_scene.st_world_clay.w, 0.0, 1.0));
        }
        float a_lum = dot(albedo.rgb, vec3(0.2126, 0.7152, 0.0722));
        albedo.rgb = max(mix(vec3(a_lum), albedo.rgb, u_scene.st_world_albedo.w), vec3(0.0));
        albedo.rgb *= u_scene.st_world_albedo.rgb * u_scene.st_world_misc.y;

        if (is_unlit) {
            lit = albedo.rgb * vcol;
        } else {
            vec3 dlight = rt_eval_hit_dlights(hit_pos, n);
            if (is_prop || is_overlay) {
                float hl = dot(n, u_scene.sun_dir_has_sky.xyz) * 0.5 + 0.5;
                vec3 pbase = pow(max(vcol, vec3(1e-4)), vec3(max(u_scene.st_world_lm.y, 0.1))) * u_scene.st_world_lm.x;
                float pl = dot(pbase, vec3(0.2126, 0.7152, 0.0722));
                pbase = max(mix(vec3(pl), pbase, u_scene.st_world_lm.z), vec3(0.0));
                pbase = mix(pbase, vec3(1.0), clamp(u_scene.st_world_lm.w, 0.0, 1.0));
                lit = albedo.rgb * (pbase * (0.94 + 0.12 * hl) + dlight);
            } else {
                vec3 lm = textureLod(u_lightmap, vec3(lm_uv, 0.0), 0.0).rgb;
                lm = pow(max(lm, vec3(0.002)), vec3(max(u_scene.st_world_lm.y, 0.1))) * u_scene.st_world_lm.x;
                float lml = dot(lm, vec3(0.2126, 0.7152, 0.0722));
                lm = max(mix(vec3(lml), lm, u_scene.st_world_lm.z), vec3(0.002));
                lm = mix(lm, vec3(1.0), clamp(u_scene.st_world_lm.w, 0.0, 1.0));
                lit = albedo.rgb * vcol * (lm + dlight);
            }
            if (is_selfillum) {
                lit = mix(lit, albedo.rgb * 1.65, clamp(albedo.a, 0.0, 1.0));
            }
        }
    } else {
        // Live GPU-skinned TF2 mercenary, weapon, hat, building, payload cart, or projectile!
        uint vb = ge.first_index + prim * 3u;
        RtDynVertAttr a0 = u_rt_dyn_attr[vb];
        RtDynVertAttr a1 = u_rt_dyn_attr[vb + 1u];
        RtDynVertAttr a2 = u_rt_dyn_attr[vb + 2u];
        RtDynDrawDesc d = u_rt_dyn_draws[a0.meta.w];

        vec3 n = normalize(a0.nrm_u.xyz * w0 + a1.nrm_u.xyz * bary.x + a2.nrm_u.xyz * bary.y);
        if (dot(n, dir) > 0.0) {
            n = -n;
        }
        vec2 uv0 = vec2(a0.nrm_u.w, uintBitsToFloat(a0.meta.x));
        vec2 uv1 = vec2(a1.nrm_u.w, uintBitsToFloat(a1.meta.x));
        vec2 uv2 = vec2(a2.nrm_u.w, uintBitsToFloat(a2.meta.x));
        vec2 uv = uv0 * w0 + uv1 * bary.x + uv2 * bary.y;

        uint override_mat = d.extra.x & 0xFFFFu;
        uint invuln_state = (d.extra.x >> 16u) & 0xFFu;
        uint mat_id = (override_mat != 0u) ? override_mat : (a0.meta.z >> 16u);
        uint albedo_id = (override_mat != 0u)
            ? (u_materials[mat_id].fx_slots.z & 0xFFFFu)
            : (a0.meta.y & 0xFFFFu);

        vec4 albedo = textureLod(
            sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_world_sampler),
            uv,
            tex_lod
        );
        vec3 base_rgb = albedo.rgb * d.tint_uber.rgb;
        float m_lum = dot(base_rgb, vec3(0.2126, 0.7152, 0.0722));
        base_rgb = max(mix(vec3(m_lum), base_rgb, u_scene.st_model_albedo.w), vec3(0.0))
            * u_scene.st_model_albedo.rgb * u_scene.st_model_misc.z;

        float lm_scale = max(u_scene.sky_vscale_1.z, 1.0);
        vec3 amb = mix(d.amb_bot_burn.rgb, d.amb_top_sun.rgb, n.z * 0.5 + 0.5);
        float ndl = clamp(dot(n, u_scene.sun_dir_has_sky.xyz) * 0.5 + 0.5, 0.0, 1.0);
        vec3 sun_c = u_scene.sun_color_fog_start.rgb * lm_scale;
        vec3 dlight = rt_eval_hit_dlights(hit_pos, n);
        lit = base_rgb * (
            amb * u_scene.st_model_light.x
            + sun_c * (ndl * ndl * d.amb_top_sun.a * u_scene.st_model_light.y)
            + dlight
        );

        // Make Übercharged mercenaries gleam & emit iconic team radiance in reflections & GI!
        if (invuln_state != 0u) {
            uint ccm = u_materials[mat_id].fx_slots.y;
            vec3 etint = u_materials[mat_id].env_rim_tint.rgb;
            if (ccm != 0u) {
                vec3 env_c = textureLod(
                    samplerCube(u_char_cubemaps[nonuniformEXT(ccm)], u_clamp_sampler),
                    reflect(dir, n),
                    1.0
                ).rgb;
                lit += env_c * etint * (1.15 * u_scene.st_model_fx.x);
            } else {
                lit += base_rgb * (1.35 * u_scene.st_model_fx.x);
            }
        } else if (d.amb_bot_burn.a > 0.05) {
            // Burning player emits warm fire glow into reflections & GI
            lit += vec3(1.6, 0.55, 0.12) * (d.amb_bot_burn.a * 0.65 * u_scene.st_model_fx.y);
        }
    }

    // Apply Source PS2b distance fog along the ray length so distant reflections blend cleanly
    if (u_scene.st_world_misc.w > 0.5) {
        float fog_f = clamp(
            min(u_scene.fog_color_density.w, (hit_t - u_scene.sun_color_fog_start.w) * u_scene.ambient_fog_end.w),
            0.0,
            1.0
        );
        float fog = pow(fog_f, max(u_scene.st_world_misc.z, 0.1));
        lit = mix(lit, u_scene.fog_color_density.rgb, fog);
    }
    return lit;
}
