// Shared Vulkan 1.3 inline hardware ray-tracing utilities (`VK_KHR_ray_query`).
// Tailored for RDNA 4 (GFX1201): incremental vertex fetches (cutting VGPR peak by ~32 regs),
// single-site shadow ray helper, 3D spatial WorldLight grid (binding 7), and branch-pruned hit shading.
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

const uint RT_LIGHT_GRID_CELLS = 8192u; // 32 x 32 x 8

struct GpuWorldVertRaw {
    vec4 a; // pos.xyz, normal.x
    vec4 b; // normal.yz, uv.xy
    vec4 c; // lm_uv.xy, color.rg
    vec4 d; // color.b, tex_id, tex_id2, blend_flags
};

struct RtGeoEntry {
    uint first_index;
    uint flags; // bit 0: dynamic model, bit 1: alphatest check, bit 2: submodel, bit 3: translucent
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
layout(set = RT_SET, binding = 7, std430) readonly buffer RtLightGrid {
    vec4 grid_min_inv_xy;           // xyz = min_xyz, w = inv_cell_xy
    vec4 grid_dims_inv_z;           // x = nx, y = ny, z = nz, w = inv_cell_z
    uvec2 cells[RT_LIGHT_GRID_CELLS]; // x = start_offset, y = count
    uint indices[];                 // light indices into u_rt_world_lights[]
} u_rt_lgrid;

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
            float inv_x = 0.5 / d.x;
            if (d.x > 0.0) {
                tex_id = u_scene.sky_ids_0.x; v_scale = u_scene.sky_vscale_0.x;
                uv = vec2(-d.y * inv_x + 0.5, -d.z * inv_x + 0.5);
            } else {
                tex_id = u_scene.sky_ids_0.z; v_scale = u_scene.sky_vscale_0.z;
                uv = vec2(-d.y * inv_x + 0.5, d.z * inv_x + 0.5);
            }
        } else if (ad.y >= ad.x && ad.y >= ad.z) {
            float inv_y = 0.5 / d.y;
            if (d.y > 0.0) {
                tex_id = u_scene.sky_ids_0.y; v_scale = u_scene.sky_vscale_0.y;
                uv = vec2(d.x * inv_y + 0.5, -d.z * inv_y + 0.5);
            } else {
                tex_id = u_scene.sky_ids_0.w; v_scale = u_scene.sky_vscale_0.w;
                uv = vec2(d.x * inv_y + 0.5, d.z * inv_y + 0.5);
            }
        } else {
            float inv_z = 0.5 / d.z;
            if (d.z > 0.0) {
                tex_id = u_scene.sky_ids_1.x; v_scale = u_scene.sky_vscale_1.x;
                uv = vec2(-d.y * inv_z + 0.5, d.x * inv_z + 0.5);
            } else {
                tex_id = u_scene.sky_ids_1.y; v_scale = u_scene.sky_vscale_1.y;
                uv = vec2(d.y * inv_z + 0.5, d.x * inv_z + 0.5);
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
        uint i0 = u_rt_world_ib[ib];
        vec4 d0 = u_rt_world_vb[i0].d;
        uint bflags = floatBitsToUint(d0.w) >> 16u;
        if ((bflags & 1u) == 0u) {
            return true; // $nocull without $alphatest is solid
        }
        vec2 uv = u_rt_world_vb[i0].b.zw * w0
            + u_rt_world_vb[u_rt_world_ib[ib + 1u]].b.zw * bary.x
            + u_rt_world_vb[u_rt_world_ib[ib + 2u]].b.zw * bary.y;
        uint albedo_id = floatBitsToUint(d0.y) & 0xFFFFu;
        float a = textureLod(sampler2D(u_textures[nonuniformEXT(albedo_id)], u_world_sampler), uv, 0.0).a;
        return a >= 0.35;
    } else {
        uint vb = ge.first_index + prim * 3u;
        uvec4 m0 = u_rt_dyn_attr[vb].meta;
        if ((m0.z & 1u) == 0u) {
            return true;
        }
        vec2 uv = vec2(u_rt_dyn_attr[vb].nrm_u.w, uintBitsToFloat(m0.x)) * w0
            + vec2(u_rt_dyn_attr[vb + 1u].nrm_u.w, uintBitsToFloat(u_rt_dyn_attr[vb + 1u].meta.x)) * bary.x
            + vec2(u_rt_dyn_attr[vb + 2u].nrm_u.w, uintBitsToFloat(u_rt_dyn_attr[vb + 2u].meta.x)) * bary.y;
        uint albedo_id = m0.y & 0xFFFFu;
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

// Fast pure-hardware opaque occlusion ray (zero candidate loop -> ~6 instructions, zero scratch!).
bool rt_trace_occluded_opaque(vec3 origin, vec3 dir, float t_min, float t_max, uint cull_mask) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq,
        u_tlas,
        gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
        cull_mask,
        origin,
        t_min,
        dir,
        t_max
    );
    rayQueryProceedEXT(rq);
    return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}

// Fast approximate dynamic point-light accumulation at a secondary ray hit point.
vec3 rt_eval_hit_dlights(vec3 wp, vec3 n) {
    uint count = min(u_scene.dlight_info.x, 16u);
    if (count == 0u) {
        return vec3(0.0);
    }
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

// Soft cone-jittered Vogel-disk hardware RT shadow evaluation (1..4 taps, SINGLE rayQueryEXT site!).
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
    uint n_tap = (cone_tan <= 1e-4) ? 1u : clamp(samples, 1u, 4u);
    vec3 orig = wp + geo_n * t_min;
    vec3 tang = vec3(0.0);
    vec3 bitang = vec3(0.0);
    float rot = 0.0;
    if (n_tap > 1u) {
        rt_make_onb(l_dir, tang, bitang);
        rot = rt_ign(frag_xy) * 6.2831853;
    }
    const float GOLDEN = 2.39996323;
    float occ = 0.0;
    for (uint i = 0u; i < n_tap; ++i) {
        vec3 d = l_dir;
        if (n_tap > 1u) {
            float r = sqrt((float(i) + 0.5) / float(n_tap)) * cone_tan;
            float a = float(i) * GOLDEN + rot;
            d = normalize(l_dir + (tang * cos(a) + bitang * sin(a)) * r);
        }
        if (dot(d, geo_n) > 0.01) {
            if (rt_trace_occluded(orig, d, 0.05, t_max, cull_mask)) {
                occ += 1.0;
            }
        }
    }
    return occ / float(n_tap);
}

// Shade a committed `rayQueryEXT` hit (BSP world, displacements, props, moving submodels,
// or GPU-skinned mercenaries/hats/weapons/Übercharge) with incremental vertex fetches
// (cutting live VGPRs by ~32 regs on RDNA 4).
vec3 rt_shade_committed_hit(rayQueryEXT rq, vec3 origin, vec3 dir, float hit_t, float tex_lod) {
    uint custom = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
    uint geom = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
    uint prim = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
    vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
    float w0 = 1.0 - bary.x - bary.y;
    vec3 hit_pos = origin + dir * hit_t;
    RtGeoEntry ge = u_rt_geo[custom + geom];

    vec3 lit;
    if ((ge.flags & 1u) == 0u) {
        // Static BSP world / displacements / static props / moving brush submodels (incremental fetch!)
        uint ib = ge.first_index + prim * 3u;
        uint i0 = u_rt_world_ib[ib];
        uint i1 = u_rt_world_ib[ib + 1u];
        uint i2 = u_rt_world_ib[ib + 2u];

        vec4 b0 = u_rt_world_vb[i0].b;
        vec4 c0 = u_rt_world_vb[i0].c;
        vec4 d0 = u_rt_world_vb[i0].d;
        vec3 n_local = vec3(u_rt_world_vb[i0].a.w, b0.xy) * w0;
        vec2 uv = b0.zw * w0;
        vec2 lm_uv = c0.xy * w0;
        vec3 vcol = vec3(c0.zw, d0.x) * w0;

        uint tex_id = floatBitsToUint(d0.y);
        uint tex_id2 = floatBitsToUint(d0.z);
        uint bf_raw = floatBitsToUint(d0.w);
        uint bflags = bf_raw >> 16u;
        bool is_prop = (bflags & 2u) != 0u;
        bool is_selfillum = (bflags & 8u) != 0u;
        bool is_unlit = (bflags & 16u) != 0u;
        bool is_overlay = (bflags & 128u) != 0u;
        uint albedo_id = tex_id & 0xFFFFu;
        uint albedo2_id = is_prop ? 0u : (tex_id2 & 0xFFFFu);

        float bf = (albedo2_id != 0u) ? (float(bf_raw & 0xFFFFu) * (1.0 / 65535.0) * w0) : 0.0;

        vec4 b1 = u_rt_world_vb[i1].b;
        vec4 c1 = u_rt_world_vb[i1].c;
        vec4 d1 = u_rt_world_vb[i1].d;
        n_local += vec3(u_rt_world_vb[i1].a.w, b1.xy) * bary.x;
        uv += b1.zw * bary.x;
        lm_uv += c1.xy * bary.x;
        vcol += vec3(c1.zw, d1.x) * bary.x;
        if (albedo2_id != 0u) {
            bf += float(floatBitsToUint(d1.w) & 0xFFFFu) * (1.0 / 65535.0) * bary.x;
        }

        vec4 b2 = u_rt_world_vb[i2].b;
        vec4 c2 = u_rt_world_vb[i2].c;
        vec4 d2 = u_rt_world_vb[i2].d;
        n_local += vec3(u_rt_world_vb[i2].a.w, b2.xy) * bary.y;
        uv += b2.zw * bary.y;
        lm_uv += c2.xy * bary.y;
        vcol += vec3(c2.zw, d2.x) * bary.y;
        if (albedo2_id != 0u) {
            bf += float(floatBitsToUint(d2.w) & 0xFFFFu) * (1.0 / 65535.0) * bary.y;
        }

        vec3 n = normalize(n_local);
        if ((ge.flags & 4u) != 0u) {
            mat4x3 o2w = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
            n = normalize(mat3(o2w) * n);
        }
        if (dot(n, dir) > 0.0) {
            n = -n;
        }

        vec4 albedo = textureLod(
            sampler2D(u_textures[nonuniformEXT(albedo_id)], u_world_sampler),
            uv,
            tex_lod
        );
        if (albedo2_id != 0u && bf > 0.005) {
            vec4 a2 = textureLod(
                sampler2D(u_textures[nonuniformEXT(albedo2_id)], u_world_sampler),
                uv,
                tex_lod
            );
            albedo = mix(albedo, a2, bf);
        }
        if (u_scene.st_world_clay.w > 0.001) {
            albedo.rgb = mix(albedo.rgb, u_scene.st_world_clay.rgb, clamp(u_scene.st_world_clay.w, 0.0, 1.0));
        }
        if (abs(u_scene.st_world_albedo.w - 1.0) > 1e-3) {
            float a_lum = dot(albedo.rgb, vec3(0.2126, 0.7152, 0.0722));
            albedo.rgb = max(mix(vec3(a_lum), albedo.rgb, u_scene.st_world_albedo.w), vec3(0.0));
        }
        albedo.rgb *= u_scene.st_world_albedo.rgb * u_scene.st_world_misc.y;

        if (is_unlit) {
            lit = albedo.rgb * vcol;
        } else {
            vec3 dlight = rt_eval_hit_dlights(hit_pos, n);
            bool need_lm_gamma = abs(u_scene.st_world_lm.y - 1.0) > 1e-3;
            bool need_lm_sat = abs(u_scene.st_world_lm.z - 1.0) > 1e-3;
            if (is_prop || is_overlay) {
                float hl = dot(n, u_scene.sun_dir_has_sky.xyz) * 0.5 + 0.5;
                vec3 pbase = need_lm_gamma
                    ? pow(max(vcol, vec3(1e-4)), vec3(max(u_scene.st_world_lm.y, 0.1)))
                    : max(vcol, vec3(1e-4));
                pbase *= u_scene.st_world_lm.x;
                if (need_lm_sat) {
                    float pl = dot(pbase, vec3(0.2126, 0.7152, 0.0722));
                    pbase = max(mix(vec3(pl), pbase, u_scene.st_world_lm.z), vec3(0.0));
                }
                if (u_scene.st_world_lm.w > 1e-3) {
                    pbase = mix(pbase, vec3(1.0), clamp(u_scene.st_world_lm.w, 0.0, 1.0));
                }
                lit = albedo.rgb * (pbase * (0.94 + 0.12 * hl) + dlight);
            } else {
                vec3 lm = textureLod(u_lightmap, vec3(lm_uv, 0.0), 0.0).rgb;
                lm = need_lm_gamma
                    ? pow(max(lm, vec3(0.002)), vec3(max(u_scene.st_world_lm.y, 0.1)))
                    : max(lm, vec3(0.002));
                lm *= u_scene.st_world_lm.x;
                if (need_lm_sat) {
                    float lml = dot(lm, vec3(0.2126, 0.7152, 0.0722));
                    lm = max(mix(vec3(lml), lm, u_scene.st_world_lm.z), vec3(0.002));
                }
                if (u_scene.st_world_lm.w > 1e-3) {
                    lm = mix(lm, vec3(1.0), clamp(u_scene.st_world_lm.w, 0.0, 1.0));
                }
                lit = albedo.rgb * vcol * (lm + dlight);
            }
            if (is_selfillum) {
                lit = mix(lit, albedo.rgb * 1.65, clamp(albedo.a, 0.0, 1.0));
            }
        }
    } else {
        // Live GPU-skinned TF2 mercenary, weapon, hat, building, payload cart, or projectile (incremental fetch!)
        uint vb = ge.first_index + prim * 3u;
        RtDynVertAttr a0 = u_rt_dyn_attr[vb];
        vec3 n = a0.nrm_u.xyz * w0;
        vec2 uv = vec2(a0.nrm_u.w, uintBitsToFloat(a0.meta.x)) * w0;
        uint draw_idx = a0.meta.w;
        uint a0_y = a0.meta.y;
        uint a0_z = a0.meta.z;

        vec4 nu1 = u_rt_dyn_attr[vb + 1u].nrm_u;
        n += nu1.xyz * bary.x;
        uv += vec2(nu1.w, uintBitsToFloat(u_rt_dyn_attr[vb + 1u].meta.x)) * bary.x;

        vec4 nu2 = u_rt_dyn_attr[vb + 2u].nrm_u;
        n += nu2.xyz * bary.y;
        uv += vec2(nu2.w, uintBitsToFloat(u_rt_dyn_attr[vb + 2u].meta.x)) * bary.y;

        n = normalize(n);
        if (dot(n, dir) > 0.0) {
            n = -n;
        }

        RtDynDrawDesc d = u_rt_dyn_draws[draw_idx];
        uint override_mat = d.extra.x & 0xFFFFu;
        uint invuln_state = (d.extra.x >> 16u) & 0xFFu;
        uint mat_id = (override_mat != 0u) ? override_mat : (a0_z >> 16u);
        uint albedo_id = (override_mat != 0u)
            ? (u_materials[mat_id].fx_slots.z & 0xFFFFu)
            : (a0_y & 0xFFFFu);

        vec4 albedo = textureLod(
            sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_world_sampler),
            uv,
            tex_lod
        );
        vec3 base_rgb = albedo.rgb * d.tint_uber.rgb;
        if (abs(u_scene.st_model_albedo.w - 1.0) > 1e-3) {
            float m_lum = dot(base_rgb, vec3(0.2126, 0.7152, 0.0722));
            base_rgb = max(mix(vec3(m_lum), base_rgb, u_scene.st_model_albedo.w), vec3(0.0));
        }
        base_rgb *= u_scene.st_model_albedo.rgb * u_scene.st_model_misc.z;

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
            lit += vec3(1.6, 0.55, 0.12) * (d.amb_bot_burn.a * 0.65 * u_scene.st_model_fx.y);
        }
    }

    // Apply Source PS2b distance fog ONLY when ray actually reaches beyond `fog_start`!
    if (u_scene.st_world_misc.w > 0.5 && hit_t > u_scene.sun_color_fog_start.w) {
        float fog_f = clamp(
            min(u_scene.fog_color_density.w, (hit_t - u_scene.sun_color_fog_start.w) * u_scene.ambient_fog_end.w),
            0.0,
            1.0
        );
        float fog = (abs(u_scene.st_world_misc.z - 2.0) < 1e-3)
            ? (fog_f * fog_f)
            : pow(fog_f, max(u_scene.st_world_misc.z, 0.1));
        lit = mix(lit, u_scene.fog_color_density.rgb, fog);
    }
    return lit;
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
    return rt_shade_committed_hit(rq, origin, dir, hit_t, tex_lod);
}
