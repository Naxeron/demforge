#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform sampler u_world_sampler;
layout(set = 0, binding = 2) uniform texture2D u_textures[];
layout(set = 0, binding = 4) uniform sampler u_clamp_sampler;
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
} u_scene;

layout(set = 1, binding = 0) uniform texture2D u_char_textures[];

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in flat uint v_tex_id;
layout(location = 4) in flat uint v_flags;
layout(location = 5) in vec4 v_tint_uber;
layout(location = 6) in vec4 v_amb_top_sun;
layout(location = 7) in vec3 v_amb_bot;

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
    float inv_det = 1.0 / det;
    vec3 T = (dp1 * duv2.y - dp2 * duv1.y) * inv_det;
    vec3 B = (dp2 * duv1.x - dp1 * duv2.x) * inv_det;
    if (length(T) < 1e-5 || length(B) < 1e-5) {
        return N;
    }
    T = normalize(T - N * dot(N, T));
    B = normalize(B - N * dot(N, B));
    return normalize(T * (ts_n.x * strength) + B * (ts_n.y * strength) + N * max(ts_n.z, 0.15));
}

vec3 sample_skybox_soft(vec3 dir) {
    vec3 d = normalize(dir);
    if (u_scene.sun_dir_has_sky.w < 0.5) {
        return mix(u_scene.fog_color_density.rgb, u_scene.ambient_fog_end.rgb, clamp(d.z * 0.5 + 0.5, 0.0, 1.0));
    }
    vec3 ad = abs(d);
    uint tex_id;
    float v_scale;
    vec2 uv;
    if (ad.y >= ad.x && ad.y >= ad.z) {
        if (d.y > 0.0) {
            tex_id = u_scene.sky_ids_0.x; v_scale = u_scene.sky_vscale_0.x;
            uv = vec2((d.x / d.y) * 0.5 + 0.5, (-d.z / d.y) * 0.5 + 0.5);
        } else {
            tex_id = u_scene.sky_ids_0.z; v_scale = u_scene.sky_vscale_0.z;
            uv = vec2((d.x / d.y) * 0.5 + 0.5, (d.z / d.y) * 0.5 + 0.5);
        }
    } else if (ad.x >= ad.y && ad.x >= ad.z) {
        if (d.x > 0.0) {
            tex_id = u_scene.sky_ids_0.y; v_scale = u_scene.sky_vscale_0.y;
            uv = vec2((-d.y / d.x) * 0.5 + 0.5, (-d.z / d.x) * 0.5 + 0.5);
        } else {
            tex_id = u_scene.sky_ids_0.w; v_scale = u_scene.sky_vscale_0.w;
            uv = vec2((-d.y / d.x) * 0.5 + 0.5, (d.z / d.x) * 0.5 + 0.5);
        }
    } else {
        if (d.z > 0.0) {
            tex_id = u_scene.sky_ids_1.x; v_scale = u_scene.sky_vscale_1.x;
            uv = vec2((d.x / d.z) * 0.5 + 0.5, (d.y / d.z) * 0.5 + 0.5);
        } else {
            tex_id = u_scene.sky_ids_1.y; v_scale = u_scene.sky_vscale_1.y;
            uv = vec2((-d.x / d.z) * 0.5 + 0.5, (d.y / d.z) * 0.5 + 0.5);
        }
    }
    uv.x = clamp(uv.x, 0.004, 0.996);
    uv.y = clamp(uv.y * v_scale, 0.004, 0.996);
    return texture(sampler2D(u_textures[nonuniformEXT(tex_id)], u_clamp_sampler), uv).rgb;
}

vec3 sdr_to_hdr(vec3 c) {
    float lum = dot(c, vec3(0.299, 0.587, 0.114));
    return c * (1.02 + 0.32 * lum);
}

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
            float ndl = clamp(dot(n, ldir) * 0.65 + 0.35, 0.15, 1.0);
            acc += u_scene.dlight_col[i].rgb * (atten * ndl);
        }
    }
    return acc;
}

void main() {
    uint albedo_id = v_tex_id & 0xFFFFu;
    uint bump_id   = v_tex_id >> 16u;

    vec4 albedo = texture(sampler2D(u_char_textures[nonuniformEXT(albedo_id)], u_world_sampler), v_uv);
    bool is_alphatest    = (v_flags &   1u) != 0u;
    bool is_selfillum    = (v_flags &   2u) != 0u;
    bool is_nocull       = (v_flags &   4u) != 0u;
    bool has_phong       = (v_flags &   8u) != 0u;
    bool basemap_phong   = (v_flags &  16u) != 0u;
    bool has_rimlight    = (v_flags &  32u) != 0u;
    bool has_envmap      = (v_flags &  64u) != 0u;
    bool blend_tint_a    = (v_flags & 128u) != 0u;

    if (is_alphatest && !blend_tint_a && albedo.a < 0.35) {
        discard;
    }

    vec3 geo_n = normalize(v_normal);
    if (is_nocull && !gl_FrontFacing) {
        geo_n = -geo_n;
    }

    // Real VMT $bumpmap tangent-space normal perturbation + Phong specular mask!
    vec3 n = geo_n;
    float phong_mask = basemap_phong ? albedo.a : (has_phong ? 0.55 : 0.18);
    if (bump_id != 0u) {
        vec4 bsample = texture(sampler2D(u_char_textures[nonuniformEXT(bump_id)], u_world_sampler), v_uv);
        vec3 ts_n = vec3(bsample.x * 2.0 - 1.0, -(bsample.y * 2.0 - 1.0), max(bsample.z * 2.0 - 1.0, 0.12));
        n = perturb_normal_from_uv(geo_n, v_world_pos, v_uv, normalize(ts_n), 0.78);
        if (!basemap_phong) {
            phong_mask = clamp(bsample.a, 0.08, 1.0);
        }
    }

    // Paintable TF2 hats (`$blendtintbybasealpha`) tint only where albedo.a > 0!
    vec3 base_rgb = blend_tint_a
        ? mix(albedo.rgb, albedo.rgb * v_tint_uber.rgb, albedo.a)
        : (albedo.rgb * v_tint_uber.rgb);

    vec3 sun_dir = normalize(u_scene.sun_dir_has_sky.xyz);
    vec3 view_dir = normalize(u_scene.cam_pos_pad.xyz - v_world_pos);
    vec3 half_v = normalize(sun_dir + view_dir);

    // 1. Per-entity VRAD Leaf Ambient Hemisphere (indoor rooms vs bright sunlit sky!)
    float sun_vis = v_amb_top_sun.a;
    vec3 vrad_amb = mix(v_amb_bot, v_amb_top_sun.rgb, n.z * 0.5 + 0.5);

    // 2. Valve TF2 Illustrative Rendering: Warped Half-Lambert + warm/cool stylized lightwarp!
    float hl = dot(n, sun_dir) * 0.5 + 0.5;
    float warped = smoothstep(0.18, 0.92, hl * hl * 1.15);
    vec3 cool_shadow = vec3(0.42, 0.46, 0.58);
    vec3 warm_term   = vec3(1.12, 0.96, 0.84);
    vec3 lightwarp   = mix(cool_shadow, warm_term, warped);

    vec3 sun_col = max(u_scene.sun_color_fog_start.rgb, vec3(0.42));
    vec3 dlight = eval_dlights(v_world_pos, n);
    vec3 diffuse_light = vrad_amb * 0.84 + sun_col * (lightwarp * (0.94 * sun_vis)) + dlight;

    // 3. Dedicated TF2 Phong Specular (`$phong` + `$phongfresnelranges` — metal guns, leather, helmets!)
    float ndotv = max(dot(n, view_dir), 0.0);
    float fresnel = pow(1.0 - ndotv, 3.2);
    float phong_exp = basemap_phong ? 18.0 : 22.0;
    float spec_term = pow(max(dot(n, half_v), 0.0), phong_exp);
    float phong_fresnel = mix(0.35, 1.35, fresnel);
    float phong_gain = has_phong ? 0.62 : 0.16;
    vec3 key_spec_col = mix(vrad_amb * 0.9 + vec3(0.12), sun_col * 1.18, sun_vis) + dlight * 0.8;
    vec3 specular = key_spec_col * (spec_term * phong_mask * phong_fresnel * phong_gain);

    // 4. Signature TF2 Dedicated Rim Light + Live Ubercharge Metallic Invulnerability Sheen!
    //    `v_tint_uber.a`: 0 = normal, 0..1 = crit/uber-ready glow, >= 1.5 = RED/BLU LIVE UBERCHARGE!
    float is_invuln = step(1.4, v_tint_uber.a);
    float glow_amt = clamp(v_tint_uber.a, 0.0, 1.0);
    float rim_up = max(n.z * 0.5 + 0.5, 0.22);
    float rim_strength = (has_rimlight ? 0.64 : 0.44) * mix(0.45, 1.0, phong_mask) + glow_amt * 1.25;
    vec3 rim_col = mix(vrad_amb * 1.45 + vec3(0.18), vec3(1.65, 1.30, 0.35), glow_amt);
    vec3 rim = rim_col * (fresnel * rim_up * rim_strength);

    // 5. Optional subtle skybox environment sheen (`$envmap` on scopes, chrome, visors)
    vec3 env_spec = vec3(0.0);
    if (has_envmap || is_invuln > 0.5) {
        vec3 sky_refl = sdr_to_hdr(sample_skybox_soft(reflect(-view_dir, n)));
        float emask = (is_invuln > 0.5) ? 0.85 : phong_mask;
        env_spec = sky_refl * (emask * (0.08 + 0.32 * fresnel) * clamp(sun_vis + 0.3, 0.3, 1.0));
    }

    vec3 lit = base_rgb * diffuse_light + specular + rim + env_spec;

    if (is_invuln > 0.5) {
        // Iconic TF2 glossy metallic Ubercharge invulnerability sheen (pulsing bright team chrome!)
        float pulse = 0.88 + 0.12 * sin(u_scene.cam_pos_pad.w * 11.0 + v_world_pos.z * 0.12);
        vec3 uber_col = (v_tint_uber.a > 2.2) ? vec3(0.32, 0.72, 1.65) : vec3(1.65, 0.36, 0.24);
        float chrome = pow(max(dot(n, half_v), 0.0), 10.0) * 1.15 + fresnel * 1.85;
        lit = mix(lit * 0.45, uber_col * (0.65 + chrome) * pulse, 0.78);
    }

    if (is_selfillum) {
        float glow = clamp(albedo.a, 0.25, 1.0);
        lit = mix(lit, base_rgb * 2.05, glow);
    }

    // Subtle distance fog matching the map (tonemapped cleanly in final HDR composite pass!)
    float dist = length(v_world_pos - u_scene.cam_pos_pad.xyz);
    float fog_start = u_scene.sun_color_fog_start.w;
    float fog_end = max(u_scene.ambient_fog_end.w, fog_start + 500.0);
    float fog = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 1.0) * (u_scene.fog_color_density.w * 0.85);
    vec3 fog_hdr = sdr_to_hdr(u_scene.fog_color_density.rgb);

    out_color = vec4(mix(lit, fog_hdr, fog), 1.0);
}
