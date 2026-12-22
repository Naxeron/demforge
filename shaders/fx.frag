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
    uvec4 sky_ids_1;           // up, dn, fx_softglow, fx_smoke
    vec4 sky_vscale_0;
    vec4 sky_vscale_1;
    vec4 cam_pos_pad;
    mat4 view_proj;
    uvec4 dlight_info;
    vec4 dlight_pos_rad[16];
    vec4 dlight_col[16];
    uvec4 fx_tex_ids;          // fire, medibeam, beam, starflash
    vec4 shadow_col_exposure;  // rgb = shadow_control color, w = map tonemap exposure
    vec4 cubemap_probes[16];
#ifdef STYLE_CUSTOM
    vec4 st_world_albedo;
    vec4 st_world_clay;
    vec4 st_world_lm;
    vec4 st_world_surf;
    vec4 st_world_misc;
    vec4 st_water_params;
    vec4 st_water_extra;
    vec4 st_model_albedo;
    vec4 st_model_light;
    vec4 st_model_spec;
    vec4 st_model_rim_tint;
    vec4 st_model_misc;
    vec4 st_model_fx;
    vec4 st_fx_params;         // x = overbright_scale, y = opacity_scale, z = fx_sat, w = decal_opacity
    vec4 st_sky_params;
    vec4 st_sky_extra;
    uvec4 st_flags;
#endif
} u_scene;

#ifdef STYLE_CUSTOM
vec4 style_fx_color(vec4 c) {
    float l = dot(c.rgb, vec3(0.2126, 0.7152, 0.0722));
    vec3 rgb = max(mix(vec3(l), c.rgb, u_scene.st_fx_params.z), vec3(0.0));
    float op = clamp(u_scene.st_fx_params.y, 0.0, 4.0);
    return vec4(rgb * (u_scene.st_fx_params.x * op), clamp(c.a * op, 0.0, 1.0));
}
#endif

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec2 v_uv1;
layout(location = 2) in vec4 v_color;
layout(location = 3) in vec4 v_params; // x=frame_blend, y=overbright, z=addself, w=is_additive
layout(location = 4) in flat uint v_kind;
layout(location = 5) in float v_time;

layout(location = 0) out vec4 out_color;

// Premultiplied-alpha output (`ONE`, `ONE_MINUS_SRC_ALPHA`) supporting:
// - Mode 6 (high byte == 6): Authentic Source Engine `SpriteCard` / `UnlitGeneric` particle shader
//   with exact dual-frame `.sht` sheet interpolation, `$overbrightfactor`, `$addself` (fiery
//   self-additive core -> dark occluding soot smoke transition!), and `$additive`!
// - Modes 0..5: Legacy TF2 combat FX (softglow, puff, medigun beam, tracer ribbon, contact shadow, muzzle star).
void main() {
    uint high_mode = v_kind >> 24u;
    if (high_mode == 8u) {
        // World-lit projected BSP surface decals (`decals/blood1..4.vtf`, `decals/scorch1.vtf`).
        // Stock TF2 `DecalModulate` VTFs combine DXT5 alpha (`s.a`) with neutral sRGB `(0.5, 0.5, 0.5)`
        // modulation; combine `s.a`, RGB absorption below 0.5, and a soft radial edge mask so corners
        // are guaranteed 100% transparent!
        uint tex_id = v_kind & 0x00FFFFFFu;
        vec2 duv = clamp(v_uv, 0.0, 1.0);
        float edge_fade = 1.0 - smoothstep(0.72, 0.98, length(duv * 2.0 - 1.0));
        if (edge_fade < 0.005) discard;
        vec4 s = texture(sampler2D(u_textures[nonuniformEXT(tex_id)], u_clamp_sampler), duv);
        bool is_blood = v_params.x > 0.5;
        if (is_blood) {
            // Blood absorbs G & B strongly relative to neutral 0.5 grey while keeping crimson R!
            float gb_min = pow(max(min(s.g, s.b), 0.0), 1.0 / 2.2);
            float rgb_mask = clamp((0.46 - gb_min) * 2.55, 0.0, 1.0);
            float a = smoothstep(0.06, 0.52, rgb_mask) * s.a * edge_fade * v_color.a;
#ifdef STYLE_CUSTOM
            a = clamp(a * u_scene.st_fx_params.w, 0.0, 1.0);
#endif
            if (a < 0.01) discard;
            vec3 blood_lin = vec3(0.24, 0.012, 0.006) * v_color.rgb;
#ifdef STYLE_CUSTOM
            float bl = dot(blood_lin, vec3(0.2126, 0.7152, 0.0722));
            blood_lin = max(mix(vec3(bl), blood_lin, u_scene.st_fx_params.z), vec3(0.0));
#endif
            out_color = vec4(blood_lin * a, a);
        } else {
            // Blast scorch (`scorch1.vtf`): soft radial dark soot weighted by DXT5 alpha & darkness
            vec3 sr = pow(max(s.rgb, vec3(0.0)), vec3(1.0 / 2.2));
            float luma = dot(sr, vec3(0.299, 0.587, 0.114));
            float dark_mask = clamp((0.50 - luma) * 2.4, 0.0, 1.0);
            float a = smoothstep(0.04, 0.68, dark_mask) * s.a * edge_fade * v_color.a;
#ifdef STYLE_CUSTOM
            a = clamp(a * u_scene.st_fx_params.w, 0.0, 1.0);
#endif
            if (a < 0.01) discard;
            vec3 soot_lin = vec3(0.018, 0.016, 0.015) * v_color.rgb;
            out_color = vec4(soot_lin * a, a);
        }
        return;
    }
    if (high_mode == 7u) {
        // Exact Source `effects/imcookin.vmt` (`UnlitTwoTexture`, `$additive 1`, 40 FPS
        // `fireLayeredSlowTiled512.vtf` scrolling upward at 0.5/s × `effects/imcookin_2.vtf` border mask!)
        // Sample border mask FIRST and discard black interior pixels (~75% of screen) before fire atlas fetch!
        uint mask_tex_id = uint(v_params.x + 0.5);
        vec3 mask_col = texture(sampler2D(u_textures[nonuniformEXT(mask_tex_id)], u_clamp_sampler), clamp(v_uv, 0.0, 1.0)).rgb;
        if (max(mask_col.r, max(mask_col.g, mask_col.b)) < 0.002) discard;
        uint fire_tex_id = v_kind & 0x00FFFFFFu;
        uint cols = max(uint(v_uv1.x + 0.5), 1u);
        uint n_frames = max(uint(v_uv1.y + 0.5), 1u);
        uint rows = (n_frames + cols - 1u) / cols;
        uint fi = uint(mod(floor(max(v_time, 0.0) * v_params.z), float(n_frames)));
        uint col = fi % cols;
        uint row = fi / cols;
        vec2 tex_sz = vec2(textureSize(sampler2D(u_textures[nonuniformEXT(fire_tex_id)], u_clamp_sampler), 0));
        vec2 cell_px = tex_sz / vec2(float(cols), float(rows));
        vec2 tile_px = max(cell_px - vec2(4.0), vec2(1.0));
        vec2 fire_uv = fract(vec2(v_uv.x, v_uv.y + v_time * v_params.y));
        vec2 atlas_uv = (vec2(float(col), float(row)) * cell_px + vec2(2.0) + fire_uv * tile_px) / tex_sz;
        vec3 fire_col = textureLod(sampler2D(u_textures[nonuniformEXT(fire_tex_id)], u_clamp_sampler), atlas_uv, 0.0).rgb;
        // Cap night-map exposure boost so POV `imcookin` fire stays a subtle border vignette like live TF2.
        float inv_exp = clamp(u_scene.sky_vscale_1.w, 0.5, 1.25);
        vec3 rgb = fire_col * mask_col * v_color.rgb * inv_exp * 0.72;
        if (max(rgb.r, max(rgb.g, rgb.b)) < 0.002) discard;
        out_color = vec4(rgb, 0.0);
        return;
    }
    if (high_mode == 6u) {
        uint tex_id = v_kind & 0x00FFFFFFu;
        vec4 t0 = texture(sampler2D(u_textures[nonuniformEXT(tex_id)], u_clamp_sampler), v_uv);
        vec4 t = (v_params.x > 0.001)
            ? mix(t0, texture(sampler2D(u_textures[nonuniformEXT(tex_id)], u_clamp_sampler), v_uv1), v_params.x)
            : t0;
        float overbright = v_params.y;
        float addself = v_params.z;
        float is_additive = v_params.w;
        float a = clamp(t.a * v_color.a, 0.0, 1.0);
        // Compensate for map tonemap exposure without hyper-boosting overbright flames on night maps!
        float inv_exp = clamp(u_scene.sky_vscale_1.w, 0.5, 1.35);

        if (is_additive > 0.5) {
            // Exact Source SpriteCard `$additive 1`: HW (SRC_ALPHA, ONE) => FB += (t.rgb * overbright * v_color.rgb) * a
            if (a < 0.004) discard;
            vec3 rgb = t.rgb * overbright * v_color.rgb * a * inv_exp;
#ifdef STYLE_CUSTOM
            out_color = style_fx_color(vec4(rgb, 0.0));
#else
            out_color = vec4(rgb, 0.0);
#endif
        } else if (addself > 0.001) {
            // Exact Source `spritecard_ps2x.fxc` lines 144, 182-186 (`$addself` + `$overbrightfactor`):
            // HW (ONE, ONE_MINUS_SRC_ALPHA) => FB = C_out + FB * (1 - A_out)
            if (a < 0.002) discard;
            vec3 base = t.rgb * overbright * a;
            vec3 rgb = base * (1.0 + overbright * addself * v_color.a) * v_color.rgb * inv_exp;
#ifdef STYLE_CUSTOM
            out_color = style_fx_color(vec4(rgb, a));
#else
            out_color = vec4(rgb, a);
#endif
        } else {
            // Standard translucent SpriteCard: HW (SRC_ALPHA, ONE_MINUS_SRC_ALPHA)
            if (a < 0.004) discard;
            vec3 rgb = t.rgb * overbright * v_color.rgb * a * inv_exp;
#ifdef STYLE_CUSTOM
            out_color = style_fx_color(vec4(rgb, a));
#else
            out_color = vec4(rgb, a);
#endif
        }
        return;
    }

    vec2 p = v_uv;
    vec2 uv01 = p * 0.5 + 0.5;

    if (v_kind == 0u) {
        // Soft radial energy glow / rocket exhaust / crit spark / sticky LED (`materials/effects/softglow.vtf`)
        uint tex_id = u_scene.sky_ids_1.z;
        if (tex_id != 0u) {
            vec4 s = texture(sampler2D(u_textures[tex_id], u_clamp_sampler), clamp(uv01, 0.0, 1.0));
            float mask = max(s.r, max(s.g, s.b)) * s.a;
            if (mask < 0.005) discard;
            out_color = vec4(v_color.rgb * s.rgb * s.a * 1.25, v_color.a * mask);
        } else {
            float r2 = dot(p, p);
            if (r2 >= 1.0) discard;
            float falloff = pow(1.0 - r2, 2.2);
            float core = exp(-r2 * 7.5) * 0.65;
            out_color = vec4(v_color.rgb * (falloff + core), v_color.a * falloff);
        }
    } else if (v_kind == 1u) {
        // Billowing smoke or fiery explosion cloud (`largesmoke.vtf` or `fire_cloud2.vtf`!)
        bool is_fire = (v_color.r > v_color.b * 1.45 && v_color.r > 0.95);
        uint tex_id = is_fire ? u_scene.fx_tex_ids.x : u_scene.sky_ids_1.w;
        if (tex_id != 0u) {
            vec4 s = texture(sampler2D(u_textures[nonuniformEXT(tex_id)], u_clamp_sampler), clamp(uv01, 0.0, 1.0));
            float a = clamp(s.a * v_color.a, 0.0, 1.0);
            if (a < 0.01) discard;
            float shade = mix(0.78, 1.15, clamp(-p.y * 0.5 + 0.5, 0.0, 1.0));
            vec3 rgb = s.rgb * v_color.rgb * shade;
            out_color = is_fire ? vec4(rgb * a * 1.4, a * 0.65) : vec4(rgb * a, a);
        } else {
            float r = length(p);
            if (r >= 1.0) discard;
            float edge = 1.0 - smoothstep(0.68, 0.98, r);
            float a = clamp(edge * v_color.a, 0.0, 1.0);
            out_color = vec4(v_color.rgb * a, a);
        }
    } else if (v_kind == 2u) {
        // Authentic TF2 Medigun healing beam (`materials/effects/medicbeam_curl.vtf`!)
        float dist_edge = abs(p.y);
        if (dist_edge >= 1.0) discard;
        float end_fade = smoothstep(0.0, 0.06, p.x) * smoothstep(1.0, 0.92, p.x);
        uint tex_id = u_scene.fx_tex_ids.y;
        if (tex_id != 0u) {
            vec2 buv = vec2(p.x * 3.5 - v_time * 3.2, p.y * 0.5 + 0.5);
            vec4 s = texture(sampler2D(u_textures[tex_id], u_world_sampler), buv);
            float core = exp(-dist_edge * dist_edge * 8.5);
            float lum = max(s.r, max(s.g, s.b));
            vec3 rgb = (v_color.rgb * (lum * 1.35 + core * 0.95) + vec3(0.4, 0.4, 0.45) * core) * end_fade;
            out_color = vec4(rgb, 0.0);
        } else {
            float core = exp(-dist_edge * dist_edge * 9.5);
            float halo = pow(1.0 - dist_edge, 2.2);
            vec3 rgb = v_color.rgb * (halo * 0.85 + core * 1.45) * end_fade;
            out_color = vec4(rgb, 0.0);
        }
    } else if (v_kind == 3u) {
        // Bullet tracer / rocket smoke ribbon (`materials/effects/beam_generic_2.vtf`!)
        float dist_edge = abs(p.y);
        if (dist_edge >= 1.0) discard;
        float end_fade = smoothstep(0.0, 0.08, p.x) * smoothstep(1.0, 0.15, p.x);
        uint tex_id = u_scene.fx_tex_ids.z;
        float profile = pow(1.0 - dist_edge, 1.8);
        if (tex_id != 0u) {
            vec2 ruv = vec2(p.x * 2.5 - v_time * 1.5, clamp(p.y * 0.5 + 0.5, 0.01, 0.99));
            vec4 s = texture(sampler2D(u_textures[tex_id], u_world_sampler), ruv);
            profile *= clamp(s.a * 1.35, 0.15, 1.0);
        }
        float a = clamp(profile * end_fade * v_color.a, 0.0, 1.0);
        if (v_color.a <= 0.001) {
            float core = exp(-dist_edge * dist_edge * 8.0);
            vec3 rgb = v_color.rgb * (profile * 0.72 + core * 1.55) * end_fade;
            out_color = vec4(rgb, 0.0);
        } else {
            out_color = vec4(v_color.rgb * a, a);
        }
    } else if (v_kind == 4u) {
        // Ground contact shadow tinted with the map's authentic `shadow_control` color!
        float r2 = dot(p, p);
        if (r2 >= 1.0) discard;
        float a = pow(1.0 - r2, 1.9) * v_color.a;
        vec3 sc = u_scene.shadow_col_exposure.rgb * 0.25;
        out_color = vec4(sc * a, a);
    } else if (v_kind == 6u) {
        // Authentic Source Engine `point_spotlight` volumetric light cone (pure additive premul: alpha=0)!
        float dist_edge = abs(p.y);
        if (dist_edge >= 1.0) discard;
        float across = 1.0 - dist_edge;
        across = across * across * across;
        float along = smoothstep(0.0, 0.15, p.x) * pow(clamp(1.0 - p.x, 0.0, 1.0), 1.45);
        vec3 rgb = v_color.rgb * (across * along * v_color.a);
        if (max(rgb.r, max(rgb.g, rgb.b)) < 0.001) discard;
        out_color = vec4(rgb, 0.0);
    } else {
        // Authentic TF2 muzzle flash star (`materials/effects/starflash01.vtf`!)
        uint tex_id = u_scene.fx_tex_ids.w;
        float intensity = clamp(max(v_color.r, max(v_color.g, v_color.b)), 0.0, 1.0);
        if (tex_id != 0u) {
            vec4 s = texture(sampler2D(u_textures[tex_id], u_clamp_sampler), clamp(uv01, 0.0, 1.0));
            float m = max(s.r, max(s.g, s.b)) * s.a;
            if (m < 0.005) discard;
            vec3 rgb = v_color.rgb * s.rgb * 2.2 + vec3(0.9, 0.8, 0.55) * (m * m) * intensity;
            out_color = vec4(rgb, 0.0);
        } else {
            float r = length(p);
            if (r >= 1.0) discard;
            float core = exp(-r * r * 9.5);
            out_color = vec4(v_color.rgb * (1.0 - r) * 1.5 + vec3(1.1, 1.0, 0.7) * core * intensity, 0.0);
        }
    }
#ifdef STYLE_CUSTOM
    if (v_kind != 4u) {
        out_color = style_fx_color(out_color);
    }
#endif
}
