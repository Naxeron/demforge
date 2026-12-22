#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 2) uniform texture2D u_textures[];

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
    vec4 dlight_pos_rad[16];
    vec4 dlight_col[16];
    uvec4 fx_tex_ids;          // fire, medibeam, beam, starflash
    vec4 shadow_col_exposure;  // rgb = shadow_control color, w = map tonemap exposure
    vec4 cubemap_probes[16];   // xyz = probe world pos, w = uintBitsToFloat(slot)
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
    vec4 st_fx_params;
    vec4 st_sky_params;        // xyz = sky_tint, w = sky_exposure
    vec4 st_sky_extra;         // xyz = sky_solid_color, w = sky_saturation
    uvec4 st_flags;            // x = bit0: sky_solid, bit1: shadow_9tap
#endif
} u_scene;

layout(set = 0, binding = 4) uniform sampler u_clamp_sampler;

layout(location = 0) in vec3 v_dir;
layout(location = 0) out vec4 out_color;

void main() {
#ifdef STYLE_CUSTOM
    if ((u_scene.st_flags.x & 1u) != 0u) {
        out_color = vec4(u_scene.st_sky_extra.rgb, 1.0);
        return;
    }
#endif
    if (u_scene.sun_dir_has_sky.w < 0.5) {
        vec3 d = normalize(v_dir);
        vec3 horizon = u_scene.fog_color_density.rgb;
        vec3 zenith = max(u_scene.ambient_fog_end.rgb * 0.55, horizon * 0.35);
        float t = clamp(d.z * 0.85 + 0.15, 0.0, 1.0);
        vec3 col = mix(horizon, zenith, pow(t, 0.7));
        vec3 sun_dir = u_scene.sun_dir_has_sky.xyz;
        float sun_glow = pow(max(dot(d, sun_dir), 0.0), 28.0);
        col += u_scene.sun_color_fog_start.rgb * sun_glow * 0.65;
        vec3 sky_out = col / max(u_scene.shadow_col_exposure.w, 0.55);
#ifdef STYLE_CUSTOM
        float l = dot(sky_out, vec3(0.2126, 0.7152, 0.0722));
        sky_out = max(mix(vec3(l), sky_out, u_scene.st_sky_extra.w), vec3(0.0));
        sky_out *= u_scene.st_sky_params.rgb * u_scene.st_sky_params.w;
#endif
        out_color = vec4(sky_out, 1.0);
        return;
    }

    vec3 d = v_dir;
    vec3 ad = abs(d);
    uint tex_id;
    float v_scale;
    vec2 uv;

    // Exact Valve Source Engine skybox orientation (`engine/gl_warp.cpp` `st_to_vec` + `skytexorder`):
    // +X = rt (0), -X = lf (2), +Y = bk (1), -Y = ft (3), +Z = up (4), -Z = dn (5)
    if (ad.x >= ad.y && ad.x >= ad.z) {
        if (d.x > 0.0) {
            // rt (+X)
            tex_id = u_scene.sky_ids_0.x;
            v_scale = u_scene.sky_vscale_0.x;
            uv = vec2((-d.y / d.x) * 0.5 + 0.5, (-d.z / d.x) * 0.5 + 0.5);
        } else {
            // lf (-X)
            tex_id = u_scene.sky_ids_0.z;
            v_scale = u_scene.sky_vscale_0.z;
            uv = vec2((-d.y / d.x) * 0.5 + 0.5, (d.z / d.x) * 0.5 + 0.5);
        }
    } else if (ad.y >= ad.x && ad.y >= ad.z) {
        if (d.y > 0.0) {
            // bk (+Y)
            tex_id = u_scene.sky_ids_0.y;
            v_scale = u_scene.sky_vscale_0.y;
            uv = vec2((d.x / d.y) * 0.5 + 0.5, (-d.z / d.y) * 0.5 + 0.5);
        } else {
            // ft (-Y)
            tex_id = u_scene.sky_ids_0.w;
            v_scale = u_scene.sky_vscale_0.w;
            uv = vec2((d.x / d.y) * 0.5 + 0.5, (d.z / d.y) * 0.5 + 0.5);
        }
    } else {
        if (d.z > 0.0) {
            // up (+Z)
            tex_id = u_scene.sky_ids_1.x;
            v_scale = u_scene.sky_vscale_1.x;
            uv = vec2((-d.y / d.z) * 0.5 + 0.5, (d.x / d.z) * 0.5 + 0.5);
        } else {
            // dn (-Z)
            tex_id = u_scene.sky_ids_1.y;
            v_scale = u_scene.sky_vscale_1.y;
            uv = vec2((d.y / d.z) * 0.5 + 0.5, (d.x / d.z) * 0.5 + 0.5);
        }
    }

    uv.x = clamp(uv.x, 0.001, 0.999);
    uv.y = clamp(uv.y * v_scale, 0.001, 0.999);

    // Use explicit LOD 0 to prevent GPU quad derivative jumps across cube face boundaries!
    // Exact Valve `sky_ps2x.fxc:25`: skybox uses `TONEMAP_SCALE_LINEAR` (scaled by map exposure in
    // `composite.frag`, with no `inv_exp` undo!) so sky brightness matches live TF2 `mat_hdr_level 2`.
    vec3 sky = textureLod(sampler2D(u_textures[nonuniformEXT(tex_id)], u_clamp_sampler), uv, 0.0).rgb;
#ifdef STYLE_CUSTOM
    float sky_l = dot(sky, vec3(0.2126, 0.7152, 0.0722));
    sky = max(mix(vec3(sky_l), sky, u_scene.st_sky_extra.w), vec3(0.0));
    sky *= u_scene.st_sky_params.rgb * u_scene.st_sky_params.w;
#endif
    out_color = vec4(sky, 1.0);
}
