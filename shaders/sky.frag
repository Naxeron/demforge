#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 2) uniform texture2D u_textures[];

layout(set = 0, binding = 3) uniform SceneUniforms {
    vec4 sun_dir_has_sky;      // xyz = sun_dir, w = has_skybox
    vec4 sun_color_fog_start;  // rgb = sun_color, w = fog_start
    vec4 ambient_fog_end;      // rgb = ambient_color, w = fog_end
    vec4 fog_color_density;    // rgb = fog_color, w = fog_max_density
    uvec4 sky_ids_0;           // rt, bk, lf, ft
    uvec4 sky_ids_1;           // up, dn, 0, 0
    vec4 sky_vscale_0;         // rt, bk, lf, ft
    vec4 sky_vscale_1;         // up, dn, 0, 0
    vec4 cam_pos_pad;
    mat4 view_proj;
    uvec4 dlight_info;
    vec4 dlight_pos_rad[16];
    vec4 dlight_col[16];
} u_scene;

layout(set = 0, binding = 4) uniform sampler u_clamp_sampler;

layout(location = 0) in vec3 v_dir;
layout(location = 0) out vec4 out_color;

void main() {
    vec3 d = normalize(v_dir);

    if (u_scene.sun_dir_has_sky.w < 0.5) {
        // Map-aware procedural sky fallback when a custom skybox VMT is missing (e.g. night maps!)
        vec3 horizon = u_scene.fog_color_density.rgb;
        vec3 zenith = max(u_scene.ambient_fog_end.rgb * 0.55, horizon * 0.35);
        float t = clamp(d.z * 0.85 + 0.15, 0.0, 1.0);
        vec3 col = mix(horizon, zenith, pow(t, 0.7));
        vec3 sun_dir = normalize(u_scene.sun_dir_has_sky.xyz);
        float sun_glow = pow(max(dot(d, sun_dir), 0.0), 28.0);
        col += u_scene.sun_color_fog_start.rgb * sun_glow * 0.65;
        float lum = dot(col, vec3(0.299, 0.587, 0.114));
        out_color = vec4(col * (1.02 + 0.32 * lum), 1.0);
        return;
    }

    vec3 ad = abs(d);
    uint tex_id;
    float v_scale;
    vec2 uv;

    // Source Engine skybox orientation: +Y=rt, +X=bk, -Y=lf, -X=ft, +Z=up, -Z=dn
    if (ad.y >= ad.x && ad.y >= ad.z) {
        if (d.y > 0.0) {
            // rt (+Y)
            tex_id = u_scene.sky_ids_0.x;
            v_scale = u_scene.sky_vscale_0.x;
            uv = vec2((d.x / d.y) * 0.5 + 0.5, (-d.z / d.y) * 0.5 + 0.5);
        } else {
            // lf (-Y)
            tex_id = u_scene.sky_ids_0.z;
            v_scale = u_scene.sky_vscale_0.z;
            uv = vec2((d.x / d.y) * 0.5 + 0.5, (d.z / d.y) * 0.5 + 0.5);
        }
    } else if (ad.x >= ad.y && ad.x >= ad.z) {
        if (d.x > 0.0) {
            // bk (+X)
            tex_id = u_scene.sky_ids_0.y;
            v_scale = u_scene.sky_vscale_0.y;
            uv = vec2((-d.y / d.x) * 0.5 + 0.5, (-d.z / d.x) * 0.5 + 0.5);
        } else {
            // ft (-X)
            tex_id = u_scene.sky_ids_0.w;
            v_scale = u_scene.sky_vscale_0.w;
            uv = vec2((-d.y / d.x) * 0.5 + 0.5, (d.z / d.x) * 0.5 + 0.5);
        }
    } else {
        if (d.z > 0.0) {
            // up (+Z)
            tex_id = u_scene.sky_ids_1.x;
            v_scale = u_scene.sky_vscale_1.x;
            uv = vec2((d.x / d.z) * 0.5 + 0.5, (d.y / d.z) * 0.5 + 0.5);
        } else {
            // dn (-Z)
            tex_id = u_scene.sky_ids_1.y;
            v_scale = u_scene.sky_vscale_1.y;
            uv = vec2((-d.x / d.z) * 0.5 + 0.5, (d.y / d.z) * 0.5 + 0.5);
        }
    }

    uv.x = clamp(uv.x, 0.002, 0.998);
    uv.y = clamp(uv.y * v_scale, 0.002, 0.998);

    vec3 sky = texture(sampler2D(u_textures[nonuniformEXT(tex_id)], u_clamp_sampler), uv).rgb;
    float lum = dot(sky, vec3(0.299, 0.587, 0.114));
    out_color = vec4(sky * (1.02 + 0.32 * lum), 1.0);
}
