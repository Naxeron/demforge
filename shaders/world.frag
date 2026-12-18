#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform sampler u_world_sampler;
layout(set = 0, binding = 1) uniform sampler2D u_lightmap;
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
    vec4 cam_pos_pad;          // xyz = cam_pos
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

void main() {
    vec4 albedo = texture(sampler2D(u_textures[nonuniformEXT(v_tex_id)], u_world_sampler), v_uv);

    // 2-texture displacement blending (`WorldVertexTransition`: grass/dirt/rock/snow paths)
    if (v_tex_id2 != 0u && v_blend > 0.001) {
        vec4 albedo2 = texture(sampler2D(u_textures[nonuniformEXT(v_tex_id2)], u_world_sampler), v_uv);
        albedo = mix(albedo, albedo2, v_blend);
    }

    // Only discard pixels when the VMT actually requested $alphatest or $translucent!
    // (Opaque TF2 props store specular/phong masks in alpha and must NEVER be discarded.)
    bool is_alphatest = (v_flags & 1u) != 0u;
    bool is_prop = (v_flags & 2u) != 0u;
    if (is_alphatest && albedo.a < 0.32) {
        discard;
    }

    vec3 n = normalize(v_normal);
    vec3 sun_dir = normalize(u_scene.sun_dir_has_sky.xyz);
    vec3 sun_col = u_scene.sun_color_fog_start.rgb;
    vec3 amb_col = u_scene.ambient_fog_end.rgb;

    vec3 lit;
    if (is_prop) {
        // Static prop: `v_color` carries baked VRAD 6-sided leaf ambient cube * VMT tint!
        // Enhance with TF2 Half-Lambert directional key + subtle Fresnel rim so props pop naturally.
        float hl = dot(n, sun_dir) * 0.5 + 0.5;
        hl = hl * hl;
        vec3 view_dir = normalize(u_scene.cam_pos_pad.xyz - v_world_pos);
        float rim = pow(1.0 - max(dot(n, view_dir), 0.0), 3.5) * max(n.z * 0.5 + 0.5, 0.15);
        vec3 prop_light = v_color * (0.92 + 0.28 * hl) + sun_col * (0.10 * hl) + amb_col * (0.14 * rim);
        lit = albedo.rgb * prop_light;
    } else {
        // Brush & displacement surfaces: baked VRAD HDR lightmap + subtle directional definition
        vec3 lm = texture(u_lightmap, v_lm_uv).rgb;
        float hemi = mix(0.86, 1.06, n.z * 0.5 + 0.5);
        float sun = max(dot(n, sun_dir), 0.0);
        vec3 light = lm * 1.62 + amb_col * (0.12 * hemi) + sun_col * (0.09 * sun);
        lit = albedo.rgb * v_color * light;
    }

    // Gentle ACES-inspired filmic shoulder prevents harsh bright highlight clipping
    lit = (lit * (2.2 * lit + 0.12)) / (lit * (2.2 * lit + 1.15) + 0.08);

    // Map-authentic atmospheric fog from `env_fog_controller`
    float dist = length(v_world_pos - u_scene.cam_pos_pad.xyz);
    float fog_start = u_scene.sun_color_fog_start.w;
    float fog_end = max(u_scene.ambient_fog_end.w, fog_start + 500.0);
    float fog_max = u_scene.fog_color_density.w;
    float fog = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 1.0) * fog_max;
    out_color = vec4(mix(lit, u_scene.fog_color_density.rgb, fog), 1.0);
}
