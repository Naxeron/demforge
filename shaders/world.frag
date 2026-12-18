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
    mat4 view_proj;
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
    bool is_alphatest   = (v_flags &   1u) != 0u;
    bool is_prop        = (v_flags &   2u) != 0u;
    bool is_nocull      = (v_flags &   4u) != 0u;
    bool is_selfillum   = (v_flags &   8u) != 0u;
    bool is_unlit       = (v_flags &  16u) != 0u;
    bool is_water       = (v_flags &  32u) != 0u;
    bool is_translucent = (v_flags &  64u) != 0u;
    bool is_overlay     = (v_flags & 128u) != 0u;
    bool is_additive    = (v_flags & 256u) != 0u;

    vec4 albedo = texture(sampler2D(u_textures[nonuniformEXT(v_tex_id)], u_world_sampler), v_uv);

    // 2-texture displacement blending (`WorldVertexTransition`: grass/dirt/rock/snow paths)
    if (v_tex_id2 != 0u && v_blend > 0.001) {
        vec4 albedo2 = texture(sampler2D(u_textures[nonuniformEXT(v_tex_id2)], u_world_sampler), v_uv);
        albedo = mix(albedo, albedo2, v_blend);
    }

    // Strict alpha-test discard ONLY when VMT sets $alphatest (or opaque prop with cutout)
    if (is_alphatest && !is_translucent && albedo.a < 0.35) {
        discard;
    }

    vec3 n = normalize(v_normal);
    if ((is_nocull || is_translucent) && !gl_FrontFacing) {
        n = -n;
    }

    vec3 sun_dir = normalize(u_scene.sun_dir_has_sky.xyz);
    vec3 sun_col = u_scene.sun_color_fog_start.rgb;
    vec3 amb_col = u_scene.ambient_fog_end.rgb;
    vec3 view_dir = normalize(u_scene.cam_pos_pad.xyz - v_world_pos);

    float mat_alpha = (v_tex_id2 == 0u) ? v_blend : 1.0;
    float out_alpha = 1.0;
    vec3 lit;

    if (is_water) {
        // Stylized TF2 water: deep refracted body tint + Fresnel sky reflection + subtle ripple specular
        float wave = sin(v_world_pos.x * 0.045 + v_world_pos.y * 0.03) * 0.04
                   + cos(v_world_pos.y * 0.055 - v_world_pos.x * 0.025) * 0.03;
        vec3 wn = normalize(n + vec3(wave, -wave * 0.8, 0.0));
        float fresnel = pow(1.0 - max(dot(wn, view_dir), 0.0), 3.0);
        vec3 refl_col = mix(u_scene.fog_color_density.rgb * 1.15, amb_col * 1.4 + sun_col * 0.35, 0.45);
        vec3 half_v = normalize(sun_dir + view_dir);
        float spec = pow(max(dot(wn, half_v), 0.0), 48.0);
        vec3 deep = v_color * (amb_col * 0.55 + sun_col * 0.35 + vec3(0.08));
        lit = mix(deep, refl_col, clamp(0.18 + fresnel * 0.72, 0.0, 0.88)) + sun_col * (spec * 0.55);
        out_alpha = clamp(0.68 + fresnel * 0.26, 0.55, 0.94);
    } else if (is_unlit) {
        lit = albedo.rgb * v_color;
        if (is_translucent) {
            out_alpha = clamp(albedo.a * mat_alpha, 0.0, 1.0);
        }
    } else if (is_prop || is_overlay) {
        // Static prop or map overlay: `v_color` carries baked VRAD 6-sided leaf ambient cube * VMT tint!
        float hl = dot(n, sun_dir) * 0.5 + 0.5;
        hl = hl * hl;
        float rim = is_overlay ? 0.0 : pow(1.0 - max(dot(n, view_dir), 0.0), 3.5) * max(n.z * 0.5 + 0.5, 0.15);
        vec3 prop_light = v_color * (0.92 + 0.26 * hl) + sun_col * (0.09 * hl) + amb_col * (0.14 * rim);
        lit = albedo.rgb * prop_light;
        if (is_selfillum) {
            // TF2 $selfillum stores glow mask in basetexture alpha
            float glow = clamp(albedo.a, 0.15, 1.0);
            lit = mix(lit, albedo.rgb * 1.25, glow);
        }
        if (is_translucent || is_overlay) {
            out_alpha = clamp(albedo.a * mat_alpha, 0.0, 1.0);
            if (out_alpha < 0.02) {
                discard;
            }
        }
    } else {
        // Brush & displacement surfaces: baked VRAD HDR lightmap + subtle directional definition
        vec3 lm = texture(u_lightmap, v_lm_uv).rgb;
        float hemi = mix(0.86, 1.06, n.z * 0.5 + 0.5);
        float sun = max(dot(n, sun_dir), 0.0);
        vec3 light = lm * 1.62 + amb_col * (0.12 * hemi) + sun_col * (0.09 * sun);
        lit = albedo.rgb * v_color * light;
        if (is_selfillum) {
            float glow = clamp(albedo.a, 0.25, 1.0);
            lit = mix(lit, albedo.rgb * 1.35, glow);
        }
        if (is_translucent) {
            out_alpha = (v_tex_id == 0u) ? mat_alpha : clamp(albedo.a * mat_alpha, 0.0, 1.0);
            if (out_alpha < 0.02) {
                discard;
            }
        }
    }

    if (is_additive) {
        float lum = max(lit.r, max(lit.g, lit.b));
        out_alpha = clamp(lum * mat_alpha, 0.0, 0.85);
    }

    // Gentle ACES-inspired filmic shoulder (avoid crushing emissive/unlit signs)
    if (!is_unlit) {
        lit = (lit * (2.2 * lit + 0.12)) / (lit * (2.2 * lit + 1.15) + 0.08);
    }

    // Map-authentic atmospheric fog from `env_fog_controller` (or `sky_camera` fog in 3D skybox!)
    float dist = length(v_world_pos - u_scene.cam_pos_pad.xyz);
    float fog_start = u_scene.sun_color_fog_start.w;
    float fog_end = max(u_scene.ambient_fog_end.w, fog_start + 500.0);
    float fog_max = u_scene.fog_color_density.w;
    float fog = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 1.0) * fog_max;
    out_color = vec4(mix(lit, u_scene.fog_color_density.rgb, fog), out_alpha);
}
