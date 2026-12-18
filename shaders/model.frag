#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform sampler u_world_sampler;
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
} u_scene;

layout(set = 1, binding = 0) uniform texture2D u_char_textures[];

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in flat uint v_tex_id;
layout(location = 4) in flat uint v_flags;
layout(location = 5) in vec4 v_tint_uber;

layout(location = 0) out vec4 out_color;

void main() {
    vec4 albedo = texture(sampler2D(u_char_textures[nonuniformEXT(v_tex_id)], u_world_sampler), v_uv);
    bool is_alphatest = (v_flags & 1u) != 0u;
    bool is_selfillum = (v_flags & 2u) != 0u;
    bool is_nocull    = (v_flags & 4u) != 0u;

    if (is_alphatest && albedo.a < 0.35) {
        discard;
    }

    vec3 n = normalize(v_normal);
    if (is_nocull && !gl_FrontFacing) {
        n = -n;
    }

    vec3 sun_dir = normalize(u_scene.sun_dir_has_sky.xyz);
    vec3 view_dir = normalize(u_scene.cam_pos_pad.xyz - v_world_pos);

    // Valve's Team Fortress 2 Illustrative Rendering:
    // 1. Warped Half-Lambert diffuse (soft stylized terminator, never pitch black)
    float hl = dot(n, sun_dir) * 0.5 + 0.5;
    float warped = pow(hl, 1.85);
    vec3 sun_col = max(u_scene.sun_color_fog_start.rgb, vec3(0.45));
    vec3 amb_col = max(u_scene.ambient_fog_end.rgb, vec3(0.28, 0.32, 0.40));
    float hemi = mix(0.60, 1.15, n.z * 0.5 + 0.5);

    // 2. Signature TF2 Fresnel Rim Light (silhouettes pop sharply against any map!)
    float fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0);
    float rim_mask = max(n.z * 0.5 + 0.5, 0.2);
    vec3 rim_col = mix(amb_col * 1.45 + vec3(0.25), vec3(1.0, 0.88, 0.25), v_tint_uber.a);

    vec3 lit = albedo.rgb * v_tint_uber.rgb * (amb_col * (0.62 * hemi) + sun_col * (0.95 * warped))
             + rim_col * (fresnel * rim_mask * (0.55 + v_tint_uber.a * 0.9));

    if (is_selfillum) {
        float glow = clamp(albedo.a, 0.25, 1.0);
        lit = mix(lit, albedo.rgb * 1.35, glow);
    }

    // Subtle distance fog matching the map
    float dist = length(v_world_pos - u_scene.cam_pos_pad.xyz);
    float fog_start = u_scene.sun_color_fog_start.w;
    float fog_end = max(u_scene.ambient_fog_end.w, fog_start + 500.0);
    float fog = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 1.0) * (u_scene.fog_color_density.w * 0.85);

    out_color = vec4(mix(lit, u_scene.fog_color_density.rgb, fog), 1.0);
}
