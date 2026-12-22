#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec2 in_lm_uv;
layout(location = 4) in vec3 in_color;
layout(location = 5) in uint in_tex_id;
layout(location = 6) in uint in_tex_id2;
layout(location = 7) in uint in_blend_flags;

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
    uvec4 fx_tex_ids;
    vec4 shadow_col_exposure;
    vec4 cubemap_probes[16];
} u_scene;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) out vec2 v_lm_uv;
layout(location = 4) out vec3 v_color;
layout(location = 5) out flat uint v_tex_id;
layout(location = 6) out flat uint v_tex_id2;
layout(location = 7) out float v_blend;
layout(location = 8) out flat uint v_flags;

void main() {
    gl_Position = u_scene.view_proj * vec4(in_pos, 1.0);
    v_world_pos = in_pos;
    v_normal = in_normal;
    v_uv = in_uv;
    v_lm_uv = in_lm_uv;
    v_color = in_color;
    v_tex_id = in_tex_id;
    v_tex_id2 = in_tex_id2;
    v_blend = float(in_blend_flags & 0xffffu) * (1.0 / 65535.0);
    v_flags = in_blend_flags >> 16u;
}
