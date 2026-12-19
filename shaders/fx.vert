#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 2) in vec2 in_uv1;
layout(location = 3) in vec4 in_color;
layout(location = 4) in vec4 in_params;
layout(location = 5) in uint in_kind;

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

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec2 v_uv1;
layout(location = 2) out vec4 v_color;
layout(location = 3) out vec4 v_params;
layout(location = 4) out flat uint v_kind;
layout(location = 5) out float v_time;

void main() {
    if ((in_kind >> 24u) == 7u) {
        // Fullscreen NDC screen-space overlay (e.g. POV `effects/imcookin.vmt`), Reverse-Z near plane
        gl_Position = vec4(in_pos.xy, 1.0, 1.0);
    } else {
        gl_Position = u_scene.view_proj * vec4(in_pos, 1.0);
    }
    v_uv = in_uv;
    v_uv1 = in_uv1;
    v_color = in_color;
    v_params = in_params;
    v_kind = in_kind;
    v_time = u_scene.cam_pos_pad.w;
}
