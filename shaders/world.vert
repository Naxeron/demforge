#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec2 in_lm_uv;
layout(location = 4) in vec3 in_color;
layout(location = 5) in uint in_tex_id;

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 cam_pos;
} pc;

layout(location = 0) out vec3 v_normal;
layout(location = 1) out vec2 v_uv;
layout(location = 2) out vec2 v_lm_uv;
layout(location = 3) out vec3 v_color;
layout(location = 4) out flat uint v_tex_id;
layout(location = 5) out float v_dist;

void main() {
    gl_Position = pc.view_proj * vec4(in_pos, 1.0);
    v_normal = in_normal;
    v_uv = in_uv;
    v_lm_uv = in_lm_uv;
    v_color = in_color;
    v_tex_id = in_tex_id;
    v_dist = length(in_pos - pc.cam_pos.xyz);
}
