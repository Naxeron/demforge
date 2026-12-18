#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec2 in_lm_uv;
layout(location = 4) in vec3 in_color;
layout(location = 5) in uint in_tex_id;
layout(location = 6) in uint in_tex_id2;
layout(location = 7) in uint in_blend_flags;

layout(push_constant) uniform WorldPush {
    mat4 view_proj;
    mat4 model;
} pc;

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
    vec4 wp = pc.model * vec4(in_pos, 1.0);
    gl_Position = pc.view_proj * wp;
    v_world_pos = wp.xyz;
    v_normal = normalize(mat3(pc.model) * in_normal);
    v_uv = in_uv;
    v_lm_uv = in_lm_uv;
    v_color = in_color;
    v_tex_id = in_tex_id;
    v_tex_id2 = in_tex_id2;
    v_blend = float(in_blend_flags & 0xffffu) / 65535.0;
    v_flags = in_blend_flags >> 16u;
}
