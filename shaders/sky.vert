#version 460

layout(location = 0) in vec3 in_pos;

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 cam_pos;
} pc;

layout(location = 0) out vec3 v_dir;

void main() {
    gl_Position = pc.view_proj * vec4(in_pos, 1.0);
    v_dir = in_pos - pc.cam_pos.xyz;
}
