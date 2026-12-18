#version 460

layout(push_constant) uniform SkyBgPush {
    vec4 cam_fwd;    // xyz = unit forward
    vec4 cam_right;  // xyz = right * (aspect * tan(fov/2))
    vec4 cam_up;     // xyz = up * tan(fov/2)
} pc;

layout(location = 0) out vec3 v_dir;

void main() {
    vec2 ndc;
    if (gl_VertexIndex == 0) {
        ndc = vec2(-1.0, -1.0);
    } else if (gl_VertexIndex == 1) {
        ndc = vec2(3.0, -1.0);
    } else {
        ndc = vec2(-1.0, 3.0);
    }
    // Reverse-Z far plane is 0.0; Vulkan clip space has +Y downward so negate ndc.y for world up.
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_dir = pc.cam_fwd.xyz + ndc.x * pc.cam_right.xyz - ndc.y * pc.cam_up.xyz;
}
