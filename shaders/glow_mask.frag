#version 460

layout(push_constant) uniform ModelPush {
    mat4 model;
    vec4 tint_uber;
    vec4 amb_top_sun;
    vec4 amb_bot_burn;
    uint bone_offset;
    uint cubemap_id;
    uint burn_packed;
    uint override_invuln;
} pc;

layout(location = 0) out vec4 out_color;

void main() {
    // Glowing silhouettes write `(glow_rgb, 1.0)`; first-person viewmodel occluder writes `(0, 0, 0, 0.4)`.
    out_color = pc.tint_uber;
}
