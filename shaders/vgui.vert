#version 460

layout(location = 0) in vec2 in_pos;   // framebuffer pixel coordinates
layout(location = 1) in vec2 in_uv;
layout(location = 2) in vec4 in_color; // straight sRGB RGBA8 normalized [0..1]

layout(push_constant) uniform Push {
    vec2 screen_size;
    uint mode_flags; // bit0: premul glyph atlas, bit1: multiply blend (sniper scope)
    uint _pad;
} pc;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color;

void main() {
    gl_Position = vec4((in_pos / pc.screen_size) * 2.0 - 1.0, 0.0, 1.0);
    v_uv = in_uv;
    v_color = in_color;
}
