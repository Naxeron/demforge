#version 460

layout(set = 0, binding = 4) uniform sampler2D u_pt_hdr_a;
layout(set = 0, binding = 5) uniform sampler2D u_pt_hdr_b;
layout(set = 0, binding = 7) uniform sampler2D u_pt_depth;

layout(push_constant) uniform PtBlitPush {
    vec4 params; // x = src_is_b (0/1)
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec3 col = (pc.params.x > 0.5)
        ? texelFetch(u_pt_hdr_b, px, 0).rgb
        : texelFetch(u_pt_hdr_a, px, 0).rgb;
    float d = texelFetch(u_pt_depth, px, 0).r;
    out_color = vec4(col, 1.0);
    gl_FragDepth = d;
}
