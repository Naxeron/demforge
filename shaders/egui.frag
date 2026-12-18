#version 460

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color;

layout(location = 0) out vec4 out_color;

vec3 srgb_to_linear(vec3 c) {
    bvec3 cutoff = lessThan(c, vec3(0.04045));
    vec3 higher = pow((c + vec3(0.055)) / vec3(1.055), vec3(2.4));
    vec3 lower = c / vec3(12.92);
    return mix(higher, lower, cutoff);
}

void main() {
    // Both egui vertex color and texture are premultiplied sRGB.
    // Convert straight color to linear so the sRGB swapchain displays crisp gamma-correct UI.
    vec4 tex_srgb = texture(u_tex, v_uv);
    vec4 combined = v_color * tex_srgb;
    float a = combined.a;
    vec3 straight_srgb = a > 1e-5 ? clamp(combined.rgb / a, 0.0, 1.0) : vec3(0.0);
    vec3 linear_premul = srgb_to_linear(straight_srgb) * a;
    out_color = vec4(linear_premul, a);
}
