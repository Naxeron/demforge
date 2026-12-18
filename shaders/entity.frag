#version 460

layout(location = 0) in vec3 v_normal;
layout(location = 1) in vec4 v_color;

layout(location = 0) out vec4 out_color;

void main() {
    vec3 n = normalize(v_normal);
    float ndl = max(dot(n, normalize(vec3(0.45, 0.35, 0.82))), 0.0);
    float hemi = mix(0.45, 1.0, n.z * 0.5 + 0.5);
    float shade = mix(hemi * 0.65 + ndl * 0.55, 1.4, v_color.a);
    out_color = vec4(v_color.rgb * shade, 1.0);
}
