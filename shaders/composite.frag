#version 460

layout(set = 0, binding = 0) uniform sampler2D u_hdr;
layout(set = 0, binding = 1) uniform sampler2D u_bloom;

layout(push_constant) uniform CompositePush {
    vec4 uv_bounds;     // xy = vp_uv_min, zw = vp_uv_max
    vec4 params;        // x = bloom_strength, y = exposure, z = 0, w = 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

// Calibrated Source-style HDR filmic tonemap:
// Linear-preserving midtones (0.5 -> 0.51), rich shadow depth, & smooth HDR rolloff for explosions/sun!
vec3 tonemap_source_hdr(vec3 x) {
    vec3 c = max(x, vec3(0.0)) * 1.08;
    return (c * (c * 0.90 + 0.42)) / (c * (c * 0.90 + 1.15) + 0.08);
}

void main() {
    // Map viewport-local v_uv [0..1] into the resolved HDR image UV rect `[uv_bounds.xy .. uv_bounds.zw]`
    vec2 hdr_uv = mix(pc.uv_bounds.xy, pc.uv_bounds.zw, v_uv);
    vec3 hdr = texture(u_hdr, hdr_uv).rgb;
    if (pc.params.x > 0.001) {
        vec3 bloom = texture(u_bloom, clamp(v_uv, vec2(0.002), vec2(0.998))).rgb;
        hdr += bloom * pc.params.x;
    }
    vec3 mapped = tonemap_source_hdr(hdr * pc.params.y);
    out_color = vec4(mapped, 1.0);
}
