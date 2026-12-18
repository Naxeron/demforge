#version 460

layout(set = 0, binding = 0) uniform sampler2D u_hdr;
layout(set = 0, binding = 1) uniform sampler2D u_bloom;
layout(set = 0, binding = 2) uniform sampler3D u_color_lut;

layout(push_constant) uniform CompositePush {
    vec4 uv_bounds;     // xy = vp_uv_min, zw = vp_uv_max
    vec4 params;        // x = bloom_strength, y = exposure, z = color_lut_weight, w = 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

// Authentic Source Engine HDR tonemap (`floatcombine_ps2x` linear pass-through up to ~0.72,
// with a smooth photographic highlight shoulder above 0.72 so sunlit walls & explosions never hard-clip!).
vec3 tonemap_source_hdr(vec3 x) {
    vec3 c = max(x, vec3(0.0));
    const float shoulder = 0.72;
    const float knee = 1.0 - shoulder; // 0.28
    vec3 over = max(c - vec3(shoulder), vec3(0.0));
    vec3 rolled = vec3(shoulder) + (over * knee) / (over + vec3(knee));
    return mix(c, rolled, step(vec3(shoulder), c));
}

vec3 linear_to_srgb(vec3 c) {
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}

vec3 srgb_to_linear(vec3 c) {
    return pow(clamp(c, 0.0, 1.0), vec3(2.2));
}

void main() {
    vec2 hdr_uv = mix(pc.uv_bounds.xy, pc.uv_bounds.zw, v_uv);
    vec3 hdr = texture(u_hdr, hdr_uv).rgb;
    if (pc.params.x > 0.001) {
        vec3 bloom = texture(u_bloom, clamp(v_uv, vec2(0.002), vec2(0.998))).rgb;
        hdr += bloom * pc.params.x;
    }
    vec3 mapped = tonemap_source_hdr(hdr * pc.params.y);

    // Optional map-authentic `color_correction` 32x32x32 `.raw` 3D LUT (applied in sRGB space like Source!)
    if (pc.params.z > 0.001) {
        vec3 srgb = linear_to_srgb(mapped);
        vec3 lut_uv = (srgb * 31.0 + 0.5) / 32.0;
        vec3 graded_srgb = texture(u_color_lut, lut_uv).rgb;
        mapped = mix(mapped, srgb_to_linear(graded_srgb), pc.params.z);
    }

    out_color = vec4(mapped, 1.0);
}
