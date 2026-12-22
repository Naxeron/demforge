#version 460

layout(set = 0, binding = 0) uniform sampler2D u_tex0;

layout(push_constant) uniform BloomPush {
    vec4 uv_bounds;     // xy = vp_uv_min, zw = vp_uv_max
    vec4 params;        // x = mode (0=extract, 1=blurH, 2=blurV), y = threshold, z = texel_x, w = texel_y
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

vec3 soft_bright(vec3 c, float thresh) {
    // Clamp extreme fireflies while letting explosions, flames, rockets, muzzle flashes, & lamps glow richly
    vec3 clamped = min(c, vec3(8.0));
    float br = max(clamped.r, max(clamped.g, clamped.b));
    const float knee = 0.25;
    const float inv_4_knee = 1.0 / (4.0 * knee + 1e-5);
    float soft = clamp(br - thresh + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) * inv_4_knee;
    float contrib = max(soft, br - thresh) / max(br, 1e-4);
    return clamped * max(contrib, 0.0);
}

void main() {
    int mode = int(pc.params.x + 0.5);
    vec2 texel = pc.params.zw;

    if (mode == 0) {
        // 4-tap box downsample mapped strictly inside active 3D viewport UV bounds
        vec2 uv_min = pc.uv_bounds.xy + texel * 0.5;
        vec2 uv_max = pc.uv_bounds.zw - texel * 0.5;
        vec2 center = mix(pc.uv_bounds.xy, pc.uv_bounds.zw, v_uv);
        vec2 d = texel * 1.15;
        vec3 s0 = texture(u_tex0, clamp(center + vec2(-d.x, -d.y), uv_min, uv_max)).rgb;
        vec3 s1 = texture(u_tex0, clamp(center + vec2( d.x, -d.y), uv_min, uv_max)).rgb;
        vec3 s2 = texture(u_tex0, clamp(center + vec2(-d.x,  d.y), uv_min, uv_max)).rgb;
        vec3 s3 = texture(u_tex0, clamp(center + vec2( d.x,  d.y), uv_min, uv_max)).rgb;
        vec3 avg = (soft_bright(s0, pc.params.y) + soft_bright(s1, pc.params.y)
                  + soft_bright(s2, pc.params.y) + soft_bright(s3, pc.params.y)) * 0.25;
        // Pack clamped linear HDR luminance in `.a` (capped at `1.25` matching Valve Source's
        // `[0.0, 1.0]` HDR histogram domain) so extreme additive flames/muzzle-flashes/explosions
        // (`lum = 4..12`) cannot blow out the blurred luminance field and strobe auto-exposure!
        float l0 = clamp(dot(s0, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.25);
        float l1 = clamp(dot(s1, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.25);
        float l2 = clamp(dot(s2, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.25);
        float l3 = clamp(dot(s3, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.25);
        float lum = (l0 + l1 + l2 + l3) * 0.25;
        out_color = vec4(avg, lum);
    } else {
        // Wide smooth 9-tap separable Gaussian blur (linearly sampled; blurs both bloom RGB & HDR lum A)
        vec2 dir = (mode == 1) ? vec2(texel.x, 0.0) : vec2(0.0, texel.y);
        const float w[5] = float[5](0.204164, 0.180174, 0.123832, 0.066282, 0.027630);
        const float o[5] = float[5](0.0, 1.384615, 3.230769, 5.076923, 6.923077);
        vec4 sum = texture(u_tex0, v_uv) * w[0];
        for (int i = 1; i < 5; ++i) {
            vec2 off = dir * o[i];
            sum += texture(u_tex0, clamp(v_uv + off, vec2(0.002), vec2(0.998))) * w[i];
            sum += texture(u_tex0, clamp(v_uv - off, vec2(0.002), vec2(0.998))) * w[i];
        }
        out_color = sum;
    }
}
