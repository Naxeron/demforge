#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform sampler u_world_sampler;
layout(set = 0, binding = 1) uniform sampler2D u_lightmap;
layout(set = 0, binding = 2) uniform texture2D u_textures[];

layout(location = 0) in vec3 v_normal;
layout(location = 1) in vec2 v_uv;
layout(location = 2) in vec2 v_lm_uv;
layout(location = 3) in vec3 v_color;
layout(location = 4) in flat uint v_tex_id;
layout(location = 5) in float v_dist;

layout(location = 0) out vec4 out_color;

void main() {
    vec4 albedo = texture(sampler2D(u_textures[nonuniformEXT(v_tex_id)], u_world_sampler), v_uv);
    if (albedo.a < 0.25) {
        discard;
    }

    vec3 lm = texture(u_lightmap, v_lm_uv).rgb;

    // Gentle half-Lambert hemisphere term keeps geometry readable even on unlit / shadow edges
    vec3 n = normalize(v_normal);
    float hemi = mix(0.82, 1.08, n.z * 0.5 + 0.5);
    float sun = max(dot(n, normalize(vec3(0.45, 0.35, 0.82))), 0.0);
    vec3 light = lm * 1.65 + vec3(0.06, 0.065, 0.075) * hemi + vec3(0.08, 0.075, 0.065) * sun;

    vec3 lit = albedo.rgb * v_color * light;

    // Subtle atmospheric haze for long TF2 sightlines
    float fog = clamp((v_dist - 2200.0) / 7500.0, 0.0, 0.45);
    vec3 sky_col = vec3(0.32, 0.44, 0.58);
    out_color = vec4(mix(lit, sky_col, fog), 1.0);
}
