#version 460

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(push_constant) uniform Push {
    vec2 screen_size;
    uint mode_flags; // bit0: premul glyph atlas, bit1: multiply blend (sniper scope)
    uint _pad;
} pc;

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
    vec4 tex = texture(u_tex, v_uv);

    if ((pc.mode_flags & 2u) != 0u) {
        // Hardware multiplicative tint (Valve `$refracttinttexture` Sniper scope!)
        vec3 tint = srgb_to_linear(clamp(tex.rgb * v_color.rgb, 0.0, 1.0));
        out_color = vec4(tint, 1.0);
        return;
    }

    if ((pc.mode_flags & 1u) != 0u) {
        // Premultiplied RGBA8 font glyph atlas: white glyph body + black outline/dropshadow
        // halo combined in one texel -> tint white glyph body by `v_color.rgb`, keep halo black!
        float a = tex.a * v_color.a;
        vec3 straight_srgb = tex.a > 1e-5 ? clamp(tex.rgb / tex.a, 0.0, 1.0) * v_color.rgb : vec3(0.0);
        out_color = vec4(srgb_to_linear(straight_srgb) * a, a);
        return;
    }

    // Standard VGUI2 straight-alpha VTF material or solid colored quad
    float a = tex.a * v_color.a;
    vec3 col_srgb = clamp(tex.rgb * v_color.rgb, 0.0, 1.0);
    out_color = vec4(srgb_to_linear(col_srgb) * a, a);
}
