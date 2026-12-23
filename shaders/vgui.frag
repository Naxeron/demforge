#version 460

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(push_constant) uniform Push {
    vec2 screen_size;
    uint mode_flags; // bit0: premul glyph atlas, bit1: multiply blend (sniper scope), bit2: linear HDR 3D portrait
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

vec3 tonemap_source_hdr(vec3 x) {
    vec3 c = max(x, vec3(0.0));
    const float shoulder = 0.86;
    const float knee = 1.0 - shoulder;
    vec3 over = max(c - vec3(shoulder), vec3(0.0));
    vec3 rolled = vec3(shoulder) + (over * knee) / (over + vec3(knee));
    return mix(c, rolled, step(vec3(shoulder), c));
}

void main() {
    vec4 tex = texture(u_tex, v_uv);

    if ((pc.mode_flags & 4u) != 0u) {
        // Live 4x MSAA linear HDR 3D class portrait (`R16G16B16A16_SFLOAT`, cleared to 0,0,0,0):
        // un-premultiply resolved edge coverage before tonemapping to avoid dark silhouette fringes.
        float cov = clamp(tex.a, 0.0, 1.0);
        if (cov < 1e-4) {
            discard;
        }
        vec3 hdr = max(tex.rgb / cov, vec3(0.0));
        vec3 mapped = tonemap_source_hdr(hdr);
        float a = cov * v_color.a;
        out_color = vec4(mapped * srgb_to_linear(v_color.rgb) * a, a);
        return;
    }

    if ((pc.mode_flags & 2u) != 0u) {
        // Hardware multiplicative tint (Valve `refract_dx9_helper.cpp:124-155` + `refract_ps2x.fxc:106,246`):
        // `$refracttinttexture` uses `2.0 * srgb_to_linear(tex.rgb)` blended over the framebuffer by
        // `$normalmap`'s alpha channel (`tex.a = vNormal.a`), yielding `dst * mix(1.0, raw_tint, tex.a)`.
        vec3 raw_tint = 2.0 * srgb_to_linear(tex.rgb) * srgb_to_linear(v_color.rgb);
        vec3 tint = clamp(mix(vec3(1.0), raw_tint, tex.a), 0.0, 1.0);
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
