#version 460

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color;
layout(location = 2) in flat uint v_kind;
layout(location = 3) in float v_time;

layout(location = 0) out vec4 out_color;

// Premultiplied-alpha output (`ONE`, `ONE_MINUS_SRC_ALPHA`):
// - `alpha = 0` emits pure additive HDR glow (flame cores, crit sparks, medigun core, tracers)
// - `alpha > 0` blends soft opaque puffs (smoke ribbons, explosion clouds) in the SAME single pass!
void main() {
    vec2 p = v_uv;

    if (v_kind == 0u) {
        // Soft radial energy glow / rocket exhaust / crit spark / sticky LED
        float r2 = dot(p, p);
        if (r2 >= 1.0) {
            discard;
        }
        float falloff = pow(1.0 - r2, 2.2);
        float core = exp(-r2 * 7.5) * 0.65;
        vec3 col = v_color.rgb * (falloff + core);
        out_color = vec4(col, v_color.a * falloff);
    } else if (v_kind == 1u) {
        // Stylized TF2 billowing cartoon smoke / explosion fireball puff
        float r = length(p);
        if (r >= 1.0) {
            discard;
        }
        float ang = atan(p.y, p.x);
        float wobble = 0.09 * sin(ang * 5.0 + v_time * 3.0) + 0.06 * cos(ang * 3.0 - v_time * 2.1);
        float edge = 1.0 - smoothstep(0.68 + wobble, 0.98 + wobble, r);
        float inner = exp(-r * r * 3.2);
        float a = clamp(edge * v_color.a, 0.0, 1.0);
        // Subtle painterly top-lit shading on billowing puffs
        float shade = mix(0.74, 1.15, clamp(-p.y * 0.5 + 0.5, 0.0, 1.0));
        vec3 rgb = v_color.rgb * shade + v_color.rgb * (inner * 0.35);
        out_color = vec4(rgb * a, a);
    } else if (v_kind == 2u) {
        // Medigun healing beam ribbon (`v_uv.x` = 0..1 along beam, `v_uv.y` = -1..1 across width)
        float dist_edge = abs(p.y);
        if (dist_edge >= 1.0) {
            discard;
        }
        float core = exp(-dist_edge * dist_edge * 9.5);
        float halo = pow(1.0 - dist_edge, 2.2);
        float pulse = 0.72 + 0.28 * sin(p.x * 24.0 - v_time * 16.0);
        float pulse2 = 0.80 + 0.20 * sin(p.x * 42.0 - v_time * 26.0 + p.y * 2.0);
        float end_fade = smoothstep(0.0, 0.06, p.x) * smoothstep(1.0, 0.92, p.x);
        vec3 rgb = v_color.rgb * (halo * 0.85 * pulse + core * 1.45 * pulse2) * end_fade;
        // Bright hot white-tinted inner core just like TF2's medigun beam!
        rgb += vec3(0.45, 0.45, 0.48) * (core * pulse2 * end_fade);
        out_color = vec4(rgb, 0.0);
    } else if (v_kind == 3u) {
        // Bullet tracer / rocket smoke ribbon (`v_uv.x` = 0..1 along trail, `v_uv.y` = -1..1 across width)
        float dist_edge = abs(p.y);
        if (dist_edge >= 1.0) {
            discard;
        }
        float profile = pow(1.0 - dist_edge, 1.8);
        float end_fade = smoothstep(0.0, 0.08, p.x) * smoothstep(1.0, 0.15, p.x);
        float a = clamp(profile * end_fade * v_color.a, 0.0, 1.0);
        if (v_color.a <= 0.001) {
            // Pure additive HDR laser / bullet tracer streak
            float core = exp(-dist_edge * dist_edge * 8.0);
            vec3 rgb = v_color.rgb * (profile * 0.72 + core * 1.55) * end_fade;
            out_color = vec4(rgb, 0.0);
        } else {
            // Soft premultiplied rocket smoke ribbon
            out_color = vec4(v_color.rgb * a, a);
        }
    } else if (v_kind == 4u) {
        // Soft grounded contact shadow disc beneath players, buildings, & payload carts!
        float r2 = dot(p, p);
        if (r2 >= 1.0) {
            discard;
        }
        float a = pow(1.0 - r2, 1.9) * v_color.a;
        out_color = vec4(0.0, 0.0, 0.0, a);
    } else {
        // Stylized TF2 fiery 4-point + 8-point muzzle flash star (`alpha = 0`, pure additive HDR bloom!)
        float r = length(p);
        if (r >= 1.0) {
            discard;
        }
        float ang = atan(p.y, p.x);
        float rays4 = pow(abs(cos(ang * 2.0)), 4.0);
        float rays8 = pow(abs(cos(ang * 4.0 + 0.4)), 6.0) * 0.55;
        float spike = clamp(1.0 - r / (0.42 + 0.56 * max(rays4, rays8)), 0.0, 1.0);
        float core = exp(-r * r * 9.5);
        vec3 rgb = v_color.rgb * (spike * spike * 1.45 + core * 2.2) + vec3(1.2, 1.05, 0.75) * core;
        out_color = vec4(rgb, 0.0);
    }
}
