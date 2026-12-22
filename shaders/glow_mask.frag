#version 460

layout(location = 5) in flat vec4 v_tint_uber;

layout(location = 0) out vec4 out_color;

void main() {
    // Glowing silhouettes write `(glow_rgb, 1.0)`; first-person viewmodel occluder writes `(0, 0, 0, 0.4)`.
    out_color = v_tint_uber;
}
