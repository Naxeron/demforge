#version 460

// Per-vertex unit box/marker geometry
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;

// Per-instance transform + visual style (1 draw call for all players + projectiles!)
layout(location = 2) in vec4 inst_pos_yaw;   // xyz = world center, w = yaw (rad)
layout(location = 3) in vec4 inst_scale_pad; // xyz = half/full scale, w = pitch (rad)
layout(location = 4) in vec4 inst_color;     // rgb = color, a = emissive factor

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 cam_pos;
} pc;

layout(location = 0) out vec3 v_normal;
layout(location = 1) out vec4 v_color;

void main() {
    float cy = cos(inst_pos_yaw.w);
    float sy = sin(inst_pos_yaw.w);
    float cp = cos(inst_scale_pad.w);
    float sp = sin(inst_scale_pad.w);

    vec3 p = in_pos * inst_scale_pad.xyz;
    // Pitch around local Y (Source pitch: +pitch tilts forward X toward -Z)
    vec3 p1 = vec3(
        p.x * cp + p.z * sp,
        p.y,
        -p.x * sp + p.z * cp
    );
    // Yaw around world Z
    vec3 p2 = vec3(
        p1.x * cy - p1.y * sy,
        p1.x * sy + p1.y * cy,
        p1.z
    );

    vec3 n = in_normal;
    vec3 n1 = vec3(n.x * cp + n.z * sp, n.y, -n.x * sp + n.z * cp);
    vec3 n2 = vec3(n1.x * cy - n1.y * sy, n1.x * sy + n1.y * cy, n1.z);

    vec3 world_pos = inst_pos_yaw.xyz + p2;
    gl_Position = pc.view_proj * vec4(world_pos, 1.0);
    v_normal = normalize(n2);
    v_color = inst_color;
}
