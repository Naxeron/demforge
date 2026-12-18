#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in uint in_tex_id;
layout(location = 4) in uint in_flags;

layout(push_constant) uniform ModelPush {
    mat4 view_proj;
    vec4 pos_yaw;     // xyz = world feet/origin, w = yaw (rad)
    vec4 scale_pitch; // xyz = scale, w = pitch (rad)
    vec4 tint_uber;   // rgb = tint multiplier, a = uber/highlight glow [0..1]
} pc;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) out flat uint v_tex_id;
layout(location = 4) out flat uint v_flags;
layout(location = 5) out vec4 v_tint_uber;

void main() {
    float cy = cos(pc.pos_yaw.w);
    float sy = sin(pc.pos_yaw.w);
    float cp = cos(pc.scale_pitch.w);
    float sp = sin(pc.scale_pitch.w);

    vec3 p = in_pos * pc.scale_pitch.xyz;
    vec3 p1 = vec3(p.x * cp + p.z * sp, p.y, -p.x * sp + p.z * cp);
    vec3 p2 = vec3(p1.x * cy - p1.y * sy, p1.x * sy + p1.y * cy, p1.z);
    vec3 world_pos = pc.pos_yaw.xyz + p2;

    vec3 n = in_normal;
    vec3 n1 = vec3(n.x * cp + n.z * sp, n.y, -n.x * sp + n.z * cp);
    vec3 n2 = vec3(n1.x * cy - n1.y * sy, n1.x * sy + n1.y * cy, n1.z);

    gl_Position = pc.view_proj * vec4(world_pos, 1.0);
    v_world_pos = world_pos;
    v_normal = normalize(n2);
    v_uv = in_uv;
    v_tex_id = in_tex_id;
    v_flags = in_flags;
    v_tint_uber = pc.tint_uber;
}
