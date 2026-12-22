#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 5) in uvec4 in_bone_ids;
layout(location = 6) in vec4 in_bone_weights;

struct BoneMat {
    vec4 r0;
    vec4 r1;
    vec4 r2;
};

layout(set = 0, binding = 1, std430) readonly buffer BoneMatrices {
    BoneMat u_bones[];
};

layout(push_constant) uniform ShadowPush {
    mat4 light_vp_model; // premultiplied light_vp * model_mat on CPU
    uint bone_offset;    // 0xFFFFFFFF = rigid unskinned model
} pc;

void main() {
    vec3 local_pos = in_pos;
    if (pc.bone_offset != 0xFFFFFFFFu) {
        BoneMat b0 = u_bones[pc.bone_offset + in_bone_ids.x];
        vec4 r0 = b0.r0 * in_bone_weights.x;
        vec4 r1 = b0.r1 * in_bone_weights.x;
        vec4 r2 = b0.r2 * in_bone_weights.x;
        if (in_bone_weights.y > 0.0) {
            BoneMat b1 = u_bones[pc.bone_offset + in_bone_ids.y];
            r0 += b1.r0 * in_bone_weights.y;
            r1 += b1.r1 * in_bone_weights.y;
            r2 += b1.r2 * in_bone_weights.y;
        }
        if (in_bone_weights.z > 0.0) {
            BoneMat b2 = u_bones[pc.bone_offset + in_bone_ids.z];
            r0 += b2.r0 * in_bone_weights.z;
            r1 += b2.r1 * in_bone_weights.z;
            r2 += b2.r2 * in_bone_weights.z;
        }
        vec4 p4 = vec4(in_pos, 1.0);
        local_pos = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    }
    gl_Position = pc.light_vp_model * vec4(local_pos, 1.0);
}
