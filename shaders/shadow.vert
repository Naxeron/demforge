#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 5) in uvec4 in_bone_ids;
layout(location = 6) in vec4 in_bone_weights;

layout(set = 0, binding = 1, std430) readonly buffer BoneMatrices {
    mat4 u_bones[];
};

layout(push_constant) uniform ShadowPush {
    mat4 light_vp_model; // premultiplied light_vp * model_mat on CPU
    uint bone_offset;    // 0xFFFFFFFF = rigid unskinned model
} pc;

void main() {
    vec3 local_pos = in_pos;
    if (pc.bone_offset != 0xFFFFFFFFu) {
        mat4 skin = u_bones[pc.bone_offset + in_bone_ids.x] * in_bone_weights.x;
        if (in_bone_weights.y > 0.0) {
            skin += u_bones[pc.bone_offset + in_bone_ids.y] * in_bone_weights.y;
        }
        if (in_bone_weights.z > 0.0) {
            skin += u_bones[pc.bone_offset + in_bone_ids.z] * in_bone_weights.z;
        }
        local_pos = (skin * vec4(in_pos, 1.0)).xyz;
    }
    gl_Position = pc.light_vp_model * vec4(local_pos, 1.0);
}
