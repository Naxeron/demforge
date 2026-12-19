#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in uint in_tex_id;
layout(location = 4) in uint in_flags;
layout(location = 5) in uvec4 in_bone_ids;
layout(location = 6) in vec4 in_bone_weights;

layout(set = 0, binding = 3) uniform SceneUniforms {
    vec4 sun_dir_has_sky;
    vec4 sun_color_fog_start;
    vec4 ambient_fog_end;
    vec4 fog_color_density;
    uvec4 sky_ids_0;
    uvec4 sky_ids_1;
    vec4 sky_vscale_0;
    vec4 sky_vscale_1;
    vec4 cam_pos_pad;
    mat4 view_proj;
    uvec4 dlight_info;
    vec4 dlight_pos_rad[16];
    vec4 dlight_col[16];
    uvec4 fx_tex_ids;
    vec4 shadow_col_exposure;
    vec4 cubemap_probes[16];
} u_scene;

layout(set = 1, binding = 1, std430) readonly buffer BoneMatrices {
    mat4 u_bones[];
};

layout(push_constant) uniform ModelPush {
    mat4 model;           // 64B
    vec4 tint_uber;       // 16B: rgb = tint multiplier, a = crit/ready glow (0.0 for invuln)
    vec4 amb_top_sun;     // 16B: rgb = VRAD leaf upper ambient, a = sun visibility [0..1]
    vec4 amb_bot_burn;    // 16B: rgb = VRAD leaf lower ambient, a = BurnLevel [0..1]
    uint bone_offset;     // 4B:  0xFFFFFFFF = rigid unskinned model
    uint cubemap_id;      // 4B:  nearest baked BSP env_cubemap slot
    uint burn_packed;     // 4B:  (burn_tex_id & 0xFFF) | ((cols & 0x3F) << 12) | ((frames & 0xFF) << 18)
    uint override_invuln; // 4B:  (override_mat_id & 0xFFFF) | ((invuln_state & 0xFF) << 16)
} pc; // 128B exact Vulkan guaranteed push constant budget

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) out flat uint v_tex_id;
layout(location = 4) out flat uint v_flags;
layout(location = 5) out flat vec4 v_tint_uber;
layout(location = 6) out flat vec4 v_amb_top_sun;
layout(location = 7) out flat vec4 v_amb_bot_burn;
layout(location = 8) out flat uint v_cubemap_id;
layout(location = 9) out flat uvec2 v_burn_override;

void main() {
    vec3 local_pos = in_pos;
    vec3 local_nrm = in_normal;

    if (pc.bone_offset != 0xFFFFFFFFu) {
        mat4 skin = u_bones[pc.bone_offset + in_bone_ids.x] * in_bone_weights.x;
        if (in_bone_weights.y > 0.0) {
            skin += u_bones[pc.bone_offset + in_bone_ids.y] * in_bone_weights.y;
        }
        if (in_bone_weights.z > 0.0) {
            skin += u_bones[pc.bone_offset + in_bone_ids.z] * in_bone_weights.z;
        }
        local_pos = (skin * vec4(in_pos, 1.0)).xyz;
        local_nrm = mat3(skin) * in_normal;
    }

    vec4 wp = pc.model * vec4(local_pos, 1.0);
    gl_Position = u_scene.view_proj * wp;
    v_world_pos = wp.xyz;
    v_normal = normalize(mat3(pc.model) * local_nrm);
    v_uv = in_uv;
    v_tex_id = in_tex_id;
    v_flags = in_flags;
    v_tint_uber = pc.tint_uber;
    v_amb_top_sun = pc.amb_top_sun;
    v_amb_bot_burn = pc.amb_bot_burn;
    v_cubemap_id = pc.cubemap_id;
    v_burn_override = uvec2(pc.burn_packed, pc.override_invuln);
}
