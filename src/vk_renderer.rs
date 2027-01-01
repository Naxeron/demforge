//! Native Vulkan 1.3 bindless 3D renderer for `demforge-view`.
//!
//! - Vulkan 1.3 Core: Dynamic Rendering (`VK_KHR_dynamic_rendering`) + Synchronization2
//! - Vulkan 1.2 Core: Bindless Descriptor Indexing (`u_textures[1024]`) — draws the
//!   entire TF2 BSP world (brushes + displacements + real VPK/pakfile BC1-3 textures +
//!   baked VRAD lightmaps) in **1 single `vkCmdDrawIndexed` call**!
//! - Reverse-Z `D32_SFLOAT` infinite depth buffer
//! - 1 instanced draw call for all players, sightlines, and projectiles
//! - 1 alpha-blended 2D draw call for the interactive timeline scrubber bar

use crate::bsp::{
    BspEnvironment, BspTree, BspWorld, SkyCameraInfo, StageChunks, StageRanges, SubmodelRanges,
    WorldChunk, WorldVertex, MAX_CUBEMAPS,
};
use crate::math::{cross3, dot3, len3, Mat4};
use crate::models::{
    ClassModelPack, GpuModelMaterial, MeshSlice, ModelBlendPass, ModelVertex, MAX_CHAR_CUBEMAPS,
    MAX_CHAR_TEXTURES,
};
use crate::rt::{RtCapabilities, VkRtContext, REQUIRED_RT_EXTENSIONS};
use crate::vgui2::surface::{
    VguiBlendMode, VguiDrawCall, VguiFrameBatch, VguiGpuVertex, VguiTextureUpload,
    VGUI_TEX_CLASS_PORTRAIT, VGUI_TEX_FONT_ATLAS,
};
use crate::visuals::{identity_lut32_rgba, BloomMode, TonemapMode, VisualConfig, VisualFrameState};
use crate::vtf::GpuTexFormat;
use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::collections::HashMap;
use std::ffi::CStr;
use std::mem::size_of;
use std::sync::Arc;
use winit::window::Window;

const FRAMES_IN_FLIGHT: usize = 2;
const MAX_BINDLESS_TEXTURES: u32 = 4096;
const MAX_BINDLESS_CUBEMAPS: u32 = MAX_CUBEMAPS as u32;
pub const MAX_BONE_MATRICES: usize = 16384;
const MAX_FX_VERTS: usize = 98304;
const MAX_ENTITY_INSTANCES: usize = 2048;
const MAX_HUD_VERTS: usize = 16384;
const MAX_EGUI_VERTS: usize = 65536;
const MAX_EGUI_INDICES: usize = 196608;
const MAX_EGUI_TEXTURES: u32 = 64;
const MAX_VGUI_VERTS: usize = 65536;
const MAX_VGUI_INDICES: usize = 196608;
const MAX_VGUI_TEXTURES: u32 = 512;
const ATLAS_STAGE_SIZE: u64 = 2 * 1024 * 1024; // 2 MiB persistently mapped inline sub-rect staging
const GLOW_TILE_COLS: usize = 64;
const GLOW_TILE_ROWS: usize = 36;
const MAX_GLOW_TILE_VERTS: usize = GLOW_TILE_COLS * GLOW_TILE_ROWS * 6;
const PLAYABLE_MAX_DEPTH: f32 = 0.875;
const SKY3D_MAX_DEPTH: f32 = 1.0 / 131072.0;
const PORTRAIT_W: u32 = 256;
const PORTRAIT_H: u32 = 512;
const SCENE_UBO_SLOTS_PER_FRAME: usize = 4;
const SCENE_UBO_STRIDE: u64 = 1536; // 6x256B aligned: 1024B SceneUniforms + 336B GpuWorldStyle (zero extra bindings!)
const POST_STYLE_STRIDE: u64 = 512; // 2x256B aligned: 480B GpuPostStyle per frame-in-flight
const KAWASE_MIPS: usize = 5;
const POST_DESC_SET_COUNT: u32 = 22;
/// Maximum number of standby (non-active) maps kept hot in VRAM alongside the active map
/// (Active + 3 cached = up to 4 maps resident simultaneously for 0.0 ms multi-map sequence cuts!).
pub const MAX_CACHED_WORLD_SLOTS: usize = 3;
/// Maximum number of standby (non-active) demo model packs kept hot in VRAM alongside the active
/// demo (Active + 5 cached = up to 6 demos resident simultaneously, sharing immutable base textures!).
pub const MAX_CACHED_DEMO_SLOTS: usize = 5;
const TOTAL_WORLD_DESC_PAIRS: usize = MAX_CACHED_WORLD_SLOTS + 3; // active + cached + up to 2 in-flight retired
const TOTAL_CHAR_DESC_GROUPS: usize = MAX_CACHED_DEMO_SLOTS + 3;
pub const MAX_DYNAMIC_LIGHTS: usize = 16;
pub const MAX_PLAYER_SHADOWS: usize = 32;
const SHADOW_ATLAS_COLS: u32 = 8;
const SHADOW_ATLAS_ROWS: u32 = 4; // 8 * 4 = 32 player tiles
const SHADOW_TILE_SIZE: u32 = 256;
const SHADOW_ATLAS_WIDTH: u32 = SHADOW_ATLAS_COLS * SHADOW_TILE_SIZE; // 2048
const SHADOW_ATLAS_HEIGHT: u32 = SHADOW_ATLAS_ROWS * SHADOW_TILE_SIZE; // 1024
const SHADOW_GRID_RES: usize = 32; // 32x32 XY bitmask grid (4 KiB)
const SHADOW_MAX_CAM_DIST: f32 = 2200.0;
const SHADOW_FADE_START_DIST: f32 = 1700.0;
const HDR_FALLBACK_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// Conservative 6-plane Reverse-Z frustum extracted directly from `view_proj`.
/// Each plane `(nx, ny, nz, d)` has inward-pointing unit normal (or `(0, 0, 0, 1)` for
/// an infinite far plane where the normal degenerates to zero).
#[derive(Debug, Clone, Copy)]
pub struct Frustum {
    planes: [[f32; 4]; 6],
}

impl Frustum {
    #[inline]
    pub fn from_view_proj(vp: Mat4) -> Self {
        let m = vp.0;
        let row0 = [m[0][0], m[1][0], m[2][0], m[3][0]];
        let row1 = [m[0][1], m[1][1], m[2][1], m[3][1]];
        let row2 = [m[0][2], m[1][2], m[2][2], m[3][2]];
        let row3 = [m[0][3], m[1][3], m[2][3], m[3][3]];
        let raw = [
            // Left:   w + x >= 0
            [row3[0] + row0[0], row3[1] + row0[1], row3[2] + row0[2], row3[3] + row0[3]],
            // Right:  w - x >= 0
            [row3[0] - row0[0], row3[1] - row0[1], row3[2] - row0[2], row3[3] - row0[3]],
            // Top/Bot (Vulkan +Y down): w + y >= 0, w - y >= 0
            [row3[0] + row1[0], row3[1] + row1[1], row3[2] + row1[2], row3[3] + row1[3]],
            [row3[0] - row1[0], row3[1] - row1[1], row3[2] - row1[2], row3[3] - row1[3]],
            // Near (Reverse-Z: z_ndc <= 1.0 <=> w - z >= 0)
            [row3[0] - row2[0], row3[1] - row2[1], row3[2] - row2[2], row3[3] - row2[3]],
            // Far  (Reverse-Z: z_ndc >= 0.0 <=> z >= 0; infinite perspective gives n=0, d=near>0)
            row2,
        ];
        let mut planes = [[0.0f32; 4]; 6];
        for i in 0..6 {
            let p = raw[i];
            let len_sq = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            if len_sq > 1e-12 {
                let inv = len_sq.sqrt().recip();
                planes[i] = [p[0] * inv, p[1] * inv, p[2] * inv, p[3] * inv];
            } else {
                planes[i] = [0.0, 0.0, 0.0, if p[3] >= 0.0 { 1.0 } else { -1.0 }];
            }
        }
        Self { planes }
    }

    #[inline(always)]
    pub fn aabb_visible(&self, mins: [f32; 3], maxs: [f32; 3]) -> bool {
        for p in &self.planes {
            let px = if p[0] >= 0.0 { maxs[0] } else { mins[0] };
            let py = if p[1] >= 0.0 { maxs[1] } else { mins[1] };
            let pz = if p[2] >= 0.0 { maxs[2] } else { mins[2] };
            if p[0] * px + p[1] * py + p[2] * pz + p[3] < 0.0 {
                return false;
            }
        }
        true
    }

    #[inline(always)]
    pub fn sphere_visible(&self, center: [f32; 3], radius: f32) -> bool {
        let neg_r = -radius;
        for p in &self.planes {
            if p[0] * center[0] + p[1] * center[1] + p[2] * center[2] + p[3] < neg_r {
                return false;
            }
        }
        true
    }
}

#[inline(always)]
fn chunk_in_pvs(bits: &[u64], ch: &WorldChunk) -> bool {
    if ch.pvs_words.is_empty() {
        return true;
    }
    let base = ch.pvs_word_base as usize;
    let avail = bits.len().saturating_sub(base);
    let n = ch.pvs_words.len().min(avail);
    for i in 0..n {
        if (bits[base + i] & ch.pvs_words[i]) != 0 {
            return true;
        }
    }
    false
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GlowTileVertex {
    pos: [f32; 2],
    uv: [f32; 2],
}

struct PendingAtlasCopy {
    image: vk::Image,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    rgba: Vec<u8>,
}

/// Live dynamic point light (explosions, rockets, Medigun beams, muzzle flashes).
#[derive(Debug, Clone, Copy, Default)]
pub struct DynamicLight {
    pub pos: [f32; 3],
    pub radius: f32,
    pub color: [f32; 3],
}

/// Camera world-space basis for exact far-plane skybox ray reconstruction.
#[derive(Debug, Clone, Copy)]
pub struct SkyCamBasis {
    pub fwd: [f32; 3],
    pub right_scaled: [f32; 3], // right * (aspect * tan(fov_y / 2))
    pub up_scaled: [f32; 3],    // up * tan(fov_y / 2)
}

/// Optional 16x 3D skybox camera state computed from `BspWorld::sky_camera`.
#[derive(Debug, Clone, Copy)]
pub struct Sky3dView {
    pub view_proj: Mat4,
    pub cam_pos: [f32; 3],
}

/// Optional live 3D HUD class portrait pass (`cl_hud_playerclass_use_playermodel 1`).
#[derive(Clone, Copy)]
pub struct PortraitPass<'a> {
    pub view_proj: Mat4,
    pub draws: &'a [ModelDraw],
}

/// Entity silhouette draw for Valve TF2 `CGlowObjectManager` wallhack/outline glows
/// (payload carts, dropped weapons, post-spawn teammate glows, spectator X-ray, CTF intel).
#[derive(Debug, Clone, Copy)]
pub struct GlowDraw {
    pub slice: MeshSlice,
    pub model_mat: [[f32; 4]; 4],
    /// Conservative world-space bounding sphere (`bound_radius <= 0.0` => never cull / full-screen tile).
    pub bound_center: [f32; 3],
    pub bound_radius: f32,
    pub bone_offset: u32,
    /// TF2 sRGB glow color (e.g. RED `[0.74, 0.23, 0.23]`, BLU `[0.49, 0.66, 0.77]`, Dropped `[0.745, 0.773, 0.157]`).
    pub color: [f32; 3],
    /// `0` = occluded-only (teammates/buildings/cart), `1` = unoccluded-only (dropped weapons), `2` = always (CTF intel).
    pub mode: u8,
}

/// Dynamic TF2 character, wearable/hat, viewmodel, weapon, building, payload cart, or projectile draw call.
#[derive(Debug, Clone, Copy)]
pub struct ModelDraw {
    pub slice: MeshSlice,
    pub blend: ModelBlendPass,
    pub model_mat: [[f32; 4]; 4], // column-major 4x4 transform
    /// Conservative world-space bounding sphere (`bound_radius <= 0.0` => never cull).
    pub bound_center: [f32; 3],
    pub bound_radius: f32,
    pub tint: [f32; 3],
    pub uber_glow: f32,
    pub burn_level: f32,   // Valve `CProxyBurnLevel` [0..1] for `$detailblendmode 6` fire overlay
    pub amb_top: [f32; 3], // baked VRAD leaf upper ambient
    pub sun_vis: f32,      // baked VRAD leaf sun visibility [0..1]
    pub amb_bot: [f32; 3], // baked VRAD leaf lower ambient
    pub bone_offset: u32,  // u32::MAX = rigid unskinned model
    pub cubemap_id: u32,   // nearest baked BSP env_cubemap slot
    pub override_mat_id: u16, // 0 = per-vertex material, >0 = Valve ForcedMaterialOverride (`invulnfx_*`)
    pub invuln_state: u8,  // 0 = normal, 1 = steady invuln (`InvulnLevel=1`), 2 = wearing off (`InvulnLevel=0`)
    /// True when `tint` carries a painted TF2 cosmetic RGB color (`set item tint RGB`), which
    /// overrides only submesh materials with `ItemTintColor` / `$blendtintbybasealpha`.
    pub has_item_paint: bool,
}

/// Dynamic 3D combat FX & Source Engine `SpriteCard` particle vertex (64B, 1 cache line).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FxVertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub uv1: [f32; 2],
    pub color: [f32; 4],  // rgb = linear HDR color, a = opacity
    pub params: [f32; 4], // x=frame_blend, y=overbright, z=addself, w=is_additive
    pub kind: u32,        // 0..5 = legacy FX kinds, (6<<24)|tex_id = authentic Source SpriteCard!
}

impl FxVertex {
    #[inline(always)]
    pub fn legacy(pos: [f32; 3], uv: [f32; 2], color: [f32; 4], kind: u32) -> Self {
        Self {
            pos,
            uv,
            uv1: uv,
            color,
            params: [0.0, 1.0, 0.0, 0.0],
            kind,
        }
    }

    #[inline(always)]
    pub fn sprite_card(
        pos: [f32; 3],
        uv0: [f32; 2],
        uv1: [f32; 2],
        color: [f32; 4],
        params: [f32; 4],
        tex_id: u32,
    ) -> Self {
        Self {
            pos,
            uv: uv0,
            uv1,
            color,
            params,
            kind: (6u32 << 24) | (tex_id & 0x00FF_FFFF),
        }
    }
}

/// Dynamic BSP brush submodel draw call (`*1`, `*2`, ... for live moving doors/trains).
#[derive(Debug, Clone, Copy)]
pub struct SubmodelDraw {
    pub model_idx: usize,
    pub model_mat: [[f32; 4]; 4], // column-major 4x4 transform
}

/// Tessellated `egui` frame passed into `VkRenderer::draw_frame` / `draw_and_capture`.
pub struct EguiDrawData<'a> {
    pub primitives: &'a [egui::ClippedPrimitive],
    pub screen_size_points: [f32; 2],
    pub pixels_per_point: f32,
    /// Monotonic generation ID: when unchanged across frames for a given `FrameSync` slot,
    /// `VkRenderer` skips re-uploading `egui_vb`/`egui_ib` and reuses cached draw calls!
    pub generation: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EguiGpuVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [u8; 4],
}

struct EguiDrawCall {
    texture_id: egui::TextureId,
    clip_rect: vk::Rect2D,
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
}

struct EguiTexture {
    img: GpuImage,
    desc_set: vk::DescriptorSet,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EntityInstance {
    pub pos_yaw: [f32; 4],   // xyz = center, w = yaw (rad)
    pub scale_pad: [f32; 4], // xyz = full size, w = pitch (rad)
    pub color: [f32; 4],     // rgb = color, a = emissive [0..1]
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HudVertex {
    pub pos: [f32; 2],   // NDC [-1..1]
    pub color: [f32; 4], // RGBA
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WorldPush {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PushConstants {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SkyBgPush {
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
}

/// Living TF2 player shadow caster referencing its contiguous slice of `model_draws`
/// (body + active weapon + wearables/hats).
#[derive(Debug, Clone, Copy)]
pub struct PlayerShadowCaster {
    pub origin: [f32; 3],
    pub ducking: bool,
    pub first_draw: u32,
    pub draw_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ShadowPush {
    light_vp_model: [[f32; 4]; 4],
    bone_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuPlayerShadow {
    row_u: [f32; 4],
    row_v: [f32; 4],
    row_z: [f32; 4],
    tile_falloff: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ShadowBufferData {
    header: [u32; 4],
    shadow_dir_pad: [f32; 4],
    shadow_col_pad: [f32; 4],
    grid_bounds: [f32; 4],
    union_z_max: [f32; 4],
    shadows: [GpuPlayerShadow; MAX_PLAYER_SHADOWS],
    grid: [u32; SHADOW_GRID_RES * SHADOW_GRID_RES],
}

#[derive(Clone, Copy)]
struct ShadowCandidate {
    dist2: f32,
    first_draw: u32,
    draw_count: u32,
    vol_mins: [f32; 3],
    vol_maxs: [f32; 3],
    light_vp: Mat4,
    gpu: GpuPlayerShadow,
}

#[derive(Clone, Copy)]
struct ActivePlayerShadow {
    tile_col: u32,
    tile_row: u32,
    first_draw: u32,
    draw_count: u32,
    light_vp: Mat4,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ModelPush {
    model: [[f32; 4]; 4],
    tint_uber: [f32; 4],
    amb_top_sun: [f32; 4],
    amb_bot_burn: [f32; 4],
    bone_offset: u32,
    cubemap_id: u32,
    burn_packed: u32,     // (burn_tex_id & 0xFFF) | ((cols & 0x3F) << 12) | ((frames & 0xFF) << 18)
    override_invuln: u32, // (override_mat_id & 0xFFFF) | ((invuln_state & 0xFF) << 16)
}

#[inline]
fn pack_burn_info(burn_tex_id: u32, burn_meta: u32, has_item_paint: bool) -> u32 {
    let cols = (burn_meta >> 16) & 0x3F;
    let frames = burn_meta & 0xFF;
    let paint_bit = if has_item_paint { 1u32 << 26 } else { 0 };
    (burn_tex_id & 0xFFF) | (cols << 12) | (frames << 18) | paint_bit
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuWorldStyle {
    world_albedo: [f32; 4],
    world_clay: [f32; 4],
    world_lm: [f32; 4],
    world_surf: [f32; 4],
    world_misc: [f32; 4],
    water_params: [f32; 4],
    water_extra: [f32; 4],
    model_albedo: [f32; 4],
    model_light: [f32; 4],
    model_spec: [f32; 4],
    model_rim_tint: [f32; 4],
    model_misc: [f32; 4],
    model_fx: [f32; 4],
    fx_params: [f32; 4],
    sky_params: [f32; 4],
    sky_extra: [f32; 4],
    flags: [u32; 4],
    rt_refl: [f32; 4],   // x=refl_str, y=refl_rough, z=water_refl, w=uber_refl
    rt_shadow: [f32; 4], // x=sun_shadows, y=cone_tan, z=dlight_shadows, w=wetness
    rt_ao_gi: [f32; 4],  // x=ao_str, y=ao_rad, z=gi_str, w=gi_rad
    rt_flags: [u32; 4],  // x=bit0:rt_active|bit1:dyn_models, y=shadow_samples, z=ao_samples, w=frame
}

impl GpuWorldStyle {
    fn from_config(c: &VisualConfig, rt_active: bool) -> Self {
        const _: () = assert!(
            size_of::<SceneUniforms>() + size_of::<GpuWorldStyle>() <= SCENE_UBO_STRIDE as usize
        );
        let bitflags = (c.sky_solid_override as u32) | ((c.shadow_pcf_9tap as u32) << 1);
        let rt_bitflags = (u32::from(rt_active && c.rt_enabled))
            | (u32::from(c.rt_dynamic_models) << 1);
        let cone_tan = c.rt_shadow_softness.clamp(0.0, 6.0).to_radians().tan();
        Self {
            world_albedo: [
                c.world_albedo_tint[0],
                c.world_albedo_tint[1],
                c.world_albedo_tint[2],
                c.world_albedo_sat,
            ],
            world_clay: [
                c.world_clay_color[0],
                c.world_clay_color[1],
                c.world_clay_color[2],
                c.world_clay_mix,
            ],
            world_lm: [
                c.lightmap_scale,
                c.lightmap_gamma,
                c.lightmap_sat,
                c.fullbright_mix,
            ],
            world_surf: [
                c.world_bump_strength,
                c.world_detail_strength,
                c.world_spec_scale,
                c.world_env_scale,
            ],
            world_misc: [
                c.world_lod_bias,
                c.world_albedo_scale,
                c.fog_power,
                if c.fog_enabled { 1.0 } else { 0.0 },
            ],
            water_params: [
                c.water_tint[0],
                c.water_tint[1],
                c.water_tint[2],
                c.water_refl_scale,
            ],
            water_extra: [
                c.water_alpha_bias,
                c.shadow_opacity,
                c.shadow_filter_scale,
                c.shadow_bias_scale,
            ],
            model_albedo: [
                c.model_albedo_tint[0],
                c.model_albedo_tint[1],
                c.model_albedo_tint[2],
                c.model_albedo_sat,
            ],
            model_light: [
                c.model_ambient_scale,
                c.model_sun_scale,
                c.model_local_key_scale,
                c.lightwarp_mix,
            ],
            model_spec: [
                c.phong_boost_scale,
                c.phong_exp_scale,
                c.rim_boost_scale,
                c.rim_exp_scale,
            ],
            model_rim_tint: [
                c.rim_tint[0],
                c.rim_tint[1],
                c.rim_tint[2],
                c.rim_ambient_add,
            ],
            model_misc: [
                c.model_env_scale,
                c.model_lod_bias,
                c.model_albedo_scale,
                c.cel_softness,
            ],
            model_fx: [
                c.uber_fx_scale,
                c.burn_fx_scale,
                c.vm_brightness,
                c.vm_saturation,
            ],
            fx_params: [
                c.fx_overbright_scale,
                c.fx_opacity_scale,
                c.fx_saturation,
                c.decal_opacity_scale,
            ],
            sky_params: [
                c.sky_tint[0],
                c.sky_tint[1],
                c.sky_tint[2],
                c.sky_exposure,
            ],
            sky_extra: [
                c.sky_solid_color[0],
                c.sky_solid_color[1],
                c.sky_solid_color[2],
                c.sky_saturation,
            ],
            flags: [bitflags, c.cel_bands, 0, 0],
            rt_refl: [
                c.rt_refl_strength.max(0.0),
                c.rt_refl_roughness.clamp(0.0, 0.4),
                c.rt_water_refl.max(0.0),
                c.rt_uber_refl.max(0.0),
            ],
            rt_shadow: [
                c.rt_sun_shadows.clamp(0.0, 1.0),
                cone_tan,
                c.rt_dlight_shadows.clamp(0.0, 1.0),
                c.rt_wetness.clamp(0.0, 1.0),
            ],
            rt_ao_gi: [
                c.rt_ao_strength.max(0.0),
                c.rt_ao_radius.clamp(6.0, 240.0),
                c.rt_gi_strength.max(0.0),
                c.rt_gi_radius.clamp(32.0, 800.0),
            ],
            rt_flags: [
                rt_bitflags,
                c.rt_shadow_samples.clamp(1, 4),
                c.rt_ao_samples.clamp(1, 8),
                0,
            ],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuPostStyle {
    bloom_params: [f32; 4],
    bloom_tint_exp: [f32; 4],
    exp_ctrl: [f32; 4],
    ao_params: [f32; 4],
    outline_params: [f32; 4],
    outline_col_vm: [f32; 4],
    dof_params: [f32; 4],
    shafts_params: [f32; 4],
    shafts_tint_sun: [f32; 4],
    sun_screen_proj: [f32; 4],
    depth_fog_col: [f32; 4],
    depth_fog_range: [f32; 4],
    grade_a: [f32; 4],
    grade_b: [f32; 4],
    lift_pad: [f32; 4],
    gamma_pad: [f32; 4],
    gain_pad: [f32; 4],
    vig_grain: [f32; 4],
    fx_retro: [f32; 4],
    modes: [u32; 4],
    vp_info: [f32; 4],
    cam_info: [f32; 4],
    user_params: [[f32; 4]; 4],
    cam_fwd_gi: [f32; 4],     // xyz=cam_fwd, w=rt_gi_strength
    cam_right_ao: [f32; 4],   // xyz=cam_right_scaled, w=rt_ao_strength
    cam_up_rad: [f32; 4],     // xyz=cam_up_scaled, w=rt_ao_radius
    cam_pos_gi_rad: [f32; 4], // xyz=cam_pos, w=rt_gi_radius
}

impl GpuPostStyle {
    /// True when every optional heavy post-FX guarded by `#ifndef COMPOSITE_FAST` in
    /// `composite_custom.frag` is inactive, so the 10-wave `composite_fast.frag.spv` variant
    /// produces 100% bit-identical output!
    #[inline]
    fn can_use_fast(&self) -> bool {
        let split_x = self.depth_fog_range[3];
        let has_split = split_x > 0.005 && split_x < 0.995;
        let has_rt_gi = (self.modes[3] & 16) != 0 && self.cam_fwd_gi[3] > 0.001;
        let has_shafts = self.shafts_params[0] > 0.001 && self.shafts_tint_sun[3] > 0.01;
        let has_custom_lut = (self.modes[3] & 2) != 0 && self.gain_pad[3] > 0.001;
        let has_lgg = self.lift_pad[0].abs() > 1e-4
            || self.lift_pad[1].abs() > 1e-4
            || self.lift_pad[2].abs() > 1e-4
            || (self.gamma_pad[0] - 1.0).abs() > 1e-4
            || (self.gamma_pad[1] - 1.0).abs() > 1e-4
            || (self.gamma_pad[2] - 1.0).abs() > 1e-4
            || (self.gain_pad[0] - 1.0).abs() > 1e-4
            || (self.gain_pad[1] - 1.0).abs() > 1e-4
            || (self.gain_pad[2] - 1.0).abs() > 1e-4;
        let has_dither = self.modes[2] > 0 && self.modes[2] <= 8;
        self.fx_retro[3] <= 0.1
            && !has_split
            && self.modes[1] <= 1
            && self.fx_retro[1] <= 1e-5
            && self.dof_params[0] <= 0.001
            && !has_rt_gi
            && self.depth_fog_col[3] <= 0.001
            && !has_shafts
            && self.outline_params[0] <= 0.001
            && !has_custom_lut
            && self.grade_b[1].abs() <= 1e-4
            && self.grade_b[2].abs() <= 1e-4
            && !has_lgg
            && (self.grade_a[0] - 1.0).abs() <= 1e-4
            && self.grade_b[0].abs() <= 1e-4
            && self.vig_grain[3] <= 0.001
            && self.fx_retro[2] <= 0.001
            && !has_dither
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        c: &VisualConfig,
        view_proj: Mat4,
        cam_pos: [f32; 3],
        sky_basis: SkyCamBasis,
        sun_dir: [f32; 3],
        vp_w: f32,
        vp_h: f32,
        time_secs: f32,
        split_wipe_x: f32,
        has_custom_lut: bool,
        has_ao: bool,
        has_depth: bool,
        has_rt_ao: bool,
        has_rt_gi: bool,
    ) -> Self {
        const _: () = assert!(size_of::<GpuPostStyle>() <= POST_STYLE_STRIDE as usize);
        let far_sun = [
            cam_pos[0] + sun_dir[0] * 4096.0,
            cam_pos[1] + sun_dir[1] * 4096.0,
            cam_pos[2] + sun_dir[2] * 4096.0,
        ];
        let m = view_proj.0;
        let cx = m[0][0] * far_sun[0] + m[1][0] * far_sun[1] + m[2][0] * far_sun[2] + m[3][0];
        let cy = m[0][1] * far_sun[0] + m[1][1] * far_sun[1] + m[2][1] * far_sun[2] + m[3][1];
        let cw = m[0][3] * far_sun[0] + m[1][3] * far_sun[1] + m[2][3] * far_sun[2] + m[3][3];
        let sun_dot = dot3(sky_basis.fwd, sun_dir);
        let sun_vis = if cw > 0.001 {
            let t = ((sun_dot - 0.05) / 0.50).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        } else {
            0.0
        };
        let sun_uv = if cw > 0.001 {
            [(cx / cw) * 0.5 + 0.5, (cy / cw) * 0.5 + 0.5]
        } else {
            [0.5, 0.5]
        };
        let tan_x = len3(sky_basis.right_scaled).max(0.05);
        let tan_y = len3(sky_basis.up_scaled).max(0.05);
        let eff_ao_str = if has_rt_ao { c.rt_ao_strength } else { c.ao_strength };
        let flags = (c.grain_colored as u32)
            | ((has_custom_lut as u32) << 1)
            | (((has_ao || has_rt_ao) as u32) << 2)
            | ((has_depth as u32) << 3)
            | ((has_rt_gi as u32) << 4)
            | ((c.rt_ao_samples.clamp(1, 8)) << 8);
        let user_params = [
            [c.user_params[0], c.user_params[1], c.user_params[2], c.user_params[3]],
            [c.user_params[4], c.user_params[5], c.user_params[6], c.user_params[7]],
            [c.user_params[8], c.user_params[9], c.user_params[10], c.user_params[11]],
            [c.user_params[12], c.user_params[13], c.user_params[14], c.user_params[15]],
        ];
        Self {
            bloom_params: [c.bloom_threshold, c.bloom_knee, c.bloom_clamp, c.bloom_radius],
            bloom_tint_exp: [
                c.bloom_tint[0],
                c.bloom_tint[1],
                c.bloom_tint[2],
                2.0f32.powf(c.exposure_ev_bias.clamp(-6.0, 6.0)),
            ],
            exp_ctrl: [
                c.exposure_manual,
                c.exposure_speed_scale,
                c.exposure_target_lum,
                if c.auto_exposure { 1.0 } else { 0.0 },
            ],
            ao_params: [eff_ao_str, c.ao_radius, c.ao_power, c.ao_bias],
            outline_params: [
                c.outline_strength,
                c.outline_thickness,
                c.outline_depth_thresh,
                c.outline_luma_thresh,
            ],
            outline_col_vm: [
                c.outline_color[0],
                c.outline_color[1],
                c.outline_color[2],
                if c.outline_affect_vm { 1.0 } else { 0.0 },
            ],
            dof_params: [
                c.dof_strength,
                c.dof_focus_dist,
                c.dof_focus_range,
                c.dof_max_blur,
            ],
            shafts_params: [
                c.sun_shafts_strength,
                c.sun_shafts_density,
                c.sun_shafts_decay,
                0.0,
            ],
            shafts_tint_sun: [
                c.sun_shafts_tint[0],
                c.sun_shafts_tint[1],
                c.sun_shafts_tint[2],
                sun_vis,
            ],
            sun_screen_proj: [sun_uv[0], sun_uv[1], tan_x, tan_y],
            depth_fog_col: [
                c.depth_fog_color[0],
                c.depth_fog_color[1],
                c.depth_fog_color[2],
                c.depth_fog_strength,
            ],
            depth_fog_range: [c.depth_fog_start, c.depth_fog_end, 4.0, split_wipe_x],
            grade_a: [c.contrast, c.contrast_pivot, c.saturation, c.vibrance],
            grade_b: [
                c.hue_shift_deg.to_radians(),
                c.temperature,
                c.tint,
                c.cas_sharpen,
            ],
            lift_pad: [c.lift[0], c.lift[1], c.lift[2], c.tonemap_shoulder],
            gamma_pad: [c.gamma[0], c.gamma[1], c.gamma[2], c.map_lut_weight_scale],
            gain_pad: [c.gain[0], c.gain[1], c.gain[2], c.custom_lut_weight],
            vig_grain: [
                c.vignette_strength,
                c.vignette_radius,
                c.vignette_softness,
                c.grain_strength,
            ],
            fx_retro: [
                c.grain_size,
                c.chroma_aberration,
                c.scanline_strength,
                c.letterbox_aspect,
            ],
            modes: [c.tonemap_mode as u32, c.pixelate_scale.max(1), c.dither_bits, flags],
            vp_info: [
                vp_w.max(1.0),
                vp_h.max(1.0),
                1.0 / vp_w.max(1.0),
                1.0 / vp_h.max(1.0),
            ],
            cam_info: [cam_pos[0], cam_pos[1], cam_pos[2], time_secs],
            user_params,
            cam_fwd_gi: [
                sky_basis.fwd[0],
                sky_basis.fwd[1],
                sky_basis.fwd[2],
                if has_rt_gi { c.rt_gi_strength } else { 0.0 },
            ],
            cam_right_ao: [
                sky_basis.right_scaled[0],
                sky_basis.right_scaled[1],
                sky_basis.right_scaled[2],
                if has_rt_ao { c.rt_ao_strength } else { 0.0 },
            ],
            cam_up_rad: [
                sky_basis.up_scaled[0],
                sky_basis.up_scaled[1],
                sky_basis.up_scaled[2],
                c.rt_ao_radius.clamp(6.0, 240.0),
            ],
            cam_pos_gi_rad: [
                cam_pos[0],
                cam_pos[1],
                cam_pos[2],
                c.rt_gi_radius.clamp(32.0, 800.0),
            ],
        }
    }
}

fn apply_env_overrides(base: &BspEnvironment, c: &VisualConfig) -> BspEnvironment {
    let mut e = *base;
    if c.sun_override_dir {
        let az = c.sun_azimuth_deg.to_radians();
        let el = c.sun_elevation_deg.clamp(-85.0, 89.0).to_radians();
        let cel = el.cos();
        e.sun_dir = [cel * az.cos(), cel * az.sin(), el.sin()];
        e.shadow_dir = [-e.sun_dir[0], -e.sun_dir[1], -e.sun_dir[2]];
    }
    for k in 0..3 {
        e.sun_color[k] = (e.sun_color[k] * c.sun_intensity * c.sun_tint[k]).max(0.0);
        e.ambient_color[k] = (e.ambient_color[k] * c.ambient_scale * c.ambient_tint[k]).max(0.0);
    }
    if c.fog_override {
        e.fog_start = c.fog_start;
        e.fog_end = c.fog_end.max(c.fog_start + 50.0);
        e.fog_max_density = c.fog_max_density.clamp(0.0, 1.0);
    }
    if !c.fog_enabled {
        e.fog_max_density = 0.0;
    } else {
        e.fog_max_density = (e.fog_max_density * c.fog_density_scale).clamp(0.0, 1.0);
    }
    if c.fog_color_override {
        e.fog_color = c.fog_color;
    } else {
        for k in 0..3 {
            e.fog_color[k] = (e.fog_color[k] * c.fog_tint[k]).max(0.0);
        }
    }
    if c.shadow_tint_override {
        e.shadow_color = c.shadow_tint;
    }
    e
}

#[derive(Clone, Copy)]
struct PostDescSets {
    extract: vk::DescriptorSet,
    blur_h: vk::DescriptorSet,
    blur_v: vk::DescriptorSet,
    composite: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    kawase_down: [vk::DescriptorSet; KAWASE_MIPS],
    kawase_up: [vk::DescriptorSet; KAWASE_MIPS - 1],
    composite_kawase: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    exposure_kawase: vk::DescriptorSet,
    gtao: vk::DescriptorSet,
    gtao_blur_h: vk::DescriptorSet,
    gtao_blur_v: vk::DescriptorSet,
    rt_gi_blur_h: vk::DescriptorSet,
    rt_gi_blur_v: vk::DescriptorSet,
}

/// Complete GPU-resident BSP map slot (own geometry, lightmap, LUT, textures, cubemaps, and
/// pre-bound Set 0 descriptor sets) enabling O(1) zero-`device_wait_idle` map swaps!
struct MapGpuSlot {
    map_name: String,
    world_vb: GpuBuffer,
    world_ib: GpuBuffer,
    world_vertex_count: u32,
    world_index_count: u32,
    stages: Vec<StageRanges>,
    stage_chunks: Vec<StageChunks>,
    sky3d: StageRanges,
    sky3d_chunks: StageChunks,
    sky_camera: Option<SkyCameraInfo>,
    submodels: Vec<SubmodelRanges>,
    bsp_tree: Arc<BspTree>,
    bsp_env: BspEnvironment,
    lightmap_img: GpuImage,
    color_lut_img: GpuImage,
    world_textures: Vec<GpuImage>,
    world_cubemaps: Vec<GpuImage>,
    world_tex_slabs: Vec<vk::DeviceMemory>,
    world_misc_slabs: Vec<vk::DeviceMemory>,
    desc_set: vk::DescriptorSet,
    fx_desc_set: vk::DescriptorSet,
    vram_bytes: u64,
    last_used_frame: u64,
}

/// Complete GPU-resident demo delta model slot (shares immutable base class textures in
/// `VkRenderer::char_textures[0..base_char_tex_count]` and owns ONLY its delta textures + geometry
/// + pre-bound Set 1 descriptor sets) enabling O(1) zero-`device_wait_idle` demo cuts!
struct DemoGpuSlot {
    cache_fp: u64,
    char_vb: GpuBuffer,
    char_ib: GpuBuffer,
    char_mat_buf: GpuBuffer,
    char_vb_cap: u64,
    char_ib_cap: u64,
    char_mat_cap: u64,
    resident_base_vb_bytes: usize,
    resident_base_ib_bytes: usize,
    resident_base_mat_bytes: usize,
    resident_base_geo_fp: u64,
    delta_textures: Vec<GpuImage>,
    delta_slabs: Vec<vk::DeviceMemory>,
    char_desc_sets: Vec<vk::DescriptorSet>,
    class_meshes: [[MeshSlice; 4]; 10],
    rocket_mesh: MeshSlice,
    burn_detail_tex_id: u32,
    burn_detail_meta: u32,
    char_fast_idx: CharFastIndex,
    vram_bytes: u64,
    last_used_frame: u64,
}

/// Incremental per-frame paced standby world texture/core uploader (zero frame drops while playing!).
struct PendingStandbyWorld {
    map_name: String,
    bsp: Arc<BspWorld>,
    next_tex_idx: usize,
    world_textures: Vec<GpuImage>,
    world_tex_slabs: Vec<vk::DeviceMemory>,
    vram_bytes: u64,
}

/// Incremental per-frame paced standby demo delta texture/geometry uploader.
struct PendingStandbyDemo {
    cache_fp: u64,
    pack: Arc<ClassModelPack>,
    base_tex_count: usize,
    next_tex_idx: usize,
    delta_textures: Vec<GpuImage>,
    delta_slabs: Vec<vk::DeviceMemory>,
    vram_bytes: u64,
}

struct RtGraphicsPipelines {
    world_pipe_layout: vk::PipelineLayout,
    world_opaque: vk::Pipeline,
    world_nocull: vk::Pipeline,
    world_translucent: vk::Pipeline,
    world_sub_opaque: vk::Pipeline,
    world_sub_nocull: vk::Pipeline,
    world_sub_translucent: vk::Pipeline,
    model_pipe_layout: vk::PipelineLayout,
    model_opaque: vk::Pipeline,
    model_nocull: vk::Pipeline,
    model_cloak: vk::Pipeline,
    model_translucent: vk::Pipeline,
    model_additive: vk::Pipeline,
    model_mod2x: vk::Pipeline,
}

impl RtGraphicsPipelines {
    unsafe fn destroy(&self, device: &ash::Device) {
        unsafe {
            device.destroy_pipeline(self.world_opaque, None);
            device.destroy_pipeline(self.world_nocull, None);
            device.destroy_pipeline(self.world_translucent, None);
            device.destroy_pipeline(self.world_sub_opaque, None);
            device.destroy_pipeline(self.world_sub_nocull, None);
            device.destroy_pipeline(self.world_sub_translucent, None);
            device.destroy_pipeline_layout(self.world_pipe_layout, None);
            device.destroy_pipeline(self.model_opaque, None);
            device.destroy_pipeline(self.model_nocull, None);
            device.destroy_pipeline(self.model_cloak, None);
            device.destroy_pipeline(self.model_translucent, None);
            device.destroy_pipeline(self.model_additive, None);
            device.destroy_pipeline(self.model_mod2x, None);
            device.destroy_pipeline_layout(self.model_pipe_layout, None);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PostPush {
    uv_bounds: [f32; 4],
    params: [f32; 4],
    overlay: [f32; 4], // x = pov_invuln_overlay (0=none, 1=RED, 2=BLU), y = time_secs, zw = 0
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SceneUniforms {
    sun_dir_has_sky: [f32; 4],
    sun_color_fog_start: [f32; 4],
    ambient_fog_end: [f32; 4],
    fog_color_density: [f32; 4],
    sky_ids_0: [u32; 4],
    sky_ids_1: [u32; 4],
    sky_vscale_0: [f32; 4],
    sky_vscale_1: [f32; 4],
    cam_pos_pad: [f32; 4],
    view_proj: [[f32; 4]; 4],
    dlight_info: [u32; 4],
    dlight_pos_rad: [[f32; 4]; MAX_DYNAMIC_LIGHTS],
    dlight_col: [[f32; 4]; MAX_DYNAMIC_LIGHTS],
    fx_tex_ids: [u32; 4],
    shadow_col_exposure: [f32; 4],
    cubemap_probes: [[f32; 4]; 16],
}

impl SceneUniforms {
    fn from_env(
        env: &BspEnvironment,
        fx_ids_override: Option<[u32; 6]>,
        cam_pos: [f32; 3],
        view_proj: Mat4,
        time_secs: f32,
        dlights: &[DynamicLight],
        probes: &[[f32; 4]],
        cam_cubemap: u32,
    ) -> Self {
        const _: () = assert!(size_of::<SceneUniforms>() <= SCENE_UBO_STRIDE as usize);
        let fx_ids = fx_ids_override.unwrap_or(env.fx_tex_ids);
        let count = dlights.len().min(MAX_DYNAMIC_LIGHTS);
        let mut dlight_pos_rad = [[0.0f32; 4]; MAX_DYNAMIC_LIGHTS];
        let mut dlight_col = [[0.0f32; 4]; MAX_DYNAMIC_LIGHTS];
        let mut dl_min = [f32::INFINITY; 3];
        let mut dl_max = [f32::NEG_INFINITY; 3];
        for (i, dl) in dlights.iter().take(count).enumerate() {
            let r = dl.radius.max(1.0);
            let r_pad = r + 0.01;
            dlight_pos_rad[i] = [dl.pos[0], dl.pos[1], dl.pos[2], 1.0 / r];
            dlight_col[i] = [dl.color[0], dl.color[1], dl.color[2], 0.0];
            for k in 0..3 {
                dl_min[k] = dl_min[k].min(dl.pos[k] - r_pad);
                dl_max[k] = dl_max[k].max(dl.pos[k] + r_pad);
            }
        }
        if count > 0 {
            // Pack dynamic-light union AABB into the unused `dlight_col[0..5].w` floats
            // so `world.frag` & `model.frag` reject non-overlapping pixels in 0 loop iterations!
            dlight_col[0][3] = dl_min[0];
            dlight_col[1][3] = dl_min[1];
            dlight_col[2][3] = dl_min[2];
            dlight_col[3][3] = dl_max[0];
            dlight_col[4][3] = dl_max[1];
            dlight_col[5][3] = dl_max[2];
        }
        let probe_count = probes.len().min(16);
        let mut cubemap_probes = [[0.0f32; 4]; 16];
        cubemap_probes[..probe_count].copy_from_slice(&probes[..probe_count]);
        let sky_mode = if env.has_hdr_skybox {
            2.0
        } else if env.has_skybox {
            1.0
        } else {
            0.0
        };
        let s_len_sq = env.sun_dir[0] * env.sun_dir[0]
            + env.sun_dir[1] * env.sun_dir[1]
            + env.sun_dir[2] * env.sun_dir[2];
        let sun_dir = if s_len_sq > 1e-10 {
            let inv = s_len_sq.sqrt().recip();
            [env.sun_dir[0] * inv, env.sun_dir[1] * inv, env.sun_dir[2] * inv]
        } else {
            [0.0, 0.0, 1.0]
        };
        let inv_fog_span = 1.0 / (env.fog_end - env.fog_start).max(500.0);
        let inv_exp = 1.0 / env.tonemap_exposure.clamp(0.55, 1.25);
        Self {
            sun_dir_has_sky: [sun_dir[0], sun_dir[1], sun_dir[2], sky_mode],
            sun_color_fog_start: [
                env.sun_color[0],
                env.sun_color[1],
                env.sun_color[2],
                env.fog_start,
            ],
            ambient_fog_end: [
                env.ambient_color[0],
                env.ambient_color[1],
                env.ambient_color[2],
                inv_fog_span,
            ],
            fog_color_density: [
                env.fog_color[0],
                env.fog_color[1],
                env.fog_color[2],
                env.fog_max_density,
            ],
            sky_ids_0: [
                env.sky_tex_ids[0],
                env.sky_tex_ids[1],
                env.sky_tex_ids[2],
                env.sky_tex_ids[3],
            ],
            sky_ids_1: [
                env.sky_tex_ids[4],
                env.sky_tex_ids[5],
                fx_ids[0],
                fx_ids[1],
            ],
            sky_vscale_0: [
                env.sky_v_scale[0],
                env.sky_v_scale[1],
                env.sky_v_scale[2],
                env.sky_v_scale[3],
            ],
            sky_vscale_1: [
                env.sky_v_scale[4],
                env.sky_v_scale[5],
                env.lm_scale.max(1.0),
                inv_exp,
            ],
            cam_pos_pad: [cam_pos[0], cam_pos[1], cam_pos[2], time_secs],
            view_proj: view_proj.0,
            dlight_info: [
                count as u32,
                probe_count as u32,
                if env.has_cubemaps { 1 } else { 0 },
                cam_cubemap,
            ],
            dlight_pos_rad,
            dlight_col,
            fx_tex_ids: [
                fx_ids[2],
                fx_ids[3],
                fx_ids[4],
                fx_ids[5],
            ],
            shadow_col_exposure: [
                env.shadow_color[0],
                env.shadow_color[1],
                env.shadow_color[2],
                env.tonemap_exposure,
            ],
            cubemap_probes,
        }
    }

    fn for_sky3d(
        env: &BspEnvironment,
        sc: &SkyCameraInfo,
        sky3d_cam_pos: [f32; 3],
        cam_fwd: [f32; 3],
        sky3d_vp: Mat4,
        time_secs: f32,
    ) -> Self {
        let mut u = Self::from_env(env, None, sky3d_cam_pos, sky3d_vp, time_secs, &[], &[], 0);
        // 3D skybox surfaces reflect the skybox directly (never an unrelated indoor `u_cubemaps[0]`)
        // and carry bit 31 in `dlight_info[3]` so `world.frag` scales sky3d water cleanly.
        u.dlight_info[2] = 0;
        u.dlight_info[3] = 0x8000_0000;
        let inv_scale = 1.0 / sc.scale.max(1.0);
        if sc.fog_enable {
            let fog_start = sc.fog_start * inv_scale;
            let fog_end = sc.fog_end * inv_scale;
            let fog_col = crate::bsp::eval_valve_fog_color(
                sc.fog_color,
                sc.fog_color2,
                sc.fog_dir,
                sc.fog_blend,
                cam_fwd,
            );
            u.sun_color_fog_start[3] = fog_start;
            u.ambient_fog_end[3] = 1.0 / (fog_end - fog_start).max(500.0 * inv_scale);
            u.fog_color_density = [fog_col[0], fog_col[1], fog_col[2], sc.fog_max_density];
        } else {
            u.fog_color_density[3] = 0.0;
        }
        u
    }

    /// Studio lighting setup for the 3D HUD class portrait (`CTFPlayerModelPanel` / `CPotteryWheelPanel`).
    fn for_portrait(view_proj: Mat4, time_secs: f32) -> Self {
        let sd = [-0.62f32, -0.32, 0.72];
        let sl = (sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2]).sqrt().recip();
        Self {
            sun_dir_has_sky: [sd[0] * sl, sd[1] * sl, sd[2] * sl, 0.0],
            sun_color_fog_start: [0.82, 0.80, 0.77, 10000.0],
            ambient_fog_end: [0.38, 0.40, 0.44, 0.0001],
            fog_color_density: [0.22, 0.24, 0.28, 0.0],
            sky_ids_0: [0; 4],
            sky_ids_1: [0; 4],
            sky_vscale_0: [1.0; 4],
            sky_vscale_1: [1.0, 1.0, 1.0, 1.0],
            cam_pos_pad: [0.0, 0.0, 0.0, time_secs],
            view_proj: view_proj.0,
            dlight_info: [0; 4],
            dlight_pos_rad: [[0.0; 4]; MAX_DYNAMIC_LIGHTS],
            dlight_col: [[0.0; 4]; MAX_DYNAMIC_LIGHTS],
            fx_tex_ids: [0; 4],
            shadow_col_exposure: [0.0, 0.0, 0.0, 1.0],
            cubemap_probes: [[0.0; 4]; 16],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BoxVertex {
    pos: [f32; 3],
    normal: [f32; 3],
}

struct GpuBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
}

struct GpuImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

use crate::models::CharFastIndex;

struct PreparedFrame {
    frustum: Frustum,
    cam_cubemap: u32,
    pvs_valid: bool,
    has_glow: bool,
    glow_uv_bounds: Option<[f32; 4]>,
    portrait_dirty: bool,
    portrait_need_sync: bool,
    fx_count: usize,
    vm_fx_count: usize,
    inst_count: usize,
    hud_count: usize,
    bone_count: u32,
    egui_screen: [f32; 2],
    dlights_hash: u64,
}

struct FrameSync {
    cmd: vk::CommandBuffer,
    image_available: vk::Semaphore,
    in_flight: vk::Fence,
    inst_buf: GpuBuffer,
    hud_buf: GpuBuffer,
    bone_buf: GpuBuffer,
    fx_buf: GpuBuffer,
    shadow_atlas: GpuImage,
    shadow_buf: GpuBuffer,
    egui_vb: GpuBuffer,
    egui_ib: GpuBuffer,
    egui_calls: Vec<EguiDrawCall>,
    egui_gen: u64,
    egui_extent: (u32, u32),
    vgui_vb: GpuBuffer,
    vgui_ib: GpuBuffer,
    vgui_calls: Vec<VguiDrawCall>,
    vgui_screen: [f32; 2],
    vgui_gen: u64,
    vgui_extent: (u32, u32),
    atlas_stage_buf: GpuBuffer,
    atlas_copies: Vec<(vk::Image, vk::BufferImageCopy)>,
    glow_tile_vb: GpuBuffer,
    glow_tile_vert_count: u32,
}

struct GpuProfiler {
    pool: vk::QueryPool,
    ts_period_ns: f64,
    frame_recorded: [bool; FRAMES_IN_FLIGHT],
    gpu_samples: u64,
    gpu_pass_ns: [f64; 15],
    gpu_total_ns: f64,
    cpu_samples: u64,
    cpu_wait_ns: u64,
    cpu_prep_ns: u64,
    cpu_acq_ns: u64,
    cpu_rec_ns: u64,
    cpu_sub_ns: u64,
    cpu_pres_ns: u64,
}

const GPU_PROF_SLOTS: u32 = 16;

impl GpuProfiler {
    unsafe fn new(
        instance: &ash::Instance,
        phys_device: vk::PhysicalDevice,
        device: &ash::Device,
    ) -> Option<Self> {
        if std::env::var_os("DEMFORGE_GPU_PROF").is_none() {
            return None;
        }
        let props = unsafe { instance.get_physical_device_properties(phys_device) };
        let ts_period_ns = props.limits.timestamp_period as f64;
        if ts_period_ns <= 0.0 {
            return None;
        }
        let pool = unsafe {
            device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(GPU_PROF_SLOTS * FRAMES_IN_FLIGHT as u32),
                    None,
                )
                .ok()?
        };
        Some(Self {
            pool,
            ts_period_ns,
            frame_recorded: [false; FRAMES_IN_FLIGHT],
            gpu_samples: 0,
            gpu_pass_ns: [0.0; 15],
            gpu_total_ns: 0.0,
            cpu_samples: 0,
            cpu_wait_ns: 0,
            cpu_prep_ns: 0,
            cpu_acq_ns: 0,
            cpu_rec_ns: 0,
            cpu_sub_ns: 0,
            cpu_pres_ns: 0,
        })
    }

    #[inline]
    unsafe fn write_ts(&self, device: &ash::Device, cmd: vk::CommandBuffer, fi: usize, slot: u32) {
        let q = (fi as u32) * GPU_PROF_SLOTS + slot;
        unsafe {
            device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.pool, q);
        }
    }

    #[inline]
    fn query_index(&self, fi: usize, slot: u32) -> (vk::QueryPool, u32) {
        (self.pool, (fi as u32) * GPU_PROF_SLOTS + slot)
    }

    unsafe fn harvest(&mut self, device: &ash::Device, fi: usize) {
        if !self.frame_recorded[fi] {
            return;
        }
        let mut ts = [0u64; GPU_PROF_SLOTS as usize];
        let first = (fi as u32) * GPU_PROF_SLOTS;
        if unsafe {
            device.get_query_pool_results(
                self.pool,
                first,
                &mut ts,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .is_ok()
        {
            if ts[15] >= ts[0] {
                for i in 0..15 {
                    let d = ts[i + 1].saturating_sub(ts[i]) as f64 * self.ts_period_ns;
                    self.gpu_pass_ns[i] += d;
                }
                self.gpu_total_ns += ts[15].saturating_sub(ts[0]) as f64 * self.ts_period_ns;
                self.gpu_samples += 1;
            }
        }
        self.frame_recorded[fi] = false;
    }

    fn report_and_destroy(&self, device: &ash::Device) {
        if self.gpu_samples > 0 {
            let gn = self.gpu_samples as f64 * 1e3;
            eprintln!(
                "[GPU PROF avg us ({}f)] total={:.1} | tlas={:.1} pt={:.1} pt_den={:.1} sh={:.1} w_op={:.1} w_nc={:.1} m_op={:.1} sky={:.1} tr={:.1} fx_vm={:.1} ao_gi={:.1} bloom={:.1} port={:.1} glow={:.1} comp_hud={:.1}",
                self.gpu_samples,
                self.gpu_total_ns / gn,
                self.gpu_pass_ns[0] / gn,
                self.gpu_pass_ns[1] / gn,
                self.gpu_pass_ns[2] / gn,
                self.gpu_pass_ns[3] / gn,
                self.gpu_pass_ns[4] / gn,
                self.gpu_pass_ns[5] / gn,
                self.gpu_pass_ns[6] / gn,
                self.gpu_pass_ns[7] / gn,
                self.gpu_pass_ns[8] / gn,
                self.gpu_pass_ns[9] / gn,
                self.gpu_pass_ns[10] / gn,
                self.gpu_pass_ns[11] / gn,
                self.gpu_pass_ns[12] / gn,
                self.gpu_pass_ns[13] / gn,
                self.gpu_pass_ns[14] / gn,
            );
        }
        if self.cpu_samples > 0 {
            let cn = self.cpu_samples as f64 * 1e3;
            eprintln!(
                "[DRAW CPU avg us ({}f)] wait={:.1} prep={:.1} acq={:.1} rec={:.1} sub={:.1} pres={:.1}",
                self.cpu_samples,
                self.cpu_wait_ns as f64 / cn,
                self.cpu_prep_ns as f64 / cn,
                self.cpu_acq_ns as f64 / cn,
                self.cpu_rec_ns as f64 / cn,
                self.cpu_sub_ns as f64 / cn,
                self.cpu_pres_ns as f64 / cn,
            );
        }
        unsafe {
            device.destroy_query_pool(self.pool, None);
        }
    }
}

std::thread_local! {
    static ACTIVE_PIPELINE_CACHE: std::cell::Cell<vk::PipelineCache> =
        const { std::cell::Cell::new(vk::PipelineCache::null()) };
}

struct PipelineCacheScope(vk::PipelineCache);

impl PipelineCacheScope {
    fn enter(cache: vk::PipelineCache) -> Self {
        let prev = ACTIVE_PIPELINE_CACHE.with(|c| c.replace(cache));
        Self(prev)
    }
}

impl Drop for PipelineCacheScope {
    fn drop(&mut self) {
        ACTIVE_PIPELINE_CACHE.with(|c| c.set(self.0));
    }
}

#[inline]
fn active_pipeline_cache() -> vk::PipelineCache {
    ACTIVE_PIPELINE_CACHE.with(|c| c.get())
}

fn pipeline_cache_path(props: &vk::PhysicalDeviceProperties) -> Option<std::path::PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache"))
        })?;
    Some(base.join("demforge").join(format!(
        "vk_pipe_cache_{:04x}_{:04x}_{:08x}.bin",
        props.vendor_id, props.device_id, props.driver_version
    )))
}

unsafe fn load_disk_pipeline_cache_from_bytes(
    device: &ash::Device,
    path: Option<std::path::PathBuf>,
    initial: Vec<u8>,
) -> (vk::PipelineCache, Option<std::path::PathBuf>, usize) {
    let initial_len = initial.len();
    let ci = vk::PipelineCacheCreateInfo::default().initial_data(&initial);
    let cache = unsafe {
        device
            .create_pipeline_cache(&ci, None)
            .unwrap_or(vk::PipelineCache::null())
    };
    (cache, path, initial_len)
}

unsafe fn save_and_destroy_pipeline_cache(
    device: &ash::Device,
    cache: vk::PipelineCache,
    path: Option<&std::path::Path>,
    initial_len: usize,
) {
    if cache == vk::PipelineCache::null() {
        return;
    }
    unsafe {
        if let Some(p) = path {
            if let Ok(bytes) = device.get_pipeline_cache_data(cache) {
                if bytes.len() > 32 && bytes.len() != initial_len {
                    if let Some(parent) = p.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let tmp = p.with_extension("bin.tmp");
                    if std::fs::write(&tmp, &bytes).is_ok() {
                        let _ = std::fs::rename(&tmp, p);
                    }
                }
            }
        }
        device.destroy_pipeline_cache(cache, None);
    }
}

pub struct VkRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    phys_device: vk::PhysicalDevice,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    device: ash::Device,
    pipeline_cache: vk::PipelineCache,
    pipeline_cache_path: Option<std::path::PathBuf>,
    pipeline_cache_init_len: usize,
    queue: vk::Queue,
    gpu_name: String,

    swapchain_loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    swapchain_format: vk::Format,
    swapchain_extent: vk::Extent2D,
    swapchain_images: Vec<vk::Image>,
    swapchain_views: Vec<vk::ImageView>,
    render_finished_sems: Vec<vk::Semaphore>,
    hdr_format: vk::Format,
    msaa_samples: vk::SampleCountFlags,
    hdr_msaa_image: Option<GpuImage>,
    hdr_resolve_image: GpuImage,
    refract_bg_image: GpuImage,
    bloom_a_image: GpuImage,
    bloom_b_image: GpuImage,
    bloom_extent: vk::Extent2D,
    depth_image: GpuImage,
    depth_resolve_image: GpuImage,
    depth_nearest_sampler: vk::Sampler,
    ao_a_image: GpuImage,
    ao_b_image: GpuImage,
    rt_gi_a_image: GpuImage,
    rt_gi_b_image: GpuImage,
    ao_extent: vk::Extent2D,
    kawase_down: [GpuImage; KAWASE_MIPS],
    kawase_up: [GpuImage; KAWASE_MIPS - 1],
    kawase_extents: [vk::Extent2D; KAWASE_MIPS],
    custom_lut_img: GpuImage,
    has_custom_lut: bool,
    vsync: bool,

    // Hardware Ray Tracing (optional VK_KHR_acceleration_structure + VK_KHR_ray_query, lazily initialized!)
    rt_caps: RtCapabilities,
    rt_ctx: Option<VkRtContext>,
    rt_pipes: Option<RtGraphicsPipelines>,
    rt_init_failed: bool,

    // HDR Bloom + Source Tonemap composite post-processing (Vanilla + Kawase/GTAO/Custom/User GLSL)
    post_desc_layout: vk::DescriptorSetLayout,
    post_desc_pool: vk::DescriptorPool,
    post_sets: PostDescSets,
    post_lut_views: [vk::ImageView; FRAMES_IN_FLIGHT],
    post_pipe_layout: vk::PipelineLayout,
    bloom_extract_pipeline: vk::Pipeline,
    bloom_extract_custom_pipeline: vk::Pipeline,
    bloom_blur_h_pipeline: vk::Pipeline,
    bloom_blur_v_pipeline: vk::Pipeline,
    kawase_extract_pipeline: vk::Pipeline,
    kawase_down_pipeline: vk::Pipeline,
    kawase_up_pipeline: vk::Pipeline,
    gtao_pipeline: vk::Pipeline,
    gtao_blur_h_pipeline: vk::Pipeline,
    gtao_blur_v_pipeline: vk::Pipeline,
    exposure_pipeline: vk::Pipeline,
    exposure_custom_pipeline: vk::Pipeline,
    composite_pipeline: vk::Pipeline,
    composite_custom_pipeline: vk::Pipeline,
    composite_fast_pipeline: vk::Pipeline,
    composite_fast_agx_pipeline: vk::Pipeline,
    user_post_pipeline: Option<vk::Pipeline>,
    exposure_buf: GpuBuffer,
    post_style_ubo: GpuBuffer,
    last_exposure_time: f32,
    exposure_reset_pending: bool,

    cmd_pool: vk::CommandPool,
    staging_ring: Option<StagingRing>,
    frames: Vec<FrameSync>,
    frame_idx: usize,
    frame_serial: u64,
    has_rendered_frame: bool,
    char_tex_streaming_active: bool,
    world_tex_streaming_active: bool,

    // Multi-slot zero-delay NLE GPU Scene Bank (Active + Standby/LRU Maps & Demos + Deferred Retire)
    active_map_name: String,
    active_world_vram_bytes: u64,
    active_demo_cache_fp: u64,
    active_demo_vram_bytes: u64,
    slot_vram_budget: u64,
    free_world_desc_pairs: Vec<(vk::DescriptorSet, vk::DescriptorSet)>,
    free_char_desc_groups: Vec<Vec<vk::DescriptorSet>>,
    cached_world_slots: Vec<MapGpuSlot>,
    cached_demo_slots: Vec<DemoGpuSlot>,
    retired_world_slots: Vec<(u64, MapGpuSlot)>,
    retired_demo_slots: Vec<(u64, DemoGpuSlot)>,
    pending_standby_world: Option<PendingStandbyWorld>,
    pending_standby_demo: Option<PendingStandbyDemo>,

    // Bindless world resources (PVS stages + 16x 3D skybox + dynamic brush submodels)
    world_vb: GpuBuffer,
    world_ib: GpuBuffer,
    world_vertex_count: u32,
    world_index_count: u32,
    stages: Vec<StageRanges>,
    stage_chunks: Vec<StageChunks>,
    sky3d: StageRanges,
    sky3d_chunks: StageChunks,
    sky_camera: Option<SkyCameraInfo>,
    submodels: Vec<SubmodelRanges>,
    bsp_tree: Arc<BspTree>,
    last_stage: usize,
    cached_pvs_cluster: i32,
    cached_pvs_bits: Vec<u64>,
    cached_probe_cam_pos: [u32; 3],
    cached_probe_valid: bool,
    cached_probes: [[f32; 4]; 16],
    cached_probes_len: usize,
    cached_cam_cubemap: u32,
    model_pass_idx: [Vec<usize>; 6],
    visible_glow_idx: Vec<usize>,
    visible_submodels: Vec<usize>,
    pending_atlas_copies: Vec<PendingAtlasCopy>,
    bsp_env: BspEnvironment,
    scene_ubo: GpuBuffer, // Per-frame mapped ReBAR UBO: [main, sky3d, vm] * FRAMES_IN_FLIGHT (6 KiB)
    box_vb: GpuBuffer,
    box_ib: GpuBuffer,
    world_sampler: vk::Sampler,
    lm_sampler: vk::Sampler,
    lightmap_img: GpuImage,
    world_textures: Vec<GpuImage>,
    world_cubemaps: Vec<GpuImage>,
    color_lut_img: GpuImage,
    world_tex_slabs: Vec<vk::DeviceMemory>,
    world_misc_slabs: Vec<vk::DeviceMemory>,
    /// Shadow-staged world textures uploaded asynchronously during in-Studio demo switching
    /// (committed atomically on `Done` with zero visual flash!).
    staged_world_textures: Vec<GpuImage>,
    staged_world_tex_slabs: Vec<vk::DeviceMemory>,

    desc_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    fx_desc_set: vk::DescriptorSet,
    fx_textures: Vec<GpuImage>,
    fx_tex_slabs: Vec<vk::DeviceMemory>,
    has_fx_bank_textures: bool,
    fx_legacy_ids: [u32; 6],

    world_pipe_layout: vk::PipelineLayout,
    world_pipeline: vk::Pipeline,
    world_brush_fast_pipeline: vk::Pipeline,
    world_nocull_pipeline: vk::Pipeline,
    world_translucent_pipeline: vk::Pipeline,
    world_sub_opaque_pipeline: vk::Pipeline,
    world_sub_nocull_pipeline: vk::Pipeline,
    world_sub_translucent_pipeline: vk::Pipeline,
    world_custom_pipeline: vk::Pipeline,
    world_custom_brush_fast_pipeline: vk::Pipeline,
    world_custom_nocull_pipeline: vk::Pipeline,
    world_custom_translucent_pipeline: vk::Pipeline,
    world_custom_sub_opaque_pipeline: vk::Pipeline,
    world_custom_sub_nocull_pipeline: vk::Pipeline,
    world_custom_sub_translucent_pipeline: vk::Pipeline,
    sky_bg_pipe_layout: vk::PipelineLayout,
    sky_bg_pipeline: vk::Pipeline,
    sky_bg_custom_pipeline: vk::Pipeline,
    fx_pipe_layout: vk::PipelineLayout,
    fx_pipeline: vk::Pipeline,
    fx_custom_pipeline: vk::Pipeline,
    entity_pipe_layout: vk::PipelineLayout,
    entity_pipeline: vk::Pipeline,
    hud_pipe_layout: vk::PipelineLayout,
    hud_pipeline: vk::Pipeline,

    // Dynamic TF2 animated characters, weapons, buildings, payload carts, & projectiles
    char_vb: GpuBuffer,
    char_ib: GpuBuffer,
    char_mat_buf: GpuBuffer,
    /// Persistent allocated capacities & immutable `BaseModelCache` byte prefixes in `char_vb/ib/mat_buf`
    /// so Studio demo switches overwrite ONLY the delta tail in-place on ReBAR (~0.3 ms vs 60 MiB re-upload!).
    char_vb_cap: u64,
    char_ib_cap: u64,
    char_mat_cap: u64,
    resident_base_vb_bytes: usize,
    resident_base_ib_bytes: usize,
    resident_base_mat_bytes: usize,
    resident_base_geo_fp: u64,
    char_textures: Vec<GpuImage>,
    char_image_slabs: Vec<vk::DeviceMemory>,
    /// Leading `BaseModelCache` character textures & slabs kept resident across demo switches!
    base_char_tex_count: usize,
    base_char_slab_count: usize,
    /// Shadow-staged character textures uploaded asynchronously during in-Studio demo switching
    /// (never bound to live descriptors until atomic commit on `Done`!).
    staged_char_base_textures: Vec<GpuImage>,
    staged_char_base_slabs: Vec<vk::DeviceMemory>,
    staged_char_textures: Vec<GpuImage>,
    staged_char_tex_slabs: Vec<vk::DeviceMemory>,
    char_cubemaps: Vec<GpuImage>,
    char_cubemap_slabs: Vec<vk::DeviceMemory>,
    invuln_overlay_normal_img: GpuImage,
    invuln_overlay_tint_img: GpuImage,
    invuln_overlay_slabs: Vec<vk::DeviceMemory>,
    invuln_extras_loaded: bool,
    char_desc_layout: vk::DescriptorSetLayout,
    char_desc_pool: vk::DescriptorPool,
    char_desc_sets: Vec<vk::DescriptorSet>,
    model_pipe_layout: vk::PipelineLayout,
    model_pipeline: vk::Pipeline,
    model_fast_pipeline: vk::Pipeline,
    model_vm_fast_pipeline: vk::Pipeline,
    model_nocull_pipeline: vk::Pipeline,
    model_cloak_pipeline: vk::Pipeline,
    model_translucent_pipeline: vk::Pipeline,
    model_additive_pipeline: vk::Pipeline,
    model_mod2x_pipeline: vk::Pipeline,
    model_custom_pipeline: vk::Pipeline,
    model_custom_fast_pipeline: vk::Pipeline,
    model_custom_vm_fast_pipeline: vk::Pipeline,
    model_custom_nocull_pipeline: vk::Pipeline,
    model_custom_cloak_pipeline: vk::Pipeline,
    model_custom_translucent_pipeline: vk::Pipeline,
    model_custom_additive_pipeline: vk::Pipeline,
    model_custom_mod2x_pipeline: vk::Pipeline,
    char_fast_idx: CharFastIndex,
    class_meshes: [[MeshSlice; 4]; 10],
    rocket_mesh: MeshSlice,
    burn_detail_tex_id: u32,
    burn_detail_meta: u32,

    // Per-player hardware depth shadow atlas (2048x1024 = 8x4 tiles of 256x256) + 32x32 XY grid
    shadow_sampler: vk::Sampler,
    shadow_desc_layout: vk::DescriptorSetLayout,
    shadow_desc_pool: vk::DescriptorPool,
    shadow_desc_sets: Vec<vk::DescriptorSet>,
    shadow_pipe_layout: vk::PipelineLayout,
    shadow_pipeline: vk::Pipeline,
    shadow_cands: Vec<ShadowCandidate>,
    active_shadows: Vec<ActivePlayerShadow>,
    model_shadow_slot: Vec<u8>,

    // Native Vulkan 1.3 egui overlay pass
    egui_desc_layout: vk::DescriptorSetLayout,
    egui_desc_pool: vk::DescriptorPool,
    egui_pipe_layout: vk::PipelineLayout,
    egui_pipeline: vk::Pipeline,
    egui_textures: HashMap<egui::TextureId, EguiTexture>,

    // Native Vulkan 1.3 VGUI2 HUD pass (vanilla + custom TF2 HUDs)
    vgui_desc_pool: vk::DescriptorPool,
    vgui_pipe_layout: vk::PipelineLayout,
    vgui_alpha_pipeline: vk::Pipeline,
    vgui_additive_pipeline: vk::Pipeline,
    vgui_multiply_pipeline: vk::Pipeline,
    vgui_nearest_sampler: vk::Sampler,
    vgui_textures: HashMap<u32, EguiTexture>,

    // Live 4x MSAA HDR 3D HUD Class Portrait target (`256x512`, `R16G16B16A16_SFLOAT` + `D32_SFLOAT`)
    portrait_msaa_image: Option<GpuImage>,
    portrait_resolve_image: GpuImage,
    portrait_depth_image: GpuImage,
    portrait_desc_set: vk::DescriptorSet,
    portrait_model_pipe_layout: vk::PipelineLayout,
    portrait_model_pipeline: vk::Pipeline,
    portrait_model_fast_pipeline: vk::Pipeline,
    portrait_model_nocull_pipeline: vk::Pipeline,
    portrait_model_translucent_pipeline: vk::Pipeline,
    portrait_model_additive_pipeline: vk::Pipeline,
    portrait_model_mod2x_pipeline: vk::Pipeline,
    portrait_cache_hash: u64,
    portrait_cache_valid: bool,
    portrait_cache_sync_left: usize,

    // Valve TF2 `CGlowObjectManager` silhouette mask + screen-space outline glow pass
    glow_mask_msaa_image: Option<GpuImage>,
    glow_mask_image: GpuImage,
    glow_desc_set: vk::DescriptorSet,
    glow_mask_occ_pipeline: vk::Pipeline,
    glow_mask_vis_pipeline: vk::Pipeline,
    glow_mask_always_pipeline: vk::Pipeline,
    glow_composite_pipe_layout: vk::PipelineLayout,
    glow_composite_pipeline: vk::Pipeline,
    gpu_prof: Option<GpuProfiler>,
}

impl VkRenderer {
    pub fn new(
        window: &Window,
        bsp: &BspWorld,
        initial_models: Option<&ClassModelPack>,
        vsync: bool,
    ) -> Result<Self, String> {
        unsafe {
            let t_vk_init = std::time::Instant::now();
            let entry = ash::Entry::load().map_err(|e| format!("load libvulkan: {e}"))?;
            let display_handle = window.display_handle().map_err(|e| e.to_string())?.as_raw();
            let window_handle = window.window_handle().map_err(|e| e.to_string())?.as_raw();

            let app_info = vk::ApplicationInfo::default()
                .application_name(c"demforge-view")
                .application_version(vk::make_api_version(0, 0, 1, 0))
                .engine_name(c"demforge")
                .api_version(vk::API_VERSION_1_3);

            let surface_exts = ash_window::enumerate_required_extensions(display_handle)
                .map_err(|e| format!("surface extensions: {e}"))?;

            let inst_info = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_extension_names(surface_exts);

            let instance = entry
                .create_instance(&inst_info, None)
                .map_err(|e| format!("vkCreateInstance: {e}"))?;

            let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
            let surface = ash_window::create_surface(
                &entry,
                &instance,
                display_handle,
                window_handle,
                None,
            )
            .map_err(|e| format!("create Vulkan surface: {e}"))?;

            // Pick best GPU (prefer discrete Vulkan 1.3 GPU supporting graphics+present)
            let pdevs = instance
                .enumerate_physical_devices()
                .map_err(|e| format!("enumerate GPUs: {e}"))?;

            let mut chosen: Option<(vk::PhysicalDevice, u32, String, i32)> = None;
            for pdev in pdevs {
                let props = instance.get_physical_device_properties(pdev);
                if props.api_version < vk::API_VERSION_1_3 {
                    continue;
                }
                let qfams = instance.get_physical_device_queue_family_properties(pdev);
                let mut found_q = None;
                for (qi, qf) in qfams.iter().enumerate() {
                    if qf.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                        && surface_loader
                            .get_physical_device_surface_support(pdev, qi as u32, surface)
                            .unwrap_or(false)
                    {
                        found_q = Some(qi as u32);
                        break;
                    }
                }
                let Some(q) = found_q else { continue };
                let score = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
                    _ => 100,
                };
                let name = CStr::from_ptr(props.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                if chosen.as_ref().map(|c| score > c.3).unwrap_or(true) {
                    chosen = Some((pdev, q, name, score));
                }
            }

            let (phys_device, queue_family, gpu_name, _) =
                chosen.ok_or_else(|| "no Vulkan 1.3 GPU with Wayland/X11 present support".to_string())?;
            let mem_props = instance.get_physical_device_memory_properties(phys_device);
            let phys_features = instance.get_physical_device_features(phys_device);
            let phys_props = instance.get_physical_device_properties(phys_device);
            IS_INTEGRATED_GPU.store(
                phys_props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
                std::sync::atomic::Ordering::Relaxed,
            );
            let msaa_mask = phys_props.limits.framebuffer_color_sample_counts
                & phys_props.limits.framebuffer_depth_sample_counts;
            let msaa_samples = if msaa_mask.contains(vk::SampleCountFlags::TYPE_4) {
                vk::SampleCountFlags::TYPE_4
            } else if msaa_mask.contains(vk::SampleCountFlags::TYPE_2) {
                vk::SampleCountFlags::TYPE_2
            } else {
                vk::SampleCountFlags::TYPE_1
            };
            // Prefer 32-bit packed linear HDR `B10G11R11_UFLOAT_PACK32` (half the 4x MSAA + resolve
            // + bloom bandwidth of RGBA16F; bloom & composite never read HDR alpha).
            let r11g11b10_props = instance.get_physical_device_format_properties(
                phys_device,
                vk::Format::B10G11R11_UFLOAT_PACK32,
            );
            let hdr_req = vk::FormatFeatureFlags::COLOR_ATTACHMENT
                | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
                | vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
            let hdr_format = if r11g11b10_props.optimal_tiling_features.contains(hdr_req) {
                vk::Format::B10G11R11_UFLOAT_PACK32
            } else {
                HDR_FALLBACK_FORMAT
            };

            let queue_prio = [1.0f32];
            let queue_infos = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&queue_prio)];

            let rt_caps = RtCapabilities::probe(&instance, phys_device);
            let mut dev_exts = vec![ash::khr::swapchain::NAME.as_ptr()];
            if rt_caps.supported {
                for ext in REQUIRED_RT_EXTENSIONS {
                    dev_exts.push(ext.as_ptr());
                }
            }

            let mut features11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(rt_caps.storage_16bit);

            let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
                .descriptor_indexing(true)
                .shader_sampled_image_array_non_uniform_indexing(true)
                .descriptor_binding_partially_bound(true)
                .runtime_descriptor_array(true)
                .buffer_device_address(rt_caps.supported)
                .shader_float16(rt_caps.shader_float16);

            let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(true)
                .synchronization2(true)
                .subgroup_size_control(rt_caps.subgroup_size_control)
                .compute_full_subgroups(rt_caps.subgroup_size_control);

            let mut as_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(true);
            let mut rq_features = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);

            let features10 = vk::PhysicalDeviceFeatures::default()
                .sampler_anisotropy(phys_features.sampler_anisotropy == vk::TRUE);

            let mut features2 = vk::PhysicalDeviceFeatures2::default()
                .features(features10)
                .push_next(&mut features11)
                .push_next(&mut features12)
                .push_next(&mut features13);
            if rt_caps.supported {
                features2 = features2
                    .push_next(&mut as_features)
                    .push_next(&mut rq_features);
            }

            let dev_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_infos)
                .enabled_extension_names(&dev_exts)
                .push_next(&mut features2);

            // Read `vk_pipe_cache_*.bin` (~3.8 MiB) on a helper thread DURING `vkCreateDevice` (~20 ms)!
            let pipe_cache_path_pre = pipeline_cache_path(&phys_props);
            let pipe_cache_read_h = pipe_cache_path_pre.clone().map(|p| {
                std::thread::spawn(move || std::fs::read(p).unwrap_or_default())
            });

            let device = instance
                .create_device(phys_device, &dev_info, None)
                .map_err(|e| format!("vkCreateDevice: {e}"))?;
            crate::prof::mark("vk.init.create_device", t_vk_init);
            let t_vk_sc = std::time::Instant::now();
            let queue = device.get_device_queue(queue_family, 0);
            let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);

            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let cmd_pool = device
                .create_command_pool(&pool_info, None)
                .map_err(|e| format!("create command pool: {e}"))?;

            // Allocate persistent 2x32 MiB StagingRing NOW and pre-fault all PTEs asynchronously
            // on a background thread WHILE `vkCreatePipelineCache` + `create_swapchain` +
            // `descriptors_and_pipelines` run (~0.0 ms blocking stall on `warm_staging_ring()`!).
            let mut early_staging_ring = StagingRing::new(&device, &mem_props, cmd_pool).ok();
            if let Some(ref mut ring) = early_staging_ring {
                ring.start_async_pre_fault();
            }

            let pipe_cache_bytes = pipe_cache_read_h
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let (pipeline_cache, pipeline_cache_path, pipeline_cache_init_len) =
                load_disk_pipeline_cache_from_bytes(&device, pipe_cache_path_pre, pipe_cache_bytes);
            let _pipe_cache_guard = PipelineCacheScope::enter(pipeline_cache);

            // Create initial swapchain + reverse-Z depth buffer
            let size = window.inner_size();
            let (swapchain, swapchain_format, swapchain_extent, swapchain_images, swapchain_views) =
                create_swapchain(
                    &surface_loader,
                    &swapchain_loader,
                    phys_device,
                    &device,
                    surface,
                    size.width.max(1),
                    size.height.max(1),
                    vsync,
                    vk::SwapchainKHR::null(),
                )?;
            crate::prof::mark("vk.init.swapchain", t_vk_sc);
            let t_vk_tgt = std::time::Instant::now();
            let render_finished_sems: Vec<vk::Semaphore> = (0..swapchain_images.len())
                .map(|_| {
                    device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                        .map_err(|e| format!("render_finished sem: {e}"))
                })
                .collect::<Result<_, _>>()?;
            let depth_image = create_depth_image(&device, &mem_props, swapchain_extent, msaa_samples)?;
            let depth_resolve_image =
                create_depth_resolve_image(&device, &mem_props, swapchain_extent)?;
            let (
                hdr_msaa_image,
                hdr_resolve_image,
                refract_bg_image,
                bloom_a_image,
                bloom_b_image,
                bloom_extent,
            ) = create_hdr_targets(&device, &mem_props, swapchain_extent, hdr_format, msaa_samples)?;
            let (
                ao_a_image,
                ao_b_image,
                rt_gi_a_image,
                rt_gi_b_image,
                ao_extent,
                kawase_down,
                kawase_up,
                kawase_extents,
            ) = create_custom_post_targets(
                &device,
                &mem_props,
                swapchain_extent,
                rt_caps.supported,
            )?;
            transition_custom_targets_to_read(
                &device,
                cmd_pool,
                queue,
                &depth_resolve_image,
                &ao_a_image,
                &ao_b_image,
                &rt_gi_a_image,
                &rt_gi_b_image,
                &kawase_down,
                &kawase_up,
            )?;
            let custom_lut_img = create_custom_lut3d_image(&device, &mem_props)?;
            upload_lut3d_rgba32(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                &custom_lut_img,
                &identity_lut32_rgba(),
            )?;
            crate::prof::mark("vk.init.targets_and_lut", t_vk_tgt);
            let t_vk_fr = std::time::Instant::now();

            // Allocate per-frame sync + persistently mapped ReBAR (or GTT fallback) dynamic buffers
            let cmd_alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(FRAMES_IN_FLIGHT as u32);
            let cmds = device
                .allocate_command_buffers(&cmd_alloc)
                .map_err(|e| format!("alloc cmds: {e}"))?;

            let shadow_req = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
            let d16_props = instance.get_physical_device_format_properties(
                phys_device,
                vk::Format::D16_UNORM,
            );
            let shadow_format = if d16_props.optimal_tiling_features.contains(shadow_req) {
                vk::Format::D16_UNORM
            } else {
                vk::Format::D32_SFLOAT
            };

            let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
            for cmd in cmds {
                let sem_info = vk::SemaphoreCreateInfo::default();
                let fence_info = vk::FenceCreateInfo::default()
                    .flags(vk::FenceCreateFlags::SIGNALED);
                let inst_buf = create_dynamic_mapped_buffer(
                    &device,
                    &mem_props,
                    (MAX_ENTITY_INSTANCES * size_of::<EntityInstance>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                )?;
                let hud_buf = create_dynamic_mapped_buffer(
                    &device,
                    &mem_props,
                    (MAX_HUD_VERTS * size_of::<HudVertex>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                )?;
                let bone_buf = create_dynamic_mapped_buffer(
                    &device,
                    &mem_props,
                    (MAX_BONE_MATRICES * size_of::<[[f32; 4]; 3]>()) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )?;
                std::ptr::write_bytes(
                    bone_buf.mapped,
                    0,
                    MAX_BONE_MATRICES * size_of::<[[f32; 4]; 3]>(),
                );
                let fx_buf = create_dynamic_mapped_buffer(
                    &device,
                    &mem_props,
                    (MAX_FX_VERTS * size_of::<FxVertex>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                )?;
                let shadow_atlas = create_shadow_atlas_image(
                    &device,
                    &mem_props,
                    SHADOW_ATLAS_WIDTH,
                    SHADOW_ATLAS_HEIGHT,
                    shadow_format,
                )?;
                let shadow_buf = create_dynamic_mapped_buffer(
                    &device,
                    &mem_props,
                    size_of::<ShadowBufferData>() as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )?;
                // Initialize shadow header.active_count = 0
                std::ptr::write_bytes(shadow_buf.mapped, 0, size_of::<[u32; 4]>());
                let egui_vb = create_dynamic_mapped_buffer(
                    &device,
                    &mem_props,
                    (MAX_EGUI_VERTS * size_of::<EguiGpuVertex>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                )?;
                let egui_ib = create_dynamic_mapped_buffer(
                    &device,
                    &mem_props,
                    (MAX_EGUI_INDICES * size_of::<u32>()) as u64,
                    vk::BufferUsageFlags::INDEX_BUFFER,
                )?;
                let vgui_vb = create_dynamic_mapped_buffer(
                    &device,
                    &mem_props,
                    (MAX_VGUI_VERTS * size_of::<VguiGpuVertex>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                )?;
                let vgui_ib = create_dynamic_mapped_buffer(
                    &device,
                    &mem_props,
                    (MAX_VGUI_INDICES * size_of::<u32>()) as u64,
                    vk::BufferUsageFlags::INDEX_BUFFER,
                )?;
                let atlas_stage_buf = create_dynamic_mapped_buffer(
                    &device,
                    &mem_props,
                    ATLAS_STAGE_SIZE,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                )?;
                let glow_tile_vb = create_dynamic_mapped_buffer(
                    &device,
                    &mem_props,
                    (MAX_GLOW_TILE_VERTS * size_of::<GlowTileVertex>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                )?;
                frames.push(FrameSync {
                    cmd,
                    image_available: device.create_semaphore(&sem_info, None).unwrap(),
                    in_flight: device.create_fence(&fence_info, None).unwrap(),
                    inst_buf,
                    hud_buf,
                    bone_buf,
                    fx_buf,
                    shadow_atlas,
                    shadow_buf,
                    egui_vb,
                    egui_ib,
                    egui_calls: Vec::with_capacity(64),
                    egui_gen: 0,
                    egui_extent: (0, 0),
                    vgui_vb,
                    vgui_ib,
                    vgui_calls: Vec::with_capacity(128),
                    vgui_screen: [1.0, 1.0],
                    vgui_gen: 0,
                    vgui_extent: (0, 0),
                    atlas_stage_buf,
                    atlas_copies: Vec::with_capacity(32),
                    glow_tile_vb,
                    glow_tile_vert_count: 0,
                });
            }
            // Transition per-frame shadow atlases into `SHADER_READ_ONLY_OPTIMAL` so bound
            // descriptors are always in a valid layout even on frames with 0 active shadows.
            one_shot(&device, cmd_pool, queue, |cmd| {
                let bars: Vec<vk::ImageMemoryBarrier2> = frames
                    .iter()
                    .map(|f| {
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                            .src_access_mask(vk::AccessFlags2::NONE)
                            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                            .old_layout(vk::ImageLayout::UNDEFINED)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image(f.shadow_atlas.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                    })
                    .collect();
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&bars),
                );
            })?;

            // Upload ALL static world buffers + unit cube + lightmap + 3D LUT + bindless textures
            // + cubemaps + initial class/demo models in ONE slab-allocated, single-submit transfer!
            let (box_verts, box_indices) = build_unit_box();
            let scene_ubo = create_dynamic_mapped_buffer(
                &device,
                &mem_props,
                SCENE_UBO_STRIDE * (SCENE_UBO_SLOTS_PER_FRAME as u64) * (FRAMES_IN_FLIGHT as u64),
                vk::BufferUsageFlags::UNIFORM_BUFFER,
            )?;
            let fallback_empty_pack;
            let init_pack: &ClassModelPack = match initial_models {
                Some(p) if p.has_models() => p,
                _ => {
                    fallback_empty_pack = ClassModelPack::empty();
                    &fallback_empty_pack
                }
            };
            crate::prof::mark("vk.init.frames_and_barriers", t_vk_fr);
            crate::prof::mark("vk.init_device_swapchain", t_vk_init);
            let t_vk_up = std::time::Instant::now();
            let uploaded = upload_world_and_models_batched(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                None,
                bsp,
                Some((&box_verts, &box_indices)),
                Some(init_pack),
                rt_caps.supported,
            )?;
            crate::prof::mark("vk.upload_world_and_models", t_vk_up);
            let t_vk_pipe = std::time::Instant::now();
            let world_vb = uploaded.world_vb;
            let world_ib = uploaded.world_ib;
            let (box_vb, box_ib) = uploaded.box_bufs.unwrap();
            let lightmap_img = uploaded.lightmap_img;
            let world_textures = uploaded.world_textures;
            let world_cubemaps = uploaded.world_cubemaps;
            let color_lut_img = uploaded.color_lut_img;
            let world_tex_slabs = uploaded.world_tex_slabs;
            let world_misc_slabs = uploaded.world_misc_slabs;
            let (char_geo, char_textures, char_image_slabs) = uploaded.models.unwrap();
            let char_vb = char_geo.vb;
            let char_ib = char_geo.ib;
            let char_mat_buf = char_geo.mat_buf;
            let char_vb_cap = char_geo.vb_cap;
            let char_ib_cap = char_geo.ib_cap;
            let char_mat_cap = char_geo.mat_cap;
            let resident_base_vb_bytes = char_geo.base_vb_bytes;
            let resident_base_ib_bytes = char_geo.base_ib_bytes;
            let resident_base_mat_bytes = char_geo.base_mat_bytes;
            let resident_base_geo_fp = char_geo.base_geo_fp;
            let (
                char_cubemaps,
                char_cubemap_slabs,
                invuln_overlay_normal_img,
                invuln_overlay_tint_img,
                invuln_overlay_slabs,
            ) = upload_char_extras(&device, &mem_props, cmd_pool, queue, None, init_pack)?;
            let invuln_extras_loaded =
                init_pack.cubemaps.len() > 1 || init_pack.invuln_overlay_normal.is_some();

            // Samplers (full mipmap chain LOD_CLAMP_NONE + 16x anisotropic filtering for high-settings TF2!)
            let aniso = phys_features.sampler_anisotropy == vk::TRUE;
            let world_sampler = device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                        .address_mode_u(vk::SamplerAddressMode::REPEAT)
                        .address_mode_v(vk::SamplerAddressMode::REPEAT)
                        .address_mode_w(vk::SamplerAddressMode::REPEAT)
                        .anisotropy_enable(aniso)
                        .max_anisotropy(if aniso { 16.0 } else { 1.0 })
                        .min_lod(0.0)
                        .max_lod(vk::LOD_CLAMP_NONE),
                    None,
                )
                .map_err(|e| format!("world sampler: {e}"))?;

            let lm_sampler = device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .min_lod(0.0)
                        .max_lod(vk::LOD_CLAMP_NONE),
                    None,
                )
                .map_err(|e| format!("lm sampler: {e}"))?;

            let depth_nearest_sampler = device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::NEAREST)
                        .min_filter(vk::Filter::NEAREST)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                    None,
                )
                .map_err(|e| format!("depth nearest sampler: {e}"))?;

            // Bindless Descriptor Set Layout (Set 0: sampler, lightmap, texture2D[4096], SceneUBO, clampSampler, textureCube[128])
            let fc_stages = vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(fc_stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(fc_stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(MAX_BINDLESS_TEXTURES)
                    .stage_flags(fc_stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(1)
                    .stage_flags(
                        vk::ShaderStageFlags::VERTEX
                            | vk::ShaderStageFlags::FRAGMENT
                            | vk::ShaderStageFlags::COMPUTE,
                    ),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(4)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(fc_stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(5)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(MAX_BINDLESS_CUBEMAPS)
                    .stage_flags(fc_stages),
            ];
            let binding_flags = [
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::PARTIALLY_BOUND,
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::PARTIALLY_BOUND,
            ];
            let mut ext_flags =
                vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
            let desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .bindings(&bindings)
                        .push_next(&mut ext_flags),
                    None,
                )
                .map_err(|e| format!("descriptor set layout: {e}"))?;

            // Allocate Set 0 descriptor pairs (active + standby/LRU map slots + deferred retirement)!
            // Each pair has [0] = world + sky3d + models + viewmodel textures, [1] = persistent FX bank.
            let total_world_sets = (TOTAL_WORLD_DESC_PAIRS * 2) as u32;
            let pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLER)
                    .descriptor_count(total_world_sets * 2),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(total_world_sets),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(((MAX_BINDLESS_TEXTURES + MAX_BINDLESS_CUBEMAPS) as u32) * total_world_sets),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(total_world_sets),
            ];
            let desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(total_world_sets)
                        .pool_sizes(&pool_sizes),
                    None,
                )
                .map_err(|e| format!("descriptor pool: {e}"))?;

            let set_layouts_all = vec![desc_layout; total_world_sets as usize];
            let desc_sets = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&set_layouts_all),
                )
                .map_err(|e| format!("alloc descriptor sets: {e}"))?;
            let desc_set = desc_sets[0];
            let fx_desc_set = desc_sets[1];
            let mut free_world_desc_pairs: Vec<(vk::DescriptorSet, vk::DescriptorSet)> =
                Vec::with_capacity(TOTAL_WORLD_DESC_PAIRS - 1);
            for pi in 1..TOTAL_WORLD_DESC_PAIRS {
                free_world_desc_pairs.push((desc_sets[pi * 2], desc_sets[pi * 2 + 1]));
            }

            // Write descriptors for world and FX bindless sets
            let sampler_info = [vk::DescriptorImageInfo::default().sampler(world_sampler)];
            let clamp_sampler_info = [vk::DescriptorImageInfo::default().sampler(lm_sampler)];
            let lm_info = [vk::DescriptorImageInfo::default()
                .sampler(lm_sampler)
                .image_view(lightmap_img.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let tex_infos: Vec<vk::DescriptorImageInfo> = world_textures
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let cube_infos: Vec<vk::DescriptorImageInfo> = world_cubemaps
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let ubo_dyn_info = [vk::DescriptorBufferInfo::default()
                .buffer(scene_ubo.buffer)
                .offset(0)
                .range((size_of::<SceneUniforms>() + size_of::<GpuWorldStyle>()) as u64)];

            for ds in [desc_set, fx_desc_set] {
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&sampler_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&lm_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&tex_infos),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                        .buffer_info(&ubo_dyn_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&clamp_sampler_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&cube_infos),
                ];
                device.update_descriptor_sets(&writes, &[]);
            }

            // Dynamic TF2 class/weapon/prop/building model descriptors (Set 1: binding 0 = textures, binding 1 = bone SSBO, binding 2 = material SSBO)
            let char_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(MAX_CHAR_TEXTURES as u32)
                    .stage_flags(fc_stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(fc_stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(MAX_CHAR_CUBEMAPS as u32)
                    .stage_flags(fc_stages),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            let char_bflags = [
                vk::DescriptorBindingFlags::PARTIALLY_BOUND,
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::PARTIALLY_BOUND,
                vk::DescriptorBindingFlags::empty(),
            ];
            let mut char_ext = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default()
                .binding_flags(&char_bflags);
            let char_desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .bindings(&char_bindings)
                        .push_next(&mut char_ext),
                    None,
                )
                .map_err(|e| format!("char desc layout: {e}"))?;
            let total_char_sets = TOTAL_CHAR_DESC_GROUPS * FRAMES_IN_FLIGHT;
            let char_pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(((MAX_CHAR_TEXTURES + MAX_CHAR_CUBEMAPS) * total_char_sets) as u32),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count((total_char_sets * 2) as u32),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(total_char_sets as u32),
            ];
            let char_desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(total_char_sets as u32)
                        .pool_sizes(&char_pool_sizes),
                    None,
                )
                .map_err(|e| format!("char desc pool: {e}"))?;
            let char_layouts = vec![char_desc_layout; total_char_sets];
            let all_char_desc_sets = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(char_desc_pool)
                        .set_layouts(&char_layouts),
                )
                .map_err(|e| format!("alloc char desc sets: {e}"))?;
            let char_desc_sets = all_char_desc_sets[..FRAMES_IN_FLIGHT].to_vec();
            let mut free_char_desc_groups: Vec<Vec<vk::DescriptorSet>> =
                Vec::with_capacity(TOTAL_CHAR_DESC_GROUPS - 1);
            for gi in 1..TOTAL_CHAR_DESC_GROUPS {
                let s = gi * FRAMES_IN_FLIGHT;
                free_char_desc_groups.push(all_char_desc_sets[s..s + FRAMES_IN_FLIGHT].to_vec());
            }
            let char_tex_infos: Vec<vk::DescriptorImageInfo> = char_textures
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let char_cm_infos: Vec<vk::DescriptorImageInfo> = char_cubemaps
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let char_mat_info = [vk::DescriptorBufferInfo::default()
                .buffer(char_mat_buf.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let refract_bg_info = [vk::DescriptorImageInfo::default()
                .sampler(lm_sampler)
                .image_view(refract_bg_image.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            for (fi, &cds) in char_desc_sets.iter().enumerate() {
                let bone_info = [vk::DescriptorBufferInfo::default()
                    .buffer(frames[fi].bone_buf.buffer)
                    .offset(0)
                    .range((MAX_BONE_MATRICES * size_of::<[[f32; 4]; 3]>()) as u64)];
                device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&char_tex_infos),
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&bone_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&char_mat_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(3)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&char_cm_infos),
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(4)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&refract_bg_info),
                    ],
                    &[],
                );
            }

            // Per-player hardware depth shadow atlas sampler + descriptors (`sampler2DShadow` + SSBO)
            let shadow_sampler = device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .compare_enable(true)
                        .compare_op(vk::CompareOp::LESS_OR_EQUAL),
                    None,
                )
                .map_err(|e| format!("shadow sampler: {e}"))?;
            let shadow_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            let shadow_desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&shadow_bindings),
                    None,
                )
                .map_err(|e| format!("shadow desc layout: {e}"))?;
            let shadow_pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(FRAMES_IN_FLIGHT as u32),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(FRAMES_IN_FLIGHT as u32),
            ];
            let shadow_desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(FRAMES_IN_FLIGHT as u32)
                        .pool_sizes(&shadow_pool_sizes),
                    None,
                )
                .map_err(|e| format!("shadow desc pool: {e}"))?;
            let shadow_layouts = vec![shadow_desc_layout; FRAMES_IN_FLIGHT];
            let shadow_desc_sets = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(shadow_desc_pool)
                        .set_layouts(&shadow_layouts),
                )
                .map_err(|e| format!("alloc shadow desc sets: {e}"))?;
            for (fi, &sds) in shadow_desc_sets.iter().enumerate() {
                let atlas_info = [vk::DescriptorImageInfo::default()
                    .sampler(shadow_sampler)
                    .image_view(frames[fi].shadow_atlas.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                let sbuf_info = [vk::DescriptorBufferInfo::default()
                    .buffer(frames[fi].shadow_buf.buffer)
                    .offset(0)
                    .range(size_of::<ShadowBufferData>() as u64)];
                device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default()
                            .dst_set(sds)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&atlas_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(sds)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&sbuf_info),
                    ],
                    &[],
                );
            }
            let (shadow_pipe_layout, shadow_pipeline) =
                create_shadow_pipeline(&device, char_desc_layout, shadow_format)?;

            // 3D HDR MSAA scene pipelines (`hdr_format` + `D32_SFLOAT` + `msaa_samples`)
            let (
                world_pipe_layout,
                world_pipeline,
                world_brush_fast_pipeline,
                world_nocull_pipeline,
                world_translucent_pipeline,
                world_sub_opaque_pipeline,
                world_sub_nocull_pipeline,
                world_sub_translucent_pipeline,
            ) = create_world_pipelines(&device, desc_layout, shadow_desc_layout, hdr_format, msaa_samples)?;
            let (
                world_custom_pipeline,
                world_custom_brush_fast_pipeline,
                world_custom_nocull_pipeline,
                world_custom_translucent_pipeline,
                world_custom_sub_opaque_pipeline,
                world_custom_sub_nocull_pipeline,
                world_custom_sub_translucent_pipeline,
            ) = create_world_custom_pipelines(&device, world_pipe_layout, hdr_format, msaa_samples)?;
            let (sky_bg_pipe_layout, sky_bg_pipeline, sky_bg_custom_pipeline) =
                create_sky_bg_pipeline(&device, desc_layout, hdr_format, msaa_samples)?;
            let (
                model_pipe_layout,
                model_pipeline,
                model_fast_pipeline,
                model_vm_fast_pipeline,
                model_nocull_pipeline,
                model_cloak_opt,
                model_translucent_pipeline,
                model_additive_pipeline,
                model_mod2x_pipeline,
            ) = create_model_pipelines(
                &device,
                desc_layout,
                char_desc_layout,
                shadow_desc_layout,
                hdr_format,
                msaa_samples,
                true,
                false,
            )?;
            let model_cloak_pipeline = model_cloak_opt.unwrap();
            let (
                model_custom_pipeline,
                model_custom_fast_pipeline,
                model_custom_vm_fast_pipeline,
                model_custom_nocull_pipeline,
                model_custom_cloak_pipeline,
                model_custom_translucent_pipeline,
                model_custom_additive_pipeline,
                model_custom_mod2x_pipeline,
            ) = create_model_custom_pipelines(&device, model_pipe_layout, hdr_format, msaa_samples)?;
            let (
                portrait_model_pipe_layout,
                portrait_model_pipeline,
                portrait_model_fast_pipeline,
                _,
                portrait_model_nocull_pipeline,
                _,
                portrait_model_translucent_pipeline,
                portrait_model_additive_pipeline,
                portrait_model_mod2x_pipeline,
            ) = create_model_pipelines(
                &device,
                desc_layout,
                char_desc_layout,
                shadow_desc_layout,
                HDR_FALLBACK_FORMAT,
                msaa_samples,
                false,
                true,
            )?;
            let portrait_ext = vk::Extent2D {
                width: PORTRAIT_W,
                height: PORTRAIT_H,
            };
            let portrait_msaa_image = if msaa_samples != vk::SampleCountFlags::TYPE_1 {
                Some(create_color_target_image(
                    &device,
                    &mem_props,
                    portrait_ext,
                    HDR_FALLBACK_FORMAT,
                    msaa_samples,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
                )?)
            } else {
                None
            };
            let portrait_resolve_image = create_color_target_image(
                &device,
                &mem_props,
                portrait_ext,
                HDR_FALLBACK_FORMAT,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            )?;
            let portrait_depth_image =
                create_depth_image(&device, &mem_props, portrait_ext, msaa_samples)?;
            let (fx_pipe_layout, fx_pipeline, fx_custom_pipeline) =
                create_fx_pipeline(&device, desc_layout, hdr_format, msaa_samples)?;
            let (entity_pipe_layout, entity_pipeline) =
                create_entity_pipeline(&device, hdr_format, msaa_samples)?;

            // Post-processing HDR Bloom + Kawase Pyramid + Half-Res GTAO + Tonemap + 3D LUTs + User GLSL
            let post_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(5)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(6)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(7)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(8)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(9)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(10)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(11)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(12)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let post_desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&post_bindings),
                    None,
                )
                .map_err(|e| format!("post desc layout: {e}"))?;
            let post_pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(POST_DESC_SET_COUNT * 9),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(POST_DESC_SET_COUNT),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(POST_DESC_SET_COUNT * 2),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(POST_DESC_SET_COUNT),
            ];
            let post_desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(POST_DESC_SET_COUNT)
                        .pool_sizes(&post_pool_sizes),
                    None,
                )
                .map_err(|e| format!("post desc pool: {e}"))?;
            let exposure_buf = create_dynamic_mapped_buffer(
                &device,
                &mem_props,
                16,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            let init_exp = [bsp.env.tonemap_exposure, 0.0f32, 0.0, 0.0];
            std::ptr::copy_nonoverlapping(
                init_exp.as_ptr() as *const u8,
                exposure_buf.mapped,
                16,
            );
            let post_style_ubo = create_dynamic_mapped_buffer(
                &device,
                &mem_props,
                POST_STYLE_STRIDE * (FRAMES_IN_FLIGHT as u64),
                vk::BufferUsageFlags::UNIFORM_BUFFER,
            )?;
            std::ptr::write_bytes(
                post_style_ubo.mapped,
                0,
                (POST_STYLE_STRIDE as usize) * FRAMES_IN_FLIGHT,
            );
            let post_layouts = [post_desc_layout; POST_DESC_SET_COUNT as usize];
            let post_alloc = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(post_desc_pool)
                        .set_layouts(&post_layouts),
                )
                .map_err(|e| format!("alloc post desc sets: {e}"))?;
            let post_sets = PostDescSets {
                extract: post_alloc[0],
                blur_h: post_alloc[1],
                blur_v: post_alloc[2],
                composite: [post_alloc[3], post_alloc[20]],
                kawase_down: [
                    post_alloc[4],
                    post_alloc[5],
                    post_alloc[6],
                    post_alloc[7],
                    post_alloc[8],
                ],
                kawase_up: [post_alloc[9], post_alloc[10], post_alloc[11], post_alloc[12]],
                composite_kawase: [post_alloc[13], post_alloc[21]],
                exposure_kawase: post_alloc[14],
                gtao: post_alloc[15],
                gtao_blur_h: post_alloc[16],
                gtao_blur_v: post_alloc[17],
                rt_gi_blur_h: post_alloc[18],
                rt_gi_blur_v: post_alloc[19],
            };
            let post_lut_views = [color_lut_img.view; FRAMES_IN_FLIGHT];
            let total_dev_vram: u64 = (0..mem_props.memory_heap_count)
                .map(|i| mem_props.memory_heaps[i as usize])
                .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .map(|h| h.size)
                .sum();
            let slot_vram_budget =
                (total_dev_vram * 4 / 10).clamp(1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024);
            update_post_descriptors(
                &device,
                lm_sampler,
                depth_nearest_sampler,
                &hdr_resolve_image,
                &bloom_a_image,
                &bloom_b_image,
                &depth_resolve_image,
                &ao_a_image,
                &ao_b_image,
                &rt_gi_a_image,
                &rt_gi_b_image,
                &kawase_down,
                &kawase_up,
                &color_lut_img,
                &custom_lut_img,
                &invuln_overlay_normal_img,
                &invuln_overlay_tint_img,
                &exposure_buf,
                &post_style_ubo,
                &post_sets,
            );
            let post_pipes = create_post_pipelines(&device, post_desc_layout, hdr_format, swapchain_format)?;
            let post_pipe_layout = post_pipes.layout;
            let bloom_extract_pipeline = post_pipes.bloom_extract;
            let bloom_extract_custom_pipeline = post_pipes.bloom_extract_custom;
            let bloom_blur_h_pipeline = post_pipes.bloom_blur_h;
            let bloom_blur_v_pipeline = post_pipes.bloom_blur_v;
            let kawase_extract_pipeline = post_pipes.kawase_extract;
            let kawase_down_pipeline = post_pipes.kawase_down;
            let kawase_up_pipeline = post_pipes.kawase_up;
            let gtao_pipeline = post_pipes.gtao;
            let gtao_blur_h_pipeline = post_pipes.gtao_blur_h;
            let gtao_blur_v_pipeline = post_pipes.gtao_blur_v;
            let exposure_pipeline = post_pipes.exposure;
            let exposure_custom_pipeline = post_pipes.exposure_custom;
            let composite_pipeline = post_pipes.composite;
            let composite_custom_pipeline = post_pipes.composite_custom;
            let composite_fast_pipeline = post_pipes.composite_fast;
            let composite_fast_agx_pipeline = post_pipes.composite_fast_agx;
            let char_fast_idx = init_pack.char_fast_idx.clone();

            let (hud_pipe_layout, hud_pipeline) =
                create_hud_pipeline(&device, swapchain_format)?;

            // egui descriptor layout / pool / pipeline
            let egui_binding = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let egui_desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&egui_binding),
                    None,
                )
                .map_err(|e| format!("egui desc layout: {e}"))?;
            let egui_pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_EGUI_TEXTURES)];
            let egui_desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                        .max_sets(MAX_EGUI_TEXTURES)
                        .pool_sizes(&egui_pool_sizes),
                    None,
                )
                .map_err(|e| format!("egui desc pool: {e}"))?;
            let (egui_pipe_layout, egui_pipeline) =
                create_egui_pipeline(&device, egui_desc_layout, swapchain_format)?;

            // Native VGUI2 HUD descriptor pool, crisp nearest sampler (for glyphs), & 3 blend pipelines
            let vgui_pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_VGUI_TEXTURES + 2)];
            let vgui_desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                        .max_sets(MAX_VGUI_TEXTURES + 2)
                        .pool_sizes(&vgui_pool_sizes),
                    None,
                )
                .map_err(|e| format!("vgui desc pool: {e}"))?;
            let portrait_desc_set = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(vgui_desc_pool)
                        .set_layouts(std::slice::from_ref(&egui_desc_layout)),
                )
                .map_err(|e| format!("portrait desc set: {e}"))?[0];
            let port_img_info = [vk::DescriptorImageInfo::default()
                .sampler(lm_sampler)
                .image_view(portrait_resolve_image.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let port_write = [vk::WriteDescriptorSet::default()
                .dst_set(portrait_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&port_img_info)];
            device.update_descriptor_sets(&port_write, &[]);

            // Valve TF2 entity outline glow target (4x MSAA -> `R8G8B8A8_UNORM`) + depth-tested silhouette & halo pipelines
            let glow_mask_msaa_image = if msaa_samples != vk::SampleCountFlags::TYPE_1 {
                Some(create_color_target_image(
                    &device,
                    &mem_props,
                    swapchain_extent,
                    vk::Format::R8G8B8A8_UNORM,
                    msaa_samples,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
                )?)
            } else {
                None
            };
            let glow_mask_image = create_color_target_image(
                &device,
                &mem_props,
                swapchain_extent,
                vk::Format::R8G8B8A8_UNORM,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            )?;
            let glow_desc_set = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(vgui_desc_pool)
                        .set_layouts(std::slice::from_ref(&egui_desc_layout)),
                )
                .map_err(|e| format!("glow desc set: {e}"))?[0];
            let glow_img_info = [vk::DescriptorImageInfo::default()
                .sampler(lm_sampler)
                .image_view(glow_mask_image.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let glow_write = [vk::WriteDescriptorSet::default()
                .dst_set(glow_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&glow_img_info)];
            device.update_descriptor_sets(&glow_write, &[]);
            let (
                glow_mask_occ_pipeline,
                glow_mask_vis_pipeline,
                glow_mask_always_pipeline,
                glow_composite_pipe_layout,
                glow_composite_pipeline,
            ) = create_glow_pipelines(
                &device,
                model_pipe_layout,
                egui_desc_layout,
                msaa_samples,
                swapchain_format,
            )?;
            let vgui_nearest_sampler = device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::NEAREST)
                        .min_filter(vk::Filter::NEAREST)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                    None,
                )
                .map_err(|e| format!("vgui sampler: {e}"))?;
            let (
                vgui_pipe_layout,
                vgui_alpha_pipeline,
                vgui_additive_pipeline,
                vgui_multiply_pipeline,
            ) = create_vgui_pipelines(&device, egui_desc_layout, swapchain_format)?;
            crate::prof::mark("vk.descriptors_and_pipelines", t_vk_pipe);

            let gpu_prof = GpuProfiler::new(&instance, phys_device, &device);
            Ok(Self {
                _entry: entry,
                instance,
                surface_loader,
                surface,
                phys_device,
                mem_props,
                device,
                pipeline_cache,
                pipeline_cache_path,
                pipeline_cache_init_len,
                queue,
                gpu_name,
                swapchain_loader,
                swapchain,
                swapchain_format,
                swapchain_extent,
                swapchain_images,
                swapchain_views,
                render_finished_sems,
                hdr_format,
                msaa_samples,
                hdr_msaa_image,
                hdr_resolve_image,
                refract_bg_image,
                bloom_a_image,
                bloom_b_image,
                bloom_extent,
                depth_image,
                depth_resolve_image,
                depth_nearest_sampler,
                ao_a_image,
                ao_b_image,
                rt_gi_a_image,
                rt_gi_b_image,
                ao_extent,
                kawase_down,
                kawase_up,
                kawase_extents,
                custom_lut_img,
                has_custom_lut: false,
                vsync,
                rt_caps,
                rt_ctx: None,
                rt_pipes: None,
                rt_init_failed: false,
                post_desc_layout,
                post_desc_pool,
                post_sets,
                post_lut_views,
                post_pipe_layout,
                bloom_extract_pipeline,
                bloom_extract_custom_pipeline,
                bloom_blur_h_pipeline,
                bloom_blur_v_pipeline,
                kawase_extract_pipeline,
                kawase_down_pipeline,
                kawase_up_pipeline,
                gtao_pipeline,
                gtao_blur_h_pipeline,
                gtao_blur_v_pipeline,
                exposure_pipeline,
                exposure_custom_pipeline,
                composite_pipeline,
                composite_custom_pipeline,
                composite_fast_pipeline,
                composite_fast_agx_pipeline,
                user_post_pipeline: None,
                exposure_buf,
                post_style_ubo,
                last_exposure_time: -1.0,
                exposure_reset_pending: true,
                cmd_pool,
                staging_ring: early_staging_ring,
                frames,
                frame_idx: 0,
                frame_serial: 0,
                has_rendered_frame: false,
                char_tex_streaming_active: false,
                world_tex_streaming_active: false,
                active_map_name: String::new(),
                active_world_vram_bytes: 0,
                active_demo_cache_fp: 0,
                active_demo_vram_bytes: 0,
                slot_vram_budget,
                free_world_desc_pairs,
                free_char_desc_groups,
                cached_world_slots: Vec::with_capacity(MAX_CACHED_WORLD_SLOTS),
                cached_demo_slots: Vec::with_capacity(MAX_CACHED_DEMO_SLOTS),
                retired_world_slots: Vec::new(),
                retired_demo_slots: Vec::new(),
                pending_standby_world: None,
                pending_standby_demo: None,
                world_vb,
                world_ib,
                world_vertex_count: bsp.vertices.len() as u32,
                world_index_count: bsp.indices.len() as u32,
                stages: bsp.stages.clone(),
                stage_chunks: bsp.stage_chunks.clone(),
                sky3d: bsp.sky3d,
                sky3d_chunks: bsp.sky3d_chunks.clone(),
                sky_camera: bsp.sky_camera,
                submodels: bsp.submodels.clone(),
                bsp_tree: Arc::clone(&bsp.bsp_tree),
                last_stage: 0,
                cached_pvs_cluster: -1,
                cached_pvs_bits: Vec::new(),
                cached_probe_cam_pos: [0; 3],
                cached_probe_valid: false,
                cached_probes: [[0.0; 4]; 16],
                cached_probes_len: 0,
                cached_cam_cubemap: 0,
                model_pass_idx: std::array::from_fn(|_| Vec::with_capacity(64)),
                visible_glow_idx: Vec::with_capacity(64),
                visible_submodels: Vec::with_capacity(32),
                pending_atlas_copies: Vec::with_capacity(32),
                bsp_env: bsp.env,
                scene_ubo,
                box_vb,
                box_ib,
                world_sampler,
                lm_sampler,
                lightmap_img,
                world_textures,
                world_cubemaps,
                color_lut_img,
                world_tex_slabs,
                world_misc_slabs,
                staged_world_textures: Vec::new(),
                staged_world_tex_slabs: Vec::new(),
                desc_layout,
                desc_pool,
                desc_set,
                fx_desc_set,
                fx_textures: Vec::new(),
                fx_tex_slabs: Vec::new(),
                has_fx_bank_textures: false,
                fx_legacy_ids: [0; 6],
                world_pipe_layout,
                world_pipeline,
                world_brush_fast_pipeline,
                world_nocull_pipeline,
                world_translucent_pipeline,
                world_sub_opaque_pipeline,
                world_sub_nocull_pipeline,
                world_sub_translucent_pipeline,
                world_custom_pipeline,
                world_custom_brush_fast_pipeline,
                world_custom_nocull_pipeline,
                world_custom_translucent_pipeline,
                world_custom_sub_opaque_pipeline,
                world_custom_sub_nocull_pipeline,
                world_custom_sub_translucent_pipeline,
                sky_bg_pipe_layout,
                sky_bg_pipeline,
                sky_bg_custom_pipeline,
                fx_pipe_layout,
                fx_pipeline,
                fx_custom_pipeline,
                entity_pipe_layout,
                entity_pipeline,
                hud_pipe_layout,
                hud_pipeline,
                char_vb,
                char_ib,
                char_mat_buf,
                char_vb_cap,
                char_ib_cap,
                char_mat_cap,
                resident_base_vb_bytes,
                resident_base_ib_bytes,
                resident_base_mat_bytes,
                resident_base_geo_fp,
                char_textures,
                char_image_slabs,
                base_char_tex_count: 0,
                base_char_slab_count: 0,
                staged_char_base_textures: Vec::new(),
                staged_char_base_slabs: Vec::new(),
                staged_char_textures: Vec::new(),
                staged_char_tex_slabs: Vec::new(),
                char_cubemaps,
                char_cubemap_slabs,
                invuln_overlay_normal_img,
                invuln_overlay_tint_img,
                invuln_overlay_slabs,
                invuln_extras_loaded,
                char_desc_layout,
                char_desc_pool,
                char_desc_sets,
                model_pipe_layout,
                model_pipeline,
                model_fast_pipeline,
                model_vm_fast_pipeline,
                model_nocull_pipeline,
                model_cloak_pipeline,
                model_translucent_pipeline,
                model_additive_pipeline,
                model_mod2x_pipeline,
                model_custom_pipeline,
                model_custom_fast_pipeline,
                model_custom_vm_fast_pipeline,
                model_custom_nocull_pipeline,
                model_custom_cloak_pipeline,
                model_custom_translucent_pipeline,
                model_custom_additive_pipeline,
                model_custom_mod2x_pipeline,
                char_fast_idx,
                class_meshes: init_pack.class_meshes,
                rocket_mesh: init_pack.rocket_mesh,
                burn_detail_tex_id: init_pack.burn_detail_tex_id,
                burn_detail_meta: init_pack.burn_detail_meta,
                shadow_sampler,
                shadow_desc_layout,
                shadow_desc_pool,
                shadow_desc_sets,
                shadow_pipe_layout,
                shadow_pipeline,
                shadow_cands: Vec::with_capacity(64),
                active_shadows: Vec::with_capacity(MAX_PLAYER_SHADOWS),
                model_shadow_slot: Vec::with_capacity(128),
                egui_desc_layout,
                egui_desc_pool,
                egui_pipe_layout,
                egui_pipeline,
                egui_textures: HashMap::new(),
                vgui_desc_pool,
                vgui_pipe_layout,
                vgui_alpha_pipeline,
                vgui_additive_pipeline,
                vgui_multiply_pipeline,
                vgui_nearest_sampler,
                vgui_textures: HashMap::new(),
                portrait_msaa_image,
                portrait_resolve_image,
                portrait_depth_image,
                portrait_desc_set,
                portrait_model_pipe_layout,
                portrait_model_pipeline,
                portrait_model_fast_pipeline,
                portrait_model_nocull_pipeline,
                portrait_model_translucent_pipeline,
                portrait_model_additive_pipeline,
                portrait_model_mod2x_pipeline,
                portrait_cache_hash: 0,
                portrait_cache_valid: false,
                portrait_cache_sync_left: 0,
                glow_mask_msaa_image,
                glow_mask_image,
                glow_desc_set,
                glow_mask_occ_pipeline,
                glow_mask_vis_pipeline,
                glow_mask_always_pipeline,
                glow_composite_pipe_layout,
                glow_composite_pipeline,
                gpu_prof,
            })
        }
    }

    pub fn gpu_name(&self) -> &str {
        &self.gpu_name
    }

    pub fn extent(&self) -> (u32, u32) {
        (self.swapchain_extent.width, self.swapchain_extent.height)
    }

    pub fn vsync(&self) -> bool {
        self.vsync
    }

    pub fn set_vsync(&mut self, vsync: bool) {
        if self.vsync != vsync {
            self.vsync = vsync;
            let (w, h) = self.extent();
            let _ = self.recreate_swapchain(w, h);
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            let _ = self.recreate_swapchain(width, height);
        }
    }

    pub fn has_user_post_shader(&self) -> bool {
        self.user_post_pipeline.is_some()
    }

    /// Hot-swap a 32x32x32 RGBA8 3D LUT (parsed from `.cube` or `.raw`) into `u_custom_lut`,
    /// or pass `None` to reset to identity and disable custom LUT blending.
    pub fn set_custom_lut(&mut self, rgba32: Option<&[u8]>) -> Result<(), String> {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(bytes) = rgba32 {
                if bytes.len() != 32 * 32 * 32 * 4 {
                    return Err(format!("expected 131072 LUT bytes, got {}", bytes.len()));
                }
                upload_lut3d_rgba32(
                    &self.device,
                    &self.mem_props,
                    self.cmd_pool,
                    self.queue,
                    &self.custom_lut_img,
                    bytes,
                )?;
                self.has_custom_lut = true;
            } else {
                upload_lut3d_rgba32(
                    &self.device,
                    &self.mem_props,
                    self.cmd_pool,
                    self.queue,
                    &self.custom_lut_img,
                    &identity_lut32_rgba(),
                )?;
                self.has_custom_lut = false;
            }
            Ok(())
        }
    }

    /// Live hot-reload a user-compiled SPIR-V fragment shader for Pass 3 composite (or `None` to
    /// revert to the built-in `composite_custom.frag` pipeline). Keeps the previous pipeline alive
    /// if shader/pipeline creation fails!
    pub fn set_user_post_shader_spv(&mut self, spv: Option<&[u8]>) -> Result<(), String> {
        unsafe {
            let _ = self.device.device_wait_idle();
            let Some(bytes) = spv else {
                if let Some(old) = self.user_post_pipeline.take() {
                    self.device.destroy_pipeline(old, None);
                }
                return Ok(());
            };
            let vert = load_shader_module(
                &self.device,
                include_bytes!(concat!(env!("OUT_DIR"), "/post.vert.spv")),
            )?;
            let frag = match load_shader_module(&self.device, bytes) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_shader_module(vert, None);
                    return Err(e);
                }
            };
            let _pipe_cache_guard = PipelineCacheScope::enter(self.pipeline_cache);
            let new_pipe = build_graphics_pipeline_ex(
                &self.device,
                self.post_pipe_layout,
                vert,
                Some(frag),
                &[],
                &[],
                self.swapchain_format,
                vk::Format::UNDEFINED,
                vk::SampleCountFlags::TYPE_1,
                false,
                false,
                vk::CullModeFlags::NONE,
                vk::FrontFace::COUNTER_CLOCKWISE,
                BlendMode::None,
            );
            self.device.destroy_shader_module(vert, None);
            self.device.destroy_shader_module(frag, None);
            let pipe = new_pipe?;
            if let Some(old) = self.user_post_pipeline.replace(pipe) {
                self.device.destroy_pipeline(old, None);
            }
            Ok(())
        }
    }

    pub fn rt_supported(&self) -> bool {
        self.rt_caps.supported && !self.rt_init_failed
    }

    /// `(dynamic_triangles, tlas_instances)` from the most recent hardware RT frame.
    pub fn rt_stats(&self) -> (u32, u32) {
        self.rt_ctx
            .as_ref()
            .map(|rt| (rt.last_dyn_tris, rt.last_instances))
            .unwrap_or((0, 0))
    }

    /// `(accumulated_spp, target_spp)` for Phase 2 Path Tracing (`target_spp == 0` means unlimited).
    pub fn pt_stats(&self) -> (u32, u32) {
        self.rt_ctx
            .as_ref()
            .map(|rt| (rt.pt_accum_spp, rt.pt_target_spp))
            .unwrap_or((0, 0))
    }

    /// Manually reset the Phase 2 Path Tracing progressive accumulation buffer.
    pub fn reset_pt_accum(&mut self) {
        if let Some(ref mut rt) = self.rt_ctx {
            rt.reset_pt_accum();
        }
    }

    /// Lazily create `VkRtContext` (static world/submodel BLASes + per-frame dynamic BLAS/TLAS)
    /// and the Hybrid RT graphics pipelines the first time RT is enabled.
    fn ensure_rt_initialized(&mut self) -> bool {
        if self.rt_ctx.is_some() && self.rt_pipes.is_some() {
            return true;
        }
        if !self.rt_caps.supported || self.rt_init_failed {
            return false;
        }
        unsafe {
            let t0 = std::time::Instant::now();
            if self.has_rendered_frame {
                let _ = self.device.device_wait_idle();
            }
            let _pipe_cache_guard = PipelineCacheScope::enter(self.pipeline_cache);
            let bone_bufs = [self.frames[0].bone_buf.buffer, self.frames[1].bone_buf.buffer];
            match VkRtContext::new(
                &self.instance,
                &self.device,
                self.pipeline_cache,
                &self.mem_props,
                self.rt_caps,
                self.cmd_pool,
                self.queue,
                self.desc_layout,
                self.char_desc_layout,
                self.post_desc_layout,
                self.post_pipe_layout,
                self.lm_sampler,
                self.depth_nearest_sampler,
                self.hdr_format,
                self.msaa_samples,
                self.swapchain_extent,
                self.world_vb.buffer,
                self.world_ib.buffer,
                self.world_vertex_count,
                &self.stages,
                &self.submodels,
                &self.bsp_tree.world_lights,
                self.char_vb.buffer,
                self.char_ib.buffer,
                bone_bufs,
            ) {
                Ok(mut ctx) => {
                    match create_rt_graphics_pipelines(
                        &self.device,
                        self.desc_layout,
                        self.char_desc_layout,
                        self.shadow_desc_layout,
                        ctx.rt_desc_layout,
                        self.hdr_format,
                        self.msaa_samples,
                    ) {
                        Ok(pipes) => {
                            crate::prof::mark("vk.rt_lazy_init", t0);
                            self.rt_ctx = Some(ctx);
                            self.rt_pipes = Some(pipes);
                            true
                        }
                        Err(e) => {
                            eprintln!("demforge-view: RT pipeline init failed ({e}); disabling RT");
                            ctx.destroy(&self.device);
                            self.rt_init_failed = true;
                            false
                        }
                    }
                }
                Err(e) => {
                    eprintln!("demforge-view: RT context init failed ({e}); disabling RT");
                    self.rt_init_failed = true;
                    false
                }
            }
        }
    }

    fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<(), String> {
        unsafe {
            let _ = self.device.device_wait_idle();
            for &v in &self.swapchain_views {
                self.device.destroy_image_view(v, None);
            }
            destroy_image(&self.device, &self.depth_image);
            destroy_image(&self.device, &self.depth_resolve_image);
            if let Some(ref ms) = self.hdr_msaa_image {
                destroy_image(&self.device, ms);
            }
            destroy_image(&self.device, &self.hdr_resolve_image);
            destroy_image(&self.device, &self.refract_bg_image);
            destroy_image(&self.device, &self.bloom_a_image);
            destroy_image(&self.device, &self.bloom_b_image);
            destroy_image(&self.device, &self.ao_a_image);
            destroy_image(&self.device, &self.ao_b_image);
            destroy_image(&self.device, &self.rt_gi_a_image);
            destroy_image(&self.device, &self.rt_gi_b_image);
            for img in &self.kawase_down {
                destroy_image(&self.device, img);
            }
            for img in &self.kawase_up {
                destroy_image(&self.device, img);
            }
            if let Some(ref ms) = self.glow_mask_msaa_image {
                destroy_image(&self.device, ms);
            }
            destroy_image(&self.device, &self.glow_mask_image);

            let old = self.swapchain;
            let (sc, fmt, ext, imgs, views) = create_swapchain(
                &self.surface_loader,
                &self.swapchain_loader,
                self.phys_device,
                &self.device,
                self.surface,
                width.max(1),
                height.max(1),
                self.vsync,
                old,
            )?;
            self.swapchain_loader.destroy_swapchain(old, None);
            self.swapchain = sc;
            self.swapchain_format = fmt;
            self.swapchain_extent = ext;
            self.swapchain_images = imgs;
            self.swapchain_views = views;
            for sem in self.render_finished_sems.drain(..) {
                self.device.destroy_semaphore(sem, None);
            }
            for _ in 0..self.swapchain_images.len() {
                self.render_finished_sems.push(
                    self.device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                        .map_err(|e| format!("render_finished sem: {e}"))?,
                );
            }
            self.depth_image =
                create_depth_image(&self.device, &self.mem_props, ext, self.msaa_samples)?;
            self.depth_resolve_image =
                create_depth_resolve_image(&self.device, &self.mem_props, ext)?;
            let (ms_img, res_img, refr_img, ba_img, bb_img, b_ext) = create_hdr_targets(
                &self.device,
                &self.mem_props,
                ext,
                self.hdr_format,
                self.msaa_samples,
            )?;
            let (ao_a, ao_b, rt_gi_a, rt_gi_b, ao_ext, k_down, k_up, k_exts) =
                create_custom_post_targets(
                    &self.device,
                    &self.mem_props,
                    ext,
                    self.rt_caps.supported,
                )?;
            transition_custom_targets_to_read(
                &self.device,
                self.cmd_pool,
                self.queue,
                &self.depth_resolve_image,
                &ao_a,
                &ao_b,
                &rt_gi_a,
                &rt_gi_b,
                &k_down,
                &k_up,
            )?;
            self.hdr_msaa_image = ms_img;
            self.hdr_resolve_image = res_img;
            self.refract_bg_image = refr_img;
            self.bloom_a_image = ba_img;
            self.bloom_b_image = bb_img;
            self.bloom_extent = b_ext;
            self.ao_a_image = ao_a;
            self.ao_b_image = ao_b;
            self.rt_gi_a_image = rt_gi_a;
            self.rt_gi_b_image = rt_gi_b;
            self.ao_extent = ao_ext;
            self.kawase_down = k_down;
            self.kawase_up = k_up;
            self.kawase_extents = k_exts;
            let refract_bg_info = [vk::DescriptorImageInfo::default()
                .sampler(self.lm_sampler)
                .image_view(self.refract_bg_image.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            for &cds in &self.char_desc_sets {
                self.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(cds)
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&refract_bg_info)],
                    &[],
                );
            }
            for slot in &self.cached_demo_slots {
                for &cds in &slot.char_desc_sets {
                    self.device.update_descriptor_sets(
                        &[vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(4)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&refract_bg_info)],
                        &[],
                    );
                }
            }
            self.glow_mask_msaa_image = if self.msaa_samples != vk::SampleCountFlags::TYPE_1 {
                Some(create_color_target_image(
                    &self.device,
                    &self.mem_props,
                    ext,
                    vk::Format::R8G8B8A8_UNORM,
                    self.msaa_samples,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
                )?)
            } else {
                None
            };
            self.glow_mask_image = create_color_target_image(
                &self.device,
                &self.mem_props,
                ext,
                vk::Format::R8G8B8A8_UNORM,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            )?;
            let glow_img_info = [vk::DescriptorImageInfo::default()
                .sampler(self.lm_sampler)
                .image_view(self.glow_mask_image.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let glow_write = [vk::WriteDescriptorSet::default()
                .dst_set(self.glow_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&glow_img_info)];
            self.device.update_descriptor_sets(&glow_write, &[]);
            update_post_descriptors(
                &self.device,
                self.lm_sampler,
                self.depth_nearest_sampler,
                &self.hdr_resolve_image,
                &self.bloom_a_image,
                &self.bloom_b_image,
                &self.depth_resolve_image,
                &self.ao_a_image,
                &self.ao_b_image,
                &self.rt_gi_a_image,
                &self.rt_gi_b_image,
                &self.kawase_down,
                &self.kawase_up,
                &self.color_lut_img,
                &self.custom_lut_img,
                &self.invuln_overlay_normal_img,
                &self.invuln_overlay_tint_img,
                &self.exposure_buf,
                &self.post_style_ubo,
                &self.post_sets,
            );
            if let Some(ref mut rt) = self.rt_ctx {
                rt.resize_pt_targets(
                    &self.device,
                    &self.mem_props,
                    self.cmd_pool,
                    self.queue,
                    self.lm_sampler,
                    self.depth_nearest_sampler,
                    ext,
                )?;
            }
            Ok(())
        }
    }

    /// Ensure Uber cubemaps (`effects/invun_red`, `effects/cubemapper`) and POV invuln overlay
    /// textures are uploaded and bound to Set 1 binding 3 & post-processing bindings 3-4.
    unsafe fn sync_char_extras(&mut self, pack: &ClassModelPack) -> Result<(), String> {
        let pack_has_extras = pack.cubemaps.len() > 1 || pack.invuln_overlay_normal.is_some();
        if self.invuln_extras_loaded || !pack_has_extras {
            return Ok(());
        }
        unsafe {
            if self.has_rendered_frame {
                let _ = self.device.device_wait_idle();
            }
            for cm in &self.char_cubemaps {
                destroy_image(&self.device, cm);
            }
            self.char_cubemaps.clear();
            for mem in self.char_cubemap_slabs.drain(..) {
                self.device.free_memory(mem, None);
            }
            destroy_image(&self.device, &self.invuln_overlay_normal_img);
            destroy_image(&self.device, &self.invuln_overlay_tint_img);
            for mem in self.invuln_overlay_slabs.drain(..) {
                self.device.free_memory(mem, None);
            }
            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let (cubemaps, cm_slabs, ov_nrm, ov_tint, ov_slabs) = upload_char_extras(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                Some(ring),
                pack,
            )?;
            self.char_cubemaps = cubemaps;
            self.char_cubemap_slabs = cm_slabs;
            self.invuln_overlay_normal_img = ov_nrm;
            self.invuln_overlay_tint_img = ov_tint;
            self.invuln_overlay_slabs = ov_slabs;
            self.invuln_extras_loaded = true;

            let cm_infos: Vec<vk::DescriptorImageInfo> = self
                .char_cubemaps
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            for &cds in &self.char_desc_sets {
                self.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(cds)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&cm_infos)],
                    &[],
                );
            }
            for slot in &self.cached_demo_slots {
                for &cds in &slot.char_desc_sets {
                    self.device.update_descriptor_sets(
                        &[vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(3)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&cm_infos)],
                        &[],
                    );
                }
            }
            update_post_descriptors(
                &self.device,
                self.lm_sampler,
                self.depth_nearest_sampler,
                &self.hdr_resolve_image,
                &self.bloom_a_image,
                &self.bloom_b_image,
                &self.depth_resolve_image,
                &self.ao_a_image,
                &self.ao_b_image,
                &self.rt_gi_a_image,
                &self.rt_gi_b_image,
                &self.kawase_down,
                &self.kawase_up,
                &self.color_lut_img,
                &self.custom_lut_img,
                &self.invuln_overlay_normal_img,
                &self.invuln_overlay_tint_img,
                &self.exposure_buf,
                &self.post_style_ubo,
                &self.post_sets,
            );
            Ok(())
        }
    }

    /// Clear cached base character textures (call when the user switches `tf_dir` in Inspector).
    pub fn reset_base_char_cache(&mut self) {
        self.base_char_tex_count = 0;
        self.base_char_slab_count = 0;
    }

    /// True if the immutable `BaseModelCache` textures are already resident in VRAM.
    #[inline]
    pub fn has_resident_base_char_textures(&self, base_tex_count: usize) -> bool {
        base_tex_count > 0
            && self.base_char_tex_count == base_tex_count
            && self.char_textures.len() >= base_tex_count
            && self.char_image_slabs.len() >= self.base_char_slab_count
    }

    /// Number of immutable `BaseModelCache` textures currently resident in VRAM (`0` if none).
    #[inline]
    pub fn resident_base_char_tex_count(&self) -> usize {
        if self.base_char_tex_count > 0
            && self.char_textures.len() >= self.base_char_tex_count
            && self.char_image_slabs.len() >= self.base_char_slab_count
        {
            self.base_char_tex_count
        } else {
            0
        }
    }

    /// Check whether `char_vb`/`char_ib`/`char_mat_buf` already hold this pack's immutable
    /// `BaseModelCache` geometry in persistently-mapped ReBAR VRAM with enough capacity for
    /// the new demo's delta tail (zero buffer realloc, zero 60 MiB base re-upload!).
    fn check_resident_char_geo(&self, pack: &ClassModelPack) -> Option<ResidentCharGeo> {
        if pack.base_geo_fp == 0
            || self.resident_base_geo_fp != pack.base_geo_fp
            || self.char_vb.mapped.is_null()
            || self.char_ib.mapped.is_null()
            || self.char_mat_buf.mapped.is_null()
        {
            return None;
        }
        let base_vb = std::mem::size_of_val(pack.base_vertices.as_slice());
        let base_ib = std::mem::size_of_val(pack.base_indices.as_slice());
        let base_mat = std::mem::size_of_val(pack.base_materials.as_slice());
        if base_vb == 0
            || base_vb != self.resident_base_vb_bytes
            || base_ib != self.resident_base_ib_bytes
            || base_mat != self.resident_base_mat_bytes
        {
            return None;
        }
        let total_vb = (base_vb + std::mem::size_of_val(pack.vertices.as_slice())) as u64;
        let total_ib = (base_ib + std::mem::size_of_val(pack.indices.as_slice())) as u64;
        let total_mat = (base_mat + std::mem::size_of_val(pack.materials.as_slice())) as u64;
        if total_vb > self.char_vb_cap
            || total_ib > self.char_ib_cap
            || total_mat > self.char_mat_cap
        {
            return None;
        }
        Some(ResidentCharGeo {
            vb_mapped: self.char_vb.mapped,
            ib_mapped: self.char_ib.mapped,
            mat_mapped: self.char_mat_buf.mapped,
            base_vb_bytes: base_vb,
            base_ib_bytes: base_ib,
            base_mat_bytes: base_mat,
        })
    }

    /// Upload the 9 RED/BLU TF2 mercenary class models + rocket once (persists across map swaps).
    /// When `BaseModelCache` textures & geometry are already resident in VRAM for this `tf_dir`,
    /// preserves BOTH `char_textures[0..base_char_tex_count]` (161+ MiB!) AND base geometry
    /// `[0..resident_base_*]` (50+ MiB!) in-place, uploading ONLY demo-specific delta data!
    pub fn upload_class_models(&mut self, pack: &ClassModelPack) -> Result<(), String> {
        if !pack.has_models() {
            return Ok(());
        }
        unsafe {
            let t_up = std::time::Instant::now();
            self.char_tex_streaming_active = false;
            if let Some(ref mut ring) = self.staging_ring {
                ring.wait_all(&self.device)?;
            }
            if self.has_rendered_frame {
                let _ = self.device.device_wait_idle();
                self.has_rendered_frame = false;
            }
            for t in self.staged_char_base_textures.drain(..) {
                destroy_image(&self.device, &t);
            }
            for mem in self.staged_char_base_slabs.drain(..) {
                self.device.free_memory(mem, None);
            }
            for t in self.staged_char_textures.drain(..) {
                destroy_image(&self.device, &t);
            }
            for mem in self.staged_char_tex_slabs.drain(..) {
                self.device.free_memory(mem, None);
            }

            let reuse_geo = self.check_resident_char_geo(pack);
            if reuse_geo.is_none() {
                destroy_buffer(&self.device, &self.char_vb);
                destroy_buffer(&self.device, &self.char_ib);
                destroy_buffer(&self.device, &self.char_mat_buf);
                self.char_vb_cap = 0;
                self.char_ib_cap = 0;
                self.char_mat_cap = 0;
                self.resident_base_vb_bytes = 0;
                self.resident_base_ib_bytes = 0;
                self.resident_base_mat_bytes = 0;
                self.resident_base_geo_fp = 0;
            }

            let reuse_base = self.has_resident_base_char_textures(pack.base_tex_count)
                && pack.base_tex_count <= pack.textures.len();
            if reuse_base {
                for t in self.char_textures.drain(self.base_char_tex_count..) {
                    destroy_image(&self.device, &t);
                }
                for mem in self.char_image_slabs.drain(self.base_char_slab_count..) {
                    self.device.free_memory(mem, None);
                }
            } else {
                // Base class textures are changing -> retire any cached demo slots referencing them
                self.retire_all_cached_demo_slots();
                self.base_char_tex_count = 0;
                self.base_char_slab_count = 0;
                for t in &self.char_textures {
                    destroy_image(&self.device, t);
                }
                self.char_textures.clear();
                for mem in self.char_image_slabs.drain(..) {
                    self.device.free_memory(mem, None);
                }
            }

            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;

            let mut tex_start = if reuse_base { pack.base_tex_count } else { 0 };
            if !reuse_base && pack.base_tex_count > 0 && pack.base_tex_count <= pack.textures.len() {
                // Upload base textures into dedicated leading slabs so future demo switches reuse them!
                let base_refs: Vec<&crate::vtf::DecodedVtf> = pack.textures[..pack.base_tex_count]
                    .iter()
                    .map(|a| a.as_ref())
                    .collect();
                let (base_imgs, base_slabs) = upload_textures_chunk_ring(
                    &self.device,
                    &self.mem_props,
                    self.cmd_pool,
                    self.queue,
                    ring,
                    &base_refs,
                    "char_base_tex",
                )?;
                self.base_char_tex_count = base_imgs.len();
                self.base_char_slab_count = base_slabs.len();
                self.char_textures = base_imgs;
                self.char_image_slabs = base_slabs;
                tex_start = self.base_char_tex_count;
            }

            let (new_geo, tail_textures, tail_slabs) = upload_models_batched(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                Some(ring),
                pack,
                tex_start,
                reuse_geo,
                self.rt_caps.supported,
            )?;
            let geo_rebound = if let Some(g) = new_geo {
                self.char_vb = g.vb;
                self.char_ib = g.ib;
                self.char_mat_buf = g.mat_buf;
                self.char_vb_cap = g.vb_cap;
                self.char_ib_cap = g.ib_cap;
                self.char_mat_cap = g.mat_cap;
                self.resident_base_vb_bytes = g.base_vb_bytes;
                self.resident_base_ib_bytes = g.base_ib_bytes;
                self.resident_base_mat_bytes = g.base_mat_bytes;
                self.resident_base_geo_fp = g.base_geo_fp;
                if let Some(ref rt) = self.rt_ctx {
                    rt.update_char_buffers(&self.device, self.char_vb.buffer, self.char_ib.buffer);
                }
                true
            } else {
                false
            };
            if reuse_base || tex_start > 0 {
                self.char_textures.extend(tail_textures);
                self.char_image_slabs.extend(tail_slabs);
            } else {
                self.char_textures = tail_textures;
                self.char_image_slabs = tail_slabs;
            }
            let update_start = if reuse_base {
                self.base_char_tex_count
            } else {
                0
            };
            let infos: Vec<vk::DescriptorImageInfo> = self.char_textures[update_start..]
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let mat_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.char_mat_buf.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            for &cds in &self.char_desc_sets {
                let mut writes: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(2);
                if !infos.is_empty() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(0)
                            .dst_array_element(update_start as u32)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&infos),
                    );
                }
                if geo_rebound {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&mat_info),
                    );
                }
                if !writes.is_empty() {
                    self.device.update_descriptor_sets(&writes, &[]);
                }
            }
            self.class_meshes = pack.class_meshes;
            self.rocket_mesh = pack.rocket_mesh;
            self.burn_detail_tex_id = pack.burn_detail_tex_id;
            self.burn_detail_meta = pack.burn_detail_meta;
            self.char_fast_idx = pack.char_fast_idx.clone();
            self.portrait_cache_valid = false;
            self.portrait_cache_sync_left = 0;
            if let Some(ref mut ring) = self.staging_ring {
                if ring.any_in_flight() {
                    ring.needs_render_sync = true;
                }
            }
            self.sync_char_extras(pack)?;
            crate::prof::mark("vk.upload_class_models", t_up);
            Ok(())
        }
    }

    /// Discard any un-committed shadow-staged textures (e.g. when a user clicks a different demo
    /// in the Media Pool while a previous demo switch was still streaming in the background).
    pub fn discard_staged_textures(&mut self) {
        if self.staged_world_textures.is_empty()
            && self.staged_world_tex_slabs.is_empty()
            && self.staged_char_base_textures.is_empty()
            && self.staged_char_base_slabs.is_empty()
            && self.staged_char_textures.is_empty()
            && self.staged_char_tex_slabs.is_empty()
        {
            return;
        }
        unsafe {
            if let Some(ref mut ring) = self.staging_ring {
                let _ = ring.wait_all(&self.device);
            }
            for t in self.staged_world_textures.drain(..) {
                destroy_image(&self.device, &t);
            }
            for mem in self.staged_world_tex_slabs.drain(..) {
                self.device.free_memory(mem, None);
            }
            for t in self.staged_char_base_textures.drain(..) {
                destroy_image(&self.device, &t);
            }
            for mem in self.staged_char_base_slabs.drain(..) {
                self.device.free_memory(mem, None);
            }
            for t in self.staged_char_textures.drain(..) {
                destroy_image(&self.device, &t);
            }
            for mem in self.staged_char_tex_slabs.drain(..) {
                self.device.free_memory(mem, None);
            }
        }
    }

    /// Shadow-stage BSP world textures into private VRAM slabs while the currently visible demo
    /// keeps rendering cleanly (zero `device_wait_idle`, zero descriptor mutation until `Done`!).
    pub fn stage_world_textures(
        &mut self,
        new_textures: &[Arc<crate::vtf::DecodedVtf>],
    ) -> Result<(), String> {
        if new_textures.is_empty() {
            return Ok(());
        }
        unsafe {
            let t_ap = std::time::Instant::now();
            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let refs: Vec<&crate::vtf::DecodedVtf> = new_textures.iter().map(|t| t.as_ref()).collect();
            let (imgs, slabs) = upload_textures_chunk_ring(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                ring,
                &refs,
                "stage_world_tex",
            )?;
            self.staged_world_textures.extend(imgs);
            self.staged_world_tex_slabs.extend(slabs);
            crate::prof::mark("vk.stage_world_textures", t_ap);
            Ok(())
        }
    }

    /// Shadow-stage `BaseModelCache` textures when switching demos in Studio (no-op if resident!).
    pub fn stage_char_base_textures(
        &mut self,
        base_textures: &[Arc<crate::vtf::DecodedVtf>],
    ) -> Result<(), String> {
        if base_textures.is_empty() || self.has_resident_base_char_textures(base_textures.len()) {
            return Ok(());
        }
        unsafe {
            let t_ap = std::time::Instant::now();
            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let refs: Vec<&crate::vtf::DecodedVtf> = base_textures.iter().map(|t| t.as_ref()).collect();
            let (imgs, slabs) = upload_textures_chunk_ring(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                ring,
                &refs,
                "stage_char_base_tex",
            )?;
            self.staged_char_base_textures.extend(imgs);
            self.staged_char_base_slabs.extend(slabs);
            crate::prof::mark("vk.stage_char_base_textures", t_ap);
            Ok(())
        }
    }

    /// Shadow-stage demo-specific character/weapon/wearable/War Paint textures during an in-Studio
    /// demo switch so GPU DMA overlaps 100% with CPU loading with zero viewport flashing!
    pub fn stage_char_textures(
        &mut self,
        new_textures: &[Arc<crate::vtf::DecodedVtf>],
    ) -> Result<(), String> {
        if new_textures.is_empty() {
            return Ok(());
        }
        unsafe {
            let t_ap = std::time::Instant::now();
            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let refs: Vec<&crate::vtf::DecodedVtf> = new_textures.iter().map(|t| t.as_ref()).collect();
            let (imgs, slabs) = upload_textures_chunk_ring(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                ring,
                &refs,
                "stage_char_tex",
            )?;
            self.staged_char_textures.extend(imgs);
            self.staged_char_tex_slabs.extend(slabs);
            crate::prof::mark("vk.stage_char_textures", t_ap);
            Ok(())
        }
    }

    /// Pre-allocate and single-thread pre-fault the persistent double-buffered `StagingRing`
    /// during idle startup (~t=20 ms, before the first texture chunk arrives). Eliminates the
    /// 45–65 ms multi-threaded `ttm_bo_vm_fault` / `mmap_lock` storm on first touch!
    pub fn warm_staging_ring(&mut self) -> Result<(), String> {
        unsafe {
            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            ring.pre_fault(&self.device);
            Ok(())
        }
    }

    /// Incrementally upload a newly decoded slice of `ClassModelPack` textures to VRAM DURING
    /// `DemoTimeline`'s frame loop using the persistent double-buffered `StagingRing` (zero
    /// per-chunk `vkAllocateMemory`/`vkFreeMemory` TLB shootdowns, async GPU DMA!).
    pub fn append_char_textures(
        &mut self,
        new_textures: &[std::sync::Arc<crate::vtf::DecodedVtf>],
    ) -> Result<(), String> {
        self.append_char_textures_inner(new_textures, false)
    }

    /// Same as `append_char_textures`, marking this initial chunk as the immutable `BaseModelCache`
    /// prefix so future demo switches in the same session reuse these VRAM slabs with 0 upload cost!
    pub fn append_char_base_textures(
        &mut self,
        base_textures: &[std::sync::Arc<crate::vtf::DecodedVtf>],
    ) -> Result<(), String> {
        if self.has_resident_base_char_textures(base_textures.len()) {
            // Base textures are ALREADY resident in VRAM! Just trim any previous demo's tail
            // and activate streaming mode starting right after the base prefix!
            unsafe {
                if !self.char_tex_streaming_active {
                    if let Some(ref mut ring) = self.staging_ring {
                        ring.wait_all(&self.device)?;
                    }
                    if self.has_rendered_frame {
                        let _ = self.device.device_wait_idle();
                    }
                    for t in self.char_textures.drain(self.base_char_tex_count..) {
                        destroy_image(&self.device, &t);
                    }
                    for mem in self.char_image_slabs.drain(self.base_char_slab_count..) {
                        self.device.free_memory(mem, None);
                    }
                    self.char_tex_streaming_active = true;
                }
            }
            return Ok(());
        }
        self.append_char_textures_inner(base_textures, true)
    }

    fn append_char_textures_inner(
        &mut self,
        new_textures: &[std::sync::Arc<crate::vtf::DecodedVtf>],
        mark_as_base: bool,
    ) -> Result<(), String> {
        if new_textures.is_empty() {
            return Ok(());
        }
        unsafe {
            let t_ap = std::time::Instant::now();
            if !self.char_tex_streaming_active {
                if let Some(ref mut ring) = self.staging_ring {
                    ring.wait_all(&self.device)?;
                }
                if self.has_rendered_frame {
                    let _ = self.device.device_wait_idle();
                }
                if !mark_as_base && self.base_char_tex_count > 0
                    && self.char_textures.len() >= self.base_char_tex_count
                    && self.char_image_slabs.len() >= self.base_char_slab_count
                {
                    for t in self.char_textures.drain(self.base_char_tex_count..) {
                        destroy_image(&self.device, &t);
                    }
                    for mem in self.char_image_slabs.drain(self.base_char_slab_count..) {
                        self.device.free_memory(mem, None);
                    }
                } else {
                    self.base_char_tex_count = 0;
                    self.base_char_slab_count = 0;
                    for t in &self.char_textures {
                        destroy_image(&self.device, t);
                    }
                    self.char_textures.clear();
                    for mem in self.char_image_slabs.drain(..) {
                        self.device.free_memory(mem, None);
                    }
                }
                self.char_tex_streaming_active = true;
            }
            let start_idx = self.char_textures.len();
            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let refs: Vec<&crate::vtf::DecodedVtf> = new_textures.iter().map(|a| a.as_ref()).collect();
            let (imgs, slabs) = upload_textures_chunk_ring(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                ring,
                &refs,
                "char_tex_chunk",
            )?;
            let infos: Vec<vk::DescriptorImageInfo> = imgs
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            self.char_textures.extend(imgs);
            self.char_image_slabs.extend(slabs);
            if mark_as_base && start_idx == 0 {
                self.base_char_tex_count = self.char_textures.len();
                self.base_char_slab_count = self.char_image_slabs.len();
            }
            if let Some(ref mut ring) = self.staging_ring {
                if ring.any_in_flight() {
                    ring.needs_render_sync = true;
                }
            }
            for &cds in &self.char_desc_sets {
                self.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(cds)
                        .dst_binding(0)
                        .dst_array_element(start_idx as u32)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&infos)],
                    &[],
                );
            }
            crate::prof::mark("vk.append_char_textures", t_ap);
            Ok(())
        }
    }

    /// Incrementally upload a newly decoded slice of BSP world/prop/skybox textures to VRAM
    /// DURING BSP Stage 3 using the persistent double-buffered `StagingRing`!
    pub fn append_world_textures(
        &mut self,
        new_textures: &[Arc<crate::vtf::DecodedVtf>],
    ) -> Result<(), String> {
        if new_textures.is_empty() {
            return Ok(());
        }
        unsafe {
            let t_ap = std::time::Instant::now();
            if !self.world_tex_streaming_active {
                if let Some(ref mut ring) = self.staging_ring {
                    ring.wait_all(&self.device)?;
                }
                if self.has_rendered_frame {
                    let _ = self.device.device_wait_idle();
                }
                for t in &self.world_textures {
                    destroy_image(&self.device, t);
                }
                self.world_textures.clear();
                for mem in self.world_tex_slabs.drain(..) {
                    self.device.free_memory(mem, None);
                }
                self.world_tex_streaming_active = true;
            }
            let start_idx = self.world_textures.len();
            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let refs: Vec<&crate::vtf::DecodedVtf> =
                new_textures.iter().map(|t| t.as_ref()).collect();
            let (imgs, slabs) = upload_textures_chunk_ring(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                ring,
                &refs,
                "world_tex_chunk",
            )?;
            let infos: Vec<vk::DescriptorImageInfo> = imgs
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            self.world_textures.extend(imgs);
            self.world_tex_slabs.extend(slabs);
            if let Some(ref mut ring) = self.staging_ring {
                if ring.any_in_flight() {
                    ring.needs_render_sync = true;
                }
            }
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.desc_set)
                    .dst_binding(2)
                    .dst_array_element(start_idx as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&infos)],
                &[],
            );
            if !self.has_fx_bank_textures {
                self.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(self.fx_desc_set)
                        .dst_binding(2)
                        .dst_array_element(start_idx as u32)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&infos)],
                    &[],
                );
            }
            crate::prof::mark("vk.append_world_textures", t_ap);
            Ok(())
        }
    }

    /// Upload persistent TF2 `.pcf` particle & FX VTF textures into `fx_desc_set` binding 2!
    /// Persists across map switches and works even when a map `.bsp` is missing.
    pub fn upload_fx_textures(
        &mut self,
        textures: &[crate::vtf::DecodedVtf],
        legacy_ids: [u32; 6],
    ) -> Result<(), String> {
        if textures.is_empty() {
            return Ok(());
        }
        unsafe {
            let t0 = std::time::Instant::now();
            if self.has_rendered_frame {
                let _ = self.device.device_wait_idle();
            }
            if let Some(ref mut ring) = self.staging_ring {
                ring.wait_all(&self.device)?;
            }
            for t in self.fx_textures.drain(..) {
                destroy_image(&self.device, &t);
            }
            for mem in self.fx_tex_slabs.drain(..) {
                self.device.free_memory(mem, None);
            }

            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let refs: Vec<&crate::vtf::DecodedVtf> = textures.iter().collect();
            let (imgs, slabs) = upload_textures_chunk_ring(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                ring,
                &refs,
                "fx_tex_bank",
            )?;
            let infos: Vec<vk::DescriptorImageInfo> = imgs
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            self.fx_textures = imgs;
            self.fx_tex_slabs = slabs;
            if let Some(ref mut ring) = self.staging_ring {
                if ring.any_in_flight() {
                    ring.needs_render_sync = true;
                }
            }
            self.has_fx_bank_textures = true;
            self.fx_legacy_ids = legacy_ids;
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.fx_desc_set)
                    .dst_binding(2)
                    .dst_array_element(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&infos)],
                &[],
            );
            for slot in &self.cached_world_slots {
                self.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(slot.fx_desc_set)
                        .dst_binding(2)
                        .dst_array_element(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&infos)],
                    &[],
                );
            }
            crate::prof::mark("vk.upload_fx_textures", t0);
            Ok(())
        }
    }

    /// Finalize a streamed `ClassModelPack`: uploads ONLY the remaining `pack.textures[uploaded_tex_count..]`
    /// plus `char_vb`/`char_ib`/`char_mat_buf` (direct ReBAR VRAM -> ~4-6 ms total!).
    /// Supports both live startup streaming (`char_tex_streaming_active`) and atomic in-Studio
    /// shadow-staged switching (`staged_char_*`)!
    pub fn finalize_class_models(
        &mut self,
        pack: &ClassModelPack,
        uploaded_tex_count: usize,
    ) -> Result<(), String> {
        if !pack.has_models() {
            return Ok(());
        }
        let live_stream_ok = self.char_tex_streaming_active
            && uploaded_tex_count > 0
            && self.char_textures.len() == uploaded_tex_count
            && uploaded_tex_count <= pack.textures.len();

        let reuse_resident_base = self.has_resident_base_char_textures(pack.base_tex_count)
            && self.staged_char_base_textures.is_empty();
        let staged_base_cnt = if reuse_resident_base {
            self.base_char_tex_count
        } else {
            self.staged_char_base_textures.len()
        };
        let staged_stream_ok = !live_stream_ok
            && !self.char_tex_streaming_active
            && uploaded_tex_count > 0
            && uploaded_tex_count <= pack.textures.len()
            && staged_base_cnt + self.staged_char_textures.len() == uploaded_tex_count;

        if !live_stream_ok && !staged_stream_ok {
            return self.upload_class_models(pack);
        }
        unsafe {
            let t_fin = std::time::Instant::now();
            self.char_tex_streaming_active = false;
            if self.has_rendered_frame {
                let _ = self.device.device_wait_idle();
                self.has_rendered_frame = false;
            }

            let reuse_geo = self.check_resident_char_geo(pack);
            if reuse_geo.is_none() {
                destroy_buffer(&self.device, &self.char_vb);
                destroy_buffer(&self.device, &self.char_ib);
                destroy_buffer(&self.device, &self.char_mat_buf);
                self.char_vb_cap = 0;
                self.char_ib_cap = 0;
                self.char_mat_cap = 0;
                self.resident_base_vb_bytes = 0;
                self.resident_base_ib_bytes = 0;
                self.resident_base_mat_bytes = 0;
                self.resident_base_geo_fp = 0;
            }

            if staged_stream_ok {
                if reuse_resident_base {
                    for t in self.char_textures.drain(self.base_char_tex_count..) {
                        destroy_image(&self.device, &t);
                    }
                    for mem in self.char_image_slabs.drain(self.base_char_slab_count..) {
                        self.device.free_memory(mem, None);
                    }
                } else {
                    self.retire_all_cached_demo_slots();
                    for t in self.char_textures.drain(..) {
                        destroy_image(&self.device, &t);
                    }
                    for mem in self.char_image_slabs.drain(..) {
                        self.device.free_memory(mem, None);
                    }
                    self.char_textures = std::mem::take(&mut self.staged_char_base_textures);
                    self.char_image_slabs = std::mem::take(&mut self.staged_char_base_slabs);
                    self.base_char_tex_count = self.char_textures.len();
                    self.base_char_slab_count = self.char_image_slabs.len();
                }
                self.char_textures.extend(self.staged_char_textures.drain(..));
                self.char_image_slabs
                    .extend(self.staged_char_tex_slabs.drain(..));
            }

            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let (new_geo, tail_textures, tail_slabs) = upload_models_batched(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                Some(ring),
                pack,
                uploaded_tex_count,
                reuse_geo,
                self.rt_caps.supported,
            )?;
            let geo_rebound = if let Some(g) = new_geo {
                self.char_vb = g.vb;
                self.char_ib = g.ib;
                self.char_mat_buf = g.mat_buf;
                self.char_vb_cap = g.vb_cap;
                self.char_ib_cap = g.ib_cap;
                self.char_mat_cap = g.mat_cap;
                self.resident_base_vb_bytes = g.base_vb_bytes;
                self.resident_base_ib_bytes = g.base_ib_bytes;
                self.resident_base_mat_bytes = g.base_mat_bytes;
                self.resident_base_geo_fp = g.base_geo_fp;
                if let Some(ref rt) = self.rt_ctx {
                    rt.update_char_buffers(&self.device, self.char_vb.buffer, self.char_ib.buffer);
                }
                true
            } else {
                false
            };
            let mat_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.char_mat_buf.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];

            if staged_stream_ok {
                // Bind all swapped delta (or full) char textures + any unstreamed tail!
                self.char_textures.extend(tail_textures);
                self.char_image_slabs.extend(tail_slabs);
                let update_start = if reuse_resident_base {
                    self.base_char_tex_count
                } else {
                    0
                };
                let infos: Vec<vk::DescriptorImageInfo> = self.char_textures[update_start..]
                    .iter()
                    .map(|t| {
                        vk::DescriptorImageInfo::default()
                            .image_view(t.view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    })
                    .collect();
                for &cds in &self.char_desc_sets {
                    let mut writes: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(2);
                    if !infos.is_empty() {
                        writes.push(
                            vk::WriteDescriptorSet::default()
                                .dst_set(cds)
                                .dst_binding(0)
                                .dst_array_element(update_start as u32)
                                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                                .image_info(&infos),
                        );
                    }
                    if geo_rebound {
                        writes.push(
                            vk::WriteDescriptorSet::default()
                                .dst_set(cds)
                                .dst_binding(2)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(&mat_info),
                        );
                    }
                    if !writes.is_empty() {
                        self.device.update_descriptor_sets(&writes, &[]);
                    }
                }
            } else {
                let tail_infos: Vec<vk::DescriptorImageInfo> = tail_textures
                    .iter()
                    .map(|t| {
                        vk::DescriptorImageInfo::default()
                            .image_view(t.view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    })
                    .collect();
                self.char_textures.extend(tail_textures);
                self.char_image_slabs.extend(tail_slabs);
                for &cds in &self.char_desc_sets {
                    let mut writes: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(2);
                    if !tail_infos.is_empty() {
                        writes.push(
                            vk::WriteDescriptorSet::default()
                                .dst_set(cds)
                                .dst_binding(0)
                                .dst_array_element(uploaded_tex_count as u32)
                                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                                .image_info(&tail_infos),
                        );
                    }
                    if geo_rebound {
                        writes.push(
                            vk::WriteDescriptorSet::default()
                                .dst_set(cds)
                                .dst_binding(2)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(&mat_info),
                        );
                    }
                    if !writes.is_empty() {
                        self.device.update_descriptor_sets(&writes, &[]);
                    }
                }
            }
            if let Some(ref mut ring) = self.staging_ring {
                if ring.any_in_flight() {
                    ring.needs_render_sync = true;
                }
            }
            self.class_meshes = pack.class_meshes;
            self.rocket_mesh = pack.rocket_mesh;
            self.burn_detail_tex_id = pack.burn_detail_tex_id;
            self.burn_detail_meta = pack.burn_detail_meta;
            self.char_fast_idx = pack.char_fast_idx.clone();
            self.portrait_cache_valid = false;
            self.portrait_cache_sync_left = 0;
            self.sync_char_extras(pack)?;
            crate::prof::mark("vk.finalize_class_models", t_fin);
            Ok(())
        }
    }

    pub fn sky_camera(&self) -> Option<SkyCameraInfo> {
        self.sky_camera
    }

    pub fn bsp_tree(&self) -> &BspTree {
        &self.bsp_tree
    }

    pub fn bsp_env(&self) -> &BspEnvironment {
        &self.bsp_env
    }

    pub fn class_mesh(&self, class_id: u8, team: u8, is_invuln: bool) -> MeshSlice {
        let cid = (class_id as usize).clamp(1, 9);
        let tslot = if team == 3 { 1 } else { 0 } + if is_invuln { 2 } else { 0 };
        self.class_meshes[cid][tslot]
    }

    pub fn rocket_mesh(&self) -> MeshSlice {
        self.rocket_mesh
    }

    /// Swap out the loaded TF2 BSP world mesh, skybox, textures, and lightmap live without recreating the window.
    pub fn replace_world(&mut self, bsp: &BspWorld) -> Result<(), String> {
        self.replace_world_inner(bsp, None)
    }

    /// Swap out BOTH the BSP world and `ClassModelPack` in a single `device_wait_idle`, single
    /// staging buffer, and single `one_shot` transfer submission (for fast interactive map switches!).
    pub fn replace_world_and_models(
        &mut self,
        bsp: &BspWorld,
        pack: &ClassModelPack,
    ) -> Result<(), String> {
        if pack.has_models() {
            // If immutable BaseModelCache textures (161+ MiB) are already resident in VRAM,
            // keep them alive across the map switch instead of destroying & re-uploading them!
            if self.has_resident_base_char_textures(pack.base_tex_count) {
                self.replace_world_inner(bsp, None)?;
                self.upload_class_models(pack)
            } else {
                self.replace_world_inner(bsp, Some(pack))
            }
        } else {
            self.replace_world_inner(bsp, None)
        }
    }

    /// Replace only the linear HDR `B10G11R11_UFLOAT_PACK32` lightmap atlas (~1-2.5 ms!),
    /// used when world geometry/textures were uploaded early while `LUMP_LIGHTING_HDR` LZMA finished.
    pub fn update_lightmap(
        &mut self,
        width: u32,
        height: u32,
        pixels: &[u32],
    ) -> Result<(), String> {
        if width == 0 || height == 0 || pixels.is_empty() {
            return Ok(());
        }
        unsafe {
            let t_lm = std::time::Instant::now();
            if self.has_rendered_frame {
                if let Some(ref mut ring) = self.staging_ring {
                    ring.wait_all(&self.device)?;
                }
                let _ = self.device.device_wait_idle();
                self.has_rendered_frame = false;
            }
            destroy_image(&self.device, &self.lightmap_img);
            let lm_bytes = as_bytes(pixels);
            let lm_layers: u32 = if pixels.len() >= (width as usize) * (height as usize) * 4 {
                4
            } else {
                1
            };
            let new_img = create_dedicated_image_2d_array(
                &self.device,
                &self.mem_props,
                width,
                height,
                1,
                lm_layers,
                vk::Format::B10G11R11_UFLOAT_PACK32,
            )?;
            let region = [vk::BufferImageCopy::default()
                .buffer_offset(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: lm_layers,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            let record_lm = |device: &ash::Device, cmd: vk::CommandBuffer, src_buf: vk::Buffer| {
                let to_dst = [image_barrier_range(
                    new_img.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    1,
                    lm_layers,
                )];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                );
                device.cmd_copy_buffer_to_image(
                    cmd,
                    src_buf,
                    new_img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
                let to_read = [image_barrier_range(
                    new_img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                    1,
                    lm_layers,
                )];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                );
            };
            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            if (lm_bytes.len() as u64) <= ring.slot_size {
                let slot = ring.acquire_slot(&self.device)?;
                let mut copies = Vec::with_capacity(8);
                enqueue_direct_copy(&mut copies, lm_bytes, ring.bufs[slot].mapped);
                parallel_stage_copy_direct(&copies, lm_bytes.len() as u64);
                let src_buf = ring.bufs[slot].buffer;
                let dev = &self.device;
                ring.submit_slot(dev, self.queue, slot, |cmd| record_lm(dev, cmd, src_buf))?;
                ring.needs_render_sync = true;
            } else {
                let (staging, _) =
                    create_staging_buffer(&self.device, &self.mem_props, lm_bytes.len() as u64)?;
                let mut copies = Vec::with_capacity(8);
                enqueue_direct_copy(&mut copies, lm_bytes, staging.mapped);
                parallel_stage_copy_direct(&copies, lm_bytes.len() as u64);
                let dev = &self.device;
                one_shot(dev, self.cmd_pool, self.queue, |cmd| {
                    record_lm(dev, cmd, staging.buffer)
                })?;
                destroy_buffer(&self.device, &staging);
            }
            self.lightmap_img = new_img;

            let lm_info = [vk::DescriptorImageInfo::default()
                .sampler(self.lm_sampler)
                .image_view(self.lightmap_img.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            for ds in [self.desc_set, self.fx_desc_set] {
                let writes = [vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&lm_info)];
                self.device.update_descriptor_sets(&writes, &[]);
            }
            crate::prof::mark("vk.update_lightmap", t_lm);
            Ok(())
        }
    }

    fn replace_world_inner(
        &mut self,
        bsp: &BspWorld,
        models_opt: Option<&ClassModelPack>,
    ) -> Result<(), String> {
        unsafe {
            let t_rep = std::time::Instant::now();
            let reuse_streamed_world_tex = self.world_tex_streaming_active
                && bsp.textures.is_empty()
                && bsp.streamed_texture_count > 0
                && bsp.streamed_texture_count == self.world_textures.len();
            let commit_staged_world_tex = !reuse_streamed_world_tex
                && bsp.textures.is_empty()
                && bsp.streamed_texture_count > 0
                && bsp.streamed_texture_count == self.staged_world_textures.len();
            self.world_tex_streaming_active = false;
            if self.has_rendered_frame {
                if let Some(ref mut ring) = self.staging_ring {
                    ring.wait_all(&self.device)?;
                }
                let _ = self.device.device_wait_idle();
                self.has_rendered_frame = false;
            } else if (!reuse_streamed_world_tex && !commit_staged_world_tex) || models_opt.is_some() {
                if let Some(ref mut ring) = self.staging_ring {
                    ring.wait_all(&self.device)?;
                }
            }
            destroy_buffer(&self.device, &self.world_vb);
            destroy_buffer(&self.device, &self.world_ib);
            destroy_image(&self.device, &self.lightmap_img);
            destroy_image(&self.device, &self.color_lut_img);
            if !reuse_streamed_world_tex {
                for t in &self.world_textures {
                    destroy_image(&self.device, t);
                }
                self.world_textures.clear();
                for mem in self.world_tex_slabs.drain(..) {
                    self.device.free_memory(mem, None);
                }
                if commit_staged_world_tex {
                    self.world_textures = std::mem::take(&mut self.staged_world_textures);
                    self.world_tex_slabs = std::mem::take(&mut self.staged_world_tex_slabs);
                } else {
                    for t in self.staged_world_textures.drain(..) {
                        destroy_image(&self.device, &t);
                    }
                    for mem in self.staged_world_tex_slabs.drain(..) {
                        self.device.free_memory(mem, None);
                    }
                }
            }
            for cm in &self.world_cubemaps {
                destroy_image(&self.device, cm);
            }
            self.world_cubemaps.clear();
            for mem in self.world_misc_slabs.drain(..) {
                self.device.free_memory(mem, None);
            }

            if models_opt.is_some() {
                self.retire_all_cached_demo_slots();
                self.char_tex_streaming_active = false;
                self.base_char_tex_count = 0;
                self.base_char_slab_count = 0;
                destroy_buffer(&self.device, &self.char_vb);
                destroy_buffer(&self.device, &self.char_ib);
                destroy_buffer(&self.device, &self.char_mat_buf);
                self.char_vb_cap = 0;
                self.char_ib_cap = 0;
                self.char_mat_cap = 0;
                self.resident_base_vb_bytes = 0;
                self.resident_base_ib_bytes = 0;
                self.resident_base_mat_bytes = 0;
                self.resident_base_geo_fp = 0;
                self.active_demo_cache_fp = 0;
                for t in &self.char_textures {
                    destroy_image(&self.device, t);
                }
                self.char_textures.clear();
                for mem in self.char_image_slabs.drain(..) {
                    self.device.free_memory(mem, None);
                }
            }

            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let uploaded = upload_world_and_models_batched(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                Some(ring),
                bsp,
                None,
                models_opt,
                self.rt_caps.supported,
            )?;
            self.world_vb = uploaded.world_vb;
            self.world_ib = uploaded.world_ib;
            self.world_vertex_count = bsp.vertices.len() as u32;
            self.world_index_count = bsp.indices.len() as u32;
            self.stages = bsp.stages.clone();
            self.stage_chunks = bsp.stage_chunks.clone();
            self.sky3d = bsp.sky3d;
            self.sky3d_chunks = bsp.sky3d_chunks.clone();
            self.sky_camera = bsp.sky_camera;
            self.submodels = bsp.submodels.clone();
            self.bsp_tree = Arc::clone(&bsp.bsp_tree);
            self.last_stage = 0;
            self.cached_pvs_cluster = -1;
            self.cached_pvs_bits.clear();
            self.cached_probe_valid = false;
            self.bsp_env = bsp.env;
            self.lightmap_img = uploaded.lightmap_img;
            if !reuse_streamed_world_tex && !commit_staged_world_tex {
                self.world_textures = uploaded.world_textures;
                self.world_tex_slabs = uploaded.world_tex_slabs;
            }
            if let Some(ref mut ring) = self.staging_ring {
                if ring.any_in_flight() {
                    ring.needs_render_sync = true;
                }
            }
            self.world_cubemaps = uploaded.world_cubemaps;
            self.color_lut_img = uploaded.color_lut_img;
            self.world_misc_slabs = uploaded.world_misc_slabs;

            let lm_info = [vk::DescriptorImageInfo::default()
                .sampler(self.lm_sampler)
                .image_view(self.lightmap_img.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let cube_infos: Vec<vk::DescriptorImageInfo> = self
                .world_cubemaps
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            if reuse_streamed_world_tex {
                for ds in [self.desc_set, self.fx_desc_set] {
                    let writes = [
                        vk::WriteDescriptorSet::default()
                            .dst_set(ds)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&lm_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(ds)
                            .dst_binding(5)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&cube_infos),
                    ];
                    self.device.update_descriptor_sets(&writes, &[]);
                }
            } else {
                let tex_infos: Vec<vk::DescriptorImageInfo> = self
                    .world_textures
                    .iter()
                    .map(|t| {
                        vk::DescriptorImageInfo::default()
                            .image_view(t.view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    })
                    .collect();
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.desc_set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&lm_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.desc_set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&tex_infos),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.desc_set)
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&cube_infos),
                ];
                self.device.update_descriptor_sets(&writes, &[]);
                if self.has_fx_bank_textures {
                    let writes = [
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.fx_desc_set)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&lm_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.fx_desc_set)
                            .dst_binding(5)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&cube_infos),
                    ];
                    self.device.update_descriptor_sets(&writes, &[]);
                } else {
                    let writes = [
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.fx_desc_set)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&lm_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.fx_desc_set)
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&tex_infos),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.fx_desc_set)
                            .dst_binding(5)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&cube_infos),
                    ];
                    self.device.update_descriptor_sets(&writes, &[]);
                }
            }
            if let (Some(pack), Some((char_geo, textures, slabs))) = (models_opt, uploaded.models) {
                self.char_vb = char_geo.vb;
                self.char_ib = char_geo.ib;
                self.char_mat_buf = char_geo.mat_buf;
                self.char_vb_cap = char_geo.vb_cap;
                self.char_ib_cap = char_geo.ib_cap;
                self.char_mat_cap = char_geo.mat_cap;
                self.resident_base_vb_bytes = char_geo.base_vb_bytes;
                self.resident_base_ib_bytes = char_geo.base_ib_bytes;
                self.resident_base_mat_bytes = char_geo.base_mat_bytes;
                self.resident_base_geo_fp = char_geo.base_geo_fp;
                self.char_textures = textures;
                self.char_image_slabs = slabs;
                let infos: Vec<vk::DescriptorImageInfo> = self
                    .char_textures
                    .iter()
                    .map(|t| {
                        vk::DescriptorImageInfo::default()
                            .image_view(t.view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    })
                    .collect();
                let mat_info = [vk::DescriptorBufferInfo::default()
                    .buffer(self.char_mat_buf.buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                for &cds in &self.char_desc_sets {
                    self.device.update_descriptor_sets(
                        &[
                            vk::WriteDescriptorSet::default()
                                .dst_set(cds)
                                .dst_binding(0)
                                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                                .image_info(&infos),
                            vk::WriteDescriptorSet::default()
                                .dst_set(cds)
                                .dst_binding(2)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(&mat_info),
                        ],
                        &[],
                    );
                }
                self.class_meshes = pack.class_meshes;
                self.rocket_mesh = pack.rocket_mesh;
                self.burn_detail_tex_id = pack.burn_detail_tex_id;
                self.burn_detail_meta = pack.burn_detail_meta;
                self.char_fast_idx = pack.char_fast_idx.clone();
                self.portrait_cache_valid = false;
                self.portrait_cache_sync_left = 0;
                self.sync_char_extras(pack)?;
                if let Some(ref rt) = self.rt_ctx {
                    rt.update_char_buffers(&self.device, self.char_vb.buffer, self.char_ib.buffer);
                }
            }
            if let Some(ref mut rt) = self.rt_ctx {
                rt.rebuild_world_blases(
                    &self.device,
                    &self.mem_props,
                    self.cmd_pool,
                    self.queue,
                    self.world_vb.buffer,
                    self.world_ib.buffer,
                    self.world_vertex_count,
                    &self.stages,
                    &self.submodels,
                    &self.bsp_tree.world_lights,
                )?;
            }
            update_post_descriptors(
                &self.device,
                self.lm_sampler,
                self.depth_nearest_sampler,
                &self.hdr_resolve_image,
                &self.bloom_a_image,
                &self.bloom_b_image,
                &self.depth_resolve_image,
                &self.ao_a_image,
                &self.ao_b_image,
                &self.rt_gi_a_image,
                &self.rt_gi_b_image,
                &self.kawase_down,
                &self.kawase_up,
                &self.color_lut_img,
                &self.custom_lut_img,
                &self.invuln_overlay_normal_img,
                &self.invuln_overlay_tint_img,
                &self.exposure_buf,
                &self.post_style_ubo,
                &self.post_sets,
            );
            self.post_lut_views = [self.color_lut_img.view; FRAMES_IN_FLIGHT];
            self.active_world_vram_bytes = estimate_world_vram_bytes(bsp);
            self.exposure_reset_pending = true;
            self.last_exposure_time = -1.0;
            crate::prof::mark("vk.replace_world", t_rep);
            Ok(())
        }
    }

    // =========================================================================
    // ZERO-DELAY MULTI-SLOT NLE GPU SCENE BANK (STANDBY UPLOAD + O(1) SWAP!)
    // =========================================================================

    /// Record the logical map name currently resident in the active world slot.
    pub fn set_active_map_name(&mut self, map_name: String) {
        // Remove any duplicate cached entry for the same map so lookup stays unambiguous
        let retire_at = self.frame_serial + FRAMES_IN_FLIGHT as u64;
        let mut i = 0;
        while i < self.cached_world_slots.len() {
            if self.cached_world_slots[i].map_name == map_name {
                let dup = self.cached_world_slots.remove(i);
                self.retired_world_slots.push((retire_at, dup));
            } else {
                i += 1;
            }
        }
        self.active_map_name = map_name;
    }

    /// Record the logical demo cache fingerprint currently resident in the active demo slot.
    pub fn set_active_demo_cache_fp(&mut self, cache_fp: u64, pack: &ClassModelPack) {
        let retire_at = self.frame_serial + FRAMES_IN_FLIGHT as u64;
        if cache_fp != 0 {
            let mut i = 0;
            while i < self.cached_demo_slots.len() {
                if self.cached_demo_slots[i].cache_fp == cache_fp {
                    let dup = self.cached_demo_slots.remove(i);
                    self.retired_demo_slots.push((retire_at, dup));
                } else {
                    i += 1;
                }
            }
        }
        self.active_demo_cache_fp = cache_fp;
        self.active_demo_vram_bytes = estimate_demo_vram_bytes(pack, self.base_char_tex_count);
    }

    #[inline]
    pub fn active_map_name(&self) -> &str {
        &self.active_map_name
    }

    #[inline]
    pub fn active_demo_cache_fp(&self) -> u64 {
        self.active_demo_cache_fp
    }

    /// `(resident_maps, max_maps, resident_demos, max_demos)` for live NLE Studio telemetry.
    pub fn gpu_slot_counts(&self) -> (usize, usize, usize, usize) {
        let cur_m = usize::from(!self.active_map_name.is_empty() && self.world_index_count > 0);
        let cur_d = usize::from(self.active_demo_cache_fp != 0);
        (
            cur_m + self.cached_world_slots.len(),
            MAX_CACHED_WORLD_SLOTS + 1,
            cur_d + self.cached_demo_slots.len(),
            MAX_CACHED_DEMO_SLOTS + 1,
        )
    }

    /// True if `map_name` is already hot in VRAM (either active or in a standby `MapGpuSlot`).
    #[inline]
    pub fn has_world_slot(&self, map_name: &str) -> bool {
        if map_name.is_empty() {
            return false;
        }
        (self.active_map_name == map_name && self.world_index_count > 0)
            || self.cached_world_slots.iter().any(|s| s.map_name == map_name)
    }

    /// Borrow `(Arc<BspTree>, BspEnvironment)` from an already-resident (or currently uploading)
    /// map slot so background clip pre-warming never has to re-parse a `.bsp` already in flight!
    pub fn world_slot_tree_and_env(&self, map_name: &str) -> Option<(Arc<BspTree>, BspEnvironment)> {
        if map_name.is_empty() {
            return None;
        }
        if self.active_map_name == map_name && self.world_index_count > 0 {
            return Some((Arc::clone(&self.bsp_tree), self.bsp_env));
        }
        if let Some(slot) = self
            .cached_world_slots
            .iter()
            .find(|s| s.map_name == map_name)
        {
            return Some((Arc::clone(&slot.bsp_tree), slot.bsp_env));
        }
        if let Some(pending) = &self.pending_standby_world {
            if pending.map_name == map_name {
                return Some((Arc::clone(&pending.bsp.bsp_tree), pending.bsp.env));
            }
        }
        None
    }

    /// True if `cache_fp` is already hot in VRAM (either active or in a standby `DemoGpuSlot`).
    #[inline]
    pub fn has_demo_slot(&self, cache_fp: u64) -> bool {
        if cache_fp == 0 {
            return false;
        }
        self.active_demo_cache_fp == cache_fp
            || self.cached_demo_slots.iter().any(|s| s.cache_fp == cache_fp)
    }

    /// `(used_standby_vram_bytes, slot_vram_budget_bytes)` so the Sequence prefetcher can
    /// avoid thrashing secondary lookahead slots on low-VRAM GPUs while always keeping the
    /// next cut hot.
    #[inline]
    pub fn standby_vram_headroom(&self) -> (u64, u64) {
        (self.total_cached_slot_vram(), self.slot_vram_budget)
    }

    #[inline]
    pub fn standby_world_map_name(&self) -> Option<&str> {
        self.pending_standby_world.as_ref().map(|p| p.map_name.as_str())
    }

    #[inline]
    pub fn standby_demo_cache_fp(&self) -> Option<u64> {
        self.pending_standby_demo.as_ref().map(|p| p.cache_fp)
    }

    /// Reclaim any retired world/demo GPU slots whose in-flight frames have completed.
    unsafe fn reclaim_retired_slots(&mut self) {
        let cur = self.frame_serial;
        let mut i = 0;
        while i < self.retired_world_slots.len() {
            if self.retired_world_slots[i].0 <= cur {
                let (_, slot) = self.retired_world_slots.swap_remove(i);
                let pair = (slot.desc_set, slot.fx_desc_set);
                unsafe { destroy_world_slot(&self.device, slot) };
                self.free_world_desc_pairs.push(pair);
            } else {
                i += 1;
            }
        }
        let mut j = 0;
        while j < self.retired_demo_slots.len() {
            if self.retired_demo_slots[j].0 <= cur {
                let (_, slot) = self.retired_demo_slots.swap_remove(j);
                let grp = slot.char_desc_sets.clone();
                unsafe { destroy_demo_slot(&self.device, slot) };
                self.free_char_desc_groups.push(grp);
            } else {
                j += 1;
            }
        }
    }

    /// Safely retire all cached demo slots (called only when immutable base class textures reset).
    unsafe fn retire_all_cached_demo_slots(&mut self) {
        self.cancel_standby_demo();
        let retire_at = self.frame_serial + FRAMES_IN_FLIGHT as u64;
        for slot in self.cached_demo_slots.drain(..) {
            self.retired_demo_slots.push((retire_at, slot));
        }
    }

    /// Cancel any in-progress paced standby world upload and free its un-bound images/slabs.
    pub fn cancel_standby_world(&mut self) {
        if let Some(p) = self.pending_standby_world.take() {
            unsafe {
                if let Some(ref mut ring) = self.staging_ring {
                    let _ = ring.wait_all(&self.device);
                }
                for t in &p.world_textures {
                    destroy_image(&self.device, t);
                }
                for mem in p.world_tex_slabs {
                    self.device.free_memory(mem, None);
                }
            }
        }
    }

    /// Cancel any in-progress paced standby demo upload and free its un-bound images/slabs.
    pub fn cancel_standby_demo(&mut self) {
        if let Some(p) = self.pending_standby_demo.take() {
            unsafe {
                if let Some(ref mut ring) = self.staging_ring {
                    let _ = ring.wait_all(&self.device);
                }
                for t in &p.delta_textures {
                    destroy_image(&self.device, t);
                }
                for mem in p.delta_slabs {
                    self.device.free_memory(mem, None);
                }
            }
        }
    }

    /// Begin paced per-frame background GPU upload of a standby map (`MapGpuSlot`) while the
    /// active clip continues rendering at full FPS with zero `device_wait_idle()`!
    pub fn begin_standby_world(&mut self, map_name: String, bsp: Arc<BspWorld>) {
        if self.has_world_slot(&map_name) {
            return;
        }
        if self
            .pending_standby_world
            .as_ref()
            .is_some_and(|p| p.map_name == map_name)
        {
            return;
        }
        self.cancel_standby_world();
        let tex_cap = bsp.textures.len();
        self.pending_standby_world = Some(PendingStandbyWorld {
            map_name,
            bsp,
            next_tex_idx: 0,
            world_textures: Vec::with_capacity(tex_cap),
            world_tex_slabs: Vec::new(),
            vram_bytes: 0,
        });
    }

    /// Pump up to `max_bytes` (~16-24 MiB) of the pending standby map onto the GPU via async
    /// `StagingRing` (NO `needs_render_sync`, ZERO active-frame stall!).
    /// Returns `Ok(true)` when the `MapGpuSlot` is finalized and ready for O(1) 0.0 ms activation.
    pub fn pump_standby_world(&mut self, max_bytes: usize) -> Result<bool, String> {
        let Some(mut pending) = self.pending_standby_world.take() else {
            return Ok(false);
        };
        if self.has_world_slot(&pending.map_name) {
            self.pending_standby_world = Some(pending);
            self.cancel_standby_world();
            return Ok(true);
        }
        unsafe {
            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let total_tex = pending.bsp.textures.len();
            if pending.next_tex_idx < total_tex {
                let start = pending.next_tex_idx;
                let mut end = start;
                let mut bytes = 0usize;
                while end < total_tex
                    && (end == start || (bytes < max_bytes && end - start < 96))
                {
                    bytes += pending.bsp.textures[end].data.len();
                    end += 1;
                }
                let refs: Vec<&crate::vtf::DecodedVtf> = pending.bsp.textures[start..end]
                    .iter()
                    .map(|t| t.as_ref())
                    .collect();
                let (imgs, slabs) = upload_textures_chunk_ring(
                    &self.device,
                    &self.mem_props,
                    self.cmd_pool,
                    self.queue,
                    ring,
                    &refs,
                    "standby_world_tex",
                )?;
                pending.world_textures.extend(imgs);
                pending.world_tex_slabs.extend(slabs);
                pending.vram_bytes += bytes as u64;
                pending.next_tex_idx = end;
                self.pending_standby_world = Some(pending);
                return Ok(false);
            }

            // All textures are uploaded -> finalize world VB/IB/lightmap/LUT/cubemaps + private Set 0!
            self.reclaim_retired_slots();
            let core_bytes = estimate_world_core_vram_bytes(&pending.bsp);
            let slot_bytes = pending.vram_bytes + core_bytes;
            self.evict_world_slots_for_budget(slot_bytes);
            if self.free_world_desc_pairs.is_empty() {
                // Wait for any retired slot to free its descriptor pair (rare, only under extreme thrash)
                if !self.retired_world_slots.is_empty() {
                    if self.has_rendered_frame {
                        let _ = self.device.device_wait_idle();
                        self.has_rendered_frame = false;
                    }
                    self.frame_serial = self.frame_serial.wrapping_add(FRAMES_IN_FLIGHT as u64);
                    self.reclaim_retired_slots();
                }
            }
            let Some((desc_set, fx_desc_set)) = self.free_world_desc_pairs.pop() else {
                // Restore pending to retry next frame
                self.pending_standby_world = Some(pending);
                return Ok(false);
            };

            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let (world_vb, world_ib, lightmap_img, world_cubemaps, color_lut_img, world_misc_slabs) =
                match upload_world_core_only(
                    &self.device,
                    &self.mem_props,
                    self.cmd_pool,
                    self.queue,
                    ring,
                    &pending.bsp,
                    self.rt_caps.supported,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        self.free_world_desc_pairs.push((desc_set, fx_desc_set));
                        self.pending_standby_world = Some(pending);
                        return Err(e);
                    }
                };

            // Populate standby slot's private (desc_set, fx_desc_set) — ZERO touch to active sets!
            let sampler_info = [vk::DescriptorImageInfo::default().sampler(self.world_sampler)];
            let clamp_sampler_info = [vk::DescriptorImageInfo::default().sampler(self.lm_sampler)];
            let lm_info = [vk::DescriptorImageInfo::default()
                .sampler(self.lm_sampler)
                .image_view(lightmap_img.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let tex_infos: Vec<vk::DescriptorImageInfo> = pending
                .world_textures
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let fx_tex_infos: Vec<vk::DescriptorImageInfo> = if self.has_fx_bank_textures {
                self.fx_textures
                    .iter()
                    .map(|t| {
                        vk::DescriptorImageInfo::default()
                            .image_view(t.view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    })
                    .collect()
            } else {
                tex_infos.clone()
            };
            let cube_infos: Vec<vk::DescriptorImageInfo> = world_cubemaps
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let ubo_dyn_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.scene_ubo.buffer)
                .offset(0)
                .range((size_of::<SceneUniforms>() + size_of::<GpuWorldStyle>()) as u64)];

            for (ds, b2_infos) in [(desc_set, &tex_infos), (fx_desc_set, &fx_tex_infos)] {
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&sampler_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&lm_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(b2_infos),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                        .buffer_info(&ubo_dyn_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&clamp_sampler_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&cube_infos),
                ];
                self.device.update_descriptor_sets(&writes, &[]);
            }

            let bsp = &pending.bsp;
            self.cached_world_slots.push(MapGpuSlot {
                map_name: pending.map_name,
                world_vb,
                world_ib,
                world_vertex_count: bsp.vertices.len() as u32,
                world_index_count: bsp.indices.len() as u32,
                stages: bsp.stages.clone(),
                stage_chunks: bsp.stage_chunks.clone(),
                sky3d: bsp.sky3d,
                sky3d_chunks: bsp.sky3d_chunks.clone(),
                sky_camera: bsp.sky_camera,
                submodels: bsp.submodels.clone(),
                bsp_tree: Arc::clone(&bsp.bsp_tree),
                bsp_env: bsp.env,
                lightmap_img,
                color_lut_img,
                world_textures: pending.world_textures,
                world_cubemaps,
                world_tex_slabs: pending.world_tex_slabs,
                world_misc_slabs,
                desc_set,
                fx_desc_set,
                vram_bytes: slot_bytes,
                last_used_frame: self.frame_serial,
            });
            Ok(true)
        }
    }

    /// Begin paced per-frame background GPU upload of a standby demo model pack (`DemoGpuSlot`)
    /// sharing immutable base class textures (`self.char_textures[0..base_char_tex_count]`).
    pub fn begin_standby_demo(&mut self, cache_fp: u64, pack: Arc<ClassModelPack>) {
        if cache_fp == 0 || !pack.has_models() || self.has_demo_slot(cache_fp) {
            return;
        }
        // Only build delta standby demo slots once immutable base class textures are resident!
        if !self.has_resident_base_char_textures(pack.base_tex_count) {
            return;
        }
        if self
            .pending_standby_demo
            .as_ref()
            .is_some_and(|p| p.cache_fp == cache_fp)
        {
            return;
        }
        self.cancel_standby_demo();
        let base_t = pack.base_tex_count.min(pack.textures.len());
        let delta_cap = pack.textures.len().saturating_sub(base_t);
        self.pending_standby_demo = Some(PendingStandbyDemo {
            cache_fp,
            pack,
            base_tex_count: base_t,
            next_tex_idx: base_t,
            delta_textures: Vec::with_capacity(delta_cap),
            delta_slabs: Vec::new(),
            vram_bytes: 0,
        });
    }

    /// Pump up to `max_bytes` (~16-24 MiB) of the pending standby demo's delta textures & buffers
    /// onto the GPU via async `StagingRing` (NO `needs_render_sync`, ZERO active-frame stall!).
    /// Returns `Ok(true)` when the `DemoGpuSlot` is finalized and ready for O(1) 0.0 ms activation.
    pub fn pump_standby_demo(&mut self, max_bytes: usize) -> Result<bool, String> {
        let Some(mut pending) = self.pending_standby_demo.take() else {
            return Ok(false);
        };
        if self.has_demo_slot(pending.cache_fp) {
            self.pending_standby_demo = Some(pending);
            self.cancel_standby_demo();
            return Ok(true);
        }
        if !self.has_resident_base_char_textures(pending.base_tex_count) {
            self.pending_standby_demo = Some(pending);
            self.cancel_standby_demo();
            return Ok(false);
        }
        unsafe {
            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let total_tex = pending.pack.textures.len();
            if pending.next_tex_idx < total_tex {
                let start = pending.next_tex_idx;
                let mut end = start;
                let mut bytes = 0usize;
                while end < total_tex
                    && (end == start || (bytes < max_bytes && end - start < 96))
                {
                    bytes += pending.pack.textures[end].data.len();
                    end += 1;
                }
                let refs: Vec<&crate::vtf::DecodedVtf> = pending.pack.textures[start..end]
                    .iter()
                    .map(|t| t.as_ref())
                    .collect();
                let (imgs, slabs) = upload_textures_chunk_ring(
                    &self.device,
                    &self.mem_props,
                    self.cmd_pool,
                    self.queue,
                    ring,
                    &refs,
                    "standby_demo_tex",
                )?;
                pending.delta_textures.extend(imgs);
                pending.delta_slabs.extend(slabs);
                pending.vram_bytes += bytes as u64;
                pending.next_tex_idx = end;
                self.pending_standby_demo = Some(pending);
                return Ok(false);
            }

            // All delta textures uploaded -> upload geometry/materials + bind private Set 1 group!
            self.reclaim_retired_slots();
            let geo_bytes = (std::mem::size_of_val(pending.pack.base_vertices.as_slice())
                + std::mem::size_of_val(pending.pack.vertices.as_slice())
                + std::mem::size_of_val(pending.pack.base_indices.as_slice())
                + std::mem::size_of_val(pending.pack.indices.as_slice())
                + std::mem::size_of_val(pending.pack.base_materials.as_slice())
                + std::mem::size_of_val(pending.pack.materials.as_slice()))
                as u64;
            let slot_bytes = pending.vram_bytes + geo_bytes;
            self.evict_demo_slots_for_budget(slot_bytes);
            if self.free_char_desc_groups.is_empty() && !self.retired_demo_slots.is_empty() {
                if self.has_rendered_frame {
                    let _ = self.device.device_wait_idle();
                    self.has_rendered_frame = false;
                }
                self.frame_serial = self.frame_serial.wrapping_add(FRAMES_IN_FLIGHT as u64);
                self.reclaim_retired_slots();
            }
            let Some(char_desc_sets) = self.free_char_desc_groups.pop() else {
                self.pending_standby_demo = Some(pending);
                return Ok(false);
            };

            let ring = ensure_staging_ring(
                &mut self.staging_ring,
                &self.device,
                &self.mem_props,
                self.cmd_pool,
            )?;
            let (new_geo, _, _) = match upload_models_batched(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                Some(ring),
                &pending.pack,
                pending.pack.textures.len(), // all delta textures already uploaded!
                None,
                self.rt_caps.supported,
            ) {
                Ok(v) => v,
                Err(e) => {
                    self.free_char_desc_groups.push(char_desc_sets);
                    self.pending_standby_demo = Some(pending);
                    return Err(e);
                }
            };
            let g = new_geo.expect("upload_models_batched with reuse_geo=None always allocates");

            // Bind [shared base_char_textures + slot.delta_textures] + slot.char_mat_buf into private sets!
            let base_n = self.base_char_tex_count;
            let mut tex_infos: Vec<vk::DescriptorImageInfo> =
                Vec::with_capacity(base_n + pending.delta_textures.len());
            for t in &self.char_textures[..base_n] {
                tex_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                );
            }
            for t in &pending.delta_textures {
                tex_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                );
            }
            let cm_infos: Vec<vk::DescriptorImageInfo> = self
                .char_cubemaps
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let mat_info = [vk::DescriptorBufferInfo::default()
                .buffer(g.mat_buf.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let refract_bg_info = [vk::DescriptorImageInfo::default()
                .sampler(self.lm_sampler)
                .image_view(self.refract_bg_image.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            for (fi, &cds) in char_desc_sets.iter().enumerate() {
                let bone_info = [vk::DescriptorBufferInfo::default()
                    .buffer(self.frames[fi].bone_buf.buffer)
                    .offset(0)
                    .range((MAX_BONE_MATRICES * size_of::<[[f32; 4]; 3]>()) as u64)];
                self.device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&tex_infos),
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&bone_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&mat_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(3)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&cm_infos),
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(4)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&refract_bg_info),
                    ],
                    &[],
                );
            }

            let pack = &pending.pack;
            self.cached_demo_slots.push(DemoGpuSlot {
                cache_fp: pending.cache_fp,
                char_vb: g.vb,
                char_ib: g.ib,
                char_mat_buf: g.mat_buf,
                char_vb_cap: g.vb_cap,
                char_ib_cap: g.ib_cap,
                char_mat_cap: g.mat_cap,
                resident_base_vb_bytes: g.base_vb_bytes,
                resident_base_ib_bytes: g.base_ib_bytes,
                resident_base_mat_bytes: g.base_mat_bytes,
                resident_base_geo_fp: g.base_geo_fp,
                delta_textures: pending.delta_textures,
                delta_slabs: pending.delta_slabs,
                char_desc_sets,
                class_meshes: pack.class_meshes,
                rocket_mesh: pack.rocket_mesh,
                burn_detail_tex_id: pack.burn_detail_tex_id,
                burn_detail_meta: pack.burn_detail_meta,
                char_fast_idx: pack.char_fast_idx.clone(),
                vram_bytes: slot_bytes,
                last_used_frame: self.frame_serial,
            });
            Ok(true)
        }
    }

    fn total_cached_slot_vram(&self) -> u64 {
        let w: u64 = self.cached_world_slots.iter().map(|s| s.vram_bytes).sum();
        let d: u64 = self.cached_demo_slots.iter().map(|s| s.vram_bytes).sum();
        w + d
    }

    fn evict_world_slots_for_budget(&mut self, incoming_bytes: u64) {
        let retire_at = self.frame_serial + FRAMES_IN_FLIGHT as u64;
        while self.cached_world_slots.len() >= MAX_CACHED_WORLD_SLOTS
            || (self.cached_world_slots.len() >= 1
                && self.total_cached_slot_vram() + incoming_bytes > self.slot_vram_budget)
        {
            let Some((lru_i, _)) = self
                .cached_world_slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used_frame)
            else {
                break;
            };
            let ev = self.cached_world_slots.remove(lru_i);
            self.retired_world_slots.push((retire_at, ev));
        }
    }

    fn evict_demo_slots_for_budget(&mut self, incoming_bytes: u64) {
        let retire_at = self.frame_serial + FRAMES_IN_FLIGHT as u64;
        while self.cached_demo_slots.len() >= MAX_CACHED_DEMO_SLOTS
            || (self.cached_demo_slots.len() >= 1
                && self.total_cached_slot_vram() + incoming_bytes > self.slot_vram_budget)
        {
            let Some((lru_i, _)) = self
                .cached_demo_slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used_frame)
            else {
                break;
            };
            let ev = self.cached_demo_slots.remove(lru_i);
            self.retired_demo_slots.push((retire_at, ev));
        }
    }

    /// O(1) **0.0 ms** zero-`device_wait_idle` map cut! Swaps active world resources with the
    /// resident `MapGpuSlot` for `map_name` and moves the old active map into `cached_world_slots`
    /// so scrubbing/cutting back is ALSO 0.0 ms! Returns `Ok(true)` on hit, `Ok(false)` on miss.
    pub fn activate_world_slot(&mut self, map_name: &str) -> Result<bool, String> {
        if map_name.is_empty() {
            return Ok(false);
        }
        if self.active_map_name == map_name && self.world_index_count > 0 {
            return Ok(true);
        }
        let Some(pos) = self
            .cached_world_slots
            .iter()
            .position(|s| s.map_name == map_name)
        else {
            return Ok(false);
        };
        let mut slot = self.cached_world_slots.remove(pos);
        self.world_tex_streaming_active = false;

        // Swap ALL active world fields with `slot` in O(1) — ZERO `device_wait_idle()`!
        let old_valid = !self.active_map_name.is_empty() && self.world_index_count > 0;
        std::mem::swap(&mut self.active_map_name, &mut slot.map_name);
        std::mem::swap(&mut self.world_vb, &mut slot.world_vb);
        std::mem::swap(&mut self.world_ib, &mut slot.world_ib);
        std::mem::swap(&mut self.world_vertex_count, &mut slot.world_vertex_count);
        std::mem::swap(&mut self.world_index_count, &mut slot.world_index_count);
        std::mem::swap(&mut self.stages, &mut slot.stages);
        std::mem::swap(&mut self.stage_chunks, &mut slot.stage_chunks);
        std::mem::swap(&mut self.sky3d, &mut slot.sky3d);
        std::mem::swap(&mut self.sky3d_chunks, &mut slot.sky3d_chunks);
        std::mem::swap(&mut self.sky_camera, &mut slot.sky_camera);
        std::mem::swap(&mut self.submodels, &mut slot.submodels);
        std::mem::swap(&mut self.bsp_tree, &mut slot.bsp_tree);
        std::mem::swap(&mut self.bsp_env, &mut slot.bsp_env);
        std::mem::swap(&mut self.lightmap_img, &mut slot.lightmap_img);
        std::mem::swap(&mut self.color_lut_img, &mut slot.color_lut_img);
        std::mem::swap(&mut self.world_textures, &mut slot.world_textures);
        std::mem::swap(&mut self.world_cubemaps, &mut slot.world_cubemaps);
        std::mem::swap(&mut self.world_tex_slabs, &mut slot.world_tex_slabs);
        std::mem::swap(&mut self.world_misc_slabs, &mut slot.world_misc_slabs);
        std::mem::swap(&mut self.desc_set, &mut slot.desc_set);
        std::mem::swap(&mut self.fx_desc_set, &mut slot.fx_desc_set);
        std::mem::swap(&mut self.active_world_vram_bytes, &mut slot.vram_bytes);
        slot.last_used_frame = self.frame_serial;

        if old_valid {
            self.cached_world_slots.push(slot);
        } else {
            let retire_at = self.frame_serial + FRAMES_IN_FLIGHT as u64;
            self.retired_world_slots.push((retire_at, slot));
        }

        self.last_stage = 0;
        self.cached_pvs_cluster = -1;
        self.cached_pvs_bits.clear();
        self.cached_probe_valid = false;
        self.exposure_reset_pending = true;
        self.last_exposure_time = -1.0;

        if let Some(ref mut ring) = self.staging_ring {
            if ring.any_in_flight() {
                ring.needs_render_sync = true;
            }
        }
        // Only rebuild RT BLASes if hardware RT is actually initialized/active
        if let Some(ref mut rt) = self.rt_ctx {
            unsafe {
                rt.rebuild_world_blases(
                    &self.device,
                    &self.mem_props,
                    self.cmd_pool,
                    self.queue,
                    self.world_vb.buffer,
                    self.world_ib.buffer,
                    self.world_vertex_count,
                    &self.stages,
                    &self.submodels,
                    &self.bsp_tree.world_lights,
                )?;
            }
        }
        Ok(true)
    }

    /// O(1) **0.0 ms** zero-`device_wait_idle` demo model cut! Swaps active demo delta buffers,
    /// delta textures, and Set 1 descriptors with the resident `DemoGpuSlot` for `cache_fp`,
    /// keeping the shared immutable `BaseModelCache` textures pinned at `[0..base_char_tex_count]`!
    pub fn activate_demo_slot(&mut self, cache_fp: u64) -> Result<bool, String> {
        if cache_fp == 0 {
            return Ok(false);
        }
        if self.active_demo_cache_fp == cache_fp {
            return Ok(true);
        }
        let Some(pos) = self
            .cached_demo_slots
            .iter()
            .position(|s| s.cache_fp == cache_fp)
        else {
            return Ok(false);
        };
        let mut slot = self.cached_demo_slots.remove(pos);
        self.char_tex_streaming_active = false;

        let old_valid = self.active_demo_cache_fp != 0;
        let base_t = self.base_char_tex_count.min(self.char_textures.len());
        let base_s = self.base_char_slab_count.min(self.char_image_slabs.len());
        let old_delta_tex: Vec<GpuImage> = self.char_textures.drain(base_t..).collect();
        let old_delta_slabs: Vec<vk::DeviceMemory> = self.char_image_slabs.drain(base_s..).collect();
        self.char_textures.extend(slot.delta_textures.drain(..));
        self.char_image_slabs.extend(slot.delta_slabs.drain(..));
        slot.delta_textures = old_delta_tex;
        slot.delta_slabs = old_delta_slabs;

        std::mem::swap(&mut self.active_demo_cache_fp, &mut slot.cache_fp);
        std::mem::swap(&mut self.char_vb, &mut slot.char_vb);
        std::mem::swap(&mut self.char_ib, &mut slot.char_ib);
        std::mem::swap(&mut self.char_mat_buf, &mut slot.char_mat_buf);
        std::mem::swap(&mut self.char_vb_cap, &mut slot.char_vb_cap);
        std::mem::swap(&mut self.char_ib_cap, &mut slot.char_ib_cap);
        std::mem::swap(&mut self.char_mat_cap, &mut slot.char_mat_cap);
        std::mem::swap(&mut self.resident_base_vb_bytes, &mut slot.resident_base_vb_bytes);
        std::mem::swap(&mut self.resident_base_ib_bytes, &mut slot.resident_base_ib_bytes);
        std::mem::swap(&mut self.resident_base_mat_bytes, &mut slot.resident_base_mat_bytes);
        std::mem::swap(&mut self.resident_base_geo_fp, &mut slot.resident_base_geo_fp);
        std::mem::swap(&mut self.char_desc_sets, &mut slot.char_desc_sets);
        std::mem::swap(&mut self.class_meshes, &mut slot.class_meshes);
        std::mem::swap(&mut self.rocket_mesh, &mut slot.rocket_mesh);
        std::mem::swap(&mut self.burn_detail_tex_id, &mut slot.burn_detail_tex_id);
        std::mem::swap(&mut self.burn_detail_meta, &mut slot.burn_detail_meta);
        std::mem::swap(&mut self.char_fast_idx, &mut slot.char_fast_idx);
        std::mem::swap(&mut self.active_demo_vram_bytes, &mut slot.vram_bytes);
        slot.last_used_frame = self.frame_serial;

        if old_valid {
            self.cached_demo_slots.push(slot);
        } else {
            let retire_at = self.frame_serial + FRAMES_IN_FLIGHT as u64;
            self.retired_demo_slots.push((retire_at, slot));
        }

        self.portrait_cache_valid = false;
        self.portrait_cache_sync_left = 0;

        if let Some(ref mut ring) = self.staging_ring {
            if ring.any_in_flight() {
                ring.needs_render_sync = true;
            }
        }
        if let Some(ref rt) = self.rt_ctx {
            unsafe {
                rt.update_char_buffers(&self.device, self.char_vb.buffer, self.char_ib.buffer);
            }
        }
        Ok(true)
    }

    /// Apply `egui::TexturesDelta` (font atlas & dynamic UI textures) to Vulkan.
    /// Live sub-rectangle glyph updates queue zero-stall inline frame copies!
    pub fn update_egui_textures(&mut self, delta: &egui::TexturesDelta) -> Result<(), String> {
        if delta.set.is_empty() && delta.free.is_empty() {
            return Ok(());
        }
        let needs_sync = !delta.free.is_empty()
            || delta
                .set
                .iter()
                .any(|(_, deltas)| deltas.iter().any(|d| d.pos.is_none()));
        unsafe {
            if needs_sync {
                let fences: [vk::Fence; FRAMES_IN_FLIGHT] =
                    std::array::from_fn(|i| self.frames[i].in_flight);
                let _ = self.device.wait_for_fences(&fences, true, u64::MAX);
            }
            for (id, image_deltas) in &delta.set {
                for image_delta in image_deltas {
                    let (w, h, rgba) = egui_image_to_rgba(&image_delta.image);
                    if let Some([px, py]) = image_delta.pos {
                        if let Some(existing) = self.egui_textures.get(id) {
                            self.pending_atlas_copies.push(PendingAtlasCopy {
                                image: existing.img.image,
                                x: px as i32,
                                y: py as i32,
                                w,
                                h,
                                rgba,
                            });
                        }
                    } else {
                        if let Some(old) = self.egui_textures.remove(id) {
                            self.pending_atlas_copies
                                .retain(|c| c.image != old.img.image);
                            destroy_image(&self.device, &old.img);
                            let _ = self
                                .device
                                .free_descriptor_sets(self.egui_desc_pool, &[old.desc_set]);
                        }
                        let img = create_sampled_image(
                            &self.device,
                            &self.mem_props,
                            w,
                            h,
                            vk::Format::R8G8B8A8_UNORM,
                        )?;
                        upload_image_full(
                            &self.device,
                            &self.mem_props,
                            self.cmd_pool,
                            self.queue,
                            img.image,
                            w,
                            h,
                            &rgba,
                        )?;
                        let desc_set = self
                            .device
                            .allocate_descriptor_sets(
                                &vk::DescriptorSetAllocateInfo::default()
                                    .descriptor_pool(self.egui_desc_pool)
                                    .set_layouts(std::slice::from_ref(&self.egui_desc_layout)),
                            )
                            .map_err(|e| format!("alloc egui desc set: {e}"))?[0];
                        let img_info = [vk::DescriptorImageInfo::default()
                            .sampler(self.lm_sampler)
                            .image_view(img.view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                        let write = [vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&img_info)];
                        self.device.update_descriptor_sets(&write, &[]);
                        self.egui_textures.insert(
                            *id,
                            EguiTexture {
                                img,
                                desc_set,
                            },
                        );
                    }
                }
            }

            for id in &delta.free {
                if let Some(old) = self.egui_textures.remove(id) {
                    self.pending_atlas_copies
                        .retain(|c| c.image != old.img.image);
                    destroy_image(&self.device, &old.img);
                    let _ = self
                        .device
                        .free_descriptor_sets(self.egui_desc_pool, &[old.desc_set]);
                }
            }
            Ok(())
        }
    }

    fn stage_egui_frame(&mut self, fi: usize, egui_data: Option<&EguiDrawData<'_>>) {
        let fb_w_u32 = self.swapchain_extent.width;
        let fb_h_u32 = self.swapchain_extent.height;
        let frame = &mut self.frames[fi];
        let Some(data) = egui_data else {
            frame.egui_calls.clear();
            frame.egui_gen = 0;
            return;
        };
        if data.generation != 0
            && frame.egui_gen == data.generation
            && frame.egui_extent == (fb_w_u32, fb_h_u32)
        {
            return;
        }
        frame.egui_calls.clear();
        frame.egui_gen = data.generation;
        frame.egui_extent = (fb_w_u32, fb_h_u32);

        // Compile-time verification that `egui::epaint::Vertex` matches `EguiGpuVertex` 1:1 (20B)
        const _: () = {
            assert!(size_of::<egui::epaint::Vertex>() == size_of::<EguiGpuVertex>());
            assert!(
                std::mem::offset_of!(egui::epaint::Vertex, pos)
                    == std::mem::offset_of!(EguiGpuVertex, pos)
            );
            assert!(
                std::mem::offset_of!(egui::epaint::Vertex, uv)
                    == std::mem::offset_of!(EguiGpuVertex, uv)
            );
            assert!(
                std::mem::offset_of!(egui::epaint::Vertex, color)
                    == std::mem::offset_of!(EguiGpuVertex, color)
            );
        };

        let mut v_cursor = 0usize;
        let mut i_cursor = 0usize;
        let ppp = data.pixels_per_point;
        let fb_w = fb_w_u32 as i32;
        let fb_h = fb_h_u32 as i32;

        unsafe {
            let v_ptr = frame.egui_vb.mapped as *mut EguiGpuVertex;
            let i_ptr = frame.egui_ib.mapped as *mut u32;

            for prim in data.primitives {
                let egui::epaint::Primitive::Mesh(mesh) = &prim.primitive else {
                    continue;
                };
                if mesh.indices.is_empty() || mesh.vertices.is_empty() {
                    continue;
                }
                if v_cursor + mesh.vertices.len() > MAX_EGUI_VERTS
                    || i_cursor + mesh.indices.len() > MAX_EGUI_INDICES
                {
                    break;
                }

                let min_x = (prim.clip_rect.min.x * ppp).round().clamp(0.0, fb_w as f32) as i32;
                let min_y = (prim.clip_rect.min.y * ppp).round().clamp(0.0, fb_h as f32) as i32;
                let max_x = (prim.clip_rect.max.x * ppp).round().clamp(0.0, fb_w as f32) as i32;
                let max_y = (prim.clip_rect.max.y * ppp).round().clamp(0.0, fb_h as f32) as i32;
                if max_x <= min_x || max_y <= min_y {
                    continue;
                }

                let base_v = v_cursor as i32;
                let base_i = i_cursor as u32;
                std::ptr::copy_nonoverlapping(
                    mesh.vertices.as_ptr() as *const EguiGpuVertex,
                    v_ptr.add(v_cursor),
                    mesh.vertices.len(),
                );
                std::ptr::copy_nonoverlapping(
                    mesh.indices.as_ptr(),
                    i_ptr.add(i_cursor),
                    mesh.indices.len(),
                );
                v_cursor += mesh.vertices.len();
                i_cursor += mesh.indices.len();

                frame.egui_calls.push(EguiDrawCall {
                    texture_id: mesh.texture_id,
                    clip_rect: vk::Rect2D {
                        offset: vk::Offset2D { x: min_x, y: min_y },
                        extent: vk::Extent2D {
                            width: (max_x - min_x) as u32,
                            height: (max_y - min_y) as u32,
                        },
                    },
                    first_index: base_i,
                    index_count: mesh.indices.len() as u32,
                    vertex_offset: base_v,
                });
            }
        }
    }

    /// Apply pending VGUI2 texture & glyph-atlas uploads to Vulkan.
    /// Live `AtlasSubRect` glyph uploads queue zero-stall inline frame copies, and batches of
    /// `Full` uploads stream asynchronously through the pre-faulted `StagingRing` (zero per-icon
    /// `create_staging_buffer` / `vkQueueWaitIdle` stalls!).
    pub fn update_vgui_textures(&mut self, uploads: &[VguiTextureUpload]) -> Result<(), String> {
        if uploads.is_empty() {
            return Ok(());
        }
        let mut full_items: Vec<(u32, u32, u32, &[u8], bool)> = Vec::new();
        for up in uploads {
            if let VguiTextureUpload::Full {
                tex_id,
                width,
                height,
                rgba,
                linear_filter,
            } = up
            {
                full_items.push((*tex_id, *width, *height, rgba.as_slice(), *linear_filter));
            }
        }
        unsafe {
            if !full_items.is_empty() {
                // Only wait on in-flight render fences if replacing an existing live texture
                let replacing_existing = full_items
                    .iter()
                    .any(|(tid, _, _, _, _)| self.vgui_textures.contains_key(tid));
                if replacing_existing && self.has_rendered_frame {
                    let fences: [vk::Fence; FRAMES_IN_FLIGHT] =
                        std::array::from_fn(|i| self.frames[i].in_flight);
                    let _ = self.device.wait_for_fences(&fences, true, u64::MAX);
                }

                // Allocate images + descriptor sets up front
                let mut created: Vec<(vk::Image, u32, u32, &[u8])> =
                    Vec::with_capacity(full_items.len());
                for (tex_id, width, height, rgba, linear_filter) in full_items {
                    if let Some(old) = self.vgui_textures.remove(&tex_id) {
                        self.pending_atlas_copies
                            .retain(|c| c.image != old.img.image);
                        destroy_image(&self.device, &old.img);
                        let _ = self
                            .device
                            .free_descriptor_sets(self.vgui_desc_pool, &[old.desc_set]);
                    }
                    if self.vgui_textures.len() >= (MAX_VGUI_TEXTURES as usize).saturating_sub(1) {
                        continue;
                    }
                    let img = create_sampled_image(
                        &self.device,
                        &self.mem_props,
                        width,
                        height,
                        vk::Format::R8G8B8A8_UNORM,
                    )?;
                    let desc_set = self
                        .device
                        .allocate_descriptor_sets(
                            &vk::DescriptorSetAllocateInfo::default()
                                .descriptor_pool(self.vgui_desc_pool)
                                .set_layouts(std::slice::from_ref(&self.egui_desc_layout)),
                        )
                        .map_err(|e| format!("alloc vgui desc set: {e}"))?[0];
                    let sampler = if linear_filter {
                        self.lm_sampler
                    } else {
                        self.vgui_nearest_sampler
                    };
                    let img_info = [vk::DescriptorImageInfo::default()
                        .sampler(sampler)
                        .image_view(img.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                    let write = [vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&img_info)];
                    self.device.update_descriptor_sets(&write, &[]);
                    created.push((img.image, width, height, rgba));
                    self.vgui_textures
                        .insert(tex_id, EguiTexture { img, desc_set });
                }

                // Batch-copy all newly created VGUI textures through the pre-faulted `StagingRing`
                if !created.is_empty() {
                    let align64 = |v: u64| (v + 63) & !63;
                    let ring = ensure_staging_ring(
                        &mut self.staging_ring,
                        &self.device,
                        &self.mem_props,
                        self.cmd_pool,
                    )?;
                    let mut idx = 0usize;
                    while idx < created.len() {
                        let first_sz = align64(created[idx].3.len() as u64);
                        if first_sz > ring.slot_size {
                            let (img, w, h, rgba) = created[idx];
                            upload_image_full(
                                &self.device,
                                &self.mem_props,
                                self.cmd_pool,
                                self.queue,
                                img,
                                w,
                                h,
                                rgba,
                            )?;
                            idx += 1;
                            continue;
                        }
                        let mut end = idx;
                        let mut batch_bytes = 0u64;
                        while end < created.len() {
                            let sz = align64(created[end].3.len() as u64);
                            if batch_bytes + sz > ring.slot_size {
                                break;
                            }
                            batch_bytes += sz;
                            end += 1;
                        }
                        let slot = ring.acquire_slot(&self.device)?;
                        let mapped = ring.bufs[slot].mapped;
                        let src_buf = ring.bufs[slot].buffer;
                        let mut direct_copies: Vec<DirectCopy> = Vec::with_capacity(end - idx);
                        let mut copies: Vec<(vk::Image, vk::BufferImageCopy)> =
                            Vec::with_capacity(end - idx);
                        let mut off = 0u64;
                        for &(img, w, h, rgba) in &created[idx..end] {
                            enqueue_direct_copy(&mut direct_copies, rgba, mapped.add(off as usize));
                            copies.push((
                                img,
                                vk::BufferImageCopy::default()
                                    .buffer_offset(off)
                                    .image_subresource(vk::ImageSubresourceLayers {
                                        aspect_mask: vk::ImageAspectFlags::COLOR,
                                        mip_level: 0,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    })
                                    .image_extent(vk::Extent3D {
                                        width: w,
                                        height: h,
                                        depth: 1,
                                    }),
                            ));
                            off += align64(rgba.len() as u64);
                        }
                        parallel_stage_copy_direct(&direct_copies, batch_bytes);
                        let dev = &self.device;
                        ring.submit_slot(dev, self.queue, slot, |cmd| {
                            let to_dst: Vec<_> = copies
                                .iter()
                                .map(|&(img, _)| {
                                    image_barrier(
                                        img,
                                        vk::ImageLayout::UNDEFINED,
                                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                        vk::PipelineStageFlags2::TOP_OF_PIPE,
                                        vk::AccessFlags2::NONE,
                                        vk::PipelineStageFlags2::COPY,
                                        vk::AccessFlags2::TRANSFER_WRITE,
                                    )
                                })
                                .collect();
                            dev.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                            );
                            for &(img, reg) in &copies {
                                dev.cmd_copy_buffer_to_image(
                                    cmd,
                                    src_buf,
                                    img,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    std::slice::from_ref(&reg),
                                );
                            }
                            let to_read: Vec<_> = copies
                                .iter()
                                .map(|&(img, _)| {
                                    image_barrier(
                                        img,
                                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                        vk::PipelineStageFlags2::COPY,
                                        vk::AccessFlags2::TRANSFER_WRITE,
                                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                                    )
                                })
                                .collect();
                            dev.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                            );
                        })?;
                        ring.needs_render_sync = true;
                        idx = end;
                    }
                }
            }

            for up in uploads {
                if let VguiTextureUpload::AtlasSubRect(r) = up {
                    if let Some(existing) = self.vgui_textures.get(&VGUI_TEX_FONT_ATLAS) {
                        self.pending_atlas_copies.push(PendingAtlasCopy {
                            image: existing.img.image,
                            x: r.x as i32,
                            y: r.y as i32,
                            w: r.w,
                            h: r.h,
                            rgba: r.rgba.clone(),
                        });
                    }
                }
            }
            Ok(())
        }
    }

    /// Release all VGUI2 GPU textures (e.g. when switching or hot-reloading a TF2 HUD).
    pub fn clear_vgui_textures(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for (_, tex) in self.vgui_textures.drain() {
                self.pending_atlas_copies
                    .retain(|c| c.image != tex.img.image);
                destroy_image(&self.device, &tex.img);
                let _ = self
                    .device
                    .free_descriptor_sets(self.vgui_desc_pool, &[tex.desc_set]);
            }
        }
    }

    fn stage_vgui_frame(&mut self, fi: usize, vgui_data: Option<&VguiFrameBatch>) {
        let fb_ext = (self.swapchain_extent.width, self.swapchain_extent.height);
        let frame = &mut self.frames[fi];
        let Some(data) = vgui_data else {
            frame.vgui_calls.clear();
            frame.vgui_gen = 0;
            return;
        };
        if data.generation != 0 && frame.vgui_gen == data.generation && frame.vgui_extent == fb_ext {
            return;
        }
        frame.vgui_calls.clear();
        frame.vgui_gen = data.generation;
        frame.vgui_extent = fb_ext;
        if data.calls.is_empty() || data.vertices.is_empty() || data.indices.is_empty() {
            return;
        }
        let v_cnt = data.vertices.len().min(MAX_VGUI_VERTS);
        let i_cnt = data.indices.len().min(MAX_VGUI_INDICES);
        frame.vgui_screen = data.screen_size;
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.vertices.as_ptr(),
                frame.vgui_vb.mapped as *mut VguiGpuVertex,
                v_cnt,
            );
            std::ptr::copy_nonoverlapping(
                data.indices.as_ptr(),
                frame.vgui_ib.mapped as *mut u32,
                i_cnt,
            );
        }
        for call in &data.calls {
            if (call.first_index + call.index_count) as usize <= i_cnt {
                frame.vgui_calls.push(*call);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn prepare_frame_uploads(
        &mut self,
        fi: usize,
        view_proj: Mat4,
        cam_pos: [f32; 3],
        cam_fwd: [f32; 3],
        time_secs: f32,
        sky3d_view: Option<Sky3dView>,
        vm_view_proj: Option<Mat4>,
        portrait: Option<PortraitPass<'_>>,
        glow_draws: &[GlowDraw],
        submodel_draws: &[SubmodelDraw],
        model_draws: &[ModelDraw],
        shadow_casters: &[PlayerShadowCaster],
        bone_mats: &[[[f32; 4]; 3]],
        fx_verts: &[FxVertex],
        vm_fx_verts: &[FxVertex],
        dlights: &[DynamicLight],
        instances: &[EntityInstance],
        hud_verts: &[HudVertex],
        vgui_data: Option<&VguiFrameBatch>,
        egui_data: Option<&EguiDrawData<'_>>,
        visuals: &VisualFrameState<'_>,
    ) -> PreparedFrame {
        unsafe {
            {
                let frame = &mut self.frames[fi];
                let bone_count = bone_mats.len().min(MAX_BONE_MATRICES);
                if bone_count > 0 {
                    std::ptr::copy_nonoverlapping(
                        bone_mats.as_ptr() as *const u8,
                        frame.bone_buf.mapped,
                        bone_count * size_of::<[[f32; 4]; 3]>(),
                    );
                }
                let fx_count = fx_verts.len().min(MAX_FX_VERTS);
                if fx_count > 0 {
                    std::ptr::copy_nonoverlapping(
                        fx_verts.as_ptr() as *const u8,
                        frame.fx_buf.mapped,
                        fx_count * size_of::<FxVertex>(),
                    );
                }
                let vm_fx_count = vm_fx_verts.len().min(MAX_FX_VERTS.saturating_sub(fx_count));
                if vm_fx_count > 0 {
                    std::ptr::copy_nonoverlapping(
                        vm_fx_verts.as_ptr() as *const u8,
                        frame.fx_buf.mapped.add(fx_count * size_of::<FxVertex>()),
                        vm_fx_count * size_of::<FxVertex>(),
                    );
                }
                let inst_count = instances.len().min(MAX_ENTITY_INSTANCES);
                if inst_count > 0 {
                    std::ptr::copy_nonoverlapping(
                        instances.as_ptr() as *const u8,
                        frame.inst_buf.mapped,
                        inst_count * size_of::<EntityInstance>(),
                    );
                }
                let hud_count = hud_verts.len().min(MAX_HUD_VERTS);
                if hud_count > 0 {
                    std::ptr::copy_nonoverlapping(
                        hud_verts.as_ptr() as *const u8,
                        frame.hud_buf.mapped,
                        hud_count * size_of::<HudVertex>(),
                    );
                }

                // Stage pending VGUI2/egui glyph-atlas sub-rect copies into per-frame mapped buffer (ZERO stall!)
                frame.atlas_copies.clear();
                if !self.pending_atlas_copies.is_empty() {
                    let mut off = 0u64;
                    let mut consumed = 0usize;
                    for c in &self.pending_atlas_copies {
                        let aligned = (off + 15) & !15;
                        let sz = c.rgba.len() as u64;
                        if aligned + sz > ATLAS_STAGE_SIZE {
                            break;
                        }
                        if sz > 0 {
                            std::ptr::copy_nonoverlapping(
                                c.rgba.as_ptr(),
                                frame.atlas_stage_buf.mapped.add(aligned as usize),
                                c.rgba.len(),
                            );
                            frame.atlas_copies.push((
                                c.image,
                                vk::BufferImageCopy {
                                    buffer_offset: aligned,
                                    buffer_row_length: 0,
                                    buffer_image_height: 0,
                                    image_subresource: vk::ImageSubresourceLayers {
                                        aspect_mask: vk::ImageAspectFlags::COLOR,
                                        mip_level: 0,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    },
                                    image_offset: vk::Offset3D {
                                        x: c.x,
                                        y: c.y,
                                        z: 0,
                                    },
                                    image_extent: vk::Extent3D {
                                        width: c.w,
                                        height: c.h,
                                        depth: 1,
                                    },
                                },
                            ));
                        }
                        off = aligned + sz;
                        consumed += 1;
                    }
                    if consumed == self.pending_atlas_copies.len() {
                        self.pending_atlas_copies.clear();
                    } else if consumed > 0 {
                        self.pending_atlas_copies.drain(..consumed);
                    }
                }
            }
            let bone_count = bone_mats.len().min(MAX_BONE_MATRICES) as u32;
            let fx_count = fx_verts.len().min(MAX_FX_VERTS);
            let vm_fx_count = vm_fx_verts.len().min(MAX_FX_VERTS.saturating_sub(fx_count));
            let inst_count = instances.len().min(MAX_ENTITY_INSTANCES);
            let hud_count = hud_verts.len().min(MAX_HUD_VERTS);

            self.stage_vgui_frame(fi, vgui_data);
            self.stage_egui_frame(fi, egui_data);
            let hud_draws_portrait = self.frames[fi]
                .vgui_calls
                .iter()
                .any(|c| c.tex_id == VGUI_TEX_CLASS_PORTRAIT);
            let egui_screen = egui_data.map(|d| d.screen_size_points).unwrap_or([1.0, 1.0]);

            // Extract Reverse-Z 6-plane frustum and conservatively cull dynamic point lights
            let is_vanilla = visuals.is_vanilla();
            let vcfg = visuals.config;
            let use_custom_world = !is_vanilla && vcfg.needs_world_custom_shaders();
            let mut eff_env = if is_vanilla {
                self.bsp_env
            } else {
                apply_env_overrides(&self.bsp_env, vcfg)
            };
            let dl_int = if is_vanilla { 1.0 } else { vcfg.dlight_intensity.max(0.0) };
            let dl_rad = if is_vanilla { 1.0 } else { vcfg.dlight_radius_scale.clamp(0.1, 4.0) };
            let frustum = Frustum::from_view_proj(view_proj);
            let mut main_dlights = [DynamicLight::default(); MAX_DYNAMIC_LIGHTS];
            let mut main_dl_len = 0usize;
            for dl in dlights {
                let r = dl.radius * dl_rad;
                if frustum.sphere_visible(dl.pos, r) {
                    let mut sdl = *dl;
                    sdl.radius = r;
                    if dl_int != 1.0 {
                        sdl.color[0] *= dl_int;
                        sdl.color[1] *= dl_int;
                        sdl.color[2] *= dl_int;
                    }
                    main_dlights[main_dl_len] = sdl;
                    main_dl_len += 1;
                    if main_dl_len == MAX_DYNAMIC_LIGHTS {
                        break;
                    }
                }
            }

            let cam_bits = [cam_pos[0].to_bits(), cam_pos[1].to_bits(), cam_pos[2].to_bits()];
            if !self.cached_probe_valid || self.cached_probe_cam_pos != cam_bits {
                let (len, cc) = self
                    .bsp_tree
                    .nearest_cubemap_probes_and_closest(cam_pos, &mut self.cached_probes);
                self.cached_probes_len = len;
                self.cached_cam_cubemap = cc;
                self.cached_probe_cam_pos = cam_bits;
                self.cached_probe_valid = true;
            }
            let near_probes = &self.cached_probes[..self.cached_probes_len];
            let cam_cubemap = self.cached_cam_cubemap;
            let fx_override = if self.has_fx_bank_textures {
                Some(self.fx_legacy_ids)
            } else {
                None
            };
            let rt_active_this_frame = !is_vanilla
                && vcfg.rt_any_enabled()
                && self.rt_ctx.is_some()
                && (self.world_index_count > 0
                    || (vcfg.rt_dynamic_models && !model_draws.is_empty()));
            let world_style = if use_custom_world {
                Some(GpuWorldStyle::from_config(vcfg, rt_active_this_frame))
            } else {
                None
            };

            // Apply Valve directional dual-color fog blend (`fogblend` / `fogcolor2`) for this view angle!
            eff_env.fog_color = crate::bsp::eval_valve_fog_color(
                eff_env.fog_color,
                eff_env.fog_color2,
                eff_env.fog_dir,
                eff_env.fog_blend,
                cam_fwd,
            );

            // Direct host write into per-frame ReBAR `scene_ubo` slots:
            // slot 0 = main camera, slot 1 = 16x 3D skybox, slot 2 = POV viewmodel, slot 3 = 3D HUD portrait
            let base_slot = fi * SCENE_UBO_SLOTS_PER_FRAME;
            let main_ubo = SceneUniforms::from_env(
                &eff_env,
                fx_override,
                cam_pos,
                view_proj,
                time_secs,
                &main_dlights[..main_dl_len],
                near_probes,
                cam_cubemap,
            );
            let main_ptr = self.scene_ubo.mapped.add(base_slot * SCENE_UBO_STRIDE as usize);
            std::ptr::copy_nonoverlapping(
                &main_ubo as *const SceneUniforms as *const u8,
                main_ptr,
                size_of::<SceneUniforms>(),
            );
            if let Some(ref ws) = world_style {
                std::ptr::copy_nonoverlapping(
                    ws as *const GpuWorldStyle as *const u8,
                    main_ptr.add(size_of::<SceneUniforms>()),
                    size_of::<GpuWorldStyle>(),
                );
            }

            if let (Some(sc), Some(sv)) = (self.sky_camera.as_ref(), sky3d_view) {
                let sky_ubo = SceneUniforms::for_sky3d(
                    &eff_env,
                    sc,
                    sv.cam_pos,
                    cam_fwd,
                    sv.view_proj,
                    time_secs,
                );
                let sky_ptr = self
                    .scene_ubo
                    .mapped
                    .add((base_slot + 1) * SCENE_UBO_STRIDE as usize);
                std::ptr::copy_nonoverlapping(
                    &sky_ubo as *const SceneUniforms as *const u8,
                    sky_ptr,
                    size_of::<SceneUniforms>(),
                );
                if let Some(ref ws) = world_style {
                    std::ptr::copy_nonoverlapping(
                        ws as *const GpuWorldStyle as *const u8,
                        sky_ptr.add(size_of::<SceneUniforms>()),
                        size_of::<GpuWorldStyle>(),
                    );
                }
            }

            if let Some(vm_vp) = vm_view_proj {
                let mut vm_dlights = [DynamicLight::default(); MAX_DYNAMIC_LIGHTS];
                let mut vm_dl_len = 0usize;
                for dl in dlights {
                    let dx = dl.pos[0] - cam_pos[0];
                    let dy = dl.pos[1] - cam_pos[1];
                    let dz = dl.pos[2] - cam_pos[2];
                    let r = dl.radius * dl_rad;
                    let reach = r + 64.0;
                    if dx * dx + dy * dy + dz * dz <= reach * reach {
                        let mut sdl = *dl;
                        sdl.radius = r;
                        if dl_int != 1.0 {
                            sdl.color[0] *= dl_int;
                            sdl.color[1] *= dl_int;
                            sdl.color[2] *= dl_int;
                        }
                        vm_dlights[vm_dl_len] = sdl;
                        vm_dl_len += 1;
                        if vm_dl_len == MAX_DYNAMIC_LIGHTS {
                            break;
                        }
                    }
                }
                let mut vm_ubo = SceneUniforms::from_env(
                    &eff_env,
                    fx_override,
                    cam_pos,
                    vm_vp,
                    time_secs,
                    &vm_dlights[..vm_dl_len],
                    near_probes,
                    cam_cubemap,
                );
                // Mark bit 30 so `model.frag` STYLE_CUSTOM knows this is the POV viewmodel pass
                vm_ubo.dlight_info[3] |= 0x4000_0000;
                let vm_ptr = self
                    .scene_ubo
                    .mapped
                    .add((base_slot + 2) * SCENE_UBO_STRIDE as usize);
                std::ptr::copy_nonoverlapping(
                    &vm_ubo as *const SceneUniforms as *const u8,
                    vm_ptr,
                    size_of::<SceneUniforms>(),
                );
                if let Some(ref ws) = world_style {
                    std::ptr::copy_nonoverlapping(
                        ws as *const GpuWorldStyle as *const u8,
                        vm_ptr.add(size_of::<SceneUniforms>()),
                        size_of::<GpuWorldStyle>(),
                    );
                }
            }

            let mut portrait_dirty = false;
            let mut portrait_need_sync = false;
            if let Some(port) = portrait {
                if !port.draws.is_empty() && hud_draws_portrait {
                    let mut h = 0xCBF2_9CE4_8422_2325u64;
                    #[inline]
                    fn mix_u64(h: &mut u64, v: u64) {
                        *h ^= v;
                        *h = h.wrapping_mul(0x100_0000_01B3);
                    }
                    for col in &port.view_proj.0 {
                        for &f in col {
                            mix_u64(&mut h, f.to_bits() as u64);
                        }
                    }
                    mix_u64(&mut h, port.draws.len() as u64);
                    let mut any_time_dep = false;
                    let mut min_bone_off = usize::MAX;
                    for md in port.draws {
                        if md.slice.index_count == 0 {
                            continue;
                        }
                        if !self.model_slice_is_fast(md) {
                            any_time_dep = true;
                        }
                        if md.bone_offset != u32::MAX {
                            min_bone_off = min_bone_off.min(md.bone_offset as usize);
                        }
                        mix_u64(
                            &mut h,
                            (md.slice.first_index as u64) | ((md.slice.index_count as u64) << 32),
                        );
                        mix_u64(
                            &mut h,
                            (md.blend as u64)
                                | ((md.bone_offset as u64) << 8)
                                | ((md.override_mat_id as u64) << 40)
                                | ((md.invuln_state as u64) << 56)
                                | ((md.has_item_paint as u64) << 63),
                        );
                        mix_u64(&mut h, md.cubemap_id as u64);
                        for col in &md.model_mat {
                            for &f in col {
                                mix_u64(&mut h, f.to_bits() as u64);
                            }
                        }
                        for &f in &[
                            md.tint[0],
                            md.tint[1],
                            md.tint[2],
                            md.uber_glow,
                            md.burn_level,
                            md.amb_top[0],
                            md.amb_top[1],
                            md.amb_top[2],
                            md.sun_vis,
                            md.amb_bot[0],
                            md.amb_bot[1],
                            md.amb_bot[2],
                        ] {
                            mix_u64(&mut h, f.to_bits() as u64);
                        }
                    }
                    if any_time_dep {
                        mix_u64(&mut h, time_secs.to_bits() as u64);
                    }
                    if min_bone_off < bone_mats.len() {
                        for bm in &bone_mats[min_bone_off..] {
                            for row in bm {
                                for &f in row {
                                    mix_u64(&mut h, f.to_bits() as u64);
                                }
                            }
                        }
                    }
                    if self.portrait_cache_valid && h == self.portrait_cache_hash {
                        if self.portrait_cache_sync_left > 0 {
                            portrait_need_sync = true;
                            self.portrait_cache_sync_left -= 1;
                        }
                    } else {
                        portrait_dirty = true;
                        self.portrait_cache_hash = h;
                        self.portrait_cache_valid = true;
                        self.portrait_cache_sync_left = FRAMES_IN_FLIGHT.saturating_sub(1);
                        let port_ubo = SceneUniforms::for_portrait(port.view_proj, time_secs);
                        std::ptr::copy_nonoverlapping(
                            &port_ubo as *const SceneUniforms as *const u8,
                            self.scene_ubo
                                .mapped
                                .add((base_slot + 3) * SCENE_UBO_STRIDE as usize),
                            size_of::<SceneUniforms>(),
                        );
                    }
                }
            }

            // Single BSP walk resolves BOTH active PVS stage AND leaf cluster!
            let (cam_stage, cam_cluster) = self.bsp_tree.stage_and_cluster_for_pos(cam_pos);
            if let Some(st) = cam_stage {
                if st < self.stages.len() {
                    self.last_stage = st;
                }
            }
            if cam_cluster != self.cached_pvs_cluster {
                self.cached_pvs_cluster = cam_cluster;
                if cam_cluster >= 0 {
                    if !self
                        .bsp_tree
                        .decompress_pvs_into(cam_cluster as usize, &mut self.cached_pvs_bits)
                    {
                        self.cached_pvs_bits.clear();
                    }
                } else {
                    self.cached_pvs_bits.clear();
                }
            }
            let pvs_valid = self.cached_pvs_cluster >= 0 && !self.cached_pvs_bits.is_empty();

            // Frustum-cull moving brush submodels once per frame
            self.visible_submodels.clear();
            for (si, sd) in submodel_draws.iter().enumerate() {
                if let Some(sm) = self.submodels.get(sd.model_idx) {
                    if sm.bound_radius > 0.0 {
                        let m = &sd.model_mat;
                        let c = sm.bound_center;
                        let wc = [
                            m[0][0] * c[0] + m[1][0] * c[1] + m[2][0] * c[2] + m[3][0],
                            m[0][1] * c[0] + m[1][1] * c[1] + m[2][1] * c[2] + m[3][1],
                            m[0][2] * c[0] + m[1][2] * c[1] + m[2][2] * c[2] + m[3][2],
                        ];
                        let sx = (m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[0][2] * m[0][2]).sqrt();
                        if !frustum.sphere_visible(wc, sm.bound_radius * sx.max(1.0)) {
                            continue;
                        }
                    }
                    self.visible_submodels.push(si);
                }
            }

            // Frustum-cull & single-pass partition of `model_draws` by blend pass, then
            // sort opaque buckets front-to-back to maximize RADV Hi-Z early rejection!
            for v in &mut self.model_pass_idx {
                v.clear();
            }
            for (i, md) in model_draws.iter().enumerate() {
                if md.slice.index_count == 0 {
                    continue;
                }
                if md.bound_radius > 0.0 && !frustum.sphere_visible(md.bound_center, md.bound_radius)
                {
                    continue;
                }
                let bucket = if md.invuln_state >= 16 {
                    5
                } else {
                    match md.blend {
                        ModelBlendPass::Opaque => 0,
                        ModelBlendPass::OpaqueNoCull => 1,
                        ModelBlendPass::Translucent => 2,
                        ModelBlendPass::Additive => 3,
                        ModelBlendPass::Mod2x => 4,
                    }
                };
                self.model_pass_idx[bucket].push(i);
            }
            for bucket in 0..2 {
                let idxs = &mut self.model_pass_idx[bucket];
                let n = idxs.len();
                if n > 2 {
                    // Precompute squared camera distance once per visible model into compact 64-bit
                    // keys `(dist2_bits << 32) | idx` (dist2 >= 0 so IEEE-754 u32 order == f32 order!),
                    // eliminating O(N log N) random 160B `ModelDraw` loads during sorting!
                    if n <= 512 {
                        let mut keys = [0u64; 512];
                        for (k, &mi) in idxs.iter().enumerate() {
                            let c = model_draws[mi].bound_center;
                            let dx = c[0] - cam_pos[0];
                            let dy = c[1] - cam_pos[1];
                            let dz = c[2] - cam_pos[2];
                            let d2 = dx * dx + dy * dy + dz * dz;
                            keys[k] = ((d2.to_bits() as u64) << 32) | (mi as u64);
                        }
                        keys[..n].sort_unstable();
                        for k in 0..n {
                            idxs[k] = (keys[k] & 0xFFFF_FFFF) as usize;
                        }
                    } else {
                        let mut keys: Vec<u64> = idxs
                            .iter()
                            .map(|&mi| {
                                let c = model_draws[mi].bound_center;
                                let dx = c[0] - cam_pos[0];
                                let dy = c[1] - cam_pos[1];
                                let dz = c[2] - cam_pos[2];
                                let d2 = dx * dx + dy * dy + dz * dz;
                                ((d2.to_bits() as u64) << 32) | (mi as u64)
                            })
                            .collect();
                        keys.sort_unstable();
                        for (dst, &k) in idxs.iter_mut().zip(&keys) {
                            *dst = (k & 0xFFFF_FFFF) as usize;
                        }
                    }
                }
            }

            // Frustum-cull `glow_draws` AND emit a tight 64x36 pixel-padded screen quad mesh
            // for `glow_composite` plus exact UV bounds for tight `render_area` in `record_glow_mask_pass`
            // (cuts 85-99% of 33-tap halo fetches & 4x MSAA clear/resolve bandwidth with 100% bit-exact parity!)
            self.visible_glow_idx.clear();
            let mut tile_rows = [0u64; GLOW_TILE_ROWS];
            let mut full_screen_glow = false;
            let vp_m = view_proj.0;
            // Conservative pixel padding covering max halo radius (2.70 * 1.35 = 3.65 px)
            let pad_u = (8.0 / (self.swapchain_extent.width.max(1) as f32)).max(0.007);
            let pad_v = (8.0 / (self.swapchain_extent.height.max(1) as f32)).max(0.012);
            for (gi, gd) in glow_draws.iter().enumerate() {
                if gd.slice.index_count == 0 {
                    continue;
                }
                if gd.bound_radius > 0.0 && !frustum.sphere_visible(gd.bound_center, gd.bound_radius)
                {
                    continue;
                }
                self.visible_glow_idx.push(gi);
                if full_screen_glow {
                    continue;
                }
                if gd.bound_radius <= 0.0 {
                    full_screen_glow = true;
                    continue;
                }
                let c = gd.bound_center;
                let r = gd.bound_radius;
                let pad_r = r + 4.5;
                if (cam_pos[0] - c[0]).abs() <= pad_r
                    && (cam_pos[1] - c[1]).abs() <= pad_r
                    && (cam_pos[2] - c[2]).abs() <= pad_r
                {
                    full_screen_glow = true;
                    continue;
                }
                // Project the 8 AABB corners and clip the 12 edges against near plane `cw = 0.01`
                // so nearby teammates/carts get a tight clipped screen rect instead of full-screen glow!
                const NEAR_W: f32 = 0.01;
                const EDGES: [(usize, usize); 12] = [
                    (0, 1), (2, 3), (4, 5), (6, 7),
                    (0, 2), (1, 3), (4, 6), (5, 7),
                    (0, 4), (1, 5), (2, 6), (3, 7),
                ];
                let mut clip = [[0.0f32; 3]; 8];
                let mut idx = 0usize;
                for sx in [-r, r] {
                    for sy in [-r, r] {
                        for sz in [-r, r] {
                            let px = c[0] + sx;
                            let py = c[1] + sy;
                            let pz = c[2] + sz;
                            clip[idx] = [
                                vp_m[0][0] * px + vp_m[1][0] * py + vp_m[2][0] * pz + vp_m[3][0],
                                vp_m[0][1] * px + vp_m[1][1] * py + vp_m[2][1] * pz + vp_m[3][1],
                                vp_m[0][3] * px + vp_m[1][3] * py + vp_m[2][3] * pz + vp_m[3][3],
                            ];
                            idx += 1;
                        }
                    }
                }
                let mut min_x = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut min_y = f32::INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                let mut any_in = false;
                for &[cx, cy, cw] in &clip {
                    if cw > NEAR_W {
                        let inv_w = 1.0 / cw;
                        let nx = cx * inv_w;
                        let ny = cy * inv_w;
                        min_x = min_x.min(nx);
                        max_x = max_x.max(nx);
                        min_y = min_y.min(ny);
                        max_y = max_y.max(ny);
                        any_in = true;
                    }
                }
                for &(a, b) in &EDGES {
                    let ca = clip[a];
                    let cb = clip[b];
                    if (ca[2] > NEAR_W) != (cb[2] > NEAR_W) {
                        let t = (NEAR_W - ca[2]) / (cb[2] - ca[2]);
                        let nx = (ca[0] + (cb[0] - ca[0]) * t) * (1.0 / NEAR_W);
                        let ny = (ca[1] + (cb[1] - ca[1]) * t) * (1.0 / NEAR_W);
                        min_x = min_x.min(nx);
                        max_x = max_x.max(nx);
                        min_y = min_y.min(ny);
                        max_y = max_y.max(ny);
                        any_in = true;
                    }
                }
                if !any_in {
                    continue;
                }
                let u0 = (min_x * 0.5 + 0.5 - pad_u).clamp(0.0, 1.0);
                let u1 = (max_x * 0.5 + 0.5 + pad_u).clamp(0.0, 1.0);
                let v0 = (min_y * 0.5 + 0.5 - pad_v).clamp(0.0, 1.0);
                let v1 = (max_y * 0.5 + 0.5 + pad_v).clamp(0.0, 1.0);
                let tx0 = ((u0 * GLOW_TILE_COLS as f32).floor() as i32)
                    .clamp(0, (GLOW_TILE_COLS - 1) as i32) as u32;
                let tx1 = ((u1 * GLOW_TILE_COLS as f32).floor() as i32)
                    .clamp(0, (GLOW_TILE_COLS - 1) as i32) as u32;
                let ty0 = ((v0 * GLOW_TILE_ROWS as f32).floor() as i32)
                    .clamp(0, (GLOW_TILE_ROWS - 1) as i32) as usize;
                let ty1 = ((v1 * GLOW_TILE_ROWS as f32).floor() as i32)
                    .clamp(0, (GLOW_TILE_ROWS - 1) as i32) as usize;
                let span = tx1 - tx0 + 1;
                let row_mask = if span >= 64 {
                    u64::MAX
                } else {
                    ((1u64 << span) - 1) << tx0
                };
                for row in &mut tile_rows[ty0..=ty1] {
                    *row |= row_mask;
                }
            }
            let has_glow = !self.visible_glow_idx.is_empty();
            let mut glow_uv_bounds: Option<[f32; 4]> = None;
            {
                let frame = &mut self.frames[fi];
                let dst = frame.glow_tile_vb.mapped as *mut GlowTileVertex;
                let mut v_cnt = 0usize;
                if has_glow {
                    let all_set = full_screen_glow || tile_rows.iter().all(|&m| m == u64::MAX);
                    if all_set {
                        let quad = [
                            GlowTileVertex { pos: [-1.0, -1.0], uv: [0.0, 0.0] },
                            GlowTileVertex { pos: [ 1.0, -1.0], uv: [1.0, 0.0] },
                            GlowTileVertex { pos: [ 1.0,  1.0], uv: [1.0, 1.0] },
                            GlowTileVertex { pos: [-1.0, -1.0], uv: [0.0, 0.0] },
                            GlowTileVertex { pos: [ 1.0,  1.0], uv: [1.0, 1.0] },
                            GlowTileVertex { pos: [-1.0,  1.0], uv: [0.0, 1.0] },
                        ];
                        std::ptr::copy_nonoverlapping(quad.as_ptr(), dst, 6);
                        v_cnt = 6;
                        glow_uv_bounds = Some([0.0, 0.0, 1.0, 1.0]);
                    } else {
                        let inv_c = 1.0 / (GLOW_TILE_COLS as f32);
                        let inv_r = 1.0 / (GLOW_TILE_ROWS as f32);
                        let mut min_tx = GLOW_TILE_COLS as u32;
                        let mut max_tx = 0u32;
                        let mut min_ty = GLOW_TILE_ROWS;
                        let mut max_ty = 0usize;
                        for (ty, &mask0) in tile_rows.iter().enumerate() {
                            let mut m = mask0;
                            if m == 0 {
                                continue;
                            }
                            if ty < min_ty {
                                min_ty = ty;
                            }
                            max_ty = ty;
                            let v0 = ty as f32 * inv_r;
                            let v1 = (ty + 1) as f32 * inv_r;
                            let ny0 = v0 * 2.0 - 1.0;
                            let ny1 = v1 * 2.0 - 1.0;
                            while m != 0 {
                                let x0 = m.trailing_zeros();
                                let shifted = m >> x0;
                                let run = (!shifted).trailing_zeros().min(64 - x0);
                                let x1 = x0 + run;
                                if x0 < min_tx {
                                    min_tx = x0;
                                }
                                if x1 > max_tx {
                                    max_tx = x1;
                                }
                                if x1 >= 64 {
                                    m = 0;
                                } else {
                                    m &= !(((1u64 << run) - 1) << x0);
                                }
                                let u0 = x0 as f32 * inv_c;
                                let u1 = x1 as f32 * inv_c;
                                let nx0 = u0 * 2.0 - 1.0;
                                let nx1 = u1 * 2.0 - 1.0;
                                let quad = [
                                    GlowTileVertex { pos: [nx0, ny0], uv: [u0, v0] },
                                    GlowTileVertex { pos: [nx1, ny0], uv: [u1, v0] },
                                    GlowTileVertex { pos: [nx1, ny1], uv: [u1, v1] },
                                    GlowTileVertex { pos: [nx0, ny0], uv: [u0, v0] },
                                    GlowTileVertex { pos: [nx1, ny1], uv: [u1, v1] },
                                    GlowTileVertex { pos: [nx0, ny1], uv: [u0, v1] },
                                ];
                                std::ptr::copy_nonoverlapping(quad.as_ptr(), dst.add(v_cnt), 6);
                                v_cnt += 6;
                            }
                        }
                        if v_cnt > 0 {
                            glow_uv_bounds = Some([
                                min_tx as f32 * inv_c,
                                min_ty as f32 * inv_r,
                                max_tx as f32 * inv_c,
                                (max_ty + 1) as f32 * inv_r,
                            ]);
                        }
                    }
                }
                frame.glow_tile_vert_count = v_cnt as u32;
            }

            // Build per-player hardware depth shadow atlas slots + 32x32 XY bitmask grid.
            // In Hybrid RT full-shadow mode, skip the shadow atlas rasterization (`header.x = 0`)
            // and populate ONLY the conservative 32x32 XY shadow-prism culling mask (`header.z = 1/2`)
            // so `world_rt_*.frag` rejects 85-95% of non-shadowed pixels with 0 RT rays!
            let rt_full_shadows =
                rt_active_this_frame && (vcfg.pt_enabled || vcfg.rt_sun_shadows >= 0.99);
            if rt_full_shadows && !vcfg.pt_enabled {
                self.prepare_rt_shadow_cull_grid(
                    fi,
                    &eff_env,
                    &frustum,
                    submodel_draws,
                    model_draws,
                    vcfg.rt_dynamic_models,
                    vcfg.rt_shadow_softness,
                );
            } else {
                self.prepare_player_shadows(
                    fi,
                    &eff_env,
                    cam_pos,
                    &frustum,
                    model_draws,
                    if rt_full_shadows { &[] } else { shadow_casters },
                );
            }

            let mut dlights_hash = (main_dl_len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for dl in &main_dlights[..main_dl_len] {
                for &v in &[
                    dl.pos[0],
                    dl.pos[1],
                    dl.pos[2],
                    dl.radius,
                    dl.color[0],
                    dl.color[1],
                    dl.color[2],
                ] {
                    dlights_hash ^= v.to_bits() as u64;
                    dlights_hash = dlights_hash.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                }
            }

            PreparedFrame {
                frustum,
                cam_cubemap,
                pvs_valid,
                has_glow,
                glow_uv_bounds,
                portrait_dirty,
                portrait_need_sync,
                fx_count,
                vm_fx_count,
                inst_count,
                hud_count,
                bone_count,
                egui_screen,
                dlights_hash,
            }
        }
    }

    /// Build up to `MAX_PLAYER_SHADOWS` (32) tight per-player shadow atlas projections,
    /// populate the `32x32` XY bitmask culling grid, and write `ShadowBufferData` linearly
    /// into persistently mapped per-frame ReBAR memory.
    unsafe fn prepare_player_shadows(
        &mut self,
        fi: usize,
        env_in: &BspEnvironment,
        cam_pos: [f32; 3],
        frustum: &Frustum,
        model_draws: &[ModelDraw],
        shadow_casters: &[PlayerShadowCaster],
    ) {
        self.active_shadows.clear();
        self.model_shadow_slot.clear();
        self.model_shadow_slot.resize(model_draws.len(), 0);

        let env = *env_in;
        if env.shadows_disabled || shadow_casters.is_empty() {
            unsafe {
                let dst = self.frames[fi].shadow_buf.mapped as *mut ShadowBufferData;
                std::ptr::write_bytes(dst as *mut u8, 0, size_of::<[u32; 4]>());
                (*dst).shadow_dir_pad = [
                    env.shadow_dir[0],
                    env.shadow_dir[1],
                    env.shadow_dir[2],
                    1.0 / (SHADOW_ATLAS_COLS as f32),
                ];
                (*dst).shadow_col_pad = [
                    env.shadow_color[0],
                    env.shadow_color[1],
                    env.shadow_color[2],
                    1.0 / (SHADOW_ATLAS_ROWS as f32),
                ];
            }
            return;
        }

        let fwd = env.shadow_dir;
        let ref_up = if fwd[2].abs() > 0.98 {
            [0.0f32, 1.0, 0.0]
        } else {
            [0.0f32, 0.0, 1.0]
        };
        let r_raw = cross3(ref_up, fwd);
        let r_len = len3(r_raw).max(1e-6);
        let right = [r_raw[0] / r_len, r_raw[1] / r_len, r_raw[2] / r_len];
        let up = cross3(fwd, right);

        let eff_dist = env.shadow_max_dist.clamp(45.0, 120.0);
        let max_d2 = SHADOW_MAX_CAM_DIST * SHADOW_MAX_CAM_DIST;
        let inv_fade_span = 1.0 / (SHADOW_MAX_CAM_DIST - SHADOW_FADE_START_DIST).max(1.0);

        self.shadow_cands.clear();

        for c in shadow_casters {
            if c.draw_count == 0 {
                continue;
            }
            let center_z = if c.ducking { 32.0 } else { 42.0 };
            let hx = 56.0f32;
            let hy = 56.0f32;
            let hz = if c.ducking { 44.0 } else { 54.0 };
            let box_center = [c.origin[0], c.origin[1], c.origin[2] + center_z];

            let dx = box_center[0] - cam_pos[0];
            let dy = box_center[1] - cam_pos[1];
            let dz = box_center[2] - cam_pos[2];
            let dist2 = dx * dx + dy * dy + dz * dz;
            if dist2 >= max_d2 {
                continue;
            }

            let half_x = hx * right[0].abs() + hy * right[1].abs() + hz * right[2].abs() + 6.0;
            let half_y = hx * up[0].abs() + hy * up[1].abs() + hz * up[2].abs() + 6.0;
            let half_z_caster = hx * fwd[0].abs() + hy * fwd[1].abs() + hz * fwd[2].abs();

            let d_feet = -center_z * fwd[2];
            // Start falloff smoothly just below the caster's feet so standing shadows soften
            // naturally over `shadow_max_dist` without projecting a hard full-body silhouette.
            let falloff_start_rel = half_z_caster.max(d_feet + 6.0);
            let falloff_end_rel = falloff_start_rel + eff_dist;
            let z_near_rel = -half_z_caster - 8.0;
            let z_far_rel = falloff_end_rel + 4.0;
            let z_span = (z_far_rel - z_near_rel).max(1.0);

            // Oriented shadow volume world-space AABB for frustum culling & XY bitmask grid
            let z_mid = 0.5 * (-half_z_caster + falloff_end_rel);
            let z_half = 0.5 * (falloff_end_rel + half_z_caster);
            let vc = [
                box_center[0] + fwd[0] * z_mid,
                box_center[1] + fwd[1] * z_mid,
                box_center[2] + fwd[2] * z_mid,
            ];
            let ex = half_x * right[0].abs() + half_y * up[0].abs() + z_half * fwd[0].abs();
            let ey = half_x * right[1].abs() + half_y * up[1].abs() + z_half * fwd[1].abs();
            let ez = half_x * right[2].abs() + half_y * up[2].abs() + z_half * fwd[2].abs();
            let vol_mins = [vc[0] - ex, vc[1] - ey, vc[2] - ez];
            let vol_maxs = [vc[0] + ex, vc[1] + ey, vc[2] + ez];

            if !frustum.aabb_visible(vol_mins, vol_maxs) {
                continue;
            }

            let dist = dist2.sqrt();
            let dist_fade = 1.0 - ((dist - SHADOW_FADE_START_DIST) * inv_fade_span).clamp(0.0, 1.0);
            if dist_fade <= 0.005 {
                continue;
            }

            let inv_hx = 1.0 / half_x;
            let inv_hy = 1.0 / half_y;
            let inv_zs = 1.0 / z_span;
            let z_near_abs = dot3(box_center, fwd) + z_near_rel;

            let light_vp = Mat4([
                [right[0] * inv_hx, up[0] * inv_hy, fwd[0] * inv_zs, 0.0],
                [right[1] * inv_hx, up[1] * inv_hy, fwd[1] * inv_zs, 0.0],
                [right[2] * inv_hx, up[2] * inv_hy, fwd[2] * inv_zs, 0.0],
                [
                    -dot3(box_center, right) * inv_hx,
                    -dot3(box_center, up) * inv_hy,
                    -z_near_abs * inv_zs,
                    1.0,
                ],
            ]);

            let half_inv_hx = 0.5 * inv_hx;
            let half_inv_hy = 0.5 * inv_hy;
            let falloff_start_z = (falloff_start_rel - z_near_rel) * inv_zs;
            let falloff_end_z = (falloff_end_rel - z_near_rel) * inv_zs;
            let inv_falloff_span_z = 1.0 / (falloff_end_z - falloff_start_z).max(1e-4);

            let gpu = GpuPlayerShadow {
                row_u: [
                    right[0] * half_inv_hx,
                    right[1] * half_inv_hx,
                    right[2] * half_inv_hx,
                    0.5 - dot3(box_center, right) * half_inv_hx,
                ],
                row_v: [
                    up[0] * half_inv_hy,
                    up[1] * half_inv_hy,
                    up[2] * half_inv_hy,
                    0.5 - dot3(box_center, up) * half_inv_hy,
                ],
                row_z: [
                    fwd[0] * inv_zs,
                    fwd[1] * inv_zs,
                    fwd[2] * inv_zs,
                    -z_near_abs * inv_zs,
                ],
                tile_falloff: [0.0, 0.0, falloff_start_z, inv_falloff_span_z],
                params: [0.85 * inv_zs, dist_fade * 0.72, vol_mins[2], vol_maxs[2]],
            };

            self.shadow_cands.push(ShadowCandidate {
                dist2,
                first_draw: c.first_draw,
                draw_count: c.draw_count,
                vol_mins,
                vol_maxs,
                light_vp,
                gpu,
            });
        }

        if self.shadow_cands.is_empty() {
            unsafe {
                std::ptr::write_bytes(self.frames[fi].shadow_buf.mapped, 0, size_of::<[u32; 4]>());
            }
            return;
        }

        if self.shadow_cands.len() > MAX_PLAYER_SHADOWS {
            self.shadow_cands
                .sort_unstable_by(|a, b| a.dist2.total_cmp(&b.dist2));
            self.shadow_cands.truncate(MAX_PLAYER_SHADOWS);
        }

        let mut umin = [f32::INFINITY; 3];
        let mut umax = [f32::NEG_INFINITY; 3];
        for c in &self.shadow_cands {
            for k in 0..3 {
                if c.vol_mins[k] < umin[k] {
                    umin[k] = c.vol_mins[k];
                }
                if c.vol_maxs[k] > umax[k] {
                    umax[k] = c.vol_maxs[k];
                }
            }
        }

        let span_x = (umax[0] - umin[0]).max(1.0);
        let span_y = (umax[1] - umin[1]).max(1.0);
        let inv_cell_x = (SHADOW_GRID_RES as f32) / span_x;
        let inv_cell_y = (SHADOW_GRID_RES as f32) / span_y;

        #[repr(C)]
        struct ShadowHeader {
            header: [u32; 4],
            shadow_dir_pad: [f32; 4],
            shadow_col_pad: [f32; 4],
            grid_bounds: [f32; 4],
            union_z_max: [f32; 4],
        }
        let sh_hdr = ShadowHeader {
            header: [self.shadow_cands.len() as u32, SHADOW_GRID_RES as u32, 0, 0],
            shadow_dir_pad: [fwd[0], fwd[1], fwd[2], 1.0 / (SHADOW_ATLAS_COLS as f32)],
            shadow_col_pad: [
                env.shadow_color[0],
                env.shadow_color[1],
                env.shadow_color[2],
                1.0 / (SHADOW_ATLAS_ROWS as f32),
            ],
            grid_bounds: [umin[0], umin[1], inv_cell_x, inv_cell_y],
            union_z_max: [umin[2], umax[2], umax[0], umax[1]],
        };
        let mut grid = [0u32; SHADOW_GRID_RES * SHADOW_GRID_RES];
        let mapped = self.frames[fi].shadow_buf.mapped;
        unsafe {
            std::ptr::copy_nonoverlapping(
                &sh_hdr as *const ShadowHeader as *const u8,
                mapped,
                size_of::<ShadowHeader>(),
            );
        }
        let shadows_dst = unsafe {
            mapped.add(std::mem::offset_of!(ShadowBufferData, shadows)) as *mut GpuPlayerShadow
        };

        let max_cell = (SHADOW_GRID_RES - 1) as i32;
        for (si, c) in self.shadow_cands.iter().enumerate() {
            let tile_col = (si as u32) % SHADOW_ATLAS_COLS;
            let tile_row = (si as u32) / SHADOW_ATLAS_COLS;
            let mut g = c.gpu;
            g.tile_falloff[0] = (tile_col as f32) / (SHADOW_ATLAS_COLS as f32);
            g.tile_falloff[1] = (tile_row as f32) / (SHADOW_ATLAS_ROWS as f32);
            unsafe {
                std::ptr::write(shadows_dst.add(si), g);
            }

            let gx0 = (((c.vol_mins[0] - umin[0]) * inv_cell_x).floor() as i32).clamp(0, max_cell)
                as usize;
            let gx1 = (((c.vol_maxs[0] - umin[0]) * inv_cell_x).floor() as i32).clamp(0, max_cell)
                as usize;
            let gy0 = (((c.vol_mins[1] - umin[1]) * inv_cell_y).floor() as i32).clamp(0, max_cell)
                as usize;
            let gy1 = (((c.vol_maxs[1] - umin[1]) * inv_cell_y).floor() as i32).clamp(0, max_cell)
                as usize;
            let bit = 1u32 << si;
            for gy in gy0..=gy1 {
                let row = gy * SHADOW_GRID_RES;
                for gx in gx0..=gx1 {
                    grid[row + gx] |= bit;
                }
            }

            // Tag this player's body/weapon/wearable ModelDraws so `model.frag` excludes self-shadowing
            let start = (c.first_draw as usize).min(self.model_shadow_slot.len());
            let end = (start + c.draw_count as usize).min(self.model_shadow_slot.len());
            let slot_tag = (si + 1) as u8;
            for slot in &mut self.model_shadow_slot[start..end] {
                *slot = slot_tag;
            }

            self.active_shadows.push(ActivePlayerShadow {
                tile_col,
                tile_row,
                first_draw: c.first_draw,
                draw_count: c.draw_count,
                light_vp: c.light_vp,
            });
        }

        unsafe {
            std::ptr::copy_nonoverlapping(
                grid.as_ptr() as *const u8,
                mapped.add(std::mem::offset_of!(ShadowBufferData, grid)),
                size_of_val(&grid),
            );
        }
    }

    /// Populate a frustum-culled conservative `64x64x8` 3D voxel shadow-prism bitmask
    /// (`header.z = 1` or `2` if empty, `header.x = 0` so Pass 0 shadow atlas stays skipped!)
    /// covering every dynamic model and visible moving brush submodel whose swept 1000-HU
    /// shadow prism intersects the camera frustum. Eliminates 90-97% of world RT shadow rays!
    unsafe fn prepare_rt_shadow_cull_grid(
        &mut self,
        fi: usize,
        env_in: &BspEnvironment,
        frustum: &Frustum,
        submodel_draws: &[SubmodelDraw],
        model_draws: &[ModelDraw],
        include_dynamic_models: bool,
        softness_deg: f32,
    ) {
        self.active_shadows.clear();
        self.model_shadow_slot.clear();
        self.model_shadow_slot.resize(model_draws.len(), 0);

        let env = *env_in;
        let sd = env.shadow_dir;
        let sd_len2 = sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2];
        let raw_dir = if sd_len2 > 0.25 {
            [-sd[0], -sd[1], -sd[2]]
        } else {
            env.sun_dir
        };
        let rlen = len3(raw_dir).max(1e-6);
        let sdir = [raw_dir[0] / rlen, raw_dir[1] / rlen, raw_dir[2] / rlen];
        let cone_tan = softness_deg.clamp(0.0, 6.0).to_radians().tan();
        const MAX_RAY_LEN: f32 = 1000.0;
        let cone_pad = MAX_RAY_LEN * cone_tan + 12.0;

        #[derive(Clone, Copy)]
        struct RtCaster {
            p0: [f32; 3],
            p1: [f32; 3],
            r0: f32,
            r1: f32,
            bmin: [f32; 3],
            bmax: [f32; 3],
        }

        let mut casters: Vec<RtCaster> = Vec::with_capacity(64);
        let mut unbounded = false;

        let mut push_caster = |p0: [f32; 3], r_base: f32| {
            let p1 = [
                p0[0] - sdir[0] * MAX_RAY_LEN,
                p0[1] - sdir[1] * MAX_RAY_LEN,
                p0[2] - sdir[2] * MAX_RAY_LEN,
            ];
            let r0 = r_base + 8.0;
            let r1 = r0 + cone_pad;
            let bmin = [
                (p0[0] - r0).min(p1[0] - r1),
                (p0[1] - r0).min(p1[1] - r1),
                (p0[2] - r0).min(p1[2] - r1),
            ];
            let bmax = [
                (p0[0] + r0).max(p1[0] + r1),
                (p0[1] + r0).max(p1[1] + r1),
                (p0[2] + r0).max(p1[2] + r1),
            ];
            if frustum.aabb_visible(bmin, bmax) {
                casters.push(RtCaster {
                    p0,
                    p1,
                    r0,
                    r1,
                    bmin,
                    bmax,
                });
            }
        };

        if include_dynamic_models {
            for md in model_draws {
                if !matches!(md.blend, ModelBlendPass::Opaque | ModelBlendPass::OpaqueNoCull)
                    || md.slice.index_count < 3
                    || md.invuln_state >= 16
                {
                    continue;
                }
                if md.bound_radius <= 0.0 {
                    unbounded = true;
                    break;
                }
                push_caster(md.bound_center, md.bound_radius);
            }
        }
        if !unbounded {
            for &si in &self.visible_submodels {
                let sd_draw = &submodel_draws[si];
                if let Some(sm) = self.submodels.get(sd_draw.model_idx) {
                    if sm.opaque.is_empty() && sm.nocull.is_empty() {
                        continue;
                    }
                    if sm.bound_radius <= 0.0 {
                        unbounded = true;
                        break;
                    }
                    let m = &sd_draw.model_mat;
                    let c = sm.bound_center;
                    let p0 = [
                        m[0][0] * c[0] + m[1][0] * c[1] + m[2][0] * c[2] + m[3][0],
                        m[0][1] * c[0] + m[1][1] * c[1] + m[2][1] * c[2] + m[3][1],
                        m[0][2] * c[0] + m[1][2] * c[1] + m[2][2] * c[2] + m[3][2],
                    ];
                    push_caster(p0, sm.bound_radius);
                }
            }
        }

        #[repr(C)]
        struct ShadowHeader {
            header: [u32; 4],
            shadow_dir_pad: [f32; 4],
            shadow_col_pad: [f32; 4],
            grid_bounds: [f32; 4],
            union_z_max: [f32; 4],
        }

        let mapped = self.frames[fi].shadow_buf.mapped;
        if unbounded || casters.is_empty() {
            let mode = if unbounded { 0u32 } else { 2u32 };
            let sh_hdr = ShadowHeader {
                header: [0, 64, mode, 0],
                shadow_dir_pad: [sd[0], sd[1], sd[2], 1.0 / (SHADOW_ATLAS_COLS as f32)],
                shadow_col_pad: [
                    env.shadow_color[0],
                    env.shadow_color[1],
                    env.shadow_color[2],
                    1.0 / (SHADOW_ATLAS_ROWS as f32),
                ],
                grid_bounds: [0.0; 4],
                union_z_max: [0.0; 4],
            };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    &sh_hdr as *const ShadowHeader as *const u8,
                    mapped,
                    size_of::<ShadowHeader>(),
                );
            }
            return;
        }

        let mut umin = [f32::INFINITY; 3];
        let mut umax = [f32::NEG_INFINITY; 3];
        for c in &casters {
            for k in 0..3 {
                if c.bmin[k] < umin[k] {
                    umin[k] = c.bmin[k];
                }
                if c.bmax[k] > umax[k] {
                    umax[k] = c.bmax[k];
                }
            }
        }
        const GX: usize = 64;
        const GY: usize = 64;
        const GZ: usize = 8;
        let span_x = (umax[0] - umin[0]).max(1.0);
        let span_y = (umax[1] - umin[1]).max(1.0);
        let span_z = (umax[2] - umin[2]).max(1.0);
        let cell_x = span_x / (GX as f32);
        let cell_y = span_y / (GY as f32);
        let cell_z = span_z / (GZ as f32);
        let inv_cell_x = (GX as f32) / span_x;
        let inv_cell_y = (GY as f32) / span_y;
        let inv_cell_z = (GZ as f32) / span_z;
        let vox_rad = 0.5 * (cell_x * cell_x + cell_y * cell_y + cell_z * cell_z).sqrt() + 4.0;

        let mut grid = [0u32; SHADOW_GRID_RES * SHADOW_GRID_RES];
        for c in &casters {
            let gx0 = (((c.bmin[0] - umin[0]) * inv_cell_x).floor() as i32).clamp(0, 63) as usize;
            let gx1 = (((c.bmax[0] - umin[0]) * inv_cell_x).floor() as i32).clamp(0, 63) as usize;
            let gy0 = (((c.bmin[1] - umin[1]) * inv_cell_y).floor() as i32).clamp(0, 63) as usize;
            let gy1 = (((c.bmax[1] - umin[1]) * inv_cell_y).floor() as i32).clamp(0, 63) as usize;
            let gz0 = (((c.bmin[2] - umin[2]) * inv_cell_z).floor() as i32).clamp(0, 7) as usize;
            let gz1 = (((c.bmax[2] - umin[2]) * inv_cell_z).floor() as i32).clamp(0, 7) as usize;

            let dx = c.p1[0] - c.p0[0];
            let dy = c.p1[1] - c.p0[1];
            let dz = c.p1[2] - c.p0[2];
            let len2 = dx * dx + dy * dy + dz * dz;
            let inv_len2 = if len2 > 1e-4 { 1.0 / len2 } else { 0.0 };
            let dr = c.r1 - c.r0;

            for gy in gy0..=gy1 {
                let qy = umin[1] + (gy as f32 + 0.5) * cell_y;
                let vy = qy - c.p0[1];
                let row_w = gy << 4;
                for gx in gx0..=gx1 {
                    let qx = umin[0] + (gx as f32 + 0.5) * cell_x;
                    let vx = qx - c.p0[0];
                    let widx = row_w | (gx >> 2);
                    let shift_base = (gx & 3) << 3;
                    let mut mask = 0u32;
                    for gz in gz0..=gz1 {
                        let qz = umin[2] + (gz as f32 + 0.5) * cell_z;
                        let vz = qz - c.p0[2];
                        let t = if inv_len2 > 0.0 {
                            ((vx * dx + vy * dy + vz * dz) * inv_len2).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        let ddx = vx - dx * t;
                        let ddy = vy - dy * t;
                        let ddz = vz - dz * t;
                        let r_cap = (c.r0 + dr * t) * 1.02 + vox_rad;
                        if ddx * ddx + ddy * ddy + ddz * ddz <= r_cap * r_cap {
                            mask |= 1u32 << (shift_base | gz);
                        }
                    }
                    grid[widx] |= mask;
                }
            }
        }

        let sh_hdr = ShadowHeader {
            header: [0, 64, 1, inv_cell_z.to_bits()],
            shadow_dir_pad: [sd[0], sd[1], sd[2], 1.0 / (SHADOW_ATLAS_COLS as f32)],
            shadow_col_pad: [
                env.shadow_color[0],
                env.shadow_color[1],
                env.shadow_color[2],
                1.0 / (SHADOW_ATLAS_ROWS as f32),
            ],
            grid_bounds: [umin[0], umin[1], inv_cell_x, inv_cell_y],
            union_z_max: [umin[2], umax[2], umax[0], umax[1]],
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                &sh_hdr as *const ShadowHeader as *const u8,
                mapped,
                size_of::<ShadowHeader>(),
            );
            std::ptr::copy_nonoverlapping(
                grid.as_ptr() as *const u8,
                mapped.add(std::mem::offset_of!(ShadowBufferData, grid)),
                size_of_val(&grid),
            );
        }
    }

    /// Capture the last rendered swapchain image into a raw RGBA8 buffer (width, height, bytes).
    /// Requires `VK_IMAGE_USAGE_TRANSFER_SRC_BIT` on swapchain images.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_and_capture(
        &mut self,
        view_proj: Mat4,
        cam_pos: [f32; 3],
        time_secs: f32,
        sky_basis: SkyCamBasis,
        sky3d_view: Option<Sky3dView>,
        vm_view_proj: Option<Mat4>,
        portrait: Option<PortraitPass<'_>>,
        glow_draws: &[GlowDraw],
        submodel_draws: &[SubmodelDraw],
        model_draws: &[ModelDraw],
        viewmodel_draws: &[ModelDraw],
        shadow_casters: &[PlayerShadowCaster],
        bone_mats: &[[[f32; 4]; 3]],
        fx_verts: &[FxVertex],
        vm_fx_verts: &[FxVertex],
        dlights: &[DynamicLight],
        bloom_enabled: bool,
        visuals: &VisualFrameState<'_>,
        pov_invuln_overlay: u8,
        instances: &[EntityInstance],
        hud_verts: &[HudVertex],
        vgui_data: Option<&VguiFrameBatch>,
        egui_data: Option<&EguiDrawData<'_>>,
        viewport_rect: Option<[f32; 4]>,
        render_scene: bool,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        unsafe {
            if let Some(ref mut ring) = self.staging_ring {
                ring.wait_all(&self.device)?;
            }
            self.has_rendered_frame = true;
            let _ = self.device.device_wait_idle();
            let (w, h) = self.extent();
            let byte_len = (w as usize) * (h as usize) * 4;
            let readback = create_buffer(
                &self.device,
                &self.mem_props,
                byte_len as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                true,
            )
            .or_else(|_| {
                create_buffer(
                    &self.device,
                    &self.mem_props,
                    byte_len as u64,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    true,
                )
            })?;

            let fi = self.frame_idx;
            let in_flight = self.frames[fi].in_flight;
            let image_available = self.frames[fi].image_available;
            self.device
                .wait_for_fences(std::slice::from_ref(&in_flight), true, u64::MAX)
                .map_err(|e| format!("wait fence: {e}"))?;

            if !visuals.is_vanilla() && visuals.config.rt_any_enabled() {
                self.ensure_rt_initialized();
            }
            let prep = self.prepare_frame_uploads(
                fi,
                view_proj,
                cam_pos,
                sky_basis.fwd,
                time_secs,
                sky3d_view,
                vm_view_proj,
                portrait,
                glow_draws,
                submodel_draws,
                model_draws,
                shadow_casters,
                bone_mats,
                fx_verts,
                vm_fx_verts,
                dlights,
                instances,
                hud_verts,
                vgui_data,
                egui_data,
                visuals,
            );

            let (img_idx, _) = self
                .swapchain_loader
                .acquire_next_image(self.swapchain, u64::MAX, image_available, vk::Fence::null())
                .map_err(|e| format!("acquire: {e}"))?;
            self.device
                .reset_fences(std::slice::from_ref(&in_flight))
                .map_err(|e| e.to_string())?;

            let cmd = self.frames[fi].cmd;
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| e.to_string())?;
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| e.to_string())?;

            let color_img = self.swapchain_images[img_idx as usize];
            let color_view = self.swapchain_views[img_idx as usize];
            self.record_render_commands(
                cmd,
                color_img,
                color_view,
                view_proj,
                cam_pos,
                sky_basis,
                sky3d_view,
                vm_view_proj,
                portrait,
                glow_draws,
                submodel_draws,
                model_draws,
                viewmodel_draws,
                &prep,
                time_secs,
                0.0,
                true,
                bloom_enabled,
                visuals,
                pov_invuln_overlay,
                viewport_rect,
                render_scene,
                Some(readback.buffer),
            );
            self.device.end_command_buffer(cmd).map_err(|e| e.to_string())?;

            let wait_sems = [image_available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sig_sems = [self.render_finished_sems[img_idx as usize]];
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sig_sems)];
            self.device
                .queue_submit(self.queue, &submit, in_flight)
                .map_err(|e| e.to_string())?;
            self.device
                .wait_for_fences(std::slice::from_ref(&in_flight), true, u64::MAX)
                .map_err(|e| e.to_string())?;

            let mut out = vec![0u8; byte_len];
            std::ptr::copy_nonoverlapping(readback.mapped, out.as_mut_ptr(), byte_len);
            if matches!(
                self.swapchain_format,
                vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM
            ) {
                for px in out.chunks_exact_mut(4) {
                    px.swap(0, 2);
                }
            }
            destroy_buffer(&self.device, &readback);

            let swapchains = [self.swapchain];
            let indices = [img_idx];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&sig_sems)
                .swapchains(&swapchains)
                .image_indices(&indices);
            let _ = self.swapchain_loader.queue_present(self.queue, &present);
            self.frame_idx = (self.frame_idx + 1) % FRAMES_IN_FLIGHT;
            Ok((w, h, out))
        }
    }

    #[inline]
    fn model_slice_is_fast(&self, md: &ModelDraw) -> bool {
        md.invuln_state == 0
            && md.override_mat_id == 0
            && md.burn_level <= 0.001
            && self.char_fast_idx.slice_is_fast(md.slice)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn record_render_commands(
        &mut self,
        cmd: vk::CommandBuffer,
        color_img: vk::Image,
        color_view: vk::ImageView,
        view_proj: Mat4,
        cam_pos: [f32; 3],
        sky_basis: SkyCamBasis,
        sky3d_view: Option<Sky3dView>,
        vm_view_proj: Option<Mat4>,
        portrait: Option<PortraitPass<'_>>,
        glow_draws: &[GlowDraw],
        submodel_draws: &[SubmodelDraw],
        model_draws: &[ModelDraw],
        viewmodel_draws: &[ModelDraw],
        prep: &PreparedFrame,
        time_secs: f32,
        exp_dt: f32,
        exp_reset: bool,
        bloom_enabled: bool,
        visuals: &VisualFrameState<'_>,
        pov_invuln_overlay: u8,
        viewport_rect: Option<[f32; 4]>,
        render_scene: bool,
        readback_dst: Option<vk::Buffer>,
    ) {
        unsafe {
            let fi = self.frame_idx;
            let stride = SCENE_UBO_STRIDE as u32;
            let main_dyn_off = ((fi * SCENE_UBO_SLOTS_PER_FRAME) as u32) * stride;
            let sky3d_dyn_off = ((fi * SCENE_UBO_SLOTS_PER_FRAME + 1) as u32) * stride;
            let vm_dyn_off = ((fi * SCENE_UBO_SLOTS_PER_FRAME + 2) as u32) * stride;
            let portrait_dyn_off = ((fi * SCENE_UBO_SLOTS_PER_FRAME + 3) as u32) * stride;
            let post_dyn_off = (fi as u32) * (POST_STYLE_STRIDE as u32);

            let sw = self.swapchain_extent.width as i32;
            let sh = self.swapchain_extent.height as i32;
            let (vx, vy, vw, vh) = if let Some(r) = viewport_rect {
                let x0 = (r[0].round() as i32).clamp(0, sw);
                let y0 = (r[1].round() as i32).clamp(0, sh);
                let x1 = ((r[0] + r[2]).round() as i32).clamp(x0, sw);
                let y1 = ((r[1] + r[3]).round() as i32).clamp(y0, sh);
                (x0, y0, (x1 - x0) as u32, (y1 - y0) as u32)
            } else {
                (0, 0, self.swapchain_extent.width, self.swapchain_extent.height)
            };
            let draw_3d = render_scene && vw > 0 && vh > 0;
            let is_vanilla = visuals.is_vanilla();
            let vcfg = visuals.config;

            let gp = if readback_dst.is_none() {
                self.gpu_prof.as_ref()
            } else {
                None
            };
            if let Some(p) = gp {
                self.device.cmd_reset_query_pool(
                    cmd,
                    p.pool,
                    (fi as u32) * GPU_PROF_SLOTS,
                    GPU_PROF_SLOTS,
                );
                p.write_ts(&self.device, cmd, fi, 0);
            }

            // Hardware Ray Tracing pre-pass: GPU skinning + dynamic BLAS + TLAS build (0.00 ms when off!)
            let stage_idx_rt = if self.last_stage < self.stages.len() {
                self.last_stage
            } else {
                0
            };
            let rt_tlas_ready = if draw_3d && !is_vanilla && vcfg.rt_any_enabled() {
                if let Some(ref mut rt) = self.rt_ctx {
                    rt.build_frame_tlas(
                        &self.device,
                        cmd,
                        fi,
                        stage_idx_rt,
                        time_secs,
                        submodel_draws,
                        &self.visible_submodels,
                        model_draws,
                        prep.bone_count,
                        vcfg.rt_dynamic_models,
                    )
                } else {
                    false
                }
            } else {
                false
            };
            if let Some(p) = gp {
                p.write_ts(&self.device, cmd, fi, 1);
            }

            let use_pt = draw_3d && !is_vanilla && vcfg.pt_enabled && rt_tlas_ready;
            let pt_src_is_b = if use_pt {
                let pt_hash = compute_pt_scene_hash(
                    view_proj,
                    cam_pos,
                    time_secs,
                    [vx, vy, vw as i32, vh as i32],
                    stage_idx_rt,
                    submodel_draws,
                    &self.visible_submodels,
                    model_draws,
                    prep.dlights_hash,
                    vcfg,
                );
                let force_spp = if readback_dst.is_some() {
                    Some(vcfg.pt_screenshot_spp.max(1))
                } else {
                    None
                };
                let pt_ts = gp.map(|p| p.query_index(fi, 2));
                self.rt_ctx.as_mut().unwrap().record_pathtrace(
                    &self.device,
                    cmd,
                    fi,
                    self.desc_set,
                    self.char_desc_sets[fi],
                    main_dyn_off,
                    cam_pos,
                    sky_basis,
                    time_secs,
                    [vx, vy, vw as i32, vh as i32],
                    vcfg,
                    pt_hash,
                    force_spp,
                    pt_ts,
                )
            } else {
                if let Some(p) = gp {
                    p.write_ts(&self.device, cmd, fi, 2);
                }
                false
            };
            if let Some(p) = gp {
                p.write_ts(&self.device, cmd, fi, 3);
            }

            let frame = &self.frames[fi];
            let use_rt_inline =
                !use_pt && rt_tlas_ready && vcfg.rt_inline_enabled() && self.rt_pipes.is_some();
            let use_custom_world =
                !is_vanilla && (use_pt || use_rt_inline || vcfg.needs_world_custom_shaders());
            let need_depth_resolve = draw_3d
                && !is_vanilla
                && if use_pt {
                    vcfg.outline_strength > 0.001
                        || vcfg.dof_strength > 0.001
                        || vcfg.sun_shafts_strength > 0.001
                        || vcfg.depth_fog_strength > 0.001
                        || !vcfg.custom_post_shader.trim().is_empty()
                } else {
                    vcfg.needs_depth_resolve()
                };
            let run_rt_ao = !use_pt
                && need_depth_resolve
                && rt_tlas_ready
                && vcfg.rt_enabled
                && vcfg.rt_ao_strength > 0.001;
            let run_rt_gi = !use_pt
                && need_depth_resolve
                && rt_tlas_ready
                && vcfg.rt_enabled
                && vcfg.rt_gi_strength > 0.001;
            let run_rt_ao_gi = run_rt_ao || run_rt_gi;
            let run_gtao = !use_pt && need_depth_resolve && !run_rt_ao_gi && vcfg.ao_strength > 0.001;
            let run_ao = run_gtao || run_rt_ao;
            let bloom_strength = if !bloom_enabled {
                0.0
            } else if is_vanilla {
                0.22
            } else if vcfg.bloom_mode == BloomMode::Off {
                0.0
            } else {
                vcfg.bloom_strength.max(0.0)
            };
            let use_kawase =
                !is_vanilla && vcfg.bloom_mode == BloomMode::Kawase5Mip && bloom_strength > 0.001;

            let mut composite_fast_ok = false;
            if !is_vanilla && draw_3d {
                let eff_sun_dir = if vcfg.sun_override_dir {
                    let az = vcfg.sun_azimuth_deg.to_radians();
                    let el = vcfg.sun_elevation_deg.clamp(-85.0, 89.0).to_radians();
                    let cel = el.cos();
                    [cel * az.cos(), cel * az.sin(), el.sin()]
                } else {
                    self.bsp_env.sun_dir
                };
                let pstyle = GpuPostStyle::build(
                    vcfg,
                    view_proj,
                    cam_pos,
                    sky_basis,
                    eff_sun_dir,
                    vw as f32,
                    vh as f32,
                    time_secs,
                    visuals.split_wipe_x,
                    self.has_custom_lut && !vcfg.custom_lut_path.trim().is_empty(),
                    run_gtao,
                    need_depth_resolve,
                    run_rt_ao,
                    run_rt_gi,
                );
                composite_fast_ok = pstyle.can_use_fast();
                std::ptr::copy_nonoverlapping(
                    &pstyle as *const GpuPostStyle as *const u8,
                    self.post_style_ubo.mapped.add(post_dyn_off as usize),
                    size_of::<GpuPostStyle>(),
                );
            }

            // Select Vanilla vs STYLE_CUSTOM vs RT_HYBRID Pass 1 pipelines once
            let (
                w_pipe_layout,
                w_opaque,
                w_opaque_fast,
                w_nocull,
                w_trans,
                w_sub_opaque,
                w_sub_nocull,
                w_sub_trans,
                sky_pipe,
                m_pipe_layout,
                m_opaque,
                m_opaque_fast,
                m_vm_fast,
                m_nocull,
                m_cloak,
                m_trans,
                m_add,
                m_mod2x,
                fx_pipe,
            ) = if use_rt_inline {
                let rp = self.rt_pipes.as_ref().unwrap();
                (
                    rp.world_pipe_layout,
                    rp.world_opaque,
                    rp.world_opaque,
                    rp.world_nocull,
                    rp.world_translucent,
                    rp.world_sub_opaque,
                    rp.world_sub_nocull,
                    rp.world_sub_translucent,
                    self.sky_bg_custom_pipeline,
                    rp.model_pipe_layout,
                    rp.model_opaque,
                    rp.model_opaque,
                    rp.model_opaque,
                    rp.model_nocull,
                    rp.model_cloak,
                    rp.model_translucent,
                    rp.model_additive,
                    rp.model_mod2x,
                    self.fx_custom_pipeline,
                )
            } else if use_custom_world {
                (
                    self.world_pipe_layout,
                    self.world_custom_pipeline,
                    self.world_custom_brush_fast_pipeline,
                    self.world_custom_nocull_pipeline,
                    self.world_custom_translucent_pipeline,
                    self.world_custom_sub_opaque_pipeline,
                    self.world_custom_sub_nocull_pipeline,
                    self.world_custom_sub_translucent_pipeline,
                    self.sky_bg_custom_pipeline,
                    self.model_pipe_layout,
                    self.model_custom_pipeline,
                    self.model_custom_fast_pipeline,
                    self.model_custom_vm_fast_pipeline,
                    self.model_custom_nocull_pipeline,
                    self.model_custom_cloak_pipeline,
                    self.model_custom_translucent_pipeline,
                    self.model_custom_additive_pipeline,
                    self.model_custom_mod2x_pipeline,
                    self.fx_custom_pipeline,
                )
            } else {
                (
                    self.world_pipe_layout,
                    self.world_pipeline,
                    self.world_brush_fast_pipeline,
                    self.world_nocull_pipeline,
                    self.world_translucent_pipeline,
                    self.world_sub_opaque_pipeline,
                    self.world_sub_nocull_pipeline,
                    self.world_sub_translucent_pipeline,
                    self.sky_bg_pipeline,
                    self.model_pipe_layout,
                    self.model_pipeline,
                    self.model_fast_pipeline,
                    self.model_vm_fast_pipeline,
                    self.model_nocull_pipeline,
                    self.model_cloak_pipeline,
                    self.model_translucent_pipeline,
                    self.model_additive_pipeline,
                    self.model_mod2x_pipeline,
                    self.fx_pipeline,
                )
            };
            let rt_desc_set_cur = self
                .rt_ctx
                .as_ref()
                .map(|r| r.rt_desc_sets[fi])
                .unwrap_or(vk::DescriptorSet::null());
            let world_sets_4 = [
                self.desc_set,
                self.shadow_desc_sets[fi],
                rt_desc_set_cur,
                self.char_desc_sets[fi],
            ];
            let world_sets: &[vk::DescriptorSet] = if use_rt_inline {
                &world_sets_4[..4]
            } else {
                &world_sets_4[..2]
            };
            let model_sets_4 = [
                self.desc_set,
                self.char_desc_sets[fi],
                self.shadow_desc_sets[fi],
                rt_desc_set_cur,
            ];
            let model_sets: &[vk::DescriptorSet] = if use_rt_inline {
                &model_sets_4[..4]
            } else {
                &model_sets_4[..3]
            };

            // Inline zero-stall GPU upload for live VGUI2 / egui font-atlas glyph sub-rects!
            if !frame.atlas_copies.is_empty() {
                let mut uniq_imgs = [vk::Image::null(); 8];
                let mut uniq_len = 0usize;
                for &(img, _) in &frame.atlas_copies {
                    if !uniq_imgs[..uniq_len].contains(&img) && uniq_len < uniq_imgs.len() {
                        uniq_imgs[uniq_len] = img;
                        uniq_len += 1;
                    }
                }
                let mut to_dst = [vk::ImageMemoryBarrier2::default(); 8];
                for i in 0..uniq_len {
                    to_dst[i] = image_barrier(
                        uniq_imgs[i],
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                    );
                }
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst[..uniq_len]),
                );
                for &(img, region) in &frame.atlas_copies {
                    self.device.cmd_copy_buffer_to_image(
                        cmd,
                        frame.atlas_stage_buf.buffer,
                        img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        std::slice::from_ref(&region),
                    );
                }
                let mut to_read = [vk::ImageMemoryBarrier2::default(); 8];
                for i in 0..uniq_len {
                    to_read[i] = image_barrier(
                        uniq_imgs[i],
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                    );
                }
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_read[..uniq_len]),
                );
            }

            let mut exp_dispatched = false;
            if draw_3d {
                // =========================================================================
                // PASS 0: Per-Player Hardware Depth Shadow Atlas (`2048x1024`, 1x depth-only)
                // =========================================================================
                if !self.active_shadows.is_empty() {
                    let s_to_att = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(
                            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        )
                        .dst_access_mask(
                            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                        )
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .image(frame.shadow_atlas.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&s_to_att),
                    );

                    // Use full atlas `render_area` so RADV hits zero-bandwidth HTILE fast-clear!
                    let sh_depth_att = vk::RenderingAttachmentInfo::default()
                        .image_view(frame.shadow_atlas.view)
                        .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(vk::ClearValue {
                            depth_stencil: vk::ClearDepthStencilValue {
                                depth: 1.0,
                                stencil: 0,
                            },
                        });
                    let sh_render_info = vk::RenderingInfo::default()
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: SHADOW_ATLAS_WIDTH,
                                height: SHADOW_ATLAS_HEIGHT,
                            },
                        })
                        .layer_count(1)
                        .depth_attachment(&sh_depth_att);
                    self.device.cmd_begin_rendering(cmd, &sh_render_info);
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.shadow_pipeline,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.shadow_pipe_layout,
                        0,
                        std::slice::from_ref(&self.char_desc_sets[fi]),
                        &[],
                    );
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[self.char_vb.buffer], &[0]);
                    self.device.cmd_bind_index_buffer(
                        cmd,
                        self.char_ib.buffer,
                        0,
                        vk::IndexType::UINT32,
                    );

                    for sh in &self.active_shadows {
                        let tx = (sh.tile_col * SHADOW_TILE_SIZE) as i32;
                        let ty = (sh.tile_row * SHADOW_TILE_SIZE) as i32;
                        let vp = [vk::Viewport {
                            x: tx as f32,
                            y: ty as f32,
                            width: SHADOW_TILE_SIZE as f32,
                            height: SHADOW_TILE_SIZE as f32,
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }];
                        // Keep a guaranteed 3-px empty border ring around every tile for bleed-free PCF
                        let sc = [vk::Rect2D {
                            offset: vk::Offset2D {
                                x: tx + 3,
                                y: ty + 3,
                            },
                            extent: vk::Extent2D {
                                width: SHADOW_TILE_SIZE - 6,
                                height: SHADOW_TILE_SIZE - 6,
                            },
                        }];
                        self.device.cmd_set_viewport(cmd, 0, &vp);
                        self.device.cmd_set_scissor(cmd, 0, &sc);

                        let start = (sh.first_draw as usize).min(model_draws.len());
                        let end = (start + sh.draw_count as usize).min(model_draws.len());
                        for md in &model_draws[start..end] {
                            if md.slice.index_count == 0
                                || !matches!(
                                    md.blend,
                                    ModelBlendPass::Opaque | ModelBlendPass::OpaqueNoCull
                                )
                            {
                                continue;
                            }
                            let sp = ShadowPush {
                                light_vp_model: sh.light_vp.mul(Mat4(md.model_mat)).0,
                                bone_offset: md.bone_offset,
                            };
                            let sp_bytes = std::slice::from_raw_parts(
                                &sp as *const ShadowPush as *const u8,
                                size_of::<ShadowPush>(),
                            );
                            self.device.cmd_push_constants(
                                cmd,
                                self.shadow_pipe_layout,
                                vk::ShaderStageFlags::VERTEX,
                                0,
                                sp_bytes,
                            );
                            self.device.cmd_draw_indexed(
                                cmd,
                                md.slice.index_count,
                                1,
                                md.slice.first_index,
                                0,
                                0,
                            );
                        }
                    }
                    self.device.cmd_end_rendering(cmd);

                    let s_to_read = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(
                            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        )
                        .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                        .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image(frame.shadow_atlas.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&s_to_read),
                    );
                }
                if let Some(p) = gp {
                    p.write_ts(&self.device, cmd, fi, 4);
                }

                // =========================================================================
                // PASS 1: 4x MSAA Linear HDR 3D Scene + Hardware Resolve -> hdr_resolve_image
                // =========================================================================
                let resolve_depth_msaa = need_depth_resolve && self.hdr_msaa_image.is_some();
                let mut hdr_barriers = [vk::ImageMemoryBarrier2::default(); 4];
                let mut hdr_bar_len = 0usize;
                if let Some(ref ms) = self.hdr_msaa_image {
                    hdr_barriers[hdr_bar_len] = image_barrier(
                        ms.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    );
                    hdr_bar_len += 1;
                }
                hdr_barriers[hdr_bar_len] = image_barrier(
                    self.hdr_resolve_image.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                );
                hdr_bar_len += 1;
                hdr_barriers[hdr_bar_len] = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    )
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    )
                    .dst_access_mask(
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                    )
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .image(self.depth_image.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                hdr_bar_len += 1;
                if resolve_depth_msaa {
                    hdr_barriers[hdr_bar_len] = vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(
                            vk::PipelineStageFlags2::COMPUTE_SHADER
                                | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        )
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                        .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .image(self.depth_resolve_image.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        });
                    hdr_bar_len += 1;
                }
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(&hdr_barriers[..hdr_bar_len]),
                );

                // Fullscreen `sky_bg_pipeline` (EQUAL 0.0) or `pt_blit` fills every pixel when world is loaded
                let hdr_load_op = if use_pt || self.world_index_count > 0 {
                    vk::AttachmentLoadOp::DONT_CARE
                } else {
                    vk::AttachmentLoadOp::CLEAR
                };
                let has_glow = prep.has_glow;
                let has_vm = !viewmodel_draws.is_empty() && vm_view_proj.is_some();
                let has_cloak_world = !self.model_pass_idx[5].is_empty();
                let has_cloak_vm = has_vm
                    && viewmodel_draws
                        .iter()
                        .any(|md| md.invuln_state >= 16 && md.slice.index_count > 0);
                // Reverse-Z depth-range partitioning (`sky3d=[0, 2^-17]`, playable=`[0, 0.875]`,
                // viewmodel=`[0.875, 1.0]`) keeps world depth intact WITHOUT splitting Pass 1 for glows!
                // Pass 1 ONLY splits when an on-screen cloaked Spy or cloaked VM needs `refract_bg_image`!
                let split_before_vm = has_cloak_vm;
                let split_stage_1a = has_cloak_world || split_before_vm;
                let hdr_color_att = [if let Some(ref ms) = self.hdr_msaa_image {
                    let mut att = vk::RenderingAttachmentInfo::default()
                        .image_view(ms.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(hdr_load_op)
                        .clear_value(vk::ClearValue {
                            color: vk::ClearColorValue {
                                float32: [0.0055, 0.0072, 0.0108, 1.0],
                            },
                        });
                    if split_stage_1a {
                        att = att.store_op(vk::AttachmentStoreOp::STORE);
                    } else {
                        att = att
                            .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                            .resolve_image_view(self.hdr_resolve_image.view)
                            .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .store_op(vk::AttachmentStoreOp::DONT_CARE);
                    }
                    att
                } else {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(self.hdr_resolve_image.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(hdr_load_op)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(vk::ClearValue {
                            color: vk::ClearColorValue {
                                float32: [0.0055, 0.0072, 0.0108, 1.0],
                            },
                        })
                }];
                let mut depth_att = vk::RenderingAttachmentInfo::default()
                    .image_view(self.depth_image.view)
                    .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(
                        if has_glow
                            || split_stage_1a
                            || (need_depth_resolve && self.hdr_msaa_image.is_none())
                        {
                            vk::AttachmentStoreOp::STORE
                        } else {
                            vk::AttachmentStoreOp::DONT_CARE
                        },
                    )
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: 0.0,
                            stencil: 0,
                        },
                    });
                if !split_stage_1a && resolve_depth_msaa {
                    depth_att = depth_att
                        .resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
                        .resolve_image_view(self.depth_resolve_image.view)
                        .resolve_image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL);
                }
                let hdr_render_info = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: vx, y: vy },
                        extent: vk::Extent2D {
                            width: vw,
                            height: vh,
                        },
                    })
                    .layer_count(1)
                    .color_attachments(&hdr_color_att)
                    .depth_attachment(&depth_att);

                self.device.cmd_begin_rendering(cmd, &hdr_render_info);

                {
                    let viewport = [vk::Viewport {
                        x: vx as f32,
                        y: vy as f32,
                        width: vw as f32,
                        height: vh as f32,
                        min_depth: 0.0,
                        max_depth: PLAYABLE_MAX_DEPTH,
                    }];
                    let sky3d_viewport = [vk::Viewport {
                        x: vx as f32,
                        y: vy as f32,
                        width: vw as f32,
                        height: vh as f32,
                        min_depth: 0.0,
                        max_depth: SKY3D_MAX_DEPTH,
                    }];
                    let vm_viewport = [vk::Viewport {
                        x: vx as f32,
                        y: vy as f32,
                        width: vw as f32,
                        height: vh as f32,
                        min_depth: PLAYABLE_MAX_DEPTH,
                        max_depth: 1.0,
                    }];
                    let scissor = [vk::Rect2D {
                        offset: vk::Offset2D { x: vx, y: vy },
                        extent: vk::Extent2D {
                            width: vw,
                            height: vh,
                        },
                    }];
                    self.device.cmd_set_viewport(cmd, 0, &viewport);
                    self.device.cmd_set_scissor(cmd, 0, &scissor);

                    let stage_idx = if self.last_stage < self.stages.len() {
                        self.last_stage
                    } else {
                        0
                    };
                    let stage = self.stages.get(stage_idx).copied().unwrap_or_default();

                    let pc = PushConstants {
                        view_proj: view_proj.0,
                        cam_pos: [cam_pos[0], cam_pos[1], cam_pos[2], 1.0],
                    };
                    let pc_bytes = std::slice::from_raw_parts(
                        &pc as *const PushConstants as *const u8,
                        size_of::<PushConstants>(),
                    );

                    // 1-3. Path-Traced HDR+Depth Blit OR Standard Raster World + Opaque Models
                    if use_pt {
                        self.rt_ctx
                            .as_ref()
                            .unwrap()
                            .record_pt_blit(&self.device, cmd, pt_src_is_b);
                        if let Some(p) = gp {
                            p.write_ts(&self.device, cmd, fi, 5);
                            p.write_ts(&self.device, cmd, fi, 6);
                        }
                    } else {
                        // 1 & 2. Playable PVS stage opaque (Early-Z + Backface Culling + Frustum/PVS/Front-to-Back chunks)
                        //        and $nocull/$alphatest world, displacements, static props, & moving brush submodels!
                        //        Drawn FIRST into depth `[0, 0.875]` so RADV Hi-Z rejects 60-100% of 3D & 2D skybox!
                        let has_sub_opaque = self.visible_submodels.iter().any(|&si| {
                            self.submodels
                                .get(submodel_draws[si].model_idx)
                                .map(|sm| !sm.opaque.is_empty())
                                .unwrap_or(false)
                        });
                        let has_sub_nocull = self.visible_submodels.iter().any(|&si| {
                            self.submodels
                                .get(submodel_draws[si].model_idx)
                                .map(|sm| !sm.nocull.is_empty())
                                .unwrap_or(false)
                        });
                        let draw_world_solid = !stage.opaque.is_empty()
                            || !stage.nocull.is_empty()
                            || has_sub_opaque
                            || has_sub_nocull;
                        if draw_world_solid {
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                w_pipe_layout,
                                0,
                                world_sets,
                                &[main_dyn_off],
                            );
                            self.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[self.world_vb.buffer],
                                &[0],
                            );
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                self.world_ib.buffer,
                                0,
                                vk::IndexType::UINT32,
                            );

                            let sc_opt = self.stage_chunks.get(stage_idx);
                            if !stage.opaque.is_empty() {
                                if let Some(chunks) =
                                    sc_opt.map(|s| s.opaque.as_slice()).filter(|c| !c.is_empty())
                                {
                                    let mut vis = [(0.0f32, 0usize); 256];
                                    let mut vis_len = 0usize;
                                    let mut any_fast = false;
                                    let mut any_slow = false;
                                    for (ci, ch) in chunks.iter().enumerate() {
                                        if !prep.frustum.aabb_visible(ch.mins, ch.maxs) {
                                            continue;
                                        }
                                        if prep.pvs_valid && !chunk_in_pvs(&self.cached_pvs_bits, ch) {
                                            continue;
                                        }
                                        let dx = 0.5 * (ch.mins[0] + ch.maxs[0]) - cam_pos[0];
                                        let dy = 0.5 * (ch.mins[1] + ch.maxs[1]) - cam_pos[1];
                                        let dz = 0.5 * (ch.mins[2] + ch.maxs[2]) - cam_pos[2];
                                        let d2 = dx * dx + dy * dy + dz * dz;
                                        if vis_len < vis.len() {
                                            let mut j = vis_len;
                                            while j > 0 && vis[j - 1].0 > d2 {
                                                vis[j] = vis[j - 1];
                                                j -= 1;
                                            }
                                            vis[j] = (d2, ci);
                                            vis_len += 1;
                                            if ch.fast_count > 0 {
                                                any_fast = true;
                                            }
                                            if ch.fast_count < ch.range.index_count {
                                                any_slow = true;
                                            }
                                        } else {
                                            self.device.cmd_bind_pipeline(
                                                cmd,
                                                vk::PipelineBindPoint::GRAPHICS,
                                                w_opaque,
                                            );
                                            self.device.cmd_draw_indexed(
                                                cmd,
                                                ch.range.index_count,
                                                1,
                                                ch.range.first_index,
                                                0,
                                                0,
                                            );
                                        }
                                    }
                                    if w_opaque_fast != w_opaque && any_fast {
                                        // Preserve STRICT front-to-back chunk order so foreground displacements &
                                        // static props lay down Reverse-Z depth before distant brush chunks!
                                        let mut bound_w = vk::Pipeline::null();
                                        for &(_, ci) in &vis[..vis_len] {
                                            let ch = &chunks[ci];
                                            if ch.fast_count > 0 {
                                                if bound_w != w_opaque_fast {
                                                    self.device.cmd_bind_pipeline(
                                                        cmd,
                                                        vk::PipelineBindPoint::GRAPHICS,
                                                        w_opaque_fast,
                                                    );
                                                    bound_w = w_opaque_fast;
                                                }
                                                self.device.cmd_draw_indexed(
                                                    cmd,
                                                    ch.fast_count,
                                                    1,
                                                    ch.range.first_index,
                                                    0,
                                                    0,
                                                );
                                            }
                                            let rem = ch.range.index_count - ch.fast_count;
                                            if rem > 0 {
                                                if bound_w != w_opaque {
                                                    self.device.cmd_bind_pipeline(
                                                        cmd,
                                                        vk::PipelineBindPoint::GRAPHICS,
                                                        w_opaque,
                                                    );
                                                    bound_w = w_opaque;
                                                }
                                                self.device.cmd_draw_indexed(
                                                    cmd,
                                                    rem,
                                                    1,
                                                    ch.range.first_index + ch.fast_count,
                                                    0,
                                                    0,
                                                );
                                            }
                                        }
                                        let _ = any_slow;
                                    } else {
                                        self.device.cmd_bind_pipeline(
                                            cmd,
                                            vk::PipelineBindPoint::GRAPHICS,
                                            w_opaque,
                                        );
                                        for &(_, ci) in &vis[..vis_len] {
                                            let r = chunks[ci].range;
                                            self.device.cmd_draw_indexed(
                                                cmd,
                                                r.index_count,
                                                1,
                                                r.first_index,
                                                0,
                                                0,
                                            );
                                        }
                                    }
                                } else {
                                    self.device.cmd_bind_pipeline(
                                        cmd,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        w_opaque,
                                    );
                                    self.device.cmd_draw_indexed(
                                        cmd,
                                        stage.opaque.index_count,
                                        1,
                                        stage.opaque.first_index,
                                        0,
                                        0,
                                    );
                                }
                            }
                            if has_sub_opaque {
                                self.device.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    w_sub_opaque,
                                );
                                for &si in &self.visible_submodels {
                                    let sd = &submodel_draws[si];
                                    let sm = &self.submodels[sd.model_idx];
                                    if sm.opaque.is_empty() {
                                        continue;
                                    }
                                    let sm_pc = WorldPush {
                                        view_proj: view_proj.0,
                                        model: sd.model_mat,
                                    };
                                    let sm_bytes = std::slice::from_raw_parts(
                                        &sm_pc as *const WorldPush as *const u8,
                                        size_of::<WorldPush>(),
                                    );
                                    self.device.cmd_push_constants(
                                        cmd,
                                        w_pipe_layout,
                                        vk::ShaderStageFlags::VERTEX,
                                        0,
                                        sm_bytes,
                                    );
                                    self.device.cmd_draw_indexed(
                                        cmd,
                                        sm.opaque.index_count,
                                        1,
                                        sm.opaque.first_index,
                                        0,
                                        0,
                                    );
                                }
                            }

                            if let Some(p) = gp {
                                p.write_ts(&self.device, cmd, fi, 5);
                            }
                            if !stage.nocull.is_empty() {
                                self.device.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    w_nocull,
                                );
                                if let Some(chunks) =
                                    sc_opt.map(|s| s.nocull.as_slice()).filter(|c| !c.is_empty())
                                {
                                    let mut vis = [(0.0f32, 0usize); 256];
                                    let mut vis_len = 0usize;
                                    for (ci, ch) in chunks.iter().enumerate() {
                                        if !prep.frustum.aabb_visible(ch.mins, ch.maxs) {
                                            continue;
                                        }
                                        if prep.pvs_valid && !chunk_in_pvs(&self.cached_pvs_bits, ch) {
                                            continue;
                                        }
                                        let dx = 0.5 * (ch.mins[0] + ch.maxs[0]) - cam_pos[0];
                                        let dy = 0.5 * (ch.mins[1] + ch.maxs[1]) - cam_pos[1];
                                        let dz = 0.5 * (ch.mins[2] + ch.maxs[2]) - cam_pos[2];
                                        let d2 = dx * dx + dy * dy + dz * dz;
                                        if vis_len < vis.len() {
                                            let mut j = vis_len;
                                            while j > 0 && vis[j - 1].0 > d2 {
                                                vis[j] = vis[j - 1];
                                                j -= 1;
                                            }
                                            vis[j] = (d2, ci);
                                            vis_len += 1;
                                        }
                                    }
                                    for &(_, ci) in &vis[..vis_len] {
                                        let r = chunks[ci].range;
                                        self.device.cmd_draw_indexed(
                                            cmd,
                                            r.index_count,
                                            1,
                                            r.first_index,
                                            0,
                                            0,
                                        );
                                    }
                                } else {
                                    self.device.cmd_draw_indexed(
                                        cmd,
                                        stage.nocull.index_count,
                                        1,
                                        stage.nocull.first_index,
                                        0,
                                        0,
                                    );
                                }
                            }
                            if has_sub_nocull {
                                self.device.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    w_sub_nocull,
                                );
                                for &si in &self.visible_submodels {
                                    let sd = &submodel_draws[si];
                                    let sm = &self.submodels[sd.model_idx];
                                    if sm.nocull.is_empty() {
                                        continue;
                                    }
                                    let sm_pc = WorldPush {
                                        view_proj: view_proj.0,
                                        model: sd.model_mat,
                                    };
                                    let sm_bytes = std::slice::from_raw_parts(
                                        &sm_pc as *const WorldPush as *const u8,
                                        size_of::<WorldPush>(),
                                    );
                                    self.device.cmd_push_constants(
                                        cmd,
                                        w_pipe_layout,
                                        vk::ShaderStageFlags::VERTEX,
                                        0,
                                        sm_bytes,
                                    );
                                    self.device.cmd_draw_indexed(
                                        cmd,
                                        sm.nocull.index_count,
                                        1,
                                        sm.nocull.first_index,
                                        0,
                                        0,
                                    );
                                }
                            }
                        }

                        // 3. GPU-skinned TF2 mercenaries, bone-merged weapons, buildings, payload cart,
                        //    live dynamic props, & oriented projectiles (Opaque Early-Z + OpaqueNoCull, front-to-back)!
                        if let Some(p) = gp {
                            if !draw_world_solid {
                                p.write_ts(&self.device, cmd, fi, 5);
                            }
                            p.write_ts(&self.device, cmd, fi, 6);
                        }
                        if !self.model_pass_idx[0].is_empty() || !self.model_pass_idx[1].is_empty() {
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                m_pipe_layout,
                                0,
                                model_sets,
                                &[main_dyn_off],
                            );
                            self.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[self.char_vb.buffer],
                                &[0],
                            );
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                self.char_ib.buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            let mut bound_m_pipe = vk::Pipeline::null();
                            for (bucket, pipe) in [
                                (0usize, m_opaque),
                                (1usize, m_nocull),
                            ] {
                                let idxs = &self.model_pass_idx[bucket];
                                if idxs.is_empty() {
                                    continue;
                                }
                                let use_fast_split = bucket == 0 && m_opaque_fast != m_opaque;
                                if !use_fast_split && bound_m_pipe != pipe {
                                    self.device.cmd_bind_pipeline(
                                        cmd,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        pipe,
                                    );
                                    bound_m_pipe = pipe;
                                }
                                for &mi in idxs {
                                    let md = &model_draws[mi];
                                    if use_fast_split {
                                        let want_pipe = if self.model_slice_is_fast(md) {
                                            m_opaque_fast
                                        } else {
                                            m_opaque
                                        };
                                        if bound_m_pipe != want_pipe {
                                            self.device.cmd_bind_pipeline(
                                                cmd,
                                                vk::PipelineBindPoint::GRAPHICS,
                                                want_pipe,
                                            );
                                            bound_m_pipe = want_pipe;
                                        }
                                    }
                                    let mp = ModelPush {
                                        model: md.model_mat,
                                        tint_uber: [
                                            md.tint[0],
                                            md.tint[1],
                                            md.tint[2],
                                            md.uber_glow,
                                        ],
                                        amb_top_sun: [
                                            md.amb_top[0],
                                            md.amb_top[1],
                                            md.amb_top[2],
                                            md.sun_vis,
                                        ],
                                        amb_bot_burn: [
                                            md.amb_bot[0],
                                            md.amb_bot[1],
                                            md.amb_bot[2],
                                            md.burn_level,
                                        ],
                                        bone_offset: md.bone_offset,
                                        cubemap_id: md.cubemap_id,
                                        burn_packed: pack_burn_info(
                                            self.burn_detail_tex_id,
                                            self.burn_detail_meta,
                                            md.has_item_paint,
                                        ),
                                        override_invuln: (md.override_mat_id as u32)
                                            | ((md.invuln_state as u32) << 16)
                                            | ((self
                                                .model_shadow_slot
                                                .get(mi)
                                                .copied()
                                                .unwrap_or(0)
                                                as u32)
                                                << 24),
                                    };
                                    let mp_bytes = std::slice::from_raw_parts(
                                        &mp as *const ModelPush as *const u8,
                                        size_of::<ModelPush>(),
                                    );
                                    self.device.cmd_push_constants(
                                        cmd,
                                        m_pipe_layout,
                                        vk::ShaderStageFlags::VERTEX
                                            | vk::ShaderStageFlags::FRAGMENT,
                                        0,
                                        mp_bytes,
                                    );
                                    self.device.cmd_draw_indexed(
                                        cmd,
                                        md.slice.index_count,
                                        1,
                                        md.slice.first_index,
                                        0,
                                        0,
                                    );
                                }
                            }
                        }
                    }

                    // 4. Authentic 16x 3D Skybox OPAQUES (`[0, 2^-17]`) — Hi-Z rejects 100% behind playable world!
                    if let Some(p) = gp {
                        p.write_ts(&self.device, cmd, fi, 7);
                    }
                    let has_sky3d_solid =
                        (!self.sky3d.opaque.is_empty() || !self.sky3d.nocull.is_empty())
                            && sky3d_view.is_some();
                    let has_sky3d_trans =
                        (!self.sky3d.overlays.is_empty() || !self.sky3d.translucent.is_empty())
                            && sky3d_view.is_some();
                    if has_sky3d_solid {
                        let sv = sky3d_view.unwrap();
                        let sky_frustum = Frustum::from_view_proj(sv.view_proj);
                        self.device.cmd_set_viewport(cmd, 0, &sky3d_viewport);
                        self.device.cmd_bind_vertex_buffers(
                            cmd,
                            0,
                            &[self.world_vb.buffer],
                            &[0],
                        );
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.world_ib.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            w_pipe_layout,
                            0,
                            world_sets,
                            &[sky3d_dyn_off],
                        );
                        if !self.sky3d.opaque.is_empty() {
                            if !self.sky3d_chunks.opaque.is_empty() {
                                let mut vis = [(0.0f32, 0usize); 16];
                                let mut vis_len = 0usize;
                                let mut any_fast = false;
                                let mut any_slow = false;
                                for (ci, ch) in self.sky3d_chunks.opaque.iter().enumerate() {
                                    if !sky_frustum.aabb_visible(ch.mins, ch.maxs) {
                                        continue;
                                    }
                                    let dx = 0.5 * (ch.mins[0] + ch.maxs[0]) - sv.cam_pos[0];
                                    let dy = 0.5 * (ch.mins[1] + ch.maxs[1]) - sv.cam_pos[1];
                                    let dz = 0.5 * (ch.mins[2] + ch.maxs[2]) - sv.cam_pos[2];
                                    let d2 = dx * dx + dy * dy + dz * dz;
                                    if vis_len < vis.len() {
                                        let mut j = vis_len;
                                        while j > 0 && vis[j - 1].0 > d2 {
                                            vis[j] = vis[j - 1];
                                            j -= 1;
                                        }
                                        vis[j] = (d2, ci);
                                        vis_len += 1;
                                        if ch.fast_count > 0 {
                                            any_fast = true;
                                        }
                                        if ch.fast_count < ch.range.index_count {
                                            any_slow = true;
                                        }
                                    }
                                }
                                if w_opaque_fast != w_opaque && any_fast {
                                    let mut bound_w = vk::Pipeline::null();
                                    for &(_, ci) in &vis[..vis_len] {
                                        let ch = &self.sky3d_chunks.opaque[ci];
                                        if ch.fast_count > 0 {
                                            if bound_w != w_opaque_fast {
                                                self.device.cmd_bind_pipeline(
                                                    cmd,
                                                    vk::PipelineBindPoint::GRAPHICS,
                                                    w_opaque_fast,
                                                );
                                                bound_w = w_opaque_fast;
                                            }
                                            self.device.cmd_draw_indexed(
                                                cmd,
                                                ch.fast_count,
                                                1,
                                                ch.range.first_index,
                                                0,
                                                0,
                                            );
                                        }
                                        let rem = ch.range.index_count - ch.fast_count;
                                        if rem > 0 {
                                            if bound_w != w_opaque {
                                                self.device.cmd_bind_pipeline(
                                                    cmd,
                                                    vk::PipelineBindPoint::GRAPHICS,
                                                    w_opaque,
                                                );
                                                bound_w = w_opaque;
                                            }
                                            self.device.cmd_draw_indexed(
                                                cmd,
                                                rem,
                                                1,
                                                ch.range.first_index + ch.fast_count,
                                                0,
                                                0,
                                            );
                                        }
                                    }
                                    let _ = any_slow;
                                } else {
                                    self.device.cmd_bind_pipeline(
                                        cmd,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        w_opaque,
                                    );
                                    for &(_, ci) in &vis[..vis_len] {
                                        let r = self.sky3d_chunks.opaque[ci].range;
                                        self.device.cmd_draw_indexed(
                                            cmd,
                                            r.index_count,
                                            1,
                                            r.first_index,
                                            0,
                                            0,
                                        );
                                    }
                                }
                            } else {
                                self.device.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    w_opaque,
                                );
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    self.sky3d.opaque.index_count,
                                    1,
                                    self.sky3d.opaque.first_index,
                                    0,
                                    0,
                                );
                            }
                        }
                        if !self.sky3d.nocull.is_empty() {
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                w_nocull,
                            );
                            if !self.sky3d_chunks.nocull.is_empty() {
                                for ch in &self.sky3d_chunks.nocull {
                                    if !sky_frustum.aabb_visible(ch.mins, ch.maxs) {
                                        continue;
                                    }
                                    self.device.cmd_draw_indexed(
                                        cmd,
                                        ch.range.index_count,
                                        1,
                                        ch.range.first_index,
                                        0,
                                        0,
                                    );
                                }
                            } else {
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    self.sky3d.nocull.index_count,
                                    1,
                                    self.sky3d.nocull.first_index,
                                    0,
                                    0,
                                );
                            }
                        }
                    }

                    // 5. Seamless 2D TF2 skybox dome (`depth == 0.0` ONLY — already shaded by `pt_blit` in PT mode!)
                    if !use_pt && self.world_index_count > 0 {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            sky_pipe,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.sky_bg_pipe_layout,
                            0,
                            std::slice::from_ref(&self.desc_set),
                            &[main_dyn_off],
                        );
                        let bg_pc = SkyBgPush {
                            cam_fwd: [sky_basis.fwd[0], sky_basis.fwd[1], sky_basis.fwd[2], 0.0],
                            cam_right: [
                                sky_basis.right_scaled[0],
                                sky_basis.right_scaled[1],
                                sky_basis.right_scaled[2],
                                0.0,
                            ],
                            cam_up: [
                                sky_basis.up_scaled[0],
                                sky_basis.up_scaled[1],
                                sky_basis.up_scaled[2],
                                0.0,
                            ],
                        };
                        let bg_bytes = std::slice::from_raw_parts(
                            &bg_pc as *const SkyBgPush as *const u8,
                            size_of::<SkyBgPush>(),
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.sky_bg_pipe_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            bg_bytes,
                        );
                        self.device.cmd_draw(cmd, 3, 1, 0, 0);
                    }

                    // 6. 3D Skybox overlays & translucent/ocean (`[0, 2^-17]`, blends over 2D skybox, rejected behind world!)
                    if has_sky3d_trans {
                        if !has_sky3d_solid {
                            self.device.cmd_set_viewport(cmd, 0, &sky3d_viewport);
                            self.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[self.world_vb.buffer],
                                &[0],
                            );
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                self.world_ib.buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                        }
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            w_pipe_layout,
                            0,
                            world_sets,
                            &[sky3d_dyn_off],
                        );
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            w_trans,
                        );
                        if !self.sky3d.overlays.is_empty() {
                            self.device.cmd_draw_indexed(
                                cmd,
                                self.sky3d.overlays.index_count,
                                1,
                                self.sky3d.overlays.first_index,
                                0,
                                0,
                            );
                        }
                        if !self.sky3d.translucent.is_empty() {
                            self.device.cmd_draw_indexed(
                                cmd,
                                self.sky3d.translucent.index_count,
                                1,
                                self.sky3d.translucent.first_index,
                                0,
                                0,
                            );
                        }
                    }

                    // Restore playable depth range `[0, 0.875]` for overlays, water/glass, translucent models, & FX!
                    if has_sky3d_solid || has_sky3d_trans {
                        self.device.cmd_set_viewport(cmd, 0, &viewport);
                    }

                    // 7. Map overlays (arrows, point signs, RED/BLU logos) & translucent/glass/water pass!
                    //    In Path Tracing mode, water & glass are already ray-traced with Fresnel reflection/refraction,
                    //    so we only composite crisp `stage.overlays` decals on top of the path-traced depth buffer.
                    if let Some(p) = gp {
                        p.write_ts(&self.device, cmd, fi, 8);
                    }
                    let has_sub_trans = !use_pt
                        && self.visible_submodels.iter().any(|&si| {
                            self.submodels
                                .get(submodel_draws[si].model_idx)
                                .map(|sm| !sm.translucent.is_empty())
                                .unwrap_or(false)
                        });
                    let draw_stage_trans = !use_pt && !stage.translucent.is_empty();
                    if !stage.overlays.is_empty() || draw_stage_trans || has_sub_trans {
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            w_pipe_layout,
                            0,
                            world_sets,
                            &[main_dyn_off],
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.world_vb.buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.world_ib.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        if !stage.overlays.is_empty() || draw_stage_trans {
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                w_trans,
                            );
                            if !stage.overlays.is_empty() {
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    stage.overlays.index_count,
                                    1,
                                    stage.overlays.first_index,
                                    0,
                                    0,
                                );
                            }
                            if draw_stage_trans {
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    stage.translucent.index_count,
                                    1,
                                    stage.translucent.first_index,
                                    0,
                                    0,
                                );
                            }
                        }
                        if has_sub_trans {
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                w_sub_trans,
                            );
                            for &si in &self.visible_submodels {
                                let sd = &submodel_draws[si];
                                let sm = &self.submodels[sd.model_idx];
                                if sm.translucent.is_empty() {
                                    continue;
                                }
                                let sm_pc = WorldPush {
                                    view_proj: view_proj.0,
                                    model: sd.model_mat,
                                };
                                let sm_bytes = std::slice::from_raw_parts(
                                    &sm_pc as *const WorldPush as *const u8,
                                    size_of::<WorldPush>(),
                                );
                                self.device.cmd_push_constants(
                                    cmd,
                                    w_pipe_layout,
                                    vk::ShaderStageFlags::VERTEX,
                                    0,
                                    sm_bytes,
                                );
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    sm.translucent.index_count,
                                    1,
                                    sm.translucent.first_index,
                                    0,
                                    0,
                                );
                            }
                        }
                    }

                    // 7b. Translucent, Additive (`UnLitTwoTexture` `$additive 1`), & Mod2x (`Modulate` `$mod2x 1`)
                    //     dynamic models (control point holograms, sentry laser pulses, glass hats/weapons!).
                    if !self.model_pass_idx[2].is_empty()
                        || !self.model_pass_idx[3].is_empty()
                        || !self.model_pass_idx[4].is_empty()
                    {
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            m_pipe_layout,
                            0,
                            model_sets,
                            &[main_dyn_off],
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.char_vb.buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.char_ib.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        // Match exact Source MDL mesh order (`cappoint_hologram.mdl`: additive beam+logo,
                        // then Mod2x `cappoint_logo_*_dark` multiplying both background and ring!)
                        for (bucket, pipe) in [
                            (2usize, m_trans),
                            (3usize, m_add),
                            (4usize, m_mod2x),
                        ] {
                            let idxs = &self.model_pass_idx[bucket];
                            if idxs.is_empty() {
                                continue;
                            }
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                pipe,
                            );
                            for &mi in idxs {
                                let md = &model_draws[mi];
                                let mp = ModelPush {
                                    model: md.model_mat,
                                    tint_uber: [md.tint[0], md.tint[1], md.tint[2], md.uber_glow],
                                    amb_top_sun: [
                                        md.amb_top[0],
                                        md.amb_top[1],
                                        md.amb_top[2],
                                        md.sun_vis,
                                    ],
                                    amb_bot_burn: [
                                        md.amb_bot[0],
                                        md.amb_bot[1],
                                        md.amb_bot[2],
                                        md.burn_level,
                                    ],
                                    bone_offset: md.bone_offset,
                                    cubemap_id: md.cubemap_id,
                                    burn_packed: pack_burn_info(
                                        self.burn_detail_tex_id,
                                        self.burn_detail_meta,
                                        md.has_item_paint,
                                    ),
                                    override_invuln: (md.override_mat_id as u32)
                                        | ((md.invuln_state as u32) << 16)
                                        | ((self.model_shadow_slot.get(mi).copied().unwrap_or(0)
                                            as u32)
                                            << 24),
                                };
                                let mp_bytes = std::slice::from_raw_parts(
                                    &mp as *const ModelPush as *const u8,
                                    size_of::<ModelPush>(),
                                );
                                self.device.cmd_push_constants(
                                    cmd,
                                    m_pipe_layout,
                                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                    0,
                                    mp_bytes,
                                );
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    md.slice.index_count,
                                    1,
                                    md.slice.first_index,
                                    0,
                                    0,
                                );
                            }
                        }
                    }

                    // 8. Real-time TF2 Combat FX pass (Medigun beams, rocket trails, crit sparks, explosions, tracers!)
                    if let Some(p) = gp {
                        p.write_ts(&self.device, cmd, fi, 9);
                    }
                    if prep.fx_count > 0 {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            fx_pipe,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.fx_pipe_layout,
                            0,
                            std::slice::from_ref(&self.fx_desc_set),
                            &[main_dyn_off],
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[frame.fx_buf.buffer], &[0]);
                        self.device.cmd_draw(cmd, prep.fx_count as u32, 1, 0, 0);
                    }

                    // 9. Instanced boxes / player aim sightlines / fallback projectiles
                    if prep.inst_count > 0 {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.entity_pipeline,
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.entity_pipe_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            pc_bytes,
                        );
                        self.device.cmd_bind_vertex_buffers(
                            cmd,
                            0,
                            &[self.box_vb.buffer, frame.inst_buf.buffer],
                            &[0, 0],
                        );
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.box_ib.buffer,
                            0,
                            vk::IndexType::UINT16,
                        );
                        self.device
                            .cmd_draw_indexed(cmd, 36, prep.inst_count as u32, 0, 0, 0);
                    }

                    // 9a. Authentic Valve TF2 Spy Cloak Refraction Pass (`cloak_blended_pass_ps2x.fxc`):
                    //     Snapshot current world+model+FX HDR into `refract_bg_image`, resume Pass 1,
                    //     and draw cloaked 3rd-person Spies with opaque depth-write + normal refraction!
                    if has_cloak_world {
                        self.device.cmd_end_rendering(cmd);
                        self.record_refract_bg_snapshot(cmd, vx, vy, vw, vh);
                        let depth_bar = [vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(
                                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                            )
                            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                            .dst_stage_mask(
                                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                            )
                            .dst_access_mask(
                                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                            )
                            .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .image(self.depth_image.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            })];
                        self.device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&depth_bar),
                        );
                        let cloak_color_att = [if let Some(ref ms) = self.hdr_msaa_image {
                            let mut att = vk::RenderingAttachmentInfo::default()
                                .image_view(ms.view)
                                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::LOAD);
                            if split_before_vm {
                                att = att.store_op(vk::AttachmentStoreOp::STORE);
                            } else {
                                att = att
                                    .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                                    .resolve_image_view(self.hdr_resolve_image.view)
                                    .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                    .store_op(vk::AttachmentStoreOp::DONT_CARE);
                            }
                            att
                        } else {
                            vk::RenderingAttachmentInfo::default()
                                .image_view(self.hdr_resolve_image.view)
                                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::STORE)
                        }];
                        let mut cloak_depth_att = vk::RenderingAttachmentInfo::default()
                            .image_view(self.depth_image.view)
                            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(
                                if has_glow
                                    || split_before_vm
                                    || (need_depth_resolve && self.hdr_msaa_image.is_none())
                                {
                                    vk::AttachmentStoreOp::STORE
                                } else {
                                    vk::AttachmentStoreOp::DONT_CARE
                                },
                            );
                        if !split_before_vm && resolve_depth_msaa {
                            cloak_depth_att = cloak_depth_att
                                .resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
                                .resolve_image_view(self.depth_resolve_image.view)
                                .resolve_image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL);
                        }
                        let cloak_ri = vk::RenderingInfo::default()
                            .render_area(scissor[0])
                            .layer_count(1)
                            .color_attachments(&cloak_color_att)
                            .depth_attachment(&cloak_depth_att);
                        self.device.cmd_begin_rendering(cmd, &cloak_ri);
                        self.device.cmd_set_viewport(cmd, 0, &viewport);
                        self.device.cmd_set_scissor(cmd, 0, &scissor);

                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            m_cloak,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            m_pipe_layout,
                            0,
                            model_sets,
                            &[main_dyn_off],
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.char_vb.buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.char_ib.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        for &mi in &self.model_pass_idx[5] {
                            let md = &model_draws[mi];
                            let mp = ModelPush {
                                model: md.model_mat,
                                tint_uber: [md.tint[0], md.tint[1], md.tint[2], md.uber_glow],
                                amb_top_sun: [
                                    md.amb_top[0],
                                    md.amb_top[1],
                                    md.amb_top[2],
                                    md.sun_vis,
                                ],
                                amb_bot_burn: [
                                    md.amb_bot[0],
                                    md.amb_bot[1],
                                    md.amb_bot[2],
                                    md.burn_level,
                                ],
                                bone_offset: md.bone_offset,
                                cubemap_id: md.cubemap_id,
                                burn_packed: pack_burn_info(
                                    self.burn_detail_tex_id,
                                    self.burn_detail_meta,
                                    md.has_item_paint,
                                ),
                                override_invuln: (md.override_mat_id as u32)
                                    | ((md.invuln_state as u32) << 16)
                                    | ((self.model_shadow_slot.get(mi).copied().unwrap_or(0) as u32)
                                        << 24),
                            };
                            let mp_bytes = std::slice::from_raw_parts(
                                &mp as *const ModelPush as *const u8,
                                size_of::<ModelPush>(),
                            );
                            self.device.cmd_push_constants(
                                cmd,
                                m_pipe_layout,
                                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                0,
                                mp_bytes,
                            );
                            self.device.cmd_draw_indexed(
                                cmd,
                                md.slice.index_count,
                                1,
                                md.slice.first_index,
                                0,
                                0,
                            );
                        }
                    }

                    // 9b. When a cloaked POV viewmodel needs `refract_bg_image` behind it, snapshot HDR
                    //     before Step 10 while keeping world depth `[0, 0.875]` intact (`load_op = LOAD`)!
                    if split_before_vm {
                        self.device.cmd_end_rendering(cmd);
                        self.record_refract_bg_snapshot(cmd, vx, vy, vw, vh);
                        let depth_bar = [vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(
                                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                            )
                            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                            .dst_stage_mask(
                                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                            )
                            .dst_access_mask(
                                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                            )
                            .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .image(self.depth_image.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            })];
                        self.device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&depth_bar),
                        );
                        let vm_color_att = [if let Some(ref ms) = self.hdr_msaa_image {
                            vk::RenderingAttachmentInfo::default()
                                .image_view(ms.view)
                                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                                .resolve_image_view(self.hdr_resolve_image.view)
                                .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                        } else {
                            vk::RenderingAttachmentInfo::default()
                                .image_view(self.hdr_resolve_image.view)
                                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::STORE)
                        }];
                        let mut vm_depth_att = vk::RenderingAttachmentInfo::default()
                            .image_view(self.depth_image.view)
                            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(
                                if has_glow || (need_depth_resolve && self.hdr_msaa_image.is_none()) {
                                    vk::AttachmentStoreOp::STORE
                                } else {
                                    vk::AttachmentStoreOp::DONT_CARE
                                },
                            );
                        if resolve_depth_msaa {
                            vm_depth_att = vm_depth_att
                                .resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
                                .resolve_image_view(self.depth_resolve_image.view)
                                .resolve_image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL);
                        }
                        let vm_ri = vk::RenderingInfo::default()
                            .render_area(scissor[0])
                            .layer_count(1)
                            .color_attachments(&vm_color_att)
                            .depth_attachment(&vm_depth_att);
                        self.device.cmd_begin_rendering(cmd, &vm_ri);
                        self.device.cmd_set_scissor(cmd, 0, &scissor);
                    }

                    // 10. First-person POV Viewmodel pass (`c_arms` + bone-merged active weapon with VM FOV!)
                    //     Uses Reverse-Z partition `[0.875, 1.0]` with ZERO depth clear — preserves world depth
                    //     for Pass 2.6 glow masks while guaranteeing viewmodel never clips into walls!
                    if has_vm || prep.vm_fx_count > 0 {
                        self.device.cmd_set_viewport(cmd, 0, &vm_viewport);
                    }
                    if has_vm {

                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            m_pipe_layout,
                            0,
                            model_sets,
                            &[vm_dyn_off],
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.char_vb.buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.char_ib.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        let vm_passes = [
                            (Some(ModelBlendPass::Opaque), false, m_opaque),
                            (Some(ModelBlendPass::OpaqueNoCull), false, m_nocull),
                            (Some(ModelBlendPass::Translucent), false, m_trans),
                            (Some(ModelBlendPass::Additive), false, m_add),
                            (Some(ModelBlendPass::Mod2x), false, m_mod2x),
                            (None, true, m_cloak),
                        ];
                        let mut bound_vm_pipe = vk::Pipeline::null();
                        for (target_blend, want_cloak, pipe) in vm_passes {
                            let matches_md = |md: &ModelDraw| -> bool {
                                md.slice.index_count > 0
                                    && if want_cloak {
                                        md.invuln_state >= 16
                                    } else {
                                        md.invuln_state < 16 && Some(md.blend) == target_blend
                                    }
                            };
                            if !viewmodel_draws.iter().any(matches_md) {
                                continue;
                            }
                            let use_fast_split = target_blend == Some(ModelBlendPass::Opaque)
                                && !want_cloak
                                && m_vm_fast != m_opaque;
                            if !use_fast_split && bound_vm_pipe != pipe {
                                self.device.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    pipe,
                                );
                                bound_vm_pipe = pipe;
                            }
                            for md in viewmodel_draws {
                                if !matches_md(md) {
                                    continue;
                                }
                                if use_fast_split {
                                    let want_pipe = if self.model_slice_is_fast(md) {
                                        m_vm_fast
                                    } else {
                                        m_opaque
                                    };
                                    if bound_vm_pipe != want_pipe {
                                        self.device.cmd_bind_pipeline(
                                            cmd,
                                            vk::PipelineBindPoint::GRAPHICS,
                                            want_pipe,
                                        );
                                        bound_vm_pipe = want_pipe;
                                    }
                                }
                                let mp = ModelPush {
                                    model: md.model_mat,
                                    tint_uber: [md.tint[0], md.tint[1], md.tint[2], md.uber_glow],
                                    amb_top_sun: [
                                        md.amb_top[0],
                                        md.amb_top[1],
                                        md.amb_top[2],
                                        md.sun_vis,
                                    ],
                                    amb_bot_burn: [
                                        md.amb_bot[0],
                                        md.amb_bot[1],
                                        md.amb_bot[2],
                                        md.burn_level,
                                    ],
                                    bone_offset: md.bone_offset,
                                    cubemap_id: (md.cubemap_id & 0xFFFF_FF00)
                                        | if (md.cubemap_id & 0xFF) != 0 {
                                            md.cubemap_id & 0xFF
                                        } else {
                                            prep.cam_cubemap & 0xFF
                                        },
                                    burn_packed: pack_burn_info(
                                        self.burn_detail_tex_id,
                                        self.burn_detail_meta,
                                        md.has_item_paint,
                                    ),
                                    override_invuln: (md.override_mat_id as u32)
                                        | ((md.invuln_state as u32) << 16)
                                        | (0xFFu32 << 24),
                                };
                                let mp_bytes = std::slice::from_raw_parts(
                                    &mp as *const ModelPush as *const u8,
                                    size_of::<ModelPush>(),
                                );
                                self.device.cmd_push_constants(
                                    cmd,
                                    m_pipe_layout,
                                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                    0,
                                    mp_bytes,
                                );
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    md.slice.index_count,
                                    1,
                                    md.slice.first_index,
                                    0,
                                    0,
                                );
                            }
                        }
                    }

                    // 10b. POV Viewmodel FX & Screen Overlay pass (muzzle flashes in VM FOV + `effects/imcookin`)
                    if prep.vm_fx_count > 0 {
                        let dyn_off = if vm_view_proj.is_some() {
                            vm_dyn_off
                        } else {
                            main_dyn_off
                        };
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            fx_pipe,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.fx_pipe_layout,
                            0,
                            std::slice::from_ref(&self.fx_desc_set),
                            &[dyn_off],
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[frame.fx_buf.buffer], &[0]);
                        self.device.cmd_draw(
                            cmd,
                            prep.vm_fx_count as u32,
                            1,
                            prep.fx_count as u32,
                            0,
                        );
                    }
                }
                self.device.cmd_end_rendering(cmd);
                if let Some(p) = gp {
                    p.write_ts(&self.device, cmd, fi, 10);
                }

                // Transition resolved linear HDR image (+ optional 1x depth resolve) for Pass 1.5/2/3
                let run_bloom = bloom_strength > 0.001;
                let inv_sw = 1.0 / (self.swapchain_extent.width.max(1) as f32);
                let inv_sh = 1.0 / (self.swapchain_extent.height.max(1) as f32);
                let uv_bounds = [
                    vx as f32 * inv_sw,
                    vy as f32 * inv_sh,
                    (vx as u32 + vw) as f32 * inv_sw,
                    (vy as u32 + vh) as f32 * inv_sh,
                ];

                if need_depth_resolve && !resolve_depth_msaa {
                    // 1x MSAA fallback: copy `depth_image` -> `depth_resolve_image` cleanly
                    let pre_cp = [
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(
                                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                            )
                            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                            .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .image(self.depth_image.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            }),
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(
                                vk::PipelineStageFlags2::COMPUTE_SHADER
                                    | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            )
                            .src_access_mask(vk::AccessFlags2::NONE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .old_layout(vk::ImageLayout::UNDEFINED)
                            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .image(self.depth_resolve_image.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            }),
                    ];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&pre_cp),
                    );
                    let region = [vk::ImageCopy::default()
                        .src_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .dst_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .extent(vk::Extent3D {
                            width: self.swapchain_extent.width,
                            height: self.swapchain_extent.height,
                            depth: 1,
                        })];
                    self.device.cmd_copy_image(
                        cmd,
                        self.depth_image.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        self.depth_resolve_image.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }

                let mut p2_pre_bars = [vk::ImageMemoryBarrier2::default(); 7];
                let mut p2_pre_len = 0usize;
                p2_pre_bars[p2_pre_len] = image_barrier(
                    self.hdr_resolve_image.image,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                );
                p2_pre_len += 1;
                if need_depth_resolve {
                    if resolve_depth_msaa {
                        p2_pre_bars[p2_pre_len] = vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                            .dst_stage_mask(
                                vk::PipelineStageFlags2::COMPUTE_SHADER
                                    | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            )
                            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                            .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image(self.depth_resolve_image.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            });
                        p2_pre_len += 1;
                    } else {
                        p2_pre_bars[p2_pre_len] = vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COPY)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(
                                vk::PipelineStageFlags2::COMPUTE_SHADER
                                    | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            )
                            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image(self.depth_resolve_image.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            });
                        p2_pre_len += 1;
                        if has_glow {
                            p2_pre_bars[p2_pre_len] = vk::ImageMemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                                .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                                .dst_stage_mask(
                                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                                )
                                .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ)
                                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                                .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                                .image(self.depth_image.image)
                                .subresource_range(vk::ImageSubresourceRange {
                                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                                    base_mip_level: 0,
                                    level_count: 1,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                });
                            p2_pre_len += 1;
                        }
                    }
                }
                if run_ao || run_rt_ao_gi {
                    p2_pre_bars[p2_pre_len] = image_barrier(
                        self.ao_a_image.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER
                            | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    );
                    p2_pre_len += 1;
                }
                if run_rt_ao_gi {
                    p2_pre_bars[p2_pre_len] = image_barrier(
                        self.rt_gi_a_image.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER
                            | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    );
                    p2_pre_len += 1;
                }
                if run_bloom && !use_kawase {
                    p2_pre_bars[p2_pre_len] = image_barrier(
                        self.bloom_a_image.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER
                            | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    );
                    p2_pre_len += 1;
                }
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(&p2_pre_bars[..p2_pre_len]),
                );

                // =========================================================================
                // PASS 1.5 (Gated): Half-Res GTAO OR Hardware RTAO + 1-Bounce Colored RT GI
                //                   + Depth-Preserving Bilateral Blurs (0.00 ms in Vanilla!)
                // =========================================================================
                if run_ao || run_rt_ao_gi {
                    let aw = self.ao_extent.width;
                    let ah = self.ao_extent.height;
                    let inv_aw = 1.0 / (aw.max(1) as f32);
                    let inv_ah = 1.0 / (ah.max(1) as f32);
                    let pc_ao = PostPush {
                        uv_bounds,
                        params: [aw as f32, ah as f32, inv_aw, inv_ah],
                        overlay: [inv_sw, inv_sh, 0.0, 0.0],
                    };
                    let pc_ao_bytes = std::slice::from_raw_parts(
                        &pc_ao as *const PostPush as *const u8,
                        size_of::<PostPush>(),
                    );
                    if run_rt_ao_gi {
                        let rt = self.rt_ctx.as_ref().unwrap();
                        let rt_ao_sets = [
                            self.post_sets.gtao,
                            rt.rt_desc_sets[fi],
                            self.desc_set,
                            self.char_desc_sets[fi],
                        ];
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            rt.ao_gi_pipeline,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            rt.ao_gi_pipe_layout,
                            0,
                            &rt_ao_sets,
                            &[post_dyn_off, main_dyn_off],
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            rt.ao_gi_pipe_layout,
                            vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                            0,
                            pc_ao_bytes,
                        );
                        self.device
                            .cmd_dispatch(cmd, (aw + 7) / 8, (ah + 3) / 4, 1);
                    } else {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.gtao_pipeline,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.post_pipe_layout,
                            0,
                            std::slice::from_ref(&self.post_sets.gtao),
                            &[post_dyn_off],
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.post_pipe_layout,
                            vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                            0,
                            pc_ao_bytes,
                        );
                        self.device
                            .cmd_dispatch(cmd, (aw + 7) / 8, (ah + 7) / 8, 1);
                    }

                    // Overlap AO H-blur & GI H-blur behind ONE fused barrier, and AO V-blur & GI V-blur behind ONE fused barrier
                    // (eliminates 2 compute pipeline flushes and lets RDNA 4 CUs execute both blurs concurrently!)
                    if run_ao || run_rt_gi {
                        let mut h_bars = [vk::ImageMemoryBarrier2::default(); 4];
                        let mut h_len = 0usize;
                        if run_ao {
                            h_bars[h_len] = image_barrier(
                                self.ao_a_image.image,
                                vk::ImageLayout::GENERAL,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_SAMPLED_READ,
                            );
                            h_bars[h_len + 1] = image_barrier(
                                self.ao_b_image.image,
                                vk::ImageLayout::UNDEFINED,
                                vk::ImageLayout::GENERAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::NONE,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            );
                            h_len += 2;
                        }
                        if run_rt_gi {
                            h_bars[h_len] = image_barrier(
                                self.rt_gi_a_image.image,
                                vk::ImageLayout::GENERAL,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_SAMPLED_READ,
                            );
                            h_bars[h_len + 1] = image_barrier(
                                self.rt_gi_b_image.image,
                                vk::ImageLayout::UNDEFINED,
                                vk::ImageLayout::GENERAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::NONE,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            );
                            h_len += 2;
                        }
                        self.device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default()
                                .image_memory_barriers(&h_bars[..h_len]),
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.post_pipe_layout,
                            vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                            0,
                            pc_ao_bytes,
                        );
                        if run_ao {
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.gtao_blur_h_pipeline,
                            );
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.post_pipe_layout,
                                0,
                                std::slice::from_ref(&self.post_sets.gtao_blur_h),
                                &[post_dyn_off],
                            );
                            self.device
                                .cmd_dispatch(cmd, (aw + 31) / 32, (ah + 7) / 8, 1);
                        }
                        if run_rt_gi {
                            let rt = self.rt_ctx.as_ref().unwrap();
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                rt.gi_blur_h_pipeline,
                            );
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.post_pipe_layout,
                                0,
                                std::slice::from_ref(&self.post_sets.rt_gi_blur_h),
                                &[post_dyn_off],
                            );
                            self.device
                                .cmd_dispatch(cmd, (aw + 31) / 32, (ah + 7) / 8, 1);
                        }

                        let mut v_bars = [vk::ImageMemoryBarrier2::default(); 4];
                        let mut v_len = 0usize;
                        if run_ao {
                            v_bars[v_len] = image_barrier(
                                self.ao_b_image.image,
                                vk::ImageLayout::GENERAL,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_SAMPLED_READ,
                            );
                            v_bars[v_len + 1] = image_barrier(
                                self.ao_a_image.image,
                                vk::ImageLayout::UNDEFINED,
                                vk::ImageLayout::GENERAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::NONE,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            );
                            v_len += 2;
                        }
                        if run_rt_gi {
                            v_bars[v_len] = image_barrier(
                                self.rt_gi_b_image.image,
                                vk::ImageLayout::GENERAL,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_SAMPLED_READ,
                            );
                            v_bars[v_len + 1] = image_barrier(
                                self.rt_gi_a_image.image,
                                vk::ImageLayout::UNDEFINED,
                                vk::ImageLayout::GENERAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::NONE,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            );
                            v_len += 2;
                        }
                        self.device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default()
                                .image_memory_barriers(&v_bars[..v_len]),
                        );
                        if run_ao {
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.gtao_blur_v_pipeline,
                            );
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.post_pipe_layout,
                                0,
                                std::slice::from_ref(&self.post_sets.gtao_blur_v),
                                &[post_dyn_off],
                            );
                            self.device
                                .cmd_dispatch(cmd, (aw + 7) / 8, (ah + 31) / 32, 1);
                        }
                        if run_rt_gi {
                            let rt = self.rt_ctx.as_ref().unwrap();
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                rt.gi_blur_v_pipeline,
                            );
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.post_pipe_layout,
                                0,
                                std::slice::from_ref(&self.post_sets.rt_gi_blur_v),
                                &[post_dyn_off],
                            );
                            self.device
                                .cmd_dispatch(cmd, (aw + 7) / 8, (ah + 31) / 32, 1);
                        }
                    }

                    let mut done_bars = [vk::ImageMemoryBarrier2::default(); 2];
                    let mut done_len = 0usize;
                    done_bars[done_len] = image_barrier(
                        self.ao_a_image.image,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                    );
                    done_len += 1;
                    if run_rt_ao_gi {
                        done_bars[done_len] = image_barrier(
                            self.rt_gi_a_image.image,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                        );
                        done_len += 1;
                    }
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default()
                            .image_memory_barriers(&done_bars[..done_len]),
                    );
                }

                if let Some(p) = gp {
                    p.write_ts(&self.device, cmd, fi, 11);
                }

                // =========================================================================
                // PASS 2: Pure-Compute HDR Bloom (Vanilla 1/4 Gauss OR 5-Mip Kawase Pyramid)
                //         Zero graphics render passes & zero CB/ROP metadata drains!
                // =========================================================================
                if use_kawase {
                    // Batch ALL Kawase down+up `UNDEFINED -> GENERAL` transitions into ONE upfront barrier
                    // (cuts 18 pipeline barriers -> 10!)
                    let mut init_k_bars = [vk::ImageMemoryBarrier2::default(); KAWASE_MIPS * 2 - 1];
                    for mip in 0..KAWASE_MIPS {
                        init_k_bars[mip] = image_barrier(
                            self.kawase_down[mip].image,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::GENERAL,
                            vk::PipelineStageFlags2::COMPUTE_SHADER
                                | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            vk::AccessFlags2::NONE,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        );
                    }
                    for mip in 0..(KAWASE_MIPS - 1) {
                        init_k_bars[KAWASE_MIPS + mip] = image_barrier(
                            self.kawase_up[mip].image,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::GENERAL,
                            vk::PipelineStageFlags2::COMPUTE_SHADER
                                | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            vk::AccessFlags2::NONE,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        );
                    }
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&init_k_bars),
                    );

                    // 2a. 5-level Jimenez/CoD Downsample (`hdr -> kd[0] -> kd[1] -> ... -> kd[4]`)
                    for mip in 0..KAWASE_MIPS {
                        let dst_ext = self.kawase_extents[mip];
                        let (src_inv_w, src_inv_h) = if mip == 0 {
                            (inv_sw, inv_sh)
                        } else {
                            let se = self.kawase_extents[mip - 1];
                            (1.0 / (se.width.max(1) as f32), 1.0 / (se.height.max(1) as f32))
                        };
                        if mip == 0 {
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.kawase_extract_pipeline,
                            );
                        } else if mip == 1 {
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.kawase_down_pipeline,
                            );
                        }
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.post_pipe_layout,
                            0,
                            std::slice::from_ref(&self.post_sets.kawase_down[mip]),
                            &[post_dyn_off],
                        );
                        let pc_kd = PostPush {
                            uv_bounds,
                            params: [
                                dst_ext.width as f32,
                                dst_ext.height as f32,
                                1.0 / (dst_ext.width.max(1) as f32),
                                1.0 / (dst_ext.height.max(1) as f32),
                            ],
                            overlay: [src_inv_w, src_inv_h, 1.0, mip as f32],
                        };
                        self.device.cmd_push_constants(
                            cmd,
                            self.post_pipe_layout,
                            vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                            0,
                            std::slice::from_raw_parts(
                                &pc_kd as *const PostPush as *const u8,
                                size_of::<PostPush>(),
                            ),
                        );
                        self.device.cmd_dispatch(
                            cmd,
                            (dst_ext.width + 7) / 8,
                            (dst_ext.height + 7) / 8,
                            1,
                        );
                        let to_read = [image_barrier(
                            self.kawase_down[mip].image,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            vk::PipelineStageFlags2::COMPUTE_SHADER
                                | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                        )];
                        self.device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                        );
                    }

                    // 2b. 4-level Tent-Filter Upsample (`kd[4]+kd[3] -> ku[3] -> ... -> ku[0]`)
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.kawase_up_pipeline,
                    );
                    for mip in (0..(KAWASE_MIPS - 1)).rev() {
                        let dst_ext = self.kawase_extents[mip];
                        let src_ext = self.kawase_extents[mip + 1];
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.post_pipe_layout,
                            0,
                            std::slice::from_ref(&self.post_sets.kawase_up[mip]),
                            &[post_dyn_off],
                        );
                        let pc_ku = PostPush {
                            uv_bounds,
                            params: [
                                dst_ext.width as f32,
                                dst_ext.height as f32,
                                1.0 / (dst_ext.width.max(1) as f32),
                                1.0 / (dst_ext.height.max(1) as f32),
                            ],
                            overlay: [
                                1.0 / (src_ext.width.max(1) as f32),
                                1.0 / (src_ext.height.max(1) as f32),
                                1.0,
                                mip as f32,
                            ],
                        };
                        self.device.cmd_push_constants(
                            cmd,
                            self.post_pipe_layout,
                            vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                            0,
                            std::slice::from_raw_parts(
                                &pc_ku as *const PostPush as *const u8,
                                size_of::<PostPush>(),
                            ),
                        );
                        self.device.cmd_dispatch(
                            cmd,
                            (dst_ext.width + 7) / 8,
                            (dst_ext.height + 7) / 8,
                            1,
                        );
                        let to_read = [image_barrier(
                            self.kawase_up[mip].image,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            vk::PipelineStageFlags2::COMPUTE_SHADER
                                | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                        )];
                        self.device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                        );
                    }
                } else if run_bloom {
                    let bw = self.bloom_extent.width;
                    let bh = self.bloom_extent.height;
                    let inv_bw = 1.0 / (bw.max(1) as f32);
                    let inv_bh = 1.0 / (bh.max(1) as f32);

                    // 2a. Bright-extract downsample -> bloom_a (16x16 compute workgroups)
                    let ext_pipe = if is_vanilla {
                        self.bloom_extract_pipeline
                    } else {
                        self.bloom_extract_custom_pipeline
                    };
                    let ext_thresh = if is_vanilla { 1.42 } else { vcfg.bloom_threshold };
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        ext_pipe,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.post_pipe_layout,
                        0,
                        std::slice::from_ref(&self.post_sets.extract),
                        &[post_dyn_off],
                    );
                    let pc_ext = PostPush {
                        uv_bounds,
                        params: [inv_bw, ext_thresh, inv_sw, inv_sh],
                        overlay: [bw as f32, bh as f32, inv_bh, 0.0],
                    };
                    self.device.cmd_push_constants(
                        cmd,
                        self.post_pipe_layout,
                        vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                        0,
                        std::slice::from_raw_parts(
                            &pc_ext as *const PostPush as *const u8,
                            size_of::<PostPush>(),
                        ),
                    );
                    self.device
                        .cmd_dispatch(cmd, (bw + 15) / 16, (bh + 15) / 16, 1);

                    // 2b. Horizontal Gaussian blur (bloom_a -> bloom_b, 32x8 L1-friendly strips)
                    let h_barriers = [
                        image_barrier(
                            self.bloom_a_image.image,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                        ),
                        image_barrier(
                            self.bloom_b_image.image,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::GENERAL,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::NONE,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        ),
                    ];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&h_barriers),
                    );
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_blur_h_pipeline,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.post_pipe_layout,
                        0,
                        std::slice::from_ref(&self.post_sets.blur_h),
                        &[post_dyn_off],
                    );
                    let pc_blur = PostPush {
                        uv_bounds,
                        params: [bw as f32, bh as f32, inv_bw, inv_bh],
                        overlay: [0.0; 4],
                    };
                    self.device.cmd_push_constants(
                        cmd,
                        self.post_pipe_layout,
                        vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                        0,
                        std::slice::from_raw_parts(
                            &pc_blur as *const PostPush as *const u8,
                            size_of::<PostPush>(),
                        ),
                    );
                    self.device
                        .cmd_dispatch(cmd, (bw + 31) / 32, (bh + 7) / 8, 1);

                    // 2c. Vertical Gaussian blur (bloom_b -> bloom_a, 8x32 L1-friendly strips)
                    let v_barriers = [
                        image_barrier(
                            self.bloom_b_image.image,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                        ),
                        image_barrier(
                            self.bloom_a_image.image,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::GENERAL,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::NONE,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        ),
                    ];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&v_barriers),
                    );
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_blur_v_pipeline,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.post_pipe_layout,
                        0,
                        std::slice::from_ref(&self.post_sets.blur_v),
                        &[post_dyn_off],
                    );
                    self.device
                        .cmd_dispatch(cmd, (bw + 7) / 8, (bh + 31) / 32, 1);

                    let ba_to_read = [image_barrier(
                        self.bloom_a_image.image,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER
                            | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                    )];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&ba_to_read),
                    );
                }

                // 2d. Parallel 12x8 GPU HDR Auto-Exposure (`exposure.comp`, Valve `TurnOnToneMapping`):
                //     Skip when auto-exposure is inactive; defer `exp_bar` until Pass 3 so compute overlaps
                //     cleanly with Pass 2.5 (portrait) and Pass 2.6 (glow mask)!
                let tmin = if !is_vanilla && vcfg.exposure_min_override > 0.001 {
                    vcfg.exposure_min_override
                } else {
                    self.bsp_env.tonemap_min
                };
                let tmax = if !is_vanilla && vcfg.exposure_max_override > 0.001 {
                    vcfg.exposure_max_override.max(tmin + 0.01)
                } else {
                    self.bsp_env.tonemap_max
                };
                let use_auto_exp = run_bloom
                    && (is_vanilla || (vcfg.auto_exposure && vcfg.exposure_manual <= 0.001))
                    && tmax > tmin + 1e-4;
                if use_auto_exp {
                    let exp_pipe = if is_vanilla {
                        self.exposure_pipeline
                    } else {
                        self.exposure_custom_pipeline
                    };
                    let exp_ds = if use_kawase {
                        self.post_sets.exposure_kawase
                    } else {
                        self.post_sets.composite[fi]
                    };
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        exp_pipe,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.post_pipe_layout,
                        0,
                        std::slice::from_ref(&exp_ds),
                        &[post_dyn_off],
                    );
                    let pc_exp = PostPush {
                        uv_bounds: [
                            exp_dt,
                            if exp_reset { 1.0 } else { 0.0 },
                            1.0,
                            0.0,
                        ],
                        params: [
                            bloom_strength,
                            self.bsp_env.tonemap_exposure,
                            0.0,
                            0.0,
                        ],
                        overlay: [0.0, 0.0, tmin, tmax],
                    };
                    self.device.cmd_push_constants(
                        cmd,
                        self.post_pipe_layout,
                        vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                        0,
                        std::slice::from_raw_parts(
                            &pc_exp as *const PostPush as *const u8,
                            size_of::<PostPush>(),
                        ),
                    );
                    self.device.cmd_dispatch(cmd, 1, 1, 1);
                    exp_dispatched = true;
                }
            }
            if let Some(p) = gp {
                if !draw_3d {
                    for sl in 4..=11 {
                        p.write_ts(&self.device, cmd, fi, sl);
                    }
                }
                p.write_ts(&self.device, cmd, fi, 12);
            }

            // =========================================================================
            // PASS 2.5: Live 4x MSAA HDR 3D HUD Class Portrait (`256x512`, `RGBA16F` + `D32F`)
            //           Hash-cached: skipped completely when portrait pose & draws are unchanged!
            // =========================================================================
            let mut ran_portrait = false;
            if let Some(port) = portrait {
                if prep.portrait_dirty {
                    ran_portrait = true;
                    let mut port_pre_bars = [vk::ImageMemoryBarrier2::default(); 3];
                    let mut port_pre_len = 0usize;
                    port_pre_bars[port_pre_len] = image_barrier(
                        self.portrait_resolve_image.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    );
                    port_pre_len += 1;
                    if let Some(ref ms) = self.portrait_msaa_image {
                        port_pre_bars[port_pre_len] = image_barrier(
                            ms.image,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                            vk::AccessFlags2::NONE,
                            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                        );
                        port_pre_len += 1;
                    }
                    port_pre_bars[port_pre_len] = vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(
                            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        )
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(
                            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        )
                        .dst_access_mask(
                            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                        )
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .image(self.portrait_depth_image.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        });
                    port_pre_len += 1;
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default()
                            .image_memory_barriers(&port_pre_bars[..port_pre_len]),
                    );

                    let port_clear_color = vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [0.0, 0.0, 0.0, 0.0],
                        },
                    };
                    let port_color_att = [if let Some(ref ms) = self.portrait_msaa_image {
                        vk::RenderingAttachmentInfo::default()
                            .image_view(ms.view)
                            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                            .resolve_image_view(self.portrait_resolve_image.view)
                            .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::CLEAR)
                            .store_op(vk::AttachmentStoreOp::DONT_CARE)
                            .clear_value(port_clear_color)
                    } else {
                        vk::RenderingAttachmentInfo::default()
                            .image_view(self.portrait_resolve_image.view)
                            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::CLEAR)
                            .store_op(vk::AttachmentStoreOp::STORE)
                            .clear_value(port_clear_color)
                    }];
                    let port_depth_att = vk::RenderingAttachmentInfo::default()
                        .image_view(self.portrait_depth_image.view)
                        .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::DONT_CARE)
                        .clear_value(vk::ClearValue {
                            depth_stencil: vk::ClearDepthStencilValue {
                                depth: 0.0, // Reverse-Z!
                                stencil: 0,
                            },
                        });
                    let port_ext = vk::Extent2D {
                        width: PORTRAIT_W,
                        height: PORTRAIT_H,
                    };
                    let port_sc = [vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: port_ext,
                    }];
                    let port_vp = [vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: PORTRAIT_W as f32,
                        height: PORTRAIT_H as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }];
                    let port_ri = vk::RenderingInfo::default()
                        .render_area(port_sc[0])
                        .layer_count(1)
                        .color_attachments(&port_color_att)
                        .depth_attachment(&port_depth_att);
                    self.device.cmd_begin_rendering(cmd, &port_ri);
                    self.device.cmd_set_viewport(cmd, 0, &port_vp);
                    self.device.cmd_set_scissor(cmd, 0, &port_sc);

                    let sets = [
                        self.desc_set,
                        self.char_desc_sets[fi],
                        self.shadow_desc_sets[fi],
                    ];
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.portrait_model_pipe_layout,
                        0,
                        &sets,
                        &[portrait_dyn_off],
                    );
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[self.char_vb.buffer], &[0]);
                    self.device.cmd_bind_index_buffer(
                        cmd,
                        self.char_ib.buffer,
                        0,
                        vk::IndexType::UINT32,
                    );
                    let port_passes = [
                        (ModelBlendPass::Opaque, self.portrait_model_pipeline),
                        (ModelBlendPass::OpaqueNoCull, self.portrait_model_nocull_pipeline),
                        (ModelBlendPass::Translucent, self.portrait_model_translucent_pipeline),
                        (ModelBlendPass::Additive, self.portrait_model_additive_pipeline),
                        (ModelBlendPass::Mod2x, self.portrait_model_mod2x_pipeline),
                    ];
                    let mut bound_p_pipe = vk::Pipeline::null();
                    for (target_blend, pipe) in port_passes {
                        if !port
                            .draws
                            .iter()
                            .any(|md| md.blend == target_blend && md.slice.index_count > 0)
                        {
                            continue;
                        }
                        let use_fast_split = target_blend == ModelBlendPass::Opaque;
                        if !use_fast_split && bound_p_pipe != pipe {
                            self.device
                                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                            bound_p_pipe = pipe;
                        }
                        for md in port.draws {
                            if md.blend != target_blend || md.slice.index_count == 0 {
                                continue;
                            }
                            if use_fast_split {
                                let want_pipe = if self.model_slice_is_fast(md) {
                                    self.portrait_model_fast_pipeline
                                } else {
                                    self.portrait_model_pipeline
                                };
                                if bound_p_pipe != want_pipe {
                                    self.device.cmd_bind_pipeline(
                                        cmd,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        want_pipe,
                                    );
                                    bound_p_pipe = want_pipe;
                                }
                            }
                            let mp = ModelPush {
                                model: md.model_mat,
                                tint_uber: [md.tint[0], md.tint[1], md.tint[2], md.uber_glow],
                                amb_top_sun: [
                                    md.amb_top[0],
                                    md.amb_top[1],
                                    md.amb_top[2],
                                    md.sun_vis,
                                ],
                                amb_bot_burn: [
                                    md.amb_bot[0],
                                    md.amb_bot[1],
                                    md.amb_bot[2],
                                    md.burn_level,
                                ],
                                bone_offset: md.bone_offset,
                                cubemap_id: md.cubemap_id,
                                burn_packed: pack_burn_info(
                                    self.burn_detail_tex_id,
                                    self.burn_detail_meta,
                                    md.has_item_paint,
                                ),
                                override_invuln: (md.override_mat_id as u32)
                                    | ((md.invuln_state as u32) << 16)
                                    | (0xFFu32 << 24),
                            };
                            let mp_bytes = std::slice::from_raw_parts(
                                &mp as *const ModelPush as *const u8,
                                size_of::<ModelPush>(),
                            );
                            self.device.cmd_push_constants(
                                cmd,
                                self.portrait_model_pipe_layout,
                                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                0,
                                mp_bytes,
                            );
                            self.device.cmd_draw_indexed(
                                cmd,
                                md.slice.index_count,
                                1,
                                md.slice.first_index,
                                0,
                                0,
                            );
                        }
                    }
                    self.device.cmd_end_rendering(cmd);
                }
            }
            if let Some(p) = gp {
                p.write_ts(&self.device, cmd, fi, 13);
            }

            // =========================================================================
            // PASS 2.6: Valve TF2 `CGlowObjectManager` Silhouette Mask (world depth preserved in [0, 0.875]!)
            // =========================================================================
            let ran_glow_mask = draw_3d && prep.has_glow;
            if ran_glow_mask {
                let vm_slice = if !viewmodel_draws.is_empty() && vm_view_proj.is_some() {
                    viewmodel_draws
                } else {
                    &[]
                };
                self.record_glow_mask_pass(
                    cmd,
                    fi,
                    main_dyn_off,
                    vm_dyn_off,
                    vx,
                    vy,
                    vw,
                    vh,
                    prep.glow_uv_bounds,
                    glow_draws,
                    vm_slice,
                );
            }
            if let Some(p) = gp {
                p.write_ts(&self.device, cmd, fi, 14);
            }

            // =========================================================================
            // PASS 3: Final Swapchain Composite (Source HDR Tonemap + Bloom) + Crisp egui UI
            //         Single merged Sync2 barrier for exposure SSBO, portrait, glow mask, & swapchain!
            // =========================================================================
            let mut pass3_img_bars = [vk::ImageMemoryBarrier2::default(); 3];
            let mut p3_img_len = 0usize;
            if ran_portrait {
                pass3_img_bars[p3_img_len] = image_barrier(
                    self.portrait_resolve_image.image,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                );
                p3_img_len += 1;
            } else if prep.portrait_need_sync {
                pass3_img_bars[p3_img_len] = image_barrier(
                    self.portrait_resolve_image.image,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                );
                p3_img_len += 1;
            }
            if ran_glow_mask {
                pass3_img_bars[p3_img_len] = image_barrier(
                    self.glow_mask_image.image,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                );
                p3_img_len += 1;
            }
            pass3_img_bars[p3_img_len] = image_barrier(
                color_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            p3_img_len += 1;
            let exp_mem_bar = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
            let dep_info = if exp_dispatched {
                vk::DependencyInfo::default()
                    .memory_barriers(&exp_mem_bar)
                    .image_memory_barriers(&pass3_img_bars[..p3_img_len])
            } else {
                vk::DependencyInfo::default().image_memory_barriers(&pass3_img_bars[..p3_img_len])
            };
            self.device.cmd_pipeline_barrier2(cmd, &dep_info);

            let full_viewport = draw_3d
                && vx == 0
                && vy == 0
                && vw == self.swapchain_extent.width
                && vh == self.swapchain_extent.height;
            let color_att = [vk::RenderingAttachmentInfo::default()
                .image_view(color_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(if full_viewport {
                    vk::AttachmentLoadOp::DONT_CARE
                } else {
                    vk::AttachmentLoadOp::CLEAR
                })
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0055, 0.0072, 0.0108, 1.0],
                    },
                })];
            let swap_render_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: self.swapchain_extent,
                })
                .layer_count(1)
                .color_attachments(&color_att);

            self.device.cmd_begin_rendering(cmd, &swap_render_info);

            if draw_3d {
                let comp_vp = [vk::Viewport {
                    x: vx as f32,
                    y: vy as f32,
                    width: vw as f32,
                    height: vh as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }];
                let comp_sc = [vk::Rect2D {
                    offset: vk::Offset2D { x: vx, y: vy },
                    extent: vk::Extent2D {
                        width: vw,
                        height: vh,
                    },
                }];
                let inv_sw = 1.0 / (self.swapchain_extent.width.max(1) as f32);
                let inv_sh = 1.0 / (self.swapchain_extent.height.max(1) as f32);
                let uv_bounds = [
                    vx as f32 * inv_sw,
                    vy as f32 * inv_sh,
                    (vx as u32 + vw) as f32 * inv_sw,
                    (vy as u32 + vh) as f32 * inv_sh,
                ];
                self.device.cmd_set_viewport(cmd, 0, &comp_vp);
                self.device.cmd_set_scissor(cmd, 0, &comp_sc);
                let comp_pipe = if is_vanilla {
                    self.composite_pipeline
                } else if !vcfg.custom_post_shader.trim().is_empty() {
                    self.user_post_pipeline
                        .unwrap_or(self.composite_custom_pipeline)
                } else if composite_fast_ok
                    && vcfg.tonemap_mode == TonemapMode::AgX
                    && pov_invuln_overlay == 0
                {
                    self.composite_fast_agx_pipeline
                } else if composite_fast_ok {
                    self.composite_fast_pipeline
                } else {
                    self.composite_custom_pipeline
                };
                let comp_ds = if use_kawase {
                    self.post_sets.composite_kawase[fi]
                } else {
                    self.post_sets.composite[fi]
                };
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    comp_pipe,
                );
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.post_pipe_layout,
                    0,
                    std::slice::from_ref(&comp_ds),
                    &[post_dyn_off],
                );
                let eff_bloom = if !is_vanilla && vcfg.bloom_ignore_map_scale {
                    bloom_strength
                } else {
                    bloom_strength * (self.bsp_env.tonemap_bloom_scale * 1.4).clamp(0.15, 2.0)
                };
                let comp_tmin = if !is_vanilla && vcfg.exposure_min_override > 0.001 {
                    vcfg.exposure_min_override
                } else {
                    self.bsp_env.tonemap_min
                };
                let comp_tmax = if !is_vanilla && vcfg.exposure_max_override > 0.001 {
                    vcfg.exposure_max_override.max(comp_tmin + 0.01)
                } else {
                    self.bsp_env.tonemap_max
                };
                let pc_comp = PostPush {
                    uv_bounds,
                    params: [
                        eff_bloom,
                        self.bsp_env.tonemap_exposure,
                        self.bsp_env.color_lut_weight,
                        0.0,
                    ],
                    overlay: [pov_invuln_overlay as f32, time_secs, comp_tmin, comp_tmax],
                };
                self.device.cmd_push_constants(
                    cmd,
                    self.post_pipe_layout,
                    vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                    0,
                    std::slice::from_raw_parts(
                        &pc_comp as *const PostPush as *const u8,
                        size_of::<PostPush>(),
                    ),
                );
                self.device.cmd_draw(cmd, 3, 1, 0, 0);

                // Additive screen-space entity outline glow halo (32x18 tile-culled around silhouettes, behind HUD!)
                if prep.has_glow && frame.glow_tile_vert_count > 0 {
                    #[repr(C)]
                    #[derive(Clone, Copy)]
                    struct GlowCompositePush {
                        uv_bounds: [f32; 4],
                        params: [f32; 4],
                    }
                    let g_pc = GlowCompositePush {
                        uv_bounds,
                        params: [
                            1.0 / (self.swapchain_extent.width.max(1) as f32),
                            1.0 / (self.swapchain_extent.height.max(1) as f32),
                            (vh as f32 / 1080.0).clamp(0.75, 1.35),
                            1.0,
                        ],
                    };
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.glow_composite_pipeline,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.glow_composite_pipe_layout,
                        0,
                        std::slice::from_ref(&self.glow_desc_set),
                        &[],
                    );
                    self.device.cmd_push_constants(
                        cmd,
                        self.glow_composite_pipe_layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        std::slice::from_raw_parts(
                            &g_pc as *const GlowCompositePush as *const u8,
                            size_of::<GlowCompositePush>(),
                        ),
                    );
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[frame.glow_tile_vb.buffer], &[0]);
                    self.device
                        .cmd_draw(cmd, frame.glow_tile_vert_count, 1, 0, 0);
                }

                if prep.hud_count > 0 {
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.hud_pipeline,
                    );
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[frame.hud_buf.buffer], &[0]);
                    self.device.cmd_draw(cmd, prep.hud_count as u32, 1, 0, 0);
                }
            }

            if !frame.vgui_calls.is_empty() {
                let full_vp = [vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: self.swapchain_extent.width as f32,
                    height: self.swapchain_extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }];
                self.device.cmd_set_viewport(cmd, 0, &full_vp);
                self.device
                    .cmd_bind_vertex_buffers(cmd, 0, &[frame.vgui_vb.buffer], &[0]);
                self.device
                    .cmd_bind_index_buffer(cmd, frame.vgui_ib.buffer, 0, vk::IndexType::UINT32);

                #[repr(C)]
                #[derive(Clone, Copy)]
                struct VguiPush {
                    screen_size: [f32; 2],
                    mode_flags: u32,
                    _pad: u32,
                }

                let mut bound_blend: Option<VguiBlendMode> = None;
                let mut bound_tex: Option<u32> = None;
                let mut bound_valid = false;
                let mut bound_flags: u32 = u32::MAX;
                let mut last_scissor: [i32; 4] = [i32::MIN; 4];
                let fb_w = self.swapchain_extent.width as i32;
                let fb_h = self.swapchain_extent.height as i32;

                for call in &frame.vgui_calls {
                    if bound_blend != Some(call.blend) {
                        bound_blend = Some(call.blend);
                        let pipe = match call.blend {
                            VguiBlendMode::Alpha => self.vgui_alpha_pipeline,
                            VguiBlendMode::Additive => self.vgui_additive_pipeline,
                            VguiBlendMode::Multiply => self.vgui_multiply_pipeline,
                        };
                        self.device
                            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                    }
                    let flags = (call.is_premul_tex as u32)
                        | (((call.blend == VguiBlendMode::Multiply) as u32) << 1)
                        | (((call.tex_id == VGUI_TEX_CLASS_PORTRAIT) as u32) << 2);
                    if flags != bound_flags {
                        bound_flags = flags;
                        let pc = VguiPush {
                            screen_size: frame.vgui_screen,
                            mode_flags: flags,
                            _pad: 0,
                        };
                        let bytes = std::slice::from_raw_parts(
                            &pc as *const VguiPush as *const u8,
                            size_of::<VguiPush>(),
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.vgui_pipe_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytes,
                        );
                    }
                    if bound_tex != Some(call.tex_id) {
                        bound_tex = Some(call.tex_id);
                        if call.tex_id == VGUI_TEX_CLASS_PORTRAIT {
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                self.vgui_pipe_layout,
                                0,
                                std::slice::from_ref(&self.portrait_desc_set),
                                &[],
                            );
                            bound_valid = true;
                        } else if let Some(tex) = self.vgui_textures.get(&call.tex_id) {
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                self.vgui_pipe_layout,
                                0,
                                std::slice::from_ref(&tex.desc_set),
                                &[],
                            );
                            bound_valid = true;
                        } else {
                            bound_valid = false;
                        }
                    }
                    if !bound_valid {
                        continue;
                    }
                    let x0 = call.clip[0].clamp(0, fb_w);
                    let y0 = call.clip[1].clamp(0, fb_h);
                    let x1 = call.clip[2].clamp(x0, fb_w);
                    let y1 = call.clip[3].clamp(y0, fb_h);
                    if x1 <= x0 || y1 <= y0 {
                        continue;
                    }
                    let cur_sc = [x0, y0, x1, y1];
                    if cur_sc != last_scissor {
                        last_scissor = cur_sc;
                        let sc = [vk::Rect2D {
                            offset: vk::Offset2D { x: x0, y: y0 },
                            extent: vk::Extent2D {
                                width: (x1 - x0) as u32,
                                height: (y1 - y0) as u32,
                            },
                        }];
                        self.device.cmd_set_scissor(cmd, 0, &sc);
                    }
                    self.device
                        .cmd_draw_indexed(cmd, call.index_count, 1, call.first_index, 0, 0);
                }
            }

            if !frame.egui_calls.is_empty() {
                let full_vp = [vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: self.swapchain_extent.width as f32,
                    height: self.swapchain_extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }];
                self.device.cmd_set_viewport(cmd, 0, &full_vp);
                self.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.egui_pipeline);
                let screen_bytes = std::slice::from_raw_parts(
                    prep.egui_screen.as_ptr() as *const u8,
                    size_of::<[f32; 2]>(),
                );
                self.device.cmd_push_constants(
                    cmd,
                    self.egui_pipe_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    screen_bytes,
                );
                self.device
                    .cmd_bind_vertex_buffers(cmd, 0, &[frame.egui_vb.buffer], &[0]);
                self.device
                    .cmd_bind_index_buffer(cmd, frame.egui_ib.buffer, 0, vk::IndexType::UINT32);
                let mut bound_tex: Option<egui::TextureId> = None;
                let mut bound_valid = false;
                let mut last_egui_sc: Option<vk::Rect2D> = None;
                for call in &frame.egui_calls {
                    if bound_tex != Some(call.texture_id) {
                        bound_tex = Some(call.texture_id);
                        if let Some(tex) = self.egui_textures.get(&call.texture_id) {
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                self.egui_pipe_layout,
                                0,
                                std::slice::from_ref(&tex.desc_set),
                                &[],
                            );
                            bound_valid = true;
                        } else {
                            bound_valid = false;
                        }
                    }
                    if !bound_valid {
                        continue;
                    }
                    if last_egui_sc != Some(call.clip_rect) {
                        last_egui_sc = Some(call.clip_rect);
                        self.device.cmd_set_scissor(cmd, 0, &[call.clip_rect]);
                    }
                    self.device.cmd_draw_indexed(
                        cmd,
                        call.index_count,
                        1,
                        call.first_index,
                        call.vertex_offset,
                        0,
                    );
                }
            }

            self.device.cmd_end_rendering(cmd);
            if let Some(p) = gp {
                p.write_ts(&self.device, cmd, fi, 15);
            }

            if let Some(dst_buf) = readback_dst {
                let to_src = [image_barrier(
                    color_img,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_READ,
                )];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_src),
                );
                let reg = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: self.swapchain_extent.width,
                        height: self.swapchain_extent.height,
                        depth: 1,
                    })];
                self.device.cmd_copy_image_to_buffer(
                    cmd,
                    color_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_buf,
                    &reg,
                );
                let to_present = [image_barrier(
                    color_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                )];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_present),
                );
            } else {
                let barrier_to_present = [image_barrier(
                    color_img,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                )];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&barrier_to_present),
                );
            }
        }
    }

    /// Resolve/copy current Pass 1 linear HDR color into `refract_bg_image` for authentic
    /// Valve `cloak_blended_pass_ps2x.fxc` screen-space Spy cloak refraction!
    unsafe fn record_refract_bg_snapshot(
        &self,
        cmd: vk::CommandBuffer,
        vx: i32,
        vy: i32,
        vw: u32,
        vh: u32,
    ) {
        unsafe {
            let src_img = self
                .hdr_msaa_image
                .as_ref()
                .map(|m| m.image)
                .unwrap_or(self.hdr_resolve_image.image);
            let pre = [
                image_barrier(
                    src_img,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                ),
                image_barrier(
                    self.refract_bg_image.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                ),
            ];
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&pre),
            );
            let subres = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            let off = vk::Offset3D { x: vx, y: vy, z: 0 };
            let ext = vk::Extent3D {
                width: vw.max(1),
                height: vh.max(1),
                depth: 1,
            };
            if self.hdr_msaa_image.is_some() {
                let region = [vk::ImageResolve {
                    src_subresource: subres,
                    src_offset: off,
                    dst_subresource: subres,
                    dst_offset: off,
                    extent: ext,
                }];
                self.device.cmd_resolve_image(
                    cmd,
                    src_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.refract_bg_image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
            } else {
                let region = [vk::ImageCopy {
                    src_subresource: subres,
                    src_offset: off,
                    dst_subresource: subres,
                    dst_offset: off,
                    extent: ext,
                }];
                self.device.cmd_copy_image(
                    cmd,
                    src_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.refract_bg_image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
            }
            let post = [
                image_barrier(
                    src_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                ),
                image_barrier(
                    self.refract_bg_image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ),
            ];
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&post),
            );
        }
    }

    /// Render 4x MSAA depth-tested entity glow silhouettes (occluded-only `LESS`, unoccluded-only
    /// `GREATER_OR_EQUAL`, always-visible) + first-person viewmodel occluder mask (`alpha = 0.4`).
    #[allow(clippy::too_many_arguments)]
    unsafe fn record_glow_mask_pass(
        &self,
        cmd: vk::CommandBuffer,
        fi: usize,
        main_dyn_off: u32,
        vm_dyn_off: u32,
        vx: i32,
        vy: i32,
        vw: u32,
        vh: u32,
        glow_uv_bounds: Option<[f32; 4]>,
        glow_draws: &[GlowDraw],
        viewmodel_draws: &[ModelDraw],
    ) {
        unsafe {
            let mut pre = [vk::ImageMemoryBarrier2::default(); 3];
            let mut n_pre = 0usize;
            pre[n_pre] = image_barrier(
                self.glow_mask_image.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            n_pre += 1;
            if let Some(ref ms) = self.glow_mask_msaa_image {
                pre[n_pre] = image_barrier(
                    ms.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                );
                n_pre += 1;
            }
            pre[n_pre] = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ)
                .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .image(self.depth_image.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            n_pre += 1;
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&pre[..n_pre]),
            );

            let clear_zero = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                },
            };
            let g_att = [if let Some(ref ms) = self.glow_mask_msaa_image {
                vk::RenderingAttachmentInfo::default()
                    .image_view(ms.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                    .resolve_image_view(self.glow_mask_image.view)
                    .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .clear_value(clear_zero)
            } else {
                vk::RenderingAttachmentInfo::default()
                    .image_view(self.glow_mask_image.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(clear_zero)
            }];
            let g_depth_att = vk::RenderingAttachmentInfo::default()
                .image_view(self.depth_image.view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::DONT_CARE);
            let g_sc = if let Some([gu0, gv0, gu1, gv1]) = glow_uv_bounds {
                let vx1 = vx + vw as i32;
                let vy1 = vy + vh as i32;
                let gx0 = (vx + (gu0 * vw as f32).floor() as i32 - 8).clamp(vx, vx1);
                let gy0 = (vy + (gv0 * vh as f32).floor() as i32 - 8).clamp(vy, vy1);
                let gx1 = (vx + (gu1 * vw as f32).ceil() as i32 + 8).clamp(gx0, vx1);
                let gy1 = (vy + (gv1 * vh as f32).ceil() as i32 + 8).clamp(gy0, vy1);
                [vk::Rect2D {
                    offset: vk::Offset2D { x: gx0, y: gy0 },
                    extent: vk::Extent2D {
                        width: (gx1 - gx0).max(1) as u32,
                        height: (gy1 - gy0).max(1) as u32,
                    },
                }]
            } else {
                [vk::Rect2D {
                    offset: vk::Offset2D { x: vx, y: vy },
                    extent: vk::Extent2D {
                        width: vw,
                        height: vh,
                    },
                }]
            };
            let g_vp = [vk::Viewport {
                x: vx as f32,
                y: vy as f32,
                width: vw as f32,
                height: vh as f32,
                min_depth: 0.0,
                max_depth: PLAYABLE_MAX_DEPTH,
            }];
            // When `g_sc` covers > 20% of the viewport, use full-image `render_area` while keeping
            // tight `cmd_set_scissor(g_sc)` so RADV hits zero-bandwidth hardware CMASK/FMASK fast-clear
            // and fast-resolve instead of slow 4x MSAA shader-clearing & resolving 18 MB of DDR4!
            let full_area = (vw as u64) * (vh as u64);
            let sc_area = (g_sc[0].extent.width as u64) * (g_sc[0].extent.height as u64);
            let g_render_area = if sc_area * 5 >= full_area {
                vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: self.swapchain_extent,
                }
            } else {
                g_sc[0]
            };
            let g_ri = vk::RenderingInfo::default()
                .render_area(g_render_area)
                .layer_count(1)
                .color_attachments(&g_att)
                .depth_attachment(&g_depth_att);
            self.device.cmd_begin_rendering(cmd, &g_ri);
            self.device.cmd_set_viewport(cmd, 0, &g_vp);
            self.device.cmd_set_scissor(cmd, 0, &g_sc);

            let sets = [
                self.desc_set,
                self.char_desc_sets[fi],
                self.shadow_desc_sets[fi],
            ];
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.model_pipe_layout,
                0,
                &sets,
                &[main_dyn_off],
            );
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.char_vb.buffer], &[0]);
            self.device
                .cmd_bind_index_buffer(cmd, self.char_ib.buffer, 0, vk::IndexType::UINT32);

            for (mode, pipe) in [
                (0u8, self.glow_mask_occ_pipeline),
                (1u8, self.glow_mask_vis_pipeline),
                (2u8, self.glow_mask_always_pipeline),
            ] {
                if !self
                    .visible_glow_idx
                    .iter()
                    .any(|&gi| glow_draws[gi].mode == mode)
                {
                    continue;
                }
                self.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                for &gi in &self.visible_glow_idx {
                    let gd = &glow_draws[gi];
                    if gd.mode != mode {
                        continue;
                    }
                    let mp = ModelPush {
                        model: gd.model_mat,
                        tint_uber: [gd.color[0], gd.color[1], gd.color[2], 1.0],
                        amb_top_sun: [0.0; 4],
                        amb_bot_burn: [0.0; 4],
                        bone_offset: gd.bone_offset,
                        cubemap_id: 0,
                        burn_packed: 0,
                        override_invuln: 0xFFu32 << 24,
                    };
                    let mp_bytes = std::slice::from_raw_parts(
                        &mp as *const ModelPush as *const u8,
                        size_of::<ModelPush>(),
                    );
                    self.device.cmd_push_constants(
                        cmd,
                        self.model_pipe_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        mp_bytes,
                    );
                    self.device.cmd_draw_indexed(
                        cmd,
                        gd.slice.index_count,
                        1,
                        gd.slice.first_index,
                        0,
                        0,
                    );
                }
            }

            // Exact Valve `CGlowObjectManager::ApplyEntityGlowEffects` 2nd pass
            // (`glow_outline_effect.cpp:215-240`): overwrite ALL unoccluded pixels of
            // occluded-only (`mode == 0`) entities with full cutout (`rgb = 0, a = 1.0`) so
            // visible teammates/buildings/carts NEVER leak MSAA-edge ghost halos!
            if self
                .visible_glow_idx
                .iter()
                .any(|&gi| glow_draws[gi].mode == 0)
            {
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.glow_mask_vis_pipeline,
                );
                for &gi in &self.visible_glow_idx {
                    let gd = &glow_draws[gi];
                    if gd.mode != 0 {
                        continue;
                    }
                    let mp = ModelPush {
                        model: gd.model_mat,
                        tint_uber: [0.0, 0.0, 0.0, 1.0],
                        amb_top_sun: [0.0; 4],
                        amb_bot_burn: [0.0; 4],
                        bone_offset: gd.bone_offset,
                        cubemap_id: 0,
                        burn_packed: 0,
                        override_invuln: 0xFFu32 << 24,
                    };
                    let mp_bytes = std::slice::from_raw_parts(
                        &mp as *const ModelPush as *const u8,
                        size_of::<ModelPush>(),
                    );
                    self.device.cmd_push_constants(
                        cmd,
                        self.model_pipe_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        mp_bytes,
                    );
                    self.device.cmd_draw_indexed(
                        cmd,
                        gd.slice.index_count,
                        1,
                        gd.slice.first_index,
                        0,
                        0,
                    );
                }
            }

            // Cut out the first-person viewmodel so entity wallhack glows never bleed over hands/weapon!
            if !viewmodel_draws.is_empty() {
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.glow_mask_always_pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.model_pipe_layout,
                    0,
                    &sets,
                    &[vm_dyn_off],
                );
                for vm in viewmodel_draws {
                    if vm.slice.index_count == 0 {
                        continue;
                    }
                    let mp = ModelPush {
                        model: vm.model_mat,
                        tint_uber: [0.0, 0.0, 0.0, 0.4],
                        amb_top_sun: [0.0; 4],
                        amb_bot_burn: [0.0; 4],
                        bone_offset: vm.bone_offset,
                        cubemap_id: 0,
                        burn_packed: 0,
                        override_invuln: 0xFFu32 << 24,
                    };
                    let mp_bytes = std::slice::from_raw_parts(
                        &mp as *const ModelPush as *const u8,
                        size_of::<ModelPush>(),
                    );
                    self.device.cmd_push_constants(
                        cmd,
                        self.model_pipe_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        mp_bytes,
                    );
                    self.device.cmd_draw_indexed(
                        cmd,
                        vm.slice.index_count,
                        1,
                        vm.slice.first_index,
                        0,
                        0,
                    );
                }
            }

            self.device.cmd_end_rendering(cmd);
        }
    }

    /// Render a single frame (2D+3D skybox + active PVS stage + GPU-skinned TF2 models +
    /// overlays/water + combat FX + first-person POV viewmodel + egui).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_frame(
        &mut self,
        view_proj: Mat4,
        cam_pos: [f32; 3],
        time_secs: f32,
        sky_basis: SkyCamBasis,
        sky3d_view: Option<Sky3dView>,
        vm_view_proj: Option<Mat4>,
        portrait: Option<PortraitPass<'_>>,
        glow_draws: &[GlowDraw],
        submodel_draws: &[SubmodelDraw],
        model_draws: &[ModelDraw],
        viewmodel_draws: &[ModelDraw],
        shadow_casters: &[PlayerShadowCaster],
        bone_mats: &[[[f32; 4]; 3]],
        fx_verts: &[FxVertex],
        vm_fx_verts: &[FxVertex],
        dlights: &[DynamicLight],
        bloom_enabled: bool,
        visuals: &VisualFrameState<'_>,
        pov_invuln_overlay: u8,
        instances: &[EntityInstance],
        hud_verts: &[HudVertex],
        vgui_data: Option<&VguiFrameBatch>,
        egui_data: Option<&EguiDrawData<'_>>,
        viewport_rect: Option<[f32; 4]>,
        render_scene: bool,
    ) -> Result<(), String> {
        unsafe {
            // Only stall on in-flight `StagingRing` DMA when we are actually rendering the 3D scene
            // AND live scene descriptors reference those transfers! Keeps loading overlays and
            // background shadow-staged Studio demo switches 100% stall-free.
            if render_scene {
                if let Some(ref mut ring) = self.staging_ring {
                    if ring.needs_render_sync && ring.any_in_flight() {
                        ring.wait_all(&self.device)?;
                    }
                    ring.needs_render_sync = false;
                }
            }
            self.has_rendered_frame = true;

            let fi = self.frame_idx;
            let in_flight = self.frames[fi].in_flight;
            let image_available = self.frames[fi].image_available;

            let t_cpu0 = self.gpu_prof.as_ref().map(|_| std::time::Instant::now());
            self.device
                .wait_for_fences(std::slice::from_ref(&in_flight), true, u64::MAX)
                .map_err(|e| format!("wait fence: {e}"))?;
            let t_after_wait = t_cpu0.map(|_| std::time::Instant::now());
            self.frame_serial = self.frame_serial.wrapping_add(1);
            self.reclaim_retired_slots();
            // Zero-`device_wait_idle` per-frame color LUT refresh after an O(1) standby map cut!
            if self.post_lut_views[fi] != self.color_lut_img.view {
                let img_lut = [vk::DescriptorImageInfo::default()
                    .sampler(self.lm_sampler)
                    .image_view(self.color_lut_img.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                self.device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.post_sets.composite[fi])
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&img_lut),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.post_sets.composite_kawase[fi])
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&img_lut),
                    ],
                    &[],
                );
                self.post_lut_views[fi] = self.color_lut_img.view;
            }
            if let Some(ref mut gp) = self.gpu_prof {
                gp.harvest(&self.device, fi);
            }

            // Stage UBOs, bones, FX, HUD, egui, PVS cache, glow tiles, and model pass buckets BEFORE acquire
            if !visuals.is_vanilla() && visuals.config.rt_any_enabled() {
                self.ensure_rt_initialized();
            }
            let prep = self.prepare_frame_uploads(
                fi,
                view_proj,
                cam_pos,
                sky_basis.fwd,
                time_secs,
                sky3d_view,
                vm_view_proj,
                portrait,
                glow_draws,
                submodel_draws,
                model_draws,
                shadow_casters,
                bone_mats,
                fx_verts,
                vm_fx_verts,
                dlights,
                instances,
                hud_verts,
                vgui_data,
                egui_data,
                visuals,
            );
            let t_after_prep = t_cpu0.map(|_| std::time::Instant::now());

            let acquire = self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                image_available,
                vk::Fence::null(),
            );
            let img_idx = match acquire {
                Ok((idx, _)) => idx,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    let (w, h) = self.extent();
                    self.recreate_swapchain(w, h)?;
                    return Ok(());
                }
                Err(e) => return Err(format!("acquire_next_image: {e}")),
            };
            let t_after_acq = t_cpu0.map(|_| std::time::Instant::now());

            self.device
                .reset_fences(std::slice::from_ref(&in_flight))
                .map_err(|e| format!("reset fence: {e}"))?;

            let cmd = self.frames[fi].cmd;
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset cmd: {e}"))?;
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin cmd: {e}"))?;

            let color_img = self.swapchain_images[img_idx as usize];
            let color_view = self.swapchain_views[img_idx as usize];
            let exp_dt = if self.last_exposure_time < 0.0 {
                0.0
            } else {
                (time_secs - self.last_exposure_time).abs()
            };
            let exp_reset =
                self.exposure_reset_pending || self.last_exposure_time < 0.0 || exp_dt > 0.5;
            self.last_exposure_time = time_secs;
            self.exposure_reset_pending = false;
            self.record_render_commands(
                cmd,
                color_img,
                color_view,
                view_proj,
                cam_pos,
                sky_basis,
                sky3d_view,
                vm_view_proj,
                portrait,
                glow_draws,
                submodel_draws,
                model_draws,
                viewmodel_draws,
                &prep,
                time_secs,
                exp_dt,
                exp_reset,
                bloom_enabled,
                visuals,
                pov_invuln_overlay,
                viewport_rect,
                render_scene,
                None,
            );
            if let Some(ref mut gp) = self.gpu_prof {
                gp.frame_recorded[fi] = true;
            }

            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end cmd: {e}"))?;
            let t_after_rec = t_cpu0.map(|_| std::time::Instant::now());

            let wait_sems = [image_available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sig_sems = [self.render_finished_sems[img_idx as usize]];
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sig_sems)];
            self.device
                .queue_submit(self.queue, &submit, in_flight)
                .map_err(|e| format!("queue_submit: {e}"))?;
            let t_after_sub = t_cpu0.map(|_| std::time::Instant::now());

            let swapchains = [self.swapchain];
            let indices = [img_idx];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&sig_sems)
                .swapchains(&swapchains)
                .image_indices(&indices);

            match self.swapchain_loader.queue_present(self.queue, &present) {
                Ok(false) => {}
                Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    let (w, h) = self.extent();
                    self.recreate_swapchain(w, h)?;
                }
                Err(e) => return Err(format!("queue_present: {e}")),
            }
            if let (Some(ref mut gp), Some(t0), Some(tw), Some(tp), Some(ta), Some(tr), Some(ts)) = (
                self.gpu_prof.as_mut(),
                t_cpu0,
                t_after_wait,
                t_after_prep,
                t_after_acq,
                t_after_rec,
                t_after_sub,
            ) {
                let tend = std::time::Instant::now();
                gp.cpu_wait_ns += tw.duration_since(t0).as_nanos() as u64;
                gp.cpu_prep_ns += tp.duration_since(tw).as_nanos() as u64;
                gp.cpu_acq_ns += ta.duration_since(tp).as_nanos() as u64;
                gp.cpu_rec_ns += tr.duration_since(ta).as_nanos() as u64;
                gp.cpu_sub_ns += ts.duration_since(tr).as_nanos() as u64;
                gp.cpu_pres_ns += tend.duration_since(ts).as_nanos() as u64;
                gp.cpu_samples += 1;
            }

            self.frame_idx = (self.frame_idx + 1) % FRAMES_IN_FLIGHT;
            Ok(())
        }
    }
}

impl Drop for VkRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(ref gp) = self.gpu_prof {
                gp.report_and_destroy(&self.device);
            }
            for f in &self.frames {
                self.device.destroy_semaphore(f.image_available, None);
                self.device.destroy_fence(f.in_flight, None);
                destroy_buffer(&self.device, &f.inst_buf);
                destroy_buffer(&self.device, &f.hud_buf);
                destroy_buffer(&self.device, &f.bone_buf);
                destroy_buffer(&self.device, &f.fx_buf);
                destroy_image(&self.device, &f.shadow_atlas);
                destroy_buffer(&self.device, &f.shadow_buf);
                destroy_buffer(&self.device, &f.egui_vb);
                destroy_buffer(&self.device, &f.egui_ib);
                destroy_buffer(&self.device, &f.vgui_vb);
                destroy_buffer(&self.device, &f.vgui_ib);
                destroy_buffer(&self.device, &f.atlas_stage_buf);
                destroy_buffer(&self.device, &f.glow_tile_vb);
            }
            for &sem in &self.render_finished_sems {
                self.device.destroy_semaphore(sem, None);
            }
            for tex in self.egui_textures.values() {
                destroy_image(&self.device, &tex.img);
            }
            for tex in self.vgui_textures.values() {
                destroy_image(&self.device, &tex.img);
            }
            self.device.destroy_pipeline(self.vgui_alpha_pipeline, None);
            self.device.destroy_pipeline(self.vgui_additive_pipeline, None);
            self.device.destroy_pipeline(self.vgui_multiply_pipeline, None);
            self.device.destroy_pipeline_layout(self.vgui_pipe_layout, None);
            self.device.destroy_sampler(self.vgui_nearest_sampler, None);
            self.device.destroy_descriptor_pool(self.vgui_desc_pool, None);
            if let Some(ref ms) = self.portrait_msaa_image {
                destroy_image(&self.device, ms);
            }
            destroy_image(&self.device, &self.portrait_resolve_image);
            destroy_image(&self.device, &self.portrait_depth_image);
            self.device.destroy_pipeline(self.portrait_model_pipeline, None);
            self.device
                .destroy_pipeline(self.portrait_model_fast_pipeline, None);
            self.device
                .destroy_pipeline(self.portrait_model_nocull_pipeline, None);
            self.device
                .destroy_pipeline(self.portrait_model_translucent_pipeline, None);
            self.device
                .destroy_pipeline(self.portrait_model_additive_pipeline, None);
            self.device
                .destroy_pipeline(self.portrait_model_mod2x_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.portrait_model_pipe_layout, None);
            self.device.destroy_pipeline(self.glow_mask_occ_pipeline, None);
            self.device.destroy_pipeline(self.glow_mask_vis_pipeline, None);
            self.device
                .destroy_pipeline(self.glow_mask_always_pipeline, None);
            self.device
                .destroy_pipeline(self.glow_composite_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.glow_composite_pipe_layout, None);
            self.device.destroy_pipeline(self.egui_pipeline, None);
            self.device.destroy_pipeline_layout(self.egui_pipe_layout, None);
            self.device.destroy_descriptor_pool(self.egui_desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.egui_desc_layout, None);
            self.device.destroy_pipeline(self.world_pipeline, None);
            self.device
                .destroy_pipeline(self.world_brush_fast_pipeline, None);
            self.device.destroy_pipeline(self.world_nocull_pipeline, None);
            self.device.destroy_pipeline(self.world_translucent_pipeline, None);
            self.device.destroy_pipeline(self.world_sub_opaque_pipeline, None);
            self.device.destroy_pipeline(self.world_sub_nocull_pipeline, None);
            self.device.destroy_pipeline(self.world_sub_translucent_pipeline, None);
            self.device.destroy_pipeline(self.world_custom_pipeline, None);
            self.device
                .destroy_pipeline(self.world_custom_brush_fast_pipeline, None);
            self.device.destroy_pipeline(self.world_custom_nocull_pipeline, None);
            self.device.destroy_pipeline(self.world_custom_translucent_pipeline, None);
            self.device.destroy_pipeline(self.world_custom_sub_opaque_pipeline, None);
            self.device.destroy_pipeline(self.world_custom_sub_nocull_pipeline, None);
            self.device.destroy_pipeline(self.world_custom_sub_translucent_pipeline, None);
            self.device.destroy_pipeline_layout(self.world_pipe_layout, None);
            self.device.destroy_pipeline(self.sky_bg_pipeline, None);
            self.device.destroy_pipeline(self.sky_bg_custom_pipeline, None);
            self.device.destroy_pipeline_layout(self.sky_bg_pipe_layout, None);
            self.device.destroy_pipeline(self.model_pipeline, None);
            self.device.destroy_pipeline(self.model_fast_pipeline, None);
            self.device
                .destroy_pipeline(self.model_vm_fast_pipeline, None);
            self.device.destroy_pipeline(self.model_nocull_pipeline, None);
            self.device.destroy_pipeline(self.model_cloak_pipeline, None);
            self.device
                .destroy_pipeline(self.model_translucent_pipeline, None);
            self.device
                .destroy_pipeline(self.model_additive_pipeline, None);
            self.device
                .destroy_pipeline(self.model_mod2x_pipeline, None);
            self.device.destroy_pipeline(self.model_custom_pipeline, None);
            self.device
                .destroy_pipeline(self.model_custom_fast_pipeline, None);
            self.device
                .destroy_pipeline(self.model_custom_vm_fast_pipeline, None);
            self.device.destroy_pipeline(self.model_custom_nocull_pipeline, None);
            self.device.destroy_pipeline(self.model_custom_cloak_pipeline, None);
            self.device
                .destroy_pipeline(self.model_custom_translucent_pipeline, None);
            self.device
                .destroy_pipeline(self.model_custom_additive_pipeline, None);
            self.device
                .destroy_pipeline(self.model_custom_mod2x_pipeline, None);
            self.device.destroy_pipeline_layout(self.model_pipe_layout, None);
            self.device.destroy_pipeline(self.shadow_pipeline, None);
            self.device.destroy_pipeline_layout(self.shadow_pipe_layout, None);
            self.device.destroy_descriptor_pool(self.shadow_desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.shadow_desc_layout, None);
            self.device.destroy_sampler(self.shadow_sampler, None);
            self.device.destroy_pipeline(self.fx_pipeline, None);
            self.device.destroy_pipeline(self.fx_custom_pipeline, None);
            self.device.destroy_pipeline_layout(self.fx_pipe_layout, None);
            self.device.destroy_pipeline(self.entity_pipeline, None);
            self.device.destroy_pipeline_layout(self.entity_pipe_layout, None);
            self.device.destroy_pipeline(self.hud_pipeline, None);
            self.device.destroy_pipeline_layout(self.hud_pipe_layout, None);
            self.device
                .destroy_pipeline(self.bloom_extract_pipeline, None);
            self.device
                .destroy_pipeline(self.bloom_extract_custom_pipeline, None);
            self.device
                .destroy_pipeline(self.bloom_blur_h_pipeline, None);
            self.device
                .destroy_pipeline(self.bloom_blur_v_pipeline, None);
            self.device
                .destroy_pipeline(self.kawase_extract_pipeline, None);
            self.device
                .destroy_pipeline(self.kawase_down_pipeline, None);
            self.device
                .destroy_pipeline(self.kawase_up_pipeline, None);
            self.device.destroy_pipeline(self.gtao_pipeline, None);
            self.device.destroy_pipeline(self.gtao_blur_h_pipeline, None);
            self.device.destroy_pipeline(self.gtao_blur_v_pipeline, None);
            self.device.destroy_pipeline(self.composite_pipeline, None);
            self.device.destroy_pipeline(self.composite_custom_pipeline, None);
            self.device.destroy_pipeline(self.composite_fast_pipeline, None);
            self.device
                .destroy_pipeline(self.composite_fast_agx_pipeline, None);
            if let Some(p) = self.user_post_pipeline.take() {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_pipeline(self.exposure_pipeline, None);
            self.device.destroy_pipeline(self.exposure_custom_pipeline, None);
            destroy_buffer(&self.device, &self.exposure_buf);
            destroy_buffer(&self.device, &self.post_style_ubo);
            self.device.destroy_pipeline_layout(self.post_pipe_layout, None);
            self.device.destroy_descriptor_pool(self.post_desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.post_desc_layout, None);
            if let Some(ref ms) = self.hdr_msaa_image {
                destroy_image(&self.device, ms);
            }
            destroy_image(&self.device, &self.hdr_resolve_image);
            destroy_image(&self.device, &self.refract_bg_image);
            destroy_image(&self.device, &self.bloom_a_image);
            destroy_image(&self.device, &self.bloom_b_image);
            destroy_image(&self.device, &self.ao_a_image);
            destroy_image(&self.device, &self.ao_b_image);
            destroy_image(&self.device, &self.rt_gi_a_image);
            destroy_image(&self.device, &self.rt_gi_b_image);
            if let Some(ref pipes) = self.rt_pipes {
                pipes.destroy(&self.device);
            }
            if let Some(ref mut rt) = self.rt_ctx {
                rt.destroy(&self.device);
            }
            for img in &self.kawase_down {
                destroy_image(&self.device, img);
            }
            for img in &self.kawase_up {
                destroy_image(&self.device, img);
            }
            destroy_image(&self.device, &self.custom_lut_img);
            if let Some(ref ms) = self.glow_mask_msaa_image {
                destroy_image(&self.device, ms);
            }
            destroy_image(&self.device, &self.glow_mask_image);
            self.device.destroy_descriptor_pool(self.char_desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.char_desc_layout, None);
            for t in &self.char_textures {
                destroy_image(&self.device, t);
            }
            for &mem in &self.char_image_slabs {
                self.device.free_memory(mem, None);
            }
            for t in &self.staged_char_base_textures {
                destroy_image(&self.device, t);
            }
            for &mem in &self.staged_char_base_slabs {
                self.device.free_memory(mem, None);
            }
            for t in &self.staged_char_textures {
                destroy_image(&self.device, t);
            }
            for &mem in &self.staged_char_tex_slabs {
                self.device.free_memory(mem, None);
            }
            for cm in &self.char_cubemaps {
                destroy_image(&self.device, cm);
            }
            for &mem in &self.char_cubemap_slabs {
                self.device.free_memory(mem, None);
            }
            destroy_image(&self.device, &self.invuln_overlay_normal_img);
            destroy_image(&self.device, &self.invuln_overlay_tint_img);
            for &mem in &self.invuln_overlay_slabs {
                self.device.free_memory(mem, None);
            }
            // Clean up all standby, pending, and deferred-retired multi-slot GPU resources
            self.cancel_standby_world();
            self.cancel_standby_demo();
            for slot in self.cached_world_slots.drain(..) {
                destroy_world_slot(&self.device, slot);
            }
            for (_, slot) in self.retired_world_slots.drain(..) {
                destroy_world_slot(&self.device, slot);
            }
            for slot in self.cached_demo_slots.drain(..) {
                destroy_demo_slot(&self.device, slot);
            }
            for (_, slot) in self.retired_demo_slots.drain(..) {
                destroy_demo_slot(&self.device, slot);
            }
            destroy_buffer(&self.device, &self.char_vb);
            destroy_buffer(&self.device, &self.char_ib);
            destroy_buffer(&self.device, &self.char_mat_buf);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.desc_layout, None);
            self.device.destroy_sampler(self.world_sampler, None);
            self.device.destroy_sampler(self.lm_sampler, None);
            self.device.destroy_sampler(self.depth_nearest_sampler, None);
            destroy_image(&self.device, &self.lightmap_img);
            destroy_image(&self.device, &self.color_lut_img);
            if let Some(mut ring) = self.staging_ring.take() {
                ring.destroy(&self.device, self.cmd_pool);
            }
            for t in &self.fx_textures {
                destroy_image(&self.device, t);
            }
            for &mem in &self.fx_tex_slabs {
                self.device.free_memory(mem, None);
            }
            for t in &self.world_textures {
                destroy_image(&self.device, t);
            }
            for cm in &self.world_cubemaps {
                destroy_image(&self.device, cm);
            }
            for &mem in &self.world_tex_slabs {
                self.device.free_memory(mem, None);
            }
            for t in &self.staged_world_textures {
                destroy_image(&self.device, t);
            }
            for &mem in &self.staged_world_tex_slabs {
                self.device.free_memory(mem, None);
            }
            for &mem in &self.world_misc_slabs {
                self.device.free_memory(mem, None);
            }
            destroy_buffer(&self.device, &self.world_vb);
            destroy_buffer(&self.device, &self.world_ib);
            destroy_buffer(&self.device, &self.scene_ubo);
            destroy_buffer(&self.device, &self.box_vb);
            destroy_buffer(&self.device, &self.box_ib);
            destroy_image(&self.device, &self.depth_image);
            destroy_image(&self.device, &self.depth_resolve_image);
            for &v in &self.swapchain_views {
                self.device.destroy_image_view(v, None);
            }
            self.swapchain_loader.destroy_swapchain(self.swapchain, None);
            save_and_destroy_pipeline_cache(
                &self.device,
                self.pipeline_cache,
                self.pipeline_cache_path.as_deref(),
                self.pipeline_cache_init_len,
            );
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

unsafe fn create_swapchain(
    surface_loader: &ash::khr::surface::Instance,
    swapchain_loader: &ash::khr::swapchain::Device,
    phys_device: vk::PhysicalDevice,
    device: &ash::Device,
    surface: vk::SurfaceKHR,
    width: u32,
    height: u32,
    vsync: bool,
    old_swapchain: vk::SwapchainKHR,
) -> Result<(vk::SwapchainKHR, vk::Format, vk::Extent2D, Vec<vk::Image>, Vec<vk::ImageView>), String> {
    unsafe {
        let caps = surface_loader
            .get_physical_device_surface_capabilities(phys_device, surface)
            .map_err(|e| format!("surface caps: {e}"))?;
        let formats = surface_loader
            .get_physical_device_surface_formats(phys_device, surface)
            .map_err(|e| format!("surface formats: {e}"))?;
        let modes = surface_loader
            .get_physical_device_surface_present_modes(phys_device, surface)
            .map_err(|e| format!("present modes: {e}"))?;

        let surf_fmt = formats
            .iter()
            .copied()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_SRGB
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .or_else(|| {
                formats
                    .iter()
                    .copied()
                    .find(|f| f.format == vk::Format::R8G8B8A8_SRGB)
            })
            .unwrap_or(formats[0]);

        let present_mode = if vsync {
            vk::PresentModeKHR::FIFO
        } else if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            vk::PresentModeKHR::IMMEDIATE
        } else if modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO
        };

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        let mut img_count = caps.min_image_count + 1;
        if caps.max_image_count > 0 {
            img_count = img_count.min(caps.max_image_count);
        }

        let mut img_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_SRC)
        {
            img_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }

        let sc_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(img_count)
            .image_format(surf_fmt.format)
            .image_color_space(surf_fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(img_usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        let swapchain = swapchain_loader
            .create_swapchain(&sc_info, None)
            .map_err(|e| format!("create_swapchain: {e}"))?;
        let images = swapchain_loader
            .get_swapchain_images(swapchain)
            .map_err(|e| format!("get_swapchain_images: {e}"))?;

        let mut views = Vec::with_capacity(images.len());
        for &img in &images {
            let view = device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(surf_fmt.format)
                        .subresource_range(color_subresource()),
                    None,
                )
                .map_err(|e| format!("swapchain image view: {e}"))?;
            views.push(view);
        }

        Ok((swapchain, surf_fmt.format, extent, images, views))
    }
}

unsafe fn create_depth_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    extent: vk::Extent2D,
    samples: vk::SampleCountFlags,
) -> Result<GpuImage, String> {
    unsafe {
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::D32_SFLOAT)
                    .extent(vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(samples)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                            | vk::ImageUsageFlags::TRANSFER_SRC,
                    )
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("depth image: {e}"))?;
        let req = device.get_image_memory_requirements(img);
        let mem_type = find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("depth alloc: {e}"))?;
        device.bind_image_memory(img, memory, 0).map_err(|e| e.to_string())?;
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::D32_SFLOAT)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
            .map_err(|e| format!("depth view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

unsafe fn create_shadow_atlas_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    format: vk::Format,
) -> Result<GpuImage, String> {
    unsafe {
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                            | vk::ImageUsageFlags::SAMPLED,
                    )
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("shadow atlas image: {e}"))?;
        let req = device.get_image_memory_requirements(img);
        let mem_type =
            find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("shadow atlas alloc: {e}"))?;
        device
            .bind_image_memory(img, memory, 0)
            .map_err(|e| e.to_string())?;
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
            .map_err(|e| format!("shadow atlas view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

unsafe fn create_color_target_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    extent: vk::Extent2D,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
) -> Result<GpuImage, String> {
    unsafe {
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: extent.width.max(1),
                        height: extent.height.max(1),
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(samples)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("color target image: {e}"))?;
        let req = device.get_image_memory_requirements(img);
        let mem_type =
            find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("color target alloc: {e}"))?;
        device.bind_image_memory(img, memory, 0).map_err(|e| e.to_string())?;
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_subresource()),
                None,
            )
            .map_err(|e| format!("color target view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

unsafe fn create_hdr_targets(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    extent: vk::Extent2D,
    hdr_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<(Option<GpuImage>, GpuImage, GpuImage, GpuImage, GpuImage, vk::Extent2D), String> {
    unsafe {
        let hdr_msaa = if samples != vk::SampleCountFlags::TYPE_1 {
            Some(create_color_target_image(
                device,
                mem_props,
                extent,
                hdr_format,
                samples,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            )?)
        } else {
            None
        };
        let hdr_resolve = create_color_target_image(
            device,
            mem_props,
            extent,
            hdr_format,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let refract_bg = create_color_target_image(
            device,
            mem_props,
            extent,
            hdr_format,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        )?;
        let bloom_extent = vk::Extent2D {
            width: (extent.width / 4).max(1),
            height: (extent.height / 4).max(1),
        };
        // Quarter-res bloom targets use `RGBA16F` (`HDR_FALLBACK_FORMAT`) so `.a` carries
        // the Gaussian-blurred HDR scene luminance field for Valve Source auto-exposure,
        // while full-res 4x MSAA `hdr_msaa` + `hdr_resolve` keep 32-bit `B10G11R11` bandwidth!
        let bloom_a = create_color_target_image(
            device,
            mem_props,
            bloom_extent,
            HDR_FALLBACK_FORMAT,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        let bloom_b = create_color_target_image(
            device,
            mem_props,
            bloom_extent,
            HDR_FALLBACK_FORMAT,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        Ok((hdr_msaa, hdr_resolve, refract_bg, bloom_a, bloom_b, bloom_extent))
    }
}

unsafe fn create_depth_resolve_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    extent: vk::Extent2D,
) -> Result<GpuImage, String> {
    unsafe {
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::D32_SFLOAT)
                    .extent(vk::Extent3D {
                        width: extent.width.max(1),
                        height: extent.height.max(1),
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | vk::ImageUsageFlags::SAMPLED,
                    )
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("depth resolve image: {e}"))?;
        let req = device.get_image_memory_requirements(img);
        let mem_type =
            find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("depth resolve alloc: {e}"))?;
        device.bind_image_memory(img, memory, 0).map_err(|e| e.to_string())?;
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::D32_SFLOAT)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
            .map_err(|e| format!("depth resolve view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

unsafe fn create_custom_post_targets(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    extent: vk::Extent2D,
    rt_supported: bool,
) -> Result<
    (
        GpuImage,
        GpuImage,
        GpuImage,
        GpuImage,
        vk::Extent2D,
        [GpuImage; KAWASE_MIPS],
        [GpuImage; KAWASE_MIPS - 1],
        [vk::Extent2D; KAWASE_MIPS],
    ),
    String,
> {
    unsafe {
        let ao_extent = vk::Extent2D {
            width: (extent.width / 2).max(1),
            height: (extent.height / 2).max(1),
        };
        let ao_a = create_color_target_image(
            device,
            mem_props,
            ao_extent,
            vk::Format::R16G16_SFLOAT,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        let ao_b = create_color_target_image(
            device,
            mem_props,
            ao_extent,
            vk::Format::R16G16_SFLOAT,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        let gi_extent = if rt_supported {
            ao_extent
        } else {
            vk::Extent2D {
                width: 1,
                height: 1,
            }
        };
        let rt_gi_a = create_color_target_image(
            device,
            mem_props,
            gi_extent,
            HDR_FALLBACK_FORMAT,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        let rt_gi_b = create_color_target_image(
            device,
            mem_props,
            gi_extent,
            HDR_FALLBACK_FORMAT,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;

        let mut k_exts = [vk::Extent2D { width: 1, height: 1 }; KAWASE_MIPS];
        let mut kw = (extent.width / 2).max(1);
        let mut kh = (extent.height / 2).max(1);
        for slot in &mut k_exts {
            *slot = vk::Extent2D {
                width: kw,
                height: kh,
            };
            kw = (kw / 2).max(1);
            kh = (kh / 2).max(1);
        }

        let mut down_vec = Vec::with_capacity(KAWASE_MIPS);
        for ext in k_exts {
            down_vec.push(create_color_target_image(
                device,
                mem_props,
                ext,
                HDR_FALLBACK_FORMAT,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            )?);
        }
        let mut up_vec = Vec::with_capacity(KAWASE_MIPS - 1);
        for ext in k_exts.iter().take(KAWASE_MIPS - 1) {
            up_vec.push(create_color_target_image(
                device,
                mem_props,
                *ext,
                HDR_FALLBACK_FORMAT,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            )?);
        }
        let kawase_down: [GpuImage; KAWASE_MIPS] = down_vec.try_into().ok().unwrap();
        let kawase_up: [GpuImage; KAWASE_MIPS - 1] = up_vec.try_into().ok().unwrap();
        Ok((ao_a, ao_b, rt_gi_a, rt_gi_b, ao_extent, kawase_down, kawase_up, k_exts))
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn transition_custom_targets_to_read(
    device: &ash::Device,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    depth_resolve: &GpuImage,
    ao_a: &GpuImage,
    ao_b: &GpuImage,
    rt_gi_a: &GpuImage,
    rt_gi_b: &GpuImage,
    kawase_down: &[GpuImage; KAWASE_MIPS],
    kawase_up: &[GpuImage; KAWASE_MIPS - 1],
) -> Result<(), String> {
    unsafe {
        one_shot(device, cmd_pool, queue, |cmd| {
            let mut bars = Vec::with_capacity(14);
            bars.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::COMPUTE_SHADER
                            | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    )
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(depth_resolve.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
            );
            for img in [ao_a, ao_b, rt_gi_a, rt_gi_b]
                .into_iter()
                .chain(kawase_down.iter())
                .chain(kawase_up.iter())
            {
                bars.push(image_barrier(
                    img.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ));
            }
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&bars),
            );
        })
    }
}

unsafe fn create_custom_lut3d_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
) -> Result<GpuImage, String> {
    unsafe {
        let (img, view_info) = create_unbound_lut3d(device, 32)?;
        let req = device.get_image_memory_requirements(img);
        let mem_type =
            find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("custom lut3d alloc: {e}"))?;
        device.bind_image_memory(img, memory, 0).map_err(|e| e.to_string())?;
        let view = device
            .create_image_view(&view_info, None)
            .map_err(|e| format!("custom lut3d view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

unsafe fn upload_lut3d_rgba32(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    lut_img: &GpuImage,
    rgba: &[u8],
) -> Result<(), String> {
    unsafe {
        let staging = create_buffer(
            device,
            mem_props,
            rgba.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        )?;
        std::ptr::copy_nonoverlapping(rgba.as_ptr(), staging.mapped, rgba.len());
        one_shot(device, cmd_pool, queue, |cmd| {
            let to_dst = [image_barrier(
                lut_img.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
            )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
            );
            let reg = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: 32,
                    height: 32,
                    depth: 32,
                })];
            device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                lut_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &reg,
            );
            let to_read = [image_barrier(
                lut_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_read),
            );
        })?;
        destroy_buffer(device, &staging);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn update_post_descriptors(
    device: &ash::Device,
    sampler: vk::Sampler,
    depth_sampler: vk::Sampler,
    hdr_resolve: &GpuImage,
    bloom_a: &GpuImage,
    bloom_b: &GpuImage,
    depth_resolve: &GpuImage,
    ao_a: &GpuImage,
    ao_b: &GpuImage,
    rt_gi_a: &GpuImage,
    rt_gi_b: &GpuImage,
    kawase_down: &[GpuImage; KAWASE_MIPS],
    kawase_up: &[GpuImage; KAWASE_MIPS - 1],
    color_lut: &GpuImage,
    custom_lut: &GpuImage,
    invuln_normal: &GpuImage,
    invuln_tint: &GpuImage,
    exposure_buf: &GpuBuffer,
    post_style_ubo: &GpuBuffer,
    sets: &PostDescSets,
) {
    unsafe {
        let s_img = |v: vk::ImageView| {
            [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(v)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
        };
        let d_img = |v: vk::ImageView| {
            [vk::DescriptorImageInfo::default()
                .image_view(v)
                .image_layout(vk::ImageLayout::GENERAL)]
        };
        let img_hdr = s_img(hdr_resolve.view);
        let img_ba = s_img(bloom_a.view);
        let img_bb = s_img(bloom_b.view);
        let img_ao_a = s_img(ao_a.view);
        let img_ao_b = s_img(ao_b.view);
        let img_gi_a = s_img(rt_gi_a.view);
        let img_gi_b = s_img(rt_gi_b.view);
        let img_kd: [[vk::DescriptorImageInfo; 1]; KAWASE_MIPS] =
            std::array::from_fn(|i| s_img(kawase_down[i].view));
        let img_ku: [[vk::DescriptorImageInfo; 1]; KAWASE_MIPS - 1] =
            std::array::from_fn(|i| s_img(kawase_up[i].view));
        let dst_ba = d_img(bloom_a.view);
        let dst_bb = d_img(bloom_b.view);
        let dst_ao_a = d_img(ao_a.view);
        let dst_ao_b = d_img(ao_b.view);
        let dst_gi_a = d_img(rt_gi_a.view);
        let dst_gi_b = d_img(rt_gi_b.view);
        let dst_kd: [[vk::DescriptorImageInfo; 1]; KAWASE_MIPS] =
            std::array::from_fn(|i| d_img(kawase_down[i].view));
        let dst_ku: [[vk::DescriptorImageInfo; 1]; KAWASE_MIPS - 1] =
            std::array::from_fn(|i| d_img(kawase_up[i].view));

        let img_lut = s_img(color_lut.view);
        let img_custom_lut = s_img(custom_lut.view);
        let img_inv_nrm = s_img(invuln_normal.view);
        let img_inv_tint = s_img(invuln_tint.view);
        let img_depth = [vk::DescriptorImageInfo::default()
            .sampler(depth_sampler)
            .image_view(depth_resolve.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let exp_buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(exposure_buf.buffer)
            .offset(0)
            .range(16)];
        let style_ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(post_style_ubo.buffer)
            .offset(0)
            .range(size_of::<GpuPostStyle>() as u64)];

        let pairs: [(
            vk::DescriptorSet,
            &[vk::DescriptorImageInfo],
            &[vk::DescriptorImageInfo],
            &[vk::DescriptorImageInfo],
        ); POST_DESC_SET_COUNT as usize] = [
            (sets.extract, &img_hdr, &img_hdr, &dst_ba),
            (sets.blur_h, &img_ba, &img_ba, &dst_bb),
            (sets.blur_v, &img_bb, &img_bb, &dst_ba),
            (sets.composite[0], &img_hdr, &img_ba, &dst_bb),
            (sets.composite[1], &img_hdr, &img_ba, &dst_bb),
            (sets.kawase_down[0], &img_hdr, &img_hdr, &dst_kd[0]),
            (sets.kawase_down[1], &img_kd[0], &img_kd[0], &dst_kd[1]),
            (sets.kawase_down[2], &img_kd[1], &img_kd[1], &dst_kd[2]),
            (sets.kawase_down[3], &img_kd[2], &img_kd[2], &dst_kd[3]),
            (sets.kawase_down[4], &img_kd[3], &img_kd[3], &dst_kd[4]),
            (sets.kawase_up[3], &img_kd[4], &img_kd[3], &dst_ku[3]),
            (sets.kawase_up[2], &img_ku[3], &img_kd[2], &dst_ku[2]),
            (sets.kawase_up[1], &img_ku[2], &img_kd[1], &dst_ku[1]),
            (sets.kawase_up[0], &img_ku[1], &img_kd[0], &dst_ku[0]),
            (sets.composite_kawase[0], &img_hdr, &img_ku[0], &dst_bb),
            (sets.composite_kawase[1], &img_hdr, &img_ku[0], &dst_bb),
            (sets.exposure_kawase, &img_hdr, &img_kd[1], &dst_bb),
            (sets.gtao, &img_hdr, &img_ba, &dst_ao_a),
            (sets.gtao_blur_h, &img_ao_a, &img_ao_a, &dst_ao_b),
            (sets.gtao_blur_v, &img_ao_b, &img_ao_b, &dst_ao_a),
            (sets.rt_gi_blur_h, &img_gi_a, &img_gi_a, &dst_gi_b),
            (sets.rt_gi_blur_v, &img_gi_b, &img_gi_b, &dst_gi_a),
        ];

        for (ds, i0, i1, i_dst) in pairs {
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(i0),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(i1),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_lut),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_inv_nrm),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_inv_tint),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(5)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&exp_buf_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(6)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(i_dst),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(7)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_depth),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(8)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_ao_a),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(9)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_custom_lut),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(10)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .buffer_info(&style_ubo_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(11)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_gi_a),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(12)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&dst_gi_a),
            ];
            device.update_descriptor_sets(&writes, &[]);
        }
    }
}

/// Upload Ubercharge studio cubemaps (`effects/invun_red`, `effects/cubemapper`) and POV
/// invulnerability `Refract` overlay textures (~215 KiB total) in a single tiny transfer.
/// When `ring_opt` is `Some`, submits asynchronously via `StagingRing` (zero `vkQueueWaitIdle` stall!).
unsafe fn upload_char_extras(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    mut ring_opt: Option<&mut StagingRing>,
    pack: &ClassModelPack,
) -> Result<(Vec<GpuImage>, Vec<vk::DeviceMemory>, GpuImage, GpuImage, Vec<vk::DeviceMemory>), String> {
    unsafe {
        let align64 = |v: u64| (v + 63) & !63;
        let fallback_nrm = crate::vtf::DecodedVtf::solid_rgba8(
            1,
            1,
            vec![128u8, 128, 255, 0],
            false,
        );
        let fallback_tint = crate::vtf::DecodedVtf::solid_rgba8(
            1,
            1,
            vec![255u8, 255, 255, 255],
            true,
        );
        let ov_nrm = pack.invuln_overlay_normal.as_deref().unwrap_or(&fallback_nrm);
        let ov_tint = pack.invuln_overlay_tint.as_deref().unwrap_or(&fallback_tint);

        let cm_count = pack.cubemaps.len().min(MAX_CHAR_CUBEMAPS);
        let mut cm_pending = Vec::with_capacity(cm_count.max(1));
        for cm in pack.cubemaps.iter().take(cm_count) {
            let vk_fmt = gpu_tex_vk_format(cm.format);
            let mip_cnt = (cm.mips.len() as u32).max(1);
            cm_pending.push(create_unbound_cubemap(device, cm.size, mip_cnt, vk_fmt)?);
        }
        let (char_cubemaps, char_cubemap_slabs) =
            bind_images_in_slabs(device, mem_props, cm_pending)?;

        let ov_pending = vec![
            create_unbound_image_2d(
                device,
                ov_nrm.width,
                ov_nrm.height,
                (ov_nrm.mips.len() as u32).max(1),
                gpu_tex_vk_format(ov_nrm.format),
            )?,
            create_unbound_image_2d(
                device,
                ov_tint.width,
                ov_tint.height,
                (ov_tint.mips.len() as u32).max(1),
                gpu_tex_vk_format(ov_tint.format),
            )?,
        ];
        let (mut ov_imgs, ov_slabs) = bind_images_in_slabs(device, mem_props, ov_pending)?;
        let ov_tint_img = ov_imgs.pop().unwrap();
        let ov_nrm_img = ov_imgs.pop().unwrap();

        let mut total_sz = align64(ov_nrm.data.len() as u64) + align64(ov_tint.data.len() as u64);
        for cm in pack.cubemaps.iter().take(cm_count) {
            total_sz += align64(cm.data.len() as u64);
        }
        let req_sz = total_sz.max(64);
        let use_ring_slot = if let Some(ref mut ring) = ring_opt {
            if req_sz <= ring.slot_size {
                Some(ring.acquire_slot(device)?)
            } else {
                None
            }
        } else {
            None
        };
        let owned_staging = if use_ring_slot.is_none() {
            Some(create_staging_buffer(device, mem_props, req_sz)?.0)
        } else {
            None
        };
        let (staging_buffer, staging_mapped) = if let Some(slot) = use_ring_slot {
            let r = ring_opt.as_ref().unwrap();
            (r.bufs[slot].buffer, r.bufs[slot].mapped)
        } else {
            let s = owned_staging.as_ref().unwrap();
            (s.buffer, s.mapped)
        };

        let mut offset = 0u64;
        let mut copies: Vec<(vk::Image, u32, u32, Vec<vk::BufferImageCopy>)> =
            Vec::with_capacity(cm_count + 2);

        for (cm, img) in pack.cubemaps.iter().take(cm_count).zip(char_cubemaps.iter()) {
            let mip_cnt = (cm.mips.len() as u32).max(1);
            std::ptr::copy_nonoverlapping(
                cm.data.as_ptr(),
                staging_mapped.add(offset as usize),
                cm.data.len(),
            );
            let regs: Vec<vk::BufferImageCopy> = cm
                .mips
                .iter()
                .enumerate()
                .map(|(lvl, m)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset + m.offset as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: lvl as u32,
                            base_array_layer: 0,
                            layer_count: 6,
                        })
                        .image_extent(vk::Extent3D {
                            width: m.width,
                            height: m.height,
                            depth: 1,
                        })
                })
                .collect();
            copies.push((img.image, mip_cnt, 6, regs));
            offset += align64(cm.data.len() as u64);
        }

        for (vtf, img) in [(ov_nrm, &ov_nrm_img), (ov_tint, &ov_tint_img)] {
            let mip_cnt = (vtf.mips.len() as u32).max(1);
            std::ptr::copy_nonoverlapping(
                vtf.data.as_ptr(),
                staging_mapped.add(offset as usize),
                vtf.data.len(),
            );
            let regs: Vec<vk::BufferImageCopy> = vtf
                .mips
                .iter()
                .enumerate()
                .map(|(lvl, m)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset + m.offset as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: lvl as u32,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: m.width,
                            height: m.height,
                            depth: 1,
                        })
                })
                .collect();
            copies.push((img.image, mip_cnt, 1, regs));
            offset += align64(vtf.data.len() as u64);
        }

        let record_extras = |cmd: vk::CommandBuffer| {
            let to_dst: Vec<_> = copies
                .iter()
                .map(|&(img, mips, layers, _)| {
                    image_barrier_range(
                        img,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags2::TOP_OF_PIPE,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        mips,
                        layers,
                    )
                })
                .collect();
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
            );
            for (img, _, _, regs) in &copies {
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging_buffer,
                    *img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    regs,
                );
            }
            let to_read: Vec<_> = copies
                .iter()
                .map(|&(img, mips, layers, _)| {
                    image_barrier_range(
                        img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        mips,
                        layers,
                    )
                })
                .collect();
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_read),
            );
        };
        if let Some(slot) = use_ring_slot {
            ring_opt
                .unwrap()
                .submit_slot(device, queue, slot, record_extras)?;
        } else {
            one_shot(device, cmd_pool, queue, record_extras)?;
            if let Some(ref s) = owned_staging {
                destroy_buffer(device, s);
            }
        }

        Ok((
            char_cubemaps,
            char_cubemap_slabs,
            ov_nrm_img,
            ov_tint_img,
            ov_slabs,
        ))
    }
}

struct PostPipelines {
    layout: vk::PipelineLayout,
    bloom_extract: vk::Pipeline,
    bloom_extract_custom: vk::Pipeline,
    bloom_blur_h: vk::Pipeline,
    bloom_blur_v: vk::Pipeline,
    kawase_extract: vk::Pipeline,
    kawase_down: vk::Pipeline,
    kawase_up: vk::Pipeline,
    gtao: vk::Pipeline,
    gtao_blur_h: vk::Pipeline,
    gtao_blur_v: vk::Pipeline,
    exposure: vk::Pipeline,
    exposure_custom: vk::Pipeline,
    composite: vk::Pipeline,
    composite_custom: vk::Pipeline,
    composite_fast: vk::Pipeline,
    composite_fast_agx: vk::Pipeline,
}

unsafe fn create_post_pipelines(
    device: &ash::Device,
    desc_layout: vk::DescriptorSetLayout,
    hdr_format: vk::Format,
    swapchain_format: vk::Format,
) -> Result<PostPipelines, String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/post.vert.spv")))?;
        let bloom_ext_comp = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/bloom_extract.comp.spv")),
        )?;
        let bloom_ext_custom_comp = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/bloom_extract_custom.comp.spv")),
        )?;
        let bloom_bh_comp = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/bloom_blur_h.comp.spv")),
        )?;
        let bloom_bv_comp = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/bloom_blur_v.comp.spv")),
        )?;
        let kawase_ext_comp = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/kawase_extract.comp.spv")),
        )?;
        let kawase_down_comp = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/kawase_down.comp.spv")),
        )?;
        let kawase_up_comp = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/kawase_up.comp.spv")),
        )?;
        let gtao_comp =
            load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/gtao.comp.spv")))?;
        let gtao_bh_comp = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/gtao_blur_h.comp.spv")),
        )?;
        let gtao_bv_comp = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/gtao_blur_v.comp.spv")),
        )?;
        let exp_comp =
            load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/exposure.comp.spv")))?;
        let exp_custom_comp = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/exposure_custom.comp.spv")),
        )?;
        let comp_frag =
            load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/composite.frag.spv")))?;
        let comp_custom_frag = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/composite_custom.frag.spv")),
        )?;
        let comp_fast_frag = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/composite_fast.frag.spv")),
        )?;
        let comp_fast_agx_frag = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/composite_fast_agx.frag.spv")),
        )?;
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: size_of::<PostPush>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&desc_layout))
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("post pipe layout: {e}"))?;
        let _ = hdr_format;
        let comp_mods = [
            bloom_ext_comp,
            bloom_ext_custom_comp,
            bloom_bh_comp,
            bloom_bv_comp,
            kawase_ext_comp,
            kawase_down_comp,
            kawase_up_comp,
            gtao_comp,
            gtao_bh_comp,
            gtao_bv_comp,
            exp_comp,
            exp_custom_comp,
        ];
        let comp_infos: Vec<vk::ComputePipelineCreateInfo<'_>> = comp_mods
            .iter()
            .map(|&m| {
                vk::ComputePipelineCreateInfo::default()
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(m)
                            .name(c"main"),
                    )
                    .layout(layout)
            })
            .collect();
        let comp_pipes = device
            .create_compute_pipelines(active_pipeline_cache(), &comp_infos, None)
            .map_err(|(_, e)| format!("post compute pipelines: {e}"))?;
        let comp_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(comp_frag),
            &[],
            &[],
            swapchain_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::None,
        )?;
        let comp_custom_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(comp_custom_frag),
            &[],
            &[],
            swapchain_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::None,
        )?;
        let comp_fast_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(comp_fast_frag),
            &[],
            &[],
            swapchain_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::None,
        )?;
        let comp_fast_agx_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(comp_fast_agx_frag),
            &[],
            &[],
            swapchain_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::None,
        )?;
        device.destroy_shader_module(vert, None);
        for m in comp_mods {
            device.destroy_shader_module(m, None);
        }
        device.destroy_shader_module(comp_frag, None);
        device.destroy_shader_module(comp_custom_frag, None);
        device.destroy_shader_module(comp_fast_frag, None);
        device.destroy_shader_module(comp_fast_agx_frag, None);
        Ok(PostPipelines {
            layout,
            bloom_extract: comp_pipes[0],
            bloom_extract_custom: comp_pipes[1],
            bloom_blur_h: comp_pipes[2],
            bloom_blur_v: comp_pipes[3],
            kawase_extract: comp_pipes[4],
            kawase_down: comp_pipes[5],
            kawase_up: comp_pipes[6],
            gtao: comp_pipes[7],
            gtao_blur_h: comp_pipes[8],
            gtao_blur_v: comp_pipes[9],
            exposure: comp_pipes[10],
            exposure_custom: comp_pipes[11],
            composite: comp_pipe,
            composite_custom: comp_custom_pipe,
            composite_fast: comp_fast_pipe,
            composite_fast_agx: comp_fast_agx_pipe,
        })
    }
}

unsafe fn create_glow_pipelines(
    device: &ash::Device,
    model_pipe_layout: vk::PipelineLayout,
    single_tex_desc_layout: vk::DescriptorSetLayout,
    samples: vk::SampleCountFlags,
    swapchain_format: vk::Format,
) -> Result<(vk::Pipeline, vk::Pipeline, vk::Pipeline, vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let model_vert = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/glow_mask.vert.spv")),
        )?;
        let mask_frag = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/glow_mask.frag.spv")),
        )?;
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<ModelVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 5,
                binding: 0,
                format: vk::Format::R8G8B8A8_UINT,
                offset: 40,
            },
            vk::VertexInputAttributeDescription {
                location: 6,
                binding: 0,
                format: vk::Format::R8G8B8A8_UNORM,
                offset: 44,
            },
        ];
        let build_mask = |depth_test: bool,
                          cmp_op: vk::CompareOp,
                          cull: vk::CullModeFlags,
                          depth_bias: Option<(f32, f32)>|
         -> Result<vk::Pipeline, String> {
            let entry = c"main";
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(model_vert)
                    .name(entry),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(mask_frag)
                    .name(entry),
            ];
            let vi = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&binding)
                .vertex_attribute_descriptions(&attrs);
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let (bias_en, bias_const, bias_slope) = match depth_bias {
                Some((c, s)) => (true, c, s),
                None => (false, 0.0, 0.0),
            };
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(cull)
                .front_face(vk::FrontFace::CLOCKWISE)
                .depth_bias_enable(bias_en)
                .depth_bias_constant_factor(bias_const)
                .depth_bias_slope_factor(bias_slope)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(samples);
            let ds = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(depth_test)
                .depth_write_enable(false)
                .depth_compare_op(cmp_op);
            let blend_att = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
            let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let color_fmts = [vk::Format::R8G8B8A8_UNORM];
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&color_fmts)
                .depth_attachment_format(vk::Format::D32_SFLOAT);
            let info = [vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .viewport_state(&vp)
                .rasterization_state(&rs)
                .multisample_state(&ms)
                .depth_stencil_state(&ds)
                .color_blend_state(&cb)
                .dynamic_state(&dyn_info)
                .layout(model_pipe_layout)
                .push_next(&mut rendering)];
            device
                .create_graphics_pipelines(active_pipeline_cache(), &info, None)
                .map(|v| v[0])
                .map_err(|(_, e)| format!("glow mask pipeline: {e}"))
        };
        // Backface-cull occluded pass + small Reverse-Z depth bias so unoccluded models never self-glow!
        let mask_occ_pipe =
            build_mask(true, vk::CompareOp::LESS, vk::CullModeFlags::BACK, Some((1.5, 1.0)))?;
        let mask_vis_pipe = build_mask(
            true,
            vk::CompareOp::GREATER_OR_EQUAL,
            vk::CullModeFlags::NONE,
            Some((2.5, 1.5)),
        )?;
        let mask_always_pipe = build_mask(false, vk::CompareOp::ALWAYS, vk::CullModeFlags::NONE, None)?;
        device.destroy_shader_module(model_vert, None);
        device.destroy_shader_module(mask_frag, None);

        let tile_vert = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/glow_tile.vert.spv")),
        )?;
        let comp_frag = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/glow_composite.frag.spv")),
        )?;
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: 32,
        }];
        let comp_layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&single_tex_desc_layout))
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("glow comp layout: {e}"))?;
        let tile_binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<GlowTileVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let tile_attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 8,
            },
        ];
        let comp_pipe = build_graphics_pipeline_ex(
            device,
            comp_layout,
            tile_vert,
            Some(comp_frag),
            &tile_binding,
            &tile_attrs,
            swapchain_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::Premultiplied,
        )?;
        device.destroy_shader_module(tile_vert, None);
        device.destroy_shader_module(comp_frag, None);

        Ok((
            mask_occ_pipe,
            mask_vis_pipe,
            mask_always_pipe,
            comp_layout,
            comp_pipe,
        ))
    }
}

fn gpu_tex_vk_format(fmt: GpuTexFormat) -> vk::Format {
    match fmt {
        GpuTexFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
        GpuTexFormat::Bgra8Srgb => vk::Format::B8G8R8A8_SRGB,
        GpuTexFormat::Bc1RgbaSrgb => vk::Format::BC1_RGBA_SRGB_BLOCK,
        GpuTexFormat::Bc2Srgb => vk::Format::BC2_SRGB_BLOCK,
        GpuTexFormat::Bc3Srgb => vk::Format::BC3_SRGB_BLOCK,
        GpuTexFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        GpuTexFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        GpuTexFormat::Bc1RgbaUnorm => vk::Format::BC1_RGBA_UNORM_BLOCK,
        GpuTexFormat::Bc2Unorm => vk::Format::BC2_UNORM_BLOCK,
        GpuTexFormat::Bc3Unorm => vk::Format::BC3_UNORM_BLOCK,
        GpuTexFormat::Rgba16Sfloat => vk::Format::R16G16B16A16_SFLOAT,
        GpuTexFormat::B10G11R11Ufloat => vk::Format::B10G11R11_UFLOAT_PACK32,
    }
}

fn identity_lut3d_rgba() -> Vec<u8> {
    let mut out = Vec::with_capacity(32 * 32 * 32 * 4);
    for b in 0..32u32 {
        let bv = (b * 255 / 31) as u8;
        for g in 0..32u32 {
            let gv = (g * 255 / 31) as u8;
            for r in 0..32u32 {
                let rv = (r * 255 / 31) as u8;
                out.extend_from_slice(&[rv, gv, bv, 255]);
            }
        }
    }
    out
}

const IMAGE_SLAB_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB max per GPU image slab

struct AllocatedCharGeo {
    vb: GpuBuffer,
    vb_cap: u64,
    ib: GpuBuffer,
    ib_cap: u64,
    mat_buf: GpuBuffer,
    mat_cap: u64,
    base_vb_bytes: usize,
    base_ib_bytes: usize,
    base_mat_bytes: usize,
    base_geo_fp: u64,
}

struct ResidentCharGeo {
    vb_mapped: *mut u8,
    ib_mapped: *mut u8,
    mat_mapped: *mut u8,
    base_vb_bytes: usize,
    base_ib_bytes: usize,
    base_mat_bytes: usize,
}

struct UploadedWorldBatch {
    world_vb: GpuBuffer,
    world_ib: GpuBuffer,
    box_bufs: Option<(GpuBuffer, GpuBuffer)>,
    lightmap_img: GpuImage,
    world_textures: Vec<GpuImage>,
    world_cubemaps: Vec<GpuImage>,
    color_lut_img: GpuImage,
    world_tex_slabs: Vec<vk::DeviceMemory>,
    world_misc_slabs: Vec<vk::DeviceMemory>,
    models: Option<(AllocatedCharGeo, Vec<GpuImage>, Vec<vk::DeviceMemory>)>,
}

const STAGING_RING_SLOTS: usize = 2;
const STAGING_SLOT_SIZE_BASE: u64 = 32 * 1024 * 1024; // 32 MiB floor

fn pick_staging_slot_size(mem_props: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    let mut max_vram = 0u64;
    for i in 0..mem_props.memory_heap_count as usize {
        let h = mem_props.memory_heaps[i];
        if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            max_vram = max_vram.max(h.size);
        }
    }
    if max_vram >= 12 * 1024 * 1024 * 1024 {
        96 * 1024 * 1024 // Fits 80.6 MiB citadel world lightmap+cubemaps in ONE async ring slot!
    } else if max_vram >= 6 * 1024 * 1024 * 1024 {
        64 * 1024 * 1024
    } else {
        STAGING_SLOT_SIZE_BASE
    }
}

/// Persistent double-buffered mapped Vulkan staging ring with reusable command buffers & fences.
/// Eliminates repeated `vkAllocateMemory`/`vkMapMemory`/`vkFreeMemory` (`ttm_bo_vm_fault` storms
/// and `munmap` TLB shootdown IPIs) AND overlaps CPU staging copy N+1 with GPU DMA copy N!
struct StagingRing {
    bufs: [GpuBuffer; STAGING_RING_SLOTS],
    cmds: [vk::CommandBuffer; STAGING_RING_SLOTS],
    fences: [vk::Fence; STAGING_RING_SLOTS],
    in_flight: [bool; STAGING_RING_SLOTS],
    cur: usize,
    slot_size: u64,
    needs_render_sync: bool,
    pre_faulted: [bool; STAGING_RING_SLOTS],
    pre_fault_handles: [Option<std::thread::JoinHandle<()>>; STAGING_RING_SLOTS],
}

impl StagingRing {
    unsafe fn new(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        cmd_pool: vk::CommandPool,
    ) -> Result<Self, String> {
        unsafe {
            let mut slot_size = pick_staging_slot_size(mem_props);
            let alloc_pair = |sz: u64| -> Result<(GpuBuffer, GpuBuffer), String> {
                let (b0, _) = create_staging_buffer(device, mem_props, sz)?;
                match create_staging_buffer(device, mem_props, sz) {
                    Ok((b1, _)) => Ok((b0, b1)),
                    Err(e) => {
                        destroy_buffer(device, &b0);
                        Err(e)
                    }
                }
            };
            let (b0, b1) = match alloc_pair(slot_size) {
                Ok(pair) => pair,
                Err(_) if slot_size > STAGING_SLOT_SIZE_BASE => {
                    slot_size = STAGING_SLOT_SIZE_BASE;
                    alloc_pair(slot_size)?
                }
                Err(e) => return Err(e),
            };
            let cmds_vec = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(STAGING_RING_SLOTS as u32),
                )
                .map_err(|e| format!("staging ring cmds: {e}"))?;
            let f0 = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("staging ring fence 0: {e}"))?;
            let f1 = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("staging ring fence 1: {e}"))?;
            Ok(Self {
                bufs: [b0, b1],
                cmds: [cmds_vec[0], cmds_vec[1]],
                fences: [f0, f1],
                in_flight: [false; STAGING_RING_SLOTS],
                cur: 0,
                slot_size,
                needs_render_sync: false,
                pre_faulted: [false; STAGING_RING_SLOTS],
                pre_fault_handles: [None, None],
            })
        }
    }

    /// Spawn one background thread per distinct `vkMapMemory` VMA (`bufs[0]` and `bufs[1]`) to
    /// fault all TTM/ReBAR PTEs in parallel (zero VMA lock contention!) while swapchain + pipelines
    /// initialize. `acquire_slot(s)` joins ONLY slot `s` so slot 0 never blocks on slot 1!
    fn start_async_pre_fault(&mut self) {
        if self.any_in_flight() {
            return;
        }
        let len = self.slot_size as usize;
        for s in 0..STAGING_RING_SLOTS {
            if self.pre_faulted[s] || self.pre_fault_handles[s].is_some() {
                continue;
            }
            let p_addr = self.bufs[s].mapped as usize;
            if p_addr == 0 {
                self.pre_faulted[s] = true;
                continue;
            }
            self.pre_fault_handles[s] = Some(std::thread::spawn(move || {
                let _g = crate::sched::restrict_worker_live();
                let t0 = std::time::Instant::now();
                unsafe {
                    let ptr = p_addr as *mut u8;
                    let mut off = 0usize;
                    while off < len {
                        std::ptr::write_volatile(ptr.add(off), 0);
                        off += 4096;
                    }
                }
                if s == 0 {
                    crate::prof::mark("vk.pre_fault_staging_ring_bg", t0);
                }
            }));
        }
    }

    fn join_pre_fault_slot(&mut self, slot: usize) {
        if let Some(h) = self.pre_fault_handles[slot].take() {
            let _ = h.join();
            self.pre_faulted[slot] = true;
        }
    }

    fn join_pre_fault(&mut self) {
        for s in 0..STAGING_RING_SLOTS {
            self.join_pre_fault_slot(s);
        }
    }

    /// Touch 1 byte per 4 KiB page while the main thread is idle at startup,
    /// populating all TTM/ReBAR PTEs before texture chunks arrive (or join the async pre-fault!).
    unsafe fn pre_fault(&mut self, device: &ash::Device) {
        self.join_pre_fault();
        if self.pre_faulted[0] && self.pre_faulted[1] {
            return;
        }
        // Never touch host-mapped staging pages while a DMA copy is reading from them!
        if self.any_in_flight() {
            let _ = unsafe { self.wait_all(device) };
        }
        let t0 = std::time::Instant::now();
        let len = self.slot_size as usize;
        unsafe {
            for s in 0..STAGING_RING_SLOTS {
                if self.pre_faulted[s] {
                    continue;
                }
                let b = &self.bufs[s];
                if !b.mapped.is_null() {
                    let mut off = 0usize;
                    while off < len {
                        std::ptr::write_volatile(b.mapped.add(off), 0);
                        off += 4096;
                    }
                }
                self.pre_faulted[s] = true;
            }
        }
        crate::prof::mark("vk.pre_fault_staging_ring", t0);
    }

    #[inline(always)]
    fn any_in_flight(&self) -> bool {
        self.in_flight[0] || self.in_flight[1]
    }

    unsafe fn wait_slot(&mut self, device: &ash::Device, slot: usize) -> Result<(), String> {
        unsafe {
            if self.in_flight[slot] {
                device
                    .wait_for_fences(&[self.fences[slot]], true, u64::MAX)
                    .map_err(|e| format!("staging ring wait: {e}"))?;
                device
                    .reset_fences(&[self.fences[slot]])
                    .map_err(|e| format!("staging ring reset fence: {e}"))?;
                self.in_flight[slot] = false;
            }
            Ok(())
        }
    }

    unsafe fn wait_all(&mut self, device: &ash::Device) -> Result<(), String> {
        self.join_pre_fault();
        unsafe {
            for s in 0..STAGING_RING_SLOTS {
                self.wait_slot(device, s)?;
            }
            self.needs_render_sync = false;
            Ok(())
        }
    }

    unsafe fn acquire_slot(&mut self, device: &ash::Device) -> Result<usize, String> {
        let s = self.cur;
        self.join_pre_fault_slot(s);
        unsafe {
            self.wait_slot(device, s)?;
            Ok(s)
        }
    }

    /// Record transfer commands into `self.cmds[slot]` WITHOUT submitting (safe to run concurrently
    /// with CPU memcpy writing pixel data into `self.bufs[slot].mapped` since recording only uses
    /// `vk::Buffer`/`vk::Image` handles and integer offsets!).
    unsafe fn record_slot<F: FnOnce(vk::CommandBuffer)>(
        &self,
        device: &ash::Device,
        slot: usize,
        record: F,
    ) -> Result<(), String> {
        unsafe {
            let cmd = self.cmds[slot];
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("staging ring reset cmd: {e}"))?;
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("staging ring begin cmd: {e}"))?;
            record(cmd);
            device
                .end_command_buffer(cmd)
                .map_err(|e| format!("staging ring end cmd: {e}"))?;
            Ok(())
        }
    }

    /// Submit a previously recorded `self.cmds[slot]` after all host writes into `self.bufs[slot]`
    /// have completed.
    unsafe fn submit_recorded_slot(
        &mut self,
        device: &ash::Device,
        queue: vk::Queue,
        slot: usize,
    ) -> Result<(), String> {
        unsafe {
            let cmds = [self.cmds[slot]];
            let sub = [vk::SubmitInfo::default().command_buffers(&cmds)];
            device
                .queue_submit(queue, &sub, self.fences[slot])
                .map_err(|e| format!("staging ring submit: {e}"))?;
            self.in_flight[slot] = true;
            self.cur = (slot + 1) % STAGING_RING_SLOTS;
            Ok(())
        }
    }

    unsafe fn submit_slot<F: FnOnce(vk::CommandBuffer)>(
        &mut self,
        device: &ash::Device,
        queue: vk::Queue,
        slot: usize,
        record: F,
    ) -> Result<(), String> {
        unsafe {
            self.record_slot(device, slot, record)?;
            self.submit_recorded_slot(device, queue, slot)
        }
    }

    unsafe fn destroy(&mut self, device: &ash::Device, cmd_pool: vk::CommandPool) {
        unsafe {
            let _ = self.wait_all(device);
            for s in 0..STAGING_RING_SLOTS {
                device.destroy_fence(self.fences[s], None);
                destroy_buffer(device, &self.bufs[s]);
            }
            device.free_command_buffers(cmd_pool, &self.cmds);
        }
    }
}

unsafe fn ensure_staging_ring<'a>(
    ring_opt: &'a mut Option<StagingRing>,
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
) -> Result<&'a mut StagingRing, String> {
    unsafe {
        if ring_opt.is_none() {
            let t_ring = std::time::Instant::now();
            *ring_opt = Some(StagingRing::new(device, mem_props, cmd_pool)?);
            crate::prof::mark("vk.init_staging_ring", t_ring);
        }
        Ok(ring_opt.as_mut().unwrap())
    }
}

unsafe fn create_unbound_image_2d(
    device: &ash::Device,
    width: u32,
    height: u32,
    mip_levels: u32,
    format: vk::Format,
) -> Result<(vk::Image, vk::ImageViewCreateInfo<'static>), String> {
    unsafe {
        let mips = mip_levels.max(1);
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(mips)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("create_image {width}x{height} mips={mips} {format:?}: {e}"))?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: mips,
                base_array_layer: 0,
                layer_count: 1,
            });
        Ok((img, view_info))
    }
}

unsafe fn create_unbound_cubemap(
    device: &ash::Device,
    size: u32,
    mip_levels: u32,
    format: vk::Format,
) -> Result<(vk::Image, vk::ImageViewCreateInfo<'static>), String> {
    unsafe {
        let mips = mip_levels.max(1);
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: size,
                        height: size,
                        depth: 1,
                    })
                    .mip_levels(mips)
                    .array_layers(6)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("create_cubemap {size} mips={mips} {format:?}: {e}"))?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::CUBE)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: mips,
                base_array_layer: 0,
                layer_count: 6,
            });
        Ok((img, view_info))
    }
}

unsafe fn create_unbound_lut3d(
    device: &ash::Device,
    dim: u32,
) -> Result<(vk::Image, vk::ImageViewCreateInfo<'static>), String> {
    unsafe {
        let format = vk::Format::R8G8B8A8_UNORM;
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_3D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: dim,
                        height: dim,
                        depth: dim,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("create_lut3d: {e}"))?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_3D)
            .format(format)
            .subresource_range(color_subresource());
        Ok((img, view_info))
    }
}

/// Sub-allocate and bind a batch of optimal-tiling `vk::Image`s into tight 64 MiB `DEVICE_LOCAL`
/// memory slabs, collapsing hundreds of `vkAllocateMemory` kernel ioctls down to ~1–4!
unsafe fn bind_images_in_slabs(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    pending: Vec<(vk::Image, vk::ImageViewCreateInfo<'static>)>,
) -> Result<(Vec<GpuImage>, Vec<vk::DeviceMemory>), String> {
    unsafe {
        if pending.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        struct SlabPlan {
            mem_type: u32,
            size: u64,
            bindings: Vec<(usize, u64)>, // (pending_idx, offset)
        }

        let mut plans: Vec<SlabPlan> = Vec::new();
        let mut active_by_type: HashMap<u32, usize> = HashMap::new();

        for (idx, &(img, _)) in pending.iter().enumerate() {
            let req = device.get_image_memory_requirements(img);
            let mem_type = find_mem_type(
                mem_props,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let align = req.alignment.max(1);
            let plan_idx = if let Some(&pi) = active_by_type.get(&mem_type) {
                let aligned = (plans[pi].size + align - 1) & !(align - 1);
                if aligned + req.size <= IMAGE_SLAB_BYTES || plans[pi].size == 0 {
                    pi
                } else {
                    let npi = plans.len();
                    plans.push(SlabPlan {
                        mem_type,
                        size: 0,
                        bindings: Vec::new(),
                    });
                    active_by_type.insert(mem_type, npi);
                    npi
                }
            } else {
                let npi = plans.len();
                plans.push(SlabPlan {
                    mem_type,
                    size: 0,
                    bindings: Vec::new(),
                });
                active_by_type.insert(mem_type, npi);
                npi
            };
            let p = &mut plans[plan_idx];
            let off = (p.size + align - 1) & !(align - 1);
            p.bindings.push((idx, off));
            p.size = off + req.size;
        }

        let mut slabs: Vec<vk::DeviceMemory> = Vec::with_capacity(plans.len());
        let mut bound_views: Vec<Option<GpuImage>> = (0..pending.len()).map(|_| None).collect();

        for plan in plans {
            let memory = device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(plan.size.max(16))
                        .memory_type_index(plan.mem_type),
                    None,
                )
                .map_err(|e| format!("alloc image slab ({} bytes): {e}", plan.size))?;
            slabs.push(memory);
            for (idx, off) in plan.bindings {
                let (img, ref view_info) = pending[idx];
                device
                    .bind_image_memory(img, memory, off)
                    .map_err(|e| format!("bind_image_memory: {e}"))?;
                let view = device
                    .create_image_view(view_info, None)
                    .map_err(|e| format!("image view: {e}"))?;
                bound_views[idx] = Some(GpuImage {
                    image: img,
                    memory: vk::DeviceMemory::null(), // owned by slab!
                    view,
                });
            }
        }

        let imgs = bound_views
            .into_iter()
            .map(|o| o.unwrap())
            .collect();
        Ok((imgs, slabs))
    }
}

#[derive(Clone, Copy)]
struct DirectCopy {
    src: usize,
    dst: usize,
    len: usize,
}

#[inline]
fn enqueue_direct_copy(copies: &mut Vec<DirectCopy>, data: &[u8], dst: *mut u8) {
    const CHUNK: usize = 4 * 1024 * 1024; // split giant >4 MiB buffers across worker threads
    let mut rem = data.len();
    let mut pos = 0usize;
    let base_src = data.as_ptr() as usize;
    let base_dst = dst as usize;
    while rem > 0 {
        let take = rem.min(CHUNK);
        copies.push(DirectCopy {
            src: base_src + pos,
            dst: base_dst + pos,
            len: take,
        });
        pos += take;
        rem -= take;
    }
}

/// Persistent worker pool for parallel staging/ReBAR memcpy (eliminates ~200 `pthread_create` +
/// `pthread_join` syscalls per demo load AND participates with the calling thread as worker 0!).
struct CopyPoolState {
    epoch: u64,
    copies_ptr: usize,
    copies_len: usize,
    active_helpers: usize,
    finished_helpers: usize,
}

struct CopyPool {
    run_lock: std::sync::Mutex<()>,
    shared: std::sync::Arc<CopyPoolShared>,
    max_helpers: usize,
}

struct CopyPoolShared {
    mtx: std::sync::Mutex<CopyPoolState>,
    cv_start: std::sync::Condvar,
    cv_done: std::sync::Condvar,
    next_idx: std::sync::atomic::AtomicUsize,
}

impl CopyPool {
    fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<CopyPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| {
            let hw = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            let max_helpers = hw.saturating_sub(1).clamp(1, 9);
            let shared = std::sync::Arc::new(CopyPoolShared {
                mtx: std::sync::Mutex::new(CopyPoolState {
                    epoch: 0,
                    copies_ptr: 0,
                    copies_len: 0,
                    active_helpers: 0,
                    finished_helpers: 0,
                }),
                cv_start: std::sync::Condvar::new(),
                cv_done: std::sync::Condvar::new(),
                next_idx: std::sync::atomic::AtomicUsize::new(0),
            });
            for wid in 0..max_helpers {
                let sh = std::sync::Arc::clone(&shared);
                let _ = std::thread::Builder::new()
                    .name(format!("demforge-cp-{wid}"))
                    .spawn(move || {
                        let mut seen_gen = 0u64;
                        let mut last_crit = u8::MAX;
                        loop {
                            let (ptr, len, participates) = {
                                let mut st = sh.mtx.lock().unwrap();
                                while st.epoch == seen_gen {
                                    st = sh.cv_start.wait(st).unwrap();
                                }
                                seen_gen = st.epoch;
                                (st.copies_ptr, st.copies_len, wid < st.active_helpers)
                            };
                            if !participates {
                                continue;
                            }
                            let cur_crit = crate::sched::critical_active_mask();
                            if cur_crit != last_crit {
                                crate::sched::refresh_worker_live();
                                last_crit = cur_crit;
                            }
                            let slice_ptr = ptr as *const DirectCopy;
                            loop {
                                let i = sh
                                    .next_idx
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if i >= len {
                                    break;
                                }
                                unsafe {
                                    let c = *slice_ptr.add(i);
                                    std::ptr::copy_nonoverlapping(
                                        c.src as *const u8,
                                        c.dst as *mut u8,
                                        c.len,
                                    );
                                }
                            }
                            let mut st = sh.mtx.lock().unwrap();
                            st.finished_helpers += 1;
                            if st.finished_helpers >= st.active_helpers {
                                sh.cv_done.notify_one();
                            }
                        }
                    });
            }
            CopyPool {
                run_lock: std::sync::Mutex::new(()),
                shared,
                max_helpers,
            }
        })
    }

    /// Launch helper threads to memcpy `copies` while the calling main thread concurrently runs
    /// `concurrent_work` (e.g. Vulkan `vkCmdCopyBufferToImage` command buffer recording!).
    /// Once `concurrent_work` finishes, the calling thread joins work-stealing on any remaining
    /// copies and blocks until ALL helpers complete before returning.
    fn execute_with_concurrent<R, F: FnOnce() -> R>(
        &self,
        copies: &[DirectCopy],
        total_workers: usize,
        concurrent_work: F,
    ) -> R {
        let _run_guard = self.run_lock.lock().unwrap();
        let active_helpers = total_workers.saturating_sub(1).min(self.max_helpers);
        if active_helpers == 0 {
            unsafe {
                for c in copies {
                    std::ptr::copy_nonoverlapping(c.src as *const u8, c.dst as *mut u8, c.len);
                }
            }
            return concurrent_work();
        }
        self.shared
            .next_idx
            .store(0, std::sync::atomic::Ordering::Relaxed);
        {
            let mut st = self.shared.mtx.lock().unwrap();
            st.copies_ptr = copies.as_ptr() as usize;
            st.copies_len = copies.len();
            st.active_helpers = active_helpers;
            st.finished_helpers = 0;
            st.epoch = st.epoch.wrapping_add(1);
            self.shared.cv_start.notify_all();
        }
        // Main thread runs concurrent work (e.g. RADV command recording) while helpers saturate PCIe!
        let res = concurrent_work();
        // Main thread then steals any remaining copies so nothing is left idle!
        let len = copies.len();
        loop {
            let i = self
                .shared
                .next_idx
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if i >= len {
                break;
            }
            let c = copies[i];
            unsafe {
                std::ptr::copy_nonoverlapping(c.src as *const u8, c.dst as *mut u8, c.len);
            }
        }
        let mut st = self.shared.mtx.lock().unwrap();
        while st.finished_helpers < active_helpers {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        res
    }
}

/// Copy disjoint source slices into mapped ReBAR / staging destinations in parallel across up to 10 CPU threads!
/// Uses persistent worker threads (zero `pthread_create` overhead!) and respects active critical-core pins.
/// SAFETY: All destination ranges `[dst, dst + len)` must be strictly disjoint and mapped, and all `src`
/// slices must remain live for the duration.
unsafe fn parallel_stage_copy_direct(copies: &[DirectCopy], total_bytes: u64) {
    let live = crate::sched::worker_threads_live();
    let cap = if live >= 12 {
        10
    } else if live >= 8 {
        6
    } else {
        4
    };
    parallel_stage_copy_direct_capped(copies, total_bytes, cap);
}

fn parallel_stage_copy_direct_capped(copies: &[DirectCopy], total_bytes: u64, max_workers: usize) {
    parallel_stage_copy_direct_with_concurrent(copies, total_bytes, max_workers, || {});
}

fn parallel_stage_copy_direct_with_concurrent<R, F: FnOnce() -> R>(
    copies: &[DirectCopy],
    total_bytes: u64,
    max_workers: usize,
    concurrent_work: F,
) -> R {
    if copies.is_empty() {
        return concurrent_work();
    }
    if total_bytes < 2 * 1024 * 1024 || copies.len() <= 1 || max_workers <= 1 {
        unsafe {
            for c in copies {
                std::ptr::copy_nonoverlapping(c.src as *const u8, c.dst as *mut u8, c.len);
            }
        }
        return concurrent_work();
    }
    let workers = crate::sched::worker_threads_live()
        .clamp(2, max_workers.max(2))
        .min(copies.len());
    CopyPool::global().execute_with_concurrent(copies, workers, concurrent_work)
}

/// Create a 2D array `TRANSFER_DST | SAMPLED` image with its own dedicated `DEVICE_LOCAL` allocation
/// (used for the 4-layer VRAD bumped `lightmap_img` so `update_lightmap` swaps cleanly without touching slabs).
unsafe fn create_dedicated_image_2d_array(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    mips: u32,
    layers: u32,
    format: vk::Format,
) -> Result<GpuImage, String> {
    unsafe {
        let mips = mips.max(1);
        let layers = layers.max(1);
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(mips)
                    .array_layers(layers)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("create_image_array {width}x{height}x{layers} {format:?}: {e}"))?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: mips,
                base_array_layer: 0,
                layer_count: layers,
            });
        let req = device.get_image_memory_requirements(img);
        let mem_type = find_mem_type(
            mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size.max(16))
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("alloc dedicated array image ({} bytes): {e}", req.size))?;
        device
            .bind_image_memory(img, memory, 0)
            .map_err(|e| format!("bind dedicated array image: {e}"))?;
        let view = device
            .create_image_view(&view_info, None)
            .map_err(|e| format!("dedicated array image view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

/// Create a 2D `TRANSFER_DST | SAMPLED` image with its own dedicated `DEVICE_LOCAL` allocation
/// (used for `lightmap_img` so `update_lightmap` can swap & free it cleanly without touching slabs).
#[allow(dead_code)]
unsafe fn create_dedicated_image_2d(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    mips: u32,
    format: vk::Format,
) -> Result<GpuImage, String> {
    unsafe {
        let (img, view_info) = create_unbound_image_2d(device, width, height, mips, format)?;
        let req = device.get_image_memory_requirements(img);
        let mem_type = find_mem_type(
            mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size.max(16))
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("alloc dedicated image ({} bytes): {e}", req.size))?;
        device
            .bind_image_memory(img, memory, 0)
            .map_err(|e| format!("bind dedicated image: {e}"))?;
        let view = device
            .create_image_view(&view_info, None)
            .map_err(|e| format!("dedicated image view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

/// Allocate a persistently mapped write-only dynamic GPU buffer: prefers `DEVICE_LOCAL | HOST_VISIBLE`
/// ReBAR VRAM so GPU shader reads hit full GDDR6 bandwidth, falling back to GTT on non-ReBAR GPUs.
unsafe fn create_dynamic_mapped_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<GpuBuffer, String> {
    unsafe {
        if let Some(rb) = try_create_rebar_buffer(device, mem_props, size, usage)? {
            return Ok(rb);
        }
        create_buffer(
            device,
            mem_props,
            size,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        )
    }
}

/// Try to allocate a static buffer directly in `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` ReBAR VRAM
/// and map it for direct parallel CPU writes — eliminating staging memory & `cmd_copy_buffer` completely!
/// Returns `Ok(None)` on non-ReBAR GPUs (or low headroom) so callers fall back cleanly to staging copy.
unsafe fn try_create_rebar_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<Option<GpuBuffer>, String> {
    unsafe {
        let size = size.max(16);
        let buffer = device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(|e| format!("create_rebar_buffer: {e}"))?;
        let req = device.get_buffer_memory_requirements(buffer);
        let rebar_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let rebar_min_heap = (req.size.saturating_mul(4)).max(2 * 1024 * 1024 * 1024);
        let mut chosen = None;
        for i in 0..mem_props.memory_type_count {
            if (req.memory_type_bits & (1 << i)) != 0 {
                let mt = mem_props.memory_types[i as usize];
                let heap_sz = mem_props.memory_heaps[mt.heap_index as usize].size;
                if mt.property_flags.contains(rebar_flags) && heap_sz >= rebar_min_heap {
                    chosen = Some(i);
                    break;
                }
            }
        }
        let Some(mem_type) = chosen else {
            device.destroy_buffer(buffer, None);
            return Ok(None);
        };
        let need_bda = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        if need_bda {
            alloc_info = alloc_info.push_next(&mut alloc_flags);
        }
        let memory = match device.allocate_memory(&alloc_info, None) {
            Ok(m) => m,
            Err(_) => {
                device.destroy_buffer(buffer, None);
                return Ok(None);
            }
        };
        if device.bind_buffer_memory(buffer, memory, 0).is_err() {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
            return Ok(None);
        }
        let mapped = match device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) {
            Ok(p) => p as *mut u8,
            Err(_) => {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
                return Ok(None);
            }
        };
        Ok(Some(GpuBuffer {
            buffer,
            memory,
            mapped,
        }))
    }
}

/// Set once when `VkRenderer::new` selects the physical device: integrated APUs share unified
/// system DDR with the CPU, so staging buffers belong in `HOST_CACHED` GTT rather than WC VRAM.
static IS_INTEGRATED_GPU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Allocate a `TRANSFER_SRC` staging buffer. On discrete GPUs with large Resizable BAR (>= 2 GiB
/// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` VRAM heap with >= 4x headroom), allocates
/// directly in ReBAR VRAM so CPU writes stream directly over PCIe and the subsequent GPU
/// linear->optimal copy runs at full GDDR6 internal bandwidth (~640 GB/s) instead of crossing
/// PCIe twice! On integrated GPUs (unified memory), prefers `HOST_CACHED` system RAM so staging
/// writes run at full cached DDR bandwidth without consuming the small VRAM carveout.
unsafe fn create_staging_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
) -> Result<(GpuBuffer, bool), String> {
    unsafe {
        let size = size.max(256);
        let buffer = device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(|e| format!("create_staging_buffer: {e}"))?;
        let req = device.get_buffer_memory_requirements(buffer);
        let is_igpu = IS_INTEGRATED_GPU.load(std::sync::atomic::Ordering::Relaxed);
        let rebar_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let rebar_min_heap = (req.size.saturating_mul(4)).max(2 * 1024 * 1024 * 1024);
        let mut chosen: Option<(u32, bool)> = None;
        if is_igpu {
            let cached_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED;
            if let Ok(mt) = find_mem_type_sized(mem_props, req.memory_type_bits, cached_flags, req.size) {
                chosen = Some((mt, false));
            }
        } else {
            for i in 0..mem_props.memory_type_count {
                if (req.memory_type_bits & (1 << i)) != 0 {
                    let mt = mem_props.memory_types[i as usize];
                    let heap_sz = mem_props.memory_heaps[mt.heap_index as usize].size;
                    if mt.property_flags.contains(rebar_flags) && heap_sz >= rebar_min_heap {
                        chosen = Some((i, true));
                        break;
                    }
                }
            }
        }
        let (mem_type, used_rebar) = match chosen {
            Some(c) => c,
            None => (
                find_mem_type_sized(
                    mem_props,
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    req.size,
                )?,
                false,
            ),
        };
        let memory = match device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type),
            None,
        ) {
            Ok(m) => m,
            Err(_) if used_rebar => {
                // Fallback to system GTT if ReBAR VRAM is fragmented/full
                let gtt_type = find_mem_type_sized(
                    mem_props,
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    req.size,
                )?;
                device
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(gtt_type),
                        None,
                    )
                    .map_err(|e| format!("alloc staging fallback: {e}"))?
            }
            Err(e) => {
                device.destroy_buffer(buffer, None);
                return Err(format!("alloc staging: {e}"));
            }
        };
        device
            .bind_buffer_memory(buffer, memory, 0)
            .map_err(|e| e.to_string())?;
        let mapped = device
            .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
            .map_err(|e| format!("map staging: {e}"))? as *mut u8;
        Ok((
            GpuBuffer {
                buffer,
                memory,
                mapped,
            },
            used_rebar,
        ))
    }
}

/// Allocate a static GPU buffer: tries direct ReBAR VRAM first (queuing a direct CPU->VRAM copy
/// and eliminating the staging round-trip + GPU copy), falling back to a `DEVICE_LOCAL` buffer
/// queued into `staged_bufs`.
#[allow(clippy::too_many_arguments)]
unsafe fn alloc_static_buf<'a>(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    data: &'a [u8],
    usage: vk::BufferUsageFlags,
    direct_copies: &mut Vec<DirectCopy>,
    total_direct_bytes: &mut u64,
    _unmap_after: &mut Vec<vk::DeviceMemory>,
    staged_bufs: &mut Vec<(&'a [u8], vk::Buffer, u64)>,
) -> Result<GpuBuffer, String> {
    unsafe {
        if !data.is_empty() {
            if let Some(rb) =
                try_create_rebar_buffer(device, mem_props, data.len() as u64, usage)?
            {
                enqueue_direct_copy(direct_copies, data, rb.mapped);
                *total_direct_bytes += data.len() as u64;
                // Keep `rb.mapped` intact until `destroy_buffer` (on map switch / drop) to avoid
                // synchronous `munmap` TLB shootdown IPIs across all 16 threads during startup!
                return Ok(rb);
            }
        }
        let dst = create_buffer(
            device,
            mem_props,
            data.len().max(16) as u64,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;
        if !data.is_empty() {
            staged_bufs.push((data, dst.buffer, 0));
        }
        Ok(dst)
    }
}

/// Allocate a static GPU buffer from split `(base_data, delta_data)` slices with optional headroom
/// (`min_cap`) so future demo switches can overwrite ONLY `[base_data.len()..]` in-place on ReBAR!
#[allow(clippy::too_many_arguments)]
unsafe fn alloc_static_buf_split<'a>(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    base_data: &'a [u8],
    delta_data: &'a [u8],
    min_cap: u64,
    usage: vk::BufferUsageFlags,
    direct_copies: &mut Vec<DirectCopy>,
    total_direct_bytes: &mut u64,
    staged_bufs: &mut Vec<(&'a [u8], vk::Buffer, u64)>,
) -> Result<(GpuBuffer, u64), String> {
    unsafe {
        let total = base_data.len() + delta_data.len();
        let alloc_size = (total as u64).max(min_cap).max(16);
        if total > 0 {
            if let Some(rb) = try_create_rebar_buffer(device, mem_props, alloc_size, usage)? {
                if !base_data.is_empty() {
                    enqueue_direct_copy(direct_copies, base_data, rb.mapped);
                }
                if !delta_data.is_empty() {
                    enqueue_direct_copy(direct_copies, delta_data, rb.mapped.add(base_data.len()));
                }
                *total_direct_bytes += total as u64;
                return Ok((rb, alloc_size));
            }
        }
        let dst = create_buffer(
            device,
            mem_props,
            alloc_size,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;
        if !base_data.is_empty() {
            staged_bufs.push((base_data, dst.buffer, 0));
        }
        if !delta_data.is_empty() {
            staged_bufs.push((delta_data, dst.buffer, base_data.len() as u64));
        }
        Ok((dst, alloc_size))
    }
}

/// Upload world static buffers (direct ReBAR VRAM when available!) + dedicated lightmap + 3D LUT
/// + bindless world textures + cubemaps (and optionally unit box + class/demo models!) in ONE
/// staging buffer, tight 64 MiB GPU slabs, and ONE `one_shot` transfer submission!
#[allow(clippy::too_many_arguments)]
unsafe fn upload_world_and_models_batched(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    mut ring_opt: Option<&mut StagingRing>,
    bsp: &BspWorld,
    box_geom: Option<(&[BoxVertex], &[u16])>,
    initial_models: Option<&ClassModelPack>,
    rt_supported: bool,
) -> Result<UploadedWorldBatch, String> {
    unsafe {
        let align64 = |v: u64| (v + 63) & !63;

        let world_v_bytes = as_bytes(&bsp.vertices);
        let world_i_bytes = as_bytes(&bsp.indices);
        let lm_bytes = as_bytes(&bsp.lightmap_b10g11r11);
        let fallback_lut;
        let lut_bytes: &[u8] = if let Some(ref lut) = bsp.color_lut_rgba {
            lut.as_slice()
        } else {
            fallback_lut = identity_lut3d_rgba();
            &fallback_lut
        };
        let default_mat = GpuModelMaterial::default();

        let t_slabs = std::time::Instant::now();
        let mut direct_copies: Vec<DirectCopy> = Vec::with_capacity(
            32 + bsp.textures.len()
                + bsp.cubemaps.len()
                + initial_models.map(|p| p.textures.len()).unwrap_or(0),
        );
        let mut unmap_after: Vec<vk::DeviceMemory> = Vec::with_capacity(10);
        let mut staged_bufs: Vec<(&[u8], vk::Buffer, u64)> = Vec::new();
        let mut total_direct_bytes = 0u64;

        let rt_world_flags = if rt_supported {
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
        } else {
            vk::BufferUsageFlags::empty()
        };
        let rt_char_flags = if rt_supported {
            vk::BufferUsageFlags::STORAGE_BUFFER
        } else {
            vk::BufferUsageFlags::empty()
        };

        // 1. Allocate static world buffers (direct ReBAR VRAM on ReBAR GPUs -> 0 staging bytes!)
        let world_vb = alloc_static_buf(
            device,
            mem_props,
            world_v_bytes,
            vk::BufferUsageFlags::VERTEX_BUFFER | rt_world_flags,
            &mut direct_copies,
            &mut total_direct_bytes,
            &mut unmap_after,
            &mut staged_bufs,
        )?;
        let world_ib = alloc_static_buf(
            device,
            mem_props,
            world_i_bytes,
            vk::BufferUsageFlags::INDEX_BUFFER | rt_world_flags,
            &mut direct_copies,
            &mut total_direct_bytes,
            &mut unmap_after,
            &mut staged_bufs,
        )?;
        let box_bufs = if let Some((bv, bi)) = box_geom {
            let bvb = alloc_static_buf(
                device,
                mem_props,
                as_bytes(bv),
                vk::BufferUsageFlags::VERTEX_BUFFER,
                &mut direct_copies,
                &mut total_direct_bytes,
                &mut unmap_after,
                &mut staged_bufs,
            )?;
            let bib = alloc_static_buf(
                device,
                mem_props,
                as_bytes(bi),
                vk::BufferUsageFlags::INDEX_BUFFER,
                &mut direct_copies,
                &mut total_direct_bytes,
                &mut unmap_after,
                &mut staged_bufs,
            )?;
            Some((bvb, bib))
        } else {
            None
        };

        let model_bufs = if let Some(pack) = initial_models {
            let base_vb_bytes = as_bytes(&pack.base_vertices);
            let delta_vb_bytes = as_bytes(&pack.vertices);
            let base_ib_bytes = as_bytes(&pack.base_indices);
            let delta_ib_bytes = as_bytes(&pack.indices);
            let base_mat_slice = if pack.base_materials.is_empty() && pack.materials.is_empty() {
                std::slice::from_ref(&default_mat)
            } else {
                pack.base_materials.as_slice()
            };
            let base_mat_bytes = as_bytes(base_mat_slice);
            let delta_mat_bytes = as_bytes(&pack.materials);

            let has_base = !base_vb_bytes.is_empty() && pack.base_geo_fp != 0;
            let vb_cap_min = if has_base {
                (base_vb_bytes.len() + (delta_vb_bytes.len() * 2).max(16 * 1024 * 1024)) as u64
            } else {
                0
            };
            let ib_cap_min = if has_base {
                (base_ib_bytes.len() + (delta_ib_bytes.len() * 2).max(4 * 1024 * 1024)) as u64
            } else {
                0
            };
            let mat_cap_min = if has_base {
                (base_mat_bytes.len() + (delta_mat_bytes.len() * 2).max(64 * 1024)) as u64
            } else {
                0
            };
            let (char_vb, vb_cap) = alloc_static_buf_split(
                device,
                mem_props,
                base_vb_bytes,
                delta_vb_bytes,
                vb_cap_min,
                vk::BufferUsageFlags::VERTEX_BUFFER | rt_char_flags,
                &mut direct_copies,
                &mut total_direct_bytes,
                &mut staged_bufs,
            )?;
            let (char_ib, ib_cap) = alloc_static_buf_split(
                device,
                mem_props,
                base_ib_bytes,
                delta_ib_bytes,
                ib_cap_min,
                vk::BufferUsageFlags::INDEX_BUFFER | rt_char_flags,
                &mut direct_copies,
                &mut total_direct_bytes,
                &mut staged_bufs,
            )?;
            let (char_mat_buf, mat_cap) = alloc_static_buf_split(
                device,
                mem_props,
                base_mat_bytes,
                delta_mat_bytes,
                mat_cap_min,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                &mut direct_copies,
                &mut total_direct_bytes,
                &mut staged_bufs,
            )?;
            Some(AllocatedCharGeo {
                vb: char_vb,
                vb_cap,
                ib: char_ib,
                ib_cap,
                mat_buf: char_mat_buf,
                mat_cap,
                base_vb_bytes: base_vb_bytes.len(),
                base_ib_bytes: base_ib_bytes.len(),
                base_mat_bytes: std::mem::size_of_val(pack.base_materials.as_slice()),
                base_geo_fp: pack.base_geo_fp,
            })
        } else {
            None
        };

        // Compute exact staging size (ONLY optimal-tiling images + any non-ReBAR fallback buffers!)
        let mut total_staging: u64 = align64(lm_bytes.len() as u64) + align64(lut_bytes.len() as u64);
        for &(d, _, _) in &staged_bufs {
            total_staging += align64(d.len() as u64);
        }
        for t in &bsp.textures {
            total_staging += align64(t.data.len() as u64);
        }
        for cm in &bsp.cubemaps {
            total_staging += align64(cm.data.len() as u64);
        }
        if let Some(pack) = initial_models {
            for t in &pack.textures {
                total_staging += align64(t.data.len() as u64);
            }
        }

        if crate::prof::enabled() {
            let wt: usize = bsp.textures.iter().map(|t| t.data.len()).sum();
            let cm: usize = bsp.cubemaps.iter().map(|c| c.data.len()).sum();
            let (cv, ci, ct, ctc) = initial_models
                .map(|p| {
                    (
                        as_bytes(&p.base_vertices).len() + as_bytes(&p.vertices).len(),
                        as_bytes(&p.base_indices).len() + as_bytes(&p.indices).len(),
                        p.textures.iter().map(|t| t.data.len()).sum::<usize>(),
                        p.textures.len(),
                    )
                })
                .unwrap_or((0, 0, 0, 0));
            eprintln!(
                "[PROF] staging={:.1}MiB direct_rebar={:.1}MiB (w_vb={:.1} w_ib={:.1} lm={:.1} w_tex={}({:.1}MiB) cubes={}({:.1}MiB) | c_vb={:.1} c_ib={:.1} c_tex={}({:.1}MiB))",
                total_staging as f64 / 1048576.0,
                total_direct_bytes as f64 / 1048576.0,
                world_v_bytes.len() as f64 / 1048576.0,
                world_i_bytes.len() as f64 / 1048576.0,
                lm_bytes.len() as f64 / 1048576.0,
                bsp.textures.len(),
                wt as f64 / 1048576.0,
                bsp.cubemaps.len(),
                cm as f64 / 1048576.0,
                cv as f64 / 1048576.0,
                ci as f64 / 1048576.0,
                ctc,
                ct as f64 / 1048576.0,
            );
        }

        // If combined staging exceeds a single pre-faulted `StagingRing` slot, stream bulk 2D
        // textures through the 2-slot `StagingRing` first (concurrent memcpy + RADV recording,
        // zero cold `vkAllocateMemory` / `ttm_bo_vm_fault` storm!) so remaining buffers/LM/cubemaps
        // fit cleanly in a single ring slot!
        let mut pre_world_tex: Option<(Vec<GpuImage>, Vec<vk::DeviceMemory>)> = None;
        let mut pre_char_tex: Option<(Vec<GpuImage>, Vec<vk::DeviceMemory>)> = None;
        if let Some(ref mut ring) = ring_opt {
            if total_staging > ring.slot_size {
                if !bsp.textures.is_empty() {
                    let refs: Vec<&crate::vtf::DecodedVtf> =
                        bsp.textures.iter().map(|t| t.as_ref()).collect();
                    let uploaded_wt = upload_textures_chunk_ring(
                        device,
                        mem_props,
                        cmd_pool,
                        queue,
                        ring,
                        &refs,
                        "world_tex_ring",
                    )?;
                    for t in &bsp.textures {
                        total_staging = total_staging.saturating_sub(align64(t.data.len() as u64));
                    }
                    pre_world_tex = Some(uploaded_wt);
                }
                if total_staging > ring.slot_size {
                    if let Some(pack) = initial_models {
                        if !pack.textures.is_empty() {
                            let refs: Vec<&crate::vtf::DecodedVtf> =
                                pack.textures.iter().map(|t| t.as_ref()).collect();
                            let uploaded_ct = upload_textures_chunk_ring(
                                device,
                                mem_props,
                                cmd_pool,
                                queue,
                                ring,
                                &refs,
                                "char_tex_ring",
                            )?;
                            for t in &pack.textures {
                                total_staging =
                                    total_staging.saturating_sub(align64(t.data.len() as u64));
                            }
                            pre_char_tex = Some(uploaded_ct);
                        }
                    }
                }
            }
        }

        let t_stage_alloc = std::time::Instant::now();
        let use_ring_slot = if let Some(ref mut ring) = ring_opt {
            if total_staging <= ring.slot_size {
                Some(ring.acquire_slot(device)?)
            } else {
                None
            }
        } else {
            None
        };
        let owned_staging = if use_ring_slot.is_none() {
            Some(create_staging_buffer(device, mem_props, total_staging)?.0)
        } else {
            None
        };
        let (staging_buffer, staging_mapped) = if let Some(slot) = use_ring_slot {
            let r = ring_opt.as_ref().unwrap();
            (r.bufs[slot].buffer, r.bufs[slot].mapped)
        } else {
            let s = owned_staging.as_ref().unwrap();
            (s.buffer, s.mapped)
        };
        crate::prof::mark("vk.up.alloc_staging", t_stage_alloc);

        let mut offset = 0u64;
        let mut buf_copies: Vec<(vk::Buffer, vk::BufferCopy)> = Vec::with_capacity(staged_bufs.len());
        for (data, dst_buf, dst_off) in staged_bufs {
            enqueue_direct_copy(&mut direct_copies, data, staging_mapped.add(offset as usize));
            buf_copies.push((
                dst_buf,
                vk::BufferCopy {
                    src_offset: offset,
                    dst_offset: dst_off,
                    size: data.len() as u64,
                },
            ));
            offset += align64(data.len() as u64);
        }

        // 2. Create dedicated 4-layer `lightmap_img` (`sampler2DArray` for VRAD bumped lightmaps),
        //    bind LUT + cubemaps in `world_misc_slabs`, and bind unstreamed `bsp.textures` in `world_tex_slabs`!
        let lm_layers: u32 = if bsp.lightmap_b10g11r11.len()
            >= (bsp.lightmap_width as usize) * (bsp.lightmap_height as usize) * 4
        {
            4
        } else {
            1
        };
        let lightmap_img = create_dedicated_image_2d_array(
            device,
            mem_props,
            bsp.lightmap_width,
            bsp.lightmap_height,
            1,
            lm_layers,
            vk::Format::B10G11R11_UFLOAT_PACK32,
        )?;
        let mut misc_pending = Vec::with_capacity(1 + bsp.cubemaps.len());
        misc_pending.push(create_unbound_lut3d(device, 32)?);
        for cm in &bsp.cubemaps {
            let vk_fmt = gpu_tex_vk_format(cm.format);
            let mip_cnt = (cm.mips.len() as u32).max(1);
            misc_pending.push(create_unbound_cubemap(device, cm.size, mip_cnt, vk_fmt)?);
        }
        let (mut misc_imgs, world_misc_slabs) =
            bind_images_in_slabs(device, mem_props, misc_pending)?;
        let mut m_drain = misc_imgs.drain(..);
        let color_lut_img = m_drain.next().unwrap();
        let world_cubemaps: Vec<GpuImage> = m_drain.collect();

        let world_tex_already_uploaded = pre_world_tex.is_some();
        let (world_textures, world_tex_slabs) = if let Some(pair) = pre_world_tex {
            pair
        } else if bsp.textures.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let mut tex_pending = Vec::with_capacity(bsp.textures.len());
            for t in &bsp.textures {
                let vk_fmt = gpu_tex_vk_format(t.format);
                let mip_cnt = (t.mips.len() as u32).max(1);
                tex_pending.push(create_unbound_image_2d(
                    device, t.width, t.height, mip_cnt, vk_fmt,
                )?);
            }
            bind_images_in_slabs(device, mem_props, tex_pending)?
        };

        let mut img_copies: Vec<(vk::Image, u32, u32, Vec<vk::BufferImageCopy>)> =
            Vec::with_capacity(
                2 + world_textures.len()
                    + world_cubemaps.len()
                    + initial_models.map(|p| p.textures.len()).unwrap_or(0),
            );

        // Lightmap
        if !lm_bytes.is_empty() {
            enqueue_direct_copy(&mut direct_copies, lm_bytes, staging_mapped.add(offset as usize));
            img_copies.push((
                lightmap_img.image,
                1,
                lm_layers,
                vec![vk::BufferImageCopy::default()
                    .buffer_offset(offset)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: lm_layers,
                    })
                    .image_extent(vk::Extent3D {
                        width: bsp.lightmap_width,
                        height: bsp.lightmap_height,
                        depth: 1,
                    })],
            ));
            offset += align64(lm_bytes.len() as u64);
        }

        // 3D Color LUT
        enqueue_direct_copy(&mut direct_copies, lut_bytes, staging_mapped.add(offset as usize));
        img_copies.push((
            color_lut_img.image,
            1,
            1,
            vec![vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: 32,
                    height: 32,
                    depth: 32,
                })],
        ));
        offset += align64(lut_bytes.len() as u64);

        // 2D World Textures
        if !world_tex_already_uploaded {
            for (t, img) in bsp.textures.iter().zip(world_textures.iter()) {
                let mip_cnt = (t.mips.len() as u32).max(1);
                enqueue_direct_copy(&mut direct_copies, &t.data, staging_mapped.add(offset as usize));
                let regions: Vec<vk::BufferImageCopy> = t
                    .mips
                    .iter()
                    .enumerate()
                    .map(|(lvl, m)| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(offset + m.offset as u64)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: lvl as u32,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: m.width,
                                height: m.height,
                                depth: 1,
                            })
                    })
                    .collect();
                img_copies.push((img.image, mip_cnt, 1, regions));
                offset += align64(t.data.len() as u64);
            }
        }

        // 6-Face Cubemaps
        for (cm, img) in bsp.cubemaps.iter().zip(world_cubemaps.iter()) {
            let mip_cnt = (cm.mips.len() as u32).max(1);
            enqueue_direct_copy(&mut direct_copies, &cm.data, staging_mapped.add(offset as usize));
            let regions: Vec<vk::BufferImageCopy> = cm
                .mips
                .iter()
                .enumerate()
                .map(|(lvl, m)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset + m.offset as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: lvl as u32,
                            base_array_layer: 0,
                            layer_count: 6,
                        })
                        .image_extent(vk::Extent3D {
                            width: m.width,
                            height: m.height,
                            depth: 1,
                        })
                })
                .collect();
            img_copies.push((img.image, mip_cnt, 6, regions));
            offset += align64(cm.data.len() as u64);
        }

        // 3. Optionally bind & stage initial class/demo model textures in the same batch!
        let models = if let (Some(pack), Some(char_geo)) = (initial_models, model_bufs) {
            if let Some((char_textures, char_image_slabs)) = pre_char_tex {
                Some((char_geo, char_textures, char_image_slabs))
            } else {
                let mut char_pending = Vec::with_capacity(pack.textures.len());
                for t in &pack.textures {
                    let vk_fmt = gpu_tex_vk_format(t.format);
                    let mip_cnt = (t.mips.len() as u32).max(1);
                    char_pending.push(create_unbound_image_2d(
                        device, t.width, t.height, mip_cnt, vk_fmt,
                    )?);
                }
                let (char_textures, char_image_slabs) =
                    bind_images_in_slabs(device, mem_props, char_pending)?;
                for (t, img) in pack.textures.iter().zip(char_textures.iter()) {
                    let mip_cnt = (t.mips.len() as u32).max(1);
                    enqueue_direct_copy(&mut direct_copies, &t.data, staging_mapped.add(offset as usize));
                    let regions: Vec<vk::BufferImageCopy> = t
                        .mips
                        .iter()
                        .enumerate()
                        .map(|(lvl, m)| {
                            vk::BufferImageCopy::default()
                                .buffer_offset(offset + m.offset as u64)
                                .image_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: lvl as u32,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .image_extent(vk::Extent3D {
                                    width: m.width,
                                    height: m.height,
                                    depth: 1,
                                })
                        })
                        .collect();
                    img_copies.push((img.image, mip_cnt, 1, regions));
                    offset += align64(t.data.len() as u64);
                }
                Some((char_geo, char_textures, char_image_slabs))
            }
        } else {
            None
        };

        crate::prof::mark("vk.up.create_and_bind_slabs", t_slabs);
        let t_memcpy = std::time::Instant::now();

        let record_all = |cmd: vk::CommandBuffer| {
            for &(dst_buf, reg) in &buf_copies {
                device.cmd_copy_buffer(cmd, staging_buffer, dst_buf, std::slice::from_ref(&reg));
            }
            let to_dst: Vec<_> = img_copies
                .iter()
                .map(|&(img, mips, layers, _)| {
                    image_barrier_range(
                        img,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags2::TOP_OF_PIPE,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        mips,
                        layers,
                    )
                })
                .collect();
            if !to_dst.is_empty() {
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                );
            }
            for (img, _, _, regs) in &img_copies {
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging_buffer,
                    *img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    regs,
                );
            }
            let to_read: Vec<_> = img_copies
                .iter()
                .map(|&(img, mips, layers, _)| {
                    image_barrier_range(
                        img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        mips,
                        layers,
                    )
                })
                .collect();
            if !to_read.is_empty() {
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                );
            }
        };

        if let Some(slot) = use_ring_slot {
            let ring = ring_opt.unwrap();
            let live = crate::sched::worker_threads_live();
            let cap = if live >= 12 {
                10
            } else if live >= 8 {
                6
            } else {
                4
            };
            // Overlap 223 MiB ReBAR+staging memcpy on helper threads with 4.9ms RADV command recording!
            let rec_res = parallel_stage_copy_direct_with_concurrent(
                &direct_copies,
                total_staging + total_direct_bytes,
                cap,
                || ring.record_slot(device, slot, record_all),
            );
            for mem in unmap_after {
                device.unmap_memory(mem);
            }
            rec_res?;
            crate::prof::mark("vk.up.parallel_stage_copy", t_memcpy);
            let t_oneshot = std::time::Instant::now();
            ring.submit_recorded_slot(device, queue, slot)?;
            crate::prof::mark("vk.up.one_shot_gpu_copy", t_oneshot);
        } else {
            parallel_stage_copy_direct(&direct_copies, total_staging + total_direct_bytes);
            for mem in unmap_after {
                device.unmap_memory(mem);
            }
            crate::prof::mark("vk.up.parallel_stage_copy", t_memcpy);
            let t_oneshot = std::time::Instant::now();
            one_shot(device, cmd_pool, queue, record_all)?;
            if let Some(ref st) = owned_staging {
                destroy_buffer(device, st);
            }
            crate::prof::mark("vk.up.one_shot_gpu_copy", t_oneshot);
        }
        Ok(UploadedWorldBatch {
            world_vb,
            world_ib,
            box_bufs,
            lightmap_img,
            world_textures,
            world_cubemaps,
            color_lut_img,
            world_tex_slabs,
            world_misc_slabs,
            models,
        })
    }
}

unsafe fn destroy_world_slot(device: &ash::Device, slot: MapGpuSlot) {
    unsafe {
        destroy_image(device, &slot.lightmap_img);
        destroy_image(device, &slot.color_lut_img);
        for t in &slot.world_textures {
            destroy_image(device, t);
        }
        for cm in &slot.world_cubemaps {
            destroy_image(device, cm);
        }
        for mem in slot.world_tex_slabs {
            device.free_memory(mem, None);
        }
        for mem in slot.world_misc_slabs {
            device.free_memory(mem, None);
        }
        destroy_buffer(device, &slot.world_vb);
        destroy_buffer(device, &slot.world_ib);
    }
}

unsafe fn destroy_demo_slot(device: &ash::Device, slot: DemoGpuSlot) {
    unsafe {
        for t in &slot.delta_textures {
            destroy_image(device, t);
        }
        for mem in slot.delta_slabs {
            device.free_memory(mem, None);
        }
        destroy_buffer(device, &slot.char_vb);
        destroy_buffer(device, &slot.char_ib);
        destroy_buffer(device, &slot.char_mat_buf);
    }
}

fn estimate_world_core_vram_bytes(bsp: &BspWorld) -> u64 {
    let vb = std::mem::size_of_val(bsp.vertices.as_slice()) as u64;
    let ib = std::mem::size_of_val(bsp.indices.as_slice()) as u64;
    let lm = std::mem::size_of_val(bsp.lightmap_b10g11r11.as_slice()) as u64;
    let cm: u64 = bsp.cubemaps.iter().map(|c| c.data.len() as u64).sum();
    vb + ib + lm + cm + 131_072
}

fn estimate_world_vram_bytes(bsp: &BspWorld) -> u64 {
    let tex: u64 = bsp.textures.iter().map(|t| t.data.len() as u64).sum();
    tex + estimate_world_core_vram_bytes(bsp)
}

fn estimate_demo_vram_bytes(pack: &ClassModelPack, base_tex_count: usize) -> u64 {
    let tex: u64 = pack
        .textures
        .get(base_tex_count.min(pack.textures.len())..)
        .unwrap_or(&[])
        .iter()
        .map(|t| t.data.len() as u64)
        .sum();
    let geo = (std::mem::size_of_val(pack.base_vertices.as_slice())
        + std::mem::size_of_val(pack.vertices.as_slice())
        + std::mem::size_of_val(pack.base_indices.as_slice())
        + std::mem::size_of_val(pack.indices.as_slice())
        + std::mem::size_of_val(pack.base_materials.as_slice())
        + std::mem::size_of_val(pack.materials.as_slice())) as u64;
    tex + geo
}

/// Upload ONLY world core geometry (VB/IB) + lightmap + 3D LUT + cubemaps for a standby `MapGpuSlot`
/// whose 2D `world_textures` were already paced-uploaded via `StagingRing`. Submits asynchronously
/// without touching `ring.needs_render_sync`!
#[allow(clippy::too_many_arguments)]
unsafe fn upload_world_core_only(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    ring: &mut StagingRing,
    bsp: &BspWorld,
    rt_supported: bool,
) -> Result<(GpuBuffer, GpuBuffer, GpuImage, Vec<GpuImage>, GpuImage, Vec<vk::DeviceMemory>), String>
{
    unsafe {
        let align64 = |v: u64| (v + 63) & !63;
        let world_v_bytes = as_bytes(&bsp.vertices);
        let world_i_bytes = as_bytes(&bsp.indices);
        let lm_bytes = as_bytes(&bsp.lightmap_b10g11r11);
        let fallback_lut;
        let lut_bytes: &[u8] = if let Some(ref lut) = bsp.color_lut_rgba {
            lut.as_slice()
        } else {
            fallback_lut = identity_lut3d_rgba();
            &fallback_lut
        };

        let mut direct_copies: Vec<DirectCopy> = Vec::with_capacity(16 + bsp.cubemaps.len());
        let mut unmap_after: Vec<vk::DeviceMemory> = Vec::new();
        let mut staged_bufs: Vec<(&[u8], vk::Buffer, u64)> = Vec::new();
        let mut total_direct_bytes = 0u64;

        let rt_world_flags = if rt_supported {
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
        } else {
            vk::BufferUsageFlags::empty()
        };
        let world_vb = alloc_static_buf(
            device,
            mem_props,
            world_v_bytes,
            vk::BufferUsageFlags::VERTEX_BUFFER | rt_world_flags,
            &mut direct_copies,
            &mut total_direct_bytes,
            &mut unmap_after,
            &mut staged_bufs,
        )?;
        let world_ib = alloc_static_buf(
            device,
            mem_props,
            world_i_bytes,
            vk::BufferUsageFlags::INDEX_BUFFER | rt_world_flags,
            &mut direct_copies,
            &mut total_direct_bytes,
            &mut unmap_after,
            &mut staged_bufs,
        )?;

        let mut total_staging: u64 = align64(lm_bytes.len() as u64) + align64(lut_bytes.len() as u64);
        for &(d, _, _) in &staged_bufs {
            total_staging += align64(d.len() as u64);
        }
        for cm in &bsp.cubemaps {
            total_staging += align64(cm.data.len() as u64);
        }

        let use_ring_slot = if total_staging <= ring.slot_size {
            Some(ring.acquire_slot(device)?)
        } else {
            None
        };
        let owned_staging = if use_ring_slot.is_none() {
            Some(create_staging_buffer(device, mem_props, total_staging)?.0)
        } else {
            None
        };
        let (staging_buffer, staging_mapped) = if let Some(slot) = use_ring_slot {
            (ring.bufs[slot].buffer, ring.bufs[slot].mapped)
        } else {
            let s = owned_staging.as_ref().unwrap();
            (s.buffer, s.mapped)
        };

        let mut offset = 0u64;
        let mut buf_copies: Vec<(vk::Buffer, vk::BufferCopy)> = Vec::with_capacity(staged_bufs.len());
        for (data, dst_buf, dst_off) in staged_bufs {
            enqueue_direct_copy(&mut direct_copies, data, staging_mapped.add(offset as usize));
            buf_copies.push((
                dst_buf,
                vk::BufferCopy {
                    src_offset: offset,
                    dst_offset: dst_off,
                    size: data.len() as u64,
                },
            ));
            offset += align64(data.len() as u64);
        }

        let lm_layers: u32 = if bsp.lightmap_b10g11r11.len()
            >= (bsp.lightmap_width as usize) * (bsp.lightmap_height as usize) * 4
        {
            4
        } else {
            1
        };
        let lightmap_img = create_dedicated_image_2d_array(
            device,
            mem_props,
            bsp.lightmap_width,
            bsp.lightmap_height,
            1,
            lm_layers,
            vk::Format::B10G11R11_UFLOAT_PACK32,
        )?;
        let mut misc_pending = Vec::with_capacity(1 + bsp.cubemaps.len());
        misc_pending.push(create_unbound_lut3d(device, 32)?);
        for cm in &bsp.cubemaps {
            let vk_fmt = gpu_tex_vk_format(cm.format);
            let mip_cnt = (cm.mips.len() as u32).max(1);
            misc_pending.push(create_unbound_cubemap(device, cm.size, mip_cnt, vk_fmt)?);
        }
        let (mut misc_imgs, world_misc_slabs) =
            bind_images_in_slabs(device, mem_props, misc_pending)?;
        let mut m_drain = misc_imgs.drain(..);
        let color_lut_img = m_drain.next().unwrap();
        let world_cubemaps: Vec<GpuImage> = m_drain.collect();

        let mut img_copies: Vec<(vk::Image, u32, u32, Vec<vk::BufferImageCopy>)> =
            Vec::with_capacity(2 + world_cubemaps.len());
        if !lm_bytes.is_empty() {
            enqueue_direct_copy(&mut direct_copies, lm_bytes, staging_mapped.add(offset as usize));
            img_copies.push((
                lightmap_img.image,
                1,
                lm_layers,
                vec![vk::BufferImageCopy::default()
                    .buffer_offset(offset)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: lm_layers,
                    })
                    .image_extent(vk::Extent3D {
                        width: bsp.lightmap_width,
                        height: bsp.lightmap_height,
                        depth: 1,
                    })],
            ));
            offset += align64(lm_bytes.len() as u64);
        }
        enqueue_direct_copy(&mut direct_copies, lut_bytes, staging_mapped.add(offset as usize));
        img_copies.push((
            color_lut_img.image,
            1,
            1,
            vec![vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: 32,
                    height: 32,
                    depth: 32,
                })],
        ));
        offset += align64(lut_bytes.len() as u64);
        for (cm, img) in bsp.cubemaps.iter().zip(world_cubemaps.iter()) {
            let mip_cnt = (cm.mips.len() as u32).max(1);
            enqueue_direct_copy(&mut direct_copies, &cm.data, staging_mapped.add(offset as usize));
            let regions: Vec<vk::BufferImageCopy> = cm
                .mips
                .iter()
                .enumerate()
                .map(|(lvl, m)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset + m.offset as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: lvl as u32,
                            base_array_layer: 0,
                            layer_count: 6,
                        })
                        .image_extent(vk::Extent3D {
                            width: m.width,
                            height: m.height,
                            depth: 1,
                        })
                })
                .collect();
            img_copies.push((img.image, mip_cnt, 6, regions));
            offset += align64(cm.data.len() as u64);
        }

        let record_core = |cmd: vk::CommandBuffer| {
            for &(dst_buf, reg) in &buf_copies {
                device.cmd_copy_buffer(cmd, staging_buffer, dst_buf, std::slice::from_ref(&reg));
            }
            let to_dst: Vec<_> = img_copies
                .iter()
                .map(|&(img, mips, layers, _)| {
                    image_barrier_range(
                        img,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags2::TOP_OF_PIPE,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        mips,
                        layers,
                    )
                })
                .collect();
            if !to_dst.is_empty() {
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                );
            }
            for (img, _, _, regs) in &img_copies {
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging_buffer,
                    *img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    regs,
                );
            }
            let to_read: Vec<_> = img_copies
                .iter()
                .map(|&(img, mips, layers, _)| {
                    image_barrier_range(
                        img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        mips,
                        layers,
                    )
                })
                .collect();
            if !to_read.is_empty() {
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                );
            }
        };

        if let Some(slot) = use_ring_slot {
            let rec_res = parallel_stage_copy_direct_with_concurrent(
                &direct_copies,
                total_staging + total_direct_bytes,
                4,
                || ring.record_slot(device, slot, record_core),
            );
            for mem in unmap_after {
                device.unmap_memory(mem);
            }
            rec_res?;
            ring.submit_recorded_slot(device, queue, slot)?;
        } else {
            parallel_stage_copy_direct(&direct_copies, total_staging + total_direct_bytes);
            for mem in unmap_after {
                device.unmap_memory(mem);
            }
            one_shot(device, cmd_pool, queue, record_core)?;
            if let Some(ref st) = owned_staging {
                destroy_buffer(device, st);
            }
        }
        Ok((
            world_vb,
            world_ib,
            lightmap_img,
            world_cubemaps,
            color_lut_img,
            world_misc_slabs,
        ))
    }
}

/// Upload a slice of 2D textures incrementally through the persistent double-buffered `StagingRing`.
/// Overlaps CPU staging copy N+1 with GPU DMA copy N and returns asynchronously without stalling
/// on the final fence!
#[allow(clippy::too_many_arguments)]
unsafe fn upload_textures_chunk_ring(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    ring: &mut StagingRing,
    tex_slice: &[&crate::vtf::DecodedVtf],
    label: &str,
) -> Result<(Vec<GpuImage>, Vec<vk::DeviceMemory>), String> {
    unsafe {
        if tex_slice.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let align64 = |v: u64| (v + 63) & !63;
        let t_slabs = std::time::Instant::now();
        if crate::prof::enabled() {
            let ct: usize = tex_slice.iter().map(|t| t.data.len()).sum();
            eprintln!(
                "[PROF] {label} staging={:.1}MiB ({} tex)",
                ct as f64 / 1048576.0,
                tex_slice.len(),
            );
        }
        let mut pending = Vec::with_capacity(tex_slice.len());
        for t in tex_slice {
            let vk_fmt = gpu_tex_vk_format(t.format);
            let mip_cnt = (t.mips.len() as u32).max(1);
            pending.push(create_unbound_image_2d(
                device, t.width, t.height, mip_cnt, vk_fmt,
            )?);
        }
        let (imgs, slabs) = bind_images_in_slabs(device, mem_props, pending)?;
        crate::prof::mark("vk.chunk.slabs", t_slabs);

        let mut idx = 0usize;
        while idx < tex_slice.len() {
            let first_sz = align64(tex_slice[idx].data.len() as u64);
            if first_sz > ring.slot_size {
                // Rare gigantic single texture > 64 MiB: one-off fallback staging
                let t = tex_slice[idx];
                let img = &imgs[idx];
                let mip_cnt = (t.mips.len() as u32).max(1);
                let (staging, _) = create_staging_buffer(device, mem_props, first_sz)?;
                let mut dc = Vec::with_capacity(8);
                enqueue_direct_copy(&mut dc, &t.data, staging.mapped);
                parallel_stage_copy_direct_capped(&dc, first_sz, 2);
                let regs: Vec<vk::BufferImageCopy> = t
                    .mips
                    .iter()
                    .enumerate()
                    .map(|(lvl, m)| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(m.offset as u64)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: lvl as u32,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: m.width,
                                height: m.height,
                                depth: 1,
                            })
                    })
                    .collect();
                one_shot(device, cmd_pool, queue, |cmd| {
                    let to_dst = [image_barrier_range(
                        img.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags2::TOP_OF_PIPE,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        mip_cnt,
                        1,
                    )];
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                    );
                    device.cmd_copy_buffer_to_image(
                        cmd,
                        staging.buffer,
                        img.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &regs,
                    );
                    let to_read = [image_barrier_range(
                        img.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        mip_cnt,
                        1,
                    )];
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                    );
                })?;
                destroy_buffer(device, &staging);
                idx += 1;
                continue;
            }

            // Pack as many consecutive textures as fit into the next 64 MiB ring slot
            let mut end = idx;
            let mut batch_bytes = 0u64;
            while end < tex_slice.len() {
                let sz = align64(tex_slice[end].data.len() as u64);
                if batch_bytes + sz > ring.slot_size {
                    break;
                }
                batch_bytes += sz;
                end += 1;
            }

            let slot = ring.acquire_slot(device)?;
            let mapped = ring.bufs[slot].mapped;
            let src_buf = ring.bufs[slot].buffer;
            let mut direct_copies: Vec<DirectCopy> = Vec::with_capacity(end - idx);
            let mut copies: Vec<(vk::Image, u32, Vec<vk::BufferImageCopy>)> =
                Vec::with_capacity(end - idx);
            let mut offset = 0u64;
            for k in idx..end {
                let t = tex_slice[k];
                let img = &imgs[k];
                let mip_cnt = (t.mips.len() as u32).max(1);
                enqueue_direct_copy(&mut direct_copies, &t.data, mapped.add(offset as usize));
                let regions: Vec<vk::BufferImageCopy> = t
                    .mips
                    .iter()
                    .enumerate()
                    .map(|(lvl, m)| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(offset + m.offset as u64)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: lvl as u32,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: m.width,
                                height: m.height,
                                depth: 1,
                            })
                    })
                    .collect();
                copies.push((img.image, mip_cnt, regions));
                offset += align64(t.data.len() as u64);
            }

            let t_cp = std::time::Instant::now();
            let live = crate::sched::worker_threads_live();
            let cp_workers = if live >= 12 {
                10
            } else if live >= 8 {
                6
            } else {
                2
            };
            // Overlap helper-thread 96 MiB staging memcpy with main-thread RADV command recording!
            let rec_res = parallel_stage_copy_direct_with_concurrent(
                &direct_copies,
                batch_bytes,
                cp_workers,
                || {
                    ring.record_slot(device, slot, |cmd| {
                        let to_dst: Vec<_> = copies
                            .iter()
                            .map(|&(img, mips, _)| {
                                image_barrier_range(
                                    img,
                                    vk::ImageLayout::UNDEFINED,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                                    vk::AccessFlags2::NONE,
                                    vk::PipelineStageFlags2::COPY,
                                    vk::AccessFlags2::TRANSFER_WRITE,
                                    mips,
                                    1,
                                )
                            })
                            .collect();
                        device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                        );
                        for (img, _, regs) in &copies {
                            device.cmd_copy_buffer_to_image(
                                cmd,
                                src_buf,
                                *img,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                regs,
                            );
                        }
                        let to_read: Vec<_> = copies
                            .iter()
                            .map(|&(img, mips, _)| {
                                image_barrier_range(
                                    img,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    vk::PipelineStageFlags2::COPY,
                                    vk::AccessFlags2::TRANSFER_WRITE,
                                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                                    mips,
                                    1,
                                )
                            })
                            .collect();
                        device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                        );
                    })
                },
            );
            rec_res?;
            crate::prof::mark("vk.chunk.stage_copy", t_cp);

            let t_os = std::time::Instant::now();
            ring.submit_recorded_slot(device, queue, slot)?;
            crate::prof::mark("vk.chunk.one_shot", t_os);

            idx = end;
        }
        Ok((imgs, slabs))
    }
}

/// Upload `ClassModelPack` static buffers (reusing resident ReBAR base geometry in-place when
/// `reuse_geo` is `Some`, otherwise allocating with headroom!) + `textures[tex_start..]` using
/// the persistent `StagingRing`.
#[allow(clippy::too_many_arguments)]
unsafe fn upload_models_batched(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    mut ring_opt: Option<&mut StagingRing>,
    pack: &ClassModelPack,
    tex_start: usize,
    reuse_geo: Option<ResidentCharGeo>,
    rt_supported: bool,
) -> Result<(Option<AllocatedCharGeo>, Vec<GpuImage>, Vec<vk::DeviceMemory>), String> {
    unsafe {
        let align64 = |v: u64| (v + 63) & !63;
        let default_mat = GpuModelMaterial::default();
        let base_vb_bytes = as_bytes(&pack.base_vertices);
        let delta_vb_bytes = as_bytes(&pack.vertices);
        let base_ib_bytes = as_bytes(&pack.base_indices);
        let delta_ib_bytes = as_bytes(&pack.indices);
        let base_mat_slice = if pack.base_materials.is_empty() && pack.materials.is_empty() {
            std::slice::from_ref(&default_mat)
        } else {
            pack.base_materials.as_slice()
        };
        let base_mat_bytes = as_bytes(base_mat_slice);
        let delta_mat_bytes = as_bytes(&pack.materials);
        let tex_slice = &pack.textures[tex_start.min(pack.textures.len())..];

        let t_slabs = std::time::Instant::now();
        let mut direct_copies: Vec<DirectCopy> = Vec::with_capacity(16 + tex_slice.len());
        let mut staged_bufs: Vec<(&[u8], vk::Buffer, u64)> = Vec::new();
        let mut total_direct_bytes = 0u64;

        let rt_char_flags = if rt_supported {
            vk::BufferUsageFlags::STORAGE_BUFFER
        } else {
            vk::BufferUsageFlags::empty()
        };
        let new_geo = if let Some(res) = reuse_geo {
            // Ultra-fast in-place ReBAR delta tail update: ZERO realloc, ZERO 50+ MiB base copy!
            if !delta_vb_bytes.is_empty() {
                enqueue_direct_copy(
                    &mut direct_copies,
                    delta_vb_bytes,
                    res.vb_mapped.add(res.base_vb_bytes),
                );
                total_direct_bytes += delta_vb_bytes.len() as u64;
            }
            if !delta_ib_bytes.is_empty() {
                enqueue_direct_copy(
                    &mut direct_copies,
                    delta_ib_bytes,
                    res.ib_mapped.add(res.base_ib_bytes),
                );
                total_direct_bytes += delta_ib_bytes.len() as u64;
            }
            if !delta_mat_bytes.is_empty() {
                enqueue_direct_copy(
                    &mut direct_copies,
                    delta_mat_bytes,
                    res.mat_mapped.add(res.base_mat_bytes),
                );
                total_direct_bytes += delta_mat_bytes.len() as u64;
            }
            None
        } else {
            let has_base = !base_vb_bytes.is_empty() && pack.base_geo_fp != 0;
            let vb_cap_min = if has_base {
                (base_vb_bytes.len() + (delta_vb_bytes.len() * 2).max(16 * 1024 * 1024)) as u64
            } else {
                0
            };
            let ib_cap_min = if has_base {
                (base_ib_bytes.len() + (delta_ib_bytes.len() * 2).max(4 * 1024 * 1024)) as u64
            } else {
                0
            };
            let mat_cap_min = if has_base {
                (base_mat_bytes.len() + (delta_mat_bytes.len() * 2).max(64 * 1024)) as u64
            } else {
                0
            };
            let (char_vb, vb_cap) = alloc_static_buf_split(
                device,
                mem_props,
                base_vb_bytes,
                delta_vb_bytes,
                vb_cap_min,
                vk::BufferUsageFlags::VERTEX_BUFFER | rt_char_flags,
                &mut direct_copies,
                &mut total_direct_bytes,
                &mut staged_bufs,
            )?;
            let (char_ib, ib_cap) = alloc_static_buf_split(
                device,
                mem_props,
                base_ib_bytes,
                delta_ib_bytes,
                ib_cap_min,
                vk::BufferUsageFlags::INDEX_BUFFER | rt_char_flags,
                &mut direct_copies,
                &mut total_direct_bytes,
                &mut staged_bufs,
            )?;
            let (char_mat_buf, mat_cap) = alloc_static_buf_split(
                device,
                mem_props,
                base_mat_bytes,
                delta_mat_bytes,
                mat_cap_min,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                &mut direct_copies,
                &mut total_direct_bytes,
                &mut staged_bufs,
            )?;
            Some(AllocatedCharGeo {
                vb: char_vb,
                vb_cap,
                ib: char_ib,
                ib_cap,
                mat_buf: char_mat_buf,
                mat_cap,
                base_vb_bytes: base_vb_bytes.len(),
                base_ib_bytes: base_ib_bytes.len(),
                base_mat_bytes: std::mem::size_of_val(pack.base_materials.as_slice()),
                base_geo_fp: pack.base_geo_fp,
            })
        };

        let mut total_staging = 0u64;
        for &(d, _, _) in &staged_bufs {
            total_staging += align64(d.len() as u64);
        }
        for t in tex_slice {
            total_staging += align64(t.data.len() as u64);
        }

        if crate::prof::enabled() {
            let ct: usize = tex_slice.iter().map(|t| t.data.len()).sum();
            let (vb_up, ib_up) = if new_geo.is_none() {
                (delta_vb_bytes.len(), delta_ib_bytes.len())
            } else {
                (
                    base_vb_bytes.len() + delta_vb_bytes.len(),
                    base_ib_bytes.len() + delta_ib_bytes.len(),
                )
            };
            eprintln!(
                "[PROF] models staging={:.1}MiB direct_rebar={:.1}MiB reuse_base_geo={} (c_vb={:.1} c_ib={:.1} c_tex={}({:.1}MiB))",
                total_staging as f64 / 1048576.0,
                total_direct_bytes as f64 / 1048576.0,
                new_geo.is_none(),
                vb_up as f64 / 1048576.0,
                ib_up as f64 / 1048576.0,
                tex_slice.len(),
                ct as f64 / 1048576.0,
            );
        }

        // Eliminate the `StagingRing` overflow cliff (> 64/96 MiB on heavy combat/highlight demos!):
        // stream `tex_slice` through the pre-faulted 2-slot `StagingRing` (double-buffered async DMA +
        // overlapped memcpy/command recording, zero cold `vkAllocateMemory`/`ttm_bo_vm_fault` storm!).
        let mut pre_imgs: Option<(Vec<GpuImage>, Vec<vk::DeviceMemory>)> = None;
        if let Some(ref mut ring) = ring_opt {
            if total_staging > ring.slot_size && !tex_slice.is_empty() {
                let refs: Vec<&crate::vtf::DecodedVtf> =
                    tex_slice.iter().map(|a| a.as_ref()).collect();
                let uploaded_tex = upload_textures_chunk_ring(
                    device,
                    mem_props,
                    cmd_pool,
                    queue,
                    ring,
                    &refs,
                    "char_tail_ring",
                )?;
                for t in tex_slice {
                    total_staging = total_staging.saturating_sub(align64(t.data.len() as u64));
                }
                pre_imgs = Some(uploaded_tex);
            }
        }

        // Fast zero-staging path when ALL textures were already streamed and static buffers live in ReBAR!
        if total_staging == 0 {
            crate::prof::mark("vk.up.create_and_bind_slabs", t_slabs);
            let t_memcpy = std::time::Instant::now();
            if !direct_copies.is_empty() {
                parallel_stage_copy_direct(&direct_copies, total_direct_bytes);
            }
            crate::prof::mark("vk.up.parallel_stage_copy", t_memcpy);
            let (imgs, slabs) = pre_imgs.unwrap_or_default();
            return Ok((new_geo, imgs, slabs));
        }

        let t_stage_alloc = std::time::Instant::now();
        let use_ring_slot = if let Some(ref mut ring) = ring_opt {
            if total_staging <= ring.slot_size {
                Some(ring.acquire_slot(device)?)
            } else {
                None
            }
        } else {
            None
        };
        let owned_staging = if use_ring_slot.is_none() {
            Some(create_staging_buffer(device, mem_props, total_staging)?.0)
        } else {
            None
        };
        let (staging_buffer, staging_mapped) = if let Some(slot) = use_ring_slot {
            let r = ring_opt.as_ref().unwrap();
            (r.bufs[slot].buffer, r.bufs[slot].mapped)
        } else {
            let s = owned_staging.as_ref().unwrap();
            (s.buffer, s.mapped)
        };
        crate::prof::mark("vk.up.alloc_staging", t_stage_alloc);

        let mut offset = 0u64;
        let mut buf_copies: Vec<(vk::Buffer, vk::BufferCopy)> = Vec::with_capacity(staged_bufs.len());
        for (data, dst_buf, dst_off) in staged_bufs {
            enqueue_direct_copy(&mut direct_copies, data, staging_mapped.add(offset as usize));
            buf_copies.push((
                dst_buf,
                vk::BufferCopy {
                    src_offset: offset,
                    dst_offset: dst_off,
                    size: data.len() as u64,
                },
            ));
            offset += align64(data.len() as u64);
        }

        let mut copies: Vec<(vk::Image, u32, Vec<vk::BufferImageCopy>)> =
            Vec::with_capacity(if pre_imgs.is_some() { 0 } else { tex_slice.len() });
        let (imgs, slabs) = if let Some(pair) = pre_imgs {
            pair
        } else {
            let mut pending = Vec::with_capacity(tex_slice.len());
            for t in tex_slice {
                let vk_fmt = gpu_tex_vk_format(t.format);
                let mip_cnt = (t.mips.len() as u32).max(1);
                pending.push(create_unbound_image_2d(
                    device, t.width, t.height, mip_cnt, vk_fmt,
                )?);
            }
            let (imgs, slabs) = bind_images_in_slabs(device, mem_props, pending)?;
            for (t, img) in tex_slice.iter().zip(imgs.iter()) {
                let mip_cnt = (t.mips.len() as u32).max(1);
                enqueue_direct_copy(&mut direct_copies, &t.data, staging_mapped.add(offset as usize));
                let regions: Vec<vk::BufferImageCopy> = t
                    .mips
                    .iter()
                    .enumerate()
                    .map(|(lvl, m)| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(offset + m.offset as u64)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: lvl as u32,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: m.width,
                                height: m.height,
                                depth: 1,
                            })
                    })
                    .collect();
                copies.push((img.image, mip_cnt, regions));
                offset += align64(t.data.len() as u64);
            }
            (imgs, slabs)
        };

        crate::prof::mark("vk.up.create_and_bind_slabs", t_slabs);
        let t_memcpy = std::time::Instant::now();

        let record_mods = |cmd: vk::CommandBuffer| {
            for &(dst_buf, reg) in &buf_copies {
                device.cmd_copy_buffer(cmd, staging_buffer, dst_buf, std::slice::from_ref(&reg));
            }
            let to_dst: Vec<_> = copies
                .iter()
                .map(|&(img, mips, _)| {
                    image_barrier_range(
                        img,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags2::TOP_OF_PIPE,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        mips,
                        1,
                    )
                })
                .collect();
            if !to_dst.is_empty() {
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                );
            }
            for (img, _, regs) in &copies {
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging_buffer,
                    *img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    regs,
                );
            }
            let to_read: Vec<_> = copies
                .iter()
                .map(|&(img, mips, _)| {
                    image_barrier_range(
                        img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        mips,
                        1,
                    )
                })
                .collect();
            if !to_read.is_empty() {
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                );
            }
        };

        if let Some(slot) = use_ring_slot {
            let ring = ring_opt.unwrap();
            let live = crate::sched::worker_threads_live();
            let cap = if live >= 12 {
                10
            } else if live >= 8 {
                6
            } else {
                4
            };
            // Overlap ReBAR + staging memcpy on helper threads with RADV command recording!
            let rec_res = parallel_stage_copy_direct_with_concurrent(
                &direct_copies,
                total_staging + total_direct_bytes,
                cap,
                || ring.record_slot(device, slot, record_mods),
            );
            rec_res?;
            crate::prof::mark("vk.up.parallel_stage_copy", t_memcpy);
            let t_oneshot = std::time::Instant::now();
            ring.submit_recorded_slot(device, queue, slot)?;
            crate::prof::mark("vk.up.one_shot_gpu_copy", t_oneshot);
        } else {
            parallel_stage_copy_direct(&direct_copies, total_staging + total_direct_bytes);
            crate::prof::mark("vk.up.parallel_stage_copy", t_memcpy);
            let t_oneshot = std::time::Instant::now();
            one_shot(device, cmd_pool, queue, record_mods)?;
            if let Some(ref st) = owned_staging {
                destroy_buffer(device, st);
            }
            crate::prof::mark("vk.up.one_shot_gpu_copy", t_oneshot);
        }

        Ok((new_geo, imgs, slabs))
    }
}

unsafe fn create_sampled_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    format: vk::Format,
) -> Result<GpuImage, String> {
    unsafe { create_sampled_image_mips(device, mem_props, width, height, 1, format) }
}

unsafe fn create_sampled_image_mips(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    mip_levels: u32,
    format: vk::Format,
) -> Result<GpuImage, String> {
    unsafe {
        let mips = mip_levels.max(1);
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(mips)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("create_image {width}x{height} mips={mips} {format:?}: {e}"))?;
        let req = device.get_image_memory_requirements(img);
        let mem_type =
            find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("alloc image mem: {e}"))?;
        device.bind_image_memory(img, memory, 0).map_err(|e| e.to_string())?;
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: mips,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
            .map_err(|e| format!("image view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

unsafe fn create_shadow_pipeline(
    device: &ash::Device,
    char_desc_layout: vk::DescriptorSetLayout,
    depth_format: vk::Format,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/shadow.vert.spv")),
        )?;
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<ShadowPush>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&char_desc_layout))
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("shadow pipe layout: {e}"))?;

        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<ModelVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 5,
                binding: 0,
                format: vk::Format::R8G8B8A8_UINT,
                offset: 40,
            },
            vk::VertexInputAttributeDescription {
                location: 6,
                binding: 0,
                format: vk::Format::R8G8B8A8_UNORM,
                offset: 44,
            },
        ];

        let stages = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main")];
        let vi = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&attrs);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        let blend = vk::PipelineColorBlendStateCreateInfo::default();
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().depth_attachment_format(depth_format);

        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rast)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&blend)
            .dynamic_state(&dyn_info)
            .layout(layout)
            .push_next(&mut rendering)];

        let pipes = device
            .create_graphics_pipelines(active_pipeline_cache(), &info, None)
            .map_err(|(_, e)| format!("create_shadow_pipeline: {e}"))?;
        device.destroy_shader_module(vert, None);
        Ok((layout, pipes[0]))
    }
}

unsafe fn create_world_pipelines(
    device: &ash::Device,
    desc_layout: vk::DescriptorSetLayout,
    shadow_desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<
    (
        vk::PipelineLayout,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
    ),
    String,
> {
    unsafe {
        let vert_static = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_static.vert.spv")),
        )?;
        let vert_sub = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world.vert.spv")),
        )?;
        let frag_opaque = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_opaque.frag.spv")),
        )?;
        let frag_brush_fast = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_brush_fast.frag.spv")),
        )?;
        let frag_nocull = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_nocull.frag.spv")),
        )?;
        let frag = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world.frag.spv")),
        )?;

        let set_layouts = [desc_layout, shadow_desc_layout];
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<WorldPush>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("world pipe layout: {e}"))?;

        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<WorldVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 12,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 24,
            },
            vk::VertexInputAttributeDescription {
                location: 3,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 32,
            },
            vk::VertexInputAttributeDescription {
                location: 4,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 40,
            },
            vk::VertexInputAttributeDescription {
                location: 5,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 52,
            },
            vk::VertexInputAttributeDescription {
                location: 6,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 56,
            },
            vk::VertexInputAttributeDescription {
                location: 7,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 60,
            },
        ];

        // Pure solid opaque static world pass: zero `discard` (full Early-Z + Hi-Z), backface culling, identity model!
        let opaque_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert_static,
            Some(frag_opaque),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            true,
            vk::CullModeFlags::BACK,
            vk::FrontFace::CLOCKWISE,
            BlendMode::None,
        )?;
        // Specialized dead-branch-free pure lightmapped brush pass (high Wave64 occupancy!)
        let brush_fast_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert_static,
            Some(frag_brush_fast),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            true,
            vk::CullModeFlags::BACK,
            vk::FrontFace::CLOCKWISE,
            BlendMode::None,
        )?;
        // Double-sided `$nocull` & `$alphatest` static pass: specialized dead-branch-free `WORLD_NOCULL`!
        let nocull_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert_static,
            Some(frag_nocull),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            true,
            vk::CullModeFlags::NONE,
            vk::FrontFace::CLOCKWISE,
            BlendMode::None,
        )?;
        // Translucent, overlay, & water static pass: depth-tested against opaque world, NO depth write, alpha blend!
        let translucent_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert_static,
            Some(frag),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::Alpha,
        )?;
        // Moving brush submodels (`func_door`, `func_tracktrain`, etc.): use `world.vert` with `pc.model`!
        let sub_opaque_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert_sub,
            Some(frag_opaque),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            true,
            vk::CullModeFlags::BACK,
            vk::FrontFace::CLOCKWISE,
            BlendMode::None,
        )?;
        let sub_nocull_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert_sub,
            Some(frag_nocull),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            true,
            vk::CullModeFlags::NONE,
            vk::FrontFace::CLOCKWISE,
            BlendMode::None,
        )?;
        let sub_translucent_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert_sub,
            Some(frag),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::Alpha,
        )?;
        device.destroy_shader_module(vert_static, None);
        device.destroy_shader_module(vert_sub, None);
        device.destroy_shader_module(frag_opaque, None);
        device.destroy_shader_module(frag_brush_fast, None);
        device.destroy_shader_module(frag_nocull, None);
        device.destroy_shader_module(frag, None);
        Ok((
            layout,
            opaque_pipe,
            brush_fast_pipe,
            nocull_pipe,
            translucent_pipe,
            sub_opaque_pipe,
            sub_nocull_pipe,
            sub_translucent_pipe,
        ))
    }
}

unsafe fn create_world_custom_pipelines(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<
    (
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
    ),
    String,
> {
    unsafe {
        let vert_static = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_static.vert.spv")),
        )?;
        let vert_sub = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world.vert.spv")),
        )?;
        let frag_opaque = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_custom_opaque.frag.spv")),
        )?;
        let frag_brush_fast = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_custom_brush_fast.frag.spv")),
        )?;
        let frag_nocull = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_custom_nocull.frag.spv")),
        )?;
        let frag = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_custom.frag.spv")),
        )?;
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<WorldVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
            vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 12 },
            vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 24 },
            vk::VertexInputAttributeDescription { location: 3, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 32 },
            vk::VertexInputAttributeDescription { location: 4, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 40 },
            vk::VertexInputAttributeDescription { location: 5, binding: 0, format: vk::Format::R32_UINT, offset: 52 },
            vk::VertexInputAttributeDescription { location: 6, binding: 0, format: vk::Format::R32_UINT, offset: 56 },
            vk::VertexInputAttributeDescription { location: 7, binding: 0, format: vk::Format::R32_UINT, offset: 60 },
        ];
        let opaque_pipe = build_graphics_pipeline_ex(device, layout, vert_static, Some(frag_opaque), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let brush_fast_pipe = build_graphics_pipeline_ex(device, layout, vert_static, Some(frag_brush_fast), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let nocull_pipe = build_graphics_pipeline_ex(device, layout, vert_static, Some(frag_nocull), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let translucent_pipe = build_graphics_pipeline_ex(device, layout, vert_static, Some(frag), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, false, vk::CullModeFlags::NONE, vk::FrontFace::COUNTER_CLOCKWISE, BlendMode::Alpha)?;
        let sub_opaque_pipe = build_graphics_pipeline_ex(device, layout, vert_sub, Some(frag_opaque), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let sub_nocull_pipe = build_graphics_pipeline_ex(device, layout, vert_sub, Some(frag_nocull), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let sub_translucent_pipe = build_graphics_pipeline_ex(device, layout, vert_sub, Some(frag), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, false, vk::CullModeFlags::NONE, vk::FrontFace::COUNTER_CLOCKWISE, BlendMode::Alpha)?;
        device.destroy_shader_module(vert_static, None);
        device.destroy_shader_module(vert_sub, None);
        device.destroy_shader_module(frag_opaque, None);
        device.destroy_shader_module(frag_brush_fast, None);
        device.destroy_shader_module(frag_nocull, None);
        device.destroy_shader_module(frag, None);
        Ok((opaque_pipe, brush_fast_pipe, nocull_pipe, translucent_pipe, sub_opaque_pipe, sub_nocull_pipe, sub_translucent_pipe))
    }
}

unsafe fn create_sky_bg_pipeline(
    device: &ash::Device,
    desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/sky_bg.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/sky.frag.spv")))?;
        let frag_custom = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/sky_custom.frag.spv")))?;
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<SkyBgPush>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&desc_layout))
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("sky bg layout: {e}"))?;
        // Depth-test `EQUAL 0.0` (Reverse-Z far plane) so Hi-Z skips 60-100% of sky overdraw!
        let pipe = build_graphics_pipeline_depth_op(
            device,
            layout,
            vert,
            Some(frag),
            &[],
            &[],
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            false,
            vk::CompareOp::EQUAL,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::None,
        )?;
        let custom_pipe = build_graphics_pipeline_depth_op(
            device,
            layout,
            vert,
            Some(frag_custom),
            &[],
            &[],
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            false,
            vk::CompareOp::EQUAL,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::None,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        device.destroy_shader_module(frag_custom, None);
        Ok((layout, pipe, custom_pipe))
    }
}

unsafe fn create_model_pipelines(
    device: &ash::Device,
    world_desc_layout: vk::DescriptorSetLayout,
    char_desc_layout: vk::DescriptorSetLayout,
    shadow_desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
    with_cloak: bool,
    is_portrait: bool,
) -> Result<
    (
        vk::PipelineLayout,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        Option<vk::Pipeline>,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
    ),
    String,
> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/model.vert.spv")))?;
        let frag_opaque = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_opaque.frag.spv")),
        )?;
        let frag_fast = load_shader_module(
            device,
            if is_portrait {
                include_bytes!(concat!(env!("OUT_DIR"), "/model_portrait_fast.frag.spv"))
            } else {
                include_bytes!(concat!(env!("OUT_DIR"), "/model_fast_opaque.frag.spv"))
            },
        )?;
        let frag_vm_fast = if !is_portrait {
            Some(load_shader_module(
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/model_vm_fast.frag.spv")),
            )?)
        } else {
            None
        };
        let frag_nocull = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_nocull.frag.spv")),
        )?;
        let frag_cloak = if with_cloak {
            Some(load_shader_module(
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/model_cloak.frag.spv")),
            )?)
        } else {
            None
        };
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/model.frag.spv")))?;
        let set_layouts = [world_desc_layout, char_desc_layout, shadow_desc_layout];
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: size_of::<ModelPush>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("model pipe layout: {e}"))?;
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<ModelVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 12,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 24,
            },
            vk::VertexInputAttributeDescription {
                location: 3,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 32,
            },
            vk::VertexInputAttributeDescription {
                location: 4,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 36,
            },
            vk::VertexInputAttributeDescription {
                location: 5,
                binding: 0,
                format: vk::Format::R8G8B8A8_UINT,
                offset: 40,
            },
            vk::VertexInputAttributeDescription {
                location: 6,
                binding: 0,
                format: vk::Format::R8G8B8A8_UNORM,
                offset: 44,
            },
        ];
        // Pure solid opaque models: zero `discard` (full Early-Z) + hardware backface culling!
        let opaque_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(frag_opaque),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            true,
            vk::CullModeFlags::BACK,
            vk::FrontFace::CLOCKWISE,
            BlendMode::None,
        )?;
        // Specialized dead-branch-free opaque standard character/weapon pass (`MODEL_FAST`)
        let fast_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(frag_fast),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            true,
            vk::CullModeFlags::BACK,
            vk::FrontFace::CLOCKWISE,
            BlendMode::None,
        )?;
        // Dedicated Viewmodel fast pass (zero player-shadow PCF code/VGPRs!)
        let vm_fast_pipe = if let Some(fvm) = frag_vm_fast {
            build_graphics_pipeline_ex(
                device,
                layout,
                vert,
                Some(fvm),
                &binding,
                &attrs,
                color_format,
                vk::Format::D32_SFLOAT,
                samples,
                true,
                true,
                vk::CullModeFlags::BACK,
                vk::FrontFace::CLOCKWISE,
                BlendMode::None,
            )?
        } else {
            vk::Pipeline::null()
        };
        // Double-sided `$nocull` & `$alphatest` opaque models (specialized `MODEL_NOCULL`)
        let nocull_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(frag_nocull),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            true,
            vk::CullModeFlags::NONE,
            vk::FrontFace::CLOCKWISE,
            BlendMode::None,
        )?;
        // Valve TF2 Spy Cloak (`cloak_blended_pass_ps2x.fxc`): depth-writing opaque refraction pass!
        let cloak_pipe = if let Some(fc) = frag_cloak {
            Some(build_graphics_pipeline_ex(
                device,
                layout,
                vert,
                Some(fc),
                &binding,
                &attrs,
                color_format,
                vk::Format::D32_SFLOAT,
                samples,
                true,
                true,
                vk::CullModeFlags::BACK,
                vk::FrontFace::CLOCKWISE,
                BlendMode::None,
            )?)
        } else {
            None
        };
        let translucent_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(frag),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::CLOCKWISE,
            BlendMode::Alpha,
        )?;
        let additive_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(frag),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::CLOCKWISE,
            BlendMode::Additive,
        )?;
        let mod2x_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(frag),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::CLOCKWISE,
            BlendMode::Mod2x,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag_opaque, None);
        device.destroy_shader_module(frag_fast, None);
        if let Some(fvm) = frag_vm_fast {
            device.destroy_shader_module(fvm, None);
        }
        device.destroy_shader_module(frag_nocull, None);
        if let Some(fc) = frag_cloak {
            device.destroy_shader_module(fc, None);
        }
        device.destroy_shader_module(frag, None);
        Ok((
            layout,
            opaque_pipe,
            fast_pipe,
            vm_fast_pipe,
            nocull_pipe,
            cloak_pipe,
            translucent_pipe,
            additive_pipe,
            mod2x_pipe,
        ))
    }
}

unsafe fn create_model_custom_pipelines(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<
    (
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
        vk::Pipeline,
    ),
    String,
> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/model.vert.spv")))?;
        let frag_opaque = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_custom_opaque.frag.spv")),
        )?;
        let frag_fast = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_custom_fast_opaque.frag.spv")),
        )?;
        let frag_vm_fast = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_custom_vm_fast.frag.spv")),
        )?;
        let frag_nocull = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_custom_nocull.frag.spv")),
        )?;
        let frag_cloak = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_custom_cloak.frag.spv")),
        )?;
        let frag = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_custom.frag.spv")),
        )?;
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<ModelVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
            vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 12 },
            vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 24 },
            vk::VertexInputAttributeDescription { location: 3, binding: 0, format: vk::Format::R32_UINT, offset: 32 },
            vk::VertexInputAttributeDescription { location: 4, binding: 0, format: vk::Format::R32_UINT, offset: 36 },
            vk::VertexInputAttributeDescription { location: 5, binding: 0, format: vk::Format::R8G8B8A8_UINT, offset: 40 },
            vk::VertexInputAttributeDescription { location: 6, binding: 0, format: vk::Format::R8G8B8A8_UNORM, offset: 44 },
        ];
        let opaque_pipe = build_graphics_pipeline_ex(device, layout, vert, Some(frag_opaque), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let fast_pipe = build_graphics_pipeline_ex(device, layout, vert, Some(frag_fast), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let vm_fast_pipe = build_graphics_pipeline_ex(device, layout, vert, Some(frag_vm_fast), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let nocull_pipe = build_graphics_pipeline_ex(device, layout, vert, Some(frag_nocull), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let cloak_pipe = build_graphics_pipeline_ex(device, layout, vert, Some(frag_cloak), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let translucent_pipe = build_graphics_pipeline_ex(device, layout, vert, Some(frag), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, false, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::Alpha)?;
        let additive_pipe = build_graphics_pipeline_ex(device, layout, vert, Some(frag), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, false, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::Additive)?;
        let mod2x_pipe = build_graphics_pipeline_ex(device, layout, vert, Some(frag), &binding, &attrs, color_format, vk::Format::D32_SFLOAT, samples, true, false, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::Mod2x)?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag_opaque, None);
        device.destroy_shader_module(frag_fast, None);
        device.destroy_shader_module(frag_vm_fast, None);
        device.destroy_shader_module(frag_nocull, None);
        device.destroy_shader_module(frag_cloak, None);
        device.destroy_shader_module(frag, None);
        Ok((opaque_pipe, fast_pipe, vm_fast_pipe, nocull_pipe, cloak_pipe, translucent_pipe, additive_pipe, mod2x_pipe))
    }
}

unsafe fn create_rt_graphics_pipelines(
    device: &ash::Device,
    world_desc_layout: vk::DescriptorSetLayout,
    char_desc_layout: vk::DescriptorSetLayout,
    shadow_desc_layout: vk::DescriptorSetLayout,
    rt_desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<RtGraphicsPipelines, String> {
    unsafe {
        // World RT pipeline layout: Set 0 = world, Set 1 = shadow, Set 2 = RT, Set 3 = char
        let w_set_layouts = [
            world_desc_layout,
            shadow_desc_layout,
            rt_desc_layout,
            char_desc_layout,
        ];
        let w_push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<WorldPush>() as u32,
        }];
        let world_pipe_layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&w_set_layouts)
                    .push_constant_ranges(&w_push),
                None,
            )
            .map_err(|e| format!("world rt pipe layout: {e}"))?;

        let w_vert_static = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_static.vert.spv")),
        )?;
        let w_vert_sub = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world.vert.spv")),
        )?;
        let w_frag_opaque = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_rt_opaque.frag.spv")),
        )?;
        let w_frag_nocull = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_rt_nocull.frag.spv")),
        )?;
        let w_frag = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/world_rt.frag.spv")),
        )?;
        let w_binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<WorldVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let w_attrs = [
            vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
            vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 12 },
            vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 24 },
            vk::VertexInputAttributeDescription { location: 3, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 32 },
            vk::VertexInputAttributeDescription { location: 4, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 40 },
            vk::VertexInputAttributeDescription { location: 5, binding: 0, format: vk::Format::R32_UINT, offset: 52 },
            vk::VertexInputAttributeDescription { location: 6, binding: 0, format: vk::Format::R32_UINT, offset: 56 },
            vk::VertexInputAttributeDescription { location: 7, binding: 0, format: vk::Format::R32_UINT, offset: 60 },
        ];
        let world_opaque = build_graphics_pipeline_ex(device, world_pipe_layout, w_vert_static, Some(w_frag_opaque), &w_binding, &w_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let world_nocull = build_graphics_pipeline_ex(device, world_pipe_layout, w_vert_static, Some(w_frag_nocull), &w_binding, &w_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let world_translucent = build_graphics_pipeline_ex(device, world_pipe_layout, w_vert_static, Some(w_frag), &w_binding, &w_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, false, vk::CullModeFlags::NONE, vk::FrontFace::COUNTER_CLOCKWISE, BlendMode::Alpha)?;
        let world_sub_opaque = build_graphics_pipeline_ex(device, world_pipe_layout, w_vert_sub, Some(w_frag_opaque), &w_binding, &w_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let world_sub_nocull = build_graphics_pipeline_ex(device, world_pipe_layout, w_vert_sub, Some(w_frag_nocull), &w_binding, &w_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let world_sub_translucent = build_graphics_pipeline_ex(device, world_pipe_layout, w_vert_sub, Some(w_frag), &w_binding, &w_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, false, vk::CullModeFlags::NONE, vk::FrontFace::COUNTER_CLOCKWISE, BlendMode::Alpha)?;
        device.destroy_shader_module(w_vert_static, None);
        device.destroy_shader_module(w_vert_sub, None);
        device.destroy_shader_module(w_frag_opaque, None);
        device.destroy_shader_module(w_frag_nocull, None);
        device.destroy_shader_module(w_frag, None);

        // Model RT pipeline layout: Set 0 = world, Set 1 = char, Set 2 = shadow, Set 3 = RT
        let m_set_layouts = [
            world_desc_layout,
            char_desc_layout,
            shadow_desc_layout,
            rt_desc_layout,
        ];
        let m_push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: size_of::<ModelPush>() as u32,
        }];
        let model_pipe_layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&m_set_layouts)
                    .push_constant_ranges(&m_push),
                None,
            )
            .map_err(|e| format!("model rt pipe layout: {e}"))?;

        let m_vert = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model.vert.spv")),
        )?;
        let m_frag_opaque = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_rt_opaque.frag.spv")),
        )?;
        let m_frag_nocull = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_rt_nocull.frag.spv")),
        )?;
        let m_frag_cloak = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_rt_cloak.frag.spv")),
        )?;
        let m_frag = load_shader_module(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/model_rt.frag.spv")),
        )?;
        let m_binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<ModelVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let m_attrs = [
            vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
            vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 12 },
            vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 24 },
            vk::VertexInputAttributeDescription { location: 3, binding: 0, format: vk::Format::R32_UINT, offset: 32 },
            vk::VertexInputAttributeDescription { location: 4, binding: 0, format: vk::Format::R32_UINT, offset: 36 },
            vk::VertexInputAttributeDescription { location: 5, binding: 0, format: vk::Format::R8G8B8A8_UINT, offset: 40 },
            vk::VertexInputAttributeDescription { location: 6, binding: 0, format: vk::Format::R8G8B8A8_UNORM, offset: 44 },
        ];
        let model_opaque = build_graphics_pipeline_ex(device, model_pipe_layout, m_vert, Some(m_frag_opaque), &m_binding, &m_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let model_nocull = build_graphics_pipeline_ex(device, model_pipe_layout, m_vert, Some(m_frag_nocull), &m_binding, &m_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let model_cloak = build_graphics_pipeline_ex(device, model_pipe_layout, m_vert, Some(m_frag_cloak), &m_binding, &m_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, true, vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE, BlendMode::None)?;
        let model_translucent = build_graphics_pipeline_ex(device, model_pipe_layout, m_vert, Some(m_frag), &m_binding, &m_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, false, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::Alpha)?;
        let model_additive = build_graphics_pipeline_ex(device, model_pipe_layout, m_vert, Some(m_frag), &m_binding, &m_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, false, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::Additive)?;
        let model_mod2x = build_graphics_pipeline_ex(device, model_pipe_layout, m_vert, Some(m_frag), &m_binding, &m_attrs, color_format, vk::Format::D32_SFLOAT, samples, true, false, vk::CullModeFlags::NONE, vk::FrontFace::CLOCKWISE, BlendMode::Mod2x)?;
        device.destroy_shader_module(m_vert, None);
        device.destroy_shader_module(m_frag_opaque, None);
        device.destroy_shader_module(m_frag_nocull, None);
        device.destroy_shader_module(m_frag_cloak, None);
        device.destroy_shader_module(m_frag, None);

        Ok(RtGraphicsPipelines {
            world_pipe_layout,
            world_opaque,
            world_nocull,
            world_translucent,
            world_sub_opaque,
            world_sub_nocull,
            world_sub_translucent,
            model_pipe_layout,
            model_opaque,
            model_nocull,
            model_cloak,
            model_translucent,
            model_additive,
            model_mod2x,
        })
    }
}

unsafe fn create_fx_pipeline(
    device: &ash::Device,
    world_desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/fx.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/fx.frag.spv")))?;
        let frag_custom = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/fx_custom.frag.spv")))?;
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&world_desc_layout)),
                None,
            )
            .map_err(|e| format!("fx pipe layout: {e}"))?;
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<FxVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 12,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 20,
            },
            vk::VertexInputAttributeDescription {
                location: 3,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 28,
            },
            vk::VertexInputAttributeDescription {
                location: 4,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 44,
            },
            vk::VertexInputAttributeDescription {
                location: 5,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 60,
            },
        ];
        // Depth-tested against world/characters, NO depth write, Premultiplied blend (handles BOTH additive glow + smoke!)
        let pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(frag),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::Premultiplied,
        )?;
        let custom_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(frag_custom),
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::Premultiplied,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        device.destroy_shader_module(frag_custom, None);
        Ok((layout, pipe, custom_pipe))
    }
}

unsafe fn create_entity_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/entity.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/entity.frag.spv")))?;

        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<PushConstants>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("entity pipe layout: {e}"))?;

        let bindings = [
            vk::VertexInputBindingDescription {
                binding: 0,
                stride: size_of::<BoxVertex>() as u32,
                input_rate: vk::VertexInputRate::VERTEX,
            },
            vk::VertexInputBindingDescription {
                binding: 1,
                stride: size_of::<EntityInstance>() as u32,
                input_rate: vk::VertexInputRate::INSTANCE,
            },
        ];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 12,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 1,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 3,
                binding: 1,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 16,
            },
            vk::VertexInputAttributeDescription {
                location: 4,
                binding: 1,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 32,
            },
        ];

        let pipe = build_graphics_pipeline(
            device,
            layout,
            vert,
            frag,
            &bindings,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            BlendMode::None,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, pipe))
    }
}

unsafe fn create_hud_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/hud.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/hud.frag.spv")))?;

        let layout = device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            .map_err(|e| format!("hud pipe layout: {e}"))?;

        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<HudVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 8,
            },
        ];

        let pipe = build_graphics_pipeline(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            BlendMode::Alpha,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, pipe))
    }
}

unsafe fn create_egui_pipeline(
    device: &ash::Device,
    desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/egui.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/egui.frag.spv")))?;

        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<[f32; 2]>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&desc_layout))
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("egui pipe layout: {e}"))?;

        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<EguiGpuVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 8,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R8G8B8A8_UNORM,
                offset: 16,
            },
        ];

        let pipe = build_graphics_pipeline(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            BlendMode::Premultiplied,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, pipe))
    }
}

unsafe fn create_vgui_pipelines(
    device: &ash::Device,
    desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/vgui.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/vgui.frag.spv")))?;

        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: 16,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&desc_layout))
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("vgui pipe layout: {e}"))?;

        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<VguiGpuVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 8,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R8G8B8A8_UNORM,
                offset: 16,
            },
        ];

        let alpha = build_graphics_pipeline(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            BlendMode::Premultiplied,
        )?;
        let additive = build_graphics_pipeline(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            BlendMode::Additive,
        )?;
        let multiply = build_graphics_pipeline(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            BlendMode::Multiply,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, alpha, additive, multiply))
    }
}

fn egui_image_to_rgba(img: &egui::ImageData) -> (u32, u32, Vec<u8>) {
    match img {
        egui::ImageData::Color(c) => {
            let pixels = c.pixels();
            let mut out = Vec::with_capacity(pixels.len() * 4);
            for p in pixels {
                out.extend_from_slice(&p.to_array());
            }
            let sz = c.resolution();
            (sz[0] as u32, sz[1] as u32, out)
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn upload_image_full(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    image: vk::Image,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), String> {
    unsafe {
        let staging = create_buffer(
            device,
            mem_props,
            rgba.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        )?;
        std::ptr::copy_nonoverlapping(rgba.as_ptr(), staging.mapped, rgba.len());
        one_shot(device, cmd_pool, queue, |cmd| {
            let to_dst = [image_barrier(
                image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
            )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
            );
            let reg = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &reg,
            );
            let to_read = [image_barrier(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_read),
            );
        })?;
        destroy_buffer(device, &staging);
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum BlendMode {
    None,
    Alpha,
    Premultiplied,
    Additive,
    Mod2x,
    Multiply,
}

#[allow(clippy::too_many_arguments)]
unsafe fn build_graphics_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    bindings: &[vk::VertexInputBindingDescription],
    attrs: &[vk::VertexInputAttributeDescription],
    color_format: vk::Format,
    depth_format: vk::Format,
    samples: vk::SampleCountFlags,
    depth_test: bool,
    blend_mode: BlendMode,
) -> Result<vk::Pipeline, String> {
    unsafe {
        build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            Some(frag),
            bindings,
            attrs,
            color_format,
            depth_format,
            samples,
            depth_test,
            depth_test,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            blend_mode,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn build_graphics_pipeline_ex(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: Option<vk::ShaderModule>,
    bindings: &[vk::VertexInputBindingDescription],
    attrs: &[vk::VertexInputAttributeDescription],
    color_format: vk::Format,
    depth_format: vk::Format,
    samples: vk::SampleCountFlags,
    depth_test: bool,
    depth_write: bool,
    cull_mode: vk::CullModeFlags,
    front_face: vk::FrontFace,
    blend_mode: BlendMode,
) -> Result<vk::Pipeline, String> {
    unsafe {
        build_graphics_pipeline_depth_op(
            device,
            layout,
            vert,
            frag,
            bindings,
            attrs,
            color_format,
            depth_format,
            samples,
            depth_test,
            depth_write,
            vk::CompareOp::GREATER_OR_EQUAL, // Reverse-Z!
            cull_mode,
            front_face,
            blend_mode,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn build_graphics_pipeline_depth_op(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: Option<vk::ShaderModule>,
    bindings: &[vk::VertexInputBindingDescription],
    attrs: &[vk::VertexInputAttributeDescription],
    color_format: vk::Format,
    depth_format: vk::Format,
    samples: vk::SampleCountFlags,
    depth_test: bool,
    depth_write: bool,
    depth_compare_op: vk::CompareOp,
    cull_mode: vk::CullModeFlags,
    front_face: vk::FrontFace,
    blend_mode: BlendMode,
) -> Result<vk::Pipeline, String> {
    unsafe {
        let mut stage_arr = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default(),
        ];
        let stage_count = if let Some(f) = frag {
            stage_arr[1] = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(f)
                .name(c"main");
            2
        } else {
            1
        };
        let stages = &stage_arr[..stage_count];

        let vi = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(bindings)
            .vertex_attribute_descriptions(attrs);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(cull_mode)
            .front_face(front_face)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(samples);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth_test)
            .depth_write_enable(depth_write)
            .depth_compare_op(depth_compare_op);

        let blend_att = [match blend_mode {
            BlendMode::None => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            BlendMode::Alpha => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            BlendMode::Premultiplied => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_DST_ALPHA)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            BlendMode::Additive => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ZERO)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            BlendMode::Mod2x => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::DST_COLOR)
                .dst_color_blend_factor(vk::BlendFactor::SRC_COLOR)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ZERO)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            BlendMode::Multiply => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::DST_COLOR)
                .dst_color_blend_factor(vk::BlendFactor::ZERO)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ZERO)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
        }];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);

        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let color_fmts = [color_format];
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_fmts)
            .depth_attachment_format(depth_format);

        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rast)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&blend)
            .dynamic_state(&dyn_info)
            .layout(layout)
            .push_next(&mut rendering)];

        let pipes = device
            .create_graphics_pipelines(active_pipeline_cache(), &info, None)
            .map_err(|(_, e)| format!("create_graphics_pipelines: {e}"))?;
        Ok(pipes[0])
    }
}

unsafe fn load_shader_module(device: &ash::Device, spv_bytes: &[u8]) -> Result<vk::ShaderModule, String> {
    let mut words = Vec::with_capacity(spv_bytes.len() / 4);
    for chunk in spv_bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes(chunk.try_into().unwrap()));
    }
    unsafe {
        device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(|e| format!("shader module: {e}"))
    }
}

unsafe fn create_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    props: vk::MemoryPropertyFlags,
    map: bool,
) -> Result<GpuBuffer, String> {
    unsafe {
        let size = size.max(16);
        let buffer = device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(|e| format!("create_buffer: {e}"))?;
        let req = device.get_buffer_memory_requirements(buffer);
        let mem_type = find_mem_type_sized(mem_props, req.memory_type_bits, props, req.size)?;
        let need_bda = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        if need_bda {
            alloc_info = alloc_info.push_next(&mut alloc_flags);
        }
        let memory = device
            .allocate_memory(&alloc_info, None)
            .map_err(|e| format!("alloc buffer: {e}"))?;
        device.bind_buffer_memory(buffer, memory, 0).map_err(|e| e.to_string())?;
        let mapped = if map {
            device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("map buffer: {e}"))? as *mut u8
        } else {
            std::ptr::null_mut()
        };
        Ok(GpuBuffer {
            buffer,
            memory,
            mapped,
        })
    }
}

unsafe fn one_shot<F: FnOnce(vk::CommandBuffer)>(
    device: &ash::Device,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    record: F,
) -> Result<(), String> {
    unsafe {
        let cmd = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .map_err(|e| format!("one_shot alloc: {e}"))?[0];
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| e.to_string())?;
        record(cmd);
        device.end_command_buffer(cmd).map_err(|e| e.to_string())?;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| e.to_string())?;
        device.queue_submit(queue, &submit, fence).map_err(|e| e.to_string())?;
        device
            .wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX)
            .map_err(|e| e.to_string())?;
        device.destroy_fence(fence, None);
        device.free_command_buffers(cmd_pool, &cmds);
        Ok(())
    }
}

unsafe fn destroy_buffer(device: &ash::Device, b: &GpuBuffer) {
    unsafe {
        if !b.mapped.is_null() {
            device.unmap_memory(b.memory);
        }
        device.destroy_buffer(b.buffer, None);
        device.free_memory(b.memory, None);
    }
}

unsafe fn destroy_image(device: &ash::Device, i: &GpuImage) {
    unsafe {
        device.destroy_image_view(i.view, None);
        device.destroy_image(i.image, None);
        if i.memory != vk::DeviceMemory::null() {
            device.free_memory(i.memory, None);
        }
    }
}

fn find_mem_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    find_mem_type_sized(mem_props, type_bits, required, 0)
}

fn find_mem_type_sized(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
    min_heap_size: u64,
) -> Result<u32, String> {
    let mut fallback: Option<u32> = None;
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0 {
            let mt = mem_props.memory_types[i as usize];
            if mt.property_flags.contains(required) {
                let heap_sz = mem_props.memory_heaps[mt.heap_index as usize].size;
                if heap_sz >= min_heap_size {
                    return Ok(i);
                }
                if fallback.is_none() {
                    fallback = Some(i);
                }
            }
        }
    }
    fallback.ok_or_else(|| format!("no Vulkan memory type matching {required:?}"))
}

fn color_subresource() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

#[allow(clippy::too_many_arguments)]
fn image_barrier_range(
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
    level_count: u32,
    layer_count: u32,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count,
            base_array_layer: 0,
            layer_count,
        })
}

fn image_barrier(
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) -> vk::ImageMemoryBarrier2<'static> {
    image_barrier_range(
        image, old_layout, new_layout, src_stage, src_access, dst_stage, dst_access, 1, 1,
    )
}

fn as_bytes<T>(slice: &[T]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
    }
}

fn build_unit_box() -> ([BoxVertex; 24], [u16; 36]) {
    let h = 0.5f32;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([1.0, 0.0, 0.0], [[h, -h, -h], [h, h, -h], [h, h, h], [h, -h, h]]),
        ([-1.0, 0.0, 0.0], [[-h, h, -h], [-h, -h, -h], [-h, -h, h], [-h, h, h]]),
        ([0.0, 1.0, 0.0], [[h, h, -h], [-h, h, -h], [-h, h, h], [h, h, h]]),
        ([0.0, -1.0, 0.0], [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]]),
        ([0.0, 0.0, 1.0], [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]]),
        ([0.0, 0.0, -1.0], [[-h, h, -h], [h, h, -h], [h, -h, -h], [-h, -h, -h]]),
    ];
    let mut verts = [BoxVertex {
        pos: [0.0; 3],
        normal: [0.0; 3],
    }; 24];
    let mut idx = [0u16; 36];
    for (fi, (n, corners)) in faces.iter().enumerate() {
        let bv = fi * 4;
        for ci in 0..4 {
            verts[bv + ci] = BoxVertex {
                pos: corners[ci],
                normal: *n,
            };
        }
        let bi = fi * 6;
        let b = bv as u16;
        idx[bi..bi + 6].copy_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    (verts, idx)
}

/// Deterministic scene + camera + material hash for Phase 2 Path Tracing progressive accumulation.
/// Changing camera, playback time, moving submodels/models, dynamic lights, or PT/world/env knobs
/// immediately invalidates accumulation (`pt_accum_spp = 0`); tweaking Pass 2/3 post-processing
/// (bloom, tonemap, grading, LUT, vignette) keeps converged accumulation intact!
#[allow(clippy::too_many_arguments)]
fn compute_pt_scene_hash(
    view_proj: Mat4,
    cam_pos: [f32; 3],
    time_secs: f32,
    vp_rect: [i32; 4],
    stage_idx: usize,
    submodel_draws: &[SubmodelDraw],
    visible_submodels: &[usize],
    model_draws: &[ModelDraw],
    dlights_hash: u64,
    c: &VisualConfig,
) -> u64 {
    let mut h: u64 = 0x517C_C1B7_2722_0A95 ^ dlights_hash;
    #[inline(always)]
    fn mix_u64(h: &mut u64, v: u64) {
        *h ^= v.wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_add(*h << 6).wrapping_add(*h >> 2);
        *h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    #[inline(always)]
    fn mix_f32(h: &mut u64, v: f32) {
        mix_u64(h, v.to_bits() as u64);
    }
    #[inline(always)]
    fn mix_f3(h: &mut u64, v: [f32; 3]) {
        mix_f32(h, v[0]);
        mix_f32(h, v[1]);
        mix_f32(h, v[2]);
    }

    for col in &view_proj.0 {
        for &e in col {
            mix_f32(&mut h, e);
        }
    }
    mix_f3(&mut h, cam_pos);
    mix_f32(&mut h, time_secs);
    for &v in &vp_rect {
        mix_u64(&mut h, v as u32 as u64);
    }
    mix_u64(&mut h, stage_idx as u64);

    mix_u64(&mut h, visible_submodels.len() as u64);
    for &si in visible_submodels {
        if let Some(sd) = submodel_draws.get(si) {
            mix_u64(&mut h, sd.model_idx as u64);
            for col in &sd.model_mat {
                for &e in col {
                    mix_f32(&mut h, e);
                }
            }
        }
    }
    mix_u64(&mut h, model_draws.len() as u64);
    for md in model_draws {
        mix_u64(
            &mut h,
            ((md.slice.first_index as u64) << 32)
                | ((md.invuln_state as u64) << 16)
                | (md.override_mat_id as u64),
        );
        mix_f3(&mut h, md.bound_center);
        mix_f3(&mut h, md.tint);
        mix_f32(&mut h, md.uber_glow);
    }

    // Path tracing + lighting/material config knobs (excluding post-process & accum cap)
    mix_u64(&mut h, c.pt_bounces as u64);
    mix_u64(&mut h, c.pt_denoise as u64);
    mix_f32(&mut h, c.pt_sun_radius_deg);
    mix_f32(&mut h, c.pt_sun_intensity);
    mix_f32(&mut h, c.pt_sky_intensity);
    mix_f32(&mut h, c.pt_world_light_scale);
    mix_f32(&mut h, c.pt_emissive_scale);
    mix_f32(&mut h, c.pt_roughness_bias);
    mix_f32(&mut h, c.pt_firefly_clamp);
    mix_f32(&mut h, c.rt_wetness);
    mix_u64(&mut h, c.rt_dynamic_models as u64);

    mix_u64(&mut h, c.sun_override_dir as u64);
    mix_f32(&mut h, c.sun_azimuth_deg);
    mix_f32(&mut h, c.sun_elevation_deg);
    mix_f32(&mut h, c.sun_intensity);
    mix_f3(&mut h, c.sun_tint);
    mix_f32(&mut h, c.ambient_scale);
    mix_f3(&mut h, c.ambient_tint);
    mix_u64(&mut h, (c.fog_enabled as u64) | ((c.fog_override as u64) << 1) | ((c.fog_color_override as u64) << 2));
    mix_f32(&mut h, c.fog_start);
    mix_f32(&mut h, c.fog_end);
    mix_f32(&mut h, c.fog_max_density);
    mix_f32(&mut h, c.fog_density_scale);
    mix_f32(&mut h, c.fog_power);
    mix_f3(&mut h, c.fog_tint);
    mix_f3(&mut h, c.fog_color);
    mix_f32(&mut h, c.sky_exposure);
    mix_f32(&mut h, c.sky_saturation);
    mix_f3(&mut h, c.sky_tint);
    mix_u64(&mut h, c.sky_solid_override as u64);
    mix_f3(&mut h, c.sky_solid_color);
    mix_f32(&mut h, c.world_albedo_sat);
    mix_f32(&mut h, c.world_albedo_scale);
    mix_f3(&mut h, c.world_albedo_tint);
    mix_f32(&mut h, c.world_clay_mix);
    mix_f3(&mut h, c.world_clay_color);
    mix_f32(&mut h, c.world_bump_strength);
    mix_f32(&mut h, c.model_albedo_sat);
    mix_f32(&mut h, c.model_albedo_scale);
    mix_f3(&mut h, c.model_albedo_tint);
    mix_f32(&mut h, c.uber_fx_scale);
    mix_f32(&mut h, c.burn_fx_scale);
    mix_f32(&mut h, c.dlight_intensity);
    mix_f32(&mut h, c.dlight_radius_scale);
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frustum_reverse_z_culls_behind_and_outside() {
        let view = Mat4::look_from_source_angles([0.0, 0.0, 0.0], 0.0, 0.0); // looking +X
        let proj = Mat4::perspective_reverse_z_vk(90.0, 16.0 / 9.0, 4.0);
        let frustum = Frustum::from_view_proj(proj.mul(view));

        // Directly ahead at x=200
        assert!(frustum.aabb_visible([190.0, -10.0, -10.0], [210.0, 10.0, 10.0]));
        assert!(frustum.sphere_visible([200.0, 0.0, 0.0], 10.0));
        // Behind camera at x=-100
        assert!(!frustum.aabb_visible([-120.0, -10.0, -10.0], [-80.0, 10.0, 10.0]));
        assert!(!frustum.sphere_visible([-100.0, 0.0, 0.0], 20.0));
        // Behind camera but huge sphere overlapping front (+X)
        assert!(frustum.sphere_visible([-50.0, 0.0, 0.0], 100.0));
        // Far to the left/right outside horizontal FOV
        assert!(!frustum.aabb_visible([90.0, 400.0, -10.0], [110.0, 420.0, 10.0]));
        assert!(!frustum.aabb_visible([90.0, -420.0, -10.0], [110.0, -400.0, 10.0]));
        // Far above/below vertical FOV (90 deg -> |z| <= x)
        assert!(!frustum.aabb_visible([90.0, -10.0, 200.0], [110.0, 10.0, 220.0]));
        assert!(!frustum.aabb_visible([90.0, -10.0, -220.0], [110.0, 10.0, -200.0]));
        // Very distant (infinite Reverse-Z far plane) must stay visible
        assert!(frustum.aabb_visible([50000.0, -100.0, -100.0], [50200.0, 100.0, 100.0]));
    }
}
