//! Visual preset & raw shader/post-processing configuration system for `demforge-view`.
//!
//! Three preset tiers backed by one unified [`VisualConfig`] model:
//! - [`VisualPreset::Vanilla`]: locked bit-for-bit TF2 `mastercomfig ultra` + Source HDR parity
//!   (runs the untouched Vanilla Vulkan pipelines with zero extra passes or shader overhead).
//! - [`VisualPreset::Upgraded`]: curated enhanced baseline (tunable/replaceable as you experiment).
//! - [`VisualPreset::Custom`]: maximally customizable sandbox with raw per-stage engine knobs,
//!   diff-based plain-text `.cfg` persistence (`~/.config/demforge/presets/`), `.cube`/`.raw` 3D
//!   LUT loading, and hot-reloadable user GLSL post-process shaders (`~/.config/demforge/shaders/`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualPreset {
    Vanilla,
    Upgraded,
    Custom,
}

impl VisualPreset {
    pub fn label(self) -> &'static str {
        match self {
            VisualPreset::Vanilla => "Vanilla",
            VisualPreset::Upgraded => "Upgraded",
            VisualPreset::Custom => "Custom",
        }
    }

    pub fn cli_name(self) -> &'static str {
        match self {
            VisualPreset::Vanilla => "vanilla",
            VisualPreset::Upgraded => "upgraded",
            VisualPreset::Custom => "custom",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BloomMode {
    Off = 0,
    VanillaQuarter = 1,
    Kawase5Mip = 2,
}

impl BloomMode {
    pub fn label(self) -> &'static str {
        match self {
            BloomMode::Off => "Off",
            BloomMode::VanillaQuarter => "Vanilla (1/4 Gauss)",
            BloomMode::Kawase5Mip => "Kawase 5-Mip",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            BloomMode::Off => "off",
            BloomMode::VanillaQuarter => "vanilla",
            BloomMode::Kawase5Mip => "kawase",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Some(BloomMode::Off),
            "vanilla" | "quarter" | "1" => Some(BloomMode::VanillaQuarter),
            "kawase" | "pyramid" | "5mip" | "2" => Some(BloomMode::Kawase5Mip),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum TonemapMode {
    SourceHdr = 0,
    AgX = 1,
    AgXPunchy = 2,
    AcesFilmic = 3,
    Neutral = 4,
    Uncharted2 = 5,
    Linear = 6,
}

impl TonemapMode {
    pub const ALL: [TonemapMode; 7] = [
        TonemapMode::SourceHdr,
        TonemapMode::AgX,
        TonemapMode::AgXPunchy,
        TonemapMode::AcesFilmic,
        TonemapMode::Neutral,
        TonemapMode::Uncharted2,
        TonemapMode::Linear,
    ];

    pub fn label(self) -> &'static str {
        match self {
            TonemapMode::SourceHdr => "Source HDR",
            TonemapMode::AgX => "AgX",
            TonemapMode::AgXPunchy => "AgX Punchy",
            TonemapMode::AcesFilmic => "ACES Filmic",
            TonemapMode::Neutral => "Khronos PBR Neutral",
            TonemapMode::Uncharted2 => "Uncharted 2",
            TonemapMode::Linear => "Linear (None)",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            TonemapMode::SourceHdr => "source_hdr",
            TonemapMode::AgX => "agx",
            TonemapMode::AgXPunchy => "agx_punchy",
            TonemapMode::AcesFilmic => "aces",
            TonemapMode::Neutral => "neutral",
            TonemapMode::Uncharted2 => "uncharted2",
            TonemapMode::Linear => "linear",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "source_hdr" | "source" | "vanilla" | "0" => Some(TonemapMode::SourceHdr),
            "agx" | "1" => Some(TonemapMode::AgX),
            "agx_punchy" | "punchy" | "2" => Some(TonemapMode::AgXPunchy),
            "aces" | "aces_filmic" | "3" => Some(TonemapMode::AcesFilmic),
            "neutral" | "pbr_neutral" | "4" => Some(TonemapMode::Neutral),
            "uncharted2" | "filmic" | "5" => Some(TonemapMode::Uncharted2),
            "linear" | "none" | "6" => Some(TonemapMode::Linear),
            _ => None,
        }
    }
}

/// Complete, raw per-stage visual configuration.
///
/// Every field's default equals exact Vanilla TF2 parity (`VisualConfig::vanilla()`).
#[derive(Debug, Clone, PartialEq)]
pub struct VisualConfig {
    // --- 1. Sky & Atmosphere ---
    pub sun_override_dir: bool,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub sun_intensity: f32,
    pub sun_tint: [f32; 3],
    pub ambient_scale: f32,
    pub ambient_tint: [f32; 3],
    pub fog_enabled: bool,
    pub fog_override: bool,
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_max_density: f32,
    pub fog_density_scale: f32,
    pub fog_power: f32,
    pub fog_tint: [f32; 3],
    pub fog_color_override: bool,
    pub fog_color: [f32; 3],
    pub sky_exposure: f32,
    pub sky_saturation: f32,
    pub sky_tint: [f32; 3],
    pub sky_solid_override: bool,
    pub sky_solid_color: [f32; 3],

    // --- 2. World Surfaces (world.frag) ---
    pub world_albedo_sat: f32,
    pub world_albedo_scale: f32,
    pub world_albedo_tint: [f32; 3],
    pub world_clay_mix: f32,
    pub world_clay_color: [f32; 3],
    pub world_lod_bias: f32,
    pub lightmap_scale: f32,
    pub lightmap_gamma: f32,
    pub lightmap_sat: f32,
    pub fullbright_mix: f32,
    pub world_bump_strength: f32,
    pub world_detail_strength: f32,
    pub world_spec_scale: f32,
    pub world_env_scale: f32,
    pub water_refl_scale: f32,
    pub water_alpha_bias: f32,
    pub water_tint: [f32; 3],

    // --- 3. Models, Mercenaries & Viewmodel (model.frag) ---
    pub model_albedo_sat: f32,
    pub model_albedo_scale: f32,
    pub model_albedo_tint: [f32; 3],
    pub model_ambient_scale: f32,
    pub model_sun_scale: f32,
    pub model_local_key_scale: f32,
    pub lightwarp_mix: f32,
    pub phong_boost_scale: f32,
    pub phong_exp_scale: f32,
    pub rim_boost_scale: f32,
    pub rim_exp_scale: f32,
    pub rim_tint: [f32; 3],
    pub rim_ambient_add: f32,
    pub model_env_scale: f32,
    pub model_lod_bias: f32,
    pub cel_bands: u32,
    pub cel_softness: f32,
    pub uber_fx_scale: f32,
    pub burn_fx_scale: f32,
    pub vm_brightness: f32,
    pub vm_saturation: f32,

    // --- 4. Dynamic Lights & Player Shadows ---
    pub dlight_intensity: f32,
    pub dlight_radius_scale: f32,
    pub shadow_opacity: f32,
    pub shadow_pcf_9tap: bool,
    pub shadow_filter_scale: f32,
    pub shadow_bias_scale: f32,
    pub shadow_tint_override: bool,
    pub shadow_tint: [f32; 3],

    // --- 5. FX, Particles & Decals (fx.frag) ---
    pub fx_overbright_scale: f32,
    pub fx_opacity_scale: f32,
    pub fx_saturation: f32,
    pub decal_opacity_scale: f32,

    // --- 6. Bloom & Auto-Exposure ---
    pub bloom_mode: BloomMode,
    pub bloom_strength: f32,
    pub bloom_threshold: f32,
    pub bloom_knee: f32,
    pub bloom_clamp: f32,
    pub bloom_radius: f32,
    pub bloom_tint: [f32; 3],
    pub bloom_ignore_map_scale: bool,
    pub auto_exposure: bool,
    pub exposure_ev_bias: f32,
    pub exposure_manual: f32,
    pub exposure_min_override: f32,
    pub exposure_max_override: f32,
    pub exposure_speed_scale: f32,
    pub exposure_target_lum: f32,

    // --- 7. Depth-Aware Screen-Space Passes (lazy 1x depth resolve) ---
    pub ao_strength: f32,
    pub ao_radius: f32,
    pub ao_power: f32,
    pub ao_bias: f32,
    pub outline_strength: f32,
    pub outline_thickness: f32,
    pub outline_depth_thresh: f32,
    pub outline_luma_thresh: f32,
    pub outline_color: [f32; 3],
    pub outline_affect_vm: bool,
    pub dof_strength: f32,
    pub dof_focus_dist: f32,
    pub dof_focus_range: f32,
    pub dof_max_blur: f32,
    pub sun_shafts_strength: f32,
    pub sun_shafts_density: f32,
    pub sun_shafts_decay: f32,
    pub sun_shafts_tint: [f32; 3],
    pub depth_fog_strength: f32,
    pub depth_fog_start: f32,
    pub depth_fog_end: f32,
    pub depth_fog_color: [f32; 3],

    // --- 8. Tonemap, LUT & Color Grading (composite_custom.frag) ---
    pub tonemap_mode: TonemapMode,
    pub tonemap_shoulder: f32,
    pub map_lut_weight_scale: f32,
    pub custom_lut_path: String,
    pub custom_lut_weight: f32,
    pub contrast: f32,
    pub contrast_pivot: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub hue_shift_deg: f32,
    pub temperature: f32,
    pub tint: f32,
    pub lift: [f32; 3],
    pub gamma: [f32; 3],
    pub gain: [f32; 3],
    pub cas_sharpen: f32,
    pub vignette_strength: f32,
    pub vignette_radius: f32,
    pub vignette_softness: f32,
    pub grain_strength: f32,
    pub grain_size: f32,
    pub grain_colored: bool,
    pub chroma_aberration: f32,
    pub pixelate_scale: u32,
    pub dither_bits: u32,
    pub scanline_strength: f32,
    pub letterbox_aspect: f32,

    // --- 9. Layer B: Custom Hot-Reloadable GLSL Post Shader ---
    pub custom_post_shader: String,
    pub user_params: [f32; 16],

    // --- 10. Phase 1 Hardware Ray Tracing (VK_KHR_ray_query Hybrid RT) ---
    pub rt_enabled: bool,
    pub rt_refl_strength: f32,
    pub rt_refl_roughness: f32,
    pub rt_water_refl: f32,
    pub rt_uber_refl: f32,
    pub rt_wetness: f32,
    pub rt_sun_shadows: f32,
    pub rt_shadow_softness: f32,
    pub rt_shadow_samples: u32,
    pub rt_dlight_shadows: f32,
    pub rt_ao_strength: f32,
    pub rt_ao_radius: f32,
    pub rt_ao_samples: u32,
    pub rt_gi_strength: f32,
    pub rt_gi_radius: f32,
    pub rt_dynamic_models: bool,

    // --- 11. Phase 2 Full Path Tracing ("TF2 RTX" + Progressive Accumulator) ---
    pub pt_enabled: bool,
    pub pt_bounces: u32,
    pub pt_spp_per_frame: u32,
    pub pt_max_accum: u32,
    pub pt_denoise: bool,
    pub pt_sun_radius_deg: f32,
    pub pt_sun_intensity: f32,
    pub pt_sky_intensity: f32,
    pub pt_world_light_scale: f32,
    pub pt_emissive_scale: f32,
    pub pt_roughness_bias: f32,
    pub pt_firefly_clamp: f32,
    pub pt_screenshot_spp: u32,
}

impl Default for VisualConfig {
    fn default() -> Self {
        Self::vanilla()
    }
}

impl VisualConfig {
    /// Exact locked Valve Source HDR / TF2 `mastercomfig ultra` baseline.
    pub fn vanilla() -> Self {
        Self {
            sun_override_dir: false,
            sun_azimuth_deg: 45.0,
            sun_elevation_deg: 45.0,
            sun_intensity: 1.0,
            sun_tint: [1.0, 1.0, 1.0],
            ambient_scale: 1.0,
            ambient_tint: [1.0, 1.0, 1.0],
            fog_enabled: true,
            fog_override: false,
            fog_start: 500.0,
            fog_end: 4500.0,
            fog_max_density: 1.0,
            fog_density_scale: 1.0,
            fog_power: 2.0,
            fog_tint: [1.0, 1.0, 1.0],
            fog_color_override: false,
            fog_color: [0.6, 0.68, 0.78],
            sky_exposure: 1.0,
            sky_saturation: 1.0,
            sky_tint: [1.0, 1.0, 1.0],
            sky_solid_override: false,
            sky_solid_color: [0.02, 0.03, 0.05],

            world_albedo_sat: 1.0,
            world_albedo_scale: 1.0,
            world_albedo_tint: [1.0, 1.0, 1.0],
            world_clay_mix: 0.0,
            world_clay_color: [0.55, 0.55, 0.55],
            world_lod_bias: 0.0,
            lightmap_scale: 1.0,
            lightmap_gamma: 1.0,
            lightmap_sat: 1.0,
            fullbright_mix: 0.0,
            world_bump_strength: 1.0,
            world_detail_strength: 1.0,
            world_spec_scale: 1.0,
            world_env_scale: 1.0,
            water_refl_scale: 1.0,
            water_alpha_bias: 0.0,
            water_tint: [1.0, 1.0, 1.0],

            model_albedo_sat: 1.0,
            model_albedo_scale: 1.0,
            model_albedo_tint: [1.0, 1.0, 1.0],
            model_ambient_scale: 1.0,
            model_sun_scale: 1.0,
            model_local_key_scale: 1.0,
            lightwarp_mix: 1.0,
            phong_boost_scale: 1.0,
            phong_exp_scale: 1.0,
            rim_boost_scale: 1.0,
            rim_exp_scale: 1.0,
            rim_tint: [1.0, 1.0, 1.0],
            rim_ambient_add: 0.0,
            model_env_scale: 1.0,
            model_lod_bias: 0.0,
            cel_bands: 0,
            cel_softness: 0.08,
            uber_fx_scale: 1.0,
            burn_fx_scale: 1.0,
            vm_brightness: 1.0,
            vm_saturation: 1.0,

            dlight_intensity: 1.0,
            dlight_radius_scale: 1.0,
            shadow_opacity: 1.0,
            shadow_pcf_9tap: false,
            shadow_filter_scale: 1.0,
            shadow_bias_scale: 1.0,
            shadow_tint_override: false,
            shadow_tint: [0.42, 0.44, 0.50],

            fx_overbright_scale: 1.0,
            fx_opacity_scale: 1.0,
            fx_saturation: 1.0,
            decal_opacity_scale: 1.0,

            bloom_mode: BloomMode::VanillaQuarter,
            bloom_strength: 0.22,
            bloom_threshold: 1.42,
            bloom_knee: 0.25,
            bloom_clamp: 8.0,
            bloom_radius: 1.0,
            bloom_tint: [1.0, 1.0, 1.0],
            bloom_ignore_map_scale: false,
            auto_exposure: true,
            exposure_ev_bias: 0.0,
            exposure_manual: 0.0,
            exposure_min_override: 0.0,
            exposure_max_override: 0.0,
            exposure_speed_scale: 1.0,
            exposure_target_lum: 0.42,

            ao_strength: 0.0,
            ao_radius: 26.0,
            ao_power: 1.6,
            ao_bias: 0.025,
            outline_strength: 0.0,
            outline_thickness: 1.0,
            outline_depth_thresh: 0.22,
            outline_luma_thresh: 0.20,
            outline_color: [0.02, 0.02, 0.03],
            outline_affect_vm: false,
            dof_strength: 0.0,
            dof_focus_dist: 350.0,
            dof_focus_range: 180.0,
            dof_max_blur: 6.0,
            sun_shafts_strength: 0.0,
            sun_shafts_density: 0.85,
            sun_shafts_decay: 0.95,
            sun_shafts_tint: [1.0, 0.92, 0.78],
            depth_fog_strength: 0.0,
            depth_fog_start: 400.0,
            depth_fog_end: 3200.0,
            depth_fog_color: [0.55, 0.65, 0.78],

            tonemap_mode: TonemapMode::SourceHdr,
            tonemap_shoulder: 0.86,
            map_lut_weight_scale: 1.0,
            custom_lut_path: String::new(),
            custom_lut_weight: 1.0,
            contrast: 1.0,
            contrast_pivot: 0.18,
            saturation: 1.0,
            vibrance: 0.0,
            hue_shift_deg: 0.0,
            temperature: 0.0,
            tint: 0.0,
            lift: [0.0, 0.0, 0.0],
            gamma: [1.0, 1.0, 1.0],
            gain: [1.0, 1.0, 1.0],
            cas_sharpen: 0.0,
            vignette_strength: 0.0,
            vignette_radius: 0.78,
            vignette_softness: 0.42,
            grain_strength: 0.0,
            grain_size: 1.0,
            grain_colored: false,
            chroma_aberration: 0.0,
            pixelate_scale: 1,
            dither_bits: 0,
            scanline_strength: 0.0,
            letterbox_aspect: 0.0,

            custom_post_shader: String::new(),
            user_params: [0.0; 16],

            rt_enabled: false,
            rt_refl_strength: 0.0,
            rt_refl_roughness: 0.04,
            rt_water_refl: 0.0,
            rt_uber_refl: 0.0,
            rt_wetness: 0.0,
            rt_sun_shadows: 0.0,
            rt_shadow_softness: 1.25,
            rt_shadow_samples: 2,
            rt_dlight_shadows: 0.0,
            rt_ao_strength: 0.0,
            rt_ao_radius: 48.0,
            rt_ao_samples: 3,
            rt_gi_strength: 0.0,
            rt_gi_radius: 260.0,
            rt_dynamic_models: true,

            pt_enabled: false,
            pt_bounces: 3,
            pt_spp_per_frame: 1,
            pt_max_accum: 256,
            pt_denoise: true,
            pt_sun_radius_deg: 1.5,
            pt_sun_intensity: 1.35,
            pt_sky_intensity: 1.0,
            pt_world_light_scale: 1.15,
            pt_emissive_scale: 1.8,
            pt_roughness_bias: 0.0,
            pt_firefly_clamp: 10.0,
            pt_screenshot_spp: 64,
        }
    }

    /// Placeholder curated Upgraded baseline (AgX, 5-mip Kawase bloom, subtle GTAO, 9-tap IGN
    /// shadows, mild CAS sharpen, richer dlights/rim — easy to clone to Custom and evolve!).
    pub fn upgraded() -> Self {
        let mut c = Self::vanilla();
        c.dlight_intensity = 1.25;
        c.rim_boost_scale = 1.15;
        c.shadow_pcf_9tap = true;
        c.shadow_filter_scale = 1.15;
        c.bloom_mode = BloomMode::Kawase5Mip;
        c.bloom_strength = 0.20;
        c.bloom_threshold = 1.18;
        c.bloom_radius = 1.0;
        c.ao_strength = 0.42;
        c.ao_radius = 28.0;
        c.ao_power = 1.5;
        c.tonemap_mode = TonemapMode::AgX;
        c.vibrance = 0.08;
        c.cas_sharpen = 0.28;
        c.vignette_strength = 0.10;
        c
    }

    /// Built-in starter templates for quick experimentation inside Custom mode.
    pub fn built_in_templates() -> &'static [(&'static str, fn() -> VisualConfig)] {
        &[
            ("Vanilla Base", Self::vanilla),
            ("Upgraded Base", Self::upgraded),
            ("Path Traced (TF2 RTX)", Self::template_path_traced),
            ("Path Traced (Golden Sun RTX)", Self::template_path_traced_golden),
            ("Ray Traced (Balanced)", Self::template_ray_traced),
            ("Ray Traced (Rainy Showcase)", Self::template_ray_traced_rainy),
            ("Comic Ink", Self::template_comic_ink),
            ("Sin City (Team Pop)", Self::template_sin_city),
            ("Fragmovie Crisp", Self::template_fragmovie_crisp),
            ("Golden Hour", Self::template_golden_hour),
            ("Retro PS1", Self::template_retro_ps1),
            ("Clay / Lighting Debug", Self::template_clay_debug),
        ]
    }

    /// Full multi-bounce hardware Path Tracing ("TF2 RTX"): replaces baked lightmaps with physical
    /// sun + `LUMP_WORLDLIGHTS_HDR` map lamps + HDR skybox + live explosion/Über light transport,
    /// Fresnel glass & refractive water, edge-stopping à-trous denoiser, and progressive accumulation!
    pub fn template_path_traced() -> Self {
        let mut c = Self::vanilla();
        c.dlight_intensity = 1.65;
        c.bloom_mode = BloomMode::Kawase5Mip;
        c.bloom_strength = 0.22;
        c.bloom_threshold = 1.25;
        c.tonemap_mode = TonemapMode::AgX;
        c.vibrance = 0.08;
        c.cas_sharpen = 0.20;
        c.rt_enabled = true;
        c.rt_refl_strength = 0.85;
        c.rt_uber_refl = 0.95;
        c.rt_dynamic_models = true;
        c.pt_enabled = true;
        c.pt_bounces = 3;
        c.pt_spp_per_frame = 1;
        c.pt_max_accum = 256;
        c.pt_denoise = true;
        c.pt_sun_radius_deg = 1.5;
        c.pt_sun_intensity = 1.45;
        c.pt_sky_intensity = 1.15;
        c.pt_world_light_scale = 1.35;
        c.pt_emissive_scale = 1.8;
        c.pt_roughness_bias = 0.0;
        c.pt_firefly_clamp = 10.0;
        c.pt_screenshot_spp = 64;
        c
    }

    /// Dramatic low-angle golden sunset Path Tracing with warm multi-bounce sunbeams & subtle wet puddles.
    pub fn template_path_traced_golden() -> Self {
        let mut c = Self::template_path_traced();
        c.sun_override_dir = true;
        c.sun_azimuth_deg = 215.0;
        c.sun_elevation_deg = 18.0;
        c.sun_intensity = 1.65;
        c.sun_tint = [1.30, 0.84, 0.52];
        c.sky_tint = [1.15, 0.88, 0.72];
        c.rt_wetness = 0.24;
        c.pt_sun_radius_deg = 2.0;
        c.pt_sun_intensity = 1.85;
        c.pt_sky_intensity = 1.05;
        c.pt_world_light_scale = 1.45;
        c.tonemap_mode = TonemapMode::AgXPunchy;
        c.bloom_strength = 0.28;
        c.bloom_tint = [1.12, 0.92, 0.76];
        c.temperature = 0.10;
        c
    }

    /// Hybrid hardware ray tracing preserving TF2's iconic art style: real-time RT reflections
    /// on water/metal/Übercharge, soft unlimited-range RT shadows, shadowed explosion/rocket
    /// dynamic lights, hardware RTAO, and subtle 1-bounce colored GI.
    pub fn template_ray_traced() -> Self {
        let mut c = Self::upgraded();
        c.ao_strength = 0.0; // replaced by hardware RTAO
        c.ao_power = 1.1;    // gentler gamma so physical RTAO doesn't crush dark indoor rafters
        c.dlight_intensity = 1.45;
        c.rt_enabled = true;
        c.rt_refl_strength = 0.85;
        c.rt_refl_roughness = 0.035;
        c.rt_water_refl = 1.0;
        c.rt_uber_refl = 0.90;
        c.rt_wetness = 0.0;
        c.rt_sun_shadows = 1.0;
        c.rt_shadow_softness = 1.35;
        c.rt_shadow_samples = 2;
        c.rt_dlight_shadows = 1.0;
        c.rt_ao_strength = 0.42;
        c.rt_ao_radius = 48.0;
        c.rt_ao_samples = 3;
        c.rt_gi_strength = 0.48;
        c.rt_gi_radius = 280.0;
        c.rt_dynamic_models = true;
        c
    }

    /// Eye-catching RT showcase: wet glossy Fresnel world reflections, vivid live map & player
    /// reflections on water/metal/Über, dramatic explosion shadows, and rich 1-bounce color bleed.
    pub fn template_ray_traced_rainy() -> Self {
        let mut c = Self::template_ray_traced();
        c.rt_refl_strength = 1.0;
        c.rt_refl_roughness = 0.02;
        c.rt_water_refl = 1.15;
        c.rt_uber_refl = 1.0;
        c.rt_wetness = 0.42;
        c.rt_sun_shadows = 1.0;
        c.rt_shadow_softness = 1.1;
        c.rt_shadow_samples = 3;
        c.rt_dlight_shadows = 1.0;
        c.rt_ao_strength = 0.50;
        c.rt_ao_radius = 52.0;
        c.rt_ao_samples = 4;
        c.rt_gi_strength = 0.65;
        c.rt_gi_radius = 320.0;
        c.dlight_intensity = 1.65;
        c.bloom_strength = 0.26;
        c.bloom_threshold = 1.12;
        c.tonemap_mode = TonemapMode::AgXPunchy;
        c.contrast = 1.05;
        c.vibrance = 0.12;
        c
    }

    pub fn template_comic_ink() -> Self {
        let mut c = Self::upgraded();
        c.cel_bands = 4;
        c.cel_softness = 0.06;
        c.outline_strength = 0.88;
        c.outline_thickness = 1.15;
        c.outline_depth_thresh = 0.20;
        c.outline_luma_thresh = 0.22;
        c.tonemap_mode = TonemapMode::AgXPunchy;
        c.vibrance = 0.16;
        c.cas_sharpen = 0.35;
        c
    }

    pub fn template_sin_city() -> Self {
        let mut c = Self::vanilla();
        c.world_albedo_sat = 0.04;
        c.lightmap_sat = 0.08;
        c.sky_saturation = 0.05;
        c.model_albedo_sat = 1.35;
        c.rim_boost_scale = 1.65;
        c.fx_saturation = 1.30;
        c.fx_overbright_scale = 1.25;
        c.dlight_intensity = 1.50;
        c.bloom_mode = BloomMode::Kawase5Mip;
        c.bloom_strength = 0.26;
        c.bloom_threshold = 1.10;
        c.tonemap_mode = TonemapMode::AgXPunchy;
        c.contrast = 1.14;
        c.vignette_strength = 0.28;
        c.grain_strength = 0.025;
        c
    }

    pub fn template_fragmovie_crisp() -> Self {
        let mut c = Self::upgraded();
        c.world_albedo_sat = 0.85;
        c.world_lod_bias = -0.5;
        c.model_albedo_sat = 1.15;
        c.rim_boost_scale = 1.40;
        c.dlight_intensity = 1.45;
        c.fx_overbright_scale = 1.18;
        c.bloom_strength = 0.24;
        c.tonemap_mode = TonemapMode::AgXPunchy;
        c.cas_sharpen = 0.42;
        c.contrast = 1.06;
        c.vignette_strength = 0.16;
        c
    }

    pub fn template_golden_hour() -> Self {
        let mut c = Self::upgraded();
        c.sun_override_dir = true;
        c.sun_azimuth_deg = 220.0;
        c.sun_elevation_deg = 16.0;
        c.sun_intensity = 1.45;
        c.sun_tint = [1.25, 0.86, 0.58];
        c.ambient_tint = [0.88, 0.84, 0.96];
        c.sky_tint = [1.20, 0.88, 0.68];
        c.fog_tint = [1.18, 0.85, 0.62];
        c.fog_density_scale = 1.35;
        c.bloom_tint = [1.15, 0.90, 0.72];
        c.bloom_strength = 0.30;
        c.sun_shafts_strength = 0.35;
        c.temperature = 0.16;
        c
    }

    pub fn template_retro_ps1() -> Self {
        let mut c = Self::vanilla();
        c.world_lod_bias = 1.75;
        c.model_lod_bias = 1.5;
        c.bloom_mode = BloomMode::Off;
        c.pixelate_scale = 3;
        c.dither_bits = 5;
        c.scanline_strength = 0.18;
        c.chroma_aberration = 0.0018;
        c.vignette_strength = 0.20;
        c
    }

    pub fn template_clay_debug() -> Self {
        let mut c = Self::vanilla();
        c.world_clay_mix = 1.0;
        c.world_clay_color = [0.58, 0.58, 0.58];
        c.ao_strength = 0.65;
        c.shadow_pcf_9tap = true;
        c.tonemap_mode = TonemapMode::AgX;
        c
    }

    /// True if any inline Pass 1 hardware ray-tracing effect is active.
    #[inline]
    pub fn rt_inline_enabled(&self) -> bool {
        self.rt_enabled
            && (self.rt_refl_strength > 0.001
                || self.rt_water_refl > 0.001
                || self.rt_uber_refl > 0.001
                || self.rt_wetness > 0.001
                || self.rt_sun_shadows > 0.001
                || self.rt_dlight_shadows > 0.001)
    }

    /// True if half-res hardware RTAO or 1-bounce colored RT GI is active.
    #[inline]
    pub fn rt_ao_gi_enabled(&self) -> bool {
        self.rt_enabled && (self.rt_ao_strength > 0.001 || self.rt_gi_strength > 0.001)
    }

    /// True if full Phase 2 Path Tracing ("TF2 RTX") is enabled.
    #[inline]
    pub fn pt_active(&self) -> bool {
        self.pt_enabled
    }

    /// True if any hardware ray-tracing feature requires TLAS maintenance this frame.
    #[inline]
    pub fn rt_any_enabled(&self) -> bool {
        self.pt_enabled || self.rt_inline_enabled() || self.rt_ao_gi_enabled()
    }

    /// True if any depth-dependent screen-space pass needs a 1x resolved depth texture.
    #[inline]
    pub fn needs_depth_resolve(&self) -> bool {
        self.ao_strength > 0.001
            || self.rt_ao_gi_enabled()
            || self.outline_strength > 0.001
            || self.dof_strength > 0.001
            || self.sun_shafts_strength > 0.001
            || self.depth_fog_strength > 0.001
            || !self.custom_post_shader.trim().is_empty()
    }

    /// True if world/model/sky/fx need the `-DSTYLE_CUSTOM` shader variants (otherwise even in
    /// Custom mode, Pass 1 can stay on the untouched fast Vanilla pipelines!).
    pub fn needs_world_custom_shaders(&self) -> bool {
        if self.rt_inline_enabled() || self.pt_enabled {
            return true;
        }
        let v = Self::vanilla();
        self.fog_enabled != v.fog_enabled
            || (self.fog_power - v.fog_power).abs() > 1e-4
            || (self.sky_exposure - v.sky_exposure).abs() > 1e-4
            || (self.sky_saturation - v.sky_saturation).abs() > 1e-4
            || self.sky_tint != v.sky_tint
            || self.sky_solid_override
            || (self.world_albedo_sat - v.world_albedo_sat).abs() > 1e-4
            || (self.world_albedo_scale - v.world_albedo_scale).abs() > 1e-4
            || self.world_albedo_tint != v.world_albedo_tint
            || self.world_clay_mix > 1e-4
            || self.world_lod_bias.abs() > 1e-4
            || (self.lightmap_scale - v.lightmap_scale).abs() > 1e-4
            || (self.lightmap_gamma - v.lightmap_gamma).abs() > 1e-4
            || (self.lightmap_sat - v.lightmap_sat).abs() > 1e-4
            || self.fullbright_mix > 1e-4
            || (self.world_bump_strength - v.world_bump_strength).abs() > 1e-4
            || (self.world_detail_strength - v.world_detail_strength).abs() > 1e-4
            || (self.world_spec_scale - v.world_spec_scale).abs() > 1e-4
            || (self.world_env_scale - v.world_env_scale).abs() > 1e-4
            || (self.water_refl_scale - v.water_refl_scale).abs() > 1e-4
            || self.water_alpha_bias.abs() > 1e-4
            || self.water_tint != v.water_tint
            || (self.model_albedo_sat - v.model_albedo_sat).abs() > 1e-4
            || (self.model_albedo_scale - v.model_albedo_scale).abs() > 1e-4
            || self.model_albedo_tint != v.model_albedo_tint
            || (self.model_ambient_scale - v.model_ambient_scale).abs() > 1e-4
            || (self.model_sun_scale - v.model_sun_scale).abs() > 1e-4
            || (self.model_local_key_scale - v.model_local_key_scale).abs() > 1e-4
            || (self.lightwarp_mix - v.lightwarp_mix).abs() > 1e-4
            || (self.phong_boost_scale - v.phong_boost_scale).abs() > 1e-4
            || (self.phong_exp_scale - v.phong_exp_scale).abs() > 1e-4
            || (self.rim_boost_scale - v.rim_boost_scale).abs() > 1e-4
            || (self.rim_exp_scale - v.rim_exp_scale).abs() > 1e-4
            || self.rim_tint != v.rim_tint
            || self.rim_ambient_add.abs() > 1e-4
            || (self.model_env_scale - v.model_env_scale).abs() > 1e-4
            || self.model_lod_bias.abs() > 1e-4
            || self.cel_bands >= 2
            || (self.uber_fx_scale - v.uber_fx_scale).abs() > 1e-4
            || (self.burn_fx_scale - v.burn_fx_scale).abs() > 1e-4
            || (self.vm_brightness - v.vm_brightness).abs() > 1e-4
            || (self.vm_saturation - v.vm_saturation).abs() > 1e-4
            || (self.shadow_opacity - v.shadow_opacity).abs() > 1e-4
            || self.shadow_pcf_9tap
            || (self.shadow_filter_scale - v.shadow_filter_scale).abs() > 1e-4
            || (self.shadow_bias_scale - v.shadow_bias_scale).abs() > 1e-4
            || (self.fx_overbright_scale - v.fx_overbright_scale).abs() > 1e-4
            || (self.fx_opacity_scale - v.fx_opacity_scale).abs() > 1e-4
            || (self.fx_saturation - v.fx_saturation).abs() > 1e-4
            || (self.decal_opacity_scale - v.decal_opacity_scale).abs() > 1e-4
    }

    /// Serialize only fields differing from `VisualConfig::vanilla()` as clean `key = value` text.
    pub fn to_cfg_string(&self) -> String {
        let d = Self::vanilla();
        let mut out = String::from("# demforge visual preset (diff from vanilla)\n");

        macro_rules! wf {
            ($field:ident) => {
                if (self.$field - d.$field).abs() > 1e-5 {
                    out.push_str(&format!("{} = {:.5}\n", stringify!($field), self.$field));
                }
            };
        }
        macro_rules! wb {
            ($field:ident) => {
                if self.$field != d.$field {
                    out.push_str(&format!("{} = {}\n", stringify!($field), self.$field));
                }
            };
        }
        macro_rules! wu {
            ($field:ident) => {
                if self.$field != d.$field {
                    out.push_str(&format!("{} = {}\n", stringify!($field), self.$field));
                }
            };
        }
        macro_rules! w3 {
            ($field:ident) => {
                if (self.$field[0] - d.$field[0]).abs() > 1e-5
                    || (self.$field[1] - d.$field[1]).abs() > 1e-5
                    || (self.$field[2] - d.$field[2]).abs() > 1e-5
                {
                    out.push_str(&format!(
                        "{} = {:.5}, {:.5}, {:.5}\n",
                        stringify!($field),
                        self.$field[0],
                        self.$field[1],
                        self.$field[2]
                    ));
                }
            };
        }

        wb!(sun_override_dir);
        wf!(sun_azimuth_deg);
        wf!(sun_elevation_deg);
        wf!(sun_intensity);
        w3!(sun_tint);
        wf!(ambient_scale);
        w3!(ambient_tint);
        wb!(fog_enabled);
        wb!(fog_override);
        wf!(fog_start);
        wf!(fog_end);
        wf!(fog_max_density);
        wf!(fog_density_scale);
        wf!(fog_power);
        w3!(fog_tint);
        wb!(fog_color_override);
        w3!(fog_color);
        wf!(sky_exposure);
        wf!(sky_saturation);
        w3!(sky_tint);
        wb!(sky_solid_override);
        w3!(sky_solid_color);

        wf!(world_albedo_sat);
        wf!(world_albedo_scale);
        w3!(world_albedo_tint);
        wf!(world_clay_mix);
        w3!(world_clay_color);
        wf!(world_lod_bias);
        wf!(lightmap_scale);
        wf!(lightmap_gamma);
        wf!(lightmap_sat);
        wf!(fullbright_mix);
        wf!(world_bump_strength);
        wf!(world_detail_strength);
        wf!(world_spec_scale);
        wf!(world_env_scale);
        wf!(water_refl_scale);
        wf!(water_alpha_bias);
        w3!(water_tint);

        wf!(model_albedo_sat);
        wf!(model_albedo_scale);
        w3!(model_albedo_tint);
        wf!(model_ambient_scale);
        wf!(model_sun_scale);
        wf!(model_local_key_scale);
        wf!(lightwarp_mix);
        wf!(phong_boost_scale);
        wf!(phong_exp_scale);
        wf!(rim_boost_scale);
        wf!(rim_exp_scale);
        w3!(rim_tint);
        wf!(rim_ambient_add);
        wf!(model_env_scale);
        wf!(model_lod_bias);
        wu!(cel_bands);
        wf!(cel_softness);
        wf!(uber_fx_scale);
        wf!(burn_fx_scale);
        wf!(vm_brightness);
        wf!(vm_saturation);

        wf!(dlight_intensity);
        wf!(dlight_radius_scale);
        wf!(shadow_opacity);
        wb!(shadow_pcf_9tap);
        wf!(shadow_filter_scale);
        wf!(shadow_bias_scale);
        wb!(shadow_tint_override);
        w3!(shadow_tint);

        wf!(fx_overbright_scale);
        wf!(fx_opacity_scale);
        wf!(fx_saturation);
        wf!(decal_opacity_scale);

        if self.bloom_mode != d.bloom_mode {
            out.push_str(&format!("bloom_mode = {}\n", self.bloom_mode.as_str()));
        }
        wf!(bloom_strength);
        wf!(bloom_threshold);
        wf!(bloom_knee);
        wf!(bloom_clamp);
        wf!(bloom_radius);
        w3!(bloom_tint);
        wb!(bloom_ignore_map_scale);
        wb!(auto_exposure);
        wf!(exposure_ev_bias);
        wf!(exposure_manual);
        wf!(exposure_min_override);
        wf!(exposure_max_override);
        wf!(exposure_speed_scale);
        wf!(exposure_target_lum);

        wf!(ao_strength);
        wf!(ao_radius);
        wf!(ao_power);
        wf!(ao_bias);
        wf!(outline_strength);
        wf!(outline_thickness);
        wf!(outline_depth_thresh);
        wf!(outline_luma_thresh);
        w3!(outline_color);
        wb!(outline_affect_vm);
        wf!(dof_strength);
        wf!(dof_focus_dist);
        wf!(dof_focus_range);
        wf!(dof_max_blur);
        wf!(sun_shafts_strength);
        wf!(sun_shafts_density);
        wf!(sun_shafts_decay);
        w3!(sun_shafts_tint);
        wf!(depth_fog_strength);
        wf!(depth_fog_start);
        wf!(depth_fog_end);
        w3!(depth_fog_color);

        if self.tonemap_mode != d.tonemap_mode {
            out.push_str(&format!("tonemap_mode = {}\n", self.tonemap_mode.as_str()));
        }
        wf!(tonemap_shoulder);
        wf!(map_lut_weight_scale);
        if !self.custom_lut_path.is_empty() {
            out.push_str(&format!("custom_lut_path = {}\n", self.custom_lut_path));
        }
        wf!(custom_lut_weight);
        wf!(contrast);
        wf!(contrast_pivot);
        wf!(saturation);
        wf!(vibrance);
        wf!(hue_shift_deg);
        wf!(temperature);
        wf!(tint);
        w3!(lift);
        w3!(gamma);
        w3!(gain);
        wf!(cas_sharpen);
        wf!(vignette_strength);
        wf!(vignette_radius);
        wf!(vignette_softness);
        wf!(grain_strength);
        wf!(grain_size);
        wb!(grain_colored);
        wf!(chroma_aberration);
        wu!(pixelate_scale);
        wu!(dither_bits);
        wf!(scanline_strength);
        wf!(letterbox_aspect);

        if !self.custom_post_shader.is_empty() {
            out.push_str(&format!(
                "custom_post_shader = {}\n",
                self.custom_post_shader
            ));
        }
        for i in 0..16 {
            if self.user_params[i].abs() > 1e-5 {
                out.push_str(&format!("user_param_{i} = {:.5}\n", self.user_params[i]));
            }
        }

        wb!(rt_enabled);
        wf!(rt_refl_strength);
        wf!(rt_refl_roughness);
        wf!(rt_water_refl);
        wf!(rt_uber_refl);
        wf!(rt_wetness);
        wf!(rt_sun_shadows);
        wf!(rt_shadow_softness);
        wu!(rt_shadow_samples);
        wf!(rt_dlight_shadows);
        wf!(rt_ao_strength);
        wf!(rt_ao_radius);
        wu!(rt_ao_samples);
        wf!(rt_gi_strength);
        wf!(rt_gi_radius);
        wb!(rt_dynamic_models);

        wb!(pt_enabled);
        wu!(pt_bounces);
        wu!(pt_spp_per_frame);
        wu!(pt_max_accum);
        wb!(pt_denoise);
        wf!(pt_sun_radius_deg);
        wf!(pt_sun_intensity);
        wf!(pt_sky_intensity);
        wf!(pt_world_light_scale);
        wf!(pt_emissive_scale);
        wf!(pt_roughness_bias);
        wf!(pt_firefly_clamp);
        wu!(pt_screenshot_spp);
        out
    }

    /// Parse a diff-based `key = value` preset starting from `VisualConfig::vanilla()`.
    pub fn from_cfg_string(text: &str) -> Self {
        let mut c = Self::vanilla();
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            let pf = || val.parse::<f32>().ok().filter(|x| x.is_finite());
            let pb = || match val.to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" => Some(true),
                "false" | "0" | "no" | "off" => Some(false),
                _ => None,
            };
            let pu = || val.parse::<u32>().ok();
            let p3 = || {
                let parts: Vec<f32> = val
                    .split(|ch: char| ch == ',' || ch.is_ascii_whitespace())
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<f32>().ok().filter(|x| x.is_finite()))
                    .collect();
                if parts.len() >= 3 {
                    Some([parts[0], parts[1], parts[2]])
                } else {
                    None
                }
            };

            if let Some(rest) = key.strip_prefix("user_param_") {
                if let (Ok(idx), Some(fv)) = (rest.parse::<usize>(), pf()) {
                    if idx < 16 {
                        c.user_params[idx] = fv;
                    }
                }
                continue;
            }

            match key {
                "sun_override_dir" => { if let Some(x) = pb() { c.sun_override_dir = x; } }
                "sun_azimuth_deg" => { if let Some(x) = pf() { c.sun_azimuth_deg = x; } }
                "sun_elevation_deg" => { if let Some(x) = pf() { c.sun_elevation_deg = x; } }
                "sun_intensity" => { if let Some(x) = pf() { c.sun_intensity = x; } }
                "sun_tint" => { if let Some(x) = p3() { c.sun_tint = x; } }
                "ambient_scale" => { if let Some(x) = pf() { c.ambient_scale = x; } }
                "ambient_tint" => { if let Some(x) = p3() { c.ambient_tint = x; } }
                "fog_enabled" => { if let Some(x) = pb() { c.fog_enabled = x; } }
                "fog_override" => { if let Some(x) = pb() { c.fog_override = x; } }
                "fog_start" => { if let Some(x) = pf() { c.fog_start = x; } }
                "fog_end" => { if let Some(x) = pf() { c.fog_end = x; } }
                "fog_max_density" => { if let Some(x) = pf() { c.fog_max_density = x; } }
                "fog_density_scale" => { if let Some(x) = pf() { c.fog_density_scale = x; } }
                "fog_power" => { if let Some(x) = pf() { c.fog_power = x; } }
                "fog_tint" => { if let Some(x) = p3() { c.fog_tint = x; } }
                "fog_color_override" => { if let Some(x) = pb() { c.fog_color_override = x; } }
                "fog_color" => { if let Some(x) = p3() { c.fog_color = x; } }
                "sky_exposure" => { if let Some(x) = pf() { c.sky_exposure = x; } }
                "sky_saturation" => { if let Some(x) = pf() { c.sky_saturation = x; } }
                "sky_tint" => { if let Some(x) = p3() { c.sky_tint = x; } }
                "sky_solid_override" => { if let Some(x) = pb() { c.sky_solid_override = x; } }
                "sky_solid_color" => { if let Some(x) = p3() { c.sky_solid_color = x; } }

                "world_albedo_sat" => { if let Some(x) = pf() { c.world_albedo_sat = x; } }
                "world_albedo_scale" => { if let Some(x) = pf() { c.world_albedo_scale = x; } }
                "world_albedo_tint" => { if let Some(x) = p3() { c.world_albedo_tint = x; } }
                "world_clay_mix" => { if let Some(x) = pf() { c.world_clay_mix = x; } }
                "world_clay_color" => { if let Some(x) = p3() { c.world_clay_color = x; } }
                "world_lod_bias" => { if let Some(x) = pf() { c.world_lod_bias = x; } }
                "lightmap_scale" => { if let Some(x) = pf() { c.lightmap_scale = x; } }
                "lightmap_gamma" => { if let Some(x) = pf() { c.lightmap_gamma = x; } }
                "lightmap_sat" => { if let Some(x) = pf() { c.lightmap_sat = x; } }
                "fullbright_mix" => { if let Some(x) = pf() { c.fullbright_mix = x; } }
                "world_bump_strength" => { if let Some(x) = pf() { c.world_bump_strength = x; } }
                "world_detail_strength" => { if let Some(x) = pf() { c.world_detail_strength = x; } }
                "world_spec_scale" => { if let Some(x) = pf() { c.world_spec_scale = x; } }
                "world_env_scale" => { if let Some(x) = pf() { c.world_env_scale = x; } }
                "water_refl_scale" => { if let Some(x) = pf() { c.water_refl_scale = x; } }
                "water_alpha_bias" => { if let Some(x) = pf() { c.water_alpha_bias = x; } }
                "water_tint" => { if let Some(x) = p3() { c.water_tint = x; } }

                "model_albedo_sat" => { if let Some(x) = pf() { c.model_albedo_sat = x; } }
                "model_albedo_scale" => { if let Some(x) = pf() { c.model_albedo_scale = x; } }
                "model_albedo_tint" => { if let Some(x) = p3() { c.model_albedo_tint = x; } }
                "model_ambient_scale" => { if let Some(x) = pf() { c.model_ambient_scale = x; } }
                "model_sun_scale" => { if let Some(x) = pf() { c.model_sun_scale = x; } }
                "model_local_key_scale" => { if let Some(x) = pf() { c.model_local_key_scale = x; } }
                "lightwarp_mix" => { if let Some(x) = pf() { c.lightwarp_mix = x; } }
                "phong_boost_scale" => { if let Some(x) = pf() { c.phong_boost_scale = x; } }
                "phong_exp_scale" => { if let Some(x) = pf() { c.phong_exp_scale = x; } }
                "rim_boost_scale" => { if let Some(x) = pf() { c.rim_boost_scale = x; } }
                "rim_exp_scale" => { if let Some(x) = pf() { c.rim_exp_scale = x; } }
                "rim_tint" => { if let Some(x) = p3() { c.rim_tint = x; } }
                "rim_ambient_add" => { if let Some(x) = pf() { c.rim_ambient_add = x; } }
                "model_env_scale" => { if let Some(x) = pf() { c.model_env_scale = x; } }
                "model_lod_bias" => { if let Some(x) = pf() { c.model_lod_bias = x; } }
                "cel_bands" => { if let Some(x) = pu() { c.cel_bands = x; } }
                "cel_softness" => { if let Some(x) = pf() { c.cel_softness = x; } }
                "uber_fx_scale" => { if let Some(x) = pf() { c.uber_fx_scale = x; } }
                "burn_fx_scale" => { if let Some(x) = pf() { c.burn_fx_scale = x; } }
                "vm_brightness" => { if let Some(x) = pf() { c.vm_brightness = x; } }
                "vm_saturation" => { if let Some(x) = pf() { c.vm_saturation = x; } }

                "dlight_intensity" => { if let Some(x) = pf() { c.dlight_intensity = x; } }
                "dlight_radius_scale" => { if let Some(x) = pf() { c.dlight_radius_scale = x; } }
                "shadow_opacity" => { if let Some(x) = pf() { c.shadow_opacity = x; } }
                "shadow_pcf_9tap" => { if let Some(x) = pb() { c.shadow_pcf_9tap = x; } }
                "shadow_filter_scale" => { if let Some(x) = pf() { c.shadow_filter_scale = x; } }
                "shadow_bias_scale" => { if let Some(x) = pf() { c.shadow_bias_scale = x; } }
                "shadow_tint_override" => { if let Some(x) = pb() { c.shadow_tint_override = x; } }
                "shadow_tint" => { if let Some(x) = p3() { c.shadow_tint = x; } }

                "fx_overbright_scale" => { if let Some(x) = pf() { c.fx_overbright_scale = x; } }
                "fx_opacity_scale" => { if let Some(x) = pf() { c.fx_opacity_scale = x; } }
                "fx_saturation" => { if let Some(x) = pf() { c.fx_saturation = x; } }
                "decal_opacity_scale" => { if let Some(x) = pf() { c.decal_opacity_scale = x; } }

                "bloom_mode" => { if let Some(x) = BloomMode::parse(val) { c.bloom_mode = x; } }
                "bloom_strength" => { if let Some(x) = pf() { c.bloom_strength = x; } }
                "bloom_threshold" => { if let Some(x) = pf() { c.bloom_threshold = x; } }
                "bloom_knee" => { if let Some(x) = pf() { c.bloom_knee = x; } }
                "bloom_clamp" => { if let Some(x) = pf() { c.bloom_clamp = x; } }
                "bloom_radius" => { if let Some(x) = pf() { c.bloom_radius = x; } }
                "bloom_tint" => { if let Some(x) = p3() { c.bloom_tint = x; } }
                "bloom_ignore_map_scale" => { if let Some(x) = pb() { c.bloom_ignore_map_scale = x; } }
                "auto_exposure" => { if let Some(x) = pb() { c.auto_exposure = x; } }
                "exposure_ev_bias" => { if let Some(x) = pf() { c.exposure_ev_bias = x; } }
                "exposure_manual" => { if let Some(x) = pf() { c.exposure_manual = x; } }
                "exposure_min_override" => { if let Some(x) = pf() { c.exposure_min_override = x; } }
                "exposure_max_override" => { if let Some(x) = pf() { c.exposure_max_override = x; } }
                "exposure_speed_scale" => { if let Some(x) = pf() { c.exposure_speed_scale = x; } }
                "exposure_target_lum" => { if let Some(x) = pf() { c.exposure_target_lum = x; } }

                "ao_strength" => { if let Some(x) = pf() { c.ao_strength = x; } }
                "ao_radius" => { if let Some(x) = pf() { c.ao_radius = x; } }
                "ao_power" => { if let Some(x) = pf() { c.ao_power = x; } }
                "ao_bias" => { if let Some(x) = pf() { c.ao_bias = x; } }
                "outline_strength" => { if let Some(x) = pf() { c.outline_strength = x; } }
                "outline_thickness" => { if let Some(x) = pf() { c.outline_thickness = x; } }
                "outline_depth_thresh" => { if let Some(x) = pf() { c.outline_depth_thresh = x; } }
                "outline_luma_thresh" => { if let Some(x) = pf() { c.outline_luma_thresh = x; } }
                "outline_color" => { if let Some(x) = p3() { c.outline_color = x; } }
                "outline_affect_vm" => { if let Some(x) = pb() { c.outline_affect_vm = x; } }
                "dof_strength" => { if let Some(x) = pf() { c.dof_strength = x; } }
                "dof_focus_dist" => { if let Some(x) = pf() { c.dof_focus_dist = x; } }
                "dof_focus_range" => { if let Some(x) = pf() { c.dof_focus_range = x; } }
                "dof_max_blur" => { if let Some(x) = pf() { c.dof_max_blur = x; } }
                "sun_shafts_strength" => { if let Some(x) = pf() { c.sun_shafts_strength = x; } }
                "sun_shafts_density" => { if let Some(x) = pf() { c.sun_shafts_density = x; } }
                "sun_shafts_decay" => { if let Some(x) = pf() { c.sun_shafts_decay = x; } }
                "sun_shafts_tint" => { if let Some(x) = p3() { c.sun_shafts_tint = x; } }
                "depth_fog_strength" => { if let Some(x) = pf() { c.depth_fog_strength = x; } }
                "depth_fog_start" => { if let Some(x) = pf() { c.depth_fog_start = x; } }
                "depth_fog_end" => { if let Some(x) = pf() { c.depth_fog_end = x; } }
                "depth_fog_color" => { if let Some(x) = p3() { c.depth_fog_color = x; } }

                "tonemap_mode" => { if let Some(x) = TonemapMode::parse(val) { c.tonemap_mode = x; } }
                "tonemap_shoulder" => { if let Some(x) = pf() { c.tonemap_shoulder = x; } }
                "map_lut_weight_scale" => { if let Some(x) = pf() { c.map_lut_weight_scale = x; } }
                "custom_lut_path" => { c.custom_lut_path = val.to_owned(); }
                "custom_lut_weight" => { if let Some(x) = pf() { c.custom_lut_weight = x; } }
                "contrast" => { if let Some(x) = pf() { c.contrast = x; } }
                "contrast_pivot" => { if let Some(x) = pf() { c.contrast_pivot = x; } }
                "saturation" => { if let Some(x) = pf() { c.saturation = x; } }
                "vibrance" => { if let Some(x) = pf() { c.vibrance = x; } }
                "hue_shift_deg" => { if let Some(x) = pf() { c.hue_shift_deg = x; } }
                "temperature" => { if let Some(x) = pf() { c.temperature = x; } }
                "tint" => { if let Some(x) = pf() { c.tint = x; } }
                "lift" => { if let Some(x) = p3() { c.lift = x; } }
                "gamma" => { if let Some(x) = p3() { c.gamma = x; } }
                "gain" => { if let Some(x) = p3() { c.gain = x; } }
                "cas_sharpen" => { if let Some(x) = pf() { c.cas_sharpen = x; } }
                "vignette_strength" => { if let Some(x) = pf() { c.vignette_strength = x; } }
                "vignette_radius" => { if let Some(x) = pf() { c.vignette_radius = x; } }
                "vignette_softness" => { if let Some(x) = pf() { c.vignette_softness = x; } }
                "grain_strength" => { if let Some(x) = pf() { c.grain_strength = x; } }
                "grain_size" => { if let Some(x) = pf() { c.grain_size = x; } }
                "grain_colored" => { if let Some(x) = pb() { c.grain_colored = x; } }
                "chroma_aberration" => { if let Some(x) = pf() { c.chroma_aberration = x; } }
                "pixelate_scale" => { if let Some(x) = pu() { c.pixelate_scale = x.clamp(1, 16); } }
                "dither_bits" => { if let Some(x) = pu() { c.dither_bits = x.min(8); } }
                "scanline_strength" => { if let Some(x) = pf() { c.scanline_strength = x; } }
                "letterbox_aspect" => { if let Some(x) = pf() { c.letterbox_aspect = x; } }
                "custom_post_shader" => { c.custom_post_shader = val.to_owned(); }
                "rt_enabled" => { if let Some(x) = pb() { c.rt_enabled = x; } }
                "rt_refl_strength" => { if let Some(x) = pf() { c.rt_refl_strength = x; } }
                "rt_refl_roughness" => { if let Some(x) = pf() { c.rt_refl_roughness = x; } }
                "rt_water_refl" => { if let Some(x) = pf() { c.rt_water_refl = x; } }
                "rt_uber_refl" => { if let Some(x) = pf() { c.rt_uber_refl = x; } }
                "rt_wetness" => { if let Some(x) = pf() { c.rt_wetness = x; } }
                "rt_sun_shadows" => { if let Some(x) = pf() { c.rt_sun_shadows = x; } }
                "rt_shadow_softness" => { if let Some(x) = pf() { c.rt_shadow_softness = x; } }
                "rt_shadow_samples" => { if let Some(x) = pu() { c.rt_shadow_samples = x.clamp(1, 4); } }
                "rt_dlight_shadows" => { if let Some(x) = pf() { c.rt_dlight_shadows = x; } }
                "rt_ao_strength" => { if let Some(x) = pf() { c.rt_ao_strength = x; } }
                "rt_ao_radius" => { if let Some(x) = pf() { c.rt_ao_radius = x; } }
                "rt_ao_samples" => { if let Some(x) = pu() { c.rt_ao_samples = x.clamp(1, 8); } }
                "rt_gi_strength" => { if let Some(x) = pf() { c.rt_gi_strength = x; } }
                "rt_gi_radius" => { if let Some(x) = pf() { c.rt_gi_radius = x; } }
                "rt_dynamic_models" => { if let Some(x) = pb() { c.rt_dynamic_models = x; } }
                "pt_enabled" => { if let Some(x) = pb() { c.pt_enabled = x; } }
                "pt_bounces" => { if let Some(x) = pu() { c.pt_bounces = x.clamp(1, 6); } }
                "pt_spp_per_frame" => { if let Some(x) = pu() { c.pt_spp_per_frame = x.clamp(1, 16); } }
                "pt_max_accum" => { if let Some(x) = pu() { c.pt_max_accum = x.min(4096); } }
                "pt_denoise" => { if let Some(x) = pb() { c.pt_denoise = x; } }
                "pt_sun_radius_deg" => { if let Some(x) = pf() { c.pt_sun_radius_deg = x.clamp(0.05, 15.0); } }
                "pt_sun_intensity" => { if let Some(x) = pf() { c.pt_sun_intensity = x.clamp(0.0, 10.0); } }
                "pt_sky_intensity" => { if let Some(x) = pf() { c.pt_sky_intensity = x.clamp(0.0, 10.0); } }
                "pt_world_light_scale" => { if let Some(x) = pf() { c.pt_world_light_scale = x.clamp(0.0, 10.0); } }
                "pt_emissive_scale" => { if let Some(x) = pf() { c.pt_emissive_scale = x.clamp(0.0, 10.0); } }
                "pt_roughness_bias" => { if let Some(x) = pf() { c.pt_roughness_bias = x.clamp(-0.6, 0.6); } }
                "pt_firefly_clamp" => { if let Some(x) = pf() { c.pt_firefly_clamp = x.clamp(1.0, 100.0); } }
                "pt_screenshot_spp" => { if let Some(x) = pu() { c.pt_screenshot_spp = x.clamp(1, 512); } }
                _ => {}
            }
        }
        c
    }
}

/// Active runtime visual state passed into `VkRenderer::draw_frame` / `draw_and_capture`.
#[derive(Debug, Clone)]
pub struct VisualFrameState<'a> {
    pub preset: VisualPreset,
    pub config: &'a VisualConfig,
    /// When `true` (holding `\` key), forces exact untouched Vanilla rendering for instant A/B compare.
    pub compare_vanilla: bool,
    /// Optional vertical post-stage split wipe (`0.0` = off, `0.01..0.99` = Vanilla on left, Custom on right).
    pub split_wipe_x: f32,
}

impl<'a> VisualFrameState<'a> {
    #[inline]
    pub fn is_vanilla(&self) -> bool {
        self.compare_vanilla || self.preset == VisualPreset::Vanilla
    }
}

// =============================================================================
// Preset & Shader Directories (`~/.config/demforge/`)
// =============================================================================

pub fn config_root_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("demforge");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".config").join("demforge");
    }
    PathBuf::from(".demforge")
}

pub fn presets_dir() -> PathBuf {
    config_root_dir().join("presets")
}

pub fn shaders_dir() -> PathBuf {
    config_root_dir().join("shaders")
}

pub fn sanitize_preset_name(name: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == ' ' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let cleaned = cleaned.trim().to_owned();
    if cleaned.is_empty() {
        "custom".to_owned()
    } else {
        cleaned
    }
}

pub fn list_saved_presets() -> Vec<String> {
    let dir = presets_dir();
    let Ok(rd) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("cfg") {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                names.push(stem.to_owned());
            }
        }
    }
    names.sort_unstable();
    names
}

pub fn save_named_preset(name: &str, cfg: &VisualConfig) -> Result<PathBuf, String> {
    let dir = presets_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let safe = sanitize_preset_name(name);
    let path = dir.join(format!("{safe}.cfg"));
    fs::write(&path, cfg.to_cfg_string()).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(path)
}

pub fn load_named_preset(name: &str) -> Result<VisualConfig, String> {
    let safe = sanitize_preset_name(name);
    let path = presets_dir().join(format!("{safe}.cfg"));
    load_preset_file(&path)
}

pub fn load_preset_file(path: &Path) -> Result<VisualConfig, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(VisualConfig::from_cfg_string(&text))
}

pub fn delete_named_preset(name: &str) -> Result<(), String> {
    let safe = sanitize_preset_name(name);
    let path = presets_dir().join(format!("{safe}.cfg"));
    if path.exists() {
        fs::remove_file(&path).map_err(|e| format!("remove {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Resolve a `--preset <SPEC>` CLI specification into `(VisualPreset, custom_name, VisualConfig)`.
pub fn resolve_cli_preset(spec: &str) -> Result<(VisualPreset, String, VisualConfig), String> {
    let s = spec.trim();
    if s.eq_ignore_ascii_case("vanilla") {
        return Ok((VisualPreset::Vanilla, "default".to_owned(), VisualConfig::vanilla()));
    }
    if s.eq_ignore_ascii_case("upgraded") {
        return Ok((VisualPreset::Upgraded, "default".to_owned(), VisualConfig::upgraded()));
    }
    if s.eq_ignore_ascii_case("custom") {
        let cfg = load_named_preset("default").unwrap_or_else(|_| VisualConfig::vanilla());
        return Ok((VisualPreset::Custom, "default".to_owned(), cfg));
    }
    if let Some(rest) = s.strip_prefix("custom:").or_else(|| s.strip_prefix("CUSTOM:")) {
        let name = rest.trim();
        // Check built-in template names first if no saved file exists
        if let Ok(cfg) = load_named_preset(name) {
            return Ok((VisualPreset::Custom, name.to_owned(), cfg));
        }
        for (tname, ctor) in VisualConfig::built_in_templates() {
            if tname.eq_ignore_ascii_case(name) {
                return Ok((VisualPreset::Custom, (*tname).to_owned(), ctor()));
            }
        }
        return Err(format!(
            "custom preset '{name}' not found in {}",
            presets_dir().display()
        ));
    }
    // Direct file path
    let p = Path::new(s);
    if p.exists() {
        let cfg = load_preset_file(p)?;
        let stem = p
            .file_stem()
            .and_then(|x| x.to_str())
            .unwrap_or("file")
            .to_owned();
        return Ok((VisualPreset::Custom, stem, cfg));
    }
    // Fallback: saved preset by bare name
    if let Ok(cfg) = load_named_preset(s) {
        return Ok((VisualPreset::Custom, s.to_owned(), cfg));
    }
    Err(format!(
        "unknown preset '{s}' (use vanilla, upgraded, custom[:name], or path/to/preset.cfg)"
    ))
}

// =============================================================================
// Pure-Rust `.cube` & `.raw` 3D LUT Loader -> 32x32x32 RGBA8
// =============================================================================

/// Build a 32x32x32 RGBA8 identity 3D LUT (128 KiB).
pub fn identity_lut32_rgba() -> Vec<u8> {
    let mut out = vec![0u8; 32 * 32 * 32 * 4];
    for b in 0..32 {
        for g in 0..32 {
            for r in 0..32 {
                let idx = ((b * 32 + g) * 32 + r) * 4;
                out[idx] = ((r * 255 + 15) / 31) as u8;
                out[idx + 1] = ((g * 255 + 15) / 31) as u8;
                out[idx + 2] = ((b * 255 + 15) / 31) as u8;
                out[idx + 3] = 255;
            }
        }
    }
    out
}

/// Load a standard Adobe/DaVinci `.cube` 3D LUT (any cube size: 17, 32, 33, 64...) or Valve
/// Source 32x32x32 `.raw` RGB8 LUT and resample smoothly to 32x32x32 RGBA8 for `u_custom_lut`.
pub fn load_lut3d_rgba32(path: &Path) -> Result<Vec<u8>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read LUT {}: {e}", path.display()))?;
    // Valve Source 32^3 RGB8 `.raw` (exact 98304 bytes) or RGBA8 (131072 bytes)
    if bytes.len() == 32 * 32 * 32 * 3 {
        let mut out = vec![255u8; 32 * 32 * 32 * 4];
        for i in 0..(32 * 32 * 32) {
            out[i * 4] = bytes[i * 3];
            out[i * 4 + 1] = bytes[i * 3 + 1];
            out[i * 4 + 2] = bytes[i * 3 + 2];
        }
        return Ok(out);
    }
    if bytes.len() == 32 * 32 * 32 * 4
        && path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("raw"))
            .unwrap_or(false)
    {
        return Ok(bytes);
    }

    let text = std::str::from_utf8(&bytes)
        .map_err(|_| format!("LUT {} is neither 32^3 .raw nor UTF-8 .cube", path.display()))?;

    let mut size: usize = 0;
    let mut domain_min = [0.0f32; 3];
    let mut domain_max = [1.0f32; 3];
    let mut entries: Vec<[f32; 3]> = Vec::new();

    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("TITLE") {
            continue;
        }
        if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
            size = rest
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid LUT_3D_SIZE in {}", path.display()))?;
            if !(2..=129).contains(&size) {
                return Err(format!("unsupported LUT_3D_SIZE {size}"));
            }
            entries.reserve(size * size * size);
            continue;
        }
        if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
            let nums: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            if nums.len() >= 3 {
                domain_min = [nums[0], nums[1], nums[2]];
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
            let nums: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            if nums.len() >= 3 {
                domain_max = [nums[0], nums[1], nums[2]];
            }
            continue;
        }
        let mut it = line.split_whitespace();
        if let (Some(rs), Some(gs), Some(bs)) = (it.next(), it.next(), it.next()) {
            if let (Ok(r), Ok(g), Ok(b)) = (rs.parse::<f32>(), gs.parse::<f32>(), bs.parse::<f32>())
            {
                entries.push([r, g, b]);
            }
        }
    }

    if size == 0 {
        // Infer cube root if header omitted
        let n = (entries.len() as f64).cbrt().round() as usize;
        if n >= 2 && n * n * n == entries.len() {
            size = n;
        } else {
            return Err(format!("missing LUT_3D_SIZE in {}", path.display()));
        }
    }
    if entries.len() < size * size * size {
        return Err(format!(
            "LUT {} has {} entries, expected {}",
            path.display(),
            entries.len(),
            size * size * size
        ));
    }

    // Trilinearly resample (R fastest, then G, then B — standard `.cube` order) into 32^3 RGBA8.
    let sample = |r: usize, g: usize, b: usize| -> [f32; 3] {
        entries[(b * size + g) * size + r]
    };
    let span = [
        (domain_max[0] - domain_min[0]).max(1e-5),
        (domain_max[1] - domain_min[1]).max(1e-5),
        (domain_max[2] - domain_min[2]).max(1e-5),
    ];
    let max_idx = (size - 1) as f32;
    let mut out = vec![255u8; 32 * 32 * 32 * 4];

    for bz in 0..32 {
        let nb = ((bz as f32 / 31.0 - domain_min[2]) / span[2]).clamp(0.0, 1.0) * max_idx;
        let b0 = (nb.floor() as usize).min(size - 1);
        let b1 = (b0 + 1).min(size - 1);
        let fb = nb - b0 as f32;
        for gy in 0..32 {
            let ng = ((gy as f32 / 31.0 - domain_min[1]) / span[1]).clamp(0.0, 1.0) * max_idx;
            let g0 = (ng.floor() as usize).min(size - 1);
            let g1 = (g0 + 1).min(size - 1);
            let fg = ng - g0 as f32;
            for rx in 0..32 {
                let nr = ((rx as f32 / 31.0 - domain_min[0]) / span[0]).clamp(0.0, 1.0) * max_idx;
                let r0 = (nr.floor() as usize).min(size - 1);
                let r1 = (r0 + 1).min(size - 1);
                let fr = nr - r0 as f32;

                let c000 = sample(r0, g0, b0);
                let c100 = sample(r1, g0, b0);
                let c010 = sample(r0, g1, b0);
                let c110 = sample(r1, g1, b0);
                let c001 = sample(r0, g0, b1);
                let c101 = sample(r1, g0, b1);
                let c011 = sample(r0, g1, b1);
                let c111 = sample(r1, g1, b1);

                let idx = ((bz * 32 + gy) * 32 + rx) * 4;
                for ch in 0..3 {
                    let c00 = c000[ch] + (c100[ch] - c000[ch]) * fr;
                    let c10 = c010[ch] + (c110[ch] - c010[ch]) * fr;
                    let c01 = c001[ch] + (c101[ch] - c001[ch]) * fr;
                    let c11 = c011[ch] + (c111[ch] - c011[ch]) * fr;
                    let c0 = c00 + (c10 - c00) * fg;
                    let c1 = c01 + (c11 - c01) * fg;
                    let v = (c0 + (c1 - c0) * fb).clamp(0.0, 1.0);
                    out[idx + ch] = (v * 255.0 + 0.5) as u8;
                }
            }
        }
    }
    Ok(out)
}

// =============================================================================
// Layer B: Live Hot-Reloadable Custom GLSL Post-Process Shader
// =============================================================================

/// Write a documented starter GLSL 460 custom post-process shader into `~/.config/demforge/shaders/`.
pub fn write_starter_post_shader() -> Result<PathBuf, String> {
    let dir = shaders_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let path = dir.join("starter_post.frag");
    const TEMPLATE: &str = r#"#version 460
// DemForge Live Hot-Reloadable Custom Post-Process Shader (press F6 to reload!)
//
// Bound resources (exact match with built-in composite_custom.frag):
//   binding 0: sampler2D u_hdr           (1x resolved linear HDR scene)
//   binding 1: sampler2D u_bloom         (blurred HDR bloom)
//   binding 2: sampler3D u_color_lut     (map 32^3 color_correction LUT)
//   binding 3: sampler2D u_invuln_normal (POV Uber overlay normal)
//   binding 4: sampler2D u_invuln_tint   (POV Uber overlay tint)
//   binding 5: buffer ExposureState      (u_exposure.cur_exposure)
//   binding 7: sampler2D u_depth         (1x resolved Reverse-Z depth; sky <= 1/131072, world < 0.875, vm >= 0.875)
//   binding 8: sampler2D u_ao            (half-res GTAO .r = ao, .g = linear_depth)
//   binding 9: sampler3D u_custom_lut    (user 32^3 .cube/.raw LUT)
//   binding 10: uniform PostStyleUbo     (all grading/effect sliders + u_post.user_params[4] vec4s!)

layout(set = 0, binding = 0) uniform sampler2D u_hdr;
layout(set = 0, binding = 1) uniform sampler2D u_bloom;
layout(set = 0, binding = 2) uniform sampler3D u_color_lut;
layout(set = 0, binding = 3) uniform sampler2D u_invuln_normal;
layout(set = 0, binding = 4) uniform sampler2D u_invuln_tint;
layout(std430, set = 0, binding = 5) readonly buffer ExposureState {
    float cur_exposure;
    float initialized;
    float pad0;
    float pad1;
} u_exposure;
layout(set = 0, binding = 7) uniform sampler2D u_depth;
layout(set = 0, binding = 8) uniform sampler2D u_ao;
layout(set = 0, binding = 9) uniform sampler3D u_custom_lut;

layout(set = 0, binding = 10) uniform PostStyleUbo {
    vec4 bloom_params;    // x=threshold, y=knee, z=clamp, w=radius
    vec4 bloom_tint_exp;  // rgb=bloom_tint, w=ev_mult
    vec4 exp_ctrl;        // x=manual_exp, y=speed_scale, z=target_lum, w=auto_exp
    vec4 ao_params;       // x=strength, y=radius_hu, z=power, w=bias
    vec4 outline_params;  // x=strength, y=thickness, z=depth_thresh, w=luma_thresh
    vec4 outline_col_vm;  // rgb=color, w=affect_vm
    vec4 dof_params;      // x=strength, y=focus_dist, z=focus_range, w=max_blur_px
    vec4 shafts_params;   // x=strength, y=density, z=decay, w=0
    vec4 shafts_tint_sun; // rgb=tint, w=sun_vis
    vec4 sun_screen_proj; // xy=sun_uv, z=tan_half_fov_x, w=tan_half_fov_y
    vec4 depth_fog_col;   // rgb=color, w=strength
    vec4 depth_fog_range; // x=start, y=end, z=near_plane, w=split_wipe_x
    vec4 grade_a;         // x=contrast, y=pivot, z=saturation, w=vibrance
    vec4 grade_b;         // x=hue_rad, y=temp, z=tint, w=cas_sharpen
    vec4 lift_pad;        // rgb=lift, w=tonemap_shoulder
    vec4 gamma_pad;       // rgb=gamma, w=map_lut_scale
    vec4 gain_pad;        // rgb=gain, w=custom_lut_weight
    vec4 vig_grain;       // x=vig_str, y=vig_rad, z=vig_soft, w=grain_str
    vec4 fx_retro;        // x=grain_size, y=chroma_ab, z=scanlines, w=letterbox_aspect
    uvec4 modes;          // x=tonemap_mode, y=pixelate_scale, z=dither_bits, w=flags
    vec4 vp_info;         // xy=vp_size_px, zw=inv_vp_size_px
    vec4 cam_info;        // xyz=cam_pos, w=time_secs
    vec4 user_params[4];  // 16 live floats editable in the Visuals -> Custom Shader section!
} u_post;

layout(push_constant) uniform CompositePush {
    vec4 uv_bounds;     // xy = vp_uv_min, zw = vp_uv_max
    vec4 params;        // x = bloom_strength, y = fallback_exposure, z = color_lut_weight, w = 0
    vec4 overlay;       // x = pov_invuln_overlay, y = time_secs, z = tonemap_min, w = tonemap_max
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

vec3 tonemap_agx(vec3 x) {
    const mat3 agx_mat = mat3(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agx_mat_inv = mat3(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116
    );
    vec3 v = max(agx_mat * max(x, vec3(0.0)), vec3(1e-6));
    v = clamp((log2(v) + 12.47393) / 16.5, 0.0, 1.0);
    vec3 v2 = v * v;
    vec3 v4 = v2 * v2;
    v = + 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
    return pow(clamp(agx_mat_inv * v, 0.0, 1.0), vec3(2.2));
}

void main() {
    vec2 hdr_uv = mix(pc.uv_bounds.xy, pc.uv_bounds.zw, v_uv);
    vec3 hdr = texture(u_hdr, hdr_uv).rgb;
    if (pc.params.x > 0.001) {
        hdr += texture(u_bloom, clamp(v_uv, vec2(0.002), vec2(0.998))).rgb * pc.params.x * u_post.bloom_tint_exp.rgb;
    }

    float exposure = (u_post.exp_ctrl.x > 0.001)
        ? u_post.exp_ctrl.x
        : ((pc.params.x > 0.001 && pc.overlay.w > pc.overlay.z + 1e-4 && u_post.exp_ctrl.w > 0.5)
            ? clamp(u_exposure.cur_exposure, pc.overlay.z, pc.overlay.w)
            : pc.params.y);
    exposure *= u_post.bloom_tint_exp.w;

    // Example: user_params[0].x blends in a depth heatmap visualizer!
    vec3 mapped = tonemap_agx(hdr * exposure);
    float d = texture(u_depth, hdr_uv).r;
    float lin_d = (d > (1.0 / 131072.0) && d < 0.875) ? ((u_post.depth_fog_range.z * 0.875) / d) : 9999.0;
    vec3 depth_vis = vec3(exp(-lin_d / 900.0), exp(-lin_d / 1800.0), 1.0 - exp(-lin_d / 600.0));
    mapped = mix(mapped, depth_vis, clamp(u_post.user_params[0].x, 0.0, 1.0));

    out_color = vec4(mapped, 1.0);
}
"#;
    if !path.exists() {
        fs::write(&path, TEMPLATE).map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(path)
}

/// Compile a user GLSL 460 fragment shader live to Vulkan 1.3 SPIR-V using `glslangValidator`.
pub fn compile_custom_post_glsl(path: &Path) -> Result<Vec<u8>, String> {
    if !path.exists() {
        return Err(format!("shader file not found: {}", path.display()));
    }
    let tmp_spv = std::env::temp_dir().join(format!(
        "demforge_custom_post_{}.spv",
        std::process::id()
    ));
    let output = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3", "-S", "frag"])
        .arg(path)
        .arg("-o")
        .arg(&tmp_spv)
        .output()
        .map_err(|e| format!("failed to run glslangValidator: {e}"))?;

    if !output.status.success() {
        let _ = fs::remove_file(&tmp_spv);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let msg = format!("{}{}", stdout.trim(), stderr.trim());
        return Err(if msg.is_empty() {
            format!("glslangValidator exited with {}", output.status)
        } else {
            msg
        });
    }

    let spv = fs::read(&tmp_spv).map_err(|e| format!("read compiled SPIR-V: {e}"))?;
    let _ = fs::remove_file(&tmp_spv);
    if spv.len() < 20 || (spv.len() & 3) != 0 {
        return Err("compiled SPIR-V has invalid length".to_owned());
    }
    let magic = u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]);
    if magic != 0x0723_0203 {
        return Err(format!("invalid SPIR-V magic: 0x{magic:08x}"));
    }
    Ok(spv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vanilla_diff_is_empty_and_roundtrips() {
        let v = VisualConfig::vanilla();
        assert!(!v.needs_depth_resolve());
        assert!(!v.needs_world_custom_shaders());
        assert!(!v.rt_any_enabled());
        let txt = v.to_cfg_string();
        assert!(txt.lines().all(|l| l.trim().is_empty() || l.starts_with('#')));
        assert_eq!(VisualConfig::from_cfg_string(&txt), v);
    }

    #[test]
    fn rt_template_roundtrips_cleanly() {
        let rt = VisualConfig::template_ray_traced_rainy();
        assert!(rt.rt_any_enabled());
        assert!(rt.rt_inline_enabled());
        assert!(rt.rt_ao_gi_enabled());
        assert!(rt.needs_depth_resolve());
        assert!(rt.needs_world_custom_shaders());
        let txt = rt.to_cfg_string();
        let parsed = VisualConfig::from_cfg_string(&txt);
        assert_eq!(parsed, rt);

        let pt = VisualConfig::template_path_traced_golden();
        assert!(pt.pt_active());
        assert!(pt.rt_any_enabled());
        assert_eq!(VisualConfig::from_cfg_string(&pt.to_cfg_string()), pt);
    }

    #[test]
    fn custom_config_roundtrips_cleanly() {
        let mut c = VisualConfig::template_sin_city();
        c.user_params[0] = 0.42;
        c.user_params[15] = -1.25;
        c.custom_lut_path = "/tmp/film.cube".to_owned();
        c.custom_post_shader = "/tmp/my.frag".to_owned();
        let txt = c.to_cfg_string();
        let parsed = VisualConfig::from_cfg_string(&txt);
        assert_eq!(parsed.tonemap_mode, c.tonemap_mode);
        assert_eq!(parsed.bloom_mode, c.bloom_mode);
        assert!((parsed.world_albedo_sat - c.world_albedo_sat).abs() < 1e-4);
        assert!((parsed.user_params[0] - 0.42).abs() < 1e-4);
        assert!((parsed.user_params[15] + 1.25).abs() < 1e-4);
        assert_eq!(parsed.custom_lut_path, c.custom_lut_path);
        assert_eq!(parsed.custom_post_shader, c.custom_post_shader);
    }

    #[test]
    fn cube_lut_parser_identity() {
        let mut cube = String::from("TITLE \"Test\"\nLUT_3D_SIZE 2\n");
        for b in [0.0f32, 1.0] {
            for g in [0.0f32, 1.0] {
                for r in [0.0f32, 1.0] {
                    cube.push_str(&format!("{r} {g} {b}\n"));
                }
            }
        }
        let tmp = std::env::temp_dir().join("demforge_test_id.cube");
        fs::write(&tmp, cube).unwrap();
        let data = load_lut3d_rgba32(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(data.len(), 32 * 32 * 32 * 4);
        assert_eq!(&data[0..4], &[0, 0, 0, 255]);
        let last = (32 * 32 * 32 - 1) * 4;
        assert_eq!(&data[last..last + 4], &[255, 255, 255, 255]);
    }
}
