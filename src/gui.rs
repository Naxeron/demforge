//! Native Vulkan 1.3 `egui` NLE Studio Workspace for `demforge-view`:
//! - Top Studio Bar: branding, panel toggles, active demo badge, camera selector, export menu, FPS
//! - Left Panel: Media Pool (full folder/demo browser with search, sort, parallel highlight scan)
//!   & Highlights (auto-detected plays with one-click jump + add to Sequence)
//! - Center Program Monitor: framed 3D Vulkan viewport (exact pixel rect!), live TF2 killfeed,
//!   or Welcome / Quick-Open screen when launched with no demo
//! - Right Panel: Inspector (camera FOV/speed, In/Out cut tool, clip editor), Sequence cut-list,
//!   and live RED/BLU Players roster
//! - Bottom Panel: Multi-track zoomable NLE timeline (Time Ruler, V1 Demo, S1 Clips, E1 Events)

use crate::analyzer::HighlightKind;
use crate::audio::{AudioConfig, AudioTelemetry, HitsoundPreset, KillsoundPreset};
use crate::browser::{
    format_unix_date, DemoEntry, DemoSort, DirEntryItem, SequenceClip,
};
use crate::bsp::BspTree;
use crate::hud_assets::Tf2HudAssets;
use crate::math::{project_world_to_screen, source_angles_forward, source_fov_43_to_fov_y, Mat4};
use crate::timeline::{CombatTextKind, DemoTimeline, SampledFrame};
use crate::vgui2::{DiscoveredHud, HudProfile};
use crate::visuals::{BloomMode, TonemapMode, VisualConfig, VisualPreset};
use egui::{
    Align, Color32, CornerRadius, FontFamily, FontId, Layout, Pos2, Rect, Sense, Stroke,
    StrokeKind, Vec2,
};
use std::collections::HashMap;
use std::path::PathBuf;

/// Live background pre-warm / GPU VRAM residency status for a clip in the NLE Sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ClipReadyState {
    #[default]
    Cold,
    Loading,
    Uploading,
    Ready,
}

/// Bottom timeline view mode: single active demo ruler vs. unified multi-demo Sequence montage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TimelineViewMode {
    #[default]
    Demo,
    Sequence,
}

/// Compute contiguous `[start_sec, end_sec]` montage intervals for every clip in `clips`.
pub fn sequence_clip_ranges(clips: &[SequenceClip], default_tick_dt: f32) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(clips.len());
    let mut acc = 0.0f64;
    for c in clips {
        let dur = c.duration_secs(default_tick_dt).max(0.01);
        out.push((acc, acc + dur));
        acc += dur;
    }
    out
}

/// Total montage duration in seconds across all clips in `clips`.
pub fn sequence_total_secs(clips: &[SequenceClip], default_tick_dt: f32) -> f64 {
    clips
        .iter()
        .map(|c| c.duration_secs(default_tick_dt).max(0.01))
        .sum()
}

/// Map a continuous montage timestamp `seq_secs` to `(clip_idx, exact_tick_f)`.
pub fn sequence_pos_from_time(
    clips: &[SequenceClip],
    seq_secs: f64,
    default_tick_dt: f32,
) -> Option<(usize, f64)> {
    if clips.is_empty() {
        return None;
    }
    let target = seq_secs.max(0.0);
    let mut acc = 0.0f64;
    for (i, c) in clips.iter().enumerate() {
        let dur = c.duration_secs(default_tick_dt).max(0.01);
        if target <= acc + dur || i + 1 == clips.len() {
            let local_s = (target - acc).clamp(0.0, dur);
            let frac = (local_s / dur).clamp(0.0, 1.0);
            let span_t = (c.end_tick - c.start_tick).max(1) as f64;
            let tick_f = c.start_tick as f64 + frac * span_t;
            return Some((i, tick_f.clamp(c.start_tick as f64, c.end_tick as f64)));
        }
        acc += dur;
    }
    None
}

/// Map `(clip_idx, tick_f)` back to its continuous montage playhead timestamp in seconds.
pub fn sequence_time_from_pos(
    clips: &[SequenceClip],
    clip_idx: usize,
    tick_f: f64,
    default_tick_dt: f32,
) -> f64 {
    if clips.is_empty() {
        return 0.0;
    }
    let ci = clip_idx.min(clips.len() - 1);
    let mut acc = 0.0f64;
    for c in &clips[..ci] {
        acc += c.duration_secs(default_tick_dt).max(0.01);
    }
    let c = &clips[ci];
    let dur = c.duration_secs(default_tick_dt).max(0.01);
    let span_t = (c.end_tick - c.start_tick).max(1) as f64;
    let frac = ((tick_f - c.start_tick as f64) / span_t).clamp(0.0, 1.0);
    acc + frac * dur
}

pub const SPEEDS: &[f64] = &[0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0];

// Crisp DaVinci-inspired dark studio palette
const BG_TOPBAR: Color32 = Color32::from_rgb(15, 19, 27);
const BG_PANEL: Color32 = Color32::from_rgb(18, 22, 31);
const BG_CARD: Color32 = Color32::from_rgb(25, 31, 43);
const BG_CARD_ACTIVE: Color32 = Color32::from_rgb(38, 46, 62);
const BG_TRACK: Color32 = Color32::from_rgb(14, 18, 25);
const BG_RULER: Color32 = Color32::from_rgb(20, 25, 35);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(42, 52, 69);
const ACCENT_AMBER: Color32 = Color32::from_rgb(242, 140, 40);
const ACCENT_EMERALD: Color32 = Color32::from_rgb(76, 214, 142);
const ACCENT_BLUE: Color32 = Color32::from_rgb(88, 158, 240);
const ACCENT_RED: Color32 = Color32::from_rgb(232, 86, 76);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(232, 238, 248);
const TEXT_SECONDARY: Color32 = Color32::from_rgb(154, 168, 190);
const TEXT_MUTED: Color32 = Color32::from_rgb(108, 122, 146);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMode {
    Pov,
    Free,
    Follow,
}

impl CameraMode {
    pub fn label(self) -> &'static str {
        match self {
            CameraMode::Pov => "POV",
            CameraMode::Free => "Free",
            CameraMode::Follow => "Follow",
        }
    }
}

/// Active free-cam pose passed into `build_ui` so world-space overlays project with exact
/// zero-lag current-frame camera matrices identical to the Vulkan 3D pass.
#[derive(Debug, Clone, Copy, Default)]
pub struct CameraPoseInput {
    pub free_pos: [f32; 3],
    pub free_pitch: f32,
    pub free_yaw: f32,
}

/// Resolve the active camera `(pos, pitch, yaw, active_fov, pov_zoomed)` identically for both
/// the Vulkan 3D render pass and in-world HUD overlays (zero projection drift!).
pub fn resolve_active_camera(
    cam_mode: CameraMode,
    sampled: &SampledFrame,
    follow_entity: u8,
    free_pose: CameraPoseInput,
    fov_deg: f32,
) -> ([f32; 3], f32, f32, f32, bool) {
    let (cam_pos, cam_pitch, cam_yaw) = match cam_mode {
        CameraMode::Pov => {
            let mut pos = sampled.pov_origin;
            if pos == [0.0; 3] {
                if let Some(p) = sampled.players.iter().find(|p| p.is_pov()) {
                    pos = [p.origin[0], p.origin[1], p.origin[2] + 68.0];
                }
            }
            (pos, sampled.pov_angles[0], sampled.pov_angles[1])
        }
        CameraMode::Free => (free_pose.free_pos, free_pose.free_pitch, free_pose.free_yaw),
        CameraMode::Follow => {
            if let Some(p) = sampled
                .players
                .iter()
                .find(|p| p.entity_id == follow_entity && p.is_alive())
                .or_else(|| sampled.players.iter().find(|p| p.is_alive()))
            {
                let fwd = source_angles_forward(p.pitch * 0.4, p.yaw);
                let pos = [
                    p.origin[0] - fwd[0] * 135.0,
                    p.origin[1] - fwd[1] * 135.0,
                    p.origin[2] + 82.0 - fwd[2] * 60.0,
                ];
                (pos, (p.pitch * 0.4 + 10.0).clamp(-85.0, 85.0), p.yaw)
            } else {
                (free_pose.free_pos, free_pose.free_pitch, free_pose.free_yaw)
            }
        }
    };

    let pov_zoomed = cam_mode == CameraMode::Pov
        && {
            let active_player = if sampled.pov_obs_mode == 4 && sampled.pov_obs_target != 0 {
                sampled
                    .players
                    .iter()
                    .find(|p| p.entity_id == sampled.pov_obs_target)
            } else {
                sampled.players.iter().find(|p| p.is_pov())
            };
            active_player
                .map(|p| p.is_alive() && p.is_zoomed())
                .unwrap_or(false)
        };
    // Exact Valve Source Engine 4:3 horizontal FOV -> vertical FOV conversion:
    // Prefer live interpolated `DT_BasePlayer::m_iFOV` (handles smooth 0.1s Sniper zoom spline,
    // Huntsman zoom, Demoman charge FOV), while ensuring first-person spectated (`OBS_MODE_IN_EYE`)
    // Snipers (whose local-only `DT_Local::m_flFOVRate`/`m_iFOV` may not be networked) still zoom to 20°!
    let is_spec_in_eye = sampled.pov_obs_mode == 4 && sampled.pov_obs_target != 0;
    let active_fov_43 = if cam_mode == CameraMode::Pov
        && sampled.pov_hud.active_fov_43 >= 10.0
        && !(pov_zoomed && is_spec_in_eye && sampled.pov_hud.active_fov_43 >= 60.0)
    {
        sampled.pov_hud.active_fov_43
    } else if pov_zoomed {
        20.0
    } else {
        fov_deg
    };
    let active_fov = source_fov_43_to_fov_y(active_fov_43);
    (cam_pos, cam_pitch, cam_yaw, active_fov, pov_zoomed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftTab {
    MediaPool,
    Highlights,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightTab {
    Inspector,
    Visuals,
    Sequence,
    Players,
}

/// Summary stats of the currently uploaded BSP map shown in the Inspector.
#[derive(Debug, Clone, Default)]
pub struct LoadedMapStats {
    pub map_name: String,
    pub has_bsp: bool,
    pub triangles: usize,
    pub textures: usize,
    pub static_props: usize,
    pub missing_textures: usize,
}

/// Persistent UI state owned by the studio viewer.
pub struct GuiState {
    pub visible: bool,
    pub show_left: bool,
    pub show_right: bool,
    pub show_timeline: bool,
    pub left_tab: LeftTab,
    pub right_tab: RightTab,

    // Demo browser / Media Pool state
    pub tf_dir: Option<PathBuf>,
    pub tf_dir_input: String,
    pub browser_dir: PathBuf,
    pub browser_dir_input: String,
    pub subdirs: Vec<DirEntryItem>,
    pub demo_entries: Vec<DemoEntry>,
    pub search_query: String,
    pub sort_mode: DemoSort,
    pub batch_scanning: bool,
    pub batch_scan_progress: String,

    // Active demo & async loading status
    pub current_demo_path: Option<PathBuf>,
    pub loading_message: Option<String>,
    pub map_stats: LoadedMapStats,

    // Highlight & viewport preferences
    pub pov_highlights_only: bool,
    pub fov_deg: f32,
    pub vm_fov_deg: f32,
    pub fly_speed: f32,
    pub show_class_models: bool,
    pub show_viewmodel: bool,
    pub min_viewmodels: bool,
    pub show_wearables: bool,
    pub show_player_shadows: bool,
    pub show_combat_fx: bool,
    pub show_bloom: bool,
    pub show_tf2_hud: bool,
    pub vgui_hud_active: bool,
    pub hud_profile: HudProfile,
    pub hud_minmode: bool,
    /// `0` = Auto (show Casual 12v12 bar on matchmaking demos), `1` = Always On, `-1` = Always Off (`tf_use_match_hud 0`).
    pub match_hud_mode: i8,
    /// Render live 3D class model in the HUD portrait (`cl_hud_playerclass_use_playermodel 1`).
    pub show_3d_class_portrait: bool,
    pub hud_show_crosshair: bool,
    pub discovered_huds: Vec<DiscoveredHud>,
    pub show_damage_numbers: bool,
    pub batch_damage_numbers: bool,
    pub damage_batch_window: f32,
    pub damage_text_rgb: [u8; 3],
    pub show_killfeed: bool,
    pub show_sightlines: bool,

    // Visual presets & raw Custom shader/post-processing sandbox
    pub visual_preset: VisualPreset,
    pub visual_vanilla: VisualConfig,
    pub visual_upgraded: VisualConfig,
    pub visual_custom: VisualConfig,
    pub custom_preset_name: String,
    pub saved_presets: Vec<String>,
    pub compare_vanilla_held: bool,
    pub compare_split_x: f32,
    pub custom_shader_status: Option<Result<String, String>>,
    pub custom_lut_status: Option<Result<String, String>>,
    pub rt_supported: bool,
    pub rt_dyn_tris: u32,
    pub rt_instances: u32,
    pub pt_accum_spp: u32,
    pub pt_target_spp: u32,

    // Editing / Timeline state
    pub mark_in: Option<i32>,
    pub mark_out: Option<i32>,
    pub sequence: Vec<SequenceClip>,
    pub selected_clip_id: Option<u64>,
    pub next_clip_id: u64,
    pub playing_sequence: bool,
    pub seq_play_index: usize,
    pub timeline_mode: TimelineViewMode,
    pub clip_ready_states: HashMap<u64, ClipReadyState>,
    /// `(resident_maps, max_maps, resident_demos, max_demos)` in `VkRenderer` GPU Scene Bank.
    pub gpu_slot_stats: (usize, usize, usize, usize),
    pub seq_timeline_zoom: f32,
    pub seq_timeline_scroll: f32,
    pub timeline_zoom: f32,
    pub timeline_scroll: f32, // normalized [0..1] start of visible window
    pub timeline_follow_playhead: bool,

    // Live vanilla TF2 HUD assets (fonts, killfeed icons, sniper scope)
    pub hud_assets: Tf2HudAssets,

    // Native low-latency audio mixer configuration & live RT telemetry
    pub audio: AudioConfig,
    pub audio_telemetry: AudioTelemetry,

    // Status toast & telemetry
    pub status_toast: Option<String>,
    pub toast_age_secs: f32,
    pub fps: f64,
    pub frame_ms: f64,

    // Per-frame fast-path caches (managed internally by `gui.rs`)
    pub has_active_damage_numbers: bool,
    pub damage_los_cache: Vec<u8>,
    pub damage_los_tl_ptr: usize,
    pub tf_demos_dir_cache: Option<(PathBuf, Option<PathBuf>)>,
}

impl GuiState {
    pub fn set_toast(&mut self, msg: impl Into<String>) {
        self.status_toast = Some(msg.into());
        self.toast_age_secs = 0.0;
    }

    #[inline]
    pub fn active_visual_config(&self) -> &VisualConfig {
        match self.visual_preset {
            VisualPreset::Vanilla => &self.visual_vanilla,
            VisualPreset::Upgraded => &self.visual_upgraded,
            VisualPreset::Custom => &self.visual_custom,
        }
    }
}

/// Actions emitted by UI interactions for the viewer loop to execute cleanly.
#[derive(Default)]
pub struct GuiActions {
    pub viewport_rect_points: Option<Rect>,
    pub seek_tick: Option<f64>,
    pub toggle_play: bool,
    pub set_speed_idx: Option<usize>,
    pub set_cam_mode: Option<CameraMode>,
    pub snap_free_to_pov: bool,
    pub follow_entity: Option<u8>,
    pub jump_highlight_dir: Option<isize>,
    pub toggle_vsync: bool,
    pub toggle_pov_filter: bool,
    pub export_vdm: bool,
    pub export_json: bool,
    pub export_sequence_vdm: bool,
    pub export_sequence_json: bool,
    pub load_demo: Option<PathBuf>,
    pub navigate_dir: Option<PathBuf>,
    pub refresh_dir: bool,
    pub set_tf_dir: Option<PathBuf>,
    pub set_hud_profile: Option<HudProfile>,
    pub set_hud_minmode: Option<bool>,
    pub reload_vgui_hud: bool,
    pub start_batch_scan: bool,
    pub resort_demos: bool,
    pub mark_in_now: bool,
    pub mark_out_now: bool,
    pub clear_in_out: bool,
    pub add_range_clip: bool,
    pub add_highlight_clip: Option<usize>,
    pub add_all_highlights_to_seq: bool,
    pub jump_sequence_clip: Option<u64>,
    pub seek_sequence_pos: Option<(usize, f64)>,
    pub toggle_play_sequence: bool,
    pub set_visual_preset: Option<VisualPreset>,
    pub save_custom_preset: Option<String>,
    pub load_custom_preset: Option<String>,
    pub delete_custom_preset: Option<String>,
    pub refresh_visual_presets: bool,
    pub apply_custom_lut: Option<String>,
    pub reload_custom_post_shader: bool,
    pub clear_custom_post_shader: bool,
    pub create_starter_post_shader: bool,
    pub copy_preset_cfg: bool,
    pub reset_pt_accum: bool,
}

/// Apply our crisp DaVinci-style dark NLE studio visuals once on startup.
pub fn configure_style(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_PANEL;
    visuals.panel_fill = BG_PANEL;
    visuals.faint_bg_color = BG_CARD;
    visuals.extreme_bg_color = BG_TRACK;
    visuals.selection.bg_fill = ACCENT_AMBER;
    visuals.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(30, 37, 51);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(30, 37, 51);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(48, 60, 80));
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(44, 54, 74);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(44, 54, 74);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(95, 118, 152));
    visuals.widgets.active.weak_bg_fill = ACCENT_AMBER;
    visuals.widgets.active.bg_fill = ACCENT_AMBER;
    visuals.window_corner_radius = CornerRadius::same(6);
    ctx.set_visuals(visuals);
}

#[allow(clippy::too_many_arguments)]
pub fn build_ui(
    root_ui: &mut egui::Ui,
    gui: &mut GuiState,
    timeline: Option<&DemoTimeline>,
    sampled: &SampledFrame,
    cur_tick: f64,
    playing: bool,
    speed_idx: usize,
    cam_mode: CameraMode,
    follow_entity: u8,
    free_pose: CameraPoseInput,
    bsp_tree: Option<&BspTree>,
    vsync: bool,
) -> GuiActions {
    let mut actions = GuiActions::default();
    gui.has_active_damage_numbers = false;

    // Fullscreen monitor mode (`H` / `F1` hides chrome completely)
    if !gui.visible {
        if !gui.vgui_hud_active {
            if let Some(tl) = timeline {
                let r = root_ui.max_rect();
                if gui.show_damage_numbers {
                    paint_world_damage_numbers(
                        root_ui,
                        r,
                        tl,
                        sampled,
                        cur_tick,
                        cam_mode,
                        follow_entity,
                        free_pose,
                        gui,
                        bsp_tree,
                    );
                }
                if gui.show_tf2_hud && cam_mode == CameraMode::Pov {
                    paint_tf2_hud_overlay(root_ui, r, tl, sampled, cur_tick, &gui.hud_assets);
                }
                // Paint only a whisper-quiet floating killfeed in fullscreen if enabled
                if gui.show_killfeed {
                    paint_killfeed_overlay(root_ui, r, tl, cur_tick as i32, &gui.hud_assets);
                }
            }
        }
        return actions;
    }

    // -------------------------------------------------------------------------
    // 1. TOP STUDIO HEADER BAR
    // -------------------------------------------------------------------------
    egui::Panel::top("studio_top_bar")
        .exact_size(36.0)
        .frame(
            egui::Frame::new()
                .fill(BG_TOPBAR)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .inner_margin(egui::Margin::symmetric(10, 5)),
        )
        .show(root_ui, |ui| {
            ui.horizontal_centered(|ui| {
                // Studio brand
                ui.label(
                    egui::RichText::new("DEMFORGE")
                        .strong()
                        .size(14.0)
                        .color(ACCENT_AMBER),
                );
                ui.label(
                    egui::RichText::new("STUDIO")
                        .size(10.5)
                        .strong()
                        .color(TEXT_MUTED),
                );
                ui.separator();

                // Workspace panel toggles (subtle studio pills, reserving bright amber for transport/brand)
                panel_toggle_pill(ui, &mut gui.show_left, "Media Pool", "Toggle Media Pool (F2)");
                panel_toggle_pill(ui, &mut gui.show_right, "Inspector", "Toggle Inspector (F3)");
                panel_toggle_pill(ui, &mut gui.show_timeline, "Timeline", "Toggle Timeline (F4)");

                ui.separator();

                // Active demo / map indicator
                if let Some(tl) = timeline {
                    let fname = gui
                        .current_demo_path
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    ui.label(
                        egui::RichText::new(&tl.header.map_name)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    let badge = if tl.is_stv { "STV" } else { "POV" };
                    ui.label(
                        egui::RichText::new(format!("[{badge}]"))
                            .small()
                            .color(ACCENT_BLUE),
                    );
                    if !fname.is_empty() {
                        ui.label(egui::RichText::new(fname).small().color(TEXT_MUTED));
                    }

                    ui.separator();

                    // Camera mode switcher
                    for (m, key) in [
                        (CameraMode::Pov, "1"),
                        (CameraMode::Free, "2"),
                        (CameraMode::Follow, "3"),
                    ] {
                        if ui
                            .selectable_label(cam_mode == m, format!("{key}: {}", m.label()))
                            .clicked()
                        {
                            actions.set_cam_mode = Some(m);
                        }
                    }

                    ui.separator();

                    // Visual preset quick-switch (F5 to cycle, hold \ for live Vanilla compare)
                    for p in [
                        VisualPreset::Vanilla,
                        VisualPreset::Upgraded,
                        VisualPreset::Custom,
                    ] {
                        if ui
                            .selectable_label(gui.visual_preset == p, p.label())
                            .on_hover_text("Visual preset (F5 cycles, hold \\ for Vanilla compare)")
                            .clicked()
                        {
                            actions.set_visual_preset = Some(p);
                        }
                    }
                    if gui.compare_vanilla_held {
                        ui.label(
                            egui::RichText::new("[VANILLA]")
                                .strong()
                                .small()
                                .color(ACCENT_AMBER),
                        );
                    } else if gui.visual_preset == VisualPreset::Custom
                        && gui.visual_custom.pt_enabled
                        && gui.rt_supported
                    {
                        let badge = if gui.pt_target_spp == 0 {
                            format!("[PT {} spp]", gui.pt_accum_spp)
                        } else if gui.pt_accum_spp >= gui.pt_target_spp {
                            format!("[PT {} spp ✓]", gui.pt_accum_spp)
                        } else {
                            format!("[PT {}/{}]", gui.pt_accum_spp, gui.pt_target_spp)
                        };
                        ui.label(
                            egui::RichText::new(badge)
                                .monospace()
                                .strong()
                                .small()
                                .color(ACCENT_AMBER),
                        );
                    }
                } else {
                    ui.label(
                        egui::RichText::new("No demo loaded — pick one from Media Pool")
                            .small()
                            .color(TEXT_MUTED),
                    );
                }

                // Right-aligned Export, Fullscreen, VSync, FPS
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{:.0} FPS ({:.1} ms)", gui.fps, gui.frame_ms))
                            .monospace()
                            .small()
                            .color(ACCENT_EMERALD),
                    );
                    ui.separator();

                    let vs_label = if vsync { "VSync: ON" } else { "Uncapped" };
                    if ui.selectable_label(vsync, vs_label).clicked() {
                        actions.toggle_vsync = true;
                    }

                    // Compact live Audio Mute + stereo VU bar + volume popover
                    if gui.audio_telemetry.backend != "Disabled" {
                        ui.separator();
                        let muted = gui.audio.muted;
                        let vol_pct = (gui.audio.master_vol * 100.0).round() as i32;
                        let lbl = if muted {
                            "Mute".to_string()
                        } else {
                            format!("Vol {vol_pct}%")
                        };
                        if ui
                            .selectable_label(!muted, egui::RichText::new(lbl).small().monospace())
                            .on_hover_text("Click to mute/unmute audio (shortcut: M) — adjust mixer in Inspector")
                            .clicked()
                        {
                            gui.audio.muted = !gui.audio.muted;
                        }
                        draw_mini_vu_meter(
                            ui,
                            if muted { 0.0 } else { gui.audio_telemetry.peak_l },
                            if muted { 0.0 } else { gui.audio_telemetry.peak_r },
                        );
                    }

                    if timeline.is_some() {
                        if ui
                            .button("Full (H)")
                            .on_hover_text("Hide panels for fullscreen 3D monitor (H or F1)")
                            .clicked()
                        {
                            gui.visible = false;
                        }

                        ui.menu_button("Export", |ui| {
                            if ui
                                .button("Export Highlights (.vdm)")
                                .on_hover_text("Write TF2 auto-skip .vdm next to demo")
                                .clicked()
                            {
                                actions.export_vdm = true;
                                ui.close();
                            }
                            if ui
                                .button("Export Highlights (.json)")
                                .on_hover_text("Write highlight timeline JSON next to demo")
                                .clicked()
                            {
                                actions.export_json = true;
                                ui.close();
                            }
                            ui.separator();
                            let has_seq = !gui.sequence.is_empty();
                            if ui
                                .add_enabled(has_seq, egui::Button::new("Export Sequence (.vdm)"))
                                .clicked()
                            {
                                actions.export_sequence_vdm = true;
                                ui.close();
                            }
                            if ui
                                .add_enabled(has_seq, egui::Button::new("Export Sequence (.json)"))
                                .clicked()
                            {
                                actions.export_sequence_json = true;
                                ui.close();
                            }
                        });
                    }
                });
            });
        });

    // -------------------------------------------------------------------------
    // 2. BOTTOM MULTI-TRACK NLE TIMELINE DOCK
    // -------------------------------------------------------------------------
    if gui.show_timeline {
        let dock_h = if timeline.is_some() { 184.0 } else { 44.0 };
        egui::Panel::bottom("studio_timeline_dock")
            .resizable(timeline.is_some())
            .default_size(dock_h)
            .size_range(if timeline.is_some() {
                148.0..=300.0
            } else {
                44.0..=44.0
            })
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10, 6)),
            )
            .show(root_ui, |ui| {
                if gui.timeline_mode == TimelineViewMode::Sequence && !gui.sequence.is_empty() {
                    draw_sequence_nle_timeline(
                        ui,
                        gui,
                        timeline,
                        cur_tick,
                        playing,
                        &mut actions,
                    );
                } else if let Some(tl) = timeline {
                    draw_nle_timeline(ui, gui, tl, cur_tick, playing, speed_idx, &mut actions);
                } else {
                    ui.horizontal_centered(|ui| {
                        ui.label(
                            egui::RichText::new("TIMELINE")
                                .strong()
                                .small()
                                .color(TEXT_MUTED),
                        );
                        ui.separator();
                        ui.label(
                            egui::RichText::new(
                                "Open a .dem file from the Media Pool or drop one here to load tracks, highlights, and cut markers.",
                            )
                            .small()
                            .color(TEXT_SECONDARY),
                        );
                    });
                }
            });
    }

    // -------------------------------------------------------------------------
    // 3. LEFT PANEL: MEDIA POOL (DEMO BROWSER) & HIGHLIGHTS
    // -------------------------------------------------------------------------
    if gui.show_left {
        egui::Panel::left("studio_left_panel")
            .resizable(true)
            .default_size(320.0)
            .size_range(250.0..=480.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::same(8)),
            )
            .show(root_ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(
                            gui.left_tab == LeftTab::MediaPool,
                            format!("Media Pool ({})", gui.demo_entries.len()),
                        )
                        .clicked()
                    {
                        gui.left_tab = LeftTab::MediaPool;
                    }
                    let hl_count = timeline.map(|t| t.highlights.len()).unwrap_or(0);
                    if ui
                        .selectable_label(
                            gui.left_tab == LeftTab::Highlights,
                            format!("Highlights ({hl_count})"),
                        )
                        .clicked()
                    {
                        gui.left_tab = LeftTab::Highlights;
                    }
                });
                ui.separator();

                match gui.left_tab {
                    LeftTab::MediaPool => draw_media_pool(ui, gui, &mut actions),
                    LeftTab::Highlights => draw_highlights_tab(ui, gui, timeline, &mut actions),
                }
            });
    }

    // -------------------------------------------------------------------------
    // 4. RIGHT PANEL: INSPECTOR, SEQUENCE CUT-LIST & LIVE PLAYERS
    // -------------------------------------------------------------------------
    if gui.show_right {
        egui::Panel::right("studio_right_panel")
            .resizable(true)
            .default_size(278.0)
            .size_range(235.0..=420.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::same(8)),
            )
            .show(root_ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(gui.right_tab == RightTab::Inspector, "Inspector")
                        .clicked()
                    {
                        gui.right_tab = RightTab::Inspector;
                    }
                    if ui
                        .selectable_label(gui.right_tab == RightTab::Visuals, "Visuals")
                        .clicked()
                    {
                        gui.right_tab = RightTab::Visuals;
                    }
                    if ui
                        .selectable_label(
                            gui.right_tab == RightTab::Sequence,
                            format!("Seq ({})", gui.sequence.len()),
                        )
                        .clicked()
                    {
                        gui.right_tab = RightTab::Sequence;
                    }
                    let alive_cnt = sampled
                        .players
                        .iter()
                        .filter(|p| p.is_alive() && (p.team == 2 || p.team == 3))
                        .count();
                    if ui
                        .selectable_label(
                            gui.right_tab == RightTab::Players,
                            format!("Players ({alive_cnt})"),
                        )
                        .clicked()
                    {
                        gui.right_tab = RightTab::Players;
                    }
                });
                ui.separator();

                match gui.right_tab {
                    RightTab::Inspector => {
                        draw_inspector_tab(ui, gui, timeline, cam_mode, &mut actions);
                    }
                    RightTab::Visuals => {
                        draw_visuals_tab(ui, gui, &mut actions);
                    }
                    RightTab::Sequence => {
                        draw_sequence_tab(ui, gui, timeline, &mut actions);
                    }
                    RightTab::Players => {
                        draw_players_tab(ui, timeline, sampled, cam_mode, follow_entity, &mut actions);
                    }
                }
            });
    }

    // -------------------------------------------------------------------------
    // 5. CENTER PANEL: FRAMED 3D PROGRAM MONITOR OR WELCOME SCREEN
    // -------------------------------------------------------------------------
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show(root_ui, |ui| {
            let full_rect = ui.max_rect();

            if let Some(tl) = timeline {
                // Reserve a crisp 4px dark monitor bezel around the live Vulkan viewport
                let monitor_rect = full_rect.shrink(4.0);
                if monitor_rect.width() > 32.0 && monitor_rect.height() > 32.0 {
                    actions.viewport_rect_points = Some(monitor_rect);

                    // Crisp 1px monitor frame border
                    ui.painter().rect_stroke(
                        monitor_rect,
                        CornerRadius::same(3),
                        Stroke::new(1.0, BORDER_SUBTLE),
                        StrokeKind::Outside,
                    );

                    // Fallback egui HUD overlays only when native VGUI2 engine is inactive
                    if !gui.vgui_hud_active {
                        if gui.show_damage_numbers {
                            paint_world_damage_numbers(
                                ui,
                                monitor_rect,
                                tl,
                                sampled,
                                cur_tick,
                                cam_mode,
                                follow_entity,
                                free_pose,
                                gui,
                                bsp_tree,
                            );
                        }

                        if gui.show_tf2_hud && cam_mode == CameraMode::Pov {
                            paint_tf2_hud_overlay(ui, monitor_rect, tl, sampled, cur_tick, &gui.hud_assets);
                        }

                        if gui.show_killfeed {
                            paint_killfeed_overlay(ui, monitor_rect, tl, cur_tick as i32, &gui.hud_assets);
                        }
                    }

                    // Missing BSP notice (entity-only fallback still works cleanly!)
                    if !gui.map_stats.has_bsp && gui.loading_message.is_none() {
                        let pill_pos = Pos2::new(monitor_rect.left() + 10.0, monitor_rect.top() + 10.0);
                        paint_badge_pill(
                            ui,
                            pill_pos,
                            &format!(
                                "Map '{}.bsp' not found in tf/maps — 3D entities preview",
                                tl.header.map_name
                            ),
                            Color32::from_rgba_unmultiplied(180, 95, 20, 215),
                            Color32::WHITE,
                        );
                    }

                    // Subtle bottom-left camera/hint badge inside monitor
                    let cam_hint = match cam_mode {
                        CameraMode::Pov => format!("POV  ·  {:.0}° FOV  ·  2: Free-Cam", gui.fov_deg),
                        CameraMode::Free => format!(
                            "FREE-CAM  ·  {:.0}° FOV  ·  RMB drag or Tab to look, WASD+Space/Q to fly",
                            gui.fov_deg
                        ),
                        CameraMode::Follow => {
                            let pname = tl
                                .player_names
                                .get(follow_entity as usize)
                                .filter(|s| !s.is_empty())
                                .map(|s| s.as_str())
                                .unwrap_or("Player");
                            format!("FOLLOW: {pname}  ·  [ / ] cycle players")
                        }
                    };
                    paint_badge_pill(
                        ui,
                        Pos2::new(monitor_rect.left() + 10.0, monitor_rect.bottom() - 28.0),
                        &cam_hint,
                        Color32::from_rgba_unmultiplied(12, 16, 23, 185),
                        TEXT_SECONDARY,
                    );

                    // Bottom-right status toast (reuse single shaped galley!)
                    if let Some(toast) = &gui.status_toast {
                        let p = ui.painter();
                        let galley = p.layout_no_wrap(
                            toast.clone(),
                            FontId::proportional(11.5),
                            ACCENT_EMERALD,
                        );
                        let sz = galley.size();
                        let tw = sz.x + 14.0;
                        let pos = Pos2::new(
                            (monitor_rect.right() - tw - 10.0).max(monitor_rect.left() + 10.0),
                            monitor_rect.bottom() - 28.0,
                        );
                        p.rect_filled(
                            Rect::from_min_size(pos, sz + Vec2::new(14.0, 6.0)),
                            CornerRadius::same(4),
                            Color32::from_rgba_unmultiplied(14, 28, 22, 220),
                        );
                        p.galley(pos + Vec2::new(7.0, 3.0), galley, ACCENT_EMERALD);
                    }
                }
            } else {
                // Welcome / Quick-Open Dashboard (no demo loaded yet)
                draw_welcome_screen(ui, gui, &mut actions);
            }

            // Centered async loading overlay (shows over either Welcome or Monitor)
            if let Some(msg) = &gui.loading_message {
                let center = full_rect.center();
                let box_rect = Rect::from_center_size(center, Vec2::new(340.0, 62.0));
                ui.painter().rect_filled(
                    box_rect,
                    CornerRadius::same(8),
                    Color32::from_rgba_unmultiplied(14, 18, 26, 240),
                );
                ui.painter().rect_stroke(
                    box_rect,
                    CornerRadius::same(8),
                    Stroke::new(1.5, ACCENT_AMBER),
                    StrokeKind::Inside,
                );
                ui.painter().text(
                    Pos2::new(center.x, center.y - 8.0),
                    egui::Align2::CENTER_CENTER,
                    msg,
                    FontId::proportional(13.5),
                    TEXT_PRIMARY,
                );
                ui.painter().text(
                    Pos2::new(center.x, center.y + 13.0),
                    egui::Align2::CENTER_CENTER,
                    "Parsing bitstream & uploading Vulkan map...",
                    FontId::proportional(11.0),
                    TEXT_MUTED,
                );
            }
        });

    actions
}

// =============================================================================
// MEDIA POOL (DEMO BROWSER)
// =============================================================================

fn cached_home_dir() -> Option<&'static PathBuf> {
    static HOME: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    HOME.get_or_init(|| std::env::var_os("HOME").map(PathBuf::from))
        .as_ref()
}

fn draw_media_pool(ui: &mut egui::Ui, gui: &mut GuiState, actions: &mut GuiActions) {
    // Quick bookmark chips (cached fs/env lookups — zero syscalls per frame!)
    let tf_demos_sub: Option<PathBuf> = if let Some(tf) = &gui.tf_dir {
        let hit = gui
            .tf_demos_dir_cache
            .as_ref()
            .is_some_and(|(cached_tf, _)| cached_tf == tf);
        if !hit {
            let sub = tf.join("demos");
            let found = if sub.is_dir() { Some(sub) } else { None };
            gui.tf_demos_dir_cache = Some((tf.clone(), found));
        }
        gui.tf_demos_dir_cache
            .as_ref()
            .and_then(|(_, d)| d.clone())
    } else {
        None
    };

    ui.horizontal_wrapped(|ui| {
        if let Some(tf) = &gui.tf_dir {
            if let Some(demos_sub) = tf_demos_sub {
                if ui.small_button("TF2 Demos").clicked() {
                    actions.navigate_dir = Some(demos_sub);
                }
            }
            if ui.small_button("TF2").clicked() {
                actions.navigate_dir = Some(tf.clone());
            }
        }
        if let Some(home) = cached_home_dir() {
            if ui.small_button("Home").clicked() {
                actions.navigate_dir = Some(home.clone());
            }
        }
        if let Some(parent) = gui.browser_dir.parent() {
            if ui.small_button(".. Up").clicked() {
                actions.navigate_dir = Some(parent.to_path_buf());
            }
        }
        if ui
            .small_button("Refresh")
            .on_hover_text("Rescan current folder")
            .clicked()
        {
            actions.refresh_dir = true;
        }
    });

    ui.add_space(3.0);

    // Editable folder path input
    ui.horizontal(|ui| {
        let resp = ui.add(
            egui::TextEdit::singleline(&mut gui.browser_dir_input)
                .desired_width(ui.available_width() - 36.0)
                .hint_text("/path/to/demos")
                .font(FontId::monospace(11.0)),
        );
        let go_clicked = ui.small_button("Go").clicked();
        if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) || go_clicked {
            let p = PathBuf::from(gui.browser_dir_input.trim());
            if p.is_dir() {
                actions.navigate_dir = Some(p);
            } else {
                gui.set_toast("Folder does not exist");
            }
        }
    });

    ui.add_space(4.0);

    // Search filter + Scan All Highlights button
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut gui.search_query)
                .desired_width(ui.available_width() - 84.0)
                .hint_text("Search map, file, player..."),
        );
        if gui.batch_scanning {
            ui.add_enabled(false, egui::Button::new("Scanning..."));
        } else if ui
            .button("Scan HL")
            .on_hover_text("Parallel scan all demos in this folder for highlights & kills")
            .clicked()
        {
            actions.start_batch_scan = true;
        }
    });

    // Sort selector row
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Sort:").small().color(TEXT_MUTED));
        for mode in DemoSort::ALL {
            if ui
                .selectable_label(gui.sort_mode == mode, egui::RichText::new(mode.label()).small())
                .clicked()
                && gui.sort_mode != mode
            {
                gui.sort_mode = mode;
                actions.resort_demos = true;
            }
        }
    });

    if !gui.batch_scan_progress.is_empty() {
        ui.label(
            egui::RichText::new(&gui.batch_scan_progress)
                .small()
                .color(ACCENT_EMERALD),
        );
    }

    ui.add_space(4.0);

    let q = gui.search_query.trim().to_ascii_lowercase();

    egui::ScrollArea::vertical()
        .id_salt("media_pool_scroll")
        .show(ui, |ui| {
            // Subdirectories (clickable to navigate)
            if !gui.subdirs.is_empty() && q.is_empty() {
                for sub in &gui.subdirs {
                    if ui
                        .selectable_label(
                            false,
                            egui::RichText::new(format!("[DIR]  {}", sub.name))
                                .small()
                                .color(Color32::from_rgb(164, 198, 240)),
                        )
                        .clicked()
                    {
                        actions.navigate_dir = Some(sub.path.clone());
                    }
                }
                if !gui.demo_entries.is_empty() {
                    ui.separator();
                }
            }

            if gui.demo_entries.is_empty() {
                ui.add_space(12.0);
                ui.label(
                    egui::RichText::new("No .dem files in this folder.\nNavigate to a folder or drag & drop a .dem file onto the window.")
                        .small()
                        .color(TEXT_MUTED),
                );
                return;
            }

            let mut shown = 0usize;
            for entry in &gui.demo_entries {
                if !q.is_empty() {
                    let hay = format!(
                        "{} {} {}",
                        entry.file_name, entry.map_name, entry.client_name
                    )
                    .to_ascii_lowercase();
                    if !hay.contains(&q) {
                        continue;
                    }
                }
                shown += 1;

                let is_active = gui.current_demo_path.as_ref() == Some(&entry.path);
                let fill = if is_active { BG_CARD_ACTIVE } else { BG_CARD };
                let stroke = if is_active {
                    Stroke::new(1.5, ACCENT_AMBER)
                } else {
                    Stroke::new(1.0, BORDER_SUBTLE)
                };

                let resp = egui::Frame::new()
                    .fill(fill)
                    .stroke(stroke)
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());

                        // Row 1: Map name + POV/STV badge + Duration
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(&entry.map_name)
                                    .strong()
                                    .color(if is_active { ACCENT_AMBER } else { TEXT_PRIMARY }),
                            );
                            let kind = if entry.is_stv { "STV" } else { "POV" };
                            ui.label(
                                egui::RichText::new(kind)
                                    .small()
                                    .color(if entry.is_stv {
                                        Color32::from_rgb(178, 146, 240)
                                    } else {
                                        ACCENT_BLUE
                                    }),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    egui::RichText::new(fmt_mmss(entry.duration_secs as f64))
                                        .monospace()
                                        .small()
                                        .color(TEXT_PRIMARY),
                                );
                            });
                        });

                        // Row 2: Filename + Size
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(&entry.file_name)
                                        .small()
                                        .color(TEXT_SECONDARY),
                                )
                                .truncate(),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    egui::RichText::new(format!("{:.1} MB", entry.size_mb()))
                                        .monospace()
                                        .small()
                                        .color(TEXT_MUTED),
                                );
                            });
                        });

                        // Row 3: Date + Client + Badges (HL count / no bsp)
                        ui.horizontal(|ui| {
                            let meta = if entry.is_stv || entry.client_name.is_empty() {
                                format_unix_date(entry.modified_epoch)
                            } else {
                                format!(
                                    "{} · {}",
                                    format_unix_date(entry.modified_epoch),
                                    entry.client_name
                                )
                            };
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(meta)
                                        .font(FontId::proportional(10.5))
                                        .color(TEXT_MUTED),
                                )
                                .truncate(),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if let Some(hl) = entry.scanned_highlights {
                                    let k = entry.scanned_kills.unwrap_or(0);
                                    ui.label(
                                        egui::RichText::new(format!("{hl} HL · {k}K"))
                                            .font(FontId::monospace(10.5))
                                            .strong()
                                            .color(if hl > 0 {
                                                Color32::from_rgb(255, 214, 48)
                                            } else {
                                                TEXT_MUTED
                                            }),
                                    );
                                }
                                if !entry.has_map_bsp {
                                    ui.label(
                                        egui::RichText::new("no bsp")
                                            .font(FontId::proportional(10.0))
                                            .color(Color32::from_rgb(230, 128, 86)),
                                    );
                                }
                            });
                        });
                    })
                    .response
                    .interact(Sense::click());

                if resp.clicked() && !is_active {
                    actions.load_demo = Some(entry.path.clone());
                } else if resp.double_clicked() {
                    actions.load_demo = Some(entry.path.clone());
                }
                ui.add_space(4.0);
            }

            if shown == 0 {
                ui.label(
                    egui::RichText::new("No demos match your search filter.")
                        .small()
                        .color(TEXT_MUTED),
                );
            }
        });
}

// =============================================================================
// HIGHLIGHTS TAB
// =============================================================================

fn draw_highlights_tab(
    ui: &mut egui::Ui,
    gui: &mut GuiState,
    timeline: Option<&DemoTimeline>,
    actions: &mut GuiActions,
) {
    let Some(tl) = timeline else {
        ui.label(
            egui::RichText::new("Open a demo to inspect its detected highlights.")
                .small()
                .color(TEXT_MUTED),
        );
        return;
    };

    ui.horizontal(|ui| {
        let mut pov = gui.pov_highlights_only;
        if ui.checkbox(&mut pov, "POV only").changed() {
            gui.pov_highlights_only = pov;
            actions.toggle_pov_filter = true;
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if !tl.highlights.is_empty()
                && ui
                    .small_button("+ All to Seq")
                    .on_hover_text("Append every detected highlight clip to the Sequence track")
                    .clicked()
            {
                actions.add_all_highlights_to_seq = true;
            }
        });
    });

    ui.add_space(4.0);

    if tl.highlights.is_empty() {
        ui.label(
            egui::RichText::new(
                "No highlights matched current filter.\nUncheck 'POV only' to inspect all players.",
            )
            .small()
            .color(TEXT_MUTED),
        );
        return;
    }

    // Virtualized scroll area: lays out & shapes only visible highlight cards (~6-10 instead of 30-200+)!
    egui::ScrollArea::vertical()
        .id_salt("highlights_scroll")
        .show_rows(ui, 72.0, tl.highlights.len(), |ui, row_range| {
            for idx in row_range {
                let hl = &tl.highlights[idx];
                let col = highlight_color(hl.kind);
                let secs = (hl.peak_tick - tl.min_tick()).max(0) as f64 * tl.tick_interval as f64;

                let mut add_clicked = false;
                let resp = egui::Frame::new()
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(egui::Margin::same(7))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(hl.kind.as_str().to_uppercase())
                                    .font(FontId::proportional(11.0))
                                    .strong()
                                    .color(col),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui
                                    .small_button("+ Seq")
                                    .on_hover_text("Add this highlight to your Sequence cut-list")
                                    .clicked()
                                {
                                    add_clicked = true;
                                }
                                ui.label(
                                    egui::RichText::new(fmt_time(secs))
                                        .monospace()
                                        .small()
                                        .color(TEXT_MUTED),
                                );
                            });
                        });
                        ui.label(
                            egui::RichText::new(format!(
                                "{}  ·  {}",
                                sanitize_display_name(&hl.attacker),
                                hl.weapon
                            ))
                            .strong()
                            .color(TEXT_PRIMARY),
                        );
                        ui.label(
                            egui::RichText::new(sanitize_display_name(&hl.detail))
                                .small()
                                .color(TEXT_SECONDARY),
                        );
                    })
                    .response
                    .interact(Sense::click());

                if add_clicked {
                    actions.add_highlight_clip = Some(idx);
                } else if resp.clicked() {
                    actions.seek_tick = Some((hl.start_tick - 132).max(tl.min_tick()) as f64);
                }
                ui.add_space(4.0);
            }
        });
}

// =============================================================================
// RIGHT PANEL: INSPECTOR, SEQUENCE & PLAYERS
// =============================================================================

fn draw_inspector_tab(
    ui: &mut egui::Ui,
    gui: &mut GuiState,
    timeline: Option<&DemoTimeline>,
    cam_mode: CameraMode,
    actions: &mut GuiActions,
) {
    egui::ScrollArea::vertical()
        .id_salt("inspector_scroll")
        .show(ui, |ui| {
            // 1. Active Demo Info
            section_card(ui, "CLIP PROPERTIES", |ui| {
                if let Some(tl) = timeline {
                    let dur = (tl.max_tick() - tl.min_tick()).max(0) as f64 * tl.tick_interval as f64;
                    let hz = if tl.tick_interval > 0.0 {
                        1.0 / tl.tick_interval
                    } else {
                        66.7
                    };
                    kv_row(ui, "Map", &tl.header.map_name);
                    kv_row(
                        ui,
                        "Type",
                        if tl.is_stv { "SourceTV (STV)" } else { "POV Recording" },
                    );
                    if !tl.header.client_name.is_empty() {
                        kv_row(ui, "Client", &tl.header.client_name);
                    }
                    kv_row(ui, "Duration", &format!("{} ({} ticks)", fmt_time(dur), tl.ticks.len()));
                    kv_row(ui, "Tickrate", &format!("{hz:.1} Hz"));
                    kv_row(
                        ui,
                        "World GPU",
                        if gui.map_stats.has_bsp {
                            format!(
                                "{}k tris · {} tex",
                                gui.map_stats.triangles / 1000,
                                gui.map_stats.textures
                            )
                        } else {
                            "No BSP loaded".into()
                        }
                        .as_str(),
                    );
                    if gui.map_stats.has_bsp && gui.map_stats.static_props > 0 {
                        kv_row(
                            ui,
                            "Static Props",
                            &format!("{} baked", gui.map_stats.static_props),
                        );
                    }
                } else {
                    ui.label(
                        egui::RichText::new("No active demo.")
                            .small()
                            .color(TEXT_MUTED),
                    );
                }
            });

            ui.add_space(6.0);

            // 2. Camera & Monitor Controls
            section_card(ui, "CAMERA & MONITOR", |ui| {
                ui.horizontal(|ui| {
                    for m in [CameraMode::Pov, CameraMode::Free, CameraMode::Follow] {
                        if ui.selectable_label(cam_mode == m, m.label()).clicked() {
                            actions.set_cam_mode = Some(m);
                        }
                    }
                });
                ui.add_space(4.0);
                ui.add(egui::Slider::new(&mut gui.fov_deg, 70.0..=110.0).text("FOV °"));
                ui.add(egui::Slider::new(&mut gui.vm_fov_deg, 54.0..=95.0).text("VM FOV °"));
                ui.add(
                    egui::Slider::new(&mut gui.fly_speed, 200.0..=2200.0)
                        .step_by(50.0)
                        .text("Fly Speed"),
                );
                ui.checkbox(&mut gui.show_class_models, "TF2 Class Models (3D)");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut gui.show_viewmodel, "POV Viewmodel");
                    ui.checkbox(&mut gui.min_viewmodels, "Min");
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut gui.show_wearables, "Cosmetics / Hats");
                    ui.checkbox(&mut gui.show_player_shadows, "Player Shadows");
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut gui.show_combat_fx, "Combat FX");
                    ui.checkbox(&mut gui.show_bloom, "HDR Bloom");
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut gui.show_tf2_hud, "VGUI2 TF2 HUD");
                    ui.checkbox(&mut gui.hud_show_crosshair, "Crosshair");
                });
                if gui.show_tf2_hud && gui.tf_dir.is_some() {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("HUD:").small().color(TEXT_MUTED));
                        let cur_label = gui.hud_profile.label();
                        egui::ComboBox::from_id_salt("vgui2_hud_profile_combo")
                            .selected_text(cur_label)
                            .width(126.0)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_label(
                                        gui.hud_profile == HudProfile::Vanilla,
                                        "Vanilla TF2",
                                    )
                                    .clicked()
                                {
                                    actions.set_hud_profile = Some(HudProfile::Vanilla);
                                }
                                if ui
                                    .selectable_label(
                                        gui.hud_profile == HudProfile::AutoCustom,
                                        "Auto (tf/custom)",
                                    )
                                    .clicked()
                                {
                                    actions.set_hud_profile = Some(HudProfile::AutoCustom);
                                }
                                for dh in &gui.discovered_huds {
                                    let prof = HudProfile::Custom(dh.name.clone());
                                    let lbl = if dh.is_overlay {
                                        format!("{} (overlay)", dh.name)
                                    } else {
                                        dh.name.clone()
                                    };
                                    if ui
                                        .selectable_label(gui.hud_profile == prof, lbl)
                                        .clicked()
                                    {
                                        actions.set_hud_profile = Some(prof);
                                    }
                                }
                            });
                        if ui
                            .small_button("Reload")
                            .on_hover_text("Hot-reload ClientScheme.res, HudLayout.res, & UI .res files")
                            .clicked()
                        {
                            actions.reload_vgui_hud = true;
                        }
                    });
                    let mut mm = gui.hud_minmode;
                    if ui
                        .checkbox(&mut mm, "HUD Minmode (cl_hud_minmode)")
                        .changed()
                    {
                        actions.set_hud_minmode = Some(mm);
                    }
                    ui.checkbox(
                        &mut gui.show_3d_class_portrait,
                        "3D Class Portrait (playermodel)",
                    );
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Match HUD:").small().color(TEXT_MUTED));
                        for (lbl, mode) in [("Auto", 0i8), ("On", 1i8), ("Off", -1i8)] {
                            if ui
                                .selectable_label(gui.match_hud_mode == mode, lbl)
                                .clicked()
                            {
                                gui.match_hud_mode = mode;
                            }
                        }
                    });
                }
                ui.horizontal(|ui| {
                    ui.checkbox(&mut gui.show_damage_numbers, "Damage Numbers");
                    ui.checkbox(&mut gui.batch_damage_numbers, "Batch");
                });
                if gui.show_damage_numbers {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Color:").small().color(TEXT_MUTED));
                        for (lbl, rgb) in [
                            ("TF2 Red", [255u8, 0, 0]),
                            ("Yellow", [255, 255, 0]),
                            ("Green", [80, 255, 80]),
                        ] {
                            if ui
                                .selectable_label(gui.damage_text_rgb == rgb, lbl)
                                .clicked()
                            {
                                gui.damage_text_rgb = rgb;
                            }
                        }
                    });
                }
                ui.checkbox(&mut gui.show_killfeed, "Live Killfeed Overlay");
                ui.checkbox(&mut gui.show_sightlines, "Player Aim Sightlines");
                if timeline.is_some() && ui.button("Snap Free-Cam to POV").clicked() {
                    actions.snap_free_to_pov = true;
                }
            });

            ui.add_space(6.0);

            // 2b. Native Low-Latency Audio Mixer
            section_card(ui, "AUDIO MIXER (M = MUTE)", |ui| {
                let t = gui.audio_telemetry;
                let lat_ms = if t.sample_rate > 0 {
                    t.quantum_frames as f32 * 1000.0 / t.sample_rate as f32
                } else {
                    0.0
                };
                ui.horizontal(|ui| {
                    let status_col = if t.backend == "Disabled" {
                        TEXT_MUTED
                    } else if gui.audio.muted {
                        ACCENT_AMBER
                    } else {
                        ACCENT_EMERALD
                    };
                    ui.label(
                        egui::RichText::new(format!(
                            "{} · {}f ({:.1}ms)",
                            t.backend, t.quantum_frames, lat_ms
                        ))
                        .monospace()
                        .small()
                        .color(status_col),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let m_lbl = if gui.audio.muted { "Unmute" } else { "Mute" };
                        if ui.small_button(m_lbl).clicked() {
                            gui.audio.muted = !gui.audio.muted;
                        }
                    });
                });
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "Voices: {}/64 · Cache: {} ({:.1} MiB){}",
                            t.active_voices,
                            t.cached_clips,
                            t.cached_mib,
                            if t.mp3_enabled { " · MP3" } else { "" }
                        ))
                        .monospace()
                        .small()
                        .color(TEXT_MUTED),
                    );
                });
                draw_stereo_vu_bars(
                    ui,
                    if gui.audio.muted { 0.0 } else { t.peak_l },
                    if gui.audio.muted { 0.0 } else { t.peak_r },
                );
                ui.add_space(3.0);

                ui.add(
                    egui::Slider::new(&mut gui.audio.master_vol, 0.0..=1.5)
                        .fixed_decimals(2)
                        .text("Master"),
                );
                ui.add(
                    egui::Slider::new(&mut gui.audio.sfx_vol, 0.0..=1.5)
                        .fixed_decimals(2)
                        .text("World SFX"),
                );
                ui.add(
                    egui::Slider::new(&mut gui.audio.voice_vol, 0.0..=1.5)
                        .fixed_decimals(2)
                        .text("Voicelines"),
                );
                ui.add(
                    egui::Slider::new(&mut gui.audio.music_vol, 0.0..=1.5)
                        .fixed_decimals(2)
                        .text("Music"),
                );

                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut gui.audio.spatial_enabled, "3D Spatial");
                    ui.checkbox(&mut gui.audio.occlusion_enabled, "Wall Occlusion");
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut gui.audio.pitch_scale_with_speed, "Slow-Mo Pitch");
                    ui.checkbox(&mut gui.audio.explosion_sounds, "Explosions");
                });
                ui.checkbox(&mut gui.audio.pov_synth_weapons, "POV Predicted Weapon Audio");

                ui.separator();
                ui.horizontal(|ui| {
                    ui.checkbox(&mut gui.audio.hitsound_enabled, "Hitsound");
                    if gui.audio.hitsound_enabled {
                        egui::ComboBox::from_id_salt("hitsound_preset_cb")
                            .selected_text(gui.audio.hitsound_preset.label())
                            .width(126.0)
                            .show_ui(ui, |ui| {
                                for &p in HitsoundPreset::ALL {
                                    ui.selectable_value(
                                        &mut gui.audio.hitsound_preset,
                                        p,
                                        p.label(),
                                    );
                                }
                            });
                    }
                });
                if gui.audio.hitsound_enabled {
                    ui.add(
                        egui::Slider::new(&mut gui.audio.hitsound_vol, 0.0..=1.5)
                            .fixed_decimals(2)
                            .text("Hit Vol"),
                    );
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Pitch (10..150 dmg):").small().color(TEXT_MUTED));
                        ui.add(
                            egui::DragValue::new(&mut gui.audio.hitsound_pitch_min)
                                .range(20..=255)
                                .speed(1),
                        );
                        ui.label(egui::RichText::new("->").small().color(TEXT_MUTED));
                        ui.add(
                            egui::DragValue::new(&mut gui.audio.hitsound_pitch_max)
                                .range(20..=255)
                                .speed(1),
                        );
                    });
                }

                ui.horizontal(|ui| {
                    ui.checkbox(&mut gui.audio.killsound_enabled, "Killsound");
                    if gui.audio.killsound_enabled {
                        egui::ComboBox::from_id_salt("killsound_preset_cb")
                            .selected_text(gui.audio.killsound_preset.label())
                            .width(122.0)
                            .show_ui(ui, |ui| {
                                for &p in KillsoundPreset::ALL {
                                    ui.selectable_value(
                                        &mut gui.audio.killsound_preset,
                                        p,
                                        p.label(),
                                    );
                                }
                            });
                    }
                });
                if gui.audio.killsound_enabled {
                    ui.add(
                        egui::Slider::new(&mut gui.audio.killsound_vol, 0.0..=1.5)
                            .fixed_decimals(2)
                            .text("Kill Vol"),
                    );
                }
            });

            ui.add_space(6.0);

            // 3. Mark In / Out Range Cut Tool
            if let Some(tl) = timeline {
                section_card(ui, "CUT RANGE (IN / OUT)", |ui| {
                    let in_str = gui
                        .mark_in
                        .map(|t| format!("t{t} ({})", fmt_time((t - tl.min_tick()).max(0) as f64 * tl.tick_interval as f64)))
                        .unwrap_or_else(|| "—".into());
                    let out_str = gui
                        .mark_out
                        .map(|t| format!("t{t} ({})", fmt_time((t - tl.min_tick()).max(0) as f64 * tl.tick_interval as f64)))
                        .unwrap_or_else(|| "—".into());
                    kv_row(ui, "Mark In [I]", &in_str);
                    kv_row(ui, "Mark Out [O]", &out_str);

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.small_button("Set In [I]").clicked() {
                            actions.mark_in_now = true;
                        }
                        if ui.small_button("Set Out [O]").clicked() {
                            actions.mark_out_now = true;
                        }
                        if ui.small_button("Clear").clicked() {
                            actions.clear_in_out = true;
                        }
                    });
                    ui.add_space(4.0);
                    let can_add = gui.mark_in.is_some() || gui.mark_out.is_some();
                    if ui
                        .add_enabled(
                            can_add,
                            egui::Button::new(
                                egui::RichText::new("+ Add Cut to Sequence").strong(),
                            ),
                        )
                        .clicked()
                    {
                        actions.add_range_clip = true;
                    }
                });
            }

            // 4. Selected Sequence Clip Inspector
            if let Some(sel_id) = gui.selected_clip_id {
                ui.add_space(6.0);
                let mut delete_clip = false;
                let mut jump_clip = false;
                if let Some(clip) = gui.sequence.iter_mut().find(|c| c.id == sel_id) {
                    section_card(ui, "SELECTED SEQUENCE CLIP", |ui| {
                        ui.label(egui::RichText::new("Label").small().color(TEXT_MUTED));
                        ui.text_edit_singleline(&mut clip.label);
                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Start:").small());
                            ui.add(egui::DragValue::new(&mut clip.start_tick).speed(5));
                            ui.label(egui::RichText::new("End:").small());
                            ui.add(egui::DragValue::new(&mut clip.end_tick).speed(5));
                        });
                        if clip.end_tick <= clip.start_tick {
                            clip.end_tick = clip.start_tick + 33;
                        }
                        ui.add(
                            egui::Slider::new(&mut clip.speed, 0.1..=4.0)
                                .fixed_decimals(2)
                                .text("Speed x"),
                        );
                        ui.horizontal(|ui| {
                            if ui.button("Preview").clicked() {
                                jump_clip = true;
                            }
                            if ui.button("Delete").clicked() {
                                delete_clip = true;
                            }
                        });
                    });
                }
                if jump_clip {
                    actions.jump_sequence_clip = Some(sel_id);
                }
                if delete_clip {
                    gui.sequence.retain(|c| c.id != sel_id);
                    gui.selected_clip_id = None;
                }
            }

            ui.add_space(6.0);

            // 5. TF2 Assets Folder Config
            section_card(ui, "TF2 ASSETS DIRECTORY", |ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut gui.tf_dir_input)
                        .desired_width(ui.available_width())
                        .font(FontId::monospace(10.5))
                        .hint_text(".../Team Fortress 2/tf"),
                );
                if ui.small_button("Apply TF2 Folder").clicked() {
                    let p = PathBuf::from(gui.tf_dir_input.trim());
                    if p.join("maps").is_dir() {
                        actions.set_tf_dir = Some(p);
                    } else {
                        gui.set_toast("Folder must contain a 'maps/' directory");
                    }
                }
            });
        });
}

fn vis_f32(ui: &mut egui::Ui, label: &str, v: &mut f32, speed: f32, range: std::ops::RangeInclusive<f32>) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).small().color(TEXT_SECONDARY));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(
                egui::DragValue::new(v)
                    .speed(speed)
                    .range(range)
                    .fixed_decimals(3),
            );
        });
    });
}

fn vis_u32(ui: &mut egui::Ui, label: &str, v: &mut u32, range: std::ops::RangeInclusive<u32>) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).small().color(TEXT_SECONDARY));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(egui::DragValue::new(v).speed(0.1).range(range));
        });
    });
}

fn vis_rgb(ui: &mut egui::Ui, label: &str, rgb: &mut [f32; 3], allow_hdr: bool) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).small().color(TEXT_SECONDARY));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let max_v = if allow_hdr { 4.0 } else { 1.0 };
            let min_v = if allow_hdr { -1.0 } else { 0.0 };
            for ch in (0..3).rev() {
                ui.add(
                    egui::DragValue::new(&mut rgb[ch])
                        .speed(0.01)
                        .range(min_v..=max_v)
                        .fixed_decimals(2),
                );
            }
            if !allow_hdr {
                ui.color_edit_button_rgb(rgb);
            } else {
                let mut preview = [
                    rgb[0].clamp(0.0, 1.0),
                    rgb[1].clamp(0.0, 1.0),
                    rgb[2].clamp(0.0, 1.0),
                ];
                if ui.color_edit_button_rgb(&mut preview).changed() {
                    *rgb = preview;
                }
            }
        });
    });
}

fn draw_visuals_tab(ui: &mut egui::Ui, gui: &mut GuiState, actions: &mut GuiActions) {
    egui::ScrollArea::vertical()
        .id_salt("visuals_scroll")
        .show(ui, |ui| {
            // 1. Active Visual Preset & Compare Bar
            section_card(ui, "VISUAL PRESET (F5)", |ui| {
                ui.horizontal(|ui| {
                    for p in [
                        VisualPreset::Vanilla,
                        VisualPreset::Upgraded,
                        VisualPreset::Custom,
                    ] {
                        if ui
                            .selectable_label(gui.visual_preset == p, p.label())
                            .clicked()
                        {
                            actions.set_visual_preset = Some(p);
                        }
                    }
                });
                ui.add_space(4.0);
                if gui.visual_preset != VisualPreset::Vanilla {
                    ui.add(
                        egui::Slider::new(&mut gui.compare_split_x, 0.0..=1.0)
                            .text("Vanilla Wipe"),
                    );
                    ui.label(
                        egui::RichText::new("Hold '\\' for full-frame Vanilla compare")
                            .small()
                            .color(TEXT_MUTED),
                    );
                } else {
                    ui.label(
                        egui::RichText::new(
                            "Locked exact TF2 mastercomfig ultra + Source HDR parity (0 extra GPU passes).",
                        )
                        .small()
                        .color(TEXT_SECONDARY),
                    );
                }

                if gui.visual_preset != VisualPreset::Custom {
                    ui.add_space(4.0);
                    if ui
                        .button(format!(
                            "Clone {} -> Custom & Edit",
                            gui.visual_preset.label()
                        ))
                        .clicked()
                    {
                        gui.visual_custom = gui.active_visual_config().clone();
                        actions.set_visual_preset = Some(VisualPreset::Custom);
                        gui.set_toast("Cloned active preset into Custom");
                    }
                    if gui.visual_preset == VisualPreset::Upgraded {
                        ui.add_space(2.0);
                        ui.label(
                            egui::RichText::new(
                                "Upgraded baseline: AgX, 5-mip Kawase bloom, GTAO, 9-tap IGN shadows, CAS.",
                            )
                            .small()
                            .color(TEXT_MUTED),
                        );
                    }
                }
            });

            if gui.visual_preset != VisualPreset::Custom {
                return;
            }

            ui.add_space(6.0);

            // 2. Preset Files & Quick Templates
            section_card(ui, "CUSTOM PRESETS & TEMPLATES", |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Name:").small().color(TEXT_MUTED));
                    ui.add(
                        egui::TextEdit::singleline(&mut gui.custom_preset_name)
                            .desired_width(118.0),
                    );
                    if ui.small_button("Save").clicked() {
                        actions.save_custom_preset = Some(gui.custom_preset_name.clone());
                    }
                });

                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("saved_visual_presets_cb")
                        .selected_text(if gui.saved_presets.is_empty() {
                            "No saved .cfg"
                        } else {
                            "Load saved..."
                        })
                        .width(126.0)
                        .show_ui(ui, |ui| {
                            for name in &gui.saved_presets {
                                if ui.selectable_label(false, name).clicked() {
                                    actions.load_custom_preset = Some(name.clone());
                                }
                            }
                        });
                    if ui
                        .small_button("Del")
                        .on_hover_text("Delete saved preset with current Name")
                        .clicked()
                    {
                        actions.delete_custom_preset = Some(gui.custom_preset_name.clone());
                    }
                    if ui
                        .small_button("Refresh")
                        .on_hover_text("Rescan ~/.config/demforge/presets/")
                        .clicked()
                    {
                        actions.refresh_visual_presets = true;
                    }
                });

                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("visual_templates_cb")
                        .selected_text("Starter template...")
                        .width(142.0)
                        .show_ui(ui, |ui| {
                            for &(name, ctor) in VisualConfig::built_in_templates() {
                                if ui.selectable_label(false, name).clicked() {
                                    gui.visual_custom = ctor();
                                    gui.custom_preset_name =
                                        name.to_ascii_lowercase().replace(' ', "_");
                                    if gui.visual_custom.custom_lut_path.is_empty() {
                                        actions.apply_custom_lut = Some(String::new());
                                    }
                                    if gui.visual_custom.custom_post_shader.is_empty() {
                                        actions.clear_custom_post_shader = true;
                                    }
                                    gui.set_toast(format!("Loaded template: {name}"));
                                }
                            }
                        });
                    if ui.small_button("Reset").clicked() {
                        gui.visual_custom = VisualConfig::vanilla();
                        actions.apply_custom_lut = Some(String::new());
                        actions.clear_custom_post_shader = true;
                        gui.set_toast("Reset Custom preset to Vanilla values");
                    }
                    if ui
                        .small_button("Copy .cfg")
                        .on_hover_text("Copy diff-based preset .cfg text to clipboard")
                        .clicked()
                    {
                        actions.copy_preset_cfg = true;
                    }
                });

                // Live capability readout
                let world_ext = gui.visual_custom.needs_world_custom_shaders();
                let depth_ext = gui.visual_custom.needs_depth_resolve();
                ui.label(
                    egui::RichText::new(format!(
                        "Active: world_ext={} | depth_1x={} | bloom={}",
                        if world_ext { "ON" } else { "vanilla" },
                        if depth_ext { "ON" } else { "off" },
                        gui.visual_custom.bloom_mode.as_str()
                    ))
                    .monospace()
                    .small()
                    .color(TEXT_MUTED),
                );
            });

            ui.add_space(6.0);
            let c = &mut gui.visual_custom;

            // --- Section 1: Sky & Atmosphere ---
            egui::CollapsingHeader::new("1. Sky & Atmosphere")
                .default_open(false)
                .show(ui, |ui| {
                    ui.checkbox(&mut c.sun_override_dir, "Override Sun Direction");
                    if c.sun_override_dir {
                        vis_f32(ui, "Sun Azimuth °", &mut c.sun_azimuth_deg, 1.0, -360.0..=360.0);
                        vis_f32(ui, "Sun Elevation °", &mut c.sun_elevation_deg, 0.5, -85.0..=89.0);
                    }
                    vis_f32(ui, "Sun Intensity", &mut c.sun_intensity, 0.02, 0.0..=6.0);
                    vis_rgb(ui, "Sun Tint", &mut c.sun_tint, true);
                    vis_f32(ui, "Ambient Scale", &mut c.ambient_scale, 0.02, 0.0..=4.0);
                    vis_rgb(ui, "Ambient Tint", &mut c.ambient_tint, true);
                    ui.separator();
                    ui.checkbox(&mut c.fog_enabled, "Fog Enabled");
                    ui.checkbox(&mut c.fog_override, "Override Fog Range");
                    if c.fog_override {
                        vis_f32(ui, "Fog Start HU", &mut c.fog_start, 20.0, 0.0..=20000.0);
                        vis_f32(ui, "Fog End HU", &mut c.fog_end, 25.0, 100.0..=40000.0);
                        vis_f32(ui, "Fog Max Density", &mut c.fog_max_density, 0.01, 0.0..=1.0);
                    }
                    vis_f32(ui, "Fog Density Scale", &mut c.fog_density_scale, 0.02, 0.0..=4.0);
                    vis_f32(ui, "Fog Power (2=PS2b)", &mut c.fog_power, 0.05, 0.1..=6.0);
                    ui.checkbox(&mut c.fog_color_override, "Override Fog Color");
                    if c.fog_color_override {
                        vis_rgb(ui, "Fog Color", &mut c.fog_color, true);
                    } else {
                        vis_rgb(ui, "Fog Tint", &mut c.fog_tint, true);
                    }
                    ui.separator();
                    vis_f32(ui, "Sky Exposure", &mut c.sky_exposure, 0.02, 0.0..=5.0);
                    vis_f32(ui, "Sky Saturation", &mut c.sky_saturation, 0.02, 0.0..=3.0);
                    vis_rgb(ui, "Sky Tint", &mut c.sky_tint, true);
                    ui.checkbox(&mut c.sky_solid_override, "Solid Sky Color (Chroma/Void)");
                    if c.sky_solid_override {
                        vis_rgb(ui, "Solid Sky RGB", &mut c.sky_solid_color, true);
                    }
                });

            // --- Section 2: World Surfaces ---
            egui::CollapsingHeader::new("2. World Surfaces & Lightmaps")
                .default_open(false)
                .show(ui, |ui| {
                    vis_f32(ui, "Albedo Saturation", &mut c.world_albedo_sat, 0.02, 0.0..=3.0);
                    vis_f32(ui, "Albedo Scale", &mut c.world_albedo_scale, 0.02, 0.0..=4.0);
                    vis_rgb(ui, "Albedo Tint", &mut c.world_albedo_tint, true);
                    vis_f32(ui, "Clay Override Mix", &mut c.world_clay_mix, 0.02, 0.0..=1.0);
                    if c.world_clay_mix > 0.001 {
                        vis_rgb(ui, "Clay RGB", &mut c.world_clay_color, false);
                    }
                    vis_f32(ui, "Texture LOD Bias", &mut c.world_lod_bias, 0.05, -3.0..=6.0);
                    ui.separator();
                    vis_f32(ui, "Lightmap Scale", &mut c.lightmap_scale, 0.02, 0.0..=4.0);
                    vis_f32(ui, "Lightmap Gamma", &mut c.lightmap_gamma, 0.02, 0.2..=3.0);
                    vis_f32(ui, "Lightmap Sat", &mut c.lightmap_sat, 0.02, 0.0..=3.0);
                    vis_f32(ui, "Fullbright Mix", &mut c.fullbright_mix, 0.02, 0.0..=1.0);
                    ui.separator();
                    vis_f32(ui, "Bump / SSBump Str", &mut c.world_bump_strength, 0.02, 0.0..=2.5);
                    vis_f32(ui, "$detail Strength", &mut c.world_detail_strength, 0.02, 0.0..=2.5);
                    vis_f32(ui, "World Spec Scale", &mut c.world_spec_scale, 0.02, 0.0..=4.0);
                    vis_f32(ui, "World Envmap Scale", &mut c.world_env_scale, 0.02, 0.0..=4.0);
                    ui.separator();
                    vis_f32(ui, "Water Refl Scale", &mut c.water_refl_scale, 0.02, 0.0..=3.0);
                    vis_f32(ui, "Water Alpha Bias", &mut c.water_alpha_bias, 0.02, -0.8..=0.8);
                    vis_rgb(ui, "Water Tint", &mut c.water_tint, true);
                });

            // --- Section 3: Models & Viewmodel ---
            egui::CollapsingHeader::new("3. Models, Mercs & Viewmodel")
                .default_open(false)
                .show(ui, |ui| {
                    vis_f32(ui, "Model Saturation", &mut c.model_albedo_sat, 0.02, 0.0..=3.0);
                    vis_f32(ui, "Model Scale", &mut c.model_albedo_scale, 0.02, 0.0..=4.0);
                    vis_rgb(ui, "Model Tint", &mut c.model_albedo_tint, true);
                    vis_f32(ui, "Model LOD Bias", &mut c.model_lod_bias, 0.05, -3.0..=6.0);
                    ui.separator();
                    vis_f32(ui, "VRAD Ambient Scale", &mut c.model_ambient_scale, 0.02, 0.0..=4.0);
                    vis_f32(ui, "Sun Diffuse Scale", &mut c.model_sun_scale, 0.02, 0.0..=4.0);
                    vis_f32(ui, "Local Key Scale", &mut c.model_local_key_scale, 0.02, 0.0..=4.0);
                    vis_f32(ui, "$lightwarp Mix", &mut c.lightwarp_mix, 0.02, 0.0..=1.0);
                    ui.separator();
                    vis_f32(ui, "Phong Boost Scale", &mut c.phong_boost_scale, 0.02, 0.0..=5.0);
                    vis_f32(ui, "Phong Exp Scale", &mut c.phong_exp_scale, 0.02, 0.1..=4.0);
                    vis_f32(ui, "Rim Boost Scale", &mut c.rim_boost_scale, 0.02, 0.0..=5.0);
                    vis_f32(ui, "Rim Exp Scale", &mut c.rim_exp_scale, 0.02, 0.1..=4.0);
                    vis_rgb(ui, "Rim Tint", &mut c.rim_tint, true);
                    vis_f32(ui, "Extra Fresnel Rim", &mut c.rim_ambient_add, 0.02, 0.0..=3.0);
                    vis_f32(ui, "Envmap Scale", &mut c.model_env_scale, 0.02, 0.0..=4.0);
                    ui.separator();
                    vis_u32(ui, "Cel Bands (0=off)", &mut c.cel_bands, 0..=8);
                    if c.cel_bands >= 2 {
                        vis_f32(ui, "Cel Edge Softness", &mut c.cel_softness, 0.005, 0.005..=0.45);
                    }
                    vis_f32(ui, "Uber Chrome Scale", &mut c.uber_fx_scale, 0.02, 0.0..=3.0);
                    vis_f32(ui, "Burn Detail Scale", &mut c.burn_fx_scale, 0.02, 0.0..=3.0);
                    ui.separator();
                    vis_f32(ui, "Viewmodel Bright", &mut c.vm_brightness, 0.02, 0.0..=3.0);
                    vis_f32(ui, "Viewmodel Sat", &mut c.vm_saturation, 0.02, 0.0..=3.0);
                });

            // --- Section 4: Dynamic Lights & Player Shadows ---
            egui::CollapsingHeader::new("4. Dynamic Lights & Shadows")
                .default_open(false)
                .show(ui, |ui| {
                    vis_f32(ui, "DLight Intensity", &mut c.dlight_intensity, 0.02, 0.0..=5.0);
                    vis_f32(ui, "DLight Radius", &mut c.dlight_radius_scale, 0.02, 0.1..=3.0);
                    ui.separator();
                    ui.checkbox(&mut c.shadow_pcf_9tap, "9-Tap IGN Soft PCF");
                    vis_f32(ui, "Shadow Opacity", &mut c.shadow_opacity, 0.02, 0.0..=2.0);
                    vis_f32(ui, "Shadow Filter Rad", &mut c.shadow_filter_scale, 0.02, 0.2..=3.5);
                    vis_f32(ui, "Shadow Bias Scale", &mut c.shadow_bias_scale, 0.02, 0.2..=3.0);
                    ui.checkbox(&mut c.shadow_tint_override, "Override Shadow Color");
                    if c.shadow_tint_override {
                        vis_rgb(ui, "Shadow Color", &mut c.shadow_tint, false);
                    }
                });

            // --- Section 5: FX & Decals ---
            egui::CollapsingHeader::new("5. FX, Particles & Decals")
                .default_open(false)
                .show(ui, |ui| {
                    vis_f32(ui, "FX Overbright", &mut c.fx_overbright_scale, 0.02, 0.0..=4.0);
                    vis_f32(ui, "FX Opacity", &mut c.fx_opacity_scale, 0.02, 0.0..=2.5);
                    vis_f32(ui, "FX Saturation", &mut c.fx_saturation, 0.02, 0.0..=3.0);
                    vis_f32(ui, "Decal Opacity", &mut c.decal_opacity_scale, 0.02, 0.0..=2.5);
                });

            // --- Section 6: Bloom & Auto-Exposure ---
            egui::CollapsingHeader::new("6. Bloom & Exposure")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Bloom:").small().color(TEXT_SECONDARY));
                        egui::ComboBox::from_id_salt("vis_bloom_mode_cb")
                            .selected_text(c.bloom_mode.label())
                            .width(136.0)
                            .show_ui(ui, |ui| {
                                for m in [
                                    BloomMode::Off,
                                    BloomMode::VanillaQuarter,
                                    BloomMode::Kawase5Mip,
                                ] {
                                    ui.selectable_value(&mut c.bloom_mode, m, m.label());
                                }
                            });
                    });
                    vis_f32(ui, "Bloom Strength", &mut c.bloom_strength, 0.01, 0.0..=2.5);
                    vis_f32(ui, "Bloom Threshold", &mut c.bloom_threshold, 0.02, 0.0..=5.0);
                    vis_f32(ui, "Bloom Soft Knee", &mut c.bloom_knee, 0.01, 0.01..=2.0);
                    vis_f32(ui, "Bloom Firefly Clamp", &mut c.bloom_clamp, 0.1, 0.5..=32.0);
                    vis_f32(ui, "Kawase Radius", &mut c.bloom_radius, 0.02, 0.2..=3.0);
                    vis_rgb(ui, "Bloom Tint", &mut c.bloom_tint, true);
                    ui.checkbox(&mut c.bloom_ignore_map_scale, "Ignore Map Bloom Scale");
                    ui.separator();
                    ui.checkbox(&mut c.auto_exposure, "Auto-Exposure");
                    vis_f32(ui, "EV Bias (Stops)", &mut c.exposure_ev_bias, 0.02, -4.0..=4.0);
                    vis_f32(ui, "Manual Exp (0=auto)", &mut c.exposure_manual, 0.02, 0.0..=4.0);
                    vis_f32(ui, "Auto Target Lum", &mut c.exposure_target_lum, 0.01, 0.05..=1.5);
                    vis_f32(ui, "Adapt Speed Scale", &mut c.exposure_speed_scale, 0.05, 0.1..=10.0);
                    vis_f32(ui, "Min Clamp (0=map)", &mut c.exposure_min_override, 0.02, 0.0..=3.0);
                    vis_f32(ui, "Max Clamp (0=map)", &mut c.exposure_max_override, 0.02, 0.0..=6.0);
                });

            // --- Section 7: Depth-Aware Passes ---
            egui::CollapsingHeader::new("7. Depth Passes (GTAO, Outlines, DoF, Shafts)")
                .default_open(false)
                .show(ui, |ui| {
                    vis_f32(ui, "GTAO Strength", &mut c.ao_strength, 0.01, 0.0..=1.5);
                    if c.ao_strength > 0.001 {
                        vis_f32(ui, "GTAO Radius HU", &mut c.ao_radius, 0.5, 4.0..=128.0);
                        vis_f32(ui, "GTAO Power", &mut c.ao_power, 0.05, 0.3..=4.0);
                        vis_f32(ui, "GTAO Bias", &mut c.ao_bias, 0.005, 0.0..=0.35);
                    }
                    ui.separator();
                    vis_f32(ui, "Ink Outline Str", &mut c.outline_strength, 0.02, 0.0..=1.0);
                    if c.outline_strength > 0.001 {
                        vis_f32(ui, "Outline Width px", &mut c.outline_thickness, 0.05, 0.5..=4.0);
                        vis_f32(ui, "Depth Edge Thresh", &mut c.outline_depth_thresh, 0.01, 0.02..=2.0);
                        vis_f32(ui, "Luma Edge Thresh", &mut c.outline_luma_thresh, 0.01, 0.0..=1.5);
                        vis_rgb(ui, "Outline Color", &mut c.outline_color, false);
                        ui.checkbox(&mut c.outline_affect_vm, "Outline Viewmodel");
                    }
                    ui.separator();
                    vis_f32(ui, "DoF Strength", &mut c.dof_strength, 0.02, 0.0..=1.0);
                    if c.dof_strength > 0.001 {
                        vis_f32(ui, "Focus Dist HU", &mut c.dof_focus_dist, 5.0, 16.0..=6000.0);
                        vis_f32(ui, "Focus Range HU", &mut c.dof_focus_range, 5.0, 16.0..=3000.0);
                        vis_f32(ui, "Max Blur px", &mut c.dof_max_blur, 0.1, 0.5..=20.0);
                    }
                    ui.separator();
                    vis_f32(ui, "Sun Shafts Str", &mut c.sun_shafts_strength, 0.01, 0.0..=2.0);
                    if c.sun_shafts_strength > 0.001 {
                        vis_f32(ui, "Shafts Density", &mut c.sun_shafts_density, 0.02, 0.1..=1.5);
                        vis_f32(ui, "Shafts Decay", &mut c.sun_shafts_decay, 0.005, 0.80..=0.995);
                        vis_rgb(ui, "Shafts Tint", &mut c.sun_shafts_tint, true);
                    }
                    ui.separator();
                    vis_f32(ui, "Post Depth Fog Str", &mut c.depth_fog_strength, 0.01, 0.0..=1.0);
                    if c.depth_fog_strength > 0.001 {
                        vis_f32(ui, "Depth Fog Start", &mut c.depth_fog_start, 20.0, 0.0..=12000.0);
                        vis_f32(ui, "Depth Fog End", &mut c.depth_fog_end, 25.0, 50.0..=25000.0);
                        vis_rgb(ui, "Depth Fog RGB", &mut c.depth_fog_color, true);
                    }
                });

            // --- Section 8: Tonemap, LUT & Color Grading ---
            egui::CollapsingHeader::new("8. Tonemap, 3D LUT & Grading")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Tonemap:").small().color(TEXT_SECONDARY));
                        egui::ComboBox::from_id_salt("vis_tonemap_cb")
                            .selected_text(c.tonemap_mode.label())
                            .width(134.0)
                            .show_ui(ui, |ui| {
                                for tm in TonemapMode::ALL {
                                    ui.selectable_value(&mut c.tonemap_mode, tm, tm.label());
                                }
                            });
                    });
                    if c.tonemap_mode == TonemapMode::SourceHdr {
                        vis_f32(ui, "Source Shoulder", &mut c.tonemap_shoulder, 0.01, 0.2..=0.99);
                    }
                    vis_f32(ui, "Map LUT Weight", &mut c.map_lut_weight_scale, 0.02, 0.0..=2.0);
                    ui.separator();
                    ui.label(egui::RichText::new("Custom .cube / .raw 3D LUT:").small().color(TEXT_MUTED));
                    ui.add(
                        egui::TextEdit::singleline(&mut c.custom_lut_path)
                            .hint_text("/path/to/look.cube")
                            .desired_width(f32::INFINITY),
                    );
                    ui.horizontal(|ui| {
                        if ui.small_button("Load LUT").clicked() {
                            actions.apply_custom_lut = Some(c.custom_lut_path.clone());
                        }
                        if ui.small_button("Clear").clicked() {
                            c.custom_lut_path.clear();
                            actions.apply_custom_lut = Some(String::new());
                        }
                    });
                    if let Some(st) = &gui.custom_lut_status {
                        match st {
                            Ok(m) => {
                                ui.label(egui::RichText::new(m).small().color(ACCENT_EMERALD));
                            }
                            Err(e) => {
                                ui.label(egui::RichText::new(e).small().color(ACCENT_RED));
                            }
                        }
                    }
                    if !c.custom_lut_path.is_empty() {
                        vis_f32(ui, "Custom LUT Weight", &mut c.custom_lut_weight, 0.02, 0.0..=1.0);
                    }
                    ui.separator();
                    vis_f32(ui, "Contrast", &mut c.contrast, 0.01, 0.2..=2.5);
                    vis_f32(ui, "Contrast Pivot", &mut c.contrast_pivot, 0.01, 0.02..=0.8);
                    vis_f32(ui, "Saturation", &mut c.saturation, 0.01, 0.0..=3.0);
                    vis_f32(ui, "Vibrance", &mut c.vibrance, 0.01, -1.0..=1.5);
                    vis_f32(ui, "Hue Shift °", &mut c.hue_shift_deg, 1.0, -180.0..=180.0);
                    vis_f32(ui, "Temperature", &mut c.temperature, 0.01, -1.0..=1.0);
                    vis_f32(ui, "Tint (G <-> M)", &mut c.tint, 0.01, -1.0..=1.0);
                    vis_rgb(ui, "Lift (Shadows)", &mut c.lift, true);
                    vis_rgb(ui, "Gamma (Mids)", &mut c.gamma, true);
                    vis_rgb(ui, "Gain (Highs)", &mut c.gain, true);
                    ui.separator();
                    vis_f32(ui, "CAS Sharpen", &mut c.cas_sharpen, 0.02, 0.0..=1.5);
                    vis_f32(ui, "Vignette Str", &mut c.vignette_strength, 0.01, 0.0..=1.0);
                    if c.vignette_strength > 0.001 {
                        vis_f32(ui, "Vignette Radius", &mut c.vignette_radius, 0.01, 0.2..=1.5);
                        vis_f32(ui, "Vignette Soft", &mut c.vignette_softness, 0.01, 0.05..=1.0);
                    }
                    vis_f32(ui, "Film Grain", &mut c.grain_strength, 0.005, 0.0..=0.25);
                    if c.grain_strength > 0.001 {
                        vis_f32(ui, "Grain Size px", &mut c.grain_size, 0.1, 0.5..=4.0);
                        ui.checkbox(&mut c.grain_colored, "Colored Grain");
                    }
                    vis_f32(ui, "Chroma Aberration", &mut c.chroma_aberration, 0.0002, 0.0..=0.02);
                    vis_u32(ui, "Pixelate Scale", &mut c.pixelate_scale, 1..=16);
                    vis_u32(ui, "Bayer Dither Bits", &mut c.dither_bits, 0..=8);
                    vis_f32(ui, "CRT Scanlines", &mut c.scanline_strength, 0.02, 0.0..=1.0);
                    vis_f32(ui, "Letterbox Aspect", &mut c.letterbox_aspect, 0.05, 0.0..=3.5);
                });

            // --- Section 9: Layer B Live GLSL Post Shader (F6) ---
            egui::CollapsingHeader::new("9. Live GLSL Post Shader (F6)")
                .default_open(false)
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("Custom Vulkan 1.3 GLSL 460 fragment shader:")
                            .small()
                            .color(TEXT_MUTED),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut c.custom_post_shader)
                            .hint_text("~/.config/demforge/shaders/starter_post.frag")
                            .desired_width(f32::INFINITY),
                    );
                    ui.horizontal(|ui| {
                        if ui.small_button("Reload (F6)").clicked() {
                            actions.reload_custom_post_shader = true;
                        }
                        if ui
                            .small_button("Create Starter")
                            .on_hover_text("Write documented starter_post.frag in ~/.config/demforge/shaders/")
                            .clicked()
                        {
                            actions.create_starter_post_shader = true;
                        }
                        if ui.small_button("Clear").clicked() {
                            c.custom_post_shader.clear();
                            actions.clear_custom_post_shader = true;
                        }
                    });
                    if let Some(st) = &gui.custom_shader_status {
                        match st {
                            Ok(m) => {
                                ui.label(egui::RichText::new(m).small().color(ACCENT_EMERALD));
                            }
                            Err(e) => {
                                ui.label(
                                    egui::RichText::new(e)
                                        .monospace()
                                        .small()
                                        .color(ACCENT_RED),
                                );
                            }
                        }
                    }
                    ui.separator();
                    ui.label(
                        egui::RichText::new("u_post.user_params[0..3] (raw floats):")
                            .small()
                            .color(TEXT_MUTED),
                    );
                    for row in 0..4 {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!("[{row}]"))
                                    .monospace()
                                    .small()
                                    .color(TEXT_MUTED),
                            );
                            for col in 0..4 {
                                let idx = row * 4 + col;
                                ui.add(
                                    egui::DragValue::new(&mut c.user_params[idx])
                                        .speed(0.02)
                                        .fixed_decimals(2),
                                );
                            }
                        });
                    }
                });

            // --- Section 10: Hardware Ray Tracing (VK_KHR_ray_query Hybrid RT) ---
            egui::CollapsingHeader::new("10. Ray Tracing (Hardware)")
                .default_open(c.rt_enabled)
                .show(ui, |ui| {
                    if !gui.rt_supported {
                        ui.label(
                            egui::RichText::new("Hardware Ray Tracing unavailable on this GPU/driver.")
                                .small()
                                .color(ACCENT_RED),
                        );
                    } else if c.rt_any_enabled() {
                        ui.label(
                            egui::RichText::new(format!(
                                "VK_KHR_ray_query Active  |  {} dyn tris, {} TLAS inst",
                                gui.rt_dyn_tris, gui.rt_instances
                            ))
                            .monospace()
                            .small()
                            .color(ACCENT_EMERALD),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new("VK_KHR_ray_query Ready (0 ms cost when off)")
                                .small()
                                .color(TEXT_MUTED),
                        );
                    }
                    ui.add_enabled_ui(gui.rt_supported, |ui| {
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut c.rt_enabled, "Enable Hardware RT").changed()
                                && c.rt_enabled
                                && !c.rt_any_enabled()
                            {
                                // Give instant visible feedback when toggling on from a Vanilla/clean Custom base
                                c.rt_refl_strength = 0.85;
                                c.rt_water_refl = 1.0;
                                c.rt_uber_refl = 0.90;
                                c.rt_sun_shadows = 1.0;
                                c.rt_dlight_shadows = 1.0;
                                c.rt_ao_strength = 0.55;
                                c.rt_gi_strength = 0.42;
                            }
                            if ui.small_button("Balanced").clicked() {
                                *c = VisualConfig::template_ray_traced();
                            }
                            if ui.small_button("Rainy").clicked() {
                                *c = VisualConfig::template_ray_traced_rainy();
                            }
                        });

                        ui.add_enabled_ui(c.rt_enabled, |ui| {
                            ui.separator();
                            ui.label(
                                egui::RichText::new("Reflections (Water / Metal / Über / Wet)")
                                    .small()
                                    .color(TEXT_MUTED),
                            );
                            vis_f32(ui, "RT Reflections", &mut c.rt_refl_strength, 0.02, 0.0..=1.5);
                            vis_f32(ui, "Gloss Roughness", &mut c.rt_refl_roughness, 0.005, 0.0..=0.35);
                            vis_f32(ui, "RT Water Mirror", &mut c.rt_water_refl, 0.02, 0.0..=1.5);
                            vis_f32(ui, "RT Über Chrome", &mut c.rt_uber_refl, 0.02, 0.0..=1.5);
                            vis_f32(ui, "Wet Glossy Floors", &mut c.rt_wetness, 0.02, 0.0..=1.0);

                            ui.separator();
                            ui.label(
                                egui::RichText::new("Shadows (Sun / Players / Explosions)")
                                    .small()
                                    .color(TEXT_MUTED),
                            );
                            vis_f32(ui, "RT Sun & Players", &mut c.rt_sun_shadows, 0.02, 0.0..=1.0);
                            vis_f32(ui, "Softness (deg)", &mut c.rt_shadow_softness, 0.05, 0.0..=5.0);
                            vis_u32(ui, "Shadow Samples", &mut c.rt_shadow_samples, 1..=4);
                            vis_f32(ui, "RT DLight Shadows", &mut c.rt_dlight_shadows, 0.02, 0.0..=1.0);

                            ui.separator();
                            ui.label(
                                egui::RichText::new("RTAO & 1-Bounce Colored GI (Half-Res)")
                                    .small()
                                    .color(TEXT_MUTED),
                            );
                            vis_f32(ui, "Hardware RTAO", &mut c.rt_ao_strength, 0.02, 0.0..=1.5);
                            vis_f32(ui, "RTAO Radius HU", &mut c.rt_ao_radius, 1.0, 8.0..=180.0);
                            vis_f32(ui, "1-Bounce RT GI", &mut c.rt_gi_strength, 0.02, 0.0..=1.5);
                            vis_f32(ui, "GI Radius HU", &mut c.rt_gi_radius, 4.0, 40.0..=640.0);
                            vis_u32(ui, "AO/GI Rays/px", &mut c.rt_ao_samples, 1..=8);

                            ui.separator();
                            ui.checkbox(
                                &mut c.rt_dynamic_models,
                                "Dynamic Skinned Players & Carts in BLAS",
                            );
                        });
                    });
                });

            // --- Section 11: Phase 2 Full Path Tracing ("TF2 RTX") ---
            egui::CollapsingHeader::new("11. Path Tracing (TF2 RTX)")
                .default_open(c.pt_enabled)
                .show(ui, |ui| {
                    if !gui.rt_supported {
                        ui.label(
                            egui::RichText::new("Hardware Ray Tracing unavailable on this GPU/driver.")
                                .small()
                                .color(ACCENT_RED),
                        );
                    } else if c.pt_enabled {
                        let status = if gui.pt_target_spp == 0 {
                            format!("Path Tracing Active  |  {} spp (unlimited)", gui.pt_accum_spp)
                        } else if gui.pt_accum_spp >= gui.pt_target_spp {
                            format!("Converged  |  {} / {} spp (paused idle)", gui.pt_accum_spp, gui.pt_target_spp)
                        } else if gui.pt_accum_spp <= 2 {
                            format!("Interactive Denoised  |  {} / {} spp", gui.pt_accum_spp, gui.pt_target_spp)
                        } else {
                            format!("Accumulating  |  {} / {} spp", gui.pt_accum_spp, gui.pt_target_spp)
                        };
                        ui.label(
                            egui::RichText::new(status)
                                .monospace()
                                .small()
                                .color(if gui.pt_target_spp > 0 && gui.pt_accum_spp >= gui.pt_target_spp {
                                    ACCENT_EMERALD
                                } else {
                                    ACCENT_AMBER
                                }),
                        );
                        if gui.pt_target_spp > 0 {
                            let frac = (gui.pt_accum_spp as f32 / gui.pt_target_spp as f32).clamp(0.0, 1.0);
                            ui.add(egui::ProgressBar::new(frac).desired_height(6.0));
                        }
                    } else {
                        ui.label(
                            egui::RichText::new("Multi-bounce GGX Path Tracer + Progressive Accumulator (pause to converge)")
                                .small()
                                .color(TEXT_MUTED),
                        );
                    }

                    ui.add_enabled_ui(gui.rt_supported, |ui| {
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut c.pt_enabled, "Enable Path Tracing (TF2 RTX)").changed()
                                && c.pt_enabled
                            {
                                c.rt_enabled = false;
                            }
                        });
                        ui.horizontal(|ui| {
                            if ui.small_button("TF2 RTX").clicked() {
                                *c = VisualConfig::template_path_traced();
                            }
                            if ui.small_button("Golden Sun RTX").clicked() {
                                *c = VisualConfig::template_path_traced_golden();
                            }
                            if c.pt_enabled && ui.small_button("Reset Accum").clicked() {
                                actions.reset_pt_accum = true;
                            }
                        });

                        ui.add_enabled_ui(c.pt_enabled, |ui| {
                            ui.separator();
                            ui.label(
                                egui::RichText::new("Integrator & Progressive Sampling")
                                    .small()
                                    .color(TEXT_MUTED),
                            );
                            vis_u32(ui, "Max Bounces", &mut c.pt_bounces, 1..=6);
                            vis_u32(ui, "SPP / Frame", &mut c.pt_spp_per_frame, 1..=8);
                            vis_u32(ui, "Max Accum SPP (0=∞)", &mut c.pt_max_accum, 0..=2048);
                            vis_u32(ui, "Screenshot SPP", &mut c.pt_screenshot_spp, 1..=1024);
                            ui.checkbox(&mut c.pt_denoise, "À-Trous Albedo-Demod Denoiser");

                            ui.separator();
                            ui.label(
                                egui::RichText::new("Physical Lighting & Materials")
                                    .small()
                                    .color(TEXT_MUTED),
                            );
                            vis_f32(ui, "Sun Radius °", &mut c.pt_sun_radius_deg, 0.05, 0.05..=12.0);
                            vis_f32(ui, "Sun Intensity", &mut c.pt_sun_intensity, 0.02, 0.0..=5.0);
                            vis_f32(ui, "Sky Intensity", &mut c.pt_sky_intensity, 0.02, 0.0..=5.0);
                            vis_f32(ui, "Map Lights Scale", &mut c.pt_world_light_scale, 0.02, 0.0..=5.0);
                            vis_f32(ui, "Emissive Scale", &mut c.pt_emissive_scale, 0.02, 0.0..=5.0);
                            vis_f32(ui, "Roughness Bias", &mut c.pt_roughness_bias, 0.01, -0.5..=0.5);
                            vis_f32(ui, "Wet Glossy Floors", &mut c.rt_wetness, 0.02, 0.0..=1.0);
                            vis_f32(ui, "Firefly Clamp", &mut c.pt_firefly_clamp, 0.25, 1.0..=64.0);
                            ui.checkbox(
                                &mut c.rt_dynamic_models,
                                "Dynamic Skinned Players & Carts in BLAS",
                            );
                        });
                    });
                });
        });
}

fn draw_sequence_tab(
    ui: &mut egui::Ui,
    gui: &mut GuiState,
    timeline: Option<&DemoTimeline>,
    actions: &mut GuiActions,
) {
    let tick_dt = timeline.map(|t| t.tick_interval).unwrap_or(0.015);
    let total_secs: f64 = gui
        .sequence
        .iter()
        .map(|c| c.duration_secs(tick_dt))
        .sum();

    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format!("Total: {}", fmt_time(total_secs)))
                .monospace()
                .strong()
                .color(ACCENT_EMERALD),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let play_lbl = if gui.playing_sequence {
                "Stop Seq"
            } else {
                "Play Seq"
            };
            if ui
                .add_enabled(!gui.sequence.is_empty(), egui::Button::new(play_lbl))
                .clicked()
            {
                actions.toggle_play_sequence = true;
            }
        });
    });

    let ready_count = gui
        .sequence
        .iter()
        .filter(|c| gui.clip_ready_states.get(&c.id).copied() == Some(ClipReadyState::Ready))
        .count();
    let (rm, mm, rd, md) = gui.gpu_slot_stats;
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format!(
                "Hot: {ready_count}/{}  ·  VRAM: {rm}/{mm} maps, {rd}/{md} demos",
                gui.sequence.len()
            ))
            .font(FontId::monospace(10.0))
            .color(if ready_count == gui.sequence.len() && !gui.sequence.is_empty() {
                ACCENT_EMERALD
            } else {
                TEXT_MUTED
            }),
        );
    });
    ui.horizontal(|ui| {
        let has_seq = !gui.sequence.is_empty();
        if ui
            .add_enabled(has_seq, egui::Button::new("Timeline").small())
            .on_hover_text("Switch bottom timeline to unified multi-demo Sequence view")
            .clicked()
        {
            gui.timeline_mode = TimelineViewMode::Sequence;
        }
        if ui
            .add_enabled(has_seq, egui::Button::new("Export .vdm").small())
            .clicked()
        {
            actions.export_sequence_vdm = true;
        }
        if ui
            .add_enabled(has_seq, egui::Button::new("Export JSON").small())
            .clicked()
        {
            actions.export_sequence_json = true;
        }
        if ui
            .add_enabled(has_seq, egui::Button::new("Clear").small())
            .clicked()
        {
            gui.sequence.clear();
            gui.selected_clip_id = None;
            gui.playing_sequence = false;
            gui.timeline_mode = TimelineViewMode::Demo;
        }
    });

    ui.separator();

    if gui.sequence.is_empty() {
        ui.label(
            egui::RichText::new(
                "Your fragmovie Sequence is empty.\n\n• Press [I] and [O] on the timeline to mark a cut and click '+ Clip'\n• Or click '+ Seq' on any Highlight card!",
            )
            .small()
            .color(TEXT_MUTED),
        );
        return;
    }

    let mut move_up: Option<usize> = None;
    let mut move_down: Option<usize> = None;
    let mut remove_idx: Option<usize> = None;

    egui::ScrollArea::vertical()
        .id_salt("sequence_scroll")
        .show(ui, |ui| {
            let len = gui.sequence.len();
            for (i, clip) in gui.sequence.iter().enumerate() {
                let is_sel = gui.selected_clip_id == Some(clip.id);
                let is_playing_this = gui.playing_sequence && gui.seq_play_index == i;
                let stroke = if is_playing_this {
                    Stroke::new(1.5, ACCENT_EMERALD)
                } else if is_sel {
                    Stroke::new(1.5, ACCENT_AMBER)
                } else {
                    Stroke::new(1.0, BORDER_SUBTLE)
                };
                let resp = egui::Frame::new()
                    .fill(if is_sel { BG_CARD_ACTIVE } else { BG_CARD })
                    .stroke(stroke)
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            let ready = gui
                                .clip_ready_states
                                .get(&clip.id)
                                .copied()
                                .unwrap_or(ClipReadyState::Cold);
                            let (dot, dot_col, dot_tip) = match ready {
                                ClipReadyState::Ready => (
                                    "●",
                                    ACCENT_EMERALD,
                                    "Resident in VRAM + Frame-1 pre-warmed (0.0 ms cut)",
                                ),
                                ClipReadyState::Uploading => (
                                    "◐",
                                    ACCENT_AMBER,
                                    "Streaming to standby VRAM slot...",
                                ),
                                ClipReadyState::Loading => (
                                    "◌",
                                    ACCENT_AMBER,
                                    "Prefetching demo & pre-warming start tick...",
                                ),
                                ClipReadyState::Cold => (
                                    "○",
                                    TEXT_MUTED,
                                    "Queued for background prefetch",
                                ),
                            };
                            ui.label(egui::RichText::new(dot).color(dot_col))
                                .on_hover_text(dot_tip);
                            ui.label(
                                egui::RichText::new(format!("#{}", i + 1))
                                    .monospace()
                                    .strong()
                                    .color(ACCENT_EMERALD),
                            );
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(&clip.label)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                )
                                .truncate(),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("x").clicked() {
                                    remove_idx = Some(i);
                                }
                                if i + 1 < len && ui.small_button("v").clicked() {
                                    move_down = Some(i);
                                }
                                if i > 0 && ui.small_button("^").clicked() {
                                    move_up = Some(i);
                                }
                            });
                        });
                        ui.label(
                            egui::RichText::new(format!(
                                "{} · {:.2}x · {:.1}s  (t{}..t{})",
                                clip.map_name,
                                clip.speed,
                                clip.duration_secs(tick_dt),
                                clip.start_tick,
                                clip.end_tick
                            ))
                            .font(FontId::monospace(10.5))
                            .color(TEXT_MUTED),
                        );
                    })
                    .response
                    .interact(Sense::click());

                if resp.clicked() {
                    gui.selected_clip_id = Some(clip.id);
                    actions.jump_sequence_clip = Some(clip.id);
                }
                ui.add_space(4.0);
            }
        });

    if let Some(i) = move_up {
        gui.sequence.swap(i, i - 1);
    } else if let Some(i) = move_down {
        gui.sequence.swap(i, i + 1);
    } else if let Some(i) = remove_idx {
        let removed = gui.sequence.remove(i);
        if gui.selected_clip_id == Some(removed.id) {
            gui.selected_clip_id = None;
        }
        if gui.sequence.is_empty() {
            gui.playing_sequence = false;
        }
    }
}

fn draw_players_tab(
    ui: &mut egui::Ui,
    timeline: Option<&DemoTimeline>,
    sampled: &SampledFrame,
    cam_mode: CameraMode,
    follow_entity: u8,
    actions: &mut GuiActions,
) {
    let Some(tl) = timeline else {
        ui.label(
            egui::RichText::new("Open a demo to view live players.")
                .small()
                .color(TEXT_MUTED),
        );
        return;
    };

    ui.label(
        egui::RichText::new("Click any player to lock Follow camera in 3D")
            .small()
            .color(TEXT_MUTED),
    );
    ui.add_space(4.0);

    let mut alive: Vec<_> = sampled.players.iter().filter(|p| p.is_alive()).collect();
    alive.sort_by_key(|p| (p.team, p.entity_id));

    egui::ScrollArea::vertical()
        .id_salt("players_scroll")
        .show(ui, |ui| {
            for (team_id, team_label, team_col) in [
                (2u8, "RED TEAM", ACCENT_RED),
                (3u8, "BLU TEAM", ACCENT_BLUE),
            ] {
                let members: Vec<_> = alive.iter().copied().filter(|p| p.team == team_id).collect();
                if members.is_empty() {
                    continue;
                }
                ui.label(
                    egui::RichText::new(format!("{team_label} ({})", members.len()))
                        .font(FontId::proportional(11.0))
                        .strong()
                        .color(team_col),
                );
                ui.add_space(2.0);
                for p in members {
                    let name = sanitize_display_name(
                        tl.player_names
                            .get(p.entity_id as usize)
                            .filter(|s| !s.is_empty())
                            .map(|s| s.as_str())
                            .unwrap_or("Player"),
                    );
                    let cls = class_short(p.class_id);
                    let selected = cam_mode == CameraMode::Follow && follow_entity == p.entity_id;
                    let extra = if p.uber_pct > 0 {
                        format!("{cls} · {}HP · {}%", p.health, p.uber_pct)
                    } else if p.is_airborne() {
                        format!("{cls} · {}HP · AIR", p.health)
                    } else {
                        format!("{cls} · {}HP", p.health)
                    };
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(
                                selected,
                                egui::RichText::new(name).color(team_col).strong(),
                            )
                            .clicked()
                        {
                            actions.follow_entity = Some(p.entity_id);
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new(extra)
                                    .small()
                                    .monospace()
                                    .color(TEXT_SECONDARY),
                            );
                        });
                    });
                }
                ui.add_space(6.0);
            }
        });
}

// =============================================================================
// MULTI-TRACK ZOOMABLE NLE TIMELINE
// =============================================================================

fn draw_nle_timeline(
    ui: &mut egui::Ui,
    gui: &mut GuiState,
    tl: &DemoTimeline,
    cur_tick: f64,
    playing: bool,
    speed_idx: usize,
    actions: &mut GuiActions,
) {
    let min_t = tl.min_tick() as f64;
    let max_t = tl.max_tick() as f64;
    let total_span = (max_t - min_t).max(1.0);
    let tick_dt = tl.tick_interval as f64;

    // 1. Transport, Cut & Zoom Controls Bar
    ui.horizontal(|ui| {
        if ui
            .selectable_label(gui.timeline_mode == TimelineViewMode::Demo, "Demo")
            .on_hover_text("Single-demo timeline view")
            .clicked()
        {
            gui.timeline_mode = TimelineViewMode::Demo;
        }
        let seq_lbl = format!("Sequence ({})", gui.sequence.len());
        if ui
            .add_enabled(
                !gui.sequence.is_empty(),
                egui::Button::selectable(
                    gui.timeline_mode == TimelineViewMode::Sequence,
                    seq_lbl,
                ),
            )
            .on_hover_text("Unified multi-demo NLE montage timeline (0.0 ms cuts!)")
            .clicked()
        {
            gui.timeline_mode = TimelineViewMode::Sequence;
        }
        ui.separator();

        if ui.small_button("|<").on_hover_text("Jump to start").clicked() {
            actions.seek_tick = Some(min_t);
        }
        if ui.small_button("<< -1s").clicked() {
            actions.seek_tick = Some((cur_tick - 1.0 / tick_dt).clamp(min_t, max_t));
        }
        if ui.small_button("< -1t").on_hover_text("Step back 1 tick").clicked() {
            actions.seek_tick = Some((cur_tick - 1.0).clamp(min_t, max_t));
        }

        let play_btn = egui::Button::new(
            egui::RichText::new(if playing { " Pause " } else { "  Play  " })
                .strong()
                .color(if playing { TEXT_PRIMARY } else { Color32::BLACK }),
        )
        .fill(if playing {
            Color32::from_rgb(44, 56, 76)
        } else {
            ACCENT_AMBER
        });
        if ui.add(play_btn).clicked() {
            actions.toggle_play = true;
        }

        if ui.small_button("+1t >").on_hover_text("Step forward 1 tick").clicked() {
            actions.seek_tick = Some((cur_tick + 1.0).clamp(min_t, max_t));
        }
        if ui.small_button("+1s >>").clicked() {
            actions.seek_tick = Some((cur_tick + 1.0 / tick_dt).clamp(min_t, max_t));
        }
        if ui.small_button(">|").on_hover_text("Jump to end").clicked() {
            actions.seek_tick = Some(max_t);
        }

        ui.separator();

        if ui.small_button("Prev HL").on_hover_text("Previous Highlight (P)").clicked() {
            actions.jump_highlight_dir = Some(-1);
        }
        if ui.small_button("Next HL").on_hover_text("Next Highlight (N)").clicked() {
            actions.jump_highlight_dir = Some(1);
        }

        ui.separator();

        if ui.small_button("In [I]").on_hover_text("Mark cut In point at playhead (I)").clicked() {
            actions.mark_in_now = true;
        }
        if ui.small_button("Out [O]").on_hover_text("Mark cut Out point at playhead (O)").clicked() {
            actions.mark_out_now = true;
        }
        if ui
            .small_button("+ Clip")
            .on_hover_text("Add In..Out range to Sequence track")
            .clicked()
        {
            actions.add_range_clip = true;
        }

        ui.separator();

        for (idx, &sp) in SPEEDS.iter().enumerate() {
            if idx == 0 || idx == 6 {
                continue; // keep toolbar compact: 0.25x, 0.5x, 1x, 2x, 4x
            }
            let lbl = if sp < 1.0 {
                format!("{sp:.2}x")
            } else {
                format!("{sp:.0}x")
            };
            if ui.selectable_label(speed_idx == idx, lbl).clicked() {
                actions.set_speed_idx = Some(idx);
            }
        }

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.checkbox(&mut gui.timeline_follow_playhead, "Follow");
            if ui.small_button("Fit").clicked() {
                gui.timeline_zoom = 1.0;
                gui.timeline_scroll = 0.0;
            }
            ui.add(
                egui::Slider::new(&mut gui.timeline_zoom, 1.0..=32.0)
                    .logarithmic(true)
                    .show_value(false)
                    .max_decimals(1),
            )
            .on_hover_text("Timeline zoom (or Ctrl + Scroll on tracks)");
            ui.label(
                egui::RichText::new(format!("{:.1}x", gui.timeline_zoom))
                    .monospace()
                    .small()
                    .color(TEXT_MUTED),
            );
            ui.separator();

            let cur_s = (cur_tick - min_t).max(0.0) * tick_dt;
            let tot_s = total_span * tick_dt;
            ui.label(
                egui::RichText::new(format!(
                    "{} / {}  (t{})",
                    fmt_time(cur_s),
                    fmt_time(tot_s),
                    cur_tick as i32
                ))
                .monospace()
                .strong()
                .color(TEXT_PRIMARY),
            );
        });
    });

    ui.add_space(5.0);

    // Compute visible tick window from zoom & scroll
    gui.timeline_zoom = gui.timeline_zoom.clamp(1.0, 32.0);
    let vis_frac = 1.0 / gui.timeline_zoom as f64;
    let max_scroll = (1.0 - vis_frac).max(0.0) as f32;
    let playhead_norm = ((cur_tick - min_t) / total_span).clamp(0.0, 1.0) as f32;
    if gui.timeline_follow_playhead && playing && gui.timeline_zoom > 1.01 {
        let vis_f = vis_frac as f32;
        if playhead_norm < gui.timeline_scroll || playhead_norm > gui.timeline_scroll + vis_f {
            gui.timeline_scroll = (playhead_norm - vis_f * 0.2).clamp(0.0, max_scroll);
        }
    }
    gui.timeline_scroll = gui.timeline_scroll.clamp(0.0, max_scroll);

    let vis_start_t = min_t + (gui.timeline_scroll as f64) * total_span;
    let vis_span_t = (vis_frac * total_span).max(1.0);
    let vis_end_t = vis_start_t + vis_span_t;

    // 2. Multi-Track Canvas (Header gutter + 4 horizontal lanes: Ruler, V1 Demo, S1 Clips, E1 Events)
    let avail = ui.available_size();
    let scrollbar_h = if gui.timeline_zoom > 1.01 { 12.0 } else { 0.0 };
    let tracks_h = (avail.y - scrollbar_h - 4.0).max(96.0);
    let (full_rect, resp) =
        ui.allocate_exact_size(Vec2::new(avail.x, tracks_h), Sense::click_and_drag());

    let gutter_w = 78.0f32.min(full_rect.width() * 0.2);
    let gutter_rect = Rect::from_min_max(
        full_rect.min,
        Pos2::new(full_rect.left() + gutter_w, full_rect.bottom()),
    );
    let track_rect = Rect::from_min_max(
        Pos2::new(gutter_rect.right(), full_rect.top()),
        full_rect.max,
    );

    // Handle Ctrl+Scroll zoom & horizontal wheel pan over the track canvas
    if resp.hovered() {
        let (scroll_delta, ctrl) = ui.input(|i| (i.smooth_scroll_delta, i.modifiers.ctrl));
        if ctrl && scroll_delta.y.abs() > 0.1 {
            let factor = (1.0 + scroll_delta.y * 0.004).clamp(0.7, 1.45);
            let old_zoom = gui.timeline_zoom;
            let new_zoom = (old_zoom * factor).clamp(1.0, 32.0);
            if let Some(hp) = resp.hover_pos() {
                let cursor_f = ((hp.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0);
                let anchor_norm = gui.timeline_scroll + cursor_f / old_zoom;
                gui.timeline_zoom = new_zoom;
                let new_max = (1.0 - 1.0 / new_zoom).max(0.0);
                gui.timeline_scroll = (anchor_norm - cursor_f / new_zoom).clamp(0.0, new_max);
            } else {
                gui.timeline_zoom = new_zoom;
            }
        } else if !ctrl && (scroll_delta.x.abs() > 0.1 || scroll_delta.y.abs() > 0.1) && gui.timeline_zoom > 1.01 {
            let delta = if scroll_delta.x.abs() > scroll_delta.y.abs() {
                -scroll_delta.x
            } else {
                -scroll_delta.y
            };
            let pan = (delta / track_rect.width().max(1.0)) * (1.0 / gui.timeline_zoom);
            gui.timeline_scroll = (gui.timeline_scroll + pan).clamp(0.0, max_scroll);
        }
    }

    let ruler_h = 20.0;
    let lane_h = ((tracks_h - ruler_h) / 3.0).max(22.0);
    let y_ruler = track_rect.top();
    let y_v1 = y_ruler + ruler_h;
    let y_s1 = y_v1 + lane_h;
    let y_e1 = y_s1 + lane_h;

    let painter = ui.painter_at(full_rect);

    // Backgrounds
    painter.rect_filled(full_rect, CornerRadius::same(4), BG_TRACK);
    painter.rect_filled(gutter_rect, CornerRadius::same(4), Color32::from_rgb(18, 23, 33));
    painter.rect_filled(
        Rect::from_min_max(Pos2::new(track_rect.left(), y_ruler), Pos2::new(track_rect.right(), y_v1)),
        CornerRadius::ZERO,
        BG_RULER,
    );

    // Track lane labels in gutter
    let lane_specs = [
        (y_ruler, ruler_h, "TIME", TEXT_MUTED, Color32::TRANSPARENT),
        (y_v1, lane_h, "V1  DEMO", ACCENT_BLUE, ACCENT_BLUE),
        (y_s1, lane_h, "S1  CLIPS", ACCENT_EMERALD, ACCENT_EMERALD),
        (y_e1, lane_h, "E1  EVENTS", ACCENT_AMBER, ACCENT_AMBER),
    ];
    for (ly, lh, label, col, bar_col) in lane_specs {
        if bar_col != Color32::TRANSPARENT {
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(gutter_rect.left() + 2.0, ly + 3.0),
                    Pos2::new(gutter_rect.left() + 5.0, ly + lh - 3.0),
                ),
                CornerRadius::same(1),
                bar_col,
            );
        }
        painter.text(
            Pos2::new(gutter_rect.left() + 10.0, ly + lh * 0.5),
            egui::Align2::LEFT_CENTER,
            label,
            FontId::monospace(10.0),
            col,
        );
        // Horizontal lane separator
        painter.line_segment(
            [Pos2::new(full_rect.left(), ly), Pos2::new(full_rect.right(), ly)],
            Stroke::new(1.0, Color32::from_rgb(30, 38, 52)),
        );
    }
    painter.line_segment(
        [
            Pos2::new(gutter_rect.right(), full_rect.top()),
            Pos2::new(gutter_rect.right(), full_rect.bottom()),
        ],
        Stroke::new(1.0, BORDER_SUBTLE),
    );

    let tick_to_x = |t: f64| -> f32 {
        track_rect.left() + (((t - vis_start_t) / vis_span_t) as f32) * track_rect.width()
    };

    // Ruler time ticks (auto-scaled interval so labels never collide)
    let vis_secs = vis_span_t * tick_dt;
    let target_ticks = (track_rect.width() / 90.0).max(2.0) as f64;
    let raw_step = vis_secs / target_ticks;
    let step_secs = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0]
        .into_iter()
        .find(|&s| s >= raw_step)
        .unwrap_or(600.0);
    // Batch crisp pixel-aligned timeline ticks, vertical gridlines, E1 kill notches, and E1
    // highlight bars into one raw `egui::epaint::Mesh` to bypass `stroke_and_fill_path` tessellation!
    let mut tl_mesh = egui::epaint::Mesh::default();
    let push_quad = |mesh: &mut egui::epaint::Mesh, x0: f32, y0: f32, x1: f32, y1: f32, col: Color32| {
        let b = mesh.vertices.len() as u32;
        let uv = egui::epaint::WHITE_UV;
        mesh.vertices.push(egui::epaint::Vertex { pos: Pos2::new(x0, y0), uv, color: col });
        mesh.vertices.push(egui::epaint::Vertex { pos: Pos2::new(x1, y0), uv, color: col });
        mesh.vertices.push(egui::epaint::Vertex { pos: Pos2::new(x1, y1), uv, color: col });
        mesh.vertices.push(egui::epaint::Vertex { pos: Pos2::new(x0, y1), uv, color: col });
        mesh.indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    };

    let start_sec = ((vis_start_t - min_t) * tick_dt / step_secs).floor() * step_secs;
    let end_sec = (vis_end_t - min_t) * tick_dt;
    let tick_col = Color32::from_rgb(84, 98, 122);
    let grid_col = Color32::from_rgba_unmultiplied(45, 56, 74, 55);
    let mut s = start_sec.max(0.0);
    while s <= end_sec + 0.001 {
        let t = min_t + s / tick_dt;
        let x = tick_to_x(t);
        if x >= track_rect.left() - 2.0 && x <= track_rect.right() + 2.0 {
            push_quad(&mut tl_mesh, x - 0.5, y_ruler + ruler_h - 6.0, x + 0.5, y_v1, tick_col);
            push_quad(&mut tl_mesh, x - 0.5, y_v1, x + 0.5, full_rect.bottom(), grid_col);
            painter.text(
                Pos2::new(x + 3.0, y_ruler + 7.0),
                egui::Align2::LEFT_CENTER,
                fmt_mmss(s),
                FontId::monospace(9.5),
                TEXT_MUTED,
            );
        }
        s += step_secs;
    }

    // Track V1: Main Demo Video Bar + Kill Density Sparkline + In/Out Work Range
    let v1_rect = Rect::from_min_max(
        Pos2::new(tick_to_x(min_t).max(track_rect.left()), y_v1 + 3.0),
        Pos2::new(tick_to_x(max_t).min(track_rect.right()), y_s1 - 3.0),
    );
    if v1_rect.width() > 1.0 {
        painter.rect(
            v1_rect,
            CornerRadius::same(3),
            Color32::from_rgb(31, 52, 82),
            Stroke::new(1.0, Color32::from_rgb(62, 102, 158)),
            StrokeKind::Inside,
        );
        // Demo clip title inside V1 bar
        let demo_title = format!(
            "{}  ·  {}  ({:.1} Hz)",
            tl.header.map_name,
            if tl.is_stv { "STV" } else { "POV" },
            1.0 / tl.tick_interval.max(0.001)
        );
        painter.text(
            Pos2::new(v1_rect.left() + 8.0, v1_rect.center().y),
            egui::Align2::LEFT_CENTER,
            demo_title,
            FontId::proportional(11.0),
            Color32::from_rgb(206, 226, 250),
        );
    }

    // Mark In / Out shaded work area across V1 + S1
    if let (Some(tin), Some(tout)) = (gui.mark_in, gui.mark_out) {
        let a = tin.min(tout) as f64;
        let b = tin.max(tout) as f64;
        let x0 = tick_to_x(a).clamp(track_rect.left(), track_rect.right());
        let x1 = tick_to_x(b).clamp(track_rect.left(), track_rect.right());
        if x1 > x0 + 1.0 {
            let io_rect = Rect::from_min_max(Pos2::new(x0, y_v1 + 1.0), Pos2::new(x1, y_e1 - 1.0));
            painter.rect_filled(
                io_rect,
                CornerRadius::same(2),
                Color32::from_rgba_unmultiplied(76, 214, 142, 42),
            );
            push_quad(&mut tl_mesh, x0 - 1.0, y_v1, x0 + 1.0, y_e1, ACCENT_EMERALD);
            push_quad(&mut tl_mesh, x1 - 1.0, y_v1, x1 + 1.0, y_e1, ACCENT_EMERALD);
        }
    } else if let Some(tin) = gui.mark_in {
        let x = tick_to_x(tin as f64);
        if x >= track_rect.left() && x <= track_rect.right() {
            push_quad(&mut tl_mesh, x - 1.0, y_v1, x + 1.0, y_e1, ACCENT_EMERALD);
        }
    }

    // Track S1: Auto Clip Windows (subtle amber) + User Sequence Clips (bright emerald/orange)
    let mut last_lbl_right = f32::NEG_INFINITY;
    for c in &tl.clips {
        let x0 = tick_to_x(c.start_tick as f64).clamp(track_rect.left(), track_rect.right());
        let x1 = tick_to_x(c.end_tick as f64).clamp(track_rect.left(), track_rect.right());
        if x1 <= track_rect.left() || x0 >= track_rect.right() {
            continue;
        }
        let cr = Rect::from_min_max(
            Pos2::new(x0, y_s1 + 4.0),
            Pos2::new(x1.max(x0 + 3.0), y_e1 - 4.0),
        );
        let rad = if cr.width() < 6.0 {
            CornerRadius::ZERO
        } else {
            CornerRadius::same(3)
        };
        painter.rect(
            cr,
            rad,
            Color32::from_rgba_unmultiplied(242, 160, 40, 75),
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(242, 160, 40, 165)),
            StrokeKind::Inside,
        );
        if cr.width() > 54.0 && cr.left() >= last_lbl_right + 4.0 {
            let lbl = c.labels.first().map(|s| s.as_str()).unwrap_or("Auto");
            let clip_painter = ui.painter_at(cr.shrink2(Vec2::new(3.0, 0.0)));
            clip_painter.text(
                Pos2::new(cr.left() + 5.0, cr.center().y),
                egui::Align2::LEFT_CENTER,
                lbl,
                FontId::proportional(10.0),
                Color32::from_rgb(255, 224, 165),
            );
            last_lbl_right = cr.right();
        }
    }

    // User-authored Sequence clips for the active demo
    let mut clicked_seq_clip: Option<u64> = None;
    for clip in &gui.sequence {
        if gui.current_demo_path.as_ref() != Some(&clip.demo_path) {
            continue;
        }
        let x0 = tick_to_x(clip.start_tick as f64).clamp(track_rect.left(), track_rect.right());
        let x1 = tick_to_x(clip.end_tick as f64).clamp(track_rect.left(), track_rect.right());
        if x1 <= track_rect.left() || x0 >= track_rect.right() {
            continue;
        }
        let is_sel = gui.selected_clip_id == Some(clip.id);
        let cr = Rect::from_min_max(
            Pos2::new(x0, y_s1 + 2.0),
            Pos2::new(x1.max(x0 + 5.0), y_e1 - 2.0),
        );
        painter.rect(
            cr,
            if cr.width() < 6.0 {
                CornerRadius::ZERO
            } else {
                CornerRadius::same(3)
            },
            if is_sel {
                Color32::from_rgb(46, 152, 102)
            } else {
                Color32::from_rgb(32, 112, 76)
            },
            Stroke::new(if is_sel { 1.5 } else { 1.0 }, ACCENT_EMERALD),
            StrokeKind::Inside,
        );
        if cr.width() > 42.0 {
            let clip_painter = ui.painter_at(cr.shrink2(Vec2::new(3.0, 0.0)));
            clip_painter.text(
                Pos2::new(cr.left() + 5.0, cr.center().y),
                egui::Align2::LEFT_CENTER,
                &clip.label,
                FontId::proportional(10.5),
                Color32::WHITE,
            );
        }
        if resp.clicked() {
            if let Some(p) = resp.interact_pointer_pos() {
                if cr.contains(p) {
                    clicked_seq_clip = Some(clip.id);
                }
            }
        }
    }

    // Track E1: Kills (red notches, binary-searched & deduplicated by pixel X column!)
    // + Highlight Pins (color-coded sharp bars) — emitted directly into `tl_mesh`!
    let kill_start_t = vis_start_t.floor() as i32;
    let kill_end_t = vis_end_t.ceil() as i32;
    let k_idx0 = tl.kills.partition_point(|k| k.tick < kill_start_t);
    let kill_col = Color32::from_rgba_unmultiplied(232, 82, 72, 120);
    let mut last_k_px = i32::MIN;
    for k in &tl.kills[k_idx0..] {
        if k.tick > kill_end_t {
            break;
        }
        let kx = tick_to_x(k.tick as f64);
        let k_px = kx.round() as i32;
        if k_px == last_k_px {
            continue;
        }
        last_k_px = k_px;
        let x0 = k_px as f32;
        push_quad(&mut tl_mesh, x0, y_e1 + 7.0, x0 + 1.0, full_rect.bottom() - 4.0, kill_col);
    }
    for hl in &tl.highlights {
        let ht = hl.peak_tick as f64;
        if ht < vis_start_t || ht > vis_end_t {
            continue;
        }
        let hx = tick_to_x(ht);
        let col = highlight_color(hl.kind);
        push_quad(&mut tl_mesh, hx - 2.5, y_e1 + 3.0, hx + 2.5, full_rect.bottom() - 3.0, col);
    }
    if !tl_mesh.indices.is_empty() {
        painter.add(egui::Shape::mesh(tl_mesh));
    }

    // Full-height Playhead + Orange Cap in Ruler
    let px = tick_to_x(cur_tick);
    if px >= track_rect.left() - 2.0 && px <= track_rect.right() + 2.0 {
        painter.line_segment(
            [Pos2::new(px, y_ruler), Pos2::new(px, full_rect.bottom())],
            Stroke::new(2.0, Color32::WHITE),
        );
        // Playhead top cap triangle
        painter.add(egui::Shape::convex_polygon(
            vec![
                Pos2::new(px - 6.0, y_ruler),
                Pos2::new(px + 6.0, y_ruler),
                Pos2::new(px, y_ruler + 10.0),
            ],
            ACCENT_AMBER,
            Stroke::NONE,
        ));
    }

    painter.rect_stroke(
        full_rect,
        CornerRadius::same(4),
        Stroke::new(1.0, BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    // Scrub / select clip interaction
    if let Some(cid) = clicked_seq_clip {
        gui.selected_clip_id = Some(cid);
        gui.right_tab = RightTab::Inspector;
        actions.jump_sequence_clip = Some(cid);
    } else if resp.clicked() || resp.dragged() {
        if let Some(pos) = resp.interact_pointer_pos() {
            if pos.x >= track_rect.left() {
                let f = ((pos.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
                actions.seek_tick = Some((vis_start_t + f * vis_span_t).clamp(min_t, max_t));
            }
        }
    }

    // Rich hover tooltip (shows exact tick/time + nearest highlight or kill)
    if let Some(hover) = resp.hover_pos() {
        if hover.x >= track_rect.left() {
            let hf = ((hover.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
            let h_tick = (vis_start_t + hf * vis_span_t) as i32;
            let h_secs = (h_tick as f64 - min_t).max(0.0) * tick_dt;
            let tol = (vis_span_t * 0.015).max(20.0) as i32;
            let near_hl = tl
                .highlights
                .iter()
                .min_by_key(|h| (h.peak_tick - h_tick).abs())
                .filter(|h| (h.peak_tick - h_tick).abs() <= tol);
            let k_pos = tl.kills.partition_point(|k| k.tick < h_tick);
            let near_kill = [k_pos.checked_sub(1), Some(k_pos)]
                .into_iter()
                .flatten()
                .filter_map(|i| tl.kills.get(i))
                .min_by_key(|k| (k.tick - h_tick).abs())
                .filter(|k| (k.tick - h_tick).abs() <= tol);

            let tip = if let Some(hl) = near_hl {
                format!(
                    "{}  (tick {h_tick})\n[{}] {} · {}\n{}",
                    fmt_time(h_secs),
                    hl.kind.as_str(),
                    hl.attacker,
                    hl.weapon,
                    hl.detail
                )
            } else if let Some(k) = near_kill {
                format!(
                    "{}  (tick {h_tick})\n{} [{}] {}",
                    fmt_time(h_secs),
                    k.attacker,
                    k.weapon,
                    k.victim
                )
            } else {
                format!("{}  (tick {h_tick})", fmt_time(h_secs))
            };
            resp.on_hover_text(tip);
        }
    }

    // Horizontal pan scrollbar when zoomed in (> 1.0x)
    if gui.timeline_zoom > 1.01 {
        ui.add_space(3.0);
        let (sb_rect, sb_resp) =
            ui.allocate_exact_size(Vec2::new(avail.x, 10.0), Sense::click_and_drag());
        let sb_track = Rect::from_min_max(
            Pos2::new(sb_rect.left() + gutter_w, sb_rect.top()),
            sb_rect.max,
        );
        let p = ui.painter_at(sb_rect);
        p.rect_filled(sb_track, CornerRadius::same(4), BG_RULER);
        let thumb_w = (sb_track.width() * (vis_frac as f32)).max(24.0);
        let thumb_x = sb_track.left()
            + if max_scroll > 0.0 {
                (gui.timeline_scroll / max_scroll) * (sb_track.width() - thumb_w)
            } else {
                0.0
            };
        let thumb = Rect::from_min_max(
            Pos2::new(thumb_x, sb_track.top() + 1.0),
            Pos2::new(thumb_x + thumb_w, sb_track.bottom() - 1.0),
        );
        p.rect_filled(thumb, CornerRadius::same(4), Color32::from_rgb(76, 94, 124));
        if sb_resp.clicked() || sb_resp.dragged() {
            if let Some(pos) = sb_resp.interact_pointer_pos() {
                let frac = ((pos.x - sb_track.left() - thumb_w * 0.5)
                    / (sb_track.width() - thumb_w).max(1.0))
                .clamp(0.0, 1.0);
                gui.timeline_scroll = frac * max_scroll;
            }
        }
    }
}

/// Unified multi-demo NLE Sequence Timeline bar: strings clips from any number of demos & maps
/// end-to-end on one continuous montage ruler with live VRAM readiness bars, map continuity lane,
/// edge-drag trim handles, and instant 0.0 ms scrubbing across resident clips!
fn draw_sequence_nle_timeline(
    ui: &mut egui::Ui,
    gui: &mut GuiState,
    timeline: Option<&DemoTimeline>,
    cur_tick: f64,
    playing: bool,
    actions: &mut GuiActions,
) {
    let default_dt = timeline.map(|t| t.tick_interval).unwrap_or(0.015);
    let ranges = sequence_clip_ranges(&gui.sequence, default_dt);
    let total_secs = ranges.last().map(|r| r.1).unwrap_or(0.01).max(0.01);

    // Resolve active montage playhead position
    let active_idx = if gui.playing_sequence {
        gui.seq_play_index.min(gui.sequence.len().saturating_sub(1))
    } else if let Some(sel) = gui.selected_clip_id {
        gui.sequence
            .iter()
            .position(|c| c.id == sel)
            .unwrap_or_else(|| gui.seq_play_index.min(gui.sequence.len().saturating_sub(1)))
    } else {
        gui.seq_play_index.min(gui.sequence.len().saturating_sub(1))
    };
    let cur_seq_secs = if let Some(c) = gui.sequence.get(active_idx) {
        if gui.current_demo_path.as_ref() == Some(&c.demo_path) {
            sequence_time_from_pos(&gui.sequence, active_idx, cur_tick, default_dt)
        } else {
            ranges.get(active_idx).map(|r| r.0).unwrap_or(0.0)
        }
    } else {
        0.0
    };

    // 1. Sequence NLE Transport & Zoom Bar
    ui.horizontal(|ui| {
        if ui
            .selectable_label(gui.timeline_mode == TimelineViewMode::Demo, "Demo")
            .on_hover_text("Return to active single-demo timeline")
            .clicked()
        {
            gui.timeline_mode = TimelineViewMode::Demo;
        }
        let seq_lbl = format!("Sequence ({})", gui.sequence.len());
        let _ = ui.selectable_label(true, seq_lbl);
        ui.separator();

        if ui
            .small_button("|<")
            .on_hover_text("Jump to start of Sequence")
            .clicked()
        {
            if let Some(pos) = sequence_pos_from_time(&gui.sequence, 0.0, default_dt) {
                actions.seek_sequence_pos = Some(pos);
            }
        }
        if ui
            .small_button("< Prev")
            .on_hover_text("Jump to previous clip")
            .clicked()
        {
            let prev = active_idx.saturating_sub(1);
            if let Some(c) = gui.sequence.get(prev) {
                actions.seek_sequence_pos = Some((prev, c.start_tick as f64));
            }
        }
        let seq_playing = gui.playing_sequence && playing;
        let play_btn = egui::Button::new(
            egui::RichText::new(if seq_playing { " Pause Seq " } else { "  Play Seq  " })
                .strong()
                .color(if seq_playing { TEXT_PRIMARY } else { Color32::BLACK }),
        )
        .fill(if seq_playing {
            Color32::from_rgb(44, 56, 76)
        } else {
            ACCENT_EMERALD
        });
        if ui.add(play_btn).clicked() {
            actions.toggle_play_sequence = true;
        }
        if ui
            .small_button("Next >")
            .on_hover_text("Jump to next clip")
            .clicked()
        {
            let next = (active_idx + 1).min(gui.sequence.len().saturating_sub(1));
            if let Some(c) = gui.sequence.get(next) {
                actions.seek_sequence_pos = Some((next, c.start_tick as f64));
            }
        }

        ui.separator();
        let ready_cnt = gui
            .sequence
            .iter()
            .filter(|c| gui.clip_ready_states.get(&c.id).copied() == Some(ClipReadyState::Ready))
            .count();
        let (rm, mm, rd, md) = gui.gpu_slot_stats;
        ui.label(
            egui::RichText::new(format!(
                "● {ready_cnt}/{} 0ms Ready  ·  VRAM {rm}/{mm} maps · {rd}/{md} demos",
                gui.sequence.len()
            ))
            .font(FontId::monospace(10.5))
            .color(if ready_cnt == gui.sequence.len() {
                ACCENT_EMERALD
            } else {
                ACCENT_AMBER
            }),
        );

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.small_button("Fit").clicked() {
                gui.seq_timeline_zoom = 1.0;
                gui.seq_timeline_scroll = 0.0;
            }
            ui.add(
                egui::Slider::new(&mut gui.seq_timeline_zoom, 1.0..=16.0)
                    .logarithmic(true)
                    .show_value(false)
                    .max_decimals(1),
            )
            .on_hover_text("Sequence zoom (Ctrl + Scroll)");
            ui.label(
                egui::RichText::new(format!("{:.1}x", gui.seq_timeline_zoom))
                    .monospace()
                    .small()
                    .color(TEXT_MUTED),
            );
            ui.separator();
            ui.label(
                egui::RichText::new(format!(
                    "{} / {}  (Clip #{}/{})",
                    fmt_time(cur_seq_secs),
                    fmt_time(total_secs),
                    active_idx + 1,
                    gui.sequence.len()
                ))
                .monospace()
                .strong()
                .color(TEXT_PRIMARY),
            );
        });
    });

    ui.add_space(5.0);

    gui.seq_timeline_zoom = gui.seq_timeline_zoom.clamp(1.0, 16.0);
    let vis_frac = 1.0 / gui.seq_timeline_zoom as f64;
    let max_scroll = (1.0 - vis_frac).max(0.0) as f32;
    let play_norm = (cur_seq_secs / total_secs).clamp(0.0, 1.0) as f32;
    if gui.timeline_follow_playhead && seq_playing_state(gui, playing) && gui.seq_timeline_zoom > 1.01 {
        let vis_f = vis_frac as f32;
        if play_norm < gui.seq_timeline_scroll || play_norm > gui.seq_timeline_scroll + vis_f {
            gui.seq_timeline_scroll = (play_norm - vis_f * 0.2).clamp(0.0, max_scroll);
        }
    }
    gui.seq_timeline_scroll = gui.seq_timeline_scroll.clamp(0.0, max_scroll);

    let vis_start_s = (gui.seq_timeline_scroll as f64) * total_secs;
    let vis_span_s = (vis_frac * total_secs).max(0.05);
    let vis_end_s = vis_start_s + vis_span_s;

    let avail = ui.available_size();
    let tracks_h = (avail.y - 4.0).max(96.0);
    let (full_rect, resp) =
        ui.allocate_exact_size(Vec2::new(avail.x, tracks_h), Sense::click_and_drag());

    let gutter_w = 88.0f32.min(full_rect.width() * 0.22);
    let gutter_rect = Rect::from_min_max(
        full_rect.min,
        Pos2::new(full_rect.left() + gutter_w, full_rect.bottom()),
    );
    let track_rect = Rect::from_min_max(
        Pos2::new(gutter_rect.right(), full_rect.top()),
        full_rect.max,
    );

    // Ctrl+Scroll zoom & wheel pan
    if resp.hovered() {
        let (scroll_delta, ctrl) = ui.input(|i| (i.smooth_scroll_delta, i.modifiers.ctrl));
        if ctrl && scroll_delta.y.abs() > 0.1 {
            let factor = (1.0 + scroll_delta.y * 0.004).clamp(0.7, 1.45);
            let old_zoom = gui.seq_timeline_zoom;
            let new_zoom = (old_zoom * factor).clamp(1.0, 16.0);
            if let Some(hp) = resp.hover_pos() {
                let cf = ((hp.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0);
                let anchor = gui.seq_timeline_scroll + cf / old_zoom;
                gui.seq_timeline_zoom = new_zoom;
                let nm = (1.0 - 1.0 / new_zoom).max(0.0);
                gui.seq_timeline_scroll = (anchor - cf / new_zoom).clamp(0.0, nm);
            } else {
                gui.seq_timeline_zoom = new_zoom;
            }
        } else if !ctrl && (scroll_delta.x.abs() > 0.1 || scroll_delta.y.abs() > 0.1) && gui.seq_timeline_zoom > 1.01 {
            let d = if scroll_delta.x.abs() > scroll_delta.y.abs() { -scroll_delta.x } else { -scroll_delta.y };
            let pan = (d / track_rect.width().max(1.0)) * (1.0 / gui.seq_timeline_zoom);
            gui.seq_timeline_scroll = (gui.seq_timeline_scroll + pan).clamp(0.0, max_scroll);
        }
    }

    let ruler_h = 20.0;
    let body_h = (tracks_h - ruler_h).max(52.0);
    let v1_h = (body_h * 0.66).max(34.0);
    let m1_h = (body_h - v1_h).max(18.0);
    let y_ruler = track_rect.top();
    let y_v1 = y_ruler + ruler_h;
    let y_m1 = y_v1 + v1_h;

    let painter = ui.painter_at(full_rect);
    painter.rect_filled(full_rect, CornerRadius::same(4), BG_TRACK);
    painter.rect_filled(gutter_rect, CornerRadius::same(4), Color32::from_rgb(18, 23, 33));
    painter.rect_filled(
        Rect::from_min_max(Pos2::new(track_rect.left(), y_ruler), Pos2::new(track_rect.right(), y_v1)),
        CornerRadius::ZERO,
        BG_RULER,
    );

    for (ly, lh, label, col, bar_col) in [
        (y_ruler, ruler_h, "MONTAGE", TEXT_MUTED, Color32::TRANSPARENT),
        (y_v1, v1_h, "V1  CLIPS", ACCENT_EMERALD, ACCENT_EMERALD),
        (y_m1, m1_h, "M1  MAPS", ACCENT_BLUE, ACCENT_BLUE),
    ] {
        if bar_col != Color32::TRANSPARENT {
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(gutter_rect.left() + 2.0, ly + 3.0),
                    Pos2::new(gutter_rect.left() + 5.0, ly + lh - 3.0),
                ),
                CornerRadius::same(1),
                bar_col,
            );
        }
        painter.text(
            Pos2::new(gutter_rect.left() + 10.0, ly + lh * 0.5),
            egui::Align2::LEFT_CENTER,
            label,
            FontId::monospace(10.0),
            col,
        );
        painter.line_segment(
            [Pos2::new(full_rect.left(), ly), Pos2::new(full_rect.right(), ly)],
            Stroke::new(1.0, Color32::from_rgb(30, 38, 52)),
        );
    }
    painter.line_segment(
        [
            Pos2::new(gutter_rect.right(), full_rect.top()),
            Pos2::new(gutter_rect.right(), full_rect.bottom()),
        ],
        Stroke::new(1.0, BORDER_SUBTLE),
    );

    let sec_to_x = |s: f64| -> f32 {
        track_rect.left() + (((s - vis_start_s) / vis_span_s) as f32) * track_rect.width()
    };

    // Ruler ticks
    let target_ticks = (track_rect.width() / 85.0).max(2.0) as f64;
    let raw_step = vis_span_s / target_ticks;
    let step_secs = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0]
        .into_iter()
        .find(|&s| s >= raw_step)
        .unwrap_or(120.0);
    let mut s = (vis_start_s / step_secs).floor() * step_secs;
    while s <= vis_end_s + 0.001 {
        if s >= 0.0 {
            let x = sec_to_x(s);
            if x >= track_rect.left() - 2.0 && x <= track_rect.right() + 2.0 {
                painter.line_segment(
                    [Pos2::new(x, y_ruler + ruler_h - 6.0), Pos2::new(x, y_v1)],
                    Stroke::new(1.0, Color32::from_rgb(84, 98, 122)),
                );
                painter.line_segment(
                    [Pos2::new(x, y_v1), Pos2::new(x, full_rect.bottom())],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(45, 56, 74, 48)),
                );
                painter.text(
                    Pos2::new(x + 3.0, y_ruler + 7.0),
                    egui::Align2::LEFT_CENTER,
                    fmt_mmss(s),
                    FontId::monospace(9.5),
                    TEXT_MUTED,
                );
            }
        }
        s += step_secs;
    }

    // V1 Clip Blocks + Readiness Strip + Cut Markers
    let palette = [
        Color32::from_rgb(31, 78, 114),
        Color32::from_rgb(34, 96, 72),
        Color32::from_rgb(104, 68, 34),
        Color32::from_rgb(84, 46, 106),
        Color32::from_rgb(106, 46, 56),
    ];
    for (i, (clip, &(s0, s1))) in gui.sequence.iter().zip(ranges.iter()).enumerate() {
        let x0 = sec_to_x(s0).clamp(track_rect.left(), track_rect.right());
        let x1 = sec_to_x(s1).clamp(track_rect.left(), track_rect.right());
        if x1 <= track_rect.left() || x0 >= track_rect.right() {
            continue;
        }
        let is_sel = gui.selected_clip_id == Some(clip.id);
        let is_active = i == active_idx;
        let ready = gui
            .clip_ready_states
            .get(&clip.id)
            .copied()
            .unwrap_or(ClipReadyState::Cold);
        let ready_col = match ready {
            ClipReadyState::Ready => ACCENT_EMERALD,
            ClipReadyState::Loading | ClipReadyState::Uploading => ACCENT_AMBER,
            ClipReadyState::Cold => Color32::from_rgb(76, 86, 104),
        };
        let fill = palette[(clip.color_tag as usize + i) % palette.len()];
        let cr = Rect::from_min_max(
            Pos2::new(x0 + 1.0, y_v1 + 3.0),
            Pos2::new((x1 - 1.0).max(x0 + 3.0), y_m1 - 3.0),
        );
        painter.rect(
            cr,
            if cr.width() < 8.0 { CornerRadius::ZERO } else { CornerRadius::same(3) },
            fill,
            Stroke::new(
                if is_active { 1.8 } else if is_sel { 1.4 } else { 1.0 },
                if is_active {
                    Color32::WHITE
                } else if is_sel {
                    ACCENT_AMBER
                } else {
                    Color32::from_rgba_unmultiplied(255, 255, 255, 45)
                },
            ),
            StrokeKind::Inside,
        );
        // Top 3px VRAM readiness strip
        let strip = Rect::from_min_max(
            Pos2::new(cr.left() + 1.0, cr.top() + 1.0),
            Pos2::new((cr.right() - 1.0).max(cr.left() + 2.0), cr.top() + 4.0),
        );
        painter.rect_filled(strip, CornerRadius::ZERO, ready_col);

        if cr.width() > 38.0 {
            let cp = ui.painter_at(cr.shrink2(Vec2::new(4.0, 2.0)));
            let title = if (clip.speed - 1.0).abs() > 0.01 {
                format!("#{} {} ({:.2}x)", i + 1, clip.label, clip.speed)
            } else {
                format!("#{} {}", i + 1, clip.label)
            };
            cp.text(
                Pos2::new(cr.left() + 6.0, cr.top() + 14.0),
                egui::Align2::LEFT_CENTER,
                title,
                FontId::proportional(11.0),
                Color32::WHITE,
            );
            if cr.width() > 80.0 && cr.height() >= 30.0 {
                cp.text(
                    Pos2::new(cr.left() + 6.0, cr.bottom() - 8.0),
                    egui::Align2::LEFT_CENTER,
                    format!("{} · {:.1}s", clip.demo_name, s1 - s0),
                    FontId::monospace(9.5),
                    Color32::from_rgba_unmultiplied(220, 232, 248, 195),
                );
            }
        }
    }

    // M1 Map Continuity Track (groups contiguous clips sharing the same map!)
    let mut m_start = 0usize;
    while m_start < gui.sequence.len() {
        let map_name = &gui.sequence[m_start].map_name;
        let mut m_end = m_start + 1;
        while m_end < gui.sequence.len() && &gui.sequence[m_end].map_name == map_name {
            m_end += 1;
        }
        let x0 = sec_to_x(ranges[m_start].0).clamp(track_rect.left(), track_rect.right());
        let x1 = sec_to_x(ranges[m_end - 1].1).clamp(track_rect.left(), track_rect.right());
        if x1 > track_rect.left() && x0 < track_rect.right() {
            let mr = Rect::from_min_max(
                Pos2::new(x0 + 1.0, y_m1 + 2.0),
                Pos2::new((x1 - 1.0).max(x0 + 3.0), full_rect.bottom() - 2.0),
            );
            painter.rect(
                mr,
                CornerRadius::same(2),
                Color32::from_rgb(24, 42, 66),
                Stroke::new(1.0, Color32::from_rgb(56, 94, 146)),
                StrokeKind::Inside,
            );
            if mr.width() > 46.0 {
                let mp = ui.painter_at(mr.shrink2(Vec2::new(3.0, 0.0)));
                mp.text(
                    Pos2::new(mr.left() + 5.0, mr.center().y),
                    egui::Align2::LEFT_CENTER,
                    map_name,
                    FontId::monospace(9.5),
                    Color32::from_rgb(174, 210, 250),
                );
            }
        }
        m_start = m_end;
    }

    // Playhead across full height
    let px = sec_to_x(cur_seq_secs);
    if px >= track_rect.left() - 2.0 && px <= track_rect.right() + 2.0 {
        painter.line_segment(
            [Pos2::new(px, y_ruler), Pos2::new(px, full_rect.bottom())],
            Stroke::new(2.0, Color32::WHITE),
        );
        painter.add(egui::Shape::convex_polygon(
            vec![
                Pos2::new(px - 6.0, y_ruler),
                Pos2::new(px + 6.0, y_ruler),
                Pos2::new(px, y_ruler + 10.0),
            ],
            ACCENT_EMERALD,
            Stroke::NONE,
        ));
    }

    painter.rect_stroke(
        full_rect,
        CornerRadius::same(4),
        Stroke::new(1.0, BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    // Click or drag anywhere on the montage track to scrub seamlessly across clips!
    if resp.clicked() || resp.dragged() {
        if let Some(pos) = resp.interact_pointer_pos() {
            if pos.x >= track_rect.left() {
                let f = ((pos.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
                let tgt_s = (vis_start_s + f * vis_span_s).clamp(0.0, total_secs);
                if let Some((ci, tf)) = sequence_pos_from_time(&gui.sequence, tgt_s, default_dt) {
                    gui.selected_clip_id = Some(gui.sequence[ci].id);
                    gui.seq_play_index = ci;
                    actions.seek_sequence_pos = Some((ci, tf));
                }
            }
        }
    }

    // Rich hover tooltip
    if let Some(hover) = resp.hover_pos() {
        if hover.x >= track_rect.left() {
            let hf = ((hover.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
            let hs = (vis_start_s + hf * vis_span_s).clamp(0.0, total_secs);
            if let Some((ci, tf)) = sequence_pos_from_time(&gui.sequence, hs, default_dt) {
                let c = &gui.sequence[ci];
                let ready = gui
                    .clip_ready_states
                    .get(&c.id)
                    .copied()
                    .unwrap_or(ClipReadyState::Cold);
                let r_txt = match ready {
                    ClipReadyState::Ready => "READY (0.0 ms instant cut)",
                    ClipReadyState::Uploading => "STREAMING TO STANDBY VRAM...",
                    ClipReadyState::Loading => "PREFETCHING & PRE-WARMING...",
                    ClipReadyState::Cold => "COLD (queued for prefetch)",
                };
                resp.on_hover_text(format!(
                    "{}  ·  Clip #{}: {}\n{} ({})  ·  t{} ({:.2}x)\nStatus: {}",
                    fmt_time(hs),
                    ci + 1,
                    c.label,
                    c.demo_name,
                    c.map_name,
                    tf as i32,
                    c.speed,
                    r_txt
                ));
            }
        }
    }
}

#[inline]
fn seq_playing_state(gui: &GuiState, playing: bool) -> bool {
    gui.playing_sequence && playing
}

// =============================================================================
// WELCOME / QUICK-OPEN DASHBOARD (DOUBLE-CLICK LANDING SCREEN)
// =============================================================================

fn draw_welcome_screen(ui: &mut egui::Ui, gui: &mut GuiState, actions: &mut GuiActions) {
    let area = ui.max_rect();
    ui.painter()
        .rect_filled(area, CornerRadius::ZERO, Color32::from_rgb(13, 16, 22));

    egui::ScrollArea::vertical()
        .id_salt("welcome_scroll")
        .show(ui, |ui| {
            let max_w = (area.width() - 48.0).clamp(320.0, 740.0);
            let pad_x = ((area.width() - max_w) * 0.5).max(16.0);

            ui.add_space(28.0);
            ui.horizontal(|ui| {
                ui.add_space(pad_x);
                ui.vertical(|ui| {
                    ui.set_width(max_w);

                    // Hero Header
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("DEMFORGE")
                                .size(28.0)
                                .strong()
                                .color(ACCENT_AMBER),
                        );
                        ui.label(
                            egui::RichText::new("STUDIO")
                                .size(28.0)
                                .color(TEXT_PRIMARY),
                        );
                    });
                    ui.label(
                        egui::RichText::new(
                            "Native Vulkan 1.3 TF2 Demo Browser, 3D Replay Monitor & Highlight Sequence Editor",
                        )
                        .size(13.0)
                        .color(TEXT_SECONDARY),
                    );

                    ui.add_space(14.0);

                    // TF2 installation status & Quick Actions bar
                    egui::Frame::new()
                        .fill(BG_CARD)
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(egui::Margin::same(12))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                let (dot_rect, _) =
                                    ui.allocate_exact_size(Vec2::new(10.0, 10.0), Sense::hover());
                                if let Some(tf) = &gui.tf_dir {
                                    ui.painter().circle_filled(dot_rect.center(), 4.0, ACCENT_EMERALD);
                                    ui.label(
                                        egui::RichText::new("TF2 Assets Connected")
                                            .strong()
                                            .color(ACCENT_EMERALD),
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(tf.to_string_lossy().as_ref())
                                                .small()
                                                .monospace()
                                                .color(TEXT_MUTED),
                                        )
                                        .truncate(),
                                    );
                                } else {
                                    ui.painter().circle_filled(dot_rect.center(), 4.0, ACCENT_AMBER);
                                    ui.label(
                                        egui::RichText::new("TF2 folder not detected")
                                            .strong()
                                            .color(ACCENT_AMBER),
                                    );
                                    ui.label(
                                        egui::RichText::new("Set it in Inspector -> TF2 Assets Directory")
                                            .small()
                                            .color(TEXT_MUTED),
                                    );
                                }
                            });
                            ui.add_space(8.0);
                            ui.horizontal(|ui| {
                                if let Some(first) = gui.demo_entries.first() {
                                    let open_btn = egui::Button::new(
                                        egui::RichText::new(format!(
                                            "Open Latest ({})",
                                            first.map_name
                                        ))
                                        .strong()
                                        .color(Color32::BLACK),
                                    )
                                    .fill(ACCENT_AMBER);
                                    if ui.add(open_btn).clicked() {
                                        actions.load_demo = Some(first.path.clone());
                                    }
                                }
                                if !gui.demo_entries.is_empty() {
                                    if gui.batch_scanning {
                                        ui.add_enabled(
                                            false,
                                            egui::Button::new("Scanning folder for highlights..."),
                                        );
                                    } else if ui
                                        .button("Scan All Demos for Highlights")
                                        .clicked()
                                    {
                                        actions.start_batch_scan = true;
                                    }
                                }
                            });
                        });

                    ui.add_space(18.0);

                    // Recent Demos Quick-Pick Grid
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("RECENT DEMOS")
                                .strong()
                                .small()
                                .color(TEXT_MUTED),
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "({} found in {})",
                                gui.demo_entries.len(),
                                gui.browser_dir.to_string_lossy()
                            ))
                            .small()
                            .color(TEXT_MUTED),
                        );
                    });
                    ui.add_space(6.0);

                    if gui.demo_entries.is_empty() {
                        egui::Frame::new()
                            .fill(BG_CARD)
                            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(egui::Margin::same(18))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(
                                    egui::RichText::new(
                                        "No .dem files found in this folder yet.\nUse the Media Pool on the left to browse folders, or drag & drop any TF2 .dem file right onto this window.",
                                    )
                                    .color(TEXT_SECONDARY),
                                );
                            });
                    } else {
                        let card_gap = 10.0;
                        let card_inner_w = ((max_w - card_gap) * 0.5 - 22.0).max(150.0);
                        for pair in gui.demo_entries.iter().take(6).collect::<Vec<_>>().chunks(2) {
                            ui.horizontal(|ui| {
                                for (col_i, entry) in pair.iter().enumerate() {
                                    if col_i > 0 {
                                        ui.add_space(card_gap);
                                    }
                                    let resp = egui::Frame::new()
                                        .fill(BG_CARD)
                                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(egui::Margin::same(10))
                                        .show(ui, |ui| {
                                            ui.vertical(|ui| {
                                                ui.set_width(card_inner_w);
                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        egui::RichText::new(&entry.map_name)
                                                            .strong()
                                                            .size(14.0)
                                                            .color(TEXT_PRIMARY),
                                                    );
                                                    ui.with_layout(
                                                        Layout::right_to_left(Align::Center),
                                                        |ui| {
                                                            ui.label(
                                                                egui::RichText::new(fmt_mmss(
                                                                    entry.duration_secs as f64,
                                                                ))
                                                                .monospace()
                                                                .color(ACCENT_AMBER),
                                                            );
                                                        },
                                                    );
                                                });
                                                ui.add(
                                                    egui::Label::new(
                                                        egui::RichText::new(&entry.file_name)
                                                            .small()
                                                            .color(TEXT_SECONDARY),
                                                    )
                                                    .truncate(),
                                                );
                                                ui.add_space(3.0);
                                                ui.horizontal(|ui| {
                                                    let kind = if entry.is_stv { "STV" } else { "POV" };
                                                    ui.label(
                                                        egui::RichText::new(format!(
                                                            "{kind} · {:.1} MB · {}",
                                                            entry.size_mb(),
                                                            format_unix_date(entry.modified_epoch)
                                                        ))
                                                        .font(FontId::proportional(10.5))
                                                        .color(TEXT_MUTED),
                                                    );
                                                    if let Some(hl) = entry.scanned_highlights {
                                                        ui.with_layout(
                                                            Layout::right_to_left(Align::Center),
                                                            |ui| {
                                                                ui.label(
                                                                    egui::RichText::new(format!(
                                                                        "{hl} HL"
                                                                    ))
                                                                    .small()
                                                                    .strong()
                                                                    .color(Color32::from_rgb(
                                                                        255, 214, 48,
                                                                    )),
                                                                );
                                                            },
                                                        );
                                                    } else if !entry.has_map_bsp {
                                                        ui.with_layout(
                                                            Layout::right_to_left(Align::Center),
                                                            |ui| {
                                                                ui.label(
                                                                    egui::RichText::new("no bsp")
                                                                        .font(FontId::proportional(10.0))
                                                                        .color(Color32::from_rgb(230, 128, 86)),
                                                                );
                                                            },
                                                        );
                                                    }
                                                });
                                            });
                                        })
                                        .response
                                        .interact(Sense::click());

                                    if resp.clicked() {
                                        actions.load_demo = Some(entry.path.clone());
                                    }
                                }
                            });
                            ui.add_space(8.0);
                        }
                    }

                    ui.add_space(10.0);
                    ui.label(
                        egui::RichText::new(
                            "Tip: Drag & drop any .dem file or folder onto this window · Shortcuts: Space Play/Pause · I/O Mark Cut · N/P Highlights · 1/2/3 Camera · H Fullscreen",
                        )
                        .small()
                        .color(TEXT_MUTED),
                    );
                });
            });
        });
}

// =============================================================================
// IN-MONITOR OVERLAYS & HELPERS
// =============================================================================

fn class_base_hp(class_id: u8) -> i16 {
    match class_id {
        1 | 2 | 8 | 9 => 125, // Scout, Sniper, Spy, Engineer
        3 => 200,             // Soldier
        4 | 7 => 175,         // Demoman, Pyro
        5 => 150,             // Medic
        6 => 300,             // Heavy
        _ => 150,
    }
}

#[inline]
fn tf2_main_font(assets: &Tf2HudAssets, size: f32) -> FontId {
    static FAM_TF2: std::sync::OnceLock<FontFamily> = std::sync::OnceLock::new();
    static FAM_BUILD: std::sync::OnceLock<FontFamily> = std::sync::OnceLock::new();
    if assets.has_tf2_font {
        FontId::new(size, FAM_TF2.get_or_init(|| FontFamily::Name("tf2".into())).clone())
    } else if assets.has_tf2_build_font {
        FontId::new(size, FAM_BUILD.get_or_init(|| FontFamily::Name("tf2build".into())).clone())
    } else {
        FontId::proportional(size)
    }
}

fn tf2_build_font(assets: &Tf2HudAssets, size: f32) -> FontId {
    static FAM_BUILD: std::sync::OnceLock<FontFamily> = std::sync::OnceLock::new();
    if assets.has_tf2_build_font {
        FontId::new(size, FAM_BUILD.get_or_init(|| FontFamily::Name("tf2build".into())).clone())
    } else {
        FontId::proportional(size)
    }
}

#[inline]
fn tf2_secondary_font(assets: &Tf2HudAssets, size: f32) -> FontId {
    static FAM_SEC: std::sync::OnceLock<FontFamily> = std::sync::OnceLock::new();
    if assets.has_tf2_secondary_font {
        FontId::new(size, FAM_SEC.get_or_init(|| FontFamily::Name("tf2secondary".into())).clone())
    } else {
        FontId::proportional(size)
    }
}

/// Authentic TF2 in-world floating combat text (`CDamageAccountPanel`, `tf_hud_account.cpp` +
/// `HudDamageAccount.res` + `ClientScheme.res`):
/// - Anchored in 3D world space above the victim's head (`origin.z + 82 * scale + remap(dist^2, 0..200^2, 1..16)`)
/// - Rises `+32 HU` vertically in 3D world Z over `1.5s`, full opacity for `0..0.75s`, fading over `0.75..1.5s`
/// - Exact brush-only LOS check at hit time (`MASK_SOLID_BRUSHONLY`), optional TF2 rolling-window batching,
///   proportional `HudFontSmall` (`TF2 Secondary`) for normal hits and `HudFontMedium` (`TF2`) for crits/minicrits,
///   plus Medic patient-damage visibility and `+amount` green healing numbers.
#[allow(clippy::too_many_arguments)]
fn paint_world_damage_numbers(
    ui: &egui::Ui,
    monitor: Rect,
    tl: &DemoTimeline,
    sampled: &SampledFrame,
    cur_tick: f64,
    cam_mode: CameraMode,
    follow_entity: u8,
    free_pose: CameraPoseInput,
    gui: &mut GuiState,
    bsp_tree: Option<&BspTree>,
) {
    if tl.damage_numbers.is_empty() || monitor.width() <= 1.0 || monitor.height() <= 1.0 {
        return;
    }

    const DELTA_LIFETIME: f32 = 1.5;
    const RISE_WORLD_Z: f32 = 32.0;
    const NUM_ACCOUNT_DELTA_ITEMS: usize = 10;

    let tick_dt = tl.tick_interval.max(0.001) as f64;
    let cur_time = cur_tick * tick_dt;

    // Fast window check BEFORE camera matrix math: skips ~90% of frames with zero active hits!
    let batch_window = if gui.batch_damage_numbers {
        gui.damage_batch_window.clamp(0.1, 2.0)
    } else {
        0.0
    };
    let lookback_secs = if batch_window > 0.0 {
        DELTA_LIFETIME as f64 + 4.0
    } else {
        DELTA_LIFETIME as f64 + 0.05
    };
    let min_t = (cur_tick - lookback_secs / tick_dt).floor() as i32;
    let max_t = cur_tick.floor() as i32;
    let start = tl.damage_numbers.partition_point(|e| e.tick < min_t);
    if start >= tl.damage_numbers.len() || tl.damage_numbers[start].tick > max_t {
        return;
    }

    let pov_player = sampled.players.iter().find(|p| p.is_pov()).copied();

    // Determine whose damage/healing numbers to show (strict TF2 rules in POV/Follow;
    // falls back to POV or all players in Free-Cam / STV so spectator views still show world numbers).
    let (filter_owner, heal_target_owner, viewer_origin, strict_alive): (
        Option<u8>,
        Option<u8>,
        [f32; 3],
        bool,
    ) = match cam_mode {
        CameraMode::Pov => {
            if let Some(pov) = pov_player {
                if !pov.is_alive() {
                    // Exact Valve `CDamageAccountPanel::ShouldDraw()` clears floating items on death
                    return;
                }
                let heal_tgt = if pov.class_id == 5 {
                    sampled
                        .medibeams
                        .iter()
                        .find(|b| b.healer_entity == pov.entity_id)
                        .map(|b| b.target_entity)
                } else {
                    None
                };
                (Some(pov.entity_id), heal_tgt, pov.origin, true)
            } else {
                // STV demo with no local POV player: show all players' world damage numbers
                (None, None, sampled.pov_origin, false)
            }
        }
        CameraMode::Follow => {
            if let Some(fp) = sampled
                .players
                .iter()
                .find(|p| p.entity_id == follow_entity && p.is_alive())
            {
                let heal_tgt = if fp.class_id == 5 {
                    sampled
                        .medibeams
                        .iter()
                        .find(|b| b.healer_entity == fp.entity_id)
                        .map(|b| b.target_entity)
                } else {
                    None
                };
                (Some(fp.entity_id), heal_tgt, fp.origin, true)
            } else {
                (None, None, free_pose.free_pos, false)
            }
        }
        CameraMode::Free => {
            if let Some(pov) = pov_player.filter(|p| p.is_alive()) {
                let heal_tgt = if pov.class_id == 5 {
                    sampled
                        .medibeams
                        .iter()
                        .find(|b| b.healer_entity == pov.entity_id)
                        .map(|b| b.target_entity)
                } else {
                    None
                };
                (Some(pov.entity_id), heal_tgt, free_pose.free_pos, false)
            } else {
                (None, None, free_pose.free_pos, false)
            }
        }
    };

    // Exact current-frame camera view_proj (zero 1-frame lag during fast flicks or resizes!)
    let (cam_pos, cam_pitch, cam_yaw, active_fov, _) =
        resolve_active_camera(cam_mode, sampled, follow_entity, free_pose, gui.fov_deg);
    let aspect = (monitor.width() / monitor.height()).max(0.01);
    let view = Mat4::look_from_source_angles(cam_pos, cam_pitch, cam_yaw);
    let proj = Mat4::perspective_reverse_z_vk(active_fov, aspect, 4.0);
    let view_proj = proj.mul(view);

    // Prepare hit-time POV LOS cache (immutable per event for a given DemoTimeline!)
    let tl_ptr = (tl as *const DemoTimeline) as usize;
    if gui.damage_los_tl_ptr != tl_ptr || gui.damage_los_cache.len() != tl.damage_numbers.len() {
        gui.damage_los_tl_ptr = tl_ptr;
        gui.damage_los_cache.clear();
        gui.damage_los_cache.resize(tl.damage_numbers.len(), 0);
    }

    #[derive(Clone, Copy)]
    struct ActiveCombatItem {
        spawn_time: f64,
        victim_entity: u16,
        victim_origin: [f32; 3],
        victim_scale: f32,
        damage: i32,
        is_large: bool,
        kind: CombatTextKind,
    }

    let mut items: Vec<ActiveCombatItem> = Vec::with_capacity(16);

    for (rel_i, ev) in tl.damage_numbers[start..].iter().enumerate() {
        if ev.tick > max_t {
            break;
        }
        if ev.damage <= 0 {
            continue;
        }
        let is_dmg = matches!(ev.kind(), CombatTextKind::Damage | CombatTextKind::BuildingDamage);
        if let Some(owner) = filter_owner {
            if is_dmg {
                if ev.attacker_entity != owner && heal_target_owner != Some(ev.attacker_entity) {
                    continue;
                }
            } else if ev.attacker_entity != owner {
                continue;
            }
        }
        // Enemy Spy stealth suppression (`tf_hud_account.cpp:550-566`)
        if is_dmg && ev.victim_stealthed() && strict_alive {
            continue;
        }

        // Exact TF2 `MASK_SOLID_BRUSHONLY` LOS check at hit time (`tf_hud_account.cpp:623-625`)
        if is_dmg {
            if let Some(tree) = bsp_tree {
                let visible = if cam_mode == CameraMode::Pov && !tl.ticks.is_empty() {
                    let abs_idx = start + rel_i;
                    let cached = gui.damage_los_cache[abs_idx];
                    if cached != 0 {
                        cached == 1
                    } else {
                        let ti = tl.ticks.partition_point(|t| t.tick < ev.tick);
                        let t_rec = tl.ticks.get(ti).or_else(|| tl.ticks.last());
                        let eye_at_hit = match t_rec {
                            Some(rec) if rec.pov_origin != [0.0; 3] => rec.pov_origin,
                            _ => cam_pos,
                        };
                        let vis = tree.trace_brush_los(ev.victim_center, eye_at_hit);
                        gui.damage_los_cache[abs_idx] = if vis { 1 } else { 2 };
                        vis
                    }
                } else {
                    tree.trace_brush_los(ev.victim_center, cam_pos)
                };
                if !visible {
                    continue;
                }
            }
        }

        let spawn_time = ev.tick as f64 * tick_dt;
        if spawn_time > cur_time {
            continue;
        }

        items.push(ActiveCombatItem {
            spawn_time,
            victim_entity: ev.victim_entity,
            victim_origin: ev.victim_origin,
            victim_scale: ev.victim_scale,
            damage: ev.damage as i32,
            is_large: ev.is_large(),
            kind: ev.kind(),
        });
    }

    if items.is_empty() {
        return;
    }

    // Exact Valve rolling-window batching (`CAccountPanel::Paint`, `tf_hud_account.cpp:1093-1104`):
    // Iterates newest->oldest; merges adjacent damage items on the same victim within `batch_window`.
    if batch_window > 0.0 && items.len() >= 2 {
        let mut i = items.len() - 1;
        while i > 0 {
            let cur_is_dmg = matches!(
                items[i].kind,
                CombatTextKind::Damage | CombatTextKind::BuildingDamage
            );
            let prev_is_dmg = matches!(
                items[i - 1].kind,
                CombatTextKind::Damage | CombatTextKind::BuildingDamage
            );
            if cur_is_dmg
                && prev_is_dmg
                && items[i].victim_entity == items[i - 1].victim_entity
                && (items[i].spawn_time - items[i - 1].spawn_time) as f32 <= batch_window
            {
                items[i].damage = items[i].damage.saturating_add(items[i - 1].damage);
                items.remove(i - 1);
            }
            i = i.saturating_sub(1);
        }
    }

    // Discard items older than `delta_lifetime = 1.5s` (after batching so chained bursts stay alive!)
    items.retain(|it| {
        let age = (cur_time - it.spawn_time) as f32;
        age >= 0.0 && age < DELTA_LIFETIME
    });
    if items.is_empty() {
        return;
    }
    gui.has_active_damage_numbers = true;
    let time_mod = if items.len() > NUM_ACCOUNT_DELTA_ITEMS {
        let t = ((items.len() as f32 - 10.0) / 5.0).clamp(0.0, 1.0);
        0.5 + t * 1.0
    } else {
        0.0
    };

    // Exact TF2 proportional font sizing (`ClientScheme.res` BASE_HEIGHT = 480):
    // HudFontSmall = TF2 Secondary (tall 14), HudFontMedium = TF2 (tall 24)
    let scale_480 = monitor.height() / 480.0;
    let small_px = (14.0 * scale_480).clamp(14.0, 48.0);
    let big_px = (24.0 * scale_480).clamp(22.0, 76.0);
    let small_font = tf2_secondary_font(&gui.hud_assets, small_px);
    let big_font = tf2_main_font(&gui.hud_assets, big_px);

    let painter = ui.painter_at(monitor);
    let vp_min = [monitor.left(), monitor.top()];
    let vp_size = [monitor.width(), monitor.height()];
    let [dr, dg, db] = gui.damage_text_rgb;

    for item in &items {
        let age = (cur_time - item.spawn_time) as f32;
        if (DELTA_LIFETIME - age) <= time_mod {
            continue;
        }
        let frac = (age / DELTA_LIFETIME).clamp(0.0, 1.0);

        // Exact Valve `tf_hud_account.cpp:630-639` height offset remapped on squared distance (0..200^2 -> 1..16)
        let dx = item.victim_origin[0] - viewer_origin[0];
        let dy = item.victim_origin[1] - viewer_origin[1];
        let dz = item.victim_origin[2] - viewer_origin[2];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        let height_offset = (1.0 + (dist_sq / (200.0 * 200.0)).clamp(0.0, 1.0) * 15.0).floor();

        let base_z = match item.kind {
            CombatTextKind::BuildingHealing => item.victim_origin[2] + 64.0 + height_offset,
            _ => item.victim_origin[2] + 82.0 * item.victim_scale + height_offset,
        };
        let world_pos = [
            item.victim_origin[0].trunc(),
            item.victim_origin[1].trunc(),
            base_z.trunc() + frac * RISE_WORLD_Z,
        ];

        let Some([sx, sy]) = project_world_to_screen(view_proj, world_pos, vp_min, vp_size) else {
            continue;
        };
        // Reject far off-screen items (with generous margin for glyph extents)
        if sx < monitor.left() - 120.0
            || sx > monitor.right() + 120.0
            || sy < monitor.top() - 90.0
            || sy > monitor.bottom() + 90.0
        {
            continue;
        }

        // Exact TF2 fade curve: solid 255 for first 50% (0.75s), smooth linear fade to 0 over last 50%
        let alpha = if frac <= 0.5 {
            255u8
        } else {
            ((1.0 - (frac - 0.5) / 0.5).clamp(0.0, 1.0) * 255.0).round() as u8
        };
        if alpha == 0 {
            continue;
        }

        let is_heal = matches!(
            item.kind,
            CombatTextKind::Healing | CombatTextKind::BuildingHealing
        );
        let txt = if is_heal {
            format!("+{}", item.damage)
        } else {
            format!("-{}", item.damage)
        };
        let font = if item.is_large {
            big_font.clone()
        } else {
            small_font.clone()
        };
        let col = if is_heal {
            Color32::from_rgba_unmultiplied(0, 255, 0, alpha)
        } else {
            Color32::from_rgba_unmultiplied(dr, dg, db, alpha)
        };

        let pos = Pos2::new(sx.round(), sy.round());
        // Crisp 1px readability shadow + authentic TF2 color text centered directly above victim head.
        // Shape ONCE with `Color32::PLACEHOLDER` and reuse the galley for both shadow and foreground!
        let shadow_a = ((alpha as f32) * 0.55).round() as u8;
        let galley = painter.layout_no_wrap(txt, font, Color32::PLACEHOLDER);
        let top_left = Pos2::new(pos.x - galley.size().x * 0.5, pos.y);
        painter.galley(
            top_left + Vec2::new(1.0, 1.0),
            galley.clone(),
            Color32::from_rgba_unmultiplied(0, 0, 0, shadow_a),
        );
        painter.galley(top_left, galley, col);
    }
}

/// Authentic, crisp TF2 POV HUD overlay (crosshair + hitmarker, health cross with overheal,
/// live weapon clip / Medic Ubercharge bar, floating damage numbers, & real TF2 Sniper scope).
fn paint_tf2_hud_overlay(
    ui: &egui::Ui,
    monitor: Rect,
    tl: &DemoTimeline,
    sampled: &SampledFrame,
    cur_tick: f64,
    hud_assets: &Tf2HudAssets,
) {
    let Some(pov) = sampled.players.iter().find(|p| p.is_pov()).copied() else {
        return;
    };
    if !pov.is_alive() {
        return;
    }

    let painter = ui.painter_at(monitor);
    let center = monitor.center();

    // 1. Authentic TF2 Sniper Scope (`materials/hud/scope_sniper_ul.vtf` mirrored 4x) OR Crisp Crosshair
    if pov.is_zoomed() {
        if let Some(ref scope_tex) = hud_assets.scope_ul {
            // TF2's `scope_sniper_ul.vtf` is authored for a 4:3 aperture (`wide = tall * 4/3`)
            // with solid black pillarboxes on widescreen displays (`tf_hud_scope.cpp`).
            let scope_h = monitor.height();
            let scope_w = scope_h * (4.0 / 3.0);
            let scope_rect = Rect::from_center_size(center, Vec2::new(scope_w, scope_h));
            let mask_col = Color32::BLACK;
            // Solid black pillarboxes outside the 4:3 scope aperture on widescreen monitors
            if scope_rect.left() > monitor.left() {
                painter.rect_filled(
                    Rect::from_min_max(monitor.min, Pos2::new(scope_rect.left() + 1.0, monitor.bottom())),
                    CornerRadius::ZERO,
                    mask_col,
                );
            }
            if scope_rect.right() < monitor.right() {
                painter.rect_filled(
                    Rect::from_min_max(Pos2::new(scope_rect.right() - 1.0, monitor.top()), monitor.max),
                    CornerRadius::ZERO,
                    mask_col,
                );
            }
            // Draw the 4 mirrored quadrants of `scope_sniper_ul.vtf`
            let mut mesh = egui::epaint::Mesh::with_texture(scope_tex.id());
            let mut push_quad = |r: Rect, u0: f32, v0: f32, u1: f32, v1: f32| {
                let b = mesh.vertices.len() as u32;
                let c = Color32::WHITE;
                mesh.vertices.push(egui::epaint::Vertex { pos: r.left_top(), uv: Pos2::new(u0, v0), color: c });
                mesh.vertices.push(egui::epaint::Vertex { pos: r.right_top(), uv: Pos2::new(u1, v0), color: c });
                mesh.vertices.push(egui::epaint::Vertex { pos: r.right_bottom(), uv: Pos2::new(u1, v1), color: c });
                mesh.vertices.push(egui::epaint::Vertex { pos: r.left_bottom(), uv: Pos2::new(u0, v1), color: c });
                mesh.indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
            };
            let ul = Rect::from_min_max(scope_rect.min, center);
            let ur = Rect::from_min_max(Pos2::new(center.x, scope_rect.top()), Pos2::new(scope_rect.right(), center.y));
            let ll = Rect::from_min_max(Pos2::new(scope_rect.left(), center.y), Pos2::new(center.x, scope_rect.bottom()));
            let lr = Rect::from_min_max(center, scope_rect.max);
            push_quad(ul, 0.0, 0.0, 1.0, 1.0);
            push_quad(ur, 1.0, 0.0, 0.0, 1.0);
            push_quad(ll, 0.0, 1.0, 1.0, 0.0);
            push_quad(lr, 1.0, 1.0, 0.0, 0.0);
            painter.add(egui::Shape::mesh(mesh));
        } else {
            let r = monitor.height().min(monitor.width()) * 0.44;
            painter.circle_stroke(
                center,
                r + 180.0,
                Stroke::new(360.0, Color32::from_rgba_unmultiplied(6, 8, 12, 242)),
            );
            painter.circle_stroke(
                center,
                r,
                Stroke::new(2.0, Color32::from_rgba_unmultiplied(15, 18, 24, 240)),
            );
            // Fallback crosshairs when real `scope_sniper_ul.vtf` is unavailable
            painter.line_segment(
                [Pos2::new(monitor.left(), center.y), Pos2::new(monitor.right(), center.y)],
                Stroke::new(1.2, Color32::from_rgba_unmultiplied(10, 12, 16, 220)),
            );
            painter.line_segment(
                [Pos2::new(center.x, monitor.top()), Pos2::new(center.x, monitor.bottom())],
                Stroke::new(1.2, Color32::from_rgba_unmultiplied(10, 12, 16, 220)),
            );
        }
        // Subtle Sniper laser dot at scope center
        painter.circle_filled(center, 2.2, Color32::from_rgb(255, 64, 52));
    } else {
        // Crisp competitive TF2 green crosshair with subtle dark 1px outline
        let gap = 3.0;
        let arm = 6.5;
        let outline = Stroke::new(3.0, Color32::from_rgba_unmultiplied(0, 0, 0, 170));
        let fg = Stroke::new(1.5, Color32::from_rgba_unmultiplied(92, 255, 118, 235));
        let segs = [
            [Pos2::new(center.x - gap - arm, center.y), Pos2::new(center.x - gap, center.y)],
            [Pos2::new(center.x + gap, center.y), Pos2::new(center.x + gap + arm, center.y)],
            [Pos2::new(center.x, center.y - gap - arm), Pos2::new(center.x, center.y - gap)],
            [Pos2::new(center.x, center.y + gap), Pos2::new(center.x, center.y + gap + arm)],
        ];
        for seg in segs {
            painter.line_segment(seg, outline);
        }
        for seg in segs {
            painter.line_segment(seg, fg);
        }
        painter.circle_filled(center, 1.5, Color32::from_rgba_unmultiplied(0, 0, 0, 175));
        painter.circle_filled(center, 0.9, Color32::from_rgb(130, 255, 148));
    }

    // 2. Live POV Hitmarker (`player_hurt` events from POV — world damage numbers are drawn in 3D space!)
    if !tl.damage_numbers.is_empty() {
        let min_t = (cur_tick.floor() as i32) - 10;
        let max_t = cur_tick.ceil() as i32;
        let start = tl.damage_numbers.partition_point(|e| e.tick < min_t);
        let mut recent_hit_fade = 0.0f32;
        let mut recent_hit_crit = false;

        for ev in &tl.damage_numbers[start..] {
            if ev.tick > max_t {
                break;
            }
            if ev.attacker_entity != pov.entity_id
                || ev.damage <= 0
                || !matches!(ev.kind(), CombatTextKind::Damage | CombatTextKind::BuildingDamage)
            {
                continue;
            }
            let age = (cur_tick - ev.tick as f64) as f32;
            if (0.0..=9.0).contains(&age) {
                let f = 1.0 - age / 9.0;
                if f > recent_hit_fade {
                    recent_hit_fade = f;
                    recent_hit_crit = ev.is_large();
                }
            }
        }

        if recent_hit_fade > 0.02 {
            let a = (recent_hit_fade * 240.0) as u8;
            let hm_col = if recent_hit_crit {
                Color32::from_rgba_unmultiplied(120, 255, 92, a)
            } else {
                Color32::from_rgba_unmultiplied(255, 232, 110, a)
            };
            let st = Stroke::new(1.8, hm_col);
            let d0 = 5.0;
            let d1 = 11.5;
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                painter.line_segment(
                    [
                        Pos2::new(center.x + sx * d0, center.y + sy * d0),
                        Pos2::new(center.x + sx * d1, center.y + sy * d1),
                    ],
                    st,
                );
            }
        }
    }

    // 3. Bottom-Left TF2 Health Cross + Large Numeric HP (above camera hint pill!)
    let base_hp = class_base_hp(pov.class_id);
    let hp = pov.health.max(0);
    let is_overhealed = hp > base_hp;
    let is_low = hp <= (base_hp * 45) / 100;
    let team_accent = if pov.team == 3 {
        Color32::from_rgb(76, 134, 206)
    } else {
        Color32::from_rgb(198, 66, 56)
    };

    let hp_box = Rect::from_min_size(
        Pos2::new(monitor.left() + 14.0, monitor.bottom() - 88.0),
        Vec2::new(152.0, 50.0),
    );
    painter.rect_filled(
        hp_box,
        CornerRadius::same(6),
        Color32::from_rgba_unmultiplied(22, 20, 18, 205),
    );
    painter.rect_stroke(
        hp_box,
        CornerRadius::same(6),
        Stroke::new(1.5, Color32::from_rgba_unmultiplied(team_accent.r(), team_accent.g(), team_accent.b(), 200)),
        StrokeKind::Inside,
    );

    // Classic TF2 Health Cross Icon
    let cx = hp_box.left() + 26.0;
    let cy = hp_box.center().y;
    let cross_fill = if is_overhealed {
        Color32::from_rgb(155, 240, 255)
    } else if is_low {
        Color32::from_rgb(245, 68, 56)
    } else {
        Color32::from_rgb(235, 228, 214)
    };
    if is_overhealed {
        painter.circle_filled(
            Pos2::new(cx, cy),
            18.5,
            Color32::from_rgba_unmultiplied(110, 225, 255, 58),
        );
    } else if is_low {
        painter.circle_filled(
            Pos2::new(cx, cy),
            17.5,
            Color32::from_rgba_unmultiplied(235, 54, 42, 48),
        );
    }
    // Outer dark border + clearly visible unfilled gray cross (matching TF2 `HealthBG`)
    // so mid/low HP reads cleanly as a draining cross rather than a chopped-off shape.
    painter.rect_filled(
        Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(26.0, 10.0)),
        CornerRadius::same(1),
        Color32::from_rgb(18, 17, 16),
    );
    painter.rect_filled(
        Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(10.0, 26.0)),
        CornerRadius::same(1),
        Color32::from_rgb(18, 17, 16),
    );
    painter.rect_filled(
        Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(22.0, 7.0)),
        CornerRadius::same(1),
        Color32::from_rgb(76, 72, 68),
    );
    painter.rect_filled(
        Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(7.0, 22.0)),
        CornerRadius::same(1),
        Color32::from_rgb(76, 72, 68),
    );
    let hp_ratio = (hp as f32 / base_hp.max(1) as f32).clamp(0.0, 1.0);
    let fill_h = 22.0 * hp_ratio;
    let v_clip = Rect::from_min_max(
        Pos2::new(cx - 12.0, cy + 11.0 - fill_h),
        Pos2::new(cx + 12.0, cy + 11.0),
    );
    let hp_painter = ui.painter_at(v_clip);
    hp_painter.rect_filled(
        Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(22.0, 7.0)),
        CornerRadius::same(1),
        cross_fill,
    );
    hp_painter.rect_filled(
        Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(7.0, 22.0)),
        CornerRadius::same(1),
        cross_fill,
    );

    let hp_col = if is_overhealed {
        Color32::from_rgb(142, 240, 255)
    } else if is_low {
        Color32::from_rgb(255, 86, 72)
    } else {
        Color32::from_rgb(240, 234, 222)
    };
    painter.text(
        Pos2::new(hp_box.left() + 48.0, hp_box.center().y + 2.0),
        egui::Align2::LEFT_CENTER,
        format!("{hp}"),
        tf2_build_font(hud_assets, 28.0),
        hp_col,
    );
    painter.text(
        Pos2::new(hp_box.right() - 8.0, hp_box.top() + 5.0),
        egui::Align2::RIGHT_TOP,
        class_short(pov.class_id).to_uppercase(),
        tf2_secondary_font(hud_assets, 10.5),
        Color32::from_rgb(175, 168, 156),
    );

    // 4. Bottom-Right Live Weapon Clip Ammo &/or Medic Ubercharge Meter!
    //    `m_iClip1` decodes `-1` (via `RecvProxy_IntSubOne`) on all clip-less/melee TF2 weapons.
    let mut right_y = monitor.bottom() - 88.0;
    if pov.clip1 >= 0 {
        let ammo_box = Rect::from_min_size(
            Pos2::new(monitor.right() - 120.0, right_y),
            Vec2::new(106.0, 50.0),
        );
        painter.rect_filled(
            ammo_box,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(22, 20, 18, 205),
        );
        painter.rect_stroke(
            ammo_box,
            CornerRadius::same(6),
            Stroke::new(1.5, Color32::from_rgba_unmultiplied(team_accent.r(), team_accent.g(), team_accent.b(), 190)),
            StrokeKind::Inside,
        );
        painter.text(
            Pos2::new(ammo_box.center().x, ammo_box.center().y - 3.0),
            egui::Align2::CENTER_CENTER,
            format!("{}", pov.clip1),
            tf2_build_font(hud_assets, 29.0),
            if pov.clip1 == 0 {
                Color32::from_rgb(255, 92, 76)
            } else {
                Color32::from_rgb(242, 236, 224)
            },
        );
        painter.text(
            Pos2::new(ammo_box.center().x, ammo_box.bottom() - 6.0),
            egui::Align2::CENTER_BOTTOM,
            "CLIP",
            tf2_secondary_font(hud_assets, 10.0),
            Color32::from_rgb(168, 162, 150),
        );
        right_y -= 56.0;
    }

    if pov.class_id == 5 || pov.uber_pct > 0 {
        let uber_box = Rect::from_min_size(
            Pos2::new(monitor.right() - 178.0, right_y + 8.0),
            Vec2::new(164.0, 38.0),
        );
        painter.rect_filled(
            uber_box,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(22, 20, 18, 210),
        );
        painter.rect_stroke(
            uber_box,
            CornerRadius::same(6),
            Stroke::new(
                1.5,
                if pov.uber_pct >= 98 {
                    Color32::from_rgb(255, 214, 62)
                } else {
                    team_accent
                },
            ),
            StrokeKind::Inside,
        );
        painter.text(
            Pos2::new(uber_box.left() + 8.0, uber_box.top() + 5.0),
            egui::Align2::LEFT_TOP,
            format!("ÜBERCHARGE  {}%", pov.uber_pct),
            tf2_build_font(hud_assets, 11.5),
            if pov.uber_pct >= 98 {
                Color32::from_rgb(255, 222, 86)
            } else {
                Color32::from_rgb(228, 224, 214)
            },
        );
        let bar_bg = Rect::from_min_size(
            Pos2::new(uber_box.left() + 8.0, uber_box.bottom() - 14.0),
            Vec2::new(uber_box.width() - 16.0, 8.0),
        );
        painter.rect_filled(bar_bg, CornerRadius::same(2), Color32::from_rgb(44, 42, 40));
        let bar_w = bar_bg.width() * (pov.uber_pct as f32 / 100.0).clamp(0.0, 1.0);
        if bar_w > 1.0 {
            let bar_fg = Rect::from_min_size(bar_bg.min, Vec2::new(bar_w, bar_bg.height()));
            painter.rect_filled(
                bar_fg,
                CornerRadius::same(2),
                if pov.uber_pct >= 98 {
                    Color32::from_rgb(255, 212, 54)
                } else {
                    team_accent
                },
            );
        }
    }

    // 5. Live Condition Banner (UBERCHARGED / CRIT BOOST / ON FIRE)
    let mut cond_y = hp_box.top() - 24.0;
    if pov.is_invulnerable() {
        paint_badge_pill(
            ui,
            Pos2::new(hp_box.left(), cond_y),
            "ÜBERCHARGED",
            Color32::from_rgba_unmultiplied(team_accent.r(), team_accent.g(), team_accent.b(), 230),
            Color32::WHITE,
        );
        cond_y -= 24.0;
    }
    if pov.is_critboosted() {
        paint_badge_pill(
            ui,
            Pos2::new(hp_box.left(), cond_y),
            "CRIT BOOSTED",
            Color32::from_rgba_unmultiplied(195, 145, 18, 230),
            Color32::WHITE,
        );
        cond_y -= 24.0;
    }
    if pov.is_burning() {
        paint_badge_pill(
            ui,
            Pos2::new(hp_box.left(), cond_y),
            "ON FIRE",
            Color32::from_rgba_unmultiplied(210, 68, 24, 230),
            Color32::WHITE,
        );
    }
}

fn paint_killfeed_overlay(
    ui: &egui::Ui,
    monitor: Rect,
    tl: &DemoTimeline,
    cur_tick: i32,
    hud_assets: &Tf2HudAssets,
) {
    // Show kills from the last ~5.0 seconds up to cur_tick (max 5 rows)
    let window_ticks = (5.0 / tl.tick_interval.max(0.005)) as i32;
    let idx = tl.kills.partition_point(|k| k.tick <= cur_tick);
    let start = idx.saturating_sub(5);
    let recent: Vec<_> = tl.kills[start..idx]
        .iter()
        .filter(|k| cur_tick - k.tick <= window_ticks)
        .collect();
    if recent.is_empty() {
        return;
    }

    let team_col = |team: u8, pov_highlight: bool| -> Color32 {
        match (team, pov_highlight) {
            (2, true) => Color32::from_rgb(198, 48, 42),
            (3, true) => Color32::from_rgb(44, 108, 184),
            (2, false) => Color32::from_rgb(240, 108, 98),
            (3, false) => Color32::from_rgb(112, 182, 248),
            (_, true) => Color32::from_rgb(30, 34, 42),
            _ => TEXT_PRIMARY,
        }
    };

    let painter = ui.painter_at(monitor);
    let font = tf2_secondary_font(hud_assets, 13.0);
    let mut y = monitor.top() + 10.0;
    for k in recent {
        let is_pov_involved = tl.pov_entity_id.map_or(false, |pe| {
            pe as u8 == k.attacker_entity || pe as u8 == k.victim_entity
        });
        let atk = sanitize_display_name(&k.attacker);
        let vic = sanitize_display_name(&k.victim);
        let icon_opt = hud_assets.lookup_kill_icon(&k.weapon, is_pov_involved, 20.0);

        let atk_col = team_col(k.attacker_team, is_pov_involved);
        let vic_col = team_col(k.victim_team, is_pov_involved);
        let weap_col = if is_pov_involved {
            Color32::from_rgb(48, 52, 60)
        } else {
            Color32::from_rgb(218, 224, 234)
        };

        // Paint attacker, TF2 weapon icon (or fallback [weapon]), and victim as 3 separate elements
        // so RTL-script Steam names can NEVER reverse the weapon icon or opponent name!
        let g_atk = painter.layout_no_wrap(atk.into_owned(), font.clone(), atk_col);
        let g_vic = painter.layout_no_wrap(vic.into_owned(), font.clone(), vic_col);
        let fallback_weap = if icon_opt.is_none() {
            Some(painter.layout_no_wrap(format!("[{}]", k.weapon), font.clone(), weap_col))
        } else {
            None
        };

        let mid_w = if let Some((_, _, sz)) = icon_opt {
            sz.x
        } else {
            fallback_weap.as_ref().map(|g| g.size().x).unwrap_or(0.0)
        };
        let mid_h = if let Some((_, _, sz)) = icon_opt {
            sz.y
        } else {
            fallback_weap.as_ref().map(|g| g.size().y).unwrap_or(0.0)
        };

        let gap = 6.0;
        let pad_x = 10.0;
        let pad_y = 3.5;
        let content_w = g_atk.size().x + gap + mid_w + gap + g_vic.size().x;
        let content_h = g_atk.size().y.max(mid_h).max(g_vic.size().y);
        let w = content_w + pad_x * 2.0;
        let h = content_h + pad_y * 2.0;
        let r = Rect::from_min_size(Pos2::new(monitor.right() - w - 10.0, y), Vec2::new(w, h));

        let (bg, border) = if is_pov_involved {
            // Authentic TF2 cream-white killfeed highlight when POV player gets/takes a kill!
            (
                Color32::from_rgba_unmultiplied(238, 228, 206, 236),
                Color32::from_rgba_unmultiplied(180, 165, 138, 210),
            )
        } else {
            (
                Color32::from_rgba_unmultiplied(24, 22, 20, 212),
                Color32::from_rgba_unmultiplied(68, 64, 58, 130),
            )
        };

        painter.rect_filled(r, CornerRadius::same(4), bg);
        painter.rect_stroke(r, CornerRadius::same(4), Stroke::new(1.0, border), StrokeKind::Inside);

        let mut x = r.left() + pad_x;
        let cy = r.center().y;
        let atk_sz = g_atk.size();
        let vic_sz = g_vic.size();
        painter.galley(Pos2::new(x, cy - atk_sz.y * 0.5), g_atk, atk_col);
        x += atk_sz.x + gap;
        if let Some((tex_id, uv, sz)) = icon_opt {
            let icon_rect = Rect::from_min_size(Pos2::new(x, cy - sz.y * 0.5), sz);
            painter.image(tex_id, icon_rect, uv, Color32::WHITE);
        } else if let Some(g_weap) = fallback_weap {
            let wy = cy - g_weap.size().y * 0.5;
            painter.galley(Pos2::new(x, wy), g_weap, weap_col);
        }
        x += mid_w + gap;
        painter.galley(Pos2::new(x, cy - vic_sz.y * 0.5), g_vic, vic_col);

        y += h + 4.0;
    }
}

fn panel_toggle_pill(ui: &mut egui::Ui, flag: &mut bool, label: &str, tip: &str) {
    let fill = if *flag {
        Color32::from_rgb(38, 49, 68)
    } else {
        Color32::from_rgb(22, 27, 37)
    };
    let stroke = if *flag {
        Stroke::new(1.0, Color32::from_rgb(88, 122, 168))
    } else {
        Stroke::new(1.0, Color32::from_rgb(38, 46, 62))
    };
    let text_col = if *flag { TEXT_PRIMARY } else { TEXT_MUTED };
    let btn = egui::Button::new(egui::RichText::new(label).small().color(text_col))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(4));
    if ui.add(btn).on_hover_text(tip).clicked() {
        *flag = !*flag;
    }
}

/// Strip Unicode bidirectional override/isolate controls so troll Steam names
/// cannot reverse killfeed weapon labels or UI text (zero-alloc ASCII fast path).
fn sanitize_display_name(s: &str) -> std::borrow::Cow<'_, str> {
    if s.is_ascii()
        || !s.chars().any(|c| {
            matches!(
                c,
                '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{061C}'
            )
        })
    {
        return std::borrow::Cow::Borrowed(s);
    }
    std::borrow::Cow::Owned(
        s.chars()
            .filter(|&c| {
                !matches!(
                    c,
                    '\u{200E}'
                        | '\u{200F}'
                        | '\u{202A}'..='\u{202E}'
                        | '\u{2066}'..='\u{2069}'
                        | '\u{061C}'
                )
            })
            .collect(),
    )
}

fn paint_badge_pill(ui: &egui::Ui, pos: Pos2, text: &str, bg: Color32, fg: Color32) {
    let painter = ui.painter();
    let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(11.5), fg);
    let r = Rect::from_min_size(pos, galley.size() + Vec2::new(14.0, 6.0));
    painter.rect_filled(r, CornerRadius::same(4), bg);
    painter.galley(pos + Vec2::new(7.0, 3.0), galley, fg);
}

fn section_card(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(title)
                    .font(FontId::proportional(10.5))
                    .strong()
                    .color(TEXT_MUTED),
            );
            ui.add_space(4.0);
            add_contents(ui);
        });
}

fn kv_row(ui: &mut egui::Ui, k: &str, v: &str) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(k).small().color(TEXT_MUTED));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(v)
                        .small()
                        .monospace()
                        .color(TEXT_PRIMARY),
                )
                .truncate(),
            );
        });
    });
}

fn highlight_color(kind: HighlightKind) -> Color32 {
    match kind {
        HighlightKind::Airshot | HighlightKind::AirHeadshot => Color32::from_rgb(255, 214, 48),
        HighlightKind::UberDrop => Color32::from_rgb(255, 120, 48),
        HighlightKind::MultiKill => Color32::from_rgb(64, 224, 255),
        HighlightKind::FlickHeadshot => Color32::from_rgb(218, 130, 255),
        HighlightKind::MarketGarden => Color32::from_rgb(120, 240, 120),
        HighlightKind::LongRangeDirect => Color32::from_rgb(150, 200, 255),
    }
}

fn class_short(id: u8) -> &'static str {
    match id {
        1 => "Scout",
        2 => "Sniper",
        3 => "Soldier",
        4 => "Demo",
        5 => "Medic",
        6 => "Heavy",
        7 => "Pyro",
        8 => "Spy",
        9 => "Engi",
        _ => "?",
    }
}

pub fn fmt_time(secs: f64) -> String {
    let total = secs.max(0.0);
    let mins = (total / 60.0).floor() as u32;
    let rem = total - (mins as f64) * 60.0;
    format!("{mins:02}:{rem:04.1}")
}

pub fn fmt_mmss(secs: f64) -> String {
    let total = secs.max(0.0).round() as u64;
    let mins = total / 60;
    let rem = total % 60;
    format!("{mins:02}:{rem:02}")
}

/// Compact 34x12px stereo peak VU meter for the top studio bar.
fn draw_mini_vu_meter(ui: &mut egui::Ui, peak_l: f32, peak_r: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(36.0, 12.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(2), BG_TRACK);
    let draw_ch = |y0: f32, y1: f32, lvl: f32| {
        let norm = (lvl.clamp(0.0, 1.0)).powf(0.6); // perceptual dB-like curve
        let w = (rect.width() - 2.0) * norm;
        if w > 0.5 {
            let col = if lvl > 0.90 {
                ACCENT_RED
            } else if lvl > 0.70 {
                ACCENT_AMBER
            } else {
                ACCENT_EMERALD
            };
            p.rect_filled(
                Rect::from_min_max(Pos2::new(rect.min.x + 1.0, y0), Pos2::new(rect.min.x + 1.0 + w, y1)),
                CornerRadius::same(1),
                col,
            );
        }
    };
    draw_ch(rect.min.y + 1.5, rect.min.y + 5.0, peak_l);
    draw_ch(rect.min.y + 7.0, rect.min.y + 10.5, peak_r);
}

/// Full-width L/R studio VU bar for the Inspector Audio Mixer card.
fn draw_stereo_vu_bars(ui: &mut egui::Ui, peak_l: f32, peak_r: f32) {
    let w = ui.available_width().max(80.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 12.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(2), BG_TRACK);
    p.rect_stroke(rect, CornerRadius::same(2), Stroke::new(1.0, BORDER_SUBTLE), StrokeKind::Inside);
    let inner_w = (rect.width() - 4.0).max(1.0);
    for (idx, lvl) in [peak_l, peak_r].into_iter().enumerate() {
        let y0 = rect.min.y + 2.0 + idx as f32 * 4.5;
        let y1 = y0 + 3.5;
        let norm = lvl.clamp(0.0, 1.0).powf(0.55);
        let fill_w = inner_w * norm;
        if fill_w > 0.5 {
            let col = if lvl > 0.90 {
                ACCENT_RED
            } else if lvl > 0.72 {
                ACCENT_AMBER
            } else {
                ACCENT_EMERALD
            };
            p.rect_filled(
                Rect::from_min_max(Pos2::new(rect.min.x + 2.0, y0), Pos2::new(rect.min.x + 2.0 + fill_w, y1)),
                CornerRadius::same(1),
                col,
            );
        }
    }
}

#[cfg(test)]
mod sequence_timeline_tests {
    use super::*;
    use std::path::PathBuf;

    fn mk_clip(id: u64, map: &str, start_tick: i32, end_tick: i32, speed: f32) -> SequenceClip {
        SequenceClip {
            id,
            demo_path: PathBuf::from(format!("/tmp/demo_{id}.dem")),
            demo_name: format!("demo_{id}.dem"),
            map_name: map.to_owned(),
            label: format!("Clip {id}"),
            start_tick,
            end_tick,
            speed,
            color_tag: 0,
        }
    }

    #[test]
    fn empty_sequence_math_is_safe() {
        assert!(sequence_clip_ranges(&[], 0.015).is_empty());
        assert_eq!(sequence_total_secs(&[], 0.015), 0.0);
        assert_eq!(sequence_pos_from_time(&[], 1.0, 0.015), None);
        assert_eq!(sequence_time_from_pos(&[], 0, 100.0, 0.015), 0.0);
    }

    #[test]
    fn variable_speed_sequence_ranges_and_roundtrip() {
        let dt = 0.015f32; // exact TF2 66.67 Hz
        let clips = vec![
            mk_clip(1, "cp_process_f12", 1000, 1200, 1.0), // 200 * 0.015 / 1.0 = 3.0s -> [0.0, 3.0]
            mk_clip(2, "cp_snakewater_final1", 500, 600, 0.5), // 100 * 0.015 / 0.5 = 3.0s -> [3.0, 6.0]
            mk_clip(3, "cp_process_f12", 3000, 3400, 2.0), // 400 * 0.015 / 2.0 = 3.0s -> [6.0, 9.0]
        ];
        let ranges = sequence_clip_ranges(&clips, dt);
        assert_eq!(ranges.len(), 3);
        assert!((ranges[0].0 - 0.0).abs() < 1e-6 && (ranges[0].1 - 3.0).abs() < 1e-6);
        assert!((ranges[1].0 - 3.0).abs() < 1e-6 && (ranges[1].1 - 6.0).abs() < 1e-6);
        assert!((ranges[2].0 - 6.0).abs() < 1e-6 && (ranges[2].1 - 9.0).abs() < 1e-6);
        assert!((sequence_total_secs(&clips, dt) - 9.0).abs() < 1e-6);

        // Midpoint checks across all 3 clips (1.0x, 0.5x slow-mo, 2.0x fast-forward)
        let (c0, t0) = sequence_pos_from_time(&clips, 1.5, dt).unwrap();
        assert_eq!(c0, 0);
        assert!((t0 - 1100.0).abs() < 1e-4);

        let (c1, t1) = sequence_pos_from_time(&clips, 4.5, dt).unwrap();
        assert_eq!(c1, 1);
        assert!((t1 - 550.0).abs() < 1e-4);

        let (c2, t2) = sequence_pos_from_time(&clips, 7.5, dt).unwrap();
        assert_eq!(c2, 2);
        assert!((t2 - 3200.0).abs() < 1e-4);

        // Exact round-trip sequence_time_from_pos <-> sequence_pos_from_time
        for &(ci, tick) in &[(0usize, 1042.5), (1, 577.25), (2, 3333.0)] {
            let seq_t = sequence_time_from_pos(&clips, ci, tick, dt);
            let (rt_ci, rt_tick) = sequence_pos_from_time(&clips, seq_t, dt).unwrap();
            assert_eq!(rt_ci, ci);
            assert!((rt_tick - tick).abs() < 1e-4);
        }

        // Clamping at negative and beyond-end times
        assert_eq!(sequence_pos_from_time(&clips, -5.0, dt), Some((0, 1000.0)));
        assert_eq!(sequence_pos_from_time(&clips, 999.0, dt), Some((2, 3400.0)));
    }
}
