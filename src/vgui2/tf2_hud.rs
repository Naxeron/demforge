//! Complete TF2 VGUI2 HUD runtime (`Tf2VguiHud`) driven directly by authentic Valve `.res`,
//! `ClientScheme.res`, `HudLayout.res`, `hudanimations*.txt`, `mod_textures.txt`, and
//! `tf_english.txt` — supporting BOTH stock Vanilla TF2 HUD and arbitrary custom TF2 HUDs
//! (including multi-layer `tf/custom/` overlays like `technohud` + `!00_tf2fps_lean_technohud`).

use crate::bsp::BspTree;
use crate::datatable::{
    WEAPON_HUD_MEDIGUN, WEAPON_HUD_MELEE, WEAPON_HUD_PIPEBOMB, WEAPON_HUD_VACCINATOR,
    WEAPON_HUD_XHAIR_CIRCLE, WEAPON_HUD_XHAIR_PLUS,
};
use crate::entity::{MatchHudState, ObjectiveResourceState, RoundTimerState, TrainWatcherState};
use crate::math::{project_world_to_screen, source_angles_forward, Mat4};
use crate::timeline::{CombatTextKind, DemoTimeline, HudFeedEvent, HudFeedKind, PlayerSnapshot, SampledFrame};
use crate::vgui2::anim::{PanelAnimOverride, VguiAnimController};
use crate::vgui2::font::VguiFontManager;
use crate::vgui2::fs::{decode_source_text, HudProfile, VguiFs};
use crate::vgui2::kv::{load_kv_file, KvNode};
use crate::vgui2::layout::{compute_pos, ControlKind, VPanelNode};
use crate::vgui2::localize::LocalizeTable;
use crate::vgui2::scheme::{VguiColor, VguiScheme};
use crate::vgui2::surface::{VguiBlendMode, VguiFrameBatch, VguiSurface, VguiTextureUpload};
use crate::vpk::ZipPak;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Class portrait material names matching `tf2_src/game/client/tf/tf_hud_playerstatus.cpp:52-77`.
const CLASS_IMAGE_BLUE: [&str; 10] = [
    "../hud/class_scoutblue",
    "../hud/class_scoutblue",
    "../hud/class_sniperblue",
    "../hud/class_soldierblue",
    "../hud/class_demoblue",
    "../hud/class_medicblue",
    "../hud/class_heavyblue",
    "../hud/class_pyroblue",
    "../hud/class_spyblue",
    "../hud/class_engiblue",
];

const CLASS_IMAGE_RED: [&str; 10] = [
    "../hud/class_scoutred",
    "../hud/class_scoutred",
    "../hud/class_sniperred",
    "../hud/class_soldierred",
    "../hud/class_demored",
    "../hud/class_medicred",
    "../hud/class_heavyred",
    "../hud/class_pyrored",
    "../hud/class_spyred",
    "../hud/class_engired",
];

#[derive(Debug, Clone)]
struct ModTexEntry {
    file: String,
    dfile: String,
    dnegfile: String,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

#[derive(Debug, Clone)]
struct ControlPointIconsConfig {
    separator_width: i32,
    separator_height: i32,
    height_offset: i32,
}

#[derive(Debug, Clone)]
struct DamageIndicatorConfig {
    min_width: f32,
    max_width: f32,
    min_height: f32,
    max_height: f32,
    start_radius: f32,
    end_radius: f32,
    max_damage: f32,
    min_time: f32,
    max_time: f32,
    travel_time: f32,
    fade_out_pct: f32,
}

#[derive(Debug, Clone)]
struct DeathNoticeConfig {
    visible: bool,
    xpos: String,
    ypos: String,
    wide: String,
    tall: String,
    max_notices: usize,
    line_height: i32,
    line_spacing: i32,
    corner_radius: i32,
    right_justify: bool,
    text_font: String,
    team_blue: VguiColor,
    team_red: VguiColor,
    icon_color: VguiColor,
    local_player_color: VguiColor,
    base_bg: VguiColor,
    local_bg: VguiColor,
}

#[derive(Debug, Clone)]
struct DamageAccountConfig {
    delta_item_font: String,
    delta_item_font_big: String,
    positive_color: VguiColor,
    negative_color: VguiColor,
    delta_lifetime: f32,
}

#[derive(Debug, Clone)]
struct TeamStatusConfig {
    visible: bool,
    team1_base_x: String,
    team1_max_expand: i32,
    team1_grow_east: bool,
    team2_base_x: String,
    team2_max_expand: i32,
    team2_grow_east: bool,
    gap_6v6: i32,
    gap_12v12: i32,
    max_size: i32,
    portrait_tall: i32,
    portrait_wide: i32,
    slot_ypos: i32,
    healthbar_ypos: i32,
    healthbar_tall: i32,
    death_panel_tall: i32,
    team1_bg: VguiColor,
    team2_bg: VguiColor,
    team1_bg_dead: VguiColor,
    team2_bg_dead: VguiColor,
    team1_bg_local: VguiColor,
    team2_bg_local: VguiColor,
    hp_high: VguiColor,
    hp_med: VguiColor,
    hp_low: VguiColor,
    hp_med_pct: f32,
    hp_low_pct: f32,
    respawn_font: String,
}

/// Per-class 3D portrait camera & pose parameters parsed from `HudPlayerClass.res`
/// (`classmodelpanel.customclassdata`, matching `CTFPlayerModelPanel::ApplySettings`).
#[derive(Debug, Clone, Copy)]
pub struct PortraitClassCamera {
    pub fov: f32,
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub panel_aspect: f32,
}

/// Live frame parameters passed into `Tf2VguiHud::paint_frame`.
pub struct HudRenderInput<'a> {
    pub timeline: &'a DemoTimeline,
    pub sampled: &'a SampledFrame,
    pub cur_tick: f64,
    pub view_proj: Mat4,
    pub cam_pos: [f32; 3],
    pub cam_pitch: f32,
    pub cam_yaw: f32,
    pub is_pov_camera: bool,
    pub show_hud: bool,
    pub show_killfeed: bool,
    pub show_damage_numbers: bool,
    pub batch_damage_numbers: bool,
    pub damage_batch_window: f32,
    pub damage_text_rgb_override: Option<[u8; 3]>,
    pub show_crosshair: bool,
    /// `0` = Auto (`match_group_type > 0`), `1` = Force On, `-1` = Force Off (`tf_use_match_hud 0`).
    pub match_hud_mode: i8,
    /// Render live 3D class model (`cl_hud_playerclass_use_playermodel 1`) when `classmodelpanel` is active.
    pub use_3d_class_portrait: bool,
    pub bsp_tree: Option<&'a BspTree>,
}

/// Complete from-scratch TF2 VGUI2 HUD instance.
pub struct Tf2VguiHud {
    pub fs: VguiFs,
    pub scheme: VguiScheme,
    pub localize: LocalizeTable,
    pub anim: VguiAnimController,
    pub surface: VguiSurface,
    pub minmode: bool,
    pub has_3d_class_portrait: bool,
    portrait_class_cams: [Option<PortraitClassCamera>; 10],

    // Core TF2 VGUI2 HUD element panel trees loaded from `.res` files
    player_status_root: VPanelNode,
    health_bonus_pos_adj: i32,
    health_death_warning: f32,
    health_death_warning_color: VguiColor,
    health_bonus_orig_bounds: Option<[i32; 4]>,
    health_base_colors: HashMap<String, (VguiColor, VguiColor)>,

    ammo_root: VPanelNode,
    ammo_base_colors: HashMap<String, (VguiColor, VguiColor)>,

    medic_charge_root: VPanelNode,
    medic_base_colors: HashMap<String, (VguiColor, VguiColor)>,

    account_root: VPanelNode,
    demoman_pipes_root: VPanelNode,
    demoman_charge_root: VPanelNode,
    item_effect_meter_root: VPanelNode,
    killstreak_meter_root: VPanelNode,

    damage_account_root: VPanelNode,
    damage_account_cfg: DamageAccountConfig,

    match_status_root: VPanelNode,
    time_panel_classic: VPanelNode,
    time_panel_match: VPanelNode,
    team_status_cfg: TeamStatusConfig,

    koth_classic: VPanelNode,
    koth_match: VPanelNode,
    koth_blue_active_xpos: i32,
    koth_red_active_xpos: i32,

    escort_root: VPanelNode,
    escort_plr_blue: VPanelNode,
    escort_plr_red: VPanelNode,
    /// Cached un-overridden `[rel_x, rel_y, wide, tall]` for `EscortItemPanel` per slot (cleared on resize).
    escort_orig_item_bounds: [Option<[i32; 4]>; 3],

    cp_icons_cfg: ControlPointIconsConfig,
    cp_icon_template: VPanelNode,
    cp_progress_bar_root: VPanelNode,

    target_id_root: VPanelNode,
    spec_target_id_root: VPanelNode,
    secondary_target_id_root: VPanelNode,
    target_id_health_root: VPanelNode,
    target_id_health_bonus_pos_adj: i32,
    target_id_health_bonus_orig_bounds: Option<[i32; 4]>,
    spectator_root: VPanelNode,

    killstreak_notice_root: VPanelNode,
    damage_ind_cfg: DamageIndicatorConfig,

    scope_charge_panel: VPanelNode,
    disguise_status_root: VPanelNode,
    disguise_health_root: VPanelNode,
    eng_buildings_root: VPanelNode,
    eng_building_panels: [VPanelNode; 4],
    ctf_flag_panel_root: VPanelNode,

    /// Extra custom visible elements found in `scripts/hudlayout.res` (e.g. font crosshairs!).
    custom_layout_panels: Vec<VPanelNode>,

    /// Death notice (killfeed) settings from `HudDeathNotice` in `hudlayout.res`.
    death_notice_cfg: DeathNoticeConfig,
    /// `scripts/mod_textures.txt` atlas entries (killicons + HUD sprites).
    mod_textures: HashMap<String, ModTexEntry>,

    /// Whether `HudScope` is visible & on-screen (respects custom No-Scope HUDs!).
    hud_scope_enabled: bool,

    /// Per-event LOS cache for world-space damage numbers.
    damage_los_tl_ptr: usize,
    damage_los_cache: Vec<u8>,
    pub has_active_damage_numbers: bool,

    last_solved_size: (i32, i32),

    // Reusable per-panel variable & animation-override scratch maps (zero per-frame heap allocs!)
    empty_vars: HashMap<String, String>,
    empty_anim: HashMap<String, PanelAnimOverride>,
    scratch_anim: HashMap<String, PanelAnimOverride>,
    vars_health: HashMap<String, String>,
    vars_ammo: HashMap<String, String>,
    vars_medic: HashMap<String, String>,
    vars_escort: HashMap<String, String>,
    vars_cp: HashMap<String, String>,
    vars_timer: HashMap<String, String>,
}

#[inline]
fn set_i32_var(map: &mut HashMap<String, String>, key: &str, val: i32) {
    use std::fmt::Write;
    if let Some(s) = map.get_mut(key) {
        s.clear();
        let _ = write!(s, "{val}");
    } else {
        let mut s = String::with_capacity(12);
        let _ = write!(s, "{val}");
        map.insert(key.to_owned(), s);
    }
}

#[inline]
fn fmt_u32_stack(buf: &mut [u8; 16], mut v: u32) -> &str {
    let mut pos = buf.len();
    if v == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        while v > 0 {
            pos -= 1;
            buf[pos] = b'0' + (v % 10) as u8;
            v /= 10;
        }
    }
    // SAFETY: all written bytes are ASCII digits `'0'..='9'`.
    unsafe { std::str::from_utf8_unchecked(&buf[pos..]) }
}

#[inline]
fn fmt_signed_i32_stack(buf: &mut [u8; 16], prefix: u8, v: i32) -> &str {
    let mut u = v.unsigned_abs();
    let mut pos = buf.len();
    if u == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        while u > 0 {
            pos -= 1;
            buf[pos] = b'0' + (u % 10) as u8;
            u /= 10;
        }
    }
    pos -= 1;
    buf[pos] = prefix;
    // SAFETY: all written bytes are ASCII `'+'`/`'-'` and `'0'..='9'`.
    unsafe { std::str::from_utf8_unchecked(&buf[pos..]) }
}

#[inline]
fn assign_str_if_changed(dst: &mut String, src: &str) {
    if dst != src {
        dst.clear();
        dst.push_str(src);
    }
}

#[inline]
fn format_timer_mmss_into(dst: &mut String, secs: f32) {
    use std::fmt::Write;
    let total = secs.floor().max(0.0) as u32;
    let m = total / 60;
    let s = total % 60;
    dst.clear();
    let _ = write!(dst, "{m}:{s:02}");
}

impl Tf2VguiHud {
    /// Load and initialize a full VGUI2 TF2 HUD (`Vanilla`, `AutoCustom`, or named custom HUD).
    pub fn load(tf_dir: &Path, profile: HudProfile, minmode: bool) -> Self {
        let t0 = std::time::Instant::now();
        let fs = VguiFs::open(tf_dir, profile);
        crate::prof::mark("vgui2.fs_open", t0);
        let t1 = std::time::Instant::now();
        let (scheme, localize, anim, mod_textures) = std::thread::scope(|s| {
            let fs_ref = &fs;
            let h_loc = s.spawn(move || {
                let _g = crate::sched::restrict_worker_live();
                let tl = std::time::Instant::now();
                let loc = LocalizeTable::load(fs_ref);
                crate::prof::mark("vgui2.localize", tl);
                loc
            });
            let h_anim = s.spawn(move || {
                let _g = crate::sched::restrict_worker_live();
                VguiAnimController::load(fs_ref)
            });
            let h_mod = s.spawn(move || {
                let _g = crate::sched::restrict_worker_live();
                load_mod_textures(fs_ref)
            });
            let scheme = VguiScheme::load(fs_ref);
            (
                scheme,
                h_loc.join().unwrap(),
                h_anim.join().unwrap(),
                h_mod.join().unwrap(),
            )
        });
        crate::prof::mark("vgui2.scheme_loc_anim_modtex", t1);
        let t3 = std::time::Instant::now();
        let fonts = VguiFontManager::load(&fs, &scheme);
        let mut surface = VguiSurface::new(fonts);
        crate::prof::mark("vgui2.fonts", t3);
        // Preload killfeed icon atlases & common combat HUD textures on this background thread
        // so jumping directly to a highlight tick on Frame 1 pays 0 ms VPK/VTF decode latency!
        let t_pre = std::time::Instant::now();
        surface.preload_vgui_textures(
            &fs,
            &[
                ("hud/d_images_v3", false),
                ("hud/dneg_images_v3", false),
                ("hud/d_images_v2", false),
                ("hud/dneg_images_v2", false),
                ("hud/d_images", false),
                ("hud/dneg_images", false),
                ("vgui/damageindicator", false),
                ("sprites/crosshairs", false),
            ],
        );
        crate::prof::mark("vgui2.preload_atlases", t_pre);

        let mut hudlayout = load_kv_file(&fs, "scripts/hudlayout.res")
            .unwrap_or_else(|| KvNode::new_section("Resource/HudLayout.res"));
        if minmode {
            hudlayout.process_suffix_keys("_minmode");
        }

        // Helper to load a `.res` file with `_minmode` + optional `if_*` conditions applied!
        let load_res = |path: &str, conds: &[&str]| -> Option<KvNode> {
            let mut kv = load_kv_file(&fs, path)?;
            if !conds.is_empty() {
                kv.apply_condition_blocks(conds);
            }
            if minmode {
                kv.process_suffix_keys("_minmode");
            }
            Some(kv)
        };

        let make_container = |name: &str, def_w: &str, def_h: &str| -> VPanelNode {
            if let Some(hl_sec) = hudlayout.find(name) {
                VPanelNode::from_kv(hl_sec, &scheme, true)
            } else {
                let mut n = VPanelNode::from_kv(&KvNode::new_section(name), &scheme, true);
                n.wide_str = def_w.to_owned();
                n.tall_str = def_h.to_owned();
                n
            }
        };

        // 1. HudPlayerStatus -> children: HudPlayerClass + HudPlayerHealth
        let mut player_status_root = make_container("HudPlayerStatus", "f0", "480");
        let mut class_panel = VPanelNode::from_kv(&KvNode::new_section("HudPlayerClass"), &scheme, true);
        class_panel.wide_str = "f0".into();
        class_panel.tall_str = "f0".into();
        let mut has_3d_class_portrait = false;
        let mut portrait_class_cams: [Option<PortraitClassCamera>; 10] = [None; 10];
        if let Some(res) = load_res("resource/ui/hudplayerclass.res", &[]) {
            class_panel.load_res_children(&res, &scheme);
            if let Some(mp_kv) = res.find("classmodelpanel") {
                let mp_w = mp_kv.get_f32("wide", 100.0);
                let mp_h = mp_kv.get_f32("tall", 200.0);
                let mp_vis = mp_kv.get_bool("visible", true);
                let mp_en = mp_kv.get_bool("enabled", true);
                let panel_aspect = if mp_w > 1.0 && mp_h > 1.0 {
                    mp_w / mp_h
                } else {
                    0.5
                };
                has_3d_class_portrait = mp_vis && mp_en && mp_w > 4.0 && mp_h > 4.0;
                let def_fov = mp_kv.get_f32("fov", 20.0).max(5.0);
                let def_model = mp_kv.find("model");
                let def_origin = [
                    def_model.map(|m| m.get_f32("origin_x", 150.0)).unwrap_or(150.0),
                    def_model.map(|m| m.get_f32("origin_y", 0.0)).unwrap_or(0.0),
                    def_model.map(|m| m.get_f32("origin_z", -85.0)).unwrap_or(-85.0),
                ];
                let def_angles = [
                    def_model.map(|m| m.get_f32("angles_x", 0.0)).unwrap_or(0.0),
                    def_model.map(|m| m.get_f32("angles_y", 172.0)).unwrap_or(172.0),
                    def_model.map(|m| m.get_f32("angles_z", 0.0)).unwrap_or(0.0),
                ];
                let fallback_cam = PortraitClassCamera {
                    fov: def_fov,
                    origin: def_origin,
                    angles: def_angles,
                    panel_aspect,
                };
                for c in 1..10 {
                    portrait_class_cams[c] = Some(fallback_cam);
                }
                if let Some(ccd) = mp_kv.find("customclassdata") {
                    for sec in ccd.children() {
                        if !sec.is_section() {
                            continue;
                        }
                        let cid = match sec.key.trim().to_ascii_lowercase().as_str() {
                            "scout" => 1,
                            "sniper" => 2,
                            "soldier" => 3,
                            "demoman" => 4,
                            "medic" => 5,
                            "heavy" => 6,
                            "pyro" => 7,
                            "spy" => 8,
                            "engineer" => 9,
                            _ => continue,
                        };
                        portrait_class_cams[cid] = Some(PortraitClassCamera {
                            fov: sec.get_f32("fov", def_fov).max(5.0),
                            origin: [
                                sec.get_f32("origin_x", def_origin[0]),
                                sec.get_f32("origin_y", def_origin[1]),
                                sec.get_f32("origin_z", def_origin[2]),
                            ],
                            angles: [
                                sec.get_f32("angles_x", def_angles[0]),
                                sec.get_f32("angles_y", def_angles[1]),
                                sec.get_f32("angles_z", def_angles[2]),
                            ],
                            panel_aspect,
                        });
                    }
                }
            }
        }
        // Start hidden until `paint_player_status` switches between 3D playermodel & 2D class portrait
        if let Some(mp) = class_panel.find_child_mut("classmodelpanel") {
            mp.visible = false;
        }
        if let Some(mp_bg) = class_panel.find_child_mut("classmodelpanelBG") {
            mp_bg.visible = false;
        }
        if let Some(spy) = class_panel.find_child_mut("PlayerStatusSpyImage") {
            spy.visible = false;
        }
        if let Some(spy_o) = class_panel.find_child_mut("PlayerStatusSpyOutlineImage") {
            spy_o.visible = false;
        }
        if let Some(cw) = class_panel.find_child_mut("CarryingWeapon") {
            cw.visible = false;
        }
        player_status_root.children.push(class_panel);

        let mut health_panel =
            VPanelNode::from_kv(&KvNode::new_section("HudPlayerHealth"), &scheme, true);
        health_panel.wide_str = "250".into();
        health_panel.tall_str = "120".into();
        let mut health_bonus_pos_adj = 35;
        let mut health_death_warning = 0.49f32;
        let mut health_death_warning_color =
            scheme.get_color("HUDDeathWarning", VguiColor::rgba(255, 0, 0, 255));
        if let Some(res) = load_res("resource/ui/hudplayerhealth.res", &[]) {
            if let Some(hsec) = res.find("HudPlayerHealth") {
                health_bonus_pos_adj = hsec.get_i32("HealthBonusPosAdj", 35);
                health_death_warning = hsec.get_f32("HealthDeathWarning", 0.49);
                if let Some(c) = hsec.get_str("HealthDeathWarningColor") {
                    health_death_warning_color = scheme.get_color(c, health_death_warning_color);
                }
            }
            health_panel.load_res_children(&res, &scheme);
        }
        // Ensure `PlayerStatusHealthImage` uses `CTFHealthPanel` even though `.res` declares `ImagePanel`!
        if let Some(hi) = health_panel.find_child_mut("PlayerStatusHealthImage") {
            hi.control_kind = ControlKind::TfHealthPanel;
        }
        // Hide buff/debuff status icons & MaxHealth label by default (toggled dynamically by POV conditions)
        for c in &mut health_panel.children {
            let l = c.field_name.to_ascii_lowercase();
            if l.contains("bleed")
                || l.contains("marked")
                || l.contains("milk")
                || l.contains("wheelofdoom")
                || l.contains("buff")
                || l.contains("resist")
                || l.contains("rune")
                || l.contains("parachute")
                || l.contains("buildingstatushealth")
                || l.contains("playerlevel")
                || l.contains("gas")
                || l.contains("slowed")
                || l.contains("spymarked")
                || l.contains("maxhealth")
            {
                c.visible = false;
            }
        }
        let health_base_colors = collect_base_colors(&health_panel);
        player_status_root.children.push(health_panel);

        // 2. HudWeaponAmmo
        let mut ammo_root = make_container("HudWeaponAmmo", "94", "45");
        if let Some(res) = load_res("resource/ui/hudammoweapons.res", &[]) {
            ammo_root.load_res_children(&res, &scheme);
        }
        let ammo_base_colors = collect_base_colors(&ammo_root);

        // 3. HudMedicCharge
        let mut medic_charge_root = make_container("HudMedicCharge", "200", "100");
        if let Some(res) = load_res("resource/ui/hudmediccharge.res", &[]) {
            medic_charge_root.load_res_children(&res, &scheme);
        }
        let medic_base_colors = collect_base_colors(&medic_charge_root);

        // 4. HudAccount (Engineer Metal)
        let mut account_root = make_container("CHudAccountPanel", "116", "180");
        if let Some(res) = load_res("resource/ui/hudaccountpanel.res", &[]) {
            account_root.load_res_children(&res, &scheme);
        }

        // 5. HudDemomanPipes & HudDemomanCharge
        let mut demoman_pipes_root = make_container("HudDemomanPipes", "100", "100");
        if let Some(res) = load_res("resource/ui/huddemomanpipes.res", &[]) {
            demoman_pipes_root.load_res_children(&res, &scheme);
        }
        let mut demoman_charge_root = make_container("HudDemomanCharge", "60", "8");
        if let Some(res) = load_res("resource/ui/huddemomancharge.res", &[]) {
            demoman_charge_root.load_res_children(&res, &scheme);
        }

        // 6. HudItemEffectMeter & HudItemEffectMeter_Killstreak
        let mut item_effect_meter_root = make_container("HudItemEffectMeter", "100", "50");
        if let Some(res) = load_res("resource/ui/huditemeffectmeter.res", &[]) {
            item_effect_meter_root.load_res_children(&res, &scheme);
        }
        let mut killstreak_meter_root =
            VPanelNode::from_kv(&KvNode::new_section("HudItemEffectMeter"), &scheme, true);
        killstreak_meter_root.wide_str = "100".into();
        killstreak_meter_root.tall_str = "50".into();
        if let Some(res) = load_res("resource/ui/huditemeffectmeter_killstreak.res", &[]) {
            killstreak_meter_root.load_res_children(&res, &scheme);
        }

        // 7. HudDamageAccount (static last-damage panel + 3D world damage numbers config!)
        let mut damage_account_root = make_container("CDamageAccountPanel", "f0", "f0");
        let mut damage_account_cfg = DamageAccountConfig {
            delta_item_font: "HudFontSmall".to_owned(),
            delta_item_font_big: "HudFontMedium".to_owned(),
            positive_color: VguiColor::rgba(0, 255, 0, 255),
            negative_color: VguiColor::rgba(255, 0, 0, 255),
            delta_lifetime: 1.5,
        };
        if let Some(res) = load_res("resource/ui/huddamageaccount.res", &[]) {
            if let Some(sec) = res.find("CDamageAccountPanel") {
                if let Some(f) = sec.get_str("delta_item_font") {
                    damage_account_cfg.delta_item_font = f.to_owned();
                }
                if let Some(f) = sec.get_str("delta_item_font_big") {
                    damage_account_cfg.delta_item_font_big = f.to_owned();
                }
                if let Some(c) = sec.get_str("PositiveColor") {
                    damage_account_cfg.positive_color =
                        scheme.get_color(c, damage_account_cfg.positive_color);
                }
                if let Some(c) = sec.get_str("NegativeColor") {
                    damage_account_cfg.negative_color =
                        scheme.get_color(c, damage_account_cfg.negative_color);
                }
                damage_account_cfg.delta_lifetime = sec.get_f32("delta_lifetime", 1.5).clamp(0.2, 5.0);
            }
            damage_account_root.load_res_children(&res, &scheme);
            // Ensure container covers full viewport so custom DamageAccountValue (e.g. technohud `c57 r155`) isn't clipped!
            damage_account_root.xpos_str = "0".into();
            damage_account_root.ypos_str = "0".into();
            damage_account_root.wide_str = "f0".into();
            damage_account_root.tall_str = "f0".into();
        }

        // 8. HudMatchStatus + Classic & Match ObjectiveStatusTimePanel + TeamStatus
        let mut match_status_root = make_container("HudMatchStatus", "f0", "f0");
        let mut team_status_cfg = TeamStatusConfig {
            visible: true,
            team1_base_x: "c-45".to_owned(),
            team1_max_expand: 133,
            team1_grow_east: false,
            team2_base_x: "c47".to_owned(),
            team2_max_expand: 133,
            team2_grow_east: true,
            gap_6v6: 4,
            gap_12v12: 1,
            max_size: 19,
            portrait_tall: 19,
            portrait_wide: 19,
            slot_ypos: 0,
            healthbar_ypos: 19,
            healthbar_tall: 2,
            death_panel_tall: 24,
            team1_bg: VguiColor::rgba(62, 81, 101, 255),
            team2_bg: VguiColor::rgba(119, 62, 61, 255),
            team1_bg_dead: VguiColor::rgba(44, 49, 51, 255),
            team2_bg_dead: VguiColor::rgba(79, 54, 52, 255),
            team1_bg_local: VguiColor::rgba(85, 112, 139, 255),
            team2_bg_local: VguiColor::rgba(155, 77, 75, 255),
            hp_high: VguiColor::rgba(84, 191, 58, 255),
            hp_med: VguiColor::rgba(191, 183, 58, 255),
            hp_low: VguiColor::rgba(191, 58, 58, 255),
            hp_med_pct: 0.6,
            hp_low_pct: 0.3,
            respawn_font: "PlayerPanelPlayerName".to_owned(),
        };
        let ms_classic_res = load_res("resource/ui/hudmatchstatus.res", &[]);
        if let Some(res) = load_res("resource/ui/hudmatchstatus.res", &["if_match"]) {
            if let Some(ts) = res.find("TeamStatus") {
                team_status_cfg.visible = ts.get_bool("visible", true);
                if let Some(s) = ts.get_str("team1_base_x") {
                    team_status_cfg.team1_base_x = s.to_owned();
                }
                team_status_cfg.team1_max_expand = ts.get_i32("team1_max_expand", 133);
                team_status_cfg.team1_grow_east = ts
                    .get_str("team1_grow_dir")
                    .map(|s| s.eq_ignore_ascii_case("east"))
                    .unwrap_or(false);
                if let Some(s) = ts.get_str("team2_base_x") {
                    team_status_cfg.team2_base_x = s.to_owned();
                }
                team_status_cfg.team2_max_expand = ts.get_i32("team2_max_expand", 133);
                team_status_cfg.team2_grow_east = ts
                    .get_str("team2_grow_dir")
                    .map(|s| s.eq_ignore_ascii_case("east"))
                    .unwrap_or(true);
                team_status_cfg.gap_6v6 = ts.get_i32("6v6_gap", 4);
                team_status_cfg.gap_12v12 = ts.get_i32("12v12_gap", 1);
                team_status_cfg.max_size = ts.get_i32("max_size", 19).max(8);
                team_status_cfg.slot_ypos = ts.get_i32("ypos", 0);
                if let Some(pp) = ts.find("playerpanels_kv") {
                    if let Some(bg) = pp.find("classimagebg") {
                        team_status_cfg.portrait_tall = bg.get_i32("tall", 19).clamp(8, 30);
                    }
                    if let Some(ci) = pp.find("classimage") {
                        team_status_cfg.portrait_wide = ci.get_i32("wide", 19).clamp(8, 32);
                        team_status_cfg.portrait_tall = ci.get_i32("tall", team_status_cfg.portrait_tall).clamp(8, 30);
                    }
                    if let Some(hb) = pp.find("healthbar") {
                        team_status_cfg.healthbar_ypos = hb.get_i32("ypos", team_status_cfg.portrait_tall);
                        team_status_cfg.healthbar_tall = hb.get_i32("tall", 2).clamp(1, 6);
                    }
                    if let Some(dp) = pp.find("DeathPanel") {
                        team_status_cfg.death_panel_tall = dp.get_i32("tall", 24).clamp(10, 40);
                    }
                    if let Some(rt) = pp.find("respawntime") {
                        if let Some(f) = rt.get_str("font") {
                            team_status_cfg.respawn_font = f.to_owned();
                        }
                    }
                    if let Some(c) = pp.get_str("color_portrait_bg_blue") {
                        team_status_cfg.team1_bg = scheme.get_color(c, team_status_cfg.team1_bg);
                    }
                    if let Some(c) = pp.get_str("color_portrait_bg_red") {
                        team_status_cfg.team2_bg = scheme.get_color(c, team_status_cfg.team2_bg);
                    }
                    if let Some(c) = pp.get_str("color_portrait_bg_blue_dead") {
                        team_status_cfg.team1_bg_dead = scheme.get_color(c, team_status_cfg.team1_bg_dead);
                    }
                    if let Some(c) = pp.get_str("color_portrait_bg_red_dead") {
                        team_status_cfg.team2_bg_dead = scheme.get_color(c, team_status_cfg.team2_bg_dead);
                    }
                    if let Some(c) = pp.get_str("color_portrait_bg_blue_localplayer") {
                        team_status_cfg.team1_bg_local = scheme.get_color(c, team_status_cfg.team1_bg_local);
                    }
                    if let Some(c) = pp.get_str("color_portrait_bg_red_localplayer") {
                        team_status_cfg.team2_bg_local = scheme.get_color(c, team_status_cfg.team2_bg_local);
                    }
                    if let Some(c) = pp.get_str("color_bar_health_high") {
                        team_status_cfg.hp_high = scheme.get_color(c, team_status_cfg.hp_high);
                    }
                    if let Some(c) = pp.get_str("color_bar_health_med") {
                        team_status_cfg.hp_med = scheme.get_color(c, team_status_cfg.hp_med);
                    }
                    if let Some(c) = pp.get_str("color_bar_health_low") {
                        team_status_cfg.hp_low = scheme.get_color(c, team_status_cfg.hp_low);
                    }
                    team_status_cfg.hp_med_pct = pp.get_f32("percentage_health_med", 0.6);
                    team_status_cfg.hp_low_pct = pp.get_f32("percentage_health_low", 0.3);
                }
            }
            match_status_root.load_res_children(&res, &scheme);
            // Hide match-intro/outro doors & team-summary panels during live gameplay
            for hide_name in [
                "RoundSignModel",
                "MatchDoors",
                "CountdownLabel",
                "CountdownLabelShadow",
                "BlueTeamPanel",
                "RedTeamPanel",
                "RankUpLabel",
                "RankUpShadowLabel",
                "RoundCounter",
            ] {
                if let Some(c) = match_status_root.find_child_mut(hide_name) {
                    c.visible = false;
                }
            }
        }

        let hide_time_subpanels = |tp: &mut VPanelNode| {
            for h in [
                "WaitingForPlayersLabel",
                "WaitingForPlayersBG",
                "OvertimeLabel",
                "OvertimeBG",
                "SuddenDeathLabel",
                "SuddenDeathBG",
                "SetupLabel",
                "SetupBG",
                "ServerTimeLimitLabel",
                "ServerTimeLimitLabelBG",
            ] {
                if let Some(c) = tp.find_child_mut(h) {
                    c.visible = false;
                }
            }
        };

        let time_res_classic = load_res("resource/ui/hudobjectivetimepanel.res", &[]);
        let time_res_match = load_res("resource/ui/hudobjectivetimepanel.res", &["if_match"]);

        // Classic (non-Casual/community) round timer panel (e.g. `c-55, 0, 110x150` + SDF plate!)
        let mut time_panel_classic = if let Some(tp_sec) = ms_classic_res
            .as_ref()
            .and_then(|r| r.find("ObjectiveStatusTimePanel"))
        {
            VPanelNode::from_kv(tp_sec, &scheme, true)
        } else {
            let mut n = VPanelNode::from_kv(&KvNode::new_section("ObjectiveStatusTimePanel"), &scheme, true);
            n.xpos_str = "c-55".into();
            n.ypos_str = "0".into();
            n.wide_str = "110".into();
            n.tall_str = "150".into();
            n
        };
        time_panel_classic.visible = true;
        if let Some(res) = &time_res_classic {
            time_panel_classic.load_res_children(res, &scheme);
        }
        hide_time_subpanels(&mut time_panel_classic);

        // Match (Casual/Comp) round timer panel (centered inside `BGFrame`)
        let mut time_panel_match =
            VPanelNode::from_kv(&KvNode::new_section("ObjectiveStatusTimePanel"), &scheme, true);
        if let Some(tp_in_ms) = match_status_root.find_child("ObjectiveStatusTimePanel").cloned() {
            time_panel_match = tp_in_ms;
        }
        time_panel_match.visible = true;
        if let Some(res) = &time_res_match {
            time_panel_match.load_res_children(res, &scheme);
        }
        hide_time_subpanels(&mut time_panel_match);

        // 9. KOTH Time Status (Classic & Match variants — each `BlueTimer`/`RedTimer` is a
        // `CTFHudTimeStatus` that inherits `HudObjectiveTimePanel.res` children!)
        let mut koth_blue_active_xpos = 16;
        let mut koth_red_active_xpos = 106;
        if let Some(hl_koth) = hudlayout.find("HudKothTimeStatus") {
            koth_blue_active_xpos = hl_koth.get_i32("blue_active_xpos", 16);
            koth_red_active_xpos = hl_koth.get_i32("red_active_xpos", 106);
        }
        let build_koth = |conds: &[&str], tp_res: Option<&KvNode>| -> VPanelNode {
            let mut root = make_container("HudKothTimeStatus", "200", "160");
            if let Some(kres) = load_res("resource/ui/hudobjectivekothtimepanel.res", conds) {
                root.load_res_children(&kres, &scheme);
                for (tname, bg_img) in [
                    ("BlueTimer", "../hud/objectives_timepanel_blue_bg"),
                    ("RedTimer", "../hud/objectives_timepanel_red_bg"),
                ] {
                    if let Some(timer_node) = root.find_child_mut(tname) {
                        // Save KOTH-specific child overrides (like `TimePanelValue`), load base
                        // `HudObjectiveTimePanel.res` children (giving us `TimePanelBG`!), then
                        // re-apply KOTH's child overrides cleanly on top!
                        let mut base_tp = VPanelNode::from_kv(&KvNode::new_section(tname), &scheme, true);
                        if let Some(tr) = tp_res {
                            base_tp.load_res_children(tr, &scheme);
                        }
                        hide_time_subpanels(&mut base_tp);
                        if let Some(pb) = base_tp.find_child_mut("TimePanelProgressBar") {
                            pb.visible = false;
                        }
                        if let Some(bg) = base_tp.find_child_mut("TimePanelBG") {
                            bg.image = bg_img.to_owned();
                        }
                        // Merge any KOTH overrides from `kres[tname]` onto `base_tp`'s children
                        if let Some(ksec) = kres.find(tname) {
                            for ov_sub in ksec.children() {
                                if !ov_sub.is_section() || ov_sub.key.to_ascii_lowercase().starts_with("if_") {
                                    continue;
                                }
                                let ov_name = ov_sub.get_str("fieldName").unwrap_or(&ov_sub.key);
                                if let Some(existing) = base_tp.find_child_mut(ov_name) {
                                    existing.apply_kv_overrides(ov_sub, &scheme);
                                    if let Some(img) = ov_sub.get_str("image") {
                                        existing.image = img.to_owned();
                                    }
                                    if let Some(f) = ov_sub.get_str("font") {
                                        existing.font_name = f.to_owned();
                                    }
                                    if let Some(ta) = ov_sub.get_str("textAlignment") {
                                        existing.text_align = crate::vgui2::layout::TextAlign::from_str(ta);
                                    }
                                } else {
                                    base_tp.upsert_child(VPanelNode::from_kv(ov_sub, &scheme, true));
                                }
                            }
                        }
                        timer_node.children = base_tp.children;
                    }
                }
            }
            root
        };
        let koth_classic = build_koth(&[], time_res_classic.as_ref());
        let koth_match = build_koth(&["if_match"], time_res_match.as_ref());

        // 10. Payload Escort (`ObjectiveStatusEscort`, single-cart + Payload Race dual-cart)
        let build_escort = |conds: &[&str]| -> VPanelNode {
            let mut root =
                VPanelNode::from_kv(&KvNode::new_section("ObjectiveStatusEscort"), &scheme, true);
            if let Some(res) = load_res("resource/ui/objectivestatusescort.res", conds) {
                root.load_res_children(&res, &scheme);
                resolve_icon_panels(&mut root, &mod_textures);
                if let Some(item) = root.find_child_mut("EscortItemPanel") {
                    for hide in [
                        "Speed_Backwards",
                        "Blocked",
                        "EscortItemImageBottom",
                        "EscortItemImageAlert",
                        "CapPlayerImage",
                        "EscortTeardrop",
                    ] {
                        if let Some(c) = item.find_child_mut(hide) {
                            c.visible = false;
                        }
                    }
                }
            }
            root
        };
        let escort_root = build_escort(&["if_team_blue"]);
        let escort_plr_blue = build_escort(&["if_multiple_trains", "if_multiple_trains_top", "if_team_blue"]);
        let escort_plr_red = build_escort(&["if_multiple_trains", "if_multiple_trains_bottom", "if_team_red"]);

        // 10b. Control Point Icons (`HudControlPointIcons` + `ControlPointIcon.res` + `ControlPointProgressBar.res`)
        let cp_icons_cfg = if let Some(hl_cp) = hudlayout.find("HudControlPointIcons") {
            ControlPointIconsConfig {
                separator_width: hl_cp.get_i32("separator_width", 9),
                separator_height: hl_cp.get_i32("separator_height", 7),
                height_offset: hl_cp.get_i32("height_offset", 0),
            }
        } else {
            ControlPointIconsConfig {
                separator_width: 9,
                separator_height: 7,
                height_offset: 0,
            }
        };
        let mut cp_icon_template =
            VPanelNode::from_kv(&KvNode::new_section("ControlPointIcon"), &scheme, true);
        cp_icon_template.wide_str = if minmode { "21" } else { "33" }.into();
        cp_icon_template.tall_str = if minmode { "21" } else { "33" }.into();
        if let Some(res) = load_res("resource/ui/controlpointicon.res", &[]) {
            cp_icon_template.load_res_children(&res, &scheme);
            resolve_icon_panels(&mut cp_icon_template, &mod_textures);
        }
        let mut cp_progress_bar_root =
            VPanelNode::from_kv(&KvNode::new_section("ControlPointProgressBar"), &scheme, true);
        cp_progress_bar_root.wide_str = if minmode { "65" } else { "100" }.into();
        cp_progress_bar_root.tall_str = if minmode { "42" } else { "65" }.into();
        if let Some(res) = load_res("resource/ui/controlpointprogressbar.res", &[]) {
            cp_progress_bar_root.load_res_children(&res, &scheme);
            resolve_icon_panels(&mut cp_progress_bar_root, &mod_textures);
            if let Some(pb) = cp_progress_bar_root.find_child_mut("ProgressBar") {
                pb.reverse_progress = true;
            }
        }

        // 11. TargetID (Main, Spectator, Secondary/Healer) + SpectatorGUIHealth + SpectatorGUI
        let target_id_res = load_res("resource/ui/targetid.res", &[]);
        let mut target_id_root = make_container("CMainTargetID", "252", "35");
        let mut spec_target_id_root = make_container("CSpectatorTargetID", "252", "35");
        let mut secondary_target_id_root = make_container("CSecondaryTargetID", "252", "35");
        if let Some(ref res) = target_id_res {
            target_id_root.load_res_children(res, &scheme);
            spec_target_id_root.load_res_children(res, &scheme);
            secondary_target_id_root.load_res_children(res, &scheme);
        }
        target_id_root.visible = true;
        spec_target_id_root.visible = true;
        secondary_target_id_root.visible = true;

        let mut target_id_health_root =
            VPanelNode::from_kv(&KvNode::new_section("SpectatorGUIHealth"), &scheme, true);
        let mut target_id_health_bonus_pos_adj = 10;
        if let Some(sh) = target_id_res.as_ref().and_then(|r| r.find("SpectatorGUIHealth")) {
            target_id_health_bonus_pos_adj = sh.get_i32("HealthBonusPosAdj", 10);
            target_id_health_root = VPanelNode::from_kv(sh, &scheme, true);
        } else {
            target_id_health_root.wide_str = "32".into();
            target_id_health_root.tall_str = "32".into();
        }
        target_id_health_root.visible = true;
        target_id_health_root.enabled = true;
        if let Some(res) = load_res("resource/ui/spectatorguihealth.res", &[]) {
            target_id_health_root.load_res_children(&res, &scheme);
        }
        if let Some(hi) = target_id_health_root.find_child_mut("PlayerStatusHealthImage") {
            hi.control_kind = ControlKind::TfHealthPanel;
        }
        // Spectator overlay (`resource/ui/spectator.res`: `TopBar`, `BottomBar`, `ReinforcementsLabel`)
        let mut spectator_root = VPanelNode::from_kv(&KvNode::new_section("Spectator"), &scheme, true);
        spectator_root.wide_str = "f0".into();
        spectator_root.tall_str = "480".into();
        if let Some(res) = load_res("resource/ui/spectator.res", &[]) {
            spectator_root.load_res_children(&res, &scheme);
        }
        for hide in [
            "BuyBackLabel",
            "BottomBar",
            "SwitchCamModeKeyLabel",
            "SwitchCamModeLabel",
            "TipLabel",
            "itempanel",
            "spectator_extras",
        ] {
            if let Some(c) = spectator_root.find_child_mut(hide) {
                c.visible = false;
            }
        }
        // In TF2 `ClientScheme.res`, `Label.TextColor` defaults to `TanLight` (`235 226 202 255`);
        // `spectator.res` omits `fgcolor` on `ReinforcementsLabel`, `MapLabel`, and key hints.
        let spec_tan_light = scheme.get_color("TanLight", VguiColor::rgba(235, 226, 202, 255));
        for child in &mut spectator_root.children {
            if !child.fgcolor_explicit {
                child.fgcolor = spec_tan_light;
            }
        }
        // In TF2 `CTFSpectatorGUI`, `TopBar` and `bottombarblank` are solid opaque dark warm gray
        // `#312C29` (`49 44 41 255`). `TopBar` stays visible in minmode (`tall_minmode = 20`);
        // `bottombarblank` already has `visible_minmode = 0` in `spectator.res`.
        for bar_name in ["TopBar", "topbar", "bottombarblank"] {
            if let Some(bar) = spectator_root.find_child_mut(bar_name) {
                if !bar.bgcolor_explicit {
                    bar.bgcolor = VguiColor::rgba(49, 44, 41, 255);
                    bar.paint_background = true;
                }
            }
        }

        // 13. HudDeathNotice, HudKillStreakNotice, HudDamageIndicator from `scripts/hudlayout.res`
        let death_notice_cfg = parse_death_notice_cfg(&hudlayout, &scheme);
        let mut killstreak_notice_root = make_container("HudKillStreakNotice", "f0", "f0");
        killstreak_notice_root.xpos_str = "0".into();
        killstreak_notice_root.ypos_str = "0".into();
        killstreak_notice_root.wide_str = "f0".into();
        killstreak_notice_root.tall_str = "f0".into();
        if let Some(res) = load_res("resource/ui/hudkillstreaknotice.res", &[]) {
            killstreak_notice_root.load_res_children(&res, &scheme);
        }
        let damage_ind_cfg = parse_damage_ind_cfg(&hudlayout);

        // 13b. HudScopeCharge (`scripts/hudlayout.res`)
        let mut scope_charge_panel = make_container("HudScopeCharge", "64", "128");
        if hudlayout.find("HudScopeCharge").is_none() {
            scope_charge_panel.xpos_str = "c64".into();
            scope_charge_panel.ypos_str = "c-64".into();
        }

        // 13c. Spy Disguise Status (`DisguiseStatus` + `DisguiseStatusPanel.res`)
        let mut disguise_status_root = make_container("DisguiseStatus", "500", "200");
        if hudlayout.find("DisguiseStatus").is_none() {
            disguise_status_root.xpos_str = "10".into();
            disguise_status_root.ypos_str = "r70".into();
        }
        if let Some(res) = load_res("resource/ui/disguisestatuspanel.res", &[]) {
            disguise_status_root.load_res_children(&res, &scheme);
            if let Some(mp) = disguise_status_root.find_child_mut("itemmodelpanel") {
                mp.visible = false;
            }
        }
        let mut disguise_health_root =
            VPanelNode::from_kv(&KvNode::new_section("SpectatorGUIHealth"), &scheme, true);
        if let Some(res) = load_res("resource/ui/spectatorguihealth.res", &[]) {
            disguise_health_root.load_res_children(&res, &scheme);
        }
        if let Some(hi) = disguise_health_root.find_child_mut("PlayerStatusHealthImage") {
            hi.control_kind = ControlKind::TfHealthPanel;
        }

        // 13d. Engineer Building Status Panels (`BuildingStatus_Engineer` + 4 `hud_obj_*.res`)
        let eng_buildings_root = make_container("BuildingStatus_Engineer", "640", "480");
        let build_obj_panel = |res_path: &str, def_h: &str| -> VPanelNode {
            let mut n =
                VPanelNode::from_kv(&KvNode::new_section("BuildingStatusItem"), &scheme, true);
            n.wide_str = "160".into();
            n.tall_str = def_h.into();
            if let Some(res) = load_res(res_path, &[]) {
                n.load_res_children(&res, &scheme);
                resolve_icon_panels(&mut n, &mod_textures);
            }
            n
        };
        let eng_building_panels = [
            build_obj_panel("resource/ui/hud_obj_sentrygun.res", "60"),
            build_obj_panel("resource/ui/hud_obj_dispenser.res", "31"),
            build_obj_panel("resource/ui/hud_obj_tele_entrance.res", "31"),
            build_obj_panel("resource/ui/hud_obj_tele_exit.res", "31"),
        ];

        // 13e. CTF Flag Status Panel (`HudObjectiveFlagPanel.res` + `FlagStatus.res`)
        let mut ctf_flag_panel_root =
            VPanelNode::from_kv(&KvNode::new_section("ObjectiveStatusFlagPanel"), &scheme, true);
        ctf_flag_panel_root.wide_str = "f0".into();
        ctf_flag_panel_root.tall_str = "480".into();
        if let Some(res) = load_res("resource/ui/hudobjectiveflagpanel.res", &[]) {
            ctf_flag_panel_root.load_res_children(&res, &scheme);
            if let Some(fs_res) = load_res("resource/ui/flagstatus.res", &[]) {
                for fname in ["BlueFlag", "RedFlag"] {
                    if let Some(fnode) = ctf_flag_panel_root.find_child_mut(fname) {
                        fnode.load_res_children(&fs_res, &scheme);
                    }
                }
            }
            for hide in ["OutlineImage", "CarriedImage", "SpecCarriedImage", "CaptureFlag", "PoisonIcon", "PoisonTimeLabel"] {
                if let Some(c) = ctf_flag_panel_root.find_child_mut(hide) {
                    c.visible = false;
                }
            }
        }

        // 14. HudScope visibility / No-Scope override check from `scripts/hudlayout.res`
        let hud_scope_enabled = if let Some(sc) = hudlayout.find("HudScope") {
            let vis = sc.get_bool("visible", true);
            let xs = sc.get_str("xpos").unwrap_or("0");
            let ys = sc.get_str("ypos").unwrap_or("0");
            // Custom No-Scope HUDs (`!00_tf2fps_lean_technohud` etc.) either set `visible 0`,
            // `xpos 9999`, or `pin_to_sibling` off-screen!
            let offscreen = xs.contains("9999")
                || ys.contains("9999")
                || sc.get_str("pin_to_sibling").is_some();
            vis && !offscreen
        } else {
            true
        };

        // 15. Arbitrary custom visible controls added to `scripts/hudlayout.res` (e.g. font crosshairs!)
        let mut custom_layout_panels = Vec::new();
        for sec in hudlayout.children() {
            if !sec.is_section() {
                continue;
            }
            if is_builtin_hudlayout_element(&sec.key) {
                continue;
            }
            if sec.get_str("ControlName").is_some() && sec.get_bool("visible", false) {
                let node = VPanelNode::from_kv(sec, &scheme, true);
                if node.enabled && node.alpha > 0 {
                    custom_layout_panels.push(node);
                }
            }
        }

        crate::prof::mark("vgui2.hud_load", t0);

        Self {
            fs,
            scheme,
            localize,
            anim,
            surface,
            minmode,
            has_3d_class_portrait,
            portrait_class_cams,
            player_status_root,
            health_bonus_pos_adj,
            health_death_warning,
            health_death_warning_color,
            health_bonus_orig_bounds: None,
            health_base_colors,
            ammo_root,
            ammo_base_colors,
            medic_charge_root,
            medic_base_colors,
            account_root,
            demoman_pipes_root,
            demoman_charge_root,
            item_effect_meter_root,
            killstreak_meter_root,
            damage_account_root,
            damage_account_cfg,
            match_status_root,
            time_panel_classic,
            time_panel_match,
            team_status_cfg,
            koth_classic,
            koth_match,
            koth_blue_active_xpos,
            koth_red_active_xpos,
            escort_root,
            escort_plr_blue,
            escort_plr_red,
            escort_orig_item_bounds: [None; 3],
            cp_icons_cfg,
            cp_icon_template,
            cp_progress_bar_root,
            target_id_root,
            spec_target_id_root,
            secondary_target_id_root,
            target_id_health_root,
            target_id_health_bonus_pos_adj,
            target_id_health_bonus_orig_bounds: None,
            spectator_root,
            killstreak_notice_root,
            damage_ind_cfg,
            scope_charge_panel,
            disguise_status_root,
            disguise_health_root,
            eng_buildings_root,
            eng_building_panels,
            ctf_flag_panel_root,
            custom_layout_panels,
            death_notice_cfg,
            mod_textures,
            hud_scope_enabled,
            damage_los_tl_ptr: 0,
            damage_los_cache: Vec::new(),
            has_active_damage_numbers: false,
            last_solved_size: (0, 0),
            empty_vars: HashMap::new(),
            empty_anim: HashMap::new(),
            scratch_anim: HashMap::with_capacity(8),
            vars_health: HashMap::with_capacity(2),
            vars_ammo: HashMap::with_capacity(2),
            vars_medic: HashMap::with_capacity(2),
            vars_escort: HashMap::with_capacity(2),
            vars_cp: HashMap::with_capacity(2),
            vars_timer: HashMap::with_capacity(1),
        }
    }

    /// Mount (or clear) the currently loaded BSP map's embedded `LUMP_PAKFILE` so custom map
    /// VGUI2 sprites (e.g. `cp_hadal` `CORE` & `A/B/C` CP icons) resolve natively!
    pub fn set_bsp_pak(&mut self, pak: Option<Arc<ZipPak>>) {
        self.fs.set_bsp_pak(pak);
        self.surface.clear_missing_tex_cache();
    }

    /// Drain any preloaded VGUI2 textures so `VkRenderer` can batch-upload them immediately.
    pub fn take_pending_uploads(&mut self) -> Vec<VguiTextureUpload> {
        self.surface.take_pending_uploads()
    }

    /// Build a complete VGUI2 GPU frame batch for viewport `(vp_x, vp_y, vp_w, vp_h)` inside
    /// a swapchain of `(fb_w, fb_h)` pixels, returning `(batch, pending_gpu_texture_uploads)`.
    pub fn paint_frame(
        &mut self,
        vp_x: i32,
        vp_y: i32,
        vp_w: i32,
        vp_h: i32,
        fb_w: u32,
        fb_h: u32,
        input: &HudRenderInput<'_>,
    ) -> (&VguiFrameBatch, Vec<VguiTextureUpload>) {
        self.surface.begin_frame(vp_x, vp_y, vp_w, vp_h, fb_w, fb_h);
        self.has_active_damage_numbers = false;

        let vw = vp_w.max(1);
        let vh = vp_h.max(1);
        let resized = self.last_solved_size != (vw, vh);
        if resized {
            self.last_solved_size = (vw, vh);
            self.health_bonus_orig_bounds = None;
            self.target_id_health_bonus_orig_bounds = None;
            self.escort_orig_item_bounds = [None; 3];
        }

        let pov = input.sampled.players.iter().find(|p| p.is_pov()).copied();
        let cur_time = input.cur_tick * input.timeline.tick_interval.max(0.001) as f64;

        // 1. 3D World-Space Floating Combat Numbers (`CDamageAccountPanel`)
        if input.show_damage_numbers {
            self.paint_world_damage_numbers(vw, vh, input);
        }

        // 1b. Valve `CTFHudSpectatorExtras` floating X-Ray teammate & building name + health bars
        if input.show_hud && input.is_pov_camera {
            if let Some(pov) = pov {
                let xray_active = pov.team >= 2
                    && ((!pov.is_alive() && input.sampled.pov_obs_mode >= 3)
                        || (pov.is_alive() && pov.has_team_glows()));
                if xray_active {
                    self.paint_spectator_xray_labels(vw, vh, pov, input);
                }
            }
        }

        let mut spectator_top_bar_h = 0i32;
        let tick_dt = input.timeline.tick_interval.max(0.001) as f64;
        let mut classic_koth_painted = false;

        // 2. Gameplay POV HUD Elements
        if input.show_hud && input.is_pov_camera {
            if let Some(pov) = pov {
                if pov.is_alive() {
                    // 2a. Sniper Scope (behind other HUD panels, exact hardware Multiply blend!)
                    if pov.is_zoomed() {
                        self.paint_sniper_scope(
                            vw,
                            vh,
                            input.sampled.pov_hud.charge_pct,
                            input.sampled.pov_hud.item_def_index,
                        );
                    }
                    // 2b. Crosshair + Custom HUDLayout elements (when scoped, `CHudScope` hairlines +
                    // `CSniperDot` provide the exact reticle without an overlapping unzoomed `+`!)
                    if input.show_crosshair && !pov.is_zoomed() {
                        self.paint_crosshair(vw, vh, input.sampled.pov_hud.weapon_hud_flags);
                    }
                    if !pov.is_zoomed() {
                        self.paint_custom_layout_panels(vw, vh);
                    }

                    // 2c. HudPlayerStatus (`HudPlayerClass` + `HudPlayerHealth`)
                    self.paint_player_status(
                        vw,
                        vh,
                        pov,
                        input.sampled,
                        cur_time,
                        input.use_3d_class_portrait && self.has_3d_class_portrait,
                    );

                    // 2d. HudWeaponAmmo
                    self.paint_weapon_ammo(vw, vh, pov, input.sampled, cur_time);

                    // 2e. HudMedicCharge (Medic)
                    if pov.class_id == 5 {
                        self.paint_medic_charge(vw, vh, pov, input.sampled, cur_time);
                    }

                    // 2f. Engineer Metal (`HudAccount`) & Building Status Panels (`BuildingStatus_Engineer`)
                    if pov.class_id == 9 {
                        self.paint_engineer_metal(vw, vh, pov, input.sampled);
                        self.paint_engineer_buildings(vw, vh, pov, input.sampled, cur_time);
                    }

                    // 2f2. Spy Disguise Status (`DisguiseStatusPanel`)
                    if pov.class_id == 8
                        && (pov.cond & (1 << 3)) != 0
                        && input.sampled.pov_hud.disguise_class > 0
                    {
                        self.paint_disguise_status(vw, vh, input.timeline, input.sampled);
                    }

                    // 2g. HudDemomanPipes & Charge bar (`HudDemomanCharge`)
                    if pov.class_id == 4 {
                        self.paint_demoman_pipes(vw, vh, pov, input.sampled);
                    }
                    if input.sampled.pov_hud.has_active_charge && !pov.is_zoomed() {
                        self.paint_charge_bar(vw, vh, input.sampled.pov_hud.charge_pct);
                    }

                    // 2h. HudItemEffectMeter (Spy Cloak / Rage / Hype) & Killstreak Counter
                    self.paint_item_effect_meter(vw, vh, pov, input.sampled);
                    if input.sampled.pov_hud.has_killstreak_weapon
                        || input.sampled.pov_hud.killstreak_count > 0
                    {
                        self.paint_killstreak_meter(vw, vh, pov, input.sampled);
                    }

                    // 2i. Static HudDamageAccount (`DamageAccountValue` last damage done!)
                    self.paint_static_damage_account(vw, vh, pov, input.timeline, input.cur_tick);

                    // 2j. TargetID (crosshair ally / heal patient) & SecondaryTargetID (Healer box!)
                    self.paint_target_id(vw, vh, pov, input, cur_time);
                    if input.sampled.pov_hud.healer_entity != 0 {
                        self.paint_secondary_target_id(vw, vh, input, cur_time);
                    }

                    // 2k. Directional Damage Indicators (`HudDamageIndicator`)
                    self.paint_damage_indicators(vw, vh, input, cur_time);
                } else {
                    // Exact Valve Z-order: classic `HudKothTimeStatus` (`!use_match_hud`) paints
                    // BEHIND `SpectatorGUI`'s opaque `TopBar` (so only "Overtime" peeks below it),
                    // while `HudMatchStatus`, classic `ObjectiveStatusTimePanel`, `Escort`, and
                    // `HudControlPointIcons` paint ON TOP of `SpectatorGUI` bars.
                    if input.sampled.pov_obs_mode >= 3 {
                        if let Some(mh) = input.sampled.match_hud {
                            let use_match_hud = match input.match_hud_mode {
                                1 => true,
                                -1 => false,
                                _ => mh.match_group_type > 0,
                            };
                            if mh.valid && mh.is_koth && !use_match_hud {
                                let server_time =
                                    (input.cur_tick + mh.server_tick_offset as f64) * tick_dt;
                                self.paint_koth_timers(
                                    vw,
                                    vh,
                                    &mh,
                                    input.sampled.objective,
                                    server_time,
                                    false,
                                );
                                classic_koth_painted = true;
                            }
                        }
                    }

                    // Dead / Spectating: SpectatorGUI (`TopBar`, `bottombarblank`, `ReinforcementsLabel`)
                    // + `CSpectatorTargetID`!
                    spectator_top_bar_h = self.paint_spectator_hud(
                        vw,
                        vh,
                        pov,
                        input,
                        tick_dt,
                        cur_time,
                    );
                }
            }

            // 3. Match Status / Top Team Bar / Round Timer / KOTH / Payload / Control Points / CTF
            self.paint_match_and_objectives(
                vw,
                vh,
                pov,
                input,
                tick_dt,
                classic_koth_painted,
            );
        }

        // 4. HudDeathNotice (Killfeed) & HudKillStreakNotice (Top-Center Streak Banner)
        if input.show_killfeed {
            if self.death_notice_cfg.visible {
                self.paint_death_notices(
                    vw,
                    vh,
                    input.timeline,
                    input.cur_tick as i32,
                    pov.map(|p| p.team).unwrap_or(0),
                    spectator_top_bar_h,
                );
            }
            self.paint_killstreak_notice(vw, vh, input.timeline, cur_time);
        }

        self.surface.finish_frame()
    }

    fn paint_sniper_scope(&mut self, vw: i32, vh: i32, charge_pct: u8, item_def_index: u16) {
        if !self.hud_scope_enabled {
            return;
        }
        let cx = vw as f32 * 0.5;
        let cy = vh as f32 * 0.5;
        let scope_h = vh as f32;
        let scope_w = scope_h * (4.0 / 3.0);
        let x0 = cx - scope_w * 0.5;
        let x1 = cx + scope_w * 0.5;

        // Solid black 4:3 widescreen pillarboxes (`tf_hud_scope.cpp`)
        if x0 > 0.0 {
            self.surface
                .draw_filled_rect(0.0, 0.0, x0 + 1.0, scope_h, VguiColor::BLACK);
        }
        if x1 < vw as f32 {
            self.surface.draw_filled_rect(
                x1 - 1.0,
                0.0,
                vw as f32 - x1 + 1.0,
                scope_h,
                VguiColor::BLACK,
            );
        }

        if let Some(meta) = self
            .surface
            .load_vgui_texture(&self.fs, "hud/scope_sniper_ul", false)
        {
            let blend = if meta.multiply {
                VguiBlendMode::Multiply
            } else {
                VguiBlendMode::Alpha
            };
            let hw = scope_w * 0.5;
            let hh = scope_h * 0.5;
            // 4 mirrored quadrants of `scope_sniper_ul.vtf` with hardware Multiply tint!
            self.surface
                .draw_textured_rect(x0, 0.0, hw, hh, [0.0, 0.0, 1.0, 1.0], meta.tex_id, VguiColor::WHITE, blend);
            self.surface
                .draw_textured_rect(cx, 0.0, hw, hh, [1.0, 0.0, 0.0, 1.0], meta.tex_id, VguiColor::WHITE, blend);
            self.surface
                .draw_textured_rect(x0, cy, hw, hh, [0.0, 1.0, 1.0, 0.0], meta.tex_id, VguiColor::WHITE, blend);
            self.surface
                .draw_textured_rect(cx, cy, hw, hh, [1.0, 1.0, 0.0, 0.0], meta.tex_id, VguiColor::WHITE, blend);
        }

        // Exact Valve `CHudScope::Paint` (`tf_hud_scope.cpp`): 1px solid black crosshair hairlines
        // spanning the 4:3 scope aperture across center `(cx, cy)`.
        self.surface
            .draw_filled_rect(x0, cy.floor(), scope_w, 1.0, VguiColor::BLACK);
        self.surface
            .draw_filled_rect(cx.floor(), 0.0, 1.0, scope_h, VguiColor::BLACK);

        // Exact Valve `HudScopeCharge` (`HUD/sniperscope_numbers` + `HUD/sniperscope_numbers2`
        // `UnlitTwoTexture` + `CProxySniperRifleCharge` additive scrolling gauge!)
        if self.scope_charge_panel.visible {
            let empty_vars = HashMap::new();
            self.scope_charge_panel.solve_tree(
                0,
                0,
                vw,
                vh,
                vw,
                vh,
                &self.scheme,
                &mut self.surface,
                &self.localize,
                &empty_vars,
            );
            let gx = self.scope_charge_panel.abs_x as f32;
            let gy = self.scope_charge_panel.abs_y as f32;
            let gw = self.scope_charge_panel.wide as f32;
            let gh = self.scope_charge_panel.tall as f32;
            let is_jarate = item_def_index == 230; // Sydney Sleeper
            if let Some(tex_id) =
                self.surface
                    .resolve_sniper_scope_charge_tex(&self.fs, is_jarate, charge_pct)
            {
                self.surface.draw_textured_rect(
                    gx,
                    gy,
                    gw,
                    gh,
                    [0.0, 0.0, 1.0, 1.0],
                    tex_id,
                    VguiColor::WHITE,
                    VguiBlendMode::Additive,
                );
            }
        }
    }

    fn paint_crosshair(&mut self, vw: i32, vh: i32, weapon_hud_flags: u8) {
        // Check if a custom HUD already defines a visible crosshair in `custom_layout_panels`!
        let has_custom_xhair = self.custom_layout_panels.iter().any(|p| {
            let l = p.field_name.to_ascii_lowercase();
            l.contains("crosshair") || l.contains("xhair") || l.contains("konr")
        });
        if has_custom_xhair {
            return;
        }
        // Exact Valve default weapon-specific crosshairs (`sprites/crosshairs.vtf`, 128x128 4x4 grid,
        // drawn at exact 32 screen pixels matching `hud_crosshair.cpp:250` `cl_crosshair_scale 32`!)
        let cx = vw as f32 * 0.5;
        let cy = vh as f32 * 0.5;
        let sz = 32.0f32;
        if let Some(meta) = self
            .surface
            .load_vgui_texture(&self.fs, "sprites/crosshairs", false)
        {
            let aw = meta.width.max(1) as f32;
            let ah = meta.height.max(1) as f32;
            let (px, py) = if (weapon_hud_flags & (WEAPON_HUD_MELEE | WEAPON_HUD_MEDIGUN)) != 0 {
                (0.0, 0.0) // Bracketed dot `( . )` for Melee & Medigun
            } else if (weapon_hud_flags & WEAPON_HUD_XHAIR_PLUS) != 0 {
                (64.0, 0.0) // Crisp small `+` for Sniper Rifle, Pistol, SMG, Revolver, Crossbow, Flare
            } else if (weapon_hud_flags & WEAPON_HUD_XHAIR_CIRCLE) != 0 {
                (32.0, 32.0) // White outlined circle for Rocket/Grenade/Sticky/Scatter/Shotgun/Flame/Minigun
            } else {
                (0.0, 64.0) // Hollow outlined cross fallback
            };
            let uv = [px / aw, py / ah, (px + 32.0) / aw, (py + 32.0) / ah];
            let blend = if meta.additive {
                VguiBlendMode::Additive
            } else {
                VguiBlendMode::Alpha
            };
            self.surface.draw_textured_rect(
                (cx - sz * 0.5).round(),
                (cy - sz * 0.5).round(),
                sz,
                sz,
                uv,
                meta.tex_id,
                VguiColor::rgba(215, 215, 215, 255),
                blend,
            );
        } else {
            let s = (vh as f32 / 480.0).max(1.0);
            let gap = (2.5 * s).round();
            let arm = (5.0 * s).round();
            let t = (1.5 * s).round().max(1.0);
            let col = VguiColor::rgba(200, 200, 200, 220);
            self.surface.draw_filled_rect(cx - gap - arm, cy - t * 0.5, arm, t, col);
            self.surface.draw_filled_rect(cx + gap, cy - t * 0.5, arm, t, col);
            self.surface.draw_filled_rect(cx - t * 0.5, cy - gap - arm, t, arm, col);
            self.surface.draw_filled_rect(cx - t * 0.5, cy + gap, t, arm, col);
        }
    }

    fn paint_custom_layout_panels(&mut self, vw: i32, vh: i32) {
        if self.custom_layout_panels.is_empty() {
            return;
        }
        for panel in &mut self.custom_layout_panels {
            panel.solve_tree(
                0,
                0,
                vw,
                vh,
                vw,
                vh,
                &self.scheme,
                &mut self.surface,
                &self.localize,
                &self.empty_vars,
            );
            panel.paint_tree(
                &self.fs,
                &self.scheme,
                &self.localize,
                &self.empty_vars,
                &self.empty_anim,
                &mut self.surface,
                255,
                false,
            );
        }
    }

    /// Return per-class 3D portrait camera parameters from `HudPlayerClass.res` when
    /// `classmodelpanel` is enabled in the active HUD.
    pub fn portrait_camera_for_class(&self, class_id: u8) -> Option<PortraitClassCamera> {
        if !self.has_3d_class_portrait {
            return None;
        }
        self.portrait_class_cams
            .get(class_id as usize)
            .copied()
            .flatten()
    }

    fn paint_player_status(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        sampled: &SampledFrame,
        cur_time: f64,
        use_3d_portrait: bool,
    ) {
        let hp = pov.health.max(0);
        let max_hp = if sampled.pov_hud.max_health > 0 {
            sampled.pov_hud.max_health
        } else {
            class_base_hp(pov.class_id)
        };
        let max_buffed = ((max_hp as f32 * 1.5) / 5.0).floor() * 5.0;

        set_i32_var(&mut self.vars_health, "health", hp as i32);
        set_i32_var(&mut self.vars_health, "maxhealth", max_hp as i32);

        // Update HudPlayerClass children (live 3D `classmodelpanel` OR 2D portrait + Spy cloak + team bg)
        if let Some(cls_panel) = self.player_status_root.find_child_mut("HudPlayerClass") {
            if use_3d_portrait {
                if let Some(ci) = cls_panel.find_child_mut("PlayerStatusClassImage") {
                    ci.visible = false;
                }
                if let Some(bg) = cls_panel.find_child_mut("PlayerStatusClassImageBG") {
                    bg.visible = false;
                }
                if let Some(mp_bg) = cls_panel.find_child_mut("classmodelpanelBG") {
                    mp_bg.visible = mp_bg.enabled;
                    mp_bg.active_team = pov.team;
                }
                if let Some(mp) = cls_panel.find_child_mut("classmodelpanel") {
                    mp.visible = mp.enabled;
                    mp.alpha = if pov.class_id == 8 && pov.is_stealthed() {
                        96
                    } else {
                        255
                    };
                }
            } else {
                if let Some(mp) = cls_panel.find_child_mut("classmodelpanel") {
                    mp.visible = false;
                }
                if let Some(mp_bg) = cls_panel.find_child_mut("classmodelpanelBG") {
                    mp_bg.visible = false;
                }
                let cid = (pov.class_id as usize).min(9);
                let cls_img = if pov.class_id == 8 && pov.is_stealthed() {
                    if pov.team == 3 {
                        "../hud/class_spyblue_cloak"
                    } else {
                        "../hud/class_spyred_cloak"
                    }
                } else if pov.team == 3 {
                    CLASS_IMAGE_BLUE[cid]
                } else {
                    CLASS_IMAGE_RED[cid]
                };
                if let Some(ci) = cls_panel.find_child_mut("PlayerStatusClassImage") {
                    ci.visible = ci.enabled;
                    assign_str_if_changed(&mut ci.image, cls_img);
                    ci.active_team = pov.team;
                }
                if let Some(bg) = cls_panel.find_child_mut("PlayerStatusClassImageBG") {
                    bg.visible = bg.enabled;
                    bg.active_team = pov.team;
                }
            }
        }

        // First solve tree with unmodified bounds to capture `PlayerStatusHealthBonusImage`'s
        // canonical scaled bounds (`m_nBonusHealthOrigX/Y/W/H`, `tf_hud_playerstatus.cpp:740`)!
        if self.health_bonus_orig_bounds.is_none() {
            if let Some(hp_panel) = self.player_status_root.find_child_mut("HudPlayerHealth") {
                if let Some(bi) = hp_panel.find_child_mut("PlayerStatusHealthBonusImage") {
                    bi.bounds_override = None;
                }
            }
            self.player_status_root.solve_tree(
                0,
                0,
                vw,
                vh,
                vw,
                vh,
                &self.scheme,
                &mut self.surface,
                &self.localize,
                &self.vars_health,
            );
            if let Some(hp_panel) = self.player_status_root.find_child("HudPlayerHealth") {
                if let Some(bi) = hp_panel.find_child("PlayerStatusHealthBonusImage") {
                    self.health_bonus_orig_bounds = Some([bi.rel_x, bi.rel_y, bi.wide, bi.tall]);
                }
            }
        }

        // Update HudPlayerHealth children & animations (`tf_hud_playerstatus.cpp:756-880`)
        self.scratch_anim.clear();
        let pos_adj_px = VguiScheme::proportional_scale(vh, self.health_bonus_pos_adj);
        let warn_col = self.health_death_warning_color;
        let warn_frac = self.health_death_warning;
        let orig_b = self.health_bonus_orig_bounds;

        if let Some(hp_panel) = self.player_status_root.find_child_mut("HudPlayerHealth") {
            if let Some(mh_lbl) = hp_panel.find_child_mut("PlayerStatusMaxHealthValue") {
                mh_lbl.visible = hp > 0 && hp < max_hp && mh_lbl.enabled;
            }
            // Toggle authentic buff/debuff icons from `pov.cond` (`tf_hud_playerstatus.cpp`)
            for (cname, active) in [
                ("PlayerStatusBleedImage", (pov.cond & (1 << 25)) != 0),
                ("PlayerStatusMilkImage", (pov.cond & (1 << 27)) != 0),
                ("PlayerStatusMarkedForDeathImage", (pov.cond & (1 << 30)) != 0),
                ("PlayerStatus_SoldierOffenseBuff", (pov.cond & (1 << 16)) != 0),
                ("PlayerStatus_SoldierDefenseBuff", (pov.cond & (1 << 26)) != 0),
                ("PlayerStatus_SoldierHealOnHitBuff", (pov.cond & (1 << 29)) != 0),
            ] {
                if let Some(ic) = hp_panel.find_child_mut(cname) {
                    ic.visible = active && ic.enabled;
                }
            }
            if let Some(hi) = hp_panel.find_child_mut("PlayerStatusHealthImage") {
                hi.progress = (hp as f32 / max_hp.max(1) as f32).clamp(0.0, 1.0);
                hi.fgcolor = if (hp as f32) < (max_hp as f32 * warn_frac) {
                    warn_col
                } else {
                    VguiColor::WHITE
                };
            }
            if let Some(bi) = hp_panel.find_child_mut("PlayerStatusHealthBonusImage") {
                if hp > max_hp {
                    bi.visible = true;
                    bi.draw_color = VguiColor::WHITE;
                    if let Some([ox, oy, ow, oh]) = orig_b {
                        // Exact Valve `CTFHudPlayerHealth::UpdateHealthImage`:
                        // expands total size by `adj = frac * HealthBonusPosAdj` (`55 + 35 = 90` prop
                        // at 100% overheal) centered symmetrically via `-adj / 2`.
                        let boost_max = (max_buffed - max_hp as f32).max(1.0);
                        let frac = ((hp - max_hp) as f32 / boost_max).clamp(0.0, 1.0);
                        let adj = (frac * pos_adj_px as f32).round() as i32;
                        let half = adj / 2;
                        bi.bounds_override = Some([ox - half, oy - half, ow + adj, oh + adj]);
                    }
                    self.anim.evaluate_event_at(
                        "HudHealthBonusPulse",
                        cur_time as f32,
                        &self.scheme,
                        &self.health_base_colors,
                        &mut self.scratch_anim,
                    );
                } else if (hp as f32) < (max_hp as f32 * warn_frac) {
                    bi.visible = true;
                    bi.draw_color = warn_col;
                    if let Some([ox, oy, ow, oh]) = orig_b {
                        let thresh = (max_hp as f32 * warn_frac).max(1.0);
                        let frac = ((thresh - hp as f32) / thresh).clamp(0.0, 1.0);
                        let adj = (frac * pos_adj_px as f32).round() as i32;
                        let half = adj / 2;
                        bi.bounds_override = Some([ox - half, oy - half, ow + adj, oh + adj]);
                    }
                    self.anim.evaluate_event_at(
                        "HudHealthDyingPulse",
                        cur_time as f32,
                        &self.scheme,
                        &self.health_base_colors,
                        &mut self.scratch_anim,
                    );
                } else {
                    bi.visible = false;
                    bi.bounds_override = orig_b;
                }
            }
        }

        self.player_status_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &self.vars_health,
        );
        self.player_status_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &self.vars_health,
            &self.scratch_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_weapon_ammo(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        sampled: &SampledFrame,
        cur_time: f64,
    ) {
        let ph = sampled.pov_hud;
        // Exact Valve `CTFHudWeaponAmmo::ShouldDraw()` (`tf_hud_ammostatus.cpp:113-162`)
        if (ph.weapon_hud_flags & (WEAPON_HUD_MEDIGUN | WEAPON_HUD_MELEE)) != 0 {
            return;
        }
        if ph.active_ammo_type == 3 {
            // Metal primary ammo (Wrench / PDA) -> shown in HudAccount, not HudWeaponAmmo!
            return;
        }
        let has_clip = pov.clip1 >= 0;
        let has_reserve = ph.reserve_ammo >= 0;
        if !has_clip && !has_reserve {
            return;
        }

        let (show_clip, show_res, show_noclip) = if has_clip {
            set_i32_var(&mut self.vars_ammo, "ammo", pov.clip1 as i32);
            set_i32_var(&mut self.vars_ammo, "ammoinreserve", ph.reserve_ammo.max(0) as i32);
            (true, has_reserve, false)
        } else {
            set_i32_var(&mut self.vars_ammo, "ammo", ph.reserve_ammo as i32);
            (false, false, true)
        };

        let set_vis = |root: &mut VPanelNode, name: &str, v: bool| {
            if let Some(c) = root.find_child_mut(name) {
                if c.enabled {
                    c.visible = v;
                }
            }
        };
        set_vis(&mut self.ammo_root, "AmmoInClip", show_clip);
        set_vis(&mut self.ammo_root, "AmmoInClipShadow", show_clip);
        set_vis(&mut self.ammo_root, "AmmoInReserve", show_res);
        set_vis(&mut self.ammo_root, "AmmoInReserveShadow", show_res);
        set_vis(&mut self.ammo_root, "AmmoNoClip", show_noclip);
        set_vis(&mut self.ammo_root, "AmmoNoClipShadow", show_noclip);

        if let Some(bg) = self.ammo_root.find_child_mut("HudWeaponAmmoBG") {
            bg.active_team = pov.team;
        }

        let low_ammo = if has_clip {
            pov.clip1 == 0 && ph.reserve_ammo <= 6
        } else {
            ph.reserve_ammo <= 10
        };
        self.scratch_anim.clear();
        if let Some(li) = self.ammo_root.find_child_mut("HudWeaponLowAmmoImage") {
            li.visible = low_ammo && li.enabled;
            li.draw_color = VguiColor::rgba(255, 0, 0, 255);
        }
        if low_ammo {
            self.anim.evaluate_event_at(
                "HudLowAmmoPulse",
                cur_time as f32,
                &self.scheme,
                &self.ammo_base_colors,
                &mut self.scratch_anim,
            );
        }

        self.ammo_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &self.vars_ammo,
        );
        self.ammo_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &self.vars_ammo,
            &self.scratch_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_medic_charge(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        sampled: &SampledFrame,
        cur_time: f64,
    ) {
        let pct = pov.uber_pct.min(100);
        let is_vacc = (sampled.pov_hud.weapon_hud_flags & WEAPON_HUD_VACCINATOR) != 0;
        set_i32_var(&mut self.vars_medic, "charge", pct as i32);
        set_i32_var(&mut self.vars_medic, "charge_count", (pct / 25) as i32);

        if let Some(bg) = self.medic_charge_root.find_child_mut("Background") {
            bg.active_team = pov.team;
        }
        if let Some(cl) = self.medic_charge_root.find_child_mut("ChargeLabel") {
            cl.visible = !is_vacc;
        }
        if let Some(icl) = self.medic_charge_root.find_child_mut("IndividualChargesLabel") {
            icl.visible = is_vacc;
        }
        if let Some(cm) = self.medic_charge_root.find_child_mut("ChargeMeter") {
            cm.visible = !is_vacc;
            cm.progress = pct as f32 / 100.0;
        }
        const CHARGE_METERS: [&str; 4] = [
            "ChargeMeter1",
            "ChargeMeter2",
            "ChargeMeter3",
            "ChargeMeter4",
        ];
        for (idx, name) in CHARGE_METERS.iter().enumerate() {
            if let Some(cm) = self.medic_charge_root.find_child_mut(name) {
                cm.visible = is_vacc;
                let lo = idx as f32 * 25.0;
                cm.progress = ((pct as f32 - lo) / 25.0).clamp(0.0, 1.0);
            }
        }
        if let Some(ri) = self.medic_charge_root.find_child_mut("ResistIcon") {
            ri.visible = is_vacc;
        }

        self.scratch_anim.clear();
        if pct >= 100 {
            self.anim.evaluate_event_at(
                "HudMedicCharged",
                cur_time as f32,
                &self.scheme,
                &self.medic_base_colors,
                &mut self.scratch_anim,
            );
        }

        self.medic_charge_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &self.vars_medic,
        );
        self.medic_charge_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &self.vars_medic,
            &self.scratch_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_engineer_metal(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        sampled: &SampledFrame,
    ) {
        let mut vars = HashMap::with_capacity(1);
        vars.insert("metal".to_owned(), format!("{}", sampled.pov_hud.metal));
        if let Some(bg) = self.account_root.find_child_mut("AccountBG") {
            bg.active_team = pov.team;
        }
        let empty_anim = HashMap::new();
        self.account_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &vars,
        );
        self.account_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_engineer_buildings(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        sampled: &SampledFrame,
        cur_time: f64,
    ) {
        let empty_vars = HashMap::new();
        let empty_anim = HashMap::new();
        self.eng_buildings_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &empty_vars,
        );
        let root_x = self.eng_buildings_root.abs_x;
        let root_y = self.eng_buildings_root.abs_y;
        let start_x = root_x + VguiScheme::proportional_scale(vh, 9);
        let mut cur_y = root_y + VguiScheme::proportional_scale(vh, 9);

        let buildings = sampled.pov_hud.buildings;
        for slot in 0..4usize {
            let b = buildings[slot];
            let panel = &mut self.eng_building_panels[slot];
            let is_tall = slot == 0; // Sentry uses tall background
            let bg_key = if !b.active {
                if is_tall {
                    "obj_status_background_tall_disabled"
                } else {
                    "obj_status_background_disabled"
                }
            } else if pov.team == 2 {
                if is_tall {
                    "obj_status_background_tall_red"
                } else {
                    "obj_status_background_red"
                }
            } else if is_tall {
                "obj_status_background_tall_blue"
            } else {
                "obj_status_background_blue"
            };
            if let Some(bg) = panel.find_child_mut("Background") {
                apply_icon_key(bg, bg_key, &self.mod_textures);
            }
            if let Some(nb) = panel.find_child_mut("NotBuiltPanel") {
                nb.visible = !b.active;
            }
            if let Some(bp) = panel.find_child_mut("BuiltPanel") {
                bp.visible = b.active;
                if b.active {
                    let lvl = b.upgrade_level.clamp(1, 3);
                    for u in 1..=3u8 {
                        if let Some(ui) = bp.find_child_mut(&format!("Icon_Upgrade_{u}")) {
                            ui.visible = lvl == u;
                        }
                    }
                    if let Some(hb) = bp.find_child_mut("Health") {
                        let mhp = b.max_health.max(1) as f32;
                        hb.progress = (b.health.max(0) as f32 / mhp).clamp(0.0, 1.0);
                    }
                    if let Some(si) = bp.find_child_mut("SapperIcon") {
                        si.visible = b.has_sapper;
                    }
                    if let Some(at) = bp.find_child_mut("AlertTray") {
                        at.visible = b.has_sapper;
                    }
                    if let Some(bldg) = bp.find_child_mut("BuildingPanel") {
                        bldg.visible = b.is_building;
                        if let Some(prog) = bldg.find_child_mut("BuildingProgress") {
                            prog.progress = b.constructed.clamp(0.0, 1.0);
                        }
                    }
                    if let Some(run) = bp.find_child_mut("RunningPanel") {
                        run.visible = !b.is_building;
                        if slot == 0 {
                            // Sentry: shells, rockets (lvl 3), kills
                            if let Some(sh) = run.find_child_mut("Shells") {
                                let max_sh = match lvl {
                                    1 => 150.0,
                                    _ => 200.0,
                                };
                                sh.progress = (b.ammo_shells as f32 / max_sh).clamp(0.0, 1.0);
                            }
                            let has_rockets = lvl >= 3;
                            if let Some(ri) = run.find_child_mut("RocketIcon") {
                                ri.visible = has_rockets;
                            }
                            if let Some(rk) = run.find_child_mut("Rockets") {
                                rk.visible = has_rockets;
                                rk.progress = (b.ammo_rockets as f32 / 20.0).clamp(0.0, 1.0);
                            }
                            if let Some(ui) = run.find_child_mut("UpgradeIcon") {
                                ui.visible = !has_rockets;
                            }
                            if let Some(ug) = run.find_child_mut("Upgrade") {
                                ug.visible = !has_rockets;
                                ug.progress = 0.0;
                            }
                        } else if slot == 1 {
                            // Dispenser: ammo metal bar (0..400)
                            if let Some(am) = run.find_child_mut("Ammo") {
                                am.progress = (b.disp_metal as f32 / 400.0).clamp(0.0, 1.0);
                            }
                            if let Some(ui) = run.find_child_mut("UpgradeIcon") {
                                ui.visible = lvl < 3;
                            }
                            if let Some(ug) = run.find_child_mut("Upgrade") {
                                ug.visible = lvl < 3;
                                ug.progress = 0.0;
                            }
                        } else if slot == 2 {
                            // Teleporter entrance: recharge vs times used
                            let charging = b.tele_recharge_time > cur_time as f32;
                            if let Some(cp) = run.find_child_mut("ChargingPanel") {
                                cp.visible = charging;
                                if charging {
                                    let max_cd = match lvl {
                                        1 => 10.0,
                                        2 => 5.0,
                                        _ => 3.0,
                                    };
                                    let rem = (b.tele_recharge_time - cur_time as f32).clamp(0.0, max_cd);
                                    if let Some(rc) = cp.find_child_mut("Recharge") {
                                        rc.progress = (1.0 - rem / max_cd).clamp(0.0, 1.0);
                                    }
                                }
                            }
                            if let Some(fp) = run.find_child_mut("FullyChargedPanel") {
                                fp.visible = !charging;
                            }
                            if let Some(ui) = run.find_child_mut("UpgradeIcon") {
                                ui.visible = lvl < 3;
                            }
                            if let Some(ug) = run.find_child_mut("Upgrade") {
                                ug.visible = lvl < 3;
                                ug.progress = 0.0;
                            }
                        } else {
                            // Teleporter exit
                            if let Some(ui) = run.find_child_mut("UpgradeIcon") {
                                ui.visible = lvl < 3;
                            }
                            if let Some(ug) = run.find_child_mut("Upgrade") {
                                ug.visible = lvl < 3;
                                ug.progress = 0.0;
                            }
                        }
                    }
                }
            }
            if slot == 0 {
                let lvl = if b.active { b.upgrade_level.clamp(1, 3) } else { 1 };
                for u in 1..=3u8 {
                    if let Some(ic) = panel.find_child_mut(&format!("Icon_Sentry_{u}")) {
                        ic.visible = lvl == u;
                    }
                }
            }

            let mut vars = HashMap::with_capacity(2);
            vars.insert("numkills".to_owned(), format!("{}", b.kills));
            vars.insert("numassists".to_owned(), "0".to_owned());
            vars.insert("timesused".to_owned(), format!("{}", b.tele_times_used));

            panel.bounds_override = None;
            panel.solve_tree(
                0,
                0,
                vw,
                vh,
                vw,
                vh,
                &self.scheme,
                &mut self.surface,
                &self.localize,
                &vars,
            );
            let pw = panel.wide;
            let ph = panel.tall;
            panel.bounds_override = Some([start_x, cur_y, pw, ph]);
            panel.solve_tree(
                0,
                0,
                vw,
                vh,
                vw,
                vh,
                &self.scheme,
                &mut self.surface,
                &self.localize,
                &vars,
            );
            panel.paint_tree(
                &self.fs,
                &self.scheme,
                &self.localize,
                &vars,
                &empty_anim,
                &mut self.surface,
                255,
                false,
            );
            cur_y += ph;
        }
    }

    fn paint_disguise_status(
        &mut self,
        vw: i32,
        vh: i32,
        timeline: &DemoTimeline,
        sampled: &SampledFrame,
    ) {
        let ph = sampled.pov_hud;
        let d_cls = ph.disguise_class;
        let d_team = ph.disguise_team;
        let d_name = timeline
            .player_names
            .get(ph.disguise_target as usize)
            .map(|s| s.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| sanitize_display_name(s).into_owned())
            .unwrap_or_else(|| class_display_name(d_cls).to_owned());
        let d_hp = if ph.disguise_health > 0 {
            ph.disguise_health
        } else {
            class_base_hp(d_cls)
        };
        let d_max_hp = class_base_hp(d_cls).max(1);

        let mut vars = HashMap::with_capacity(3);
        vars.insert("disguisename".to_owned(), d_name);
        vars.insert("weaponname".to_owned(), class_primary_weapon_name(d_cls).to_owned());
        vars.insert("health".to_owned(), format!("{d_hp}"));

        if let Some(bg) = self.disguise_status_root.find_child_mut("DisguiseStatusBG") {
            bg.active_team = d_team;
        }
        let empty_anim = HashMap::new();
        self.disguise_status_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &vars,
        );
        self.disguise_status_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );

        // Paint SpectatorGUIHealth at its child slot inside DisguiseStatus
        if let Some(slot) = self.disguise_status_root.find_child("SpectatorGUIHealth") {
            let (hx, hy, hw, hh) = (slot.abs_x, slot.abs_y, slot.wide, slot.tall);
            if let Some(hi) = self
                .disguise_health_root
                .find_child_mut("PlayerStatusHealthImage")
            {
                hi.progress = (d_hp as f32 / d_max_hp as f32).clamp(0.0, 1.0);
            }
            if let Some(bi) = self
                .disguise_health_root
                .find_child_mut("PlayerStatusHealthBonusImage")
            {
                bi.visible = d_hp > d_max_hp;
            }
            self.disguise_health_root.solve_tree(
                hx,
                hy,
                hw,
                hh,
                vw,
                vh,
                &self.scheme,
                &mut self.surface,
                &self.localize,
                &vars,
            );
            self.disguise_health_root.paint_tree(
                &self.fs,
                &self.scheme,
                &self.localize,
                &vars,
                &empty_anim,
                &mut self.surface,
                255,
                false,
            );
        }
    }

    fn paint_demoman_pipes(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        sampled: &SampledFrame,
    ) {
        let pipes = sampled.pov_hud.active_pipes;
        let has_sl = sampled.pov_hud.has_pipebomb_launcher
            || (sampled.pov_hud.weapon_hud_flags & WEAPON_HUD_PIPEBOMB) != 0
            || pipes > 0;
        let has_shield = sampled.pov_hud.has_demoman_shield && !has_sl;
        if !has_sl && !has_shield {
            return;
        }
        let mut vars = HashMap::with_capacity(1);
        vars.insert("activepipes".to_owned(), format!("{pipes}"));
        if let Some(bg) = self.demoman_pipes_root.find_child_mut("background") {
            bg.active_team = pov.team;
        }
        // Exact Valve `CHudDemomanPipes::OnTick` (`tf_hud_demomanpipes.cpp:146-195`):
        // hide `ChargeMeter` & `ChargeLabel` unless a Demoman shield is equipped!
        if let Some(cm) = self.demoman_pipes_root.find_child_mut("ChargeMeter") {
            cm.visible = has_shield;
            if has_shield {
                let frac = sampled.pov_hud.effect_meter_pct as f32 / 100.0;
                cm.progress = frac.clamp(0.0, 1.0);
                cm.fgcolor = if (pov.cond & (1 << 17)) != 0 {
                    // TF_COND_SHIELD_CHARGE
                    if frac <= 0.33 {
                        VguiColor::rgba(255, 0, 0, 255)
                    } else if frac <= 0.75 {
                        VguiColor::rgba(255, 178, 0, 255)
                    } else {
                        VguiColor::rgba(153, 255, 153, 255)
                    }
                } else {
                    VguiColor::WHITE
                };
            }
        }
        if let Some(cl) = self.demoman_pipes_root.find_child_mut("ChargeLabel") {
            cl.visible = has_shield && cl.enabled;
        }
        if let Some(pp) = self.demoman_pipes_root.find_child_mut("PipesPresentPanel") {
            pp.visible = !has_shield && pipes > 0;
        }
        if let Some(np) = self.demoman_pipes_root.find_child_mut("NoPipesPresentPanel") {
            np.visible = !has_shield && pipes == 0;
        }
        let empty_anim = HashMap::new();
        self.demoman_pipes_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &vars,
        );
        self.demoman_pipes_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_killstreak_meter(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        sampled: &SampledFrame,
    ) {
        let mut vars = HashMap::with_capacity(1);
        vars.insert(
            "progresscount".to_owned(),
            format!("{}", sampled.pov_hud.killstreak_count),
        );
        if let Some(bg) = self.killstreak_meter_root.find_child_mut("ItemEffectMeterBG") {
            bg.active_team = pov.team;
        }
        let empty_anim = HashMap::new();
        self.killstreak_meter_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &vars,
        );
        self.killstreak_meter_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_charge_bar(&mut self, vw: i32, vh: i32, charge_pct: u8) {
        let empty_vars = HashMap::new();
        let empty_anim = HashMap::new();
        if let Some(bar) = self.demoman_charge_root.find_child_mut("ChargeMeter") {
            bar.progress = charge_pct as f32 / 100.0;
        }
        self.demoman_charge_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &empty_vars,
        );
        self.demoman_charge_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &empty_vars,
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_item_effect_meter(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        sampled: &SampledFrame,
    ) {
        let (show, frac, label) = if pov.class_id == 8 {
            (true, sampled.pov_hud.cloak_pct as f32 / 100.0, "#TF_CLOAK")
        } else if sampled.pov_hud.effect_meter_pct > 0
            && sampled.pov_hud.effect_meter_pct < 100
            && matches!(pov.class_id, 1 | 3 | 4 | 7)
        {
            let lbl = match pov.class_id {
                1 => "#TF_ENERGYDRINK",
                3 => "#TF_Rage",
                4 => "#TF_CHARGE",
                7 => "#TF_PYRO_RAGE",
                _ => "#TF_BALL",
            };
            (true, sampled.pov_hud.effect_meter_pct as f32 / 100.0, lbl)
        } else {
            (false, 0.0, "")
        };
        if !show {
            return;
        }
        if let Some(bg) = self.item_effect_meter_root.find_child_mut("ItemEffectMeterBG") {
            bg.active_team = pov.team;
        }
        if let Some(lbl) = self
            .item_effect_meter_root
            .find_child_mut("ItemEffectMeterLabel")
        {
            lbl.label_text = label.to_owned();
        }
        if let Some(bar) = self.item_effect_meter_root.find_child_mut("ItemEffectMeter") {
            bar.progress = frac.clamp(0.0, 1.0);
        }
        let empty_vars = HashMap::new();
        let empty_anim = HashMap::new();
        self.item_effect_meter_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &empty_vars,
        );
        self.item_effect_meter_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &empty_vars,
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_static_damage_account(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        tl: &DemoTimeline,
        cur_tick: f64,
    ) {
        if self.damage_account_root.children.is_empty() {
            return;
        }
        // Find the most recent POV damage dealt event (within last 6s) for custom HUDs like `technohud`!
        let tick_dt = tl.tick_interval.max(0.001) as f64;
        let min_t = (cur_tick - 6.0 / tick_dt).floor() as i32;
        let max_t = cur_tick.floor() as i32;
        let start = tl.damage_numbers.partition_point(|e| e.tick < min_t);
        let mut last_dmg: Option<i16> = None;
        for ev in &tl.damage_numbers[start..] {
            if ev.tick > max_t {
                break;
            }
            if ev.attacker_entity == pov.entity_id
                && ev.damage > 0
                && matches!(ev.kind(), CombatTextKind::Damage | CombatTextKind::BuildingDamage)
            {
                last_dmg = Some(ev.damage);
            }
        }
        let Some(dmg) = last_dmg else {
            return;
        };
        let mut vars = HashMap::with_capacity(1);
        vars.insert("metal".to_owned(), format!("-{dmg}"));
        let empty_anim = HashMap::new();
        self.damage_account_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &vars,
        );
        self.damage_account_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_spectator_xray_labels(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        input: &HudRenderInput<'_>,
    ) {
        let vp_min = [0.0f32, 0.0];
        let vp_size = [vw as f32, vh as f32];
        // Exact Valve `CTFHudSpectatorExtras::Paint` (`tf_hud_spectator_extras.h:47`, `.cpp:365-415`):
        // `"SpectatorVerySmall"` font, fixed-pixel `70x6` health bar at `(iX - 35, iY - 10)` with
        // background `(127, 127, 127, 255)`, name at `iY - 35`, and `GetTeamGlowColor()` RGB!
        let name_font = self.scheme.resolve_font("SpectatorVerySmall", vh, true);
        let team_col = if pov.team == 3 {
            VguiColor::rgba(125, 168, 196, 255) // 0.49, 0.66, 0.77
        } else {
            VguiColor::rgba(189, 59, 59, 255) // 0.74, 0.23, 0.23
        };
        let bg_bar_col = VguiColor::rgba(127, 127, 127, 255);
        let bar_w = 70.0f32;
        let bar_h = 6.0f32;
        let bar_off_y = 10.0f32;
        let name_off_y = 35.0f32;

        let obs_target = if !pov.is_alive() {
            input.sampled.pov_obs_target
        } else {
            0
        };

        // 1. Alive teammates (skip self & currently spectated player)
        for p in &input.sampled.players {
            if !p.is_alive()
                || p.entity_id == pov.entity_id
                || p.entity_id == obs_target
                || p.team != pov.team
            {
                continue;
            }
            let world_pt = [p.origin[0], p.origin[1], p.origin[2] + 82.0];
            let Some([sx, sy]) =
                crate::math::project_world_to_screen(input.view_proj, world_pt, vp_min, vp_size)
            else {
                continue;
            };
            if sx < -40.0 || sx > vw as f32 + 40.0 || sy < -20.0 || sy > vh as f32 + 20.0 {
                continue;
            }
            let name = input
                .timeline
                .player_names
                .get(p.entity_id as usize)
                .map(|s| s.as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("Player");
            let max_hp = input
                .sampled
                .match_hud
                .and_then(|mh| mh.pr_max_health.get(p.entity_id as usize).copied())
                .filter(|&m| m > 0)
                .unwrap_or_else(|| class_base_hp(p.class_id)) as f32;
            let frac = (p.health.max(0) as f32 / max_hp.max(1.0)).clamp(0.0, 1.0);

            let (tw, _) = self.surface.fonts.measure_text(&name_font, name);
            let tx = (sx - tw * 0.5).round();
            let ty = (sy - name_off_y).round();
            self.surface.draw_text(&name_font, tx, ty, name, team_col);

            let bx = (sx - bar_w * 0.5).round();
            let by = (sy - bar_off_y).round();
            self.surface.draw_filled_rect(bx, by, bar_w, bar_h, bg_bar_col);
            self.surface
                .draw_filled_rect(bx, by, (bar_w * frac).round(), bar_h, team_col);
        }

        // 2. Friendly Engineer buildings (Sentry, Dispenser, Teleporter)
        for dp in &input.sampled.dynamic_props {
            if dp.team != pov.team || dp.obj_kind < 1 || dp.obj_kind > 3 {
                continue;
            }
            let z_off = match dp.obj_kind {
                3 => 30.0, // Teleporter
                2 => 70.0, // Dispenser
                _ => match dp.upgrade_level {
                    1 => 50.0,
                    2 => 65.0,
                    _ => 80.0,
                },
            };
            let world_pt = [dp.origin[0], dp.origin[1], dp.origin[2] + z_off];
            let Some([sx, sy]) =
                crate::math::project_world_to_screen(input.view_proj, world_pt, vp_min, vp_size)
            else {
                continue;
            };
            if sx < -40.0 || sx > vw as f32 + 40.0 || sy < -20.0 || sy > vh as f32 + 20.0 {
                continue;
            }
            let kind_name = match dp.obj_kind {
                1 => "Sentry Gun",
                2 => "Dispenser",
                _ => {
                    if dp.obj_mode == 1 {
                        "Teleporter Exit"
                    } else {
                        "Teleporter Entrance"
                    }
                }
            };
            let label = if dp.builder_entity != 0 {
                if let Some(owner) = input
                    .timeline
                    .player_names
                    .get(dp.builder_entity as usize)
                    .filter(|s| !s.is_empty())
                {
                    format!("{owner}'s {kind_name}")
                } else {
                    kind_name.to_owned()
                }
            } else {
                kind_name.to_owned()
            };
            let max_hp = dp.max_health.max(1) as f32;
            let frac = (dp.health.max(0) as f32 / max_hp).clamp(0.0, 1.0);

            let (tw, _) = self.surface.fonts.measure_text(&name_font, &label);
            let tx = (sx - tw * 0.5).round();
            let ty = (sy - name_off_y).round();
            self.surface.draw_text(&name_font, tx, ty, &label, team_col);

            let bx = (sx - bar_w * 0.5).round();
            let by = (sy - bar_off_y).round();
            self.surface.draw_filled_rect(bx, by, bar_w, bar_h, bg_bar_col);
            self.surface
                .draw_filled_rect(bx, by, (bar_w * frac).round(), bar_h, team_col);
        }
    }

    fn paint_world_damage_numbers(&mut self, vw: i32, vh: i32, input: &HudRenderInput<'_>) {
        let tl = input.timeline;
        if tl.damage_numbers.is_empty() {
            return;
        }
        let lifetime = self.damage_account_cfg.delta_lifetime;
        const RISE_WORLD_Z: f32 = 32.0;

        let tick_dt = tl.tick_interval.max(0.001) as f64;
        let cur_time = input.cur_tick * tick_dt;
        let batch_window = if input.batch_damage_numbers {
            input.damage_batch_window.clamp(0.1, 2.0)
        } else {
            0.0
        };
        let lookback = if batch_window > 0.0 {
            lifetime as f64 + 4.0
        } else {
            lifetime as f64 + 0.05
        };
        let min_t = (input.cur_tick - lookback / tick_dt).floor() as i32;
        let max_t = input.cur_tick.floor() as i32;
        let start = tl.damage_numbers.partition_point(|e| e.tick < min_t);
        if start >= tl.damage_numbers.len() || tl.damage_numbers[start].tick > max_t {
            return;
        }

        let pov_player = input.sampled.players.iter().find(|p| p.is_pov()).copied();
        let (filter_owner, heal_target, viewer_origin, strict_alive) = if input.is_pov_camera {
            if let Some(pov) = pov_player {
                if !pov.is_alive() {
                    return;
                }
                let ht = if pov.class_id == 5 {
                    input
                        .sampled
                        .medibeams
                        .iter()
                        .find(|b| b.healer_entity == pov.entity_id)
                        .map(|b| b.target_entity)
                } else {
                    None
                };
                (Some(pov.entity_id), ht, pov.origin, true)
            } else {
                (None, None, input.sampled.pov_origin, false)
            }
        } else {
            (None, None, input.cam_pos, false)
        };

        let tl_ptr = (tl as *const DemoTimeline) as usize;
        if self.damage_los_tl_ptr != tl_ptr || self.damage_los_cache.len() != tl.damage_numbers.len()
        {
            self.damage_los_tl_ptr = tl_ptr;
            self.damage_los_cache.clear();
            self.damage_los_cache.resize(tl.damage_numbers.len(), 0);
        }

        #[derive(Clone, Copy)]
        struct Item {
            spawn_time: f64,
            victim_entity: u16,
            victim_origin: [f32; 3],
            victim_scale: f32,
            damage: i32,
            is_large: bool,
            kind: CombatTextKind,
        }

        let mut items: Vec<Item> = Vec::with_capacity(16);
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
                    if ev.attacker_entity != owner && heal_target != Some(ev.attacker_entity) {
                        continue;
                    }
                } else if ev.attacker_entity != owner {
                    continue;
                }
            }
            if is_dmg && ev.victim_stealthed() && strict_alive {
                continue;
            }
            if is_dmg {
                if let Some(tree) = input.bsp_tree {
                    let vis = if input.is_pov_camera && !tl.ticks.is_empty() {
                        let abs_idx = start + rel_i;
                        let cached = self.damage_los_cache[abs_idx];
                        if cached != 0 {
                            cached == 1
                        } else {
                            let ti = tl.ticks.partition_point(|t| t.tick < ev.tick);
                            let eye = tl
                                .ticks
                                .get(ti)
                                .or_else(|| tl.ticks.last())
                                .filter(|r| r.pov_origin != [0.0; 3])
                                .map(|r| r.pov_origin)
                                .unwrap_or(input.cam_pos);
                            let ok = tree.trace_brush_los(ev.victim_center, eye);
                            self.damage_los_cache[abs_idx] = if ok { 1 } else { 2 };
                            ok
                        }
                    } else {
                        tree.trace_brush_los(ev.victim_center, input.cam_pos)
                    };
                    if !vis {
                        continue;
                    }
                }
            }
            let spawn_time = ev.tick as f64 * tick_dt;
            if spawn_time > cur_time {
                continue;
            }
            items.push(Item {
                spawn_time,
                victim_entity: ev.victim_entity,
                victim_origin: ev.victim_origin,
                victim_scale: ev.victim_scale,
                damage: ev.damage as i32,
                is_large: ev.is_large(),
                kind: ev.kind(),
            });
        }

        if batch_window > 0.0 && items.len() >= 2 {
            let mut i = items.len() - 1;
            while i > 0 {
                let c_dmg = matches!(items[i].kind, CombatTextKind::Damage | CombatTextKind::BuildingDamage);
                let p_dmg = matches!(items[i - 1].kind, CombatTextKind::Damage | CombatTextKind::BuildingDamage);
                if c_dmg
                    && p_dmg
                    && items[i].victim_entity == items[i - 1].victim_entity
                    && (items[i].spawn_time - items[i - 1].spawn_time) as f32 <= batch_window
                {
                    items[i].damage = items[i].damage.saturating_add(items[i - 1].damage);
                    items.remove(i - 1);
                }
                i = i.saturating_sub(1);
            }
        }

        items.retain(|it| {
            let age = (cur_time - it.spawn_time) as f32;
            age >= 0.0 && age < lifetime
        });
        if items.is_empty() {
            return;
        }
        self.has_active_damage_numbers = true;

        let small_font = self
            .scheme
            .resolve_font(&self.damage_account_cfg.delta_item_font, vh, true);
        let big_font = self
            .scheme
            .resolve_font(&self.damage_account_cfg.delta_item_font_big, vh, true);
        let neg_col = if let Some([r, g, b]) = input.damage_text_rgb_override {
            VguiColor::rgba(r, g, b, 255)
        } else {
            self.damage_account_cfg.negative_color
        };
        let pos_col = self.damage_account_cfg.positive_color;

        for item in &items {
            let age = (cur_time - item.spawn_time) as f32;
            let frac = (age / lifetime).clamp(0.0, 1.0);
            let dx = item.victim_origin[0] - viewer_origin[0];
            let dy = item.victim_origin[1] - viewer_origin[1];
            let dz = item.victim_origin[2] - viewer_origin[2];
            let dist_sq = dx * dx + dy * dy + dz * dz;
            let h_ofs = (1.0 + (dist_sq / (200.0 * 200.0)).clamp(0.0, 1.0) * 15.0).floor();
            let base_z = match item.kind {
                CombatTextKind::BuildingHealing => item.victim_origin[2] + 64.0 + h_ofs,
                _ => item.victim_origin[2] + 82.0 * item.victim_scale + h_ofs,
            };
            let world_pos = [
                item.victim_origin[0].trunc(),
                item.victim_origin[1].trunc(),
                base_z.trunc() + frac * RISE_WORLD_Z,
            ];
            let Some([sx, sy]) = project_world_to_screen(
                input.view_proj,
                world_pos,
                [0.0, 0.0],
                [vw as f32, vh as f32],
            ) else {
                continue;
            };
            if sx < -120.0 || sx > vw as f32 + 120.0 || sy < -90.0 || sy > vh as f32 + 90.0 {
                continue;
            }
            let alpha = if frac <= 0.5 {
                255u8
            } else {
                ((1.0 - (frac - 0.5) / 0.5).clamp(0.0, 1.0) * 255.0).round() as u8
            };
            if alpha == 0 {
                continue;
            }
            let is_heal = matches!(item.kind, CombatTextKind::Healing | CombatTextKind::BuildingHealing);
            let mut num_buf = [0u8; 16];
            let txt = fmt_signed_i32_stack(
                &mut num_buf,
                if is_heal { b'+' } else { b'-' },
                item.damage,
            );
            let fspec = if item.is_large { &big_font } else { &small_font };
            let col = if is_heal { pos_col } else { neg_col }.with_alpha(alpha);
            let (tw, _) = self.surface.fonts.measure_text(fspec, txt);
            let tx = (sx - tw * 0.5).round();
            let ty = sy.round();
            self.surface.draw_text(fspec, tx, ty, txt, col);
        }
    }

    /// Shared Valve `CTargetID::PerformLayout` (`tf_hud_target_id.cpp:596-653`) renderer used by
    /// `CMainTargetID`, `CSecondaryTargetID`, and `CSpectatorTargetID` so all three share exact
    /// team-colored translucent backgrounds, `SpectatorGUIHealth`-offset text, `TanLight` color,
    /// killstreak chevron+count, and scaled pulsing health bonus overlay.
    #[allow(clippy::too_many_arguments)]
    fn paint_target_id_panel(
        &mut self,
        which: u8, // 0 = Main, 1 = Secondary, 2 = Spectator
        vw: i32,
        vh: i32,
        tp: PlayerSnapshot,
        name_text: String,
        mut data_str: String,
        max_hp: i16,
        killstreak: u16,
        cur_time: f64,
    ) {
        let max_hp = max_hp as i32;
        let mut show_ks_icon = false;
        if data_str.is_empty() && killstreak > 0 {
            data_str = format!("{killstreak}");
            show_ks_icon = true;
        }

        let mut vars = HashMap::with_capacity(4);
        vars.insert("targetname".to_owned(), name_text);
        vars.insert("targetdata".to_owned(), data_str);
        vars.insert("health".to_owned(), format!("{}", tp.health.max(0)));

        // 1. Solve `SpectatorGUIHealth` once unpinned to obtain its canonical `(x, w)` and cache
        //    `PlayerStatusHealthBonusImage` base bounds for exact `HealthBonusPosAdj` scaling.
        if self.target_id_health_bonus_orig_bounds.is_none() {
            if let Some(bi) = self
                .target_id_health_root
                .find_child_mut("PlayerStatusHealthBonusImage")
            {
                bi.bounds_override = None;
            }
            self.target_id_health_root.solve_tree(
                0,
                0,
                vw,
                vh,
                vw,
                vh,
                &self.scheme,
                &mut self.surface,
                &self.localize,
                &vars,
            );
            if let Some(bi) = self
                .target_id_health_root
                .find_child("PlayerStatusHealthBonusImage")
            {
                self.target_id_health_bonus_orig_bounds =
                    Some([bi.rel_x, bi.rel_y, bi.wide, bi.tall]);
            }
        }
        let health_x = self.target_id_health_root.rel_x;
        let health_w = self
            .target_id_health_root
            .wide
            .max(VguiScheme::proportional_scale(vh, 32));
        let health_right = health_x + health_w;

        // 2. Update `SpectatorGUIHealth` fill, low-health warning, and scaled pulsing bonus cross!
        let hp = tp.health.max(0) as i32;
        let max_buffed = ((max_hp as f32 * 1.5) / 5.0).floor() * 5.0;
        let warn_frac = self.health_death_warning;
        let warn_col = self.health_death_warning_color;
        let pos_adj_px = VguiScheme::proportional_scale(vh, self.target_id_health_bonus_pos_adj);
        let orig_b = self.target_id_health_bonus_orig_bounds;
        let mut health_anim_ov: HashMap<String, PanelAnimOverride> = HashMap::new();

        if let Some(hi) = self
            .target_id_health_root
            .find_child_mut("PlayerStatusHealthImage")
        {
            hi.progress = (hp as f32 / max_hp.max(1) as f32).clamp(0.0, 1.0);
            hi.fgcolor = if (hp as f32) < (max_hp as f32 * warn_frac) {
                warn_col
            } else {
                VguiColor::WHITE
            };
        }
        if let Some(bi) = self
            .target_id_health_root
            .find_child_mut("PlayerStatusHealthBonusImage")
        {
            if hp > max_hp {
                bi.visible = true;
                bi.draw_color = VguiColor::WHITE;
                if let Some([ox, oy, ow, oh]) = orig_b {
                    let boost_max = (max_buffed - max_hp as f32).max(1.0);
                    let frac = ((hp - max_hp) as f32 / boost_max).clamp(0.0, 1.0);
                    let adj = (frac * pos_adj_px as f32).round() as i32;
                    let half = adj / 2;
                    bi.bounds_override = Some([ox - half, oy - half, ow + adj, oh + adj]);
                }
                self.anim.evaluate_event_at(
                    "HudHealthBonusPulse",
                    cur_time as f32,
                    &self.scheme,
                    &self.health_base_colors,
                    &mut health_anim_ov,
                );
            } else if hp > 0 && (hp as f32) < (max_hp as f32 * warn_frac) {
                bi.visible = true;
                bi.draw_color = warn_col;
                if let Some([ox, oy, ow, oh]) = orig_b {
                    let thresh = (max_hp as f32 * warn_frac).max(1.0);
                    let frac = ((thresh - hp as f32) / thresh).clamp(0.0, 1.0);
                    let adj = (frac * pos_adj_px as f32).round() as i32;
                    let half = adj / 2;
                    bi.bounds_override = Some([ox - half, oy - half, ow + adj, oh + adj]);
                }
                self.anim.evaluate_event_at(
                    "HudHealthDyingPulse",
                    cur_time as f32,
                    &self.scheme,
                    &self.health_base_colors,
                    &mut health_anim_ov,
                );
            } else {
                bi.visible = false;
                bi.bounds_override = orig_b;
            }
        }

        // Linear-space equivalent of Valve's default `tf_hud_target_id_alpha = 100`
        // (sRGB gamma blending in DX9 produces ~0.20 effective linear opacity over dark walls).
        const TARGET_ID_BG_ALPHA: u8 = 64;
        let tan_light = self
            .scheme
            .get_color("TanLight", VguiColor::rgba(235, 226, 202, 255));
        let is_spec = which == 2;
        let is_red = tp.team == 2;
        let bg_team = if tp.team == 2 || tp.team == 3 {
            tp.team
        } else {
            1
        };

        let root = match which {
            0 => &mut self.target_id_root,
            1 => &mut self.secondary_target_id_root,
            _ => &mut self.spec_target_id_root,
        };

        // 3. Configure team-colored background & default `TanLight` label foregrounds
        if let Some(bg) = root.find_child_mut("TargetIDBG") {
            bg.visible = !is_spec;
            bg.active_team = bg_team;
            bg.alpha = TARGET_ID_BG_ALPHA;
            bg.bounds_override = None;
        }
        if let Some(bg_b) = root.find_child_mut("TargetIDBG_Spec_Blue") {
            bg_b.visible = is_spec && !is_red;
            bg_b.alpha = TARGET_ID_BG_ALPHA;
            bg_b.bounds_override = None;
        }
        if let Some(bg_r) = root.find_child_mut("TargetIDBG_Spec_Red") {
            bg_r.visible = is_spec && is_red;
            bg_r.alpha = TARGET_ID_BG_ALPHA;
            bg_r.bounds_override = None;
        }
        for hide in ["MoveableSubPanel", "AvatarImage", "AmmoIcon"] {
            if let Some(c) = root.find_child_mut(hide) {
                c.visible = false;
            }
        }
        for lname in ["TargetNameLabel", "TargetDataLabel"] {
            if let Some(lbl) = root.find_child_mut(lname) {
                lbl.bounds_override = None;
                if !lbl.fgcolor_explicit {
                    lbl.fgcolor = tan_light;
                }
            }
        }
        if let Some(ks) = root.find_child_mut("KillStreakIcon") {
            ks.visible = show_ks_icon;
            ks.bounds_override = None;
        }

        // 4. Pass 1 solve unpinned to read authentic `.res` label/icon offsets & sizes
        root.bounds_override = None;
        root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &vars,
        );

        // 5. Exact Valve `CTargetID::PerformLayout` (`tf_hud_target_id.cpp:596-653`):
        //    shift `TargetNameLabel` / `TargetDataLabel` / `KillStreakIcon` right by
        //    `m_pTargetHealth->GetWide()` (`32` prop -> `xpos = 8 + 32 = 40` prop in vanilla!)
        //    so text NEVER collides with the health cross!
        let min_x_minmode = health_x + VguiScheme::proportional_scale(vh, 26);
        let shift_x = |base_x: i32| -> i32 {
            if !self.minmode {
                if base_x < health_right {
                    base_x + health_w
                } else {
                    base_x
                }
            } else {
                base_x.max(min_x_minmode)
            }
        };

        let mut name_x = health_right + VguiScheme::proportional_scale(vh, 5);
        let mut name_bounds: Option<[i32; 4]> = None;
        let mut data_bounds: Option<[i32; 4]> = None;
        let mut ks_bounds: Option<[i32; 4]> = None;
        let mut max_right = VguiScheme::proportional_scale(vh, 96);
        let mut max_bottom = root.tall;
        let pad_r = VguiScheme::proportional_scale(vh, 10);
        let pad_b = VguiScheme::proportional_scale(vh, 4);

        if let Some(lbl) = root.find_child("TargetNameLabel") {
            name_x = shift_x(lbl.rel_x);
            let resolved = self.localize.resolve_text(&lbl.label_text, &vars);
            let fspec = self.scheme.resolve_font(&lbl.font_name, vh, true);
            let (tw, th) = self.surface.fonts.measure_text(&fspec, &resolved);
            let tw_i = tw.ceil() as i32;
            let right = name_x + tw_i + pad_r;
            if right > max_right {
                max_right = right;
            }
            let bottom = lbl.rel_y + th.ceil() as i32 + pad_b;
            if bottom > max_bottom {
                max_bottom = bottom;
            }
            name_bounds = Some([name_x, lbl.rel_y, tw_i.max(lbl.wide), lbl.tall]);
        }

        let ks_geom = root
            .find_child("KillStreakIcon")
            .map(|k| (k.rel_y, k.wide, k.tall));

        if let Some(lbl) = root.find_child("TargetDataLabel") {
            let resolved = self.localize.resolve_text(&lbl.label_text, &vars);
            let (dx, dy) = if show_ks_icon {
                if let Some((ky, kw, kh)) = ks_geom {
                    ks_bounds = Some([name_x, ky, kw, kh]);
                    (
                        name_x + kw + VguiScheme::proportional_scale(vh, 3),
                        ky + (kh - lbl.tall) / 2,
                    )
                } else {
                    (shift_x(lbl.rel_x), lbl.rel_y)
                }
            } else {
                (shift_x(lbl.rel_x), lbl.rel_y)
            };
            if !resolved.is_empty() {
                let fspec = self.scheme.resolve_font(&lbl.font_name, vh, true);
                let (tw, th) = self.surface.fonts.measure_text(&fspec, &resolved);
                let tw_i = tw.ceil() as i32;
                let right = dx + tw_i + pad_r;
                if right > max_right {
                    max_right = right;
                }
                let bottom = dy + th.ceil() as i32 + pad_b;
                if bottom > max_bottom {
                    max_bottom = bottom;
                }
                data_bounds = Some([dx, dy, tw_i.max(lbl.wide), lbl.tall]);
            } else {
                data_bounds = Some([dx, dy, lbl.wide, lbl.tall]);
            }
        }

        let snug_w = max_right;
        let centered_x = (vw - snug_w) / 2;
        let orig_y = root.rel_y;
        let orig_h = max_bottom;

        if let Some(b) = name_bounds {
            if let Some(lbl) = root.find_child_mut("TargetNameLabel") {
                lbl.bounds_override = Some(b);
            }
        }
        if let Some(b) = data_bounds {
            if let Some(lbl) = root.find_child_mut("TargetDataLabel") {
                lbl.bounds_override = Some(b);
            }
        }
        if let Some(b) = ks_bounds {
            if let Some(ks) = root.find_child_mut("KillStreakIcon") {
                ks.bounds_override = Some(b);
            }
        }
        for bname in ["TargetIDBG", "TargetIDBG_Spec_Blue", "TargetIDBG_Spec_Red"] {
            if let Some(bg) = root.find_child_mut(bname) {
                if bg.visible {
                    bg.bounds_override = Some([0, 0, snug_w, orig_h]);
                }
            }
        }
        root.bounds_override = Some([centered_x, orig_y, snug_w, orig_h]);

        let empty_anim = HashMap::new();
        root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &vars,
        );
        root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );
        let (tx, ty, tw, th) = (root.abs_x, root.abs_y, root.wide, root.tall);

        // 6. Paint `SpectatorGUIHealth` inside the positioned TargetID container
        self.target_id_health_root.solve_tree(
            tx,
            ty,
            tw,
            th,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &vars,
        );
        self.target_id_health_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &health_anim_ov,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_target_id(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        input: &HudRenderInput<'_>,
        cur_time: f64,
    ) {
        // Prefer active Medic heal patient; otherwise ray-test crosshair against friendly player
        // TF2 hulls (`[-24..24, -24..24, 0..82]`, matching Valve `CMainTargetID::UpdateIDs`).
        let mut target_player: Option<PlayerSnapshot> = None;
        if pov.class_id == 5 && input.sampled.pov_hud.medigun_target != 0 {
            target_player = input
                .sampled
                .players
                .iter()
                .find(|p| p.entity_id == input.sampled.pov_hud.medigun_target && p.is_alive())
                .copied();
        }
        if target_player.is_none() {
            let fwd = source_angles_forward(input.cam_pitch, input.cam_yaw);
            let mut best_t = 2048.0f32;
            for &p in &input.sampled.players {
                if p.entity_id == pov.entity_id || !p.is_alive() || p.team != pov.team {
                    continue;
                }
                // Closest point on crosshair ray to player's vertical torso segment `[z+10..z+74]`
                let dx = p.origin[0] - input.cam_pos[0];
                let dy = p.origin[1] - input.cam_pos[1];
                let dz = (p.origin[2] + 42.0) - input.cam_pos[2];
                let t = dx * fwd[0] + dy * fwd[1] + dz * fwd[2];
                if t < 16.0 || t >= best_t {
                    continue;
                }
                let rx = input.cam_pos[0] + fwd[0] * t;
                let ry = input.cam_pos[1] + fwd[1] * t;
                let rz = input.cam_pos[2] + fwd[2] * t;
                let z_lo = p.origin[2] - 4.0;
                let z_hi = p.origin[2] + if p.is_ducking() { 64.0 } else { 84.0 };
                let horiz_sq = (rx - p.origin[0]).powi(2) + (ry - p.origin[1]).powi(2);
                // Match Valve's `±24 HU` player hull with gentle 1.5° distance tolerance
                let rad = 24.0f32.max(t * 0.026);
                let hit = horiz_sq <= rad * rad && rz >= z_lo && rz <= z_hi;
                if hit {
                    let center = [p.origin[0], p.origin[1], p.origin[2] + 44.0];
                    let los = input
                        .bsp_tree
                        .map_or(true, |tree| tree.trace_brush_los(center, input.cam_pos));
                    if los {
                        best_t = t;
                        target_player = Some(p);
                    }
                }
            }
        }
        let Some(tp) = target_player else {
            return;
        };

        let name = input
            .timeline
            .player_names
            .get(tp.entity_id as usize)
            .map(|s| s.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("Player");
        let data_str = if tp.class_id == 5 {
            format!("ÜberCharge: {}%", tp.uber_pct)
        } else {
            String::new()
        };
        let max_hp = input
            .sampled
            .match_hud
            .and_then(|m| m.pr_max_health.get(tp.entity_id as usize).copied())
            .filter(|&h| h > 0)
            .unwrap_or_else(|| class_base_hp(tp.class_id));
        let ks = input
            .sampled
            .match_hud
            .and_then(|m| m.pr_streaks.get(tp.entity_id as usize).copied())
            .unwrap_or(0);

        self.paint_target_id_panel(
            0,
            vw,
            vh,
            tp,
            sanitize_display_name(name).into_owned(),
            data_str,
            max_hp,
            ks,
            cur_time,
        );
    }

    /// Exact Valve `CSecondaryTargetID` (`tf_hud_target_id.cpp`): displays active Medic healer
    /// (`Healer: <name>` / `ÜberCharge: <pct>% (<Medigun>)`) + Medic health cross!
    fn paint_secondary_target_id(
        &mut self,
        vw: i32,
        vh: i32,
        input: &HudRenderInput<'_>,
        cur_time: f64,
    ) {
        let healer_eid = input.sampled.pov_hud.healer_entity;
        if healer_eid == 0 {
            return;
        }
        let Some(tp) = input
            .sampled
            .players
            .iter()
            .find(|p| p.entity_id == healer_eid && p.is_alive())
            .copied()
        else {
            return;
        };

        let raw_name = input
            .timeline
            .player_names
            .get(tp.entity_id as usize)
            .map(|s| s.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("Medic");
        let empty = HashMap::new();
        let healer_prefix = self.localize.resolve_text("#TF_playerid_healer", &empty);
        let prefix = if healer_prefix.starts_with('#') || healer_prefix.is_empty() {
            "Healer: "
        } else {
            healer_prefix.as_ref()
        };
        let wpn_name = medigun_display_name(input.sampled.pov_hud.healer_medigun_def);
        let pct = input.sampled.pov_hud.healer_uber_pct.max(tp.uber_pct);
        let max_hp = input
            .sampled
            .match_hud
            .and_then(|m| m.pr_max_health.get(tp.entity_id as usize).copied())
            .filter(|&h| h > 0)
            .unwrap_or_else(|| class_base_hp(tp.class_id));

        self.paint_target_id_panel(
            1,
            vw,
            vh,
            tp,
            format!("{prefix}{}", sanitize_display_name(raw_name)),
            format!("ÜberCharge: {pct}% ({wpn_name})"),
            max_hp,
            0,
            cur_time,
        );
    }

    /// Exact Valve `CTFSpectatorGUI::UpdateReinforcements` (`tf_spectatorgui.cpp:341-445`) +
    /// `CSpectatorTargetID` (`tf_hud_target_id.cpp:1196-1360`): renders top/bottom spectator bars,
    /// respawn timer banner (`Respawn in: N seconds`), map/key hints, and spectated player's TargetID box.
    /// Returns the solved pixel height of `TopBar` (used to offset `HudDeathNotice`).
    fn paint_spectator_hud(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        input: &HudRenderInput<'_>,
        tick_dt: f64,
        cur_time: f64,
    ) -> i32 {
        // Hide during deathcam (`1`) and freeze-cam (`2`); SpectatorGUI only appears in
        // active spectator modes (`OBS_MODE_FIXED=3`, `IN_EYE=4`, `CHASE=5`, `ROAMING=6`).
        if input.sampled.pov_obs_mode <= 2 {
            return 0;
        }
        let empty_anim = HashMap::new();
        let empty_vars = HashMap::new();

        // 1. SpectatorGUI `ReinforcementsLabel` (`Respawn in: N seconds`)
        let mut respawn_text = String::new();
        if let Some(mh) = input.sampled.match_hud {
            if mh.valid && (pov.team == 2 || pov.team == 3) {
                let server_time = (input.cur_tick + mh.server_tick_offset as f64) * tick_dt;
                if mh.round_state == 5 {
                    respawn_text = self
                        .localize
                        .resolve_text("#game_respawntime_next_round", &empty_vars)
                        .into_owned();
                } else if mh.round_state == 6 {
                    respawn_text = self
                        .localize
                        .resolve_text("#game_respawntime_stalemate", &empty_vars)
                        .into_owned();
                } else if let Some(&next_t) = mh.pr_respawn_time.get(pov.entity_id as usize) {
                    if next_t > 0.0 {
                        // Exact Valve `CTFSpectatorGUI::UpdateReinforcements`: truncates `(int)(flNextRespawn - curtime)`
                        let wait = (next_t as f64 - server_time).floor() as i32;
                        if wait <= 0 {
                            respawn_text = self
                                .localize
                                .resolve_text("#game_respawntime_now", &empty_vars)
                                .into_owned();
                        } else if wait == 1 {
                            respawn_text = self
                                .localize
                                .resolve_text("#game_respawntime_in_sec", &empty_vars)
                                .into_owned();
                        } else {
                            let tmpl = self
                                .localize
                                .resolve_text("#game_respawntime_in_secs", &empty_vars);
                            respawn_text = tmpl.replace("%s1", &wait.to_string());
                        }
                    }
                }
            }
        }
        if let Some(rl) = self.spectator_root.find_child_mut("ReinforcementsLabel") {
            rl.visible = !respawn_text.is_empty();
            rl.label_text = respawn_text;
        }

        // Populate standard non-minmode spectator labels (`MapLabel`, `ClassOrTeamLabel`, target-cycle hints).
        // `spectator.res` already sets `visible_minmode 0` on all of these.
        let pretty_map = pretty_map_display_name(&input.timeline.header.map_name);
        if let Some(ml) = self.spectator_root.find_child_mut("MapLabel") {
            ml.label_text = if pretty_map.is_empty() {
                String::new()
            } else {
                format!("Map: {pretty_map}")
            };
        }
        let mut spec_vars = HashMap::with_capacity(3);
        spec_vars.insert("changeclass".to_owned(), ",".to_owned());
        spec_vars.insert("attack".to_owned(), "MOUSE1".to_owned());
        spec_vars.insert("attack2".to_owned(), "MOUSE2".to_owned());
        if let Some(cl) = self.spectator_root.find_child_mut("ClassOrTeamLabel") {
            cl.label_text = self
                .localize
                .resolve_text("#TF_Spectator_ChangeClass", &spec_vars)
                .into_owned();
        }
        if let Some(fk) = self.spectator_root.find_child_mut("CycleTargetFwdKeyLabel") {
            fk.label_text = self
                .localize
                .resolve_text("#TF_Spectator_CycleTargetFwdKey", &spec_vars)
                .into_owned();
        }
        if let Some(fl) = self.spectator_root.find_child_mut("CycleTargetFwdLabel") {
            fl.label_text = self
                .localize
                .resolve_text("#TF_Spectator_CycleTargetFwd", &spec_vars)
                .into_owned();
        }
        if let Some(rk) = self.spectator_root.find_child_mut("CycleTargetRevKeyLabel") {
            rk.label_text = self
                .localize
                .resolve_text("#TF_Spectator_CycleTargetRevKey", &spec_vars)
                .into_owned();
        }
        if let Some(rl) = self.spectator_root.find_child_mut("CycleTargetRevLabel") {
            rl.label_text = self
                .localize
                .resolve_text("#TF_Spectator_CycleTargetRev", &spec_vars)
                .into_owned();
        }

        self.spectator_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &empty_vars,
        );
        self.spectator_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &empty_vars,
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );

        let top_bar_h = self
            .spectator_root
            .find_child("TopBar")
            .or_else(|| self.spectator_root.find_child("topbar"))
            .filter(|n| n.visible && n.tall > 0)
            .map(|n| n.tall)
            .unwrap_or(0);

        // 2. `CSpectatorTargetID` (when spectating a living player in In-Eye / Chase / DeathCam)
        let obs_target = input.sampled.pov_obs_target;
        if obs_target == 0 || obs_target == pov.entity_id {
            return top_bar_h;
        }
        let Some(tp) = input
            .sampled
            .players
            .iter()
            .find(|p| p.entity_id == obs_target && p.is_alive())
            .copied()
        else {
            return top_bar_h;
        };

        let raw_name = input
            .timeline
            .player_names
            .get(tp.entity_id as usize)
            .map(|s| s.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("Player");
        let data_str = if tp.class_id == 5 {
            format!("ÜberCharge: {}%", tp.uber_pct)
        } else {
            String::new()
        };
        let max_hp = input
            .sampled
            .match_hud
            .and_then(|m| m.pr_max_health.get(tp.entity_id as usize).copied())
            .filter(|&h| h > 0)
            .unwrap_or_else(|| class_base_hp(tp.class_id));
        let ks = input
            .sampled
            .match_hud
            .and_then(|m| m.pr_streaks.get(tp.entity_id as usize).copied())
            .unwrap_or(0);

        self.paint_target_id_panel(
            2,
            vw,
            vh,
            tp,
            sanitize_display_name(raw_name).into_owned(),
            data_str,
            max_hp,
            ks,
            cur_time,
        );
        top_bar_h
    }

    fn paint_match_and_objectives(
        &mut self,
        vw: i32,
        vh: i32,
        pov: Option<PlayerSnapshot>,
        input: &HudRenderInput<'_>,
        tick_dt: f64,
        classic_koth_painted: bool,
    ) {
        let timeline = input.timeline;
        let sampled = input.sampled;
        let cur_tick = input.cur_tick;
        let mh = sampled.match_hud;
        let obj = sampled.objective;
        let mut server_time = cur_tick * tick_dt;

        // 1. Top Match Status Bar (`HudMatchStatus`: BGFrame + TeamStatus — ONLY in Valve Matchmaking!)
        if let Some(mh) = mh {
            if mh.valid {
                // Exact Source Engine `gpGlobals->curtime = (demo_tick + server_tick_offset) * tick_interval`!
                server_time = (cur_tick + mh.server_tick_offset as f64) * tick_dt;
                let use_match_hud = match input.match_hud_mode {
                    1 => true,
                    -1 => false,
                    _ => mh.match_group_type > 0,
                };
                if use_match_hud {
                    let empty_vars = HashMap::new();
                    let empty_anim = HashMap::new();
                    self.match_status_root.solve_tree(
                        0,
                        0,
                        vw,
                        vh,
                        vw,
                        vh,
                        &self.scheme,
                        &mut self.surface,
                        &self.localize,
                        &empty_vars,
                    );
                    // Paint BGFrame / static decorative elements of HudMatchStatus
                    for child in &self.match_status_root.children {
                        if child.field_name.eq_ignore_ascii_case("TeamStatus")
                            || child
                                .field_name
                                .eq_ignore_ascii_case("ObjectiveStatusTimePanel")
                        {
                            continue;
                        }
                        child.paint_tree(
                            &self.fs,
                            &self.scheme,
                            &self.localize,
                            &empty_vars,
                            &empty_anim,
                            &mut self.surface,
                            255,
                            true,
                        );
                    }

                    // Exact Valve `CTFTeamStatus::PerformLayout()` top team portrait bar
                    // + `CRoundCounterPanel` center timer plate (`../hud/comp_round_timer`)!
                    if self.team_status_cfg.visible {
                        self.paint_team_status_bar(vw, vh, pov, sampled, &mh, server_time);
                    }
                    self.paint_match_round_counter(vw, vh, &mh);
                }

                // Round Timer (Classic slanted plate vs Match centered text; KOTH uses HudKothTimeStatus)
                if mh.is_koth {
                    if !classic_koth_painted {
                        self.paint_koth_timers(vw, vh, &mh, obj, server_time, use_match_hud);
                    }
                } else if mh.main_timer.active {
                    self.paint_round_timer(vw, vh, pov, &mh, server_time, use_match_hud);
                }

                // Payload Escort bar (single cart OR Payload Race dual carts!)
                if mh.escort.active && mh.escort_red.active {
                    self.paint_payload_escort_single(vw, vh, &mh.escort, obj, server_time, true, 1);
                    self.paint_payload_escort_single(vw, vh, &mh.escort_red, obj, server_time, true, 2);
                } else if mh.escort.active {
                    self.paint_payload_escort_single(vw, vh, &mh.escort, obj, server_time, false, 0);
                }

                // CTF Flag Status Panel (`HudObjectiveFlagPanel`)
                if mh.flags[0].active || mh.flags[1].active {
                    self.paint_ctf_flag_panel(vw, vh, pov, &mh, input);
                }
            }
        }

        // 2. Control Point Icons (for CP / KOTH / AD maps when no payload/CTF track replaces them)
        if let Some(obj) = obj {
            let is_escort = mh.map_or(false, |m| m.escort.active || m.escort_red.active);
            let is_ctf = mh.map_or(false, |m| m.flags[0].active || m.flags[1].active);
            if obj.valid && obj.num_control_points > 0 && !is_escort && !is_ctf {
                self.paint_control_points(vw, vh, pov, timeline, &obj, cur_tick as i32, server_time);
            }
        }
    }

    /// Exact Valve `CTFHudFlagObjectives` + `CTFArrowPanel` (`tf_hud_flagstatus.cpp`)!
    fn paint_ctf_flag_panel(
        &mut self,
        vw: i32,
        vh: i32,
        pov: Option<PlayerSnapshot>,
        mh: &MatchHudState,
        input: &HudRenderInput<'_>,
    ) {
        let mut vars = HashMap::with_capacity(3);
        vars.insert("bluescore".to_owned(), format!("{}", mh.blu_score.max(0)));
        vars.insert("redscore".to_owned(), format!("{}", mh.red_score.max(0)));
        vars.insert("rounds".to_owned(), "3".to_owned());

        let pov_eid = pov.map(|p| p.entity_id).unwrap_or(0);
        let mut carried_team = 0u8;
        for (fname, fidx) in [("RedFlag", 0usize), ("BlueFlag", 1usize)] {
            let fl = mh.flags[fidx];
            if fl.active && fl.status == 1 && pov_eid != 0 && fl.owner_entity == pov_eid {
                carried_team = fl.team;
            }
            if let Some(fnode) = self.ctf_flag_panel_root.find_child_mut(fname) {
                fnode.visible = fl.active;
                if let Some(si) = fnode.find_child_mut("StatusIcon") {
                    si.image = match fl.status {
                        1 => "../hud/objectives_flagpanel_ico_flag_moving",
                        2 => "../hud/objectives_flagpanel_ico_flag_dropped",
                        _ => "../hud/objectives_flagpanel_ico_flag_home",
                    }
                    .to_owned();
                }
            }
        }
        if let Some(ci) = self.ctf_flag_panel_root.find_child_mut("CarriedImage") {
            ci.visible = carried_team != 0;
            if carried_team == 3 {
                ci.image = "../hud/objectives_flagpanel_carried_blue".to_owned();
            } else if carried_team == 2 {
                ci.image = "../hud/objectives_flagpanel_carried_red".to_owned();
            }
        }
        if let Some(oi) = self.ctf_flag_panel_root.find_child_mut("OutlineImage") {
            oi.visible = carried_team != 0;
        }

        let empty_anim = HashMap::new();
        self.ctf_flag_panel_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &vars,
        );

        // Compute horizontal camera forward/right vectors for `CTFArrowPanel::GetAngleRotation`
        let fwd_raw = source_angles_forward(input.cam_pitch, input.cam_yaw);
        let flen = (fwd_raw[0] * fwd_raw[0] + fwd_raw[1] * fwd_raw[1]).sqrt().max(1e-5);
        let fwd = [fwd_raw[0] / flen, fwd_raw[1] / flen];
        // Source AngleVectors right = (fy, -fx, 0) (`tf_hud_flagstatus.cpp:187-203`)
        let right = [fwd[1], -fwd[0]];

        // Paint background & score panels first, then rotated compass arrows (`zpos 1`),
        // then `BlueFlag`/`RedFlag` (`Briefcase` `zpos 2`, `StatusIcon` `zpos 3`) and `CarriedImage` on top!
        for child in &self.ctf_flag_panel_root.children {
            if child.field_name.eq_ignore_ascii_case("BlueFlag")
                || child.field_name.eq_ignore_ascii_case("RedFlag")
                || child.field_name.eq_ignore_ascii_case("CarriedImage")
                || child.field_name.eq_ignore_ascii_case("OutlineImage")
            {
                continue;
            }
            child.paint_tree(
                &self.fs,
                &self.scheme,
                &self.localize,
                &vars,
                &empty_anim,
                &mut self.surface,
                255,
                false,
            );
        }

        for (fname, fidx, mat) in [
            ("RedFlag", 0usize, "hud/objectives_flagpanel_compass_red"),
            ("BlueFlag", 1usize, "hud/objectives_flagpanel_compass_blue"),
        ] {
            let fl = mh.flags[fidx];
            if !fl.active {
                continue;
            }
            let arrow_rect = self
                .ctf_flag_panel_root
                .find_child(fname)
                .and_then(|fn_| fn_.find_child("Arrow"))
                .map(|a| (a.abs_x, a.abs_y, a.wide, a.tall));
            let Some((ax, ay, aw, ah)) = arrow_rect else {
                continue;
            };
            if aw <= 0 || ah <= 0 {
                continue;
            }
            let dx = fl.origin[0] - input.cam_pos[0];
            let dy = fl.origin[1] - input.cam_pos[1];
            let dlen = (dx * dx + dy * dy).sqrt();
            let angle_rad = if dlen > 1.0 {
                let vx = dx / dlen;
                let vy = dy / dlen;
                let dot_f = (vx * fwd[0] + vy * fwd[1]).clamp(-1.0, 1.0);
                let mut ang = dot_f.acos();
                if vx * right[0] + vy * right[1] < 0.0 {
                    ang = -ang;
                }
                ang
            } else {
                0.0
            };
            if let Some(meta) = self.surface.load_vgui_texture(&self.fs, mat, false) {
                self.surface.draw_textured_quad_rotated(
                    ax as f32 + aw as f32 * 0.5,
                    ay as f32 + ah as f32 * 0.5,
                    aw as f32,
                    ah as f32,
                    angle_rad,
                    [0.0, 0.0, 1.0, 1.0],
                    meta.tex_id,
                    VguiColor::WHITE,
                    VguiBlendMode::Alpha,
                );
            }
        }

        for cname in ["BlueFlag", "RedFlag", "OutlineImage", "CarriedImage"] {
            if let Some(child) = self.ctf_flag_panel_root.find_child(cname) {
                child.paint_tree(
                    &self.fs,
                    &self.scheme,
                    &self.localize,
                    &vars,
                    &empty_anim,
                    &mut self.surface,
                    255,
                    false,
                );
            }
        }
    }

    /// Exact Valve `CRoundCounterPanel` (`resource/ui/hudroundcounter.res` + `tf_hud_match_status.cpp:189`):
    /// center slanted timer plate (`../hud/comp_round_timer`) + blue/red round-win indicator dots!
    fn paint_match_round_counter(&mut self, vw: i32, vh: i32, mh: &MatchHudState) {
        let sc = |v: i32| VguiScheme::proportional_scale(vh, v);
        // Stock `HudRoundCounter.res`: `RoundCounter` at `ypos -2`, `Background` (`../hud/comp_round_timer`)
        // `tall = 35`, `wide = o3.833` (~134 proportional units), `xpos = cs-0.5`!
        let plate_h = sc(35) as f32;
        let plate_w = (plate_h * 3.833).round();
        let plate_x = ((vw as f32 - plate_w) * 0.5).round();
        let plate_y = sc(-2) as f32;
        let plate_img = if mh.main_timer.active || mh.is_koth {
            "../hud/comp_round_timer"
        } else {
            "../hud/comp_round_notimer"
        };
        if let Some(meta) = self.surface.load_vgui_texture(&self.fs, plate_img, true) {
            self.surface.draw_textured_rect(
                plate_x,
                plate_y,
                plate_w,
                plate_h,
                [0.0, 0.0, 1.0, 1.0],
                meta.tex_id,
                VguiColor::WHITE,
                VguiBlendMode::Alpha,
            );
        }

        // Exact Valve `CRoundCounterPanel::VisibleCondition` (`tf_hud_match_status.cpp:176-197`):
        // show `mp_winlimit` round dots (`1..=5`) ONLY when NOT in Stopwatch / Attack-Defend / Payload!
        let is_ad_or_pl = mh.is_attack_defend_map || (mh.escort.active && !mh.escort_red.active);
        let win_limit = if is_ad_or_pl {
            0i32
        } else {
            (mh.mp_winlimit as i32).clamp(0, 5)
        };
        if win_limit <= 0 {
            return;
        }
        let cx = vw as f32 * 0.5;
        let start_off = sc(4) as f32;
        let step = (sc(30) as f32) / (win_limit as f32);
        let dot_sz = sc(6) as f32;
        let dot_y = (sc(-2) + sc(4)) as f32;
        let light_sz = sc(17) as f32;
        let light_y = (sc(-2) + sc(-2)) as f32;
        let dot_meta = self
            .surface
            .load_vgui_texture(&self.fs, "../hud/comp_round_counter_dot_bg", true);
        let blu_light = self
            .surface
            .load_vgui_texture(&self.fs, "../hud/comp_round_counter_light_blue", true);
        let red_light = self
            .surface
            .load_vgui_texture(&self.fs, "../hud/comp_round_counter_light_red", true);
        let blu_wins = (mh.blu_score as i32).clamp(0, win_limit);
        let red_wins = (mh.red_score as i32).clamp(0, win_limit);
        for i in 0..win_limit {
            let off = step * i as f32 + step * 0.5;
            // BLU dots grow west from center - start_off
            let bx_c = cx - start_off - off;
            if let Some(m) = dot_meta {
                self.surface.draw_textured_rect(
                    (bx_c - dot_sz * 0.5).round(),
                    dot_y,
                    dot_sz,
                    dot_sz,
                    [0.0, 0.0, 1.0, 1.0],
                    m.tex_id,
                    VguiColor::WHITE,
                    VguiBlendMode::Alpha,
                );
            }
            if i < blu_wins {
                if let Some(m) = blu_light {
                    self.surface.draw_textured_rect(
                        (bx_c - light_sz * 0.5).round(),
                        light_y,
                        light_sz,
                        light_sz,
                        [0.0, 0.0, 1.0, 1.0],
                        m.tex_id,
                        VguiColor::WHITE,
                        VguiBlendMode::Alpha,
                    );
                }
            }
            // RED dots grow east from center + start_off
            let rx_c = cx + start_off + off;
            if let Some(m) = dot_meta {
                self.surface.draw_textured_rect(
                    (rx_c - dot_sz * 0.5).round(),
                    dot_y,
                    dot_sz,
                    dot_sz,
                    [0.0, 0.0, 1.0, 1.0],
                    m.tex_id,
                    VguiColor::WHITE,
                    VguiBlendMode::Alpha,
                );
            }
            if i < red_wins {
                if let Some(m) = red_light {
                    self.surface.draw_textured_rect(
                        (rx_c - light_sz * 0.5).round(),
                        light_y,
                        light_sz,
                        light_sz,
                        [0.0, 0.0, 1.0, 1.0],
                        m.tex_id,
                        VguiColor::WHITE,
                        VguiBlendMode::Alpha,
                    );
                }
            }
        }
    }

    fn paint_team_status_bar(
        &mut self,
        vw: i32,
        vh: i32,
        pov: Option<PlayerSnapshot>,
        sampled: &SampledFrame,
        mh: &MatchHudState,
        cur_time: f64,
    ) {
        let mut blu_arr = [(0u8, 0u8, false, 0.0f32); 34];
        let mut red_arr = [(0u8, 0u8, false, 0.0f32); 34];
        let mut blu_len = 0usize;
        let mut red_len = 0usize;
        let pov_eid = pov.map(|p| p.entity_id).unwrap_or(0);
        let pov_team = pov.map(|p| p.team).unwrap_or(0);

        for slot in 1..34u8 {
            if mh.pr_connected_mask != 0 && ((mh.pr_connected_mask >> slot) & 1) == 0 {
                continue;
            }
            let team = mh.pr_team[slot as usize];
            let cls = mh.pr_class[slot as usize];
            if !(team == 2 || team == 3) {
                continue;
            }
            let alive = ((mh.pr_alive_mask >> slot) & 1) != 0;
            let resp = mh.pr_respawn_time[slot as usize];
            let entry = (slot, cls, alive, resp);
            if team == 3 {
                blu_arr[blu_len] = entry;
                blu_len += 1;
            } else {
                red_arr[red_len] = entry;
                red_len += 1;
            }
        }
        if blu_len == 0 && red_len == 0 {
            return;
        }
        let blu = &mut blu_arr[..blu_len];
        let red = &mut red_arr[..red_len];
        // Valve puts the local player in the innermost slot (index 0)
        for list in [&mut *blu, &mut *red] {
            if let Some(pos) = list.iter().position(|&(s, _, _, _)| s == pov_eid) {
                list[..=pos].rotate_right(1);
            }
        }
        // Pre-index live player health by entity slot in O(P) instead of O(P^2) linear scan
        let mut live_hp_by_slot = [i16::MIN; 34];
        for p in &sampled.players {
            let s = p.entity_id as usize;
            if s < 34 {
                live_hp_by_slot[s] = p.health;
            }
        }

        let sc = |v: i32| VguiScheme::proportional_scale(vh, v);
        let portrait_h = sc(self.team_status_cfg.portrait_tall).max(12);
        let portrait_w = sc(self.team_status_cfg.portrait_wide).max(12);
        let slot_y = sc(self.team_status_cfg.slot_ypos);
        let hb_y = slot_y + sc(self.team_status_cfg.healthbar_ypos);
        let hb_h = sc(self.team_status_cfg.healthbar_tall).max(2);
        let death_h = sc(self.team_status_cfg.death_panel_tall).max(14);
        let resp_font = self
            .scheme
            .resolve_font(&self.team_status_cfg.respawn_font, vh, true);
        let gap_6v6 = self.team_status_cfg.gap_6v6;
        let gap_12v12 = self.team_status_cfg.gap_12v12;
        let max_size_prop = self.team_status_cfg.max_size;
        let hp_low_pct = self.team_status_cfg.hp_low_pct;
        let hp_med_pct = self.team_status_cfg.hp_med_pct;
        let hp_low = self.team_status_cfg.hp_low;
        let hp_med = self.team_status_cfg.hp_med;
        let hp_high = self.team_status_cfg.hp_high;

        // Zero-allocation static lookup for Valve `class_portraits/<class>[_blue][_grey]_alpha`
        const PORTRAIT_PATHS: [[&str; 10]; 4] = [
            // 0: RED alive
            [
                "class_portraits/silhouette_alpha",
                "class_portraits/scout_alpha",
                "class_portraits/sniper_alpha",
                "class_portraits/soldier_alpha",
                "class_portraits/demoman_alpha",
                "class_portraits/medic_alpha",
                "class_portraits/heavy_alpha",
                "class_portraits/pyro_alpha",
                "class_portraits/spy_alpha",
                "class_portraits/engineer_alpha",
            ],
            // 1: RED dead
            [
                "class_portraits/silhouette_alpha",
                "class_portraits/scout_grey_alpha",
                "class_portraits/sniper_grey_alpha",
                "class_portraits/soldier_grey_alpha",
                "class_portraits/demoman_grey_alpha",
                "class_portraits/medic_grey_alpha",
                "class_portraits/heavy_grey_alpha",
                "class_portraits/pyro_grey_alpha",
                "class_portraits/spy_grey_alpha",
                "class_portraits/engineer_grey_alpha",
            ],
            // 2: BLU alive
            [
                "class_portraits/silhouette_alpha",
                "class_portraits/scout_blue_alpha",
                "class_portraits/sniper_blue_alpha",
                "class_portraits/soldier_blue_alpha",
                "class_portraits/demoman_blue_alpha",
                "class_portraits/medic_blue_alpha",
                "class_portraits/heavy_blue_alpha",
                "class_portraits/pyro_blue_alpha",
                "class_portraits/spy_blue_alpha",
                "class_portraits/engineer_blue_alpha",
            ],
            // 3: BLU dead
            [
                "class_portraits/silhouette_alpha",
                "class_portraits/scout_blue_grey_alpha",
                "class_portraits/sniper_blue_grey_alpha",
                "class_portraits/soldier_blue_grey_alpha",
                "class_portraits/demoman_blue_grey_alpha",
                "class_portraits/medic_blue_grey_alpha",
                "class_portraits/heavy_blue_grey_alpha",
                "class_portraits/pyro_blue_grey_alpha",
                "class_portraits/spy_blue_grey_alpha",
                "class_portraits/engineer_blue_grey_alpha",
            ],
        ];
        const CLASS_SLUG: [&str; 10] = [
            "",
            "scout",
            "sniper",
            "soldier",
            "demoman",
            "medic",
            "heavy",
            "pyro",
            "spy",
            "engineer",
        ];

        let t1_x = compute_pos(Some(&self.team_status_cfg.team1_base_x), 0, 0, vw, vh, true);
        let t2_x = compute_pos(Some(&self.team_status_cfg.team2_base_x), 0, 0, vw, vh, true);

        let teams = [
            (
                3u8,
                &blu,
                t1_x,
                sc(self.team_status_cfg.team1_max_expand),
                self.team_status_cfg.team1_grow_east,
                self.team_status_cfg.team1_bg,
                self.team_status_cfg.team1_bg_dead,
                self.team_status_cfg.team1_bg_local,
                "../HUD/comp_player_status_blue",
            ),
            (
                2u8,
                &red,
                t2_x,
                sc(self.team_status_cfg.team2_max_expand),
                self.team_status_cfg.team2_grow_east,
                self.team_status_cfg.team2_bg,
                self.team_status_cfg.team2_bg_dead,
                self.team_status_cfg.team2_bg_local,
                "../HUD/comp_player_status",
            ),
        ];

        for (team_id, roster, base_x, max_expand, grow_east, bg_alive, bg_dead, bg_local, death_ribbon_tex) in teams {
            let count = roster.len() as i32;
            if count == 0 {
                continue;
            }
            let same_team_as_pov = pov_team < 2 || pov_team == team_id;
            let t_gap = ((count - 6) as f32 / 6.0).clamp(0.0, 1.0);
            let gap_norm =
                (gap_6v6 as f32 + (gap_12v12 - gap_6v6) as f32 * t_gap).round() as i32;
            let gap = sc(gap_norm).max(1);
            let max_sz = sc(max_size_prop).max(10);
            let slot_w = if count <= 6 {
                max_sz
            } else {
                ((max_expand - gap * (count - 1)) / count).max(8)
            };
            let step = slot_w + gap;

            for (i, &(slot, cls, alive, resp_time)) in roster.iter().enumerate() {
                let x = if grow_east {
                    base_x + step * i as i32
                } else {
                    base_x - step * i as i32 - slot_w
                };
                let is_local = slot == pov_eid && pov_eid != 0;

                // 1. Dead drop-down ribbon (`DeathPanel` + `SkullPanel` + `respawntime`,
                //    `hudmatchstatus.res` + `TeamStatus_PlayerDead`: slides below portrait at `ypos = 19`!)
                //    Only for players who have chosen a class (`1..=9`); unassigned black silhouettes
                //    (`cls == 0`) never display a skull drop-down ribbon in Valve's `CTFTeamStatus`.
                if !alive && (1..=9).contains(&cls) {
                    let dp_y = slot_y + portrait_h;
                    if let Some(meta) = self.surface.load_vgui_texture(&self.fs, death_ribbon_tex, true) {
                        self.surface.draw_textured_rect(
                            x as f32,
                            dp_y as f32,
                            slot_w as f32,
                            death_h as f32,
                            [0.0, 0.0, 1.0, 1.0],
                            meta.tex_id,
                            VguiColor::WHITE,
                            VguiBlendMode::Alpha,
                        );
                    }
                    // Skull icon on drop-down tab (`ypos = 20`, `tall = p0.15` of 50 = 7.5, `wide = o1.2`)
                    if let Some(meta) = self
                        .surface
                        .load_vgui_texture(&self.fs, "../HUD/comp_player_status_skull", true)
                    {
                        let sk_h = (sc(8).max(6) as f32).min(slot_w as f32 * 0.78);
                        let sk_w = (sk_h * 1.2).min(slot_w as f32 - 2.0);
                        let sx = x as f32 + (slot_w as f32 - sk_w) * 0.5;
                        let sy = (slot_y + sc(20)) as f32;
                        self.surface.draw_textured_rect(
                            sx,
                            sy,
                            sk_w,
                            sk_h,
                            [0.0, 0.0, 1.0, 1.0],
                            meta.tex_id,
                            VguiColor::WHITE,
                            VguiBlendMode::Alpha,
                        );
                    }
                    // Respawn countdown seconds ONLY for teammates (`tf_teamstatus.cpp:259`), truncated `(int)(resp - curtime)`
                    if same_team_as_pov && resp_time > cur_time as f32 {
                        let delta = resp_time - cur_time as f32;
                        if delta > 0.0 && delta <= 35.0 {
                            let rem = delta.floor() as i32;
                            if rem > 0 {
                                let mut num_buf = [0u8; 16];
                                let txt = fmt_u32_stack(&mut num_buf, rem as u32);
                                let (tw, th) = self.surface.fonts.measure_text(&resp_font, txt);
                                let rt_y = (slot_y + sc(28)) as f32 + (sc(10) as f32 - th) * 0.5;
                                self.surface.draw_text(
                                    &resp_font,
                                    (x as f32 + (slot_w as f32 - tw) * 0.5).round(),
                                    rt_y.round(),
                                    txt,
                                    VguiColor::rgba(235, 226, 202, 255),
                                );
                            }
                        }
                    }
                }

                // 2. Portrait background box (`classimagebg`, exact `19` proportional units tall!)
                let panel_bg = if is_local {
                    bg_local
                } else if alive {
                    bg_alive
                } else {
                    bg_dead
                };
                self.surface.draw_filled_rect(
                    x as f32,
                    slot_y as f32,
                    slot_w as f32,
                    portrait_h as f32,
                    panel_bg,
                );

                // 3. Exact Valve merc head portrait (`class_portraits/<class>[_blue][_grey]_alpha`
                //    or `class_portraits/silhouette_alpha` for alive enemies!), horizontally center-clipped
                //    to `slot_w` just like VGUI2's parent panel scissor!
                let _ = CLASS_SLUG;
                let ppath: &str = if !same_team_as_pov && alive {
                    "class_portraits/silhouette_alpha"
                } else if (1..=9).contains(&cls) {
                    let row = (if team_id == 3 { 2 } else { 0 }) + (if alive { 0 } else { 1 });
                    PORTRAIT_PATHS[row][cls as usize]
                } else {
                    "class_portraits/silhouette_alpha"
                };
                if let Some(meta) = self.surface.load_vgui_texture(&self.fs, ppath, true) {
                    self.surface.push_clip(x, slot_y, slot_w, portrait_h);
                    let px = (x as f32 + (slot_w as f32 - portrait_w as f32) * 0.5).round();
                    self.surface.draw_textured_rect(
                        px,
                        slot_y as f32,
                        portrait_w as f32,
                        portrait_h as f32,
                        [0.0, 0.0, 1.0, 1.0],
                        meta.tex_id,
                        VguiColor::WHITE,
                        VguiBlendMode::Alpha,
                    );
                    self.surface.pop_clip();
                }

                // 4. Health & Overheal bar (`ypos = 19, tall = 2`) ONLY for alive teammates (`tf_teamstatus.cpp:208`)!
                if alive && same_team_as_pov {
                    let live_hp = if live_hp_by_slot[slot as usize] != i16::MIN {
                        live_hp_by_slot[slot as usize]
                    } else {
                        mh.pr_health[slot as usize]
                    };
                    let max_hp = if mh.pr_max_health[slot as usize] > 0 {
                        mh.pr_max_health[slot as usize]
                    } else {
                        class_base_hp(cls)
                    };
                    if live_hp > 0 && max_hp > 0 {
                        let frac = (live_hp as f32 / max_hp as f32).clamp(0.0, 1.0);
                        let hp_col = if frac <= hp_low_pct {
                            hp_low
                        } else if frac <= hp_med_pct {
                            hp_med
                        } else {
                            hp_high
                        };
                        self.surface.draw_filled_rect(
                            x as f32,
                            hb_y as f32,
                            slot_w as f32,
                            hb_h as f32,
                            VguiColor::rgba(80, 80, 80, 255),
                        );
                        self.surface.draw_filled_rect(
                            x as f32,
                            hb_y as f32,
                            slot_w as f32 * frac,
                            hb_h as f32,
                            hp_col,
                        );
                        if live_hp > max_hp {
                            let over_frac = ((live_hp - max_hp) as f32 / (max_hp as f32 * 0.5))
                                .clamp(0.0, 1.0);
                            self.surface.draw_filled_rect(
                                x as f32,
                                hb_y as f32,
                                slot_w as f32 * over_frac,
                                hb_h as f32,
                                VguiColor::rgba(255, 255, 255, 160),
                            );
                        }
                    }
                }
            }
        }
    }

    fn paint_round_timer(
        &mut self,
        vw: i32,
        vh: i32,
        pov: Option<PlayerSnapshot>,
        mh: &MatchHudState,
        cur_time: f64,
        use_match_hud: bool,
    ) {
        let secs = eval_timer_secs(&mh.main_timer, cur_time);
        let root = if use_match_hud {
            &mut self.time_panel_match
        } else {
            &mut self.time_panel_classic
        };

        if let Some(bg) = root.find_child_mut("TimePanelBG") {
            let is_red = pov.map_or(false, |p| p.team == 2);
            assign_str_if_changed(
                &mut bg.image,
                if is_red {
                    "../hud/objectives_timepanel_red_bg"
                } else {
                    "../hud/objectives_timepanel_blue_bg"
                },
            );
        }
        if let Some(lbl) = root.find_child_mut("TimePanelValue") {
            format_timer_mmss_into(&mut lbl.label_text, secs);
        }
        let in_setup = mh.in_setup || mh.main_timer.in_setup;
        if let Some(sl) = root.find_child_mut("SetupLabel") {
            sl.visible = in_setup;
        }
        if let Some(sb) = root.find_child_mut("SetupBG") {
            sb.visible = in_setup;
        }
        let overtime_col = overtime_pulse_color(cur_time, &self.scheme);
        if let Some(ol) = root.find_child_mut("OvertimeLabel") {
            ol.visible = mh.in_overtime;
            if mh.in_overtime {
                ol.fgcolor = overtime_col;
            }
        }
        if let Some(ob) = root.find_child_mut("OvertimeBG") {
            ob.visible = mh.in_overtime;
        }
        if let Some(pb) = root.find_child_mut("TimePanelProgressBar") {
            // Exact Valve `CTFHudTimeStatus::OnTick` (`tf_time_panel.cpp:738`):
            // elapsed fraction `(max_length - secs) / max_length`, switching to `color_warning` at >= 75%!
            let max_l = mh.main_timer.max_length.max(1) as f32;
            pb.progress = ((max_l - secs) / max_l).clamp(0.0, 1.0);
        }

        // Exact Valve `ServerTimeLimitLabel` (`tf_time_panel.cpp:743-805`):
        // Valve gates this on `tf_hud_show_servertimelimit` (default `0` in stock TF2!).
        let show_srv_tl = false
            && mh.mp_timelimit_mins > 0
            && !in_setup
            && mh.main_timer.max_length > 0
            && !mh.in_overtime;
        if show_srv_tl {
            let map_change_t = mh.map_reset_time as f64 + mh.mp_timelimit_mins as f64 * 60.0;
            let left = (map_change_t - cur_time).floor().max(0.0) as u32;
            let hrs = left / 3600;
            let mins = (left % 3600) / 60;
            let rem_s = left % 60;
            let s = if left == 0 {
                "Change on round end".to_owned()
            } else if hrs > 0 {
                format!("{hrs}:{mins:02}:{rem_s:02}")
            } else {
                format!("{mins:02}:{rem_s:02}")
            };
            self.vars_timer.insert("servertimeleft".to_owned(), s);
        } else if !self.vars_timer.is_empty() {
            self.vars_timer.clear();
        }
        if let Some(sl) = root.find_child_mut("ServerTimeLimitLabel") {
            sl.visible = show_srv_tl;
        }
        if let Some(sb) = root.find_child_mut("ServerTimeLimitLabelBG") {
            sb.visible = show_srv_tl;
        }

        root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &self.vars_timer,
        );
        root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &self.vars_timer,
            &self.empty_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_koth_timers(
        &mut self,
        vw: i32,
        vh: i32,
        mh: &MatchHudState,
        obj: Option<ObjectiveResourceState>,
        cur_time: f64,
        use_match_hud: bool,
    ) {
        let blu_s = eval_timer_secs(&mh.blu_koth_timer, cur_time);
        let red_s = eval_timer_secs(&mh.red_koth_timer, cur_time);
        let blue_ax = self.koth_blue_active_xpos;
        let red_ax = self.koth_red_active_xpos;
        let root = if use_match_hud {
            &mut self.koth_match
        } else {
            &mut self.koth_classic
        };

        let overtime_col = overtime_pulse_color(cur_time, &self.scheme);
        if let Some(bt) = root.find_descendant_mut("BlueTimer") {
            if let Some(v) = bt.find_child_mut("TimePanelValue") {
                format_timer_mmss_into(&mut v.label_text, blu_s);
            }
            if let Some(ol) = bt.find_child_mut("OvertimeLabel") {
                ol.visible = mh.in_overtime && blu_s <= 0.5;
                if ol.visible {
                    ol.fgcolor = overtime_col;
                }
            }
            if let Some(ob) = bt.find_child_mut("OvertimeBG") {
                ob.visible = mh.in_overtime && blu_s <= 0.5;
            }
        }
        if let Some(rt) = root.find_descendant_mut("RedTimer") {
            if let Some(v) = rt.find_child_mut("TimePanelValue") {
                format_timer_mmss_into(&mut v.label_text, red_s);
            }
            if let Some(ol) = rt.find_child_mut("OvertimeLabel") {
                ol.visible = mh.in_overtime && red_s <= 0.5;
                if ol.visible {
                    ol.fgcolor = overtime_col;
                }
            }
            if let Some(ob) = rt.find_child_mut("OvertimeBG") {
                ob.visible = mh.in_overtime && red_s <= 0.5;
            }
        }
        let owner = obj.map(|o| o.owner[0]).unwrap_or(0);
        if let Some(act) = root.find_child_mut("ActiveTimerBG") {
            if !use_match_hud && owner == 3 {
                act.visible = true;
                let s = blue_ax.to_string();
                if act.xpos_str != s {
                    act.xpos_str = s;
                    act.solved = false;
                }
            } else if !use_match_hud && owner == 2 {
                act.visible = true;
                let s = red_ax.to_string();
                if act.xpos_str != s {
                    act.xpos_str = s;
                    act.solved = false;
                }
            } else {
                act.visible = false;
            }
        }

        let empty_vars = HashMap::new();
        let empty_anim = HashMap::new();
        root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &empty_vars,
        );
        root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &empty_vars,
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_payload_escort_single(
        &mut self,
        vw: i32,
        vh: i32,
        escort: &TrainWatcherState,
        obj: Option<ObjectiveResourceState>,
        server_time: f64,
        multiple_trains: bool,
        slot_kind: u8, // 0 = single, 1 = PLR blue, 2 = PLR red
    ) {
        let slot_idx = (slot_kind as usize).min(2);
        let root = match slot_kind {
            1 => &mut self.escort_plr_blue,
            2 => &mut self.escort_plr_red,
            _ => &mut self.escort_root,
        };
        let frac = escort.progress.clamp(0.0, 1.0);
        let has_level_bar = root.find_child("LevelBar").map_or(false, |b| b.visible);
        if let Some(pb) = root.find_child_mut("ProgressBar") {
            pb.progress = frac;
            // Exact `tf_hud_escort.cpp:855`: stock `ProgressBar` is only shown when `multiple_trains`
            // (unless a custom HUD hides `LevelBar` and uses `ProgressBar` as its track!)
            if has_level_bar {
                pb.visible = multiple_trains;
            }
        }

        // Exact Valve `CTFHudEscort::OnTick()` recede & blocked logic (`tf_hud_escort.cpp:820-870`)
        let recede_rem = if escort.recede_time > 0.0 {
            (escort.recede_time - server_time as f32).max(0.0)
        } else {
            0.0
        };
        let show_recede = recede_rem > 0.0
            && recede_rem <= 20.0
            && escort.speed_level == 0
            && escort.num_cappers == 0;
        let is_blocked = obj.map_or(false, |o| o.cp_blocked != 0)
            && escort.num_cappers > 0
            && escort.speed_level == 0
            && !show_recede;

        if let Some(item) = root.find_child_mut("EscortItemPanel") {
            let show_caps = escort.num_cappers > 0 && !is_blocked;
            if let Some(cn) = item.find_child_mut("CapNumPlayers") {
                cn.visible = show_caps;
            }
            if let Some(ci) = item.find_child_mut("CapPlayerImage") {
                ci.visible = show_caps;
            }
            if let Some(sb) = item.find_child_mut("Speed_Backwards") {
                sb.visible = escort.speed_level < 0 && !is_blocked;
            }
            if let Some(blk) = item.find_child_mut("Blocked") {
                blk.visible = is_blocked;
            }
            if let Some(rt) = item.find_child_mut("RecedeTime") {
                rt.visible = show_recede;
            }
        }

        set_i32_var(&mut self.vars_escort, "numcappers", escort.num_cappers as i32);
        if show_recede {
            set_i32_var(&mut self.vars_escort, "recede", recede_rem as i32 + 1);
        } else if let Some(s) = self.vars_escort.get_mut("recede") {
            s.clear();
        } else {
            self.vars_escort.insert("recede".to_owned(), String::new());
        }

        // Solve un-overridden `EscortItemPanel` bounds once per viewport resize (eliminates
        // double full `solve_tree` + string float parsing every single frame!).
        if self.escort_orig_item_bounds[slot_idx].is_none() {
            if let Some(item) = root.find_child_mut("EscortItemPanel") {
                item.bounds_override = None;
            }
            root.solve_tree(
                0,
                0,
                vw,
                vh,
                vw,
                vh,
                &self.scheme,
                &mut self.surface,
                &self.localize,
                &self.vars_escort,
            );
            if let Some(item) = root.find_child("EscortItemPanel") {
                self.escort_orig_item_bounds[slot_idx] =
                    Some([item.rel_x, item.rel_y, item.wide, item.tall]);
            }
        }

        // Exact Valve `CTFHudEscort::OnTick()` (`tf_hud_escort.cpp:757-766`):
        // `newX = level_bar.rel_x + (level_bar.wide * progress) - (escort_item.wide / 2)`!
        let bar_rel = root
            .find_child("LevelBar")
            .filter(|b| b.wide > 0)
            .or_else(|| root.find_child("Cart_Tracks").filter(|b| b.wide > 0))
            .or_else(|| root.find_child("ProgressBar").filter(|b| b.wide > 0))
            .map(|b| (b.rel_x, b.wide));
        if let (Some((bar_rx, bar_w)), Some([_, orig_y, orig_w, orig_h])) =
            (bar_rel, self.escort_orig_item_bounds[slot_idx])
        {
            if let Some(item) = root.find_child_mut("EscortItemPanel") {
                let new_x = bar_rx + (bar_w as f32 * frac).round() as i32 - orig_w / 2;
                item.bounds_override = Some([new_x, orig_y, orig_w, orig_h]);
            }
        }
        root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &self.vars_escort,
        );

        root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &self.vars_escort,
            &self.empty_anim,
            &mut self.surface,
            255,
            true,
        );

        // Draw Payload checkpoint nodes along `LevelBar` (`tf_hud_escort.cpp:1080-1108`)!
        if !multiple_trains {
            if let Some(obj) = obj {
                if obj.valid && obj.num_control_points > 0 {
                    let bar = root
                        .find_child("LevelBar")
                        .filter(|b| b.wide > 0)
                        .or_else(|| root.find_child("Cart_Tracks").filter(|b| b.wide > 0))
                        .map(|b| (b.abs_x, b.wide));
                    let tmpl = root
                        .find_child("SimpleControlPointTemplate")
                        .map(|t| (t.abs_y, t.wide, t.tall));
                    if let (Some((bar_x, bar_w)), Some((cp_y, cp_w, cp_h))) = (bar, tmpl) {
                        if bar_w > 0 && cp_w > 0 && cp_h > 0 {
                            let count = (obj.num_control_points as usize).min(8);
                            for i in 0..count {
                                if obj.cp_visible != 0 && (obj.cp_visible & (1u8 << i)) == 0 {
                                    continue;
                                }
                                if obj.cp_in_mini_round != 0 && (obj.cp_in_mini_round & (1u8 << i)) == 0 {
                                    continue;
                                }
                                let dist = obj.path_distance[i];
                                if dist <= 0.001 || dist > 1.01 {
                                    continue;
                                }
                                let cp_x =
                                    bar_x + (bar_w as f32 * dist.clamp(0.0, 1.0)) as i32 - cp_w / 2;
                                let mat = match obj.owner[i] {
                                    3 => "../hud/cart_point_blue",
                                    2 => "../hud/cart_point_red",
                                    _ => "../hud/cart_point_neutral",
                                };
                                if let Some(meta) = self.surface.load_vgui_texture(&self.fs, mat, true) {
                                    self.surface.draw_textured_rect(
                                        cp_x as f32,
                                        cp_y as f32,
                                        cp_w as f32,
                                        cp_h as f32,
                                        [0.0, 0.0, 1.0, 1.0],
                                        meta.tex_id,
                                        VguiColor::WHITE,
                                        VguiBlendMode::Alpha,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_control_points(
        &mut self,
        vw: i32,
        vh: i32,
        pov: Option<PlayerSnapshot>,
        timeline: &DemoTimeline,
        obj: &ObjectiveResourceState,
        cur_tick: i32,
        server_time: f64,
    ) {
        let count = (obj.num_control_points as usize).min(8);
        if count == 0 {
            return;
        }
        // Build multi-row layout from `m_pszCapLayoutInHUD` (e.g. `"3,0 1 2"` on `cp_hadal`)
        // matching `CHudControlPointIcons::PerformLayout` (`hud_controlpointicons.cpp:1020-1170`)!
        let rows = parse_cp_layout_rows(obj);
        if rows.is_empty() {
            return;
        }

        let empty_vars = HashMap::new();
        let empty_anim = HashMap::new();
        // Solve `cp_icon_template` once at (0,0) to obtain exact scaled `wide`/`tall` (`33x33` or `21x21` minmode)
        self.cp_icon_template.bounds_override = None;
        self.cp_icon_template.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &empty_vars,
        );
        let icon_w = self
            .cp_icon_template
            .wide
            .max(VguiScheme::proportional_scale(vh, if self.minmode { 21 } else { 33 }));
        let icon_h = self
            .cp_icon_template
            .tall
            .max(VguiScheme::proportional_scale(vh, if self.minmode { 21 } else { 33 }));
        let sep_w = VguiScheme::proportional_scale(vh, self.cp_icons_cfg.separator_width);
        let sep_h = VguiScheme::proportional_scale(vh, self.cp_icons_cfg.separator_height);
        let height_ofs = VguiScheme::proportional_scale(vh, self.cp_icons_cfg.height_offset);
        let swipe_up = rows.len() > 1;

        let total_h = rows.len() as i32 * icon_h + (rows.len() as i32 - 1) * sep_h + sep_h;
        let base_y = if obj.custom_pos_y >= 0.0 && obj.custom_pos_y <= 1.0 {
            (obj.custom_pos_y * vh as f32).round() as i32
        } else {
            vh - height_ofs - total_h
        };
        let center_x = if obj.custom_pos_x >= 0.0 && obj.custom_pos_x <= 1.0 {
            (obj.custom_pos_x * vw as f32).round() as i32
        } else {
            vw / 2
        };

        // Determine if POV player is currently standing on a CP (`controlpoint_starttouch` / fallback)
        let active_touch_cp: Option<usize> = {
            let idx = timeline.pov_cp_touch.partition_point(|e| e.tick <= cur_tick);
            let from_ev = if idx > 0 {
                let cp_i = timeline.pov_cp_touch[idx - 1].cp;
                if cp_i >= 0 && (cp_i as usize) < count {
                    Some(cp_i as usize)
                } else {
                    None
                }
            } else {
                None
            };
            from_ev.or_else(|| {
                let pteam = pov.map(|p| p.team).unwrap_or(0);
                if pteam == 2 || pteam == 3 {
                    (0..count).find(|&i| {
                        obj.capping_team[i] == pteam
                            && obj.owner[i] != pteam
                            && obj.lazy_cap_perc[i] > 0.01
                            && obj.lazy_cap_perc[i] < 0.999
                    })
                } else {
                    None
                }
            })
        };

        // Record each icon's screen rect + extrusion direction for `ControlPointProgressBar`
        let mut progress_bar_anchor: Option<(usize, i32, i32, i32, i32, u8)> = None; // (cp, x, y, w, h, dir: 0=N,1=NW,2=NE)

        for (row_idx, row) in rows.iter().enumerate() {
            let row_w = row.len() as i32 * icon_w + (row.len() as i32 - 1).max(0) * sep_w;
            let row_x = center_x - row_w / 2;
            let row_y = base_y + row_idx as i32 * (icon_h + sep_h);

            for (pos_idx, &cp) in row.iter().enumerate() {
                let x = row_x + pos_idx as i32 * (icon_w + sep_w);
                let y = row_y;
                let owner = obj.owner[cp];
                let capping = obj.capping_team[cp];
                let locked = obj.is_point_locked(cp);
                let unlock_rem = if obj.unlock_times[cp] > 0.0 {
                    obj.unlock_times[cp] - server_time as f32
                } else {
                    0.0
                };
                let unlock_countdown = unlock_rem > 0.0 && unlock_rem <= 5.0;

                // 1. Base icon from `timeline.materials[m_iTeamIcons]` (`hud_controlpointicons.cpp:290-303`)
                let custom_mat = resolve_cp_material(&timeline.materials, obj.icon_index(cp, owner));
                let mut base_loaded = None;
                if let Some(ref m) = custom_mat {
                    let mat_try = if locked && !unlock_countdown {
                        format!("{m}_locked")
                    } else {
                        m.clone()
                    };
                    base_loaded = self.surface.load_vgui_texture(&self.fs, &mat_try, false);
                    if base_loaded.is_none() && locked && !unlock_countdown {
                        base_loaded = self.surface.load_vgui_texture(&self.fs, m, false);
                    }
                }
                if base_loaded.is_none() {
                    let fallback_mat = match (owner, locked && !unlock_countdown) {
                        (2, true) => "sprites/obj_icons/icon_obj_red_locked",
                        (3, true) => "sprites/obj_icons/icon_obj_blu_locked",
                        (_, true) => "sprites/obj_icons/icon_obj_neutral_locked",
                        (2, false) => "sprites/obj_icons/icon_obj_red",
                        (3, false) => "sprites/obj_icons/icon_obj_blu",
                        (_, false) => "sprites/obj_icons/icon_obj_neutral",
                    };
                    base_loaded = self.surface.load_vgui_texture(&self.fs, fallback_mat, false);
                }
                if let Some(meta) = base_loaded {
                    self.surface.draw_textured_rect(
                        x as f32,
                        y as f32,
                        icon_w as f32,
                        icon_h as f32,
                        [0.0, 0.0, 1.0, 1.0],
                        meta.tex_id,
                        VguiColor::WHITE,
                        VguiBlendMode::Alpha,
                    );
                } else {
                    let col = match owner {
                        2 => VguiColor::rgba(198, 66, 56, 225),
                        3 => VguiColor::rgba(76, 134, 206, 225),
                        _ => VguiColor::rgba(190, 184, 174, 215),
                    };
                    self.surface.draw_rounded_rect(
                        x as f32,
                        y as f32,
                        icon_w as f32,
                        icon_h as f32,
                        3.0,
                        15,
                        col,
                    );
                }

                // 2. Capping progress swipe (`CControlPointIconCapArrow::Paint`, `hud_controlpointicons.cpp:1668-1740`)
                // Exact Valve `C_BaseTeamObjectiveResource::GetCPCapPercentage(i)` (`c_team_objectiveresource.cpp:273-278`):
                // `m_flLazyCapPerc` stores REMAINING cap fraction (`1.0 -> 0.0`), so progress is `1.0 - lazy_cap_perc`!
                let is_capping = capping != 0 && capping != owner;
                let cap_perc = (1.0 - obj.lazy_cap_perc[cp]).clamp(0.0, 1.0);
                if is_capping && cap_perc > 0.001 {
                    let swipe_mat = match (capping, swipe_up) {
                        (3, true) => "sprites/obj_icons/icon_obj_cap_blu_up",
                        (3, false) => "sprites/obj_icons/icon_obj_cap_blu",
                        (2, true) => "sprites/obj_icons/icon_obj_cap_red_up",
                        _ => "sprites/obj_icons/icon_obj_cap_red",
                    };
                    if let Some(meta) = self.surface.load_vgui_texture(&self.fs, swipe_mat, false) {
                        let arrow_head = 15.0f32;
                        let arrow_body = 54.0f32;
                        let box_sz = 33.0f32;
                        let img_sz = arrow_head + arrow_body;
                        let move_uv = (box_sz + arrow_head) / img_sz;
                        let head_uv = arrow_head / img_sz;
                        let (mut u0, mut u1, mut v0, mut v1) = (0.0f32, 1.0f32, 0.0f32, 1.0f32);
                        if swipe_up {
                            let indent = 0.07f32;
                            v0 = lerp_f32(-move_uv - indent, head_uv - indent, cap_perc);
                            v1 = lerp_f32(indent, move_uv - indent, cap_perc);
                        } else {
                            let indent = 0.1f32;
                            let start = 1.0 - indent;
                            let end = 1.0 + indent;
                            let swipe_l2r = (capping % 2) == 0; // RED (2) -> L2R, BLU (3) -> R2L
                            if swipe_l2r {
                                u0 = lerp_f32(start + move_uv, end - head_uv, cap_perc);
                                u1 = lerp_f32(start, 0.0, cap_perc);
                            } else {
                                u0 = lerp_f32(start, 0.0, cap_perc);
                                u1 = lerp_f32(start + move_uv, end - head_uv, cap_perc);
                            }
                        }
                        self.surface.push_clip(x, y, icon_w, icon_h);
                        self.surface.draw_textured_rect(
                            x as f32,
                            y as f32,
                            icon_w as f32,
                            icon_h as f32,
                            [u0, v0, u1, v1],
                            meta.tex_id,
                            VguiColor::WHITE,
                            VguiBlendMode::Alpha,
                        );
                        self.surface.pop_clip();
                    }
                }

                // 3. Per-CP child overlays (`OverlayImage` e.g. `cp_hadal` A/B/C/CORE, `CapPlayerImage`, `CapNumPlayers`)
                let cappers = if is_capping {
                    obj.cappers_for_team(cp, capping)
                } else {
                    0
                };
                let overlay_mat =
                    resolve_cp_material(&timeline.materials, obj.overlay_index(cp, owner));
                // Valve `tf_english.txt`: `"ControlPointIconCappers" "x%numcappers%"`!
                set_i32_var(&mut self.vars_cp, "numcappers", cappers as i32);
                set_i32_var(&mut self.vars_cp, "cappers", cappers as i32);

                self.cp_icon_template.bounds_override = Some([x, y, icon_w, icon_h]);
                if let Some(ov) = self.cp_icon_template.find_child_mut("OverlayImage") {
                    if let Some(ref om) = overlay_mat {
                        ov.visible = true;
                        assign_str_if_changed(&mut ov.image, om);
                        ov.icon_raw_mat = true;
                    } else {
                        ov.visible = false;
                    }
                }
                if let Some(ci) = self.cp_icon_template.find_child_mut("CapPlayerImage") {
                    ci.visible = is_capping && cappers > 0;
                }
                if let Some(cn) = self.cp_icon_template.find_child_mut("CapNumPlayers") {
                    cn.visible = is_capping && cappers > 0;
                }
                if let Some(cd) = self.cp_icon_template.find_child_mut("Countdown") {
                    cd.visible = false;
                }
                if let Some(tlbl) = self.cp_icon_template.find_child_mut("CPTimerLabel") {
                    tlbl.visible = false;
                }
                if let Some(tbg) = self.cp_icon_template.find_child_mut("CPTimerBG") {
                    tbg.visible = false;
                }
                self.cp_icon_template.solve_tree(
                    0,
                    0,
                    vw,
                    vh,
                    vw,
                    vh,
                    &self.scheme,
                    &mut self.surface,
                    &self.localize,
                    &self.vars_cp,
                );
                self.cp_icon_template.paint_tree(
                    &self.fs,
                    &self.scheme,
                    &self.localize,
                    &self.vars_cp,
                    &self.empty_anim,
                    &mut self.surface,
                    255,
                    false,
                );

                // Unlock countdown digit (`1..=5`) centered on icon (`CControlPointCountdown::OnTick`)
                if unlock_countdown {
                    let rem = (unlock_rem.ceil() as i32).clamp(1, 5);
                    let fspec = self.scheme.resolve_font("HudFontMediumBold", vh, true);
                    let txt = format!("{rem}");
                    let (tw, th) = self.surface.fonts.measure_text(&fspec, &txt);
                    let tx = x as f32 + (icon_w as f32 - tw) * 0.5;
                    let ty = y as f32 + (icon_h as f32 - th) * 0.5;
                    self.surface.draw_text(&fspec, tx + 1.0, ty + 1.0, &txt, VguiColor::BLACK);
                    self.surface.draw_text(
                        &fspec,
                        tx,
                        ty,
                        &txt,
                        VguiColor::rgba(235, 226, 202, 255),
                    );
                }

                if active_touch_cp == Some(cp) {
                    let dir = if row_idx == 0 {
                        0u8 // CP_DIR_N
                    } else if ((pos_idx + 1) as f32 / row.len().max(1) as f32) > 0.5 {
                        2u8 // CP_DIR_NE
                    } else {
                        1u8 // CP_DIR_NW
                    };
                    progress_bar_anchor = Some((cp, x, y, icon_w, icon_h, dir));
                }
            }
        }

        // 4. Stand-on-point Circular `ControlPointProgressBar` (`hud_controlpointicons.cpp:1404-1535`)
        if let Some((cp, ix, iy, iw, ih, dir)) = progress_bar_anchor {
            let pteam = pov.map(|p| p.team).unwrap_or(0);
            let capping = obj.capping_team[cp];
            let owner = obj.owner[cp];
            let blocked = (obj.cp_blocked & (1u8 << cp)) != 0;
            let show_ring = !blocked && capping != 0 && capping != owner && capping == pteam;

            // Solve unpinned dimensions first
            self.cp_progress_bar_root.bounds_override = None;
            self.cp_progress_bar_root.visible = true;
            self.cp_progress_bar_root.solve_tree(
                0,
                0,
                vw,
                vh,
                vw,
                vh,
                &self.scheme,
                &mut self.surface,
                &self.localize,
                &empty_vars,
            );
            let pb_w = self.cp_progress_bar_root.wide;
            let pb_h = self.cp_progress_bar_root.tall;

            let (px, py) = match dir {
                2 => {
                    // CP_DIR_NE (right side of lower-row icon)
                    if let Some(td) = self.cp_progress_bar_root.find_child_mut("Teardrop") {
                        td.visible = false;
                    }
                    if let Some(tds) = self.cp_progress_bar_root.find_child_mut("TeardropSide") {
                        tds.visible = true;
                        apply_icon_key(tds, "cappoint_progressbar_teardrop_right", &self.mod_textures);
                    }
                    (ix + iw - (pb_w - iw) / 4, iy + (ih - pb_h) / 2)
                }
                1 => {
                    // CP_DIR_NW (left side of lower-row icon)
                    if let Some(td) = self.cp_progress_bar_root.find_child_mut("Teardrop") {
                        td.visible = false;
                    }
                    if let Some(tds) = self.cp_progress_bar_root.find_child_mut("TeardropSide") {
                        tds.visible = true;
                        apply_icon_key(tds, "cappoint_progressbar_teardrop_left", &self.mod_textures);
                    }
                    (ix - pb_w + (pb_w - iw) / 4, iy + (ih - pb_h) / 2)
                }
                _ => {
                    // CP_DIR_N (centered directly above CP icon!)
                    if let Some(td) = self.cp_progress_bar_root.find_child_mut("Teardrop") {
                        td.visible = true;
                    }
                    if let Some(tds) = self.cp_progress_bar_root.find_child_mut("TeardropSide") {
                        tds.visible = false;
                    }
                    (ix - (pb_w - iw) / 2, iy - pb_h)
                }
            };

            if let Some(pb) = self.cp_progress_bar_root.find_child_mut("ProgressBar") {
                pb.visible = show_ring;
                pb.progress = (1.0 - obj.lazy_cap_perc[cp]).clamp(0.0, 1.0);
                pb.reverse_progress = true;
                pb.bg_image = match capping {
                    2 => "progress_bar_red",
                    3 => "progress_bar_blu",
                    _ => "progress_bar",
                }
                .to_owned();
                pb.fg_image = match owner {
                    2 => "progress_bar_red",
                    3 => "progress_bar_blu",
                    _ => "progress_bar",
                }
                .to_owned();
            }
            if let Some(blk) = self.cp_progress_bar_root.find_child_mut("Blocked") {
                blk.visible = !show_ring;
            }
            if let Some(txt) = self.cp_progress_bar_root.find_child_mut("ProgressText") {
                txt.visible = !show_ring;
                txt.label_text = if obj.is_point_locked(cp) {
                    "#Team_Capture_NotNow"
                } else if blocked {
                    "#Team_Blocking_Capture"
                } else if owner == pteam {
                    "#Team_Capture_OwnPoint"
                } else {
                    "#Team_Capture_NotNow"
                }
                .to_owned();
            }

            self.cp_progress_bar_root.bounds_override = Some([px, py, pb_w, pb_h]);
            self.cp_progress_bar_root.solve_tree(
                0,
                0,
                vw,
                vh,
                vw,
                vh,
                &self.scheme,
                &mut self.surface,
                &self.localize,
                &empty_vars,
            );
            self.cp_progress_bar_root.paint_tree(
                &self.fs,
                &self.scheme,
                &self.localize,
                &empty_vars,
                &empty_anim,
                &mut self.surface,
                255,
                false,
            );
        }
    }

    /// Exact Valve `CHudBaseDeathNotice::Paint` (`hud_basedeathnotice.cpp:124-260`) +
    /// `CTFHudDeathNotice` (`tf_hud_deathnotice.cpp`) driven by `timeline.feed_events`!
    fn paint_death_notices(
        &mut self,
        vw: i32,
        vh: i32,
        tl: &DemoTimeline,
        cur_tick: i32,
        pov_team: u8,
        spectator_top_bar_h: i32,
    ) {
        let max_notices = self.death_notice_cfg.max_notices;
        let line_height_prop = self.death_notice_cfg.line_height;
        let line_spacing_prop = self.death_notice_cfg.line_spacing;
        let corner_radius_prop = self.death_notice_cfg.corner_radius;
        let right_justify = self.death_notice_cfg.right_justify;
        let local_player_color = self.death_notice_cfg.local_player_color;
        let icon_color = self.death_notice_cfg.icon_color;
        let team_red = self.death_notice_cfg.team_red;
        let team_blue = self.death_notice_cfg.team_blue;
        let local_bg = self.death_notice_cfg.local_bg;
        let base_bg = self.death_notice_cfg.base_bg;
        let tick_dt = tl.tick_interval.max(0.005);
        let base_window_ticks = (6.0 / tick_dt) as i32;
        let local_window_ticks = (12.0 / tick_dt) as i32; // Valve `RetireExpiredDeathNotices` 2x for local player

        // Build unified active feed items with ZERO heap allocations on the standard `tl.feed_events` path.
        const MAX_INLINE_FEED: usize = 32;
        let cap_notices = max_notices.min(MAX_INLINE_FEED);
        let mut active_arr: [Option<&HudFeedEvent>; MAX_INLINE_FEED] = [None; MAX_INLINE_FEED];
        let mut active_len = 0usize;
        let mut synth: Vec<HudFeedEvent> = Vec::new();
        if !tl.feed_events.is_empty() {
            let end = tl.feed_events.partition_point(|e| e.tick <= cur_tick);
            let min_t = cur_tick - local_window_ticks;
            let start = tl.feed_events[..end].partition_point(|e| e.tick < min_t);
            let pov_e = tl.pov_entity_id.map(|p| p as u8).unwrap_or(0);
            for ev in &tl.feed_events[start..end] {
                if matches!(ev.kind, HudFeedKind::StreakBanner | HudFeedKind::StreakEndedBanner) {
                    continue;
                }
                if ev.silent_kill && (pov_e == 0 || ev.killer_entity != pov_e) {
                    continue;
                }
                if should_hide_feign_notice(
                    ev.death_flags,
                    ev.victim_entity,
                    ev.victim_team,
                    pov_e,
                    pov_team,
                ) {
                    continue;
                }
                let age = cur_tick - ev.tick;
                let max_age = if ev.local_involved {
                    local_window_ticks
                } else {
                    base_window_ticks
                };
                if age >= 0 && age <= max_age {
                    if active_len == MAX_INLINE_FEED {
                        let drop_pos = (0..active_len)
                            .find(|&k| active_arr[k].is_some_and(|e| !e.local_involved))
                            .unwrap_or(0);
                        for k in drop_pos + 1..active_len {
                            active_arr[k - 1] = active_arr[k];
                        }
                        active_len -= 1;
                    }
                    active_arr[active_len] = Some(ev);
                    active_len += 1;
                }
            }
        } else if !tl.kills.is_empty() {
            let end = tl.kills.partition_point(|k| k.tick <= cur_tick);
            let start = end.saturating_sub(cap_notices * 2);
            for k in &tl.kills[start..end] {
                let is_local = tl.pov_entity_id.map_or(false, |pe| {
                    let pe8 = pe as u8;
                    pe8 == k.attacker_entity || pe8 == k.assister_entity || pe8 == k.victim_entity
                });
                let max_age = if is_local {
                    local_window_ticks
                } else {
                    base_window_ticks
                };
                if cur_tick - k.tick <= max_age {
                    synth.push(HudFeedEvent {
                        tick: k.tick,
                        kind: HudFeedKind::Kill,
                        killer_name: k.attacker.clone(),
                        assister_name: k.assister.clone(),
                        victim_name: k.victim.clone(),
                        weapon_or_info: k.weapon.clone(),
                        killer_entity: k.attacker_entity,
                        assister_entity: k.assister_entity,
                        victim_entity: k.victim_entity,
                        killer_team: k.attacker_team,
                        assister_team: k.assister_team,
                        victim_team: k.victim_team,
                        local_involved: is_local,
                        custom_kill: k.custom_kill,
                        damage_bits: k.damage_bits,
                        death_flags: k.death_flags,
                        crit_type: k.crit_type,
                        streak_count: k.kill_streak_wep,
                        penetrate_count: k.penetrate_count,
                        silent_kill: k.silent_kill,
                        extra_int: 0,
                    });
                }
            }
            for ev in &synth {
                if active_len < MAX_INLINE_FEED {
                    active_arr[active_len] = Some(ev);
                    active_len += 1;
                }
            }
        }

        // Exact Valve `RetireExpiredDeathNotices`: drop oldest NON-local rows first when > max_notices!
        while active_len > cap_notices {
            let drop_pos = (0..active_len)
                .find(|&k| active_arr[k].is_some_and(|e| !e.local_involved))
                .unwrap_or(0);
            for k in drop_pos + 1..active_len {
                active_arr[k - 1] = active_arr[k];
            }
            active_len -= 1;
        }
        if active_len == 0 {
            return;
        }

        let wide = crate::vgui2::layout::compute_wide(
            Some(&self.death_notice_cfg.wide),
            Some(&self.death_notice_cfg.tall),
            vw,
            vw,
            vh,
            vh,
            true,
            false,
        );
        let tall = crate::vgui2::layout::compute_tall(
            Some(&self.death_notice_cfg.tall),
            Some(&self.death_notice_cfg.wide),
            vh,
            vw,
            vh,
            vh,
            true,
            false,
        );
        let base_x = compute_pos(Some(&self.death_notice_cfg.xpos), 0, wide, vw, vh, true);
        // Exact Valve `CHudBaseDeathNotice::Paint` + `TFViewport::GetDeathMessageStartHeight()`
        // (`hud_basedeathnotice.cpp:135`, `tf_viewport.cpp:421-435`): `ypos + YRES(2) + TopBar.tall`.
        let y_start = VguiScheme::proportional_scale(vh, 2) + spectator_top_bar_h;
        let base_y = compute_pos(Some(&self.death_notice_cfg.ypos), 0, tall, vh, vh, true) + y_start;
        let line_h = VguiScheme::proportional_scale(vh, line_height_prop).max(14) as f32;
        let bg_h = (line_h - 2.0).max(8.0);
        let line_sp = VguiScheme::proportional_scale(vh, line_spacing_prop).max(2) as f32;
        let corner_r = VguiScheme::proportional_scale(vh, corner_radius_prop).max(0) as f32;
        let x_margin = VguiScheme::proportional_scale(vh, 10).max(6) as f32;

        let fspec = self
            .scheme
            .resolve_font(&self.death_notice_cfg.text_font, vh, true);
        let (space_w, text_h) = self.surface.fonts.measure_text(&fspec, " ");
        let gap = space_w.max(4.0);
        let plus_str = " + ";
        let (plus_w, _) = self.surface.fonts.measure_text(&fspec, plus_str);
        let icon_h = (line_h - 2.0).max(10.0);

        for (i, ev_opt) in active_arr[..active_len].iter().enumerate() {
            let Some(&ev) = ev_opt.as_ref() else {
                continue;
            };
            let is_local = ev.local_involved;
            let atk_raw = sanitize_display_name(&ev.killer_name);
            let ast_raw = sanitize_display_name(&ev.assister_name);
            let vic_raw = sanitize_display_name(&ev.victim_name);

            let neutral_c = if is_local {
                local_player_color
            } else {
                icon_color
            };
            let team_c = |team: u8| -> VguiColor {
                match team {
                    2 => team_red,
                    3 => team_blue,
                    _ => neutral_c,
                }
            };

            let y = base_y as f32 + (line_h + line_sp) * i as f32;
            let ty = (y + (line_h - text_h) * 0.5).round();
            let bg_col = if is_local { local_bg } else { base_bg };

            match ev.kind {
                HudFeedKind::Domination | HudFeedKind::Revenge => {
                    let mid_phrase = if ev.kind == HudFeedKind::Domination {
                        " is DOMINATING "
                    } else {
                        " got REVENGE on "
                    };
                    let icon_opt = self.lookup_kill_icon("leaderboard_dominated", is_local, icon_h * 0.9);
                    let icon_w = icon_opt.map(|(_, _, w, _)| w + gap).unwrap_or(0.0);
                    let (kw, _) = self.surface.fonts.measure_text(&fspec, &atk_raw);
                    let (mw, _) = self.surface.fonts.measure_text(&fspec, mid_phrase);
                    let (vw_t, _) = self.surface.fonts.measure_text(&fspec, &vic_raw);
                    let total_w = icon_w + kw + mw + vw_t + x_margin * 2.0;
                    let x = if right_justify {
                        (base_x + wide) as f32 - total_w
                    } else {
                        base_x as f32
                    };
                    self.surface
                        .draw_rounded_rect(x, y + 1.0, total_w, bg_h, corner_r, 15, bg_col);
                    let mut cx = x + x_margin;
                    if let Some((tid, uv, iw, ih)) = icon_opt {
                        self.surface.draw_textured_rect(
                            cx,
                            y + (line_h - ih) * 0.5,
                            iw,
                            ih,
                            uv,
                            tid,
                            VguiColor::WHITE,
                            VguiBlendMode::Alpha,
                        );
                        cx += iw + gap;
                    }
                    self.surface.draw_text(&fspec, cx, ty, &atk_raw, team_c(ev.killer_team));
                    cx += kw;
                    self.surface.draw_text(&fspec, cx, ty, mid_phrase, neutral_c);
                    cx += mw;
                    self.surface.draw_text(&fspec, cx, ty, &vic_raw, team_c(ev.victim_team));
                    continue;
                }
                HudFeedKind::PointCaptured | HudFeedKind::CaptureBlocked | HudFeedKind::FlagEvent => {
                    let cp_res = self.localize.resolve_text(&ev.victim_name, &self.empty_vars);
                    let cp_localized = sanitize_display_name(cp_res.as_ref());
                    let (icon_key, action_txt) = match ev.kind {
                        HudFeedKind::PointCaptured => (
                            if ev.killer_team == 2 {
                                "redcapture"
                            } else {
                                "bluecapture"
                            },
                            format!(" captured {cp_localized}"),
                        ),
                        HudFeedKind::CaptureBlocked => (
                            if ev.killer_team == 2 {
                                "reddefend"
                            } else {
                                "bluedefend"
                            },
                            format!(" defended {cp_localized}"),
                        ),
                        HudFeedKind::FlagEvent => {
                            let act = match ev.extra_int {
                                1 => " picked up the intelligence!",
                                2 => " captured the intelligence!",
                                3 => " defended the intelligence!",
                                4 => " dropped the intelligence!",
                                _ => " returned the intelligence!",
                            };
                            let ik = if ev.extra_int == 3 {
                                if ev.killer_team == 2 { "reddefend" } else { "bluedefend" }
                            } else if ev.killer_team == 2 {
                                "redcapture"
                            } else {
                                "bluecapture"
                            };
                            (ik, act.to_owned())
                        }
                        _ => unreachable!(),
                    };
                    // Exact Valve `CHudBaseDeathNotice::Paint` order:
                    // `[player_name] [redcapture/bluecapture/reddefend/bluedefend] [captured/defended CP]`!
                    let icon_opt = self.lookup_kill_icon(icon_key, is_local, icon_h);
                    let icon_w = icon_opt.map(|(_, _, w, _)| w + gap * 2.0).unwrap_or(gap);
                    let (kw, _) = self.surface.fonts.measure_text(&fspec, &atk_raw);
                    let act_trimmed = action_txt.trim_start();
                    let (aw, _) = self.surface.fonts.measure_text(&fspec, act_trimmed);
                    let total_w = kw + icon_w + aw + x_margin * 2.0;
                    let x = if right_justify {
                        (base_x + wide) as f32 - total_w
                    } else {
                        base_x as f32
                    };
                    self.surface
                        .draw_rounded_rect(x, y + 1.0, total_w, bg_h, corner_r, 15, bg_col);
                    let mut cx = x + x_margin;
                    self.surface.draw_text(&fspec, cx, ty, &atk_raw, team_c(ev.killer_team));
                    cx += kw;
                    if let Some((tid, uv, iw, ih)) = icon_opt {
                        cx += gap;
                        self.surface.draw_textured_rect(
                            cx,
                            y + (line_h - ih) * 0.5,
                            iw,
                            ih,
                            uv,
                            tid,
                            VguiColor::WHITE,
                            VguiBlendMode::Alpha,
                        );
                        cx += iw + gap;
                    } else {
                        cx += gap;
                    }
                    self.surface.draw_text(&fspec, cx, ty, act_trimmed, neutral_c);
                    continue;
                }
                _ => {}
            }

            // Kill & ObjectDestroyed rows (`tf_hud_deathnotice.cpp:360-760`)
            let is_obj = ev.kind == HudFeedKind::ObjectDestroyed;
            let obj_vic_label = if is_obj {
                let bname = match ev.extra_int {
                    0 => "Dispenser",
                    1 => "Teleporter",
                    2 => "Sentry Gun",
                    3 => "Sapper",
                    _ => "Building",
                };
                if vic_raw.is_empty() {
                    bname.to_owned()
                } else {
                    format!("{bname} ({vic_raw})")
                }
            } else {
                String::new()
            };

            let is_world_or_suicide = !is_obj
                && (ev.killer_entity == 0 || ev.killer_entity == ev.victim_entity || atk_raw.is_empty());
            let is_fall_death = is_world_or_suicide && (ev.damage_bits & 32) != 0; // DMG_FALL
            let is_plain_suicide = is_world_or_suicide
                && !is_fall_death
                && (ev.weapon_or_info.eq_ignore_ascii_case("world")
                    || ev.weapon_or_info.eq_ignore_ascii_case("worldspawn")
                    || ev.weapon_or_info.eq_ignore_ascii_case("suicide")
                    || ev.weapon_or_info.eq_ignore_ascii_case("trigger_hurt"));
            let is_assisted_suicide =
                is_world_or_suicide && !ast_raw.is_empty() && ev.assister_entity != ev.victim_entity;

            let (left_primary, left_assister, right_primary, right_suffix, right_team) = if is_obj {
                (
                    atk_raw.as_ref(),
                    ast_raw.as_ref(),
                    obj_vic_label.as_str(),
                    "",
                    ev.victim_team,
                )
            } else if is_assisted_suicide {
                (
                    ast_raw.as_ref(),
                    "",
                    vic_raw.as_ref(),
                    " finished off",
                    ev.victim_team,
                )
            } else if is_fall_death {
                (
                    "",
                    "",
                    vic_raw.as_ref(),
                    " fell to a clumsy, painful death",
                    ev.victim_team,
                )
            } else if is_plain_suicide {
                (
                    "",
                    "",
                    vic_raw.as_ref(),
                    " bid farewell, cruel world!",
                    ev.victim_team,
                )
            } else if is_world_or_suicide {
                ("", "", vic_raw.as_ref(), "", ev.victim_team)
            } else {
                (
                    atk_raw.as_ref(),
                    ast_raw.as_ref(),
                    vic_raw.as_ref(),
                    "",
                    ev.victim_team,
                )
            };
            let left_team = if is_assisted_suicide {
                ev.assister_team
            } else {
                ev.killer_team
            };

            let (atk_w, _) = self.surface.fonts.measure_text(&fspec, left_primary);
            let (ast_w, _) = if left_assister.is_empty() {
                (0.0, 0.0)
            } else {
                self.surface.fonts.measure_text(&fspec, left_assister)
            };
            let (vic_w, _) = self.surface.fonts.measure_text(&fspec, right_primary);
            let (suf_w, _) = if right_suffix.is_empty() {
                (0.0, 0.0)
            } else {
                self.surface.fonts.measure_text(&fspec, right_suffix)
            };

            // Killstreak indicator (`<n> >`) displayed next to attacker (`tf_hud_deathnotice.cpp`)
            let mut ks_buf = [0u8; 16];
            let ks_str: &str = if !is_world_or_suicide && ev.streak_count > 0 {
                fmt_u32_stack(&mut ks_buf, ev.streak_count as u32)
            } else {
                ""
            };
            let ks_icon_opt = if !ks_str.is_empty() {
                let ks_key = if is_local {
                    "leaderboard_streak_dneg"
                } else {
                    "leaderboard_streak"
                };
                self.lookup_kill_icon(ks_key, is_local, icon_h)
            } else {
                None
            };
            let (ks_txt_w, _) = if !ks_str.is_empty() {
                self.surface.fonts.measure_text(&fspec, ks_str)
            } else {
                (0.0, 0.0)
            };
            let ks_total_w = if !ks_str.is_empty() {
                gap + ks_txt_w + ks_icon_opt.map(|(_, _, w, _)| w + 1.0).unwrap_or(0.0)
            } else {
                0.0
            };

            // Resolve weapon / custom_kill icon (`headshot`, `backstab`, `skull_tf`, etc.)
            let resolved_key = if (ev.damage_bits & (1 << 16)) != 0 {
                // DMG_NERVEGAS -> environmental sawblade/train (`tf_hud_deathnotice.cpp:1115`)
                "saw_kill".to_owned()
            } else {
                resolve_kill_icon_key(
                    &ev.weapon_or_info,
                    ev.custom_kill,
                    ev.penetrate_count,
                    is_plain_suicide || is_fall_death,
                )
            };
            let icon_opt = self
                .lookup_kill_icon(&resolved_key, is_local, icon_h)
                .or_else(|| self.lookup_kill_icon(&ev.weapon_or_info, is_local, icon_h))
                .or_else(|| {
                    if is_world_or_suicide {
                        self.lookup_kill_icon("skull_tf", is_local, icon_h)
                    } else {
                        None
                    }
                });
            let crit_opt = if ev.crit_type >= 1 {
                self.lookup_kill_icon("crit", is_local, line_h * 1.15)
            } else {
                None
            };
            let fallback_txt = if icon_opt.is_none() {
                format!("[{}]", ev.weapon_or_info)
            } else {
                String::new()
            };
            let (mid_w, _mid_h) = if let Some((_, _, iw, ih)) = icon_opt {
                (iw, ih)
            } else {
                self.surface.fonts.measure_text(&fspec, &fallback_txt)
            };

            let left_total_w = if left_primary.is_empty() {
                0.0
            } else if left_assister.is_empty() {
                atk_w + ks_total_w + gap
            } else {
                atk_w + plus_w + ast_w + ks_total_w + gap
            };
            let assisted_suf = right_suffix.trim_start();
            let (assisted_suf_w, _) = if is_assisted_suicide {
                self.surface.fonts.measure_text(&fspec, assisted_suf)
            } else {
                (0.0, 0.0)
            };
            let total_w = if is_assisted_suicide {
                left_total_w + assisted_suf_w + gap + vic_w + x_margin * 2.0
            } else {
                left_total_w + mid_w + gap + vic_w + suf_w + x_margin * 2.0
            };
            let x = if right_justify {
                (base_x + wide) as f32 - total_w
            } else {
                base_x as f32
            };

            self.surface
                .draw_rounded_rect(x, y + 1.0, total_w, bg_h, corner_r, 15, bg_col);

            let mut cx = x + x_margin;
            if !left_primary.is_empty() {
                self.surface.draw_text(&fspec, cx, ty, left_primary, team_c(left_team));
                cx += atk_w;
                if !left_assister.is_empty() {
                    // Exact Valve `CTFDeathNotice::FireGameEvent` (`tf_hud_deathnotice.cpp:873`):
                    // formats `"%s + %s"` in a single team-colored killer string (`team_c(left_team)`).
                    self.surface.draw_text(&fspec, cx, ty, plus_str, team_c(left_team));
                    cx += plus_w;
                    self.surface
                        .draw_text(&fspec, cx, ty, left_assister, team_c(ev.assister_team));
                    cx += ast_w;
                }
                if !ks_str.is_empty() {
                    cx += gap;
                    self.surface.draw_text(&fspec, cx, ty, ks_str, neutral_c);
                    cx += ks_txt_w;
                    if let Some((ktid, kuv, kiw, kih)) = ks_icon_opt {
                        self.surface.draw_textured_rect(
                            cx + 1.0,
                            y + (line_h - kih) * 0.5,
                            kiw,
                            kih,
                            kuv,
                            ktid,
                            VguiColor::WHITE,
                            VguiBlendMode::Alpha,
                        );
                        cx += kiw + 1.0;
                    }
                }
                cx += gap;
            }

            if is_assisted_suicide {
                self.surface
                    .draw_text(&fspec, cx, ty, assisted_suf, neutral_c);
                cx += assisted_suf_w + gap;
                self.surface
                    .draw_text(&fspec, cx, ty, right_primary, team_c(right_team));
                continue;
            }

            // Crit glow behind weapon icon (`m_iconCrit`)
            if let Some((ctid, cuv, ciw, cih)) = crit_opt {
                let crit_x = cx + (mid_w - ciw) * 0.5;
                let crit_y = y + (line_h - cih) * 0.5;
                self.surface.draw_textured_rect(
                    crit_x,
                    crit_y,
                    ciw,
                    cih,
                    cuv,
                    ctid,
                    VguiColor::WHITE,
                    VguiBlendMode::Alpha,
                );
            }

            if let Some((tex_id, uv, iw, ih)) = icon_opt {
                let iy = y + (line_h - ih) * 0.5;
                let tint = if is_local && self.has_dneg_icon(&resolved_key) {
                    VguiColor::WHITE
                } else {
                    neutral_c
                };
                self.surface.draw_textured_rect(
                    cx,
                    iy,
                    iw,
                    ih,
                    uv,
                    tex_id,
                    tint,
                    VguiBlendMode::Alpha,
                );
            } else {
                self.surface.draw_text(&fspec, cx, ty, &fallback_txt, neutral_c);
            }
            cx += mid_w + gap;
            self.surface
                .draw_text(&fspec, cx, ty, right_primary, team_c(right_team));
            if !right_suffix.is_empty() {
                cx += vic_w;
                self.surface.draw_text(&fspec, cx, ty, right_suffix, neutral_c);
            }
        }
    }

    fn has_dneg_icon(&self, key: &str) -> bool {
        let k = key.trim().to_ascii_lowercase();
        self.mod_textures
            .get(&k)
            .or_else(|| k.strip_prefix("tf_weapon_").and_then(|s| self.mod_textures.get(s)))
            .map_or(false, |e| !e.dnegfile.is_empty())
    }

    /// Top-center Killstreak Milestone & Streak-Ended Banner (`resource/ui/hudkillstreaknotice.res`).
    fn paint_killstreak_notice(&mut self, vw: i32, vh: i32, tl: &DemoTimeline, cur_time: f64) {
        if tl.feed_events.is_empty() {
            return;
        }
        let tick_dt = tl.tick_interval.max(0.001) as f64;
        let max_t = (cur_time / tick_dt).floor() as i32;
        let min_t = ((cur_time - 6.0) / tick_dt).floor() as i32;
        let end = tl.feed_events.partition_point(|e| e.tick <= max_t);
        let start = tl.feed_events[..end].partition_point(|e| e.tick < min_t);

        let active_ev = tl.feed_events[start..end]
            .iter()
            .rev()
            .find(|e| matches!(e.kind, HudFeedKind::StreakBanner | HudFeedKind::StreakEndedBanner))
            .cloned();
        let Some(ev) = active_ev else {
            return;
        };

        let tier: u8 = if ev.streak_count >= 20 {
            3
        } else if ev.streak_count >= 15 {
            2
        } else if ev.streak_count >= 10 {
            1
        } else {
            0
        };
        // Exact Valve `cl_hud_killstreak_display_time` (default `3.0s`) and
        // `cl_hud_killstreak_display_alpha` (default `200 / 255`): holds cleanly, then fades smoothly.
        let duration = if ev.kind == HudFeedKind::StreakEndedBanner {
            4.0f32
        } else {
            4.0 + tier as f32 * 0.5
        };
        let age = (cur_time - ev.tick as f64 * tick_dt) as f32;
        if age < 0.0 || age >= duration {
            return;
        }
        let fade_len = 2.0f32;
        let fade_start = (duration - fade_len).max(0.0);
        let alpha_f = if age <= fade_start {
            1.0
        } else {
            (1.0 - (age - fade_start) / fade_len).clamp(0.0, 1.0)
        };
        let alpha = (alpha_f * 200.0).round() as u8;
        if alpha == 0 {
            return;
        }

        let empty_vars = HashMap::new();
        self.killstreak_notice_root.solve_tree(
            0,
            0,
            vw,
            vh,
            vw,
            vh,
            &self.scheme,
            &mut self.surface,
            &self.localize,
            &empty_vars,
        );

        let (bx, by, bw, bh, font_name) = {
            let sp = self.killstreak_notice_root.find_child("SplashLabel");
            let bg = self.killstreak_notice_root.find_child("Background");
            let bx = sp
                .or(bg)
                .map(|n| n.abs_x)
                .unwrap_or((vw - VguiScheme::proportional_scale(vh, 500)) / 2);
            let by = sp
                .or(bg)
                .map(|n| n.abs_y)
                .unwrap_or(VguiScheme::proportional_scale(vh, 50));
            let bw = sp
                .or(bg)
                .map(|n| n.wide)
                .filter(|&w| w > 0)
                .unwrap_or(VguiScheme::proportional_scale(vh, 500));
            let bh = sp
                .or(bg)
                .map(|n| n.tall)
                .filter(|&h| h > 0)
                .unwrap_or(VguiScheme::proportional_scale(vh, 50));
            let fn_name = sp
                .map(|n| n.font_name.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "HudFontSmallestBold".to_owned());
            (bx, by, bw, bh, fn_name)
        };

        let tier_col = match tier {
            0 => VguiColor::rgba(112, 176, 74, 255),  // Green (5)
            1 => VguiColor::rgba(207, 106, 50, 255),  // Orange (10)
            2 => VguiColor::rgba(134, 80, 172, 255),  // Purple (15)
            _ => VguiColor::rgba(255, 215, 0, 255),   // Gold (20+)
        }
        .scale_alpha(alpha);
        let team_c = |t: u8| -> VguiColor {
            match t {
                2 => self.death_notice_cfg.team_red.scale_alpha(alpha),
                3 => self.death_notice_cfg.team_blue.scale_alpha(alpha),
                _ => VguiColor::rgba(235, 226, 202, alpha),
            }
        };
        let tan = VguiColor::rgba(235, 226, 202, alpha);

        let fspec = self.scheme.resolve_font(&font_name, vh, true);
        // Valve `CTFStreakNotice` (`tf_hud_deathnotice.cpp:235,495`) uses `MAX_PLAYER_NAME_LENGTH/2` (15 chars)
        let trunc15 = |s: &str| -> String {
            sanitize_display_name(s)
                .chars()
                .take(15)
                .collect::<String>()
                .to_uppercase()
        };
        let killer = trunc15(&ev.killer_name);
        let victim = trunc15(&ev.victim_name);
        let streak_txt = format!(" {}", ev.streak_count);

        // Exact Valve `#Msg_KillStreak1..5` color spans (`\x02` team, `\x01` tan, `\x03` tier_col)
        let spans: Vec<(String, VguiColor)> = if ev.kind == HudFeedKind::StreakEndedBanner {
            vec![
                (killer, team_c(ev.killer_team)),
                (" ENDED ".to_owned(), tan),
                (format!("{victim}'S"), team_c(ev.victim_team)),
                (" KILLSTREAK".to_owned(), tan),
                (streak_txt, tan),
            ]
        } else {
            let (mid_tan, tier_word) = match tier {
                0 => (" IS ON A ", "KILLING SPREE"),
                1 => (" IS ", "UNSTOPPABLE"),
                2 => (" IS ON A ", "RAMPAGE"),
                _ => (" IS ", "GOD-LIKE"),
            };
            vec![
                (killer, team_c(ev.killer_team)),
                (mid_tan.to_owned(), tan),
                (tier_word.to_owned(), tier_col),
                (streak_txt, tier_col),
            ]
        };

        let th = fspec.tall_px.max(6) as f32;
        let icon_opt = self.lookup_kill_icon("leaderboard_streak", false, th * 1.05);
        let mut total_w = icon_opt.map(|(_, _, iw, _)| iw + 3.0).unwrap_or(0.0);
        let widths: Vec<f32> = spans
            .iter()
            .map(|(s, _)| {
                let (w, _) = self.surface.fonts.measure_text(&fspec, s);
                total_w += w;
                w
            })
            .collect();

        // Exact Valve `CTFStreakNotice::Paint` (`tf_hud_deathnotice.cpp:183-195`):
        // `SizeToContents()` shrinks label to `th` at top `m_nLabelYPos` (NOT vertically centered in `bh = 50`!)
        let _ = bh;
        let mut cx = bx as f32 + (bw as f32 - total_w) * 0.5;
        let cy = by as f32;
        let shadow_c = VguiColor::rgba(0, 0, 0, ((alpha as u16 * 200) / 255) as u8);
        let sh_ofs = VguiScheme::proportional_scale(vh, 1).max(1) as f32;
        for ((txt, col), w) in spans.iter().zip(widths.iter()) {
            self.surface
                .draw_text(&fspec, cx + sh_ofs, cy + sh_ofs, txt, shadow_c);
            self.surface.draw_text(&fspec, cx, cy, txt, *col);
            cx += *w;
        }
        if let Some((tid, uv, iw, ih)) = icon_opt {
            self.surface.draw_textured_rect(
                cx + 2.0,
                cy + (th - ih) * 0.5,
                iw,
                ih,
                uv,
                tid,
                VguiColor::WHITE.scale_alpha(alpha),
                VguiBlendMode::Alpha,
            );
        }
    }

    /// Exact Valve `CHudDamageIndicator::Paint` (`tf_hud_damageindicator.cpp:150-300`):
    /// rotated additive red directional damage arcs (`VGUI/damageindicator`).
    fn paint_damage_indicators(&mut self, vw: i32, vh: i32, input: &HudRenderInput<'_>, cur_time: f64) {
        let tl = input.timeline;
        if tl.damage_indicators.is_empty() {
            return;
        }
        let cfg = self.damage_ind_cfg.clone();
        let tick_dt = tl.tick_interval.max(0.001) as f64;
        let max_t = input.cur_tick.floor() as i32;
        let min_t = (input.cur_tick - (cfg.max_time as f64 + 0.1) / tick_dt).floor() as i32;
        let start = tl.damage_indicators.partition_point(|e| e.tick < min_t);
        if start >= tl.damage_indicators.len() || tl.damage_indicators[start].tick > max_t {
            return;
        }
        let Some(meta) = self
            .surface
            .load_vgui_texture(&self.fs, "vgui/damageindicator", false)
        else {
            return;
        };

        let sc_f = |v: f32| (v * vh as f32) / 480.0;
        let min_w = sc_f(cfg.min_width);
        let max_w = sc_f(cfg.max_width);
        let min_h = sc_f(cfg.min_height);
        let max_h = sc_f(cfg.max_height);
        let start_r = sc_f(cfg.start_radius);
        let end_r = sc_f(cfg.end_radius);

        // Horizontal camera forward & right vectors (`tf_hud_damageindicator.cpp:156-160`)
        let fwd_raw = source_angles_forward(input.cam_pitch, input.cam_yaw);
        let flen = (fwd_raw[0] * fwd_raw[0] + fwd_raw[1] * fwd_raw[1]).sqrt().max(1e-5);
        let fwd = [fwd_raw[0] / flen, fwd_raw[1] / flen];
        // Cross(up(0,0,1), forward(fx,fy,0)) = (-fy, fx, 0) (matches Valve `CrossProduct(up, forward, right)`)
        let right = [-fwd[1], fwd[0]];

        for ev in &tl.damage_indicators[start..] {
            if ev.tick > max_t {
                break;
            }
            let start_time = ev.tick as f64 * tick_dt;
            let dt = (cur_time - start_time) as f32;
            if dt < 0.0 {
                continue;
            }
            let dmg_f = (ev.damage as f32).clamp(0.0, cfg.max_damage);
            let t_dmg = dmg_f / cfg.max_damage.max(1.0);
            let lifetime = lerp_f32(cfg.min_time, cfg.max_time, t_dmg).max(0.1);
            if dt >= lifetime {
                continue;
            }

            let pct = (dt / lifetime).clamp(0.0, 1.0);
            let alpha_f = if pct <= cfg.fade_out_pct {
                1.0
            } else {
                1.0 - ((pct - cfg.fade_out_pct) / (1.0 - cfg.fade_out_pct).max(0.01)).clamp(0.0, 1.0)
            };
            // Exact Valve `CHudDamageIndicator::DrawDamageIndicator` (`tf_hud_damageindicator.cpp:209`):
            // `int iAlpha = alpha * 255;` (linear fade-out over the final 30% of lifetime).
            let alpha = (alpha_f * 255.0).round() as u8;
            if alpha == 0 {
                continue;
            }

            let w = lerp_f32(min_w, max_w, t_dmg);
            let h = lerp_f32(min_h, max_h, t_dmg);
            let travel_t = (dt / cfg.travel_time.max(0.001)).clamp(0.0, 1.0);
            let radius = lerp_f32(start_r, end_r, travel_t);

            let front = ev.dir[0] * fwd[0] + ev.dir[1] * fwd[1];
            let side = ev.dir[0] * right[0] + ev.dir[1] * right[1];
            let dx = radius * -side;
            let dy = radius * -front;
            let rot_rad = dx.atan2(dy) + std::f32::consts::PI;
            let yaw_rad = -rot_rad;
            let (sa, ca) = yaw_rad.sin_cos();
            let cx = vw as f32 * 0.5 + radius * sa;
            let cy = vh as f32 * 0.5 - radius * ca;

            self.surface.draw_textured_quad_rotated(
                cx,
                cy,
                w,
                h,
                yaw_rad,
                [0.0, 0.0, 1.0, 1.0],
                meta.tex_id,
                VguiColor::rgba(255, 255, 255, alpha),
                VguiBlendMode::Additive,
            );
        }
    }

    fn lookup_kill_icon(
        &mut self,
        weapon: &str,
        pov_highlight: bool,
        desired_h: f32,
    ) -> Option<(u32, [f32; 4], f32, f32)> {
        let trimmed = weapon.trim();
        let mut stack_buf = [0u8; 64];
        let heap_key;
        let key: &str = if trimmed.len() <= stack_buf.len() && trimmed.is_ascii() {
            for (dst, &b) in stack_buf[..trimmed.len()].iter_mut().zip(trimmed.as_bytes()) {
                *dst = b.to_ascii_lowercase();
            }
            unsafe { std::str::from_utf8_unchecked(&stack_buf[..trimmed.len()]) }
        } else {
            heap_key = trimmed.to_ascii_lowercase();
            heap_key.as_str()
        };
        let entry = self
            .mod_textures
            .get(key)
            .or_else(|| {
                key.strip_prefix("tf_weapon_")
                    .and_then(|s| self.mod_textures.get(s))
            })
            .or_else(|| {
                key.strip_prefix("weapon_")
                    .and_then(|s| self.mod_textures.get(s))
            })
            .or_else(|| {
                if matches!(key, "world" | "worldspawn" | "trigger_hurt") {
                    self.mod_textures.get("skull_tf")
                } else {
                    None
                }
            })?;

        let mat = if pov_highlight && !entry.dnegfile.is_empty() {
            entry.dnegfile.as_str()
        } else if !entry.dfile.is_empty() {
            entry.dfile.as_str()
        } else {
            entry.file.as_str()
        };
        let (ex, ey, ew, eh) = (entry.x, entry.y, entry.w, entry.h);
        let meta = self.surface.load_vgui_texture(&self.fs, mat, false)?;
        if meta.width == 0 || meta.height == 0 || eh <= 0.0 || ew <= 0.0 {
            return None;
        }
        let aw = meta.width as f32;
        let ah = meta.height as f32;
        let uv = [ex / aw, ey / ah, (ex + ew) / aw, (ey + eh) / ah];
        let disp_w = (ew / eh) * desired_h;
        Some((meta.tex_id, uv, disp_w, desired_h))
    }
}

fn eval_timer_secs(t: &RoundTimerState, cur_time: f64) -> f32 {
    if t.paused {
        t.time_remaining.max(0.0)
    } else if t.end_time > 0.0 {
        (t.end_time - cur_time as f32).max(0.0)
    } else {
        t.time_remaining.max(0.0)
    }
}

fn class_base_hp(class_id: u8) -> i16 {
    match class_id {
        1 | 2 | 8 | 9 => 125,
        3 => 200,
        4 | 7 => 175,
        5 => 150,
        6 => 300,
        _ => 150,
    }
}

fn class_display_name(class_id: u8) -> &'static str {
    match class_id {
        1 => "Scout",
        2 => "Sniper",
        3 => "Soldier",
        4 => "Demoman",
        5 => "Medic",
        6 => "Heavy",
        7 => "Pyro",
        8 => "Spy",
        9 => "Engineer",
        _ => "Mercenary",
    }
}

fn class_primary_weapon_name(class_id: u8) -> &'static str {
    match class_id {
        1 => "Scattergun",
        2 => "Sniper Rifle",
        3 => "Rocket Launcher",
        4 => "Grenade Launcher",
        5 => "Syringe Gun",
        6 => "Minigun",
        7 => "Flame Thrower",
        8 => "Revolver",
        9 => "Shotgun",
        _ => "Weapon",
    }
}

fn sanitize_display_name(s: &str) -> std::borrow::Cow<'_, str> {
    if s.is_ascii()
        || !s.chars().any(|c| {
            matches!(
                c,
                '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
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
                    '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
                )
            })
            .collect(),
    )
}

fn collect_base_colors(panel: &VPanelNode) -> HashMap<String, (VguiColor, VguiColor)> {
    let mut out = HashMap::new();
    fn walk(n: &VPanelNode, out: &mut HashMap<String, (VguiColor, VguiColor)>) {
        out.insert(n.field_name.to_ascii_lowercase(), (n.fgcolor, n.bgcolor));
        for c in &n.children {
            walk(c, out);
        }
    }
    walk(panel, &mut out);
    out
}

fn parse_damage_ind_cfg(hudlayout: &KvNode) -> DamageIndicatorConfig {
    let sec = hudlayout.find("HudDamageIndicator");
    let get_f = |k: &str, def: f32| -> f32 { sec.map(|s| s.get_f32(k, def)).unwrap_or(def) };
    DamageIndicatorConfig {
        min_width: get_f("MinimumWidth", 10.0),
        max_width: get_f("MaximumWidth", 100.0),
        min_height: get_f("MinimumHeight", 20.0),
        max_height: get_f("MaximumHeight", 100.0),
        start_radius: get_f("StartRadius", 140.0),
        end_radius: get_f("EndRadius", 120.0),
        max_damage: get_f("MaximumDamage", 100.0).max(1.0),
        min_time: get_f("MinimumTime", 1.0),
        max_time: get_f("MaximumTime", 2.0),
        travel_time: get_f("TravelTime", 0.1),
        fade_out_pct: get_f("FadeOutPercentage", 0.7),
    }
}

/// Exact Valve `CTFHudDeathNotice` customkill -> `mod_textures.txt` icon key mapping
/// matching `enum ETFDmgCustom` (`tf_shareddefs.h:1175-1255`) & `tf_hud_deathnotice.cpp:960-1120`.
pub(crate) fn resolve_kill_icon_key(
    weapon: &str,
    custom_kill: i32,
    penetrate_count: u8,
    is_suicide_or_fall: bool,
) -> String {
    if is_suicide_or_fall {
        return "skull_tf".to_owned();
    }
    let w = weapon.trim().to_ascii_lowercase();
    match custom_kill {
        1 | 51 => {
            // TF_DMG_CUSTOM_HEADSHOT (1) / TF_DMG_CUSTOM_HEADSHOT_DECAPITATION (51)
            if w.contains("ambassador") {
                "ambassador_headshot".to_owned()
            } else if w.contains("arrow") || w.contains("huntsman") || w.contains("compound") {
                "huntsman_headshot".to_owned()
            } else if penetrate_count > 0 {
                "headshot_player_penetration".to_owned()
            } else {
                "headshot".to_owned()
            }
        }
        2 => {
            // TF_DMG_CUSTOM_BACKSTAB
            if w.contains("sharp_dresser") {
                "sharp_dresser_backstab".to_owned()
            } else {
                "backstab".to_owned()
            }
        }
        3 => {
            // TF_DMG_CUSTOM_BURNING
            if w.is_empty() || w == "world" {
                "firedeath".to_owned()
            } else {
                w
            }
        }
        17 => "huntsman_burning".to_owned(),   // TF_DMG_CUSTOM_BURNING_ARROW
        18 => "huntsman_flyingburn".to_owned(), // TF_DMG_CUSTOM_FLYINGBURN
        19 => "pumpkindeath".to_owned(),        // TF_DMG_CUSTOM_PUMPKIN_BOMB
        74 => "bumper_kart".to_owned(),         // TF_DMG_CUSTOM_KART
        75 => "necro_smasher".to_owned(),       // TF_DMG_CUSTOM_GIANT_HAMMER
        _ => w,
    }
}

fn medigun_display_name(def: u16) -> &'static str {
    match def {
        35 => "Kritzkrieg",
        411 => "Quick-Fix",
        998 => "Vaccinator",
        _ => "Medi Gun",
    }
}

/// Exact Valve `CHudBaseDeathNotice::FireGameEvent` (`hud_basedeathnotice.cpp:425-443`):
/// Dead Ringer feign (`TF_DEATH_FEIGN_DEATH = 32`) is hidden from the feigning Spy and teammates,
/// and shown only to the enemy team (and SourceTV spectators where `pov_entity == 0`).
fn should_hide_feign_notice(
    death_flags: i32,
    victim_entity: u8,
    victim_team: u8,
    pov_entity: u8,
    pov_team: u8,
) -> bool {
    if (death_flags & 32) == 0 || pov_entity == 0 {
        return false;
    }
    victim_entity == pov_entity
        || (pov_team >= 2 && victim_team >= 2 && pov_team == victim_team)
}

/// Exact Valve `scripts/hudanimations_tf.txt::OvertimeLabelPulseRed`:
/// 0.6 s periodic linear triangle pulse between `RedSolid` `(192,28,0)` and `TanLight` `(235,226,202)`.
fn overtime_pulse_color(cur_time: f64, scheme: &VguiScheme) -> VguiColor {
    let tan = scheme.get_color("TanLight", VguiColor::rgba(235, 226, 202, 255));
    let red = scheme.get_color("RedSolid", VguiColor::rgba(192, 28, 0, 255));
    let phase = cur_time.rem_euclid(0.6) as f32;
    let t_tan = if phase < 0.3 {
        phase / 0.3
    } else {
        1.0 - (phase - 0.3) / 0.3
    };
    let lerp_u8 = |a: u8, b: u8| -> u8 {
        (a as f32 + (b as f32 - a as f32) * t_tan).round().clamp(0.0, 255.0) as u8
    };
    VguiColor::rgba(
        lerp_u8(red.r, tan.r),
        lerp_u8(red.g, tan.g),
        lerp_u8(red.b, tan.b),
        255,
    )
}

fn parse_death_notice_cfg(hudlayout: &KvNode, scheme: &VguiScheme) -> DeathNoticeConfig {
    let sec = hudlayout.find("HudDeathNotice");
    let get = |k: &str, def: &str| -> String {
        sec.and_then(|s| s.get_str(k)).unwrap_or(def).to_owned()
    };
    let get_i = |k: &str, def: i32| -> i32 { sec.map(|s| s.get_i32(k, def)).unwrap_or(def) };
    let get_c = |k: &str, def: VguiColor| -> VguiColor {
        sec.and_then(|s| s.get_str(k))
            .map(|v| scheme.get_color(v, def))
            .unwrap_or(def)
    };
    DeathNoticeConfig {
        visible: sec.map(|s| s.get_bool("visible", true)).unwrap_or(true),
        xpos: get("xpos", "r640"),
        ypos: get("ypos", "18"),
        wide: get("wide", "628"),
        tall: get("tall", "468"),
        max_notices: get_i("MaxDeathNotices", 4).clamp(1, 12) as usize,
        line_height: get_i("LineHeight", 16).max(8),
        line_spacing: get_i("LineSpacing", 4).max(0),
        corner_radius: get_i("CornerRadius", 3).max(0),
        right_justify: get_i("RightJustify", 1) != 0,
        text_font: get("TextFont", "Default"),
        team_blue: get_c("TeamBlue", VguiColor::rgba(153, 204, 255, 255)),
        team_red: get_c("TeamRed", VguiColor::rgba(255, 64, 64, 255)),
        icon_color: get_c("IconColor", VguiColor::rgba(235, 226, 202, 255)),
        local_player_color: get_c("LocalPlayerColor", VguiColor::rgba(46, 43, 42, 255)),
        base_bg: get_c("BaseBackgroundColor", VguiColor::rgba(46, 43, 42, 220)),
        local_bg: get_c("LocalBackgroundColor", VguiColor::rgba(245, 229, 196, 200)),
    }
}

fn load_mod_textures(fs: &VguiFs) -> HashMap<String, ModTexEntry> {
    let mut map = HashMap::with_capacity(512);
    let insert_from_td = |td: &KvNode, map: &mut HashMap<String, ModTexEntry>| {
        for item in td.children() {
            if !item.is_section() {
                continue;
            }
            let dfile = item.get_str("dfile").unwrap_or("").replace('\\', "/");
            let dnegfile = item
                .get_str("dnegfile")
                .or_else(|| item.get_str("negfile"))
                .unwrap_or("")
                .replace('\\', "/");
            let file = item.get_str("file").unwrap_or("").replace('\\', "/");
            let x = item.get_f32("x", 0.0);
            let y = item.get_f32("y", 0.0);
            let w = item.get_f32("width", 0.0);
            let h = item.get_f32("height", 0.0);
            if w > 0.0 && h > 0.0 && (!dfile.is_empty() || !file.is_empty()) {
                map.entry(item.key.to_ascii_lowercase())
                    .or_insert(ModTexEntry {
                        file,
                        dfile,
                        dnegfile,
                        x,
                        y,
                        w,
                        h,
                    });
            }
        }
    };
    // Load via `load_kv_file` so custom HUDs with `#base` in `scripts/mod_textures.txt` work!
    if let Some(root) = load_kv_file(fs, "scripts/mod_textures.txt") {
        if let Some(td) = root.find("TextureData") {
            insert_from_td(td, &mut map);
        }
    }
    // Always backfill missing stock entries from Vanilla `scripts/mod_textures.txt` without
    // re-walking loose `tf/` directories!
    if map.len() < 200 {
        if let Some(loaded) = fs.read_file_base_vpk("scripts/mod_textures.txt") {
            let txt = decode_source_text(&loaded.bytes);
            if let Some(root) = crate::vgui2::kv::parse_kv_str(&txt) {
                if let Some(td) = root.find("TextureData") {
                    insert_from_td(td, &mut map);
                }
            }
        }
    }
    map
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn apply_icon_key(node: &mut VPanelNode, key: &str, mod_textures: &HashMap<String, ModTexEntry>) {
    node.icon_name = key.to_owned();
    let k = key.trim().to_ascii_lowercase();
    if let Some(e) = mod_textures.get(&k) {
        let mat = if !e.file.is_empty() {
            &e.file
        } else {
            &e.dfile
        };
        if !mat.is_empty() {
            node.image = mat.clone();
            node.icon_raw_mat = true;
            node.icon_pixel_rect = Some([e.x, e.y, e.w, e.h]);
        }
    }
}

fn resolve_icon_panels(node: &mut VPanelNode, mod_textures: &HashMap<String, ModTexEntry>) {
    if !node.icon_name.is_empty() {
        let k = node.icon_name.clone();
        apply_icon_key(node, &k, mod_textures);
    }
    for c in &mut node.children {
        resolve_icon_panels(c, mod_textures);
    }
}

fn resolve_cp_material(materials: &[String], idx: u16) -> Option<String> {
    if idx == 0 {
        return None;
    }
    let raw = materials.get(idx as usize)?.trim();
    if raw.is_empty() {
        return None;
    }
    let norm = raw.replace('\\', "/");
    let stripped = norm
        .strip_prefix("materials/")
        .or_else(|| norm.strip_prefix("MATERIALS/"))
        .unwrap_or(&norm);
    let stripped = stripped.strip_suffix(".vmt").unwrap_or(stripped);
    if stripped.is_empty() {
        None
    } else {
        Some(stripped.to_owned())
    }
}

/// Parse `CTFObjectiveResource::m_pszCapLayoutInHUD` (e.g. `"3,0 1 2"` -> `[[3], [0, 1, 2]]`)
/// matching `CHudControlPointIcons::PerformLayout` (`hud_controlpointicons.cpp:1020-1070`).
pub(crate) fn parse_cp_layout_rows(obj: &ObjectiveResourceState) -> Vec<Vec<usize>> {
    let count = (obj.num_control_points as usize).min(8);
    let is_vis = |cp: usize| -> bool {
        if cp >= count {
            return false;
        }
        if obj.cp_visible != 0 && (obj.cp_visible & (1u8 << cp)) == 0 {
            return false;
        }
        if obj.cp_in_mini_round != 0 && (obj.cp_in_mini_round & (1u8 << cp)) == 0 {
            return false;
        }
        true
    };

    let layout = obj.cap_layout_str().trim();
    if !layout.is_empty() {
        let mut rows: Vec<Vec<usize>> = Vec::new();
        for row_str in layout.split(',') {
            let mut row = Vec::new();
            for tok in row_str.split_whitespace() {
                if let Ok(cp) = tok.parse::<usize>() {
                    if is_vis(cp) {
                        row.push(cp);
                    }
                }
            }
            if !row.is_empty() {
                rows.push(row);
            }
        }
        if !rows.is_empty() {
            return rows;
        }
    }

    let single: Vec<usize> = (0..count).filter(|&i| is_vis(i)).collect();
    if single.is_empty() {
        Vec::new()
    } else {
        vec![single]
    }
}

fn is_builtin_hudlayout_element(name: &str) -> bool {
    const BUILTINS: &[&str] = &[
        "hudplayerstatus",
        "hudweaponammo",
        "hudobjectivestatus",
        "hudkothtimestatus",
        "huditemeffectmeter",
        "hudmediccharge",
        "huddemomancharge",
        "hudbowcharge",
        "hudflamerocketcharge",
        "huddemomanpipes",
        "hudteamgoal",
        "hudteamgoaltournament",
        "hudteamswitch",
        "hudarenanotification",
        "hudarenacappointcountdown",
        "hudcontrolpointicons",
        "hudcurrencyaccount",
        "currencycollectionpanel",
        "chudmainmenuoverride",
        "huddeathnotice",
        "hudvehicle",
        "cvprofpanel",
        "scorepanel",
        "hudtrain",
        "hudmotd",
        "hudmessage",
        "hudmenu",
        "hudspellmenu",
        "hudmenuengybuild",
        "hudmenuengydestroy",
        "hudmenutauntselection",
        "hudmenuspydisguise",
        "hudmenuspybuild",
        "hudmenueurekateleport",
        "hudclosecaption",
        "hudhistoryresource",
        "hudgeiger",
        "hudquickinfo",
        "hudweapon",
        "hudanimationinfo",
        "cbudgetpanel",
        "ctexturebudgetpanel",
        "hudpredictionerrors",
        "hudlocation",
        "hudscope",
        "hudscopecharge",
        "hudvoice",
        "hudvoiceselfstatus",
        "hudvoicestatus",
        "hudhintdisplay",
        "hudhintkeydisplay",
        "hudcommentary",
        "hudhdrdemo",
        "targetid",
        "cmaintargetid",
        "cspectatortargetid",
        "csecondarytargetid",
        "buildingstatus_spy",
        "buildingstatus_engineer",
        "hudmannvsmachinestatus",
        "hudprogressbargeneric",
        "huddamageindicator",
        "hudchat",
        "hudalert",
        "hudweaponselection",
        "hudcrosshair",
        "chudcrosshair",
        "chudaccountpanel",
        "hudaccount",
        "cdamageaccountpanel",
        "huddamageaccount",
        "hudhealthaccount",
        "hudfreezepanel",
        "freezepanel",
        "hudinspectpanel",
        "hudachievementtracker",
        "hudmatchstatus",
        "hudmatchsummary",
        "matchsummary",
        "matchmakingcontainer",
        "queuehudstatus",
        "questnotificationpanel",
        "itemattributetracker",
        "hudminigame",
        "hudspectatorextras",
        "hudvote",
        "chudvote",
        "hudkillstreaknotice",
        "hudtournament",
        "hudtournamentsetup",
        "hudstopWatch",
        "hudbosshealth",
        "disguisestatus",
        "winpanel",
        "arenawinpanel",
        "hudspectatorgui",
        "hudbonusprogress",
        "hudtrainingmsg",
        "hudtraininginfo",
        "hudwaitingforplayers",
        "hudpasstime",
        "hudplayerdestruction",
        "hudrobotdestruction",
        "hudalertpanel",
    ];
    let l = name.to_ascii_lowercase();
    BUILTINS.iter().any(|b| b.eq_ignore_ascii_case(&l))
        || l.starts_with("hudmenu")
        || l.starts_with("hudarena")
        || l.starts_with("hudpasstime")
}

/// Convert a raw BSP map name (e.g. `"cp_outpost_rc5"`, `"pl_citadel"`, `"cp_snakewater_final1"`)
/// into TF2's `SpectatorGUI` display name (`"Outpost"`, `"Citadel"`, `"Snakewater"`).
pub(crate) fn pretty_map_display_name(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .strip_suffix(".bsp")
        .unwrap_or_else(|| raw.trim().rsplit(['/', '\\']).next().unwrap_or(""));
    if trimmed.is_empty() {
        return String::new();
    }
    const PREFIXES: &[&str] = &[
        "koth_", "pass_", "arena_", "pl_", "plr_", "cp_", "ctf_", "mvm_", "sd_", "tc_", "rd_",
        "pd_", "vsh_", "zi_", "tr_",
    ];
    let lower = trimmed.to_ascii_lowercase();
    let mut stem = trimmed;
    for pfx in PREFIXES {
        if lower.starts_with(pfx) && trimmed.len() > pfx.len() {
            stem = &trimmed[pfx.len()..];
            break;
        }
    }
    let parts: Vec<&str> = stem.split('_').filter(|s| !s.is_empty()).collect();
    let mut end = parts.len();
    while end > 1 {
        let seg = parts[end - 1].to_ascii_lowercase();
        let is_ver = seg.starts_with("final")
            || (seg.starts_with("rc") && seg[2..].chars().all(|c| c.is_ascii_digit()))
            || ((seg.starts_with('b') || seg.starts_with('a') || seg.starts_with('v'))
                && seg.len() > 1
                && seg[1..].chars().all(|c| c.is_ascii_digit()))
            || (seg.starts_with("pro") && seg[3..].chars().all(|c| c.is_ascii_digit()));
        if is_ver {
            end -= 1;
        } else {
            break;
        }
    }
    parts[..end]
        .iter()
        .map(|w| {
            let mut ch = w.chars();
            match ch.next() {
                Some(first) => {
                    let mut s = first.to_uppercase().to_string();
                    s.push_str(&ch.as_str().to_ascii_lowercase());
                    s
                }
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod parity_unit_tests {
    use super::{overtime_pulse_color, pretty_map_display_name, should_hide_feign_notice};
    use crate::vgui2::scheme::VguiScheme;

    #[test]
    fn formats_tf2_spectator_map_display_names() {
        assert_eq!(pretty_map_display_name("cp_outpost"), "Outpost");
        assert_eq!(pretty_map_display_name("cp_outpost_rc5"), "Outpost");
        assert_eq!(pretty_map_display_name("pl_citadel"), "Citadel");
        assert_eq!(pretty_map_display_name("cp_snakewater_final1"), "Snakewater");
        assert_eq!(pretty_map_display_name("koth_suijin"), "Suijin");
        assert_eq!(pretty_map_display_name("pl_barnblitz_pro6"), "Barnblitz");
        assert_eq!(pretty_map_display_name("maps/pl_swiftwater_final1.bsp"), "Swiftwater");
    }

    #[test]
    fn overtime_pulse_color_cycles_red_to_tan_over_0_6s() {
        let scheme = VguiScheme::default();
        let c0 = overtime_pulse_color(0.0, &scheme);
        let c_mid = overtime_pulse_color(0.15, &scheme);
        let c_peak = overtime_pulse_color(0.30, &scheme);
        let c_wrap = overtime_pulse_color(0.60, &scheme);
        assert_eq!((c0.r, c0.g, c0.b), (192, 28, 0));
        assert_eq!((c_peak.r, c_peak.g, c_peak.b), (235, 226, 202));
        assert_eq!((c_wrap.r, c_wrap.g, c_wrap.b), (192, 28, 0));
        assert!(c_mid.r > c0.r && c_mid.r < c_peak.r);
        assert!(c_mid.g > c0.g && c_mid.g < c_peak.g);
    }

    #[test]
    fn dead_ringer_feign_filter_matches_valve_team_rules() {
        // Real kills are never hidden.
        assert!(!should_hide_feign_notice(0, 7, 2, 7, 2));
        // Feign hidden from the feigning Spy and their teammates.
        assert!(should_hide_feign_notice(32, 7, 2, 7, 2));
        assert!(should_hide_feign_notice(32, 7, 2, 9, 2));
        // Feign shown to enemy team and STV spectators (`pov_entity == 0`).
        assert!(!should_hide_feign_notice(32, 7, 2, 12, 3));
        assert!(!should_hide_feign_notice(32, 7, 2, 0, 0));
    }
}
