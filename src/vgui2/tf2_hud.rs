//! Complete TF2 VGUI2 HUD runtime (`Tf2VguiHud`) driven directly by authentic Valve `.res`,
//! `ClientScheme.res`, `HudLayout.res`, `hudanimations*.txt`, `mod_textures.txt`, and
//! `tf_english.txt` — supporting BOTH stock Vanilla TF2 HUD and arbitrary custom TF2 HUDs
//! (including multi-layer `tf/custom/` overlays like `technohud` + `!00_tf2fps_lean_technohud`).

use crate::bsp::BspTree;
use crate::datatable::{
    WEAPON_HUD_MEDIGUN, WEAPON_HUD_MELEE, WEAPON_HUD_PIPEBOMB, WEAPON_HUD_VACCINATOR,
};
use crate::entity::{MatchHudState, ObjectiveResourceState, RoundTimerState};
use crate::math::{project_world_to_screen, source_angles_forward, Mat4};
use crate::timeline::{CombatTextKind, DemoTimeline, PlayerSnapshot, SampledFrame};
use crate::vgui2::anim::{PanelAnimOverride, VguiAnimController};
use crate::vgui2::font::VguiFontManager;
use crate::vgui2::fs::{decode_source_text, HudProfile, VguiFs};
use crate::vgui2::kv::{load_kv_file, KvNode};
use crate::vgui2::layout::{compute_pos, ControlKind, VPanelNode};
use crate::vgui2::localize::LocalizeTable;
use crate::vgui2::scheme::{VguiColor, VguiScheme};
use crate::vgui2::surface::{VguiBlendMode, VguiFrameBatch, VguiSurface, VguiTextureUpload};
use std::collections::HashMap;
use std::path::Path;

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

const CLASS_PORTRAIT_ICON: [&str; 10] = [
    "../hud/leaderboard_class_scout",
    "../hud/leaderboard_class_scout",
    "../hud/leaderboard_class_sniper",
    "../hud/leaderboard_class_soldier",
    "../hud/leaderboard_class_demo",
    "../hud/leaderboard_class_medic",
    "../hud/leaderboard_class_heavy",
    "../hud/leaderboard_class_pyro",
    "../hud/leaderboard_class_spy",
    "../hud/leaderboard_class_engineer",
];

#[derive(Debug, Clone)]
struct ModTexEntry {
    file: String,
    dfile: String,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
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
    slot_tall: i32,
    slot_ypos: i32,
    team1_bg: VguiColor,
    team2_bg: VguiColor,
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

    target_id_root: VPanelNode,
    target_id_health_root: VPanelNode,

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
}

impl Tf2VguiHud {
    /// Load and initialize a full VGUI2 TF2 HUD (`Vanilla`, `AutoCustom`, or named custom HUD).
    pub fn load(tf_dir: &Path, profile: HudProfile, minmode: bool) -> Self {
        let t0 = std::time::Instant::now();
        let fs = VguiFs::open(tf_dir, profile);
        let scheme = VguiScheme::load(&fs);
        let localize = LocalizeTable::load(&fs);
        let anim = VguiAnimController::load(&fs);
        let fonts = VguiFontManager::load(&fs, &scheme);
        let surface = VguiSurface::new(fonts);
        let mod_textures = load_mod_textures(&fs);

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
        if let Some(res) = load_res("resource/ui/hudplayerclass.res", &[]) {
            class_panel.load_res_children(&res, &scheme);
        }
        // Hide 3D CModelPanel if present; show authentic 2D class portrait instead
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

        // 6. HudItemEffectMeter
        let mut item_effect_meter_root = make_container("HudItemEffectMeter", "100", "50");
        if let Some(res) = load_res("resource/ui/huditemeffectmeter.res", &[]) {
            item_effect_meter_root.load_res_children(&res, &scheme);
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
            slot_tall: 23,
            slot_ypos: 1,
            team1_bg: VguiColor::rgba(79, 117, 143, 255),
            team2_bg: VguiColor::rgba(166, 56, 54, 255),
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
                if let Some(pp) = ts.find("playerpanels_kv") {
                    team_status_cfg.slot_tall = pp.get_i32("tall", 23).clamp(8, 30);
                    team_status_cfg.slot_ypos = pp.get_i32("ypos", 1);
                    if let Some(c1) = pp.get_str("color_portrait_bg_blue") {
                        team_status_cfg.team1_bg = scheme.get_color(c1, team_status_cfg.team1_bg);
                    }
                    if let Some(c2) = pp.get_str("color_portrait_bg_red") {
                        team_status_cfg.team2_bg = scheme.get_color(c2, team_status_cfg.team2_bg);
                    }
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

        // 10. Payload Escort (`ObjectiveStatusEscort`)
        let mut escort_root =
            VPanelNode::from_kv(&KvNode::new_section("ObjectiveStatusEscort"), &scheme, true);
        if let Some(res) = load_res("resource/ui/objectivestatusescort.res", &["if_team_blue"]) {
            escort_root.load_res_children(&res, &scheme);
            if let Some(item) = escort_root.find_child_mut("EscortItemPanel") {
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

        // 11. TargetID + SpectatorGUIHealth
        let mut target_id_root = make_container("CMainTargetID", "252", "50");
        if let Some(res) = load_res("resource/ui/targetid.res", &[]) {
            target_id_root.load_res_children(&res, &scheme);
        }
        let mut target_id_health_root =
            VPanelNode::from_kv(&KvNode::new_section("SpectatorGUIHealth"), &scheme, true);
        if let Some(res) = load_res("resource/ui/spectatorguihealth.res", &[]) {
            target_id_health_root.load_res_children(&res, &scheme);
        }
        if let Some(hi) = target_id_health_root.find_child_mut("PlayerStatusHealthImage") {
            hi.control_kind = ControlKind::TfHealthPanel;
        }

        // 13. HudDeathNotice config from `scripts/hudlayout.res`
        let death_notice_cfg = parse_death_notice_cfg(&hudlayout, &scheme);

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
            target_id_root,
            target_id_health_root,
            custom_layout_panels,
            death_notice_cfg,
            mod_textures,
            hud_scope_enabled,
            damage_los_tl_ptr: 0,
            damage_los_cache: Vec::new(),
            has_active_damage_numbers: false,
            last_solved_size: (0, 0),
        }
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
        }

        let pov = input.sampled.players.iter().find(|p| p.is_pov()).copied();
        let cur_time = input.cur_tick * input.timeline.tick_interval.max(0.001) as f64;

        // 1. 3D World-Space Floating Combat Numbers (`CDamageAccountPanel`)
        if input.show_damage_numbers {
            self.paint_world_damage_numbers(vw, vh, input);
        }

        // 2. Gameplay POV HUD Elements
        if input.show_hud && input.is_pov_camera {
            if let Some(pov) = pov {
                if pov.is_alive() {
                    // 2a. Sniper Scope (behind other HUD panels, exact hardware Multiply blend!)
                    if pov.is_zoomed() {
                        self.paint_sniper_scope(vw, vh, input.sampled.pov_hud.charge_pct);
                    } else {
                        // 2b. Crosshair + Custom HUDLayout elements (font crosshairs!)
                        if input.show_crosshair {
                            self.paint_crosshair(vw, vh, pov);
                        }
                        self.paint_custom_layout_panels(vw, vh);
                    }

                    // 2c. HudPlayerStatus (`HudPlayerClass` + `HudPlayerHealth`)
                    self.paint_player_status(vw, vh, pov, input.sampled, cur_time);

                    // 2d. HudWeaponAmmo
                    self.paint_weapon_ammo(vw, vh, pov, input.sampled, cur_time);

                    // 2e. HudMedicCharge (Medic)
                    if pov.class_id == 5 {
                        self.paint_medic_charge(vw, vh, pov, input.sampled, cur_time);
                    }

                    // 2f. HudAccount (Engineer Metal)
                    if pov.class_id == 9 {
                        self.paint_engineer_metal(vw, vh, pov, input.sampled);
                    }

                    // 2g. HudDemomanPipes & Charge bar
                    if pov.class_id == 4 {
                        self.paint_demoman_pipes(vw, vh, pov, input.sampled);
                    }
                    if input.sampled.pov_hud.charge_pct > 0 && !pov.is_zoomed() {
                        self.paint_charge_bar(vw, vh, input.sampled.pov_hud.charge_pct);
                    }

                    // 2h. HudItemEffectMeter (Spy Cloak / Shield / Rage / Hype)
                    self.paint_item_effect_meter(vw, vh, pov, input.sampled);

                    // 2i. Static HudDamageAccount (`DamageAccountValue` last damage done!)
                    self.paint_static_damage_account(vw, vh, pov, input.timeline, input.cur_tick);

                    // 2j. TargetID (crosshair ally / heal patient name & HP!)
                    self.paint_target_id(vw, vh, pov, input);
                }
            }

            // 3. Match Status / Top Team Bar / Round Timer / KOTH / Payload / Control Points
            self.paint_match_and_objectives(
                vw,
                vh,
                pov,
                input.sampled,
                input.cur_tick,
                input.timeline.tick_interval.max(0.001) as f64,
            );
        }

        // 4. HudDeathNotice (Killfeed — works in POV, Follow, and Free-Cam!)
        if input.show_killfeed && self.death_notice_cfg.visible {
            self.paint_death_notices(vw, vh, input.timeline, input.cur_tick as i32);
        }

        self.surface.finish_frame()
    }

    fn paint_sniper_scope(&mut self, vw: i32, vh: i32, charge_pct: u8) {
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

        // Authentic TF2 sniper scope charge bar to the right of reticle
        if charge_pct > 0 {
            let bw = VguiScheme::proportional_scale(vh, 52) as f32;
            let bh = VguiScheme::proportional_scale(vh, 7) as f32;
            let bx = cx + VguiScheme::proportional_scale(vh, 22) as f32;
            let by = cy + VguiScheme::proportional_scale(vh, 14) as f32;
            self.surface
                .draw_filled_rect(bx, by, bw, bh, VguiColor::rgba(0, 0, 0, 160));
            let frac = (charge_pct as f32 / 100.0).clamp(0.0, 1.0);
            let fill_c = if charge_pct >= 100 {
                VguiColor::rgba(255, 220, 90, 235)
            } else {
                VguiColor::rgba(245, 235, 210, 215)
            };
            self.surface
                .draw_filled_rect(bx + 1.0, by + 1.0, (bw - 2.0) * frac, bh - 2.0, fill_c);
        }
    }

    fn paint_crosshair(&mut self, vw: i32, vh: i32, _pov: PlayerSnapshot) {
        // Check if a custom HUD already defines a visible crosshair in `custom_layout_panels`!
        let has_custom_xhair = self.custom_layout_panels.iter().any(|p| {
            let l = p.field_name.to_ascii_lowercase();
            l.contains("crosshair") || l.contains("xhair") || l.contains("konr")
        });
        if has_custom_xhair {
            return;
        }
        // Stock TF2 crosshair material (`materials/vgui/crosshairs/crosshair5` or crisp TF2 cross)
        let cx = vw as f32 * 0.5;
        let cy = vh as f32 * 0.5;
        let sz = VguiScheme::proportional_scale(vh, 16).max(12) as f32;
        if let Some(meta) = self
            .surface
            .load_vgui_texture(&self.fs, "vgui/crosshairs/crosshair1", false)
        {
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
                [0.0, 0.0, 1.0, 1.0],
                meta.tex_id,
                VguiColor::rgba(200, 200, 200, 220),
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
        let empty_vars = HashMap::new();
        let empty_anim = HashMap::new();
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
                &empty_vars,
            );
            panel.paint_tree(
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

    fn paint_player_status(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        sampled: &SampledFrame,
        cur_time: f64,
    ) {
        let hp = pov.health.max(0);
        let max_hp = if sampled.pov_hud.max_health > 0 {
            sampled.pov_hud.max_health
        } else {
            class_base_hp(pov.class_id)
        };
        let max_buffed = ((max_hp as f32 * 1.5) / 5.0).floor() * 5.0;

        let mut vars = HashMap::with_capacity(2);
        vars.insert("health".to_owned(), format!("{hp}"));

        // Update HudPlayerClass children (portrait + team bg)
        if let Some(cls_panel) = self.player_status_root.find_child_mut("HudPlayerClass") {
            let cid = (pov.class_id as usize).min(9);
            let cls_img = if pov.team == 3 {
                CLASS_IMAGE_BLUE[cid]
            } else {
                CLASS_IMAGE_RED[cid]
            };
            if let Some(ci) = cls_panel.find_child_mut("PlayerStatusClassImage") {
                ci.image = cls_img.to_owned();
                ci.active_team = pov.team;
            }
            if let Some(bg) = cls_panel.find_child_mut("PlayerStatusClassImageBG") {
                bg.active_team = pov.team;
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
                &vars,
            );
            if let Some(hp_panel) = self.player_status_root.find_child("HudPlayerHealth") {
                if let Some(bi) = hp_panel.find_child("PlayerStatusHealthBonusImage") {
                    self.health_bonus_orig_bounds = Some([bi.rel_x, bi.rel_y, bi.wide, bi.tall]);
                }
            }
        }

        // Update HudPlayerHealth children & animations (`tf_hud_playerstatus.cpp:756-880`)
        let mut anim_ov: HashMap<String, PanelAnimOverride> = HashMap::new();
        let pos_adj_px = VguiScheme::proportional_scale(vh, self.health_bonus_pos_adj);
        let warn_col = self.health_death_warning_color;
        let warn_frac = self.health_death_warning;
        let orig_b = self.health_bonus_orig_bounds;

        if let Some(hp_panel) = self.player_status_root.find_child_mut("HudPlayerHealth") {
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
                        let boost_max = (max_buffed - max_hp as f32).max(1.0);
                        let frac = ((hp - max_hp) as f32 / boost_max).clamp(0.0, 1.0);
                        let adj = (frac * pos_adj_px as f32).round() as i32;
                        bi.bounds_override = Some([ox - adj, oy - adj, ow + 2 * adj, oh + 2 * adj]);
                    }
                    self.anim.evaluate_event_at(
                        "HudHealthBonusPulse",
                        cur_time as f32,
                        &self.scheme,
                        &self.health_base_colors,
                        &mut anim_ov,
                    );
                } else if (hp as f32) < (max_hp as f32 * warn_frac) {
                    bi.visible = true;
                    bi.draw_color = warn_col;
                    if let Some([ox, oy, ow, oh]) = orig_b {
                        let thresh = (max_hp as f32 * warn_frac).max(1.0);
                        let frac = ((thresh - hp as f32) / thresh).clamp(0.0, 1.0);
                        let adj = (frac * pos_adj_px as f32).round() as i32;
                        bi.bounds_override = Some([ox - adj, oy - adj, ow + 2 * adj, oh + 2 * adj]);
                    }
                    self.anim.evaluate_event_at(
                        "HudHealthDyingPulse",
                        cur_time as f32,
                        &self.scheme,
                        &self.health_base_colors,
                        &mut anim_ov,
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
            &vars,
        );
        self.player_status_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &anim_ov,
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

        let mut vars = HashMap::with_capacity(2);
        let (show_clip, show_res, show_noclip) = if has_clip {
            vars.insert("ammo".to_owned(), format!("{}", pov.clip1));
            vars.insert("ammoinreserve".to_owned(), format!("{}", ph.reserve_ammo.max(0)));
            (true, has_reserve, false)
        } else {
            vars.insert("ammo".to_owned(), format!("{}", ph.reserve_ammo));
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
        let mut anim_ov = HashMap::new();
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
                &mut anim_ov,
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
            &vars,
        );
        self.ammo_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &anim_ov,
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
        let mut vars = HashMap::with_capacity(2);
        vars.insert("charge".to_owned(), format!("{pct}"));
        vars.insert("charge_count".to_owned(), format!("{}", pct / 25));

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
        for i in 1..=4 {
            let name = format!("ChargeMeter{i}");
            if let Some(cm) = self.medic_charge_root.find_child_mut(&name) {
                cm.visible = is_vacc;
                let lo = (i - 1) as f32 * 25.0;
                cm.progress = ((pct as f32 - lo) / 25.0).clamp(0.0, 1.0);
            }
        }
        if let Some(ri) = self.medic_charge_root.find_child_mut("ResistIcon") {
            ri.visible = is_vacc;
        }

        let mut anim_ov = HashMap::new();
        if pct >= 100 {
            self.anim.evaluate_event_at(
                "HudMedicCharged",
                cur_time as f32,
                &self.scheme,
                &self.medic_base_colors,
                &mut anim_ov,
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
            &vars,
        );
        self.medic_charge_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &anim_ov,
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

    fn paint_demoman_pipes(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        sampled: &SampledFrame,
    ) {
        let pipes = sampled.pov_hud.active_pipes;
        let has_sl = (sampled.pov_hud.weapon_hud_flags & WEAPON_HUD_PIPEBOMB) != 0 || pipes > 0;
        if !has_sl {
            return;
        }
        let mut vars = HashMap::with_capacity(1);
        vars.insert("activepipes".to_owned(), format!("{pipes}"));
        if let Some(bg) = self.demoman_pipes_root.find_child_mut("background") {
            bg.active_team = pov.team;
        }
        if let Some(pp) = self.demoman_pipes_root.find_child_mut("PipesPresentPanel") {
            pp.visible = pipes > 0;
        }
        if let Some(np) = self.demoman_pipes_root.find_child_mut("NoPipesPresentPanel") {
            np.visible = pipes == 0;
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
                && matches!(ev.kind, CombatTextKind::Damage | CombatTextKind::BuildingDamage)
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
            let is_dmg = matches!(ev.kind, CombatTextKind::Damage | CombatTextKind::BuildingDamage);
            if let Some(owner) = filter_owner {
                if is_dmg {
                    if ev.attacker_entity != owner && heal_target != Some(ev.attacker_entity) {
                        continue;
                    }
                } else if ev.attacker_entity != owner {
                    continue;
                }
            }
            if is_dmg && ev.victim_stealthed && strict_alive {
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
                is_large: ev.is_large,
                kind: ev.kind,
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
            let txt = if is_heal {
                format!("+{}", item.damage)
            } else {
                format!("-{}", item.damage)
            };
            let fspec = if item.is_large { &big_font } else { &small_font };
            let col = if is_heal { pos_col } else { neg_col }.with_alpha(alpha);
            let (tw, _) = self.surface.fonts.measure_text(fspec, &txt);
            let tx = (sx - tw * 0.5).round();
            let ty = sy.round();
            self.surface.draw_text(fspec, tx, ty, &txt, col);
        }
    }

    fn paint_target_id(
        &mut self,
        vw: i32,
        vh: i32,
        pov: PlayerSnapshot,
        input: &HudRenderInput<'_>,
    ) {
        // Prefer active Medic heal patient; otherwise find nearest friendly player near crosshair!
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
            let mut best_dot = 0.992f32; // ~7° cone around crosshair
            for &p in &input.sampled.players {
                if p.entity_id == pov.entity_id || !p.is_alive() || p.team != pov.team {
                    continue;
                }
                let center = [p.origin[0], p.origin[1], p.origin[2] + 44.0];
                let d = [
                    center[0] - input.cam_pos[0],
                    center[1] - input.cam_pos[1],
                    center[2] - input.cam_pos[2],
                ];
                let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if len < 16.0 || len > 1800.0 {
                    continue;
                }
                let dot = (d[0] * fwd[0] + d[1] * fwd[1] + d[2] * fwd[2]) / len;
                if dot > best_dot {
                    let los = input
                        .bsp_tree
                        .map_or(true, |t| t.trace_brush_los(center, input.cam_pos));
                    if los {
                        best_dot = dot;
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

        let mut vars = HashMap::with_capacity(4);
        vars.insert("targetname".to_owned(), sanitize_display_name(name));
        let data_str = if tp.class_id == 5 {
            format!("ÜberCharge: {}%", tp.uber_pct)
        } else {
            String::new()
        };
        vars.insert("targetdata".to_owned(), data_str);
        vars.insert("health".to_owned(), format!("{}", tp.health.max(0)));

        if let Some(bg) = self.target_id_root.find_child_mut("TargetIDBG") {
            bg.active_team = tp.team;
        }
        for hide in [
            "TargetIDBG_Spec_Blue",
            "TargetIDBG_Spec_Red",
            "MoveableSubPanel",
            "AvatarImage",
            "KillStreakIcon",
        ] {
            if let Some(c) = self.target_id_root.find_child_mut(hide) {
                c.visible = false;
            }
        }

        // Size TargetID width snugly around TargetNameLabel + SpectatorGUIHealth
        let max_hp = input
            .sampled
            .match_hud
            .and_then(|m| m.pr_max_health.get(tp.entity_id as usize).copied())
            .filter(|&h| h > 0)
            .unwrap_or_else(|| class_base_hp(tp.class_id));

        if let Some(hi) = self
            .target_id_health_root
            .find_child_mut("PlayerStatusHealthImage")
        {
            hi.progress = (tp.health.max(0) as f32 / max_hp.max(1) as f32).clamp(0.0, 1.0);
        }
        if let Some(bi) = self
            .target_id_health_root
            .find_child_mut("PlayerStatusHealthBonusImage")
        {
            bi.visible = tp.health > max_hp;
        }

        let empty_anim = HashMap::new();
        self.target_id_root.solve_tree(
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
        self.target_id_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );
        // Paint SpectatorGUIHealth inside TargetID container!
        let (tx, ty, tw, th) = (
            self.target_id_root.abs_x,
            self.target_id_root.abs_y,
            self.target_id_root.wide,
            self.target_id_root.tall,
        );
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
            &empty_anim,
            &mut self.surface,
            255,
            false,
        );
    }

    fn paint_match_and_objectives(
        &mut self,
        vw: i32,
        vh: i32,
        pov: Option<PlayerSnapshot>,
        sampled: &SampledFrame,
        cur_tick: f64,
        tick_dt: f64,
    ) {
        let mh = sampled.match_hud;
        let obj = sampled.objective;

        // 1. Top Match Status Bar (`HudMatchStatus`: BGFrame + TeamStatus — ONLY in Valve Matchmaking!)
        if let Some(mh) = mh {
            if mh.valid {
                // Exact Source Engine `gpGlobals->curtime = (demo_tick + server_tick_offset) * tick_interval`!
                let server_time = (cur_tick + mh.server_tick_offset as f64) * tick_dt;
                let use_match_hud = mh.match_group_type > 0;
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

                    // Exact Valve `CTFTeamStatus::PerformLayout()` top team portrait bar!
                    if self.team_status_cfg.visible {
                        self.paint_team_status_bar(vw, vh, pov, &mh, server_time);
                    }
                }

                // Round Timer (Classic slanted plate vs Match centered text; KOTH uses HudKothTimeStatus)
                if mh.is_koth {
                    self.paint_koth_timers(vw, vh, &mh, obj, server_time, use_match_hud);
                } else if mh.main_timer.active {
                    self.paint_round_timer(vw, vh, pov, &mh, server_time, use_match_hud);
                }

                // Payload Escort bar (with checkpoint dots from `CTFObjectiveResource::m_flPathDistance`)
                if mh.escort.active {
                    self.paint_payload_escort(vw, vh, &mh, obj);
                }
            }
        }

        // 2. Control Point Icons (for CP / KOTH / AD maps when no single payload track replaces them)
        if let Some(obj) = obj {
            let is_escort = mh.map_or(false, |m| m.escort.active);
            if obj.valid && obj.num_control_points > 0 && !is_escort {
                self.paint_control_points(vw, vh, &obj);
            }
        }
    }

    fn paint_team_status_bar(
        &mut self,
        vw: i32,
        vh: i32,
        pov: Option<PlayerSnapshot>,
        mh: &MatchHudState,
        cur_time: f64,
    ) {
        let mut blu: Vec<(u8, u8, bool, f32)> = Vec::with_capacity(16);
        let mut red: Vec<(u8, u8, bool, f32)> = Vec::with_capacity(16);
        let pov_eid = pov.map(|p| p.entity_id).unwrap_or(0);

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
                blu.push(entry);
            } else {
                red.push(entry);
            }
        }
        if blu.is_empty() && red.is_empty() {
            return;
        }
        // Valve puts the local player in the innermost slot (index 0)
        for list in [&mut blu, &mut red] {
            if let Some(pos) = list.iter().position(|&(s, _, _, _)| s == pov_eid) {
                let item = list.remove(pos);
                list.insert(0, item);
            }
        }

        let cfg = self.team_status_cfg.clone();
        let sc = |v: i32| VguiScheme::proportional_scale(vh, v);
        let slot_h = sc(cfg.slot_tall).max(12);
        let slot_y = sc(cfg.slot_ypos);
        let resp_font = self.scheme.resolve_font("HudFontSmallestBold", vh, true);

        let t1_x = compute_pos(Some(&cfg.team1_base_x), 0, 0, vw, vh, true);
        let t2_x = compute_pos(Some(&cfg.team2_base_x), 0, 0, vw, vh, true);

        let teams = [
            (
                &blu,
                t1_x,
                sc(cfg.team1_max_expand),
                cfg.team1_grow_east,
                cfg.team1_bg,
            ),
            (
                &red,
                t2_x,
                sc(cfg.team2_max_expand),
                cfg.team2_grow_east,
                cfg.team2_bg,
            ),
        ];

        for (roster, base_x, max_expand, grow_east, bg_col) in teams {
            let count = roster.len() as i32;
            if count == 0 {
                continue;
            }
            let t_gap = ((count - 6) as f32 / 6.0).clamp(0.0, 1.0);
            let gap_norm =
                (cfg.gap_6v6 as f32 + (cfg.gap_12v12 - cfg.gap_6v6) as f32 * t_gap).round() as i32;
            let gap = sc(gap_norm).max(1);
            let max_sz = sc(cfg.max_size).max(10);
            let slot_w = if count <= 6 {
                max_sz
            } else {
                ((max_expand - gap * (count - 1)) / count).max(8)
            };
            let step = slot_w + gap;

            for (i, &(_slot, cls, alive, resp_time)) in roster.iter().enumerate() {
                let x = if grow_east {
                    base_x + step * i as i32
                } else {
                    base_x - step * i as i32 - slot_w
                };

                // Team-colored panel background (dimmed when dead)
                let panel_bg = if alive {
                    bg_col
                } else {
                    VguiColor::rgba(45, 43, 42, 210)
                };
                self.surface
                    .draw_filled_rect(x as f32, slot_y as f32, slot_w as f32, slot_h as f32, panel_bg);

                // Class icon portrait
                if (1..=9).contains(&cls) {
                    if let Some(meta) = self
                        .surface
                        .load_vgui_texture(&self.fs, CLASS_PORTRAIT_ICON[cls as usize], true)
                    {
                        let icon_sz = (slot_w.min(slot_h) as f32 * 0.86).round();
                        let ix = x as f32 + (slot_w as f32 - icon_sz) * 0.5;
                        let iy = slot_y as f32 + (slot_h as f32 - icon_sz) * 0.5;
                        let tint = if alive {
                            VguiColor::WHITE
                        } else {
                            VguiColor::rgba(110, 110, 110, 165)
                        };
                        self.surface.draw_textured_rect(
                            ix,
                            iy,
                            icon_sz,
                            icon_sz,
                            [0.0, 0.0, 1.0, 1.0],
                            meta.tex_id,
                            tint,
                            VguiBlendMode::Alpha,
                        );
                    }
                }

                // Respawn countdown seconds when dead (clamped to valid 1..=30s window)
                if !alive && resp_time > cur_time as f32 {
                    let delta = resp_time - cur_time as f32;
                    if delta > 0.0 && delta <= 30.0 {
                        let rem = delta.ceil() as i32;
                        let txt = format!("{rem}");
                        let (tw, th) = self.surface.fonts.measure_text(&resp_font, &txt);
                        self.surface.draw_text(
                            &resp_font,
                            x as f32 + (slot_w as f32 - tw) * 0.5,
                            slot_y as f32 + (slot_h as f32 - th) * 0.5,
                            &txt,
                            VguiColor::rgba(235, 226, 202, 240),
                        );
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
        let time_str = format_timer_mmss(secs);
        let root = if use_match_hud {
            &mut self.time_panel_match
        } else {
            &mut self.time_panel_classic
        };

        if let Some(bg) = root.find_child_mut("TimePanelBG") {
            let is_red = pov.map_or(false, |p| p.team == 2);
            bg.image = if is_red {
                "../hud/objectives_timepanel_red_bg".to_owned()
            } else {
                "../hud/objectives_timepanel_blue_bg".to_owned()
            };
        }
        if let Some(lbl) = root.find_child_mut("TimePanelValue") {
            lbl.label_text = time_str;
        }
        let in_setup = mh.in_setup || mh.main_timer.in_setup;
        if let Some(sl) = root.find_child_mut("SetupLabel") {
            sl.visible = in_setup;
        }
        if let Some(sb) = root.find_child_mut("SetupBG") {
            sb.visible = in_setup;
        }
        if let Some(ol) = root.find_child_mut("OvertimeLabel") {
            ol.visible = mh.in_overtime;
        }
        if let Some(ob) = root.find_child_mut("OvertimeBG") {
            ob.visible = mh.in_overtime;
        }
        if let Some(pb) = root.find_child_mut("TimePanelProgressBar") {
            let max_l = mh.main_timer.max_length.max(1) as f32;
            pb.progress = (secs / max_l).clamp(0.0, 1.0);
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

        if let Some(bt) = root.find_descendant_mut("BlueTimer") {
            if let Some(v) = bt.find_child_mut("TimePanelValue") {
                v.label_text = format_timer_mmss(blu_s);
            }
        }
        if let Some(rt) = root.find_descendant_mut("RedTimer") {
            if let Some(v) = rt.find_child_mut("TimePanelValue") {
                v.label_text = format_timer_mmss(red_s);
            }
        }
        let owner = obj.map(|o| o.owner[0]).unwrap_or(0);
        if let Some(act) = root.find_child_mut("ActiveTimerBG") {
            if !use_match_hud && owner == 3 {
                act.visible = true;
                act.xpos_str = blue_ax.to_string();
            } else if !use_match_hud && owner == 2 {
                act.visible = true;
                act.xpos_str = red_ax.to_string();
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

    fn paint_payload_escort(
        &mut self,
        vw: i32,
        vh: i32,
        mh: &MatchHudState,
        obj: Option<ObjectiveResourceState>,
    ) {
        let frac = mh.escort.progress.clamp(0.0, 1.0);
        if let Some(pb) = self.escort_root.find_child_mut("ProgressBar") {
            pb.progress = frac;
        }
        if let Some(item) = self.escort_root.find_child_mut("EscortItemPanel") {
            item.bounds_override = None;
            let show_caps = mh.escort.num_cappers > 0;
            if let Some(cn) = item.find_child_mut("CapNumPlayers") {
                cn.visible = show_caps;
            }
            if let Some(ci) = item.find_child_mut("CapPlayerImage") {
                ci.visible = show_caps;
            }
            if let Some(sb) = item.find_child_mut("Speed_Backwards") {
                sb.visible = mh.escort.speed_level < 0;
            }
        }

        let mut vars = HashMap::with_capacity(2);
        vars.insert("numcappers".to_owned(), format!("{}", mh.escort.num_cappers));
        vars.insert("recede".to_owned(), String::new());

        // Pass 1: solve container + `LevelBar` + `EscortItemPanel` unpinned dimensions
        self.escort_root.solve_tree(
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

        // Exact Valve `CTFHudEscort::OnTick()` (`tf_hud_escort.cpp:757-766`):
        // `newX = level_bar.rel_x + (level_bar.wide * progress) - (escort_item.wide / 2)`!
        let bar_rel = self
            .escort_root
            .find_child("LevelBar")
            .filter(|b| b.wide > 0)
            .or_else(|| self.escort_root.find_child("Cart_Tracks").filter(|b| b.wide > 0))
            .or_else(|| self.escort_root.find_child("ProgressBar").filter(|b| b.wide > 0))
            .map(|b| (b.rel_x, b.wide));
        if let Some((bar_rx, bar_w)) = bar_rel {
            if let Some(item) = self.escort_root.find_child_mut("EscortItemPanel") {
                let new_x = bar_rx + (bar_w as f32 * frac).round() as i32 - item.wide / 2;
                item.bounds_override = Some([new_x, item.rel_y, item.wide, item.tall]);
            }
            // Pass 2: re-solve `EscortItemPanel` and its children (e.g. `technohud` FillBar!)
            self.escort_root.solve_tree(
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
        }

        let empty_anim = HashMap::new();
        self.escort_root.paint_tree(
            &self.fs,
            &self.scheme,
            &self.localize,
            &vars,
            &empty_anim,
            &mut self.surface,
            255,
            true,
        );

        // Draw Payload checkpoint nodes along `LevelBar` (`tf_hud_escort.cpp:1080-1108`)!
        if let Some(obj) = obj {
            if obj.valid && obj.num_control_points > 0 {
                let bar = self
                    .escort_root
                    .find_child("LevelBar")
                    .filter(|b| b.wide > 0)
                    .or_else(|| self.escort_root.find_child("Cart_Tracks").filter(|b| b.wide > 0))
                    .map(|b| (b.abs_x, b.wide));
                let tmpl = self
                    .escort_root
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
                            let cp_x = bar_x + (bar_w as f32 * dist.clamp(0.0, 1.0)) as i32 - cp_w / 2;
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

    fn paint_control_points(&mut self, vw: i32, vh: i32, obj: &ObjectiveResourceState) {
        let count = (obj.num_control_points as usize).min(8);
        if count == 0 {
            return;
        }
        let mut visible_indices: Vec<usize> = Vec::with_capacity(count);
        for i in 0..count {
            if obj.cp_visible != 0 && (obj.cp_visible & (1u8 << i)) == 0 {
                continue;
            }
            visible_indices.push(i);
        }
        if visible_indices.is_empty() {
            return;
        }
        let icon_sz = VguiScheme::proportional_scale(vh, if self.minmode { 26 } else { 37 });
        let gap = VguiScheme::proportional_scale(vh, 6);
        let total_w =
            icon_sz * visible_indices.len() as i32 + gap * (visible_indices.len() as i32 - 1);
        let start_x = (vw - total_w) / 2;
        let y = vh - icon_sz - VguiScheme::proportional_scale(vh, 14);

        for (slot, &i) in visible_indices.iter().enumerate() {
            let x = start_x + slot as i32 * (icon_sz + gap);
            let locked = obj.is_point_locked(i);
            let mat = match (obj.owner[i], locked) {
                (2, true) => "../sprites/obj_icons/icon_obj_red_locked",
                (3, true) => "../sprites/obj_icons/icon_obj_blu_locked",
                (_, true) => "../sprites/obj_icons/icon_obj_neutral_locked",
                (2, false) => "../sprites/obj_icons/icon_obj_red",
                (3, false) => "../sprites/obj_icons/icon_obj_blu",
                (_, false) => "../sprites/obj_icons/icon_obj_neutral",
            };
            if let Some(meta) = self.surface.load_vgui_texture(&self.fs, mat, true) {
                self.surface.draw_textured_rect(
                    x as f32,
                    y as f32,
                    icon_sz as f32,
                    icon_sz as f32,
                    [0.0, 0.0, 1.0, 1.0],
                    meta.tex_id,
                    VguiColor::WHITE,
                    VguiBlendMode::Alpha,
                );
            } else {
                let col = match obj.owner[i] {
                    2 => VguiColor::rgba(198, 66, 56, 225),
                    3 => VguiColor::rgba(76, 134, 206, 225),
                    _ => VguiColor::rgba(190, 184, 174, 215),
                };
                self.surface
                    .draw_rounded_rect(x as f32, y as f32, icon_sz as f32, icon_sz as f32, 3.0, 15, col);
            }
        }
    }

    /// Exact Valve `CHudBaseDeathNotice::Paint` (`hud_basedeathnotice.cpp:124-260`) configured
    /// straight from `scripts/hudlayout.res` + `scripts/mod_textures.txt`!
    fn paint_death_notices(&mut self, vw: i32, vh: i32, tl: &DemoTimeline, cur_tick: i32) {
        let cfg = self.death_notice_cfg.clone();
        let window_ticks = (6.0 / tl.tick_interval.max(0.005)) as i32;
        let idx = tl.kills.partition_point(|k| k.tick <= cur_tick);
        let start = idx.saturating_sub(cfg.max_notices);
        let recent: Vec<_> = tl.kills[start..idx]
            .iter()
            .filter(|k| cur_tick - k.tick <= window_ticks)
            .collect();
        if recent.is_empty() {
            return;
        }

        let wide = crate::vgui2::layout::compute_wide(
            Some(&cfg.wide),
            Some(&cfg.tall),
            vw,
            vw,
            vh,
            vh,
            true,
            false,
        );
        let tall = crate::vgui2::layout::compute_tall(
            Some(&cfg.tall),
            Some(&cfg.wide),
            vh,
            vw,
            vh,
            vh,
            true,
            false,
        );
        let base_x = compute_pos(Some(&cfg.xpos), 0, wide, vw, vh, true);
        let base_y = compute_pos(Some(&cfg.ypos), 0, tall, vh, vh, true);
        let line_h = VguiScheme::proportional_scale(vh, cfg.line_height).max(14) as f32;
        let line_sp = VguiScheme::proportional_scale(vh, cfg.line_spacing).max(2) as f32;
        let corner_r = VguiScheme::proportional_scale(vh, cfg.corner_radius).max(0) as f32;
        let x_margin = VguiScheme::proportional_scale(vh, 10).max(6) as f32;

        let fspec = self.scheme.resolve_font(&cfg.text_font, vh, true);
        let (space_w, text_h) = self.surface.fonts.measure_text(&fspec, " ");
        let gap = space_w.max(4.0);

        let plus_str = " + ";
        let (plus_w, _) = self.surface.fonts.measure_text(&fspec, plus_str);

        for (i, k) in recent.iter().enumerate() {
            let is_local = tl.pov_entity_id.map_or(false, |pe| {
                let pe8 = pe as u8;
                pe8 == k.attacker_entity || pe8 == k.assister_entity || pe8 == k.victim_entity
            });
            let atk_raw = sanitize_display_name(&k.attacker);
            let ast_raw = sanitize_display_name(&k.assister);
            let vic_raw = sanitize_display_name(&k.victim);
            let is_world_or_suicide = k.attacker_entity == 0
                || k.attacker_entity == k.victim_entity
                || atk_raw.is_empty();
            let is_plain_suicide = is_world_or_suicide
                && matches!(
                    k.weapon.to_ascii_lowercase().as_str(),
                    "world" | "worldspawn" | "suicide" | "trigger_hurt"
                );

            let (left_primary, left_assister, right_primary, right_suffix, right_team) =
                if is_plain_suicide {
                    // Exact Valve TF2 format: `[skull] victim bid farewell, cruel world!`
                    ("", "", vic_raw.as_str(), " bid farewell, cruel world!", k.victim_team)
                } else if is_world_or_suicide {
                    ("", "", vic_raw.as_str(), "", k.victim_team)
                } else {
                    (
                        atk_raw.as_str(),
                        ast_raw.as_str(),
                        vic_raw.as_str(),
                        "",
                        k.victim_team,
                    )
                };
            let left_team = k.attacker_team;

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

            // Resolve weapon icon from `mod_textures.txt` (`dfile` for dark bg, `file` for cream POV bg)
            let icon_key = if is_plain_suicide { "skull_tf" } else { &k.weapon };
            let icon_opt = self.lookup_kill_icon(icon_key, is_local, (line_h - 2.0).max(10.0));
            let fallback_txt = if icon_opt.is_none() {
                format!("[{}]", k.weapon)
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
                atk_w + gap
            } else {
                atk_w + plus_w + ast_w + gap
            };
            let total_w = left_total_w + mid_w + gap + vic_w + suf_w + x_margin * 2.0;
            let y = base_y as f32 + (line_h + line_sp) * i as f32;
            let x = if cfg.right_justify {
                (base_x + wide) as f32 - total_w
            } else {
                base_x as f32
            };

            let bg_col = if is_local { cfg.local_bg } else { cfg.base_bg };
            self.surface
                .draw_rounded_rect(x, y, total_w, line_h, corner_r, 15, bg_col);

            let neutral_c = if is_local {
                cfg.local_player_color
            } else {
                cfg.icon_color
            };
            let team_c = |team: u8| -> VguiColor {
                match team {
                    2 => cfg.team_red,
                    3 => cfg.team_blue,
                    _ => neutral_c,
                }
            };

            let mut cx = x + x_margin;
            let ty = y + (line_h - text_h) * 0.5;
            if !left_primary.is_empty() {
                self.surface.draw_text(&fspec, cx, ty, left_primary, team_c(left_team));
                cx += atk_w;
                if !left_assister.is_empty() {
                    self.surface.draw_text(&fspec, cx, ty, plus_str, neutral_c);
                    cx += plus_w;
                    self.surface
                        .draw_text(&fspec, cx, ty, left_assister, team_c(k.assister_team));
                    cx += ast_w;
                }
                cx += gap;
            }
            if let Some((tex_id, uv, iw, ih)) = icon_opt {
                let iy = y + (line_h - ih) * 0.5;
                self.surface.draw_textured_rect(
                    cx,
                    iy,
                    iw,
                    ih,
                    uv,
                    tex_id,
                    neutral_c,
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

    fn lookup_kill_icon(
        &mut self,
        weapon: &str,
        pov_highlight: bool,
        desired_h: f32,
    ) -> Option<(u32, [f32; 4], f32, f32)> {
        let key = weapon.trim().to_ascii_lowercase();
        let entry = self
            .mod_textures
            .get(&key)
            .or_else(|| {
                key.strip_prefix("tf_weapon_")
                    .and_then(|s| self.mod_textures.get(s))
            })
            .or_else(|| {
                key.strip_prefix("weapon_")
                    .and_then(|s| self.mod_textures.get(s))
            })
            .or_else(|| {
                if matches!(key.as_str(), "world" | "worldspawn" | "trigger_hurt") {
                    self.mod_textures.get("skull_tf")
                } else {
                    None
                }
            })?
            .clone();

        let mat = if pov_highlight && !entry.file.is_empty() {
            &entry.file
        } else if !entry.dfile.is_empty() {
            &entry.dfile
        } else {
            &entry.file
        };
        let meta = self.surface.load_vgui_texture(&self.fs, mat, false)?;
        if meta.width == 0 || meta.height == 0 || entry.h <= 0.0 || entry.w <= 0.0 {
            return None;
        }
        let aw = meta.width as f32;
        let ah = meta.height as f32;
        let uv = [
            entry.x / aw,
            entry.y / ah,
            (entry.x + entry.w) / aw,
            (entry.y + entry.h) / ah,
        ];
        let disp_w = (entry.w / entry.h) * desired_h;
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

fn format_timer_mmss(secs: f32) -> String {
    let total = secs.floor().max(0.0) as u32;
    let m = total / 60;
    let s = total % 60;
    format!("{m}:{s:02}")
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

fn sanitize_display_name(s: &str) -> String {
    s.chars()
        .filter(|&c| !matches!(c, '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'))
        .collect()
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
    // Load via `load_kv_file` so custom HUDs with `#base` in `scripts/mod_textures.txt` work!
    if let Some(root) = load_kv_file(fs, "scripts/mod_textures.txt") {
        if let Some(td) = root.find("TextureData") {
            for item in td.children() {
                if !item.is_section() {
                    continue;
                }
                let dfile = item.get_str("dfile").unwrap_or("").replace('\\', "/");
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
                            x,
                            y,
                            w,
                            h,
                        });
                }
            }
        }
    }
    // Fallback raw text scan if custom HUD's `mod_textures.txt` didn't merge stock `d_images`
    if map.len() < 16 {
        let stock_fs = VguiFs::open(fs.tf_dir(), HudProfile::Vanilla);
        if let Some(loaded) = stock_fs.read_file("scripts/mod_textures.txt") {
            let txt = decode_source_text(&loaded.bytes);
            if let Some(root) = crate::vgui2::kv::parse_kv_str(&txt) {
                if let Some(td) = root.find("TextureData") {
                    for item in td.children() {
                        if !item.is_section() {
                            continue;
                        }
                        let dfile = item.get_str("dfile").unwrap_or("").replace('\\', "/");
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
                                    x,
                                    y,
                                    w,
                                    h,
                                });
                        }
                    }
                }
            }
        }
    }
    map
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
