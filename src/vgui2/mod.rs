//! From-scratch Valve VGUI2 engine for authentic Vanilla and Custom TF2 HUD rendering:
//! - [`fs`]: Source Engine `GAME` search-path stack (`tf/custom/*` + loose `tf/` + VPKs) & `#base` resolution
//! - [`kv`]: Full Valve `KeyValues` parser (`#base`, `#include`, conditionals, `_minmode`, `if_*` blocks)
//! - [`localize`]: `tf_english.txt` UTF-16LE/UTF-8 string table & `%variable%` substitution
//! - [`scheme`]: `ClientScheme.res` Colors, `CustomFontFiles`, resolution-aware `Fonts`, & 3 border types
//! - [`anim`]: `AnimationController` (`hudanimations_manifest.txt` + `hudanimations*.txt`)
//! - [`font`]: TrueType glyph rasterizer & premultiplied RGBA8 atlas (`antialias`, `outline`, `dropshadow`, `blur`)
//! - [`surface`]: `ISurface` 2D geometry emitter, lazy VTF/VMT texture cache, & Vulkan draw batch
//! - [`layout`]: `VPanel` tree, `ComputePos`/`ComputeWide`/`ComputeTall`, & `VPanel::Solve()` `pin_to_sibling`
//! - [`tf2_hud`]: Live TF2 HUD elements wired to `DemoTimeline` / `SampledFrame`

pub mod anim;
pub mod font;
pub mod fs;
pub mod kv;
pub mod layout;
pub mod localize;
pub mod scheme;
pub mod surface;
pub mod tf2_hud;

pub use fs::{DiscoveredHud, HudProfile, VguiFs};
pub use surface::{VguiBlendMode, VguiDrawCall, VguiFrameBatch, VguiGpuVertex, VguiTextureUpload};
pub use tf2_hud::{HudRenderInput, Tf2VguiHud};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vgui2::kv::{evaluate_conditional, parse_kv_str};
    use crate::vgui2::layout::{compute_pos, compute_tall, compute_wide, VPanelNode};
    use crate::vgui2::localize::LocalizeTable;
    use crate::vgui2::scheme::{VguiColor, VguiScheme};
    use std::collections::HashMap;
    use std::path::PathBuf;

    #[test]
    fn kv_parser_handles_conditionals_minmode_and_base_merge() {
        let override_txt = r#"
            "Resource/UI/HudPlayerHealth.res"
            {
                "PlayerStatusHealthValue"
                {
                    "xpos"          "c-212"     [$WIN32]
                    "xpos"          "999"       [$X360]
                    "xpos_minmode"  "c-172"     [$WIN32]
                    "font"          "HudFont52Bold"
                    "font_minmode"  "HudFont36Bold"
                }
            }
        "#;
        let base_txt = r#"
            "Resource/UI/HudPlayerHealth.res"
            {
                "PlayerStatusHealthValue"
                {
                    "xpos"          "76"
                    "ypos"          "52"
                    "wide"          "150"
                    "tall"          "40"
                    "labelText"     "%Health%"
                }
                "ExtraBasePanel"
                {
                    "visible"       "1"
                }
            }
        "#;
        assert!(evaluate_conditional("[$WIN32]"));
        assert!(evaluate_conditional("[$LINUX]"));
        assert!(!evaluate_conditional("[$X360]"));
        assert!(evaluate_conditional("[!$X360]"));

        let mut kv = parse_kv_str(override_txt).unwrap();
        let base = parse_kv_str(base_txt).unwrap();
        kv.merge_from_base(&base);

        let hp = kv.find("PlayerStatusHealthValue").unwrap();
        assert_eq!(hp.get_str("xpos"), Some("c-212"));
        assert_eq!(hp.get_str("ypos"), Some("52"));
        assert_eq!(hp.get_str("labelText"), Some("%Health%"));
        assert!(kv.find("ExtraBasePanel").is_some());

        kv.process_suffix_keys("_minmode");
        let hp_min = kv.find("PlayerStatusHealthValue").unwrap();
        assert_eq!(hp_min.get_str("xpos"), Some("c-172"));
        assert_eq!(hp_min.get_str("font"), Some("HudFont36Bold"));
    }

    #[test]
    fn vpanel_compute_pos_wide_tall_and_pin_to_sibling_match_valve() {
        // 1920x1080 -> 480p scale = 2.25
        let sw = 1920;
        let sh = 1080;
        assert_eq!(compute_wide(Some("f0"), None, 0, sw, sh, sh, true, false), 1920);
        assert_eq!(compute_wide(Some("f10"), None, 0, sw, sh, sh, true, false), 1920 - 22);
        assert_eq!(compute_tall(Some("480"), None, 0, sw, sh, sh, true, false), 1080);

        // Center, right, proportional-self, and chained arithmetic (`rs1-5`)
        assert_eq!(compute_pos(Some("c-100"), 0, 200, sw, sh, true), 960 - 225);
        assert_eq!(compute_pos(Some("r95"), 0, 94, sw, sh, true), 1920 - 213);
        assert_eq!(compute_pos(Some("cs-0.5"), 0, 200, sw, sh, true), 960 - 100);
        assert_eq!(compute_pos(Some("rs1-5"), 0, 200, sw, sh, true), 1920 - 200 - 11);

        // Exact Valve `VPanel::Solve()` `pin_to_sibling` sign inversion on TOPLEFT!
        // `technohud` pins shadows with `xpos "-1" ypos "-1" pin_to_sibling "Main"` -> shifts +1,+1!
        let kv = parse_kv_str(
            r#"
            "Root"
            {
                "Main"
                {
                    "ControlName" "CExLabel"
                    "fieldName"   "Main"
                    "xpos"        "100"
                    "ypos"        "200"
                    "wide"        "80"
                    "tall"        "40"
                }
                "Shadow"
                {
                    "ControlName"    "CExLabel"
                    "fieldName"      "Shadow"
                    "xpos"           "-1"
                    "ypos"           "-1"
                    "wide"           "80"
                    "tall"           "40"
                    "pin_to_sibling" "Main"
                }
                "RightEdge"
                {
                    "ControlName"           "CExLabel"
                    "fieldName"             "RightEdge"
                    "xpos"                  "0"
                    "ypos"                  "0"
                    "wide"                  "50"
                    "tall"                  "40"
                    "pin_to_sibling"        "Main"
                    "pin_corner_to_sibling" "PIN_TOPLEFT"
                    "pin_to_sibling_corner" "PIN_TOPRIGHT"
                }
            }
        "#,
        )
        .unwrap();

        let scheme = VguiScheme::default();
        let loc = LocalizeTable::default();
        let vars = HashMap::new();
        let fs = VguiFs::open(PathBuf::from("/nonexistent").as_path(), HudProfile::Vanilla);
        let mut surf = surface::VguiSurface::new(font::VguiFontManager::load(&fs, &scheme));

        let mut root = VPanelNode::from_kv(&kv, &scheme, true);
        root.wide_str = "640".into();
        root.tall_str = "480".into();
        root.solve_tree(0, 0, 640, 480, 640, 480, &scheme, &mut surf, &loc, &vars);

        let main = root.find_child("Main").unwrap();
        let shadow = root.find_child("Shadow").unwrap();
        let right = root.find_child("RightEdge").unwrap();
        assert_eq!((main.abs_x, main.abs_y), (100, 200));
        // `iSign = -1` on PIN_TOPLEFT -> `basePos(-1) * (-1) = +1`!
        assert_eq!((shadow.abs_x, shadow.abs_y), (101, 201));
        assert_eq!((right.abs_x, right.abs_y), (180, 200));
    }

    #[test]
    fn localize_resolves_tokens_and_dialog_variables() {
        let mut loc = LocalizeTable::default();
        loc.insert("TF_Ubercharge", "ÜBERCHARGE: %charge%%");
        let mut vars = HashMap::new();
        vars.insert("charge".to_owned(), "87".to_owned());
        assert_eq!(loc.resolve_text("#TF_Ubercharge", &vars), "ÜBERCHARGE: 87%");
    }

    #[test]
    fn valve_zpos_order_paints_equal_positive_shadows_behind_foreground() {
        // Valve `HudAmmoWeapons.res` child order:
        // 0: HudWeaponAmmoBG (zpos 1)
        // 1: AmmoInClip (zpos 5)
        // 2: AmmoInClipShadow (zpos 5)
        // 3: AmmoInReserve (zpos 7)
        // 4: AmmoInReserveShadow (zpos 7)
        let order = layout::compute_vgui_zpos_order(&[1, 5, 5, 7, 7]);
        assert_eq!(order, vec![0, 2, 1, 4, 3]);
    }

    #[test]
    fn valve_distance_alpha_sdf_masks_outlines_and_glows() {
        // 3x1 gradient red base, 3x1 detail SDF alpha = [0.0 (outside), 0.55 (outline band), 1.0 (inside)]
        let base = [
            200, 40, 40, 255,
            200, 40, 40, 255,
            200, 40, 40, 255,
        ];
        let detail = [
            255, 255, 255, 0,
            255, 255, 255, 140, // ~0.55 -> right inside outline band!
            255, 255, 255, 255,
        ];
        let sdf = surface::ValveSdfParams {
            detail_blend_mode: 8,
            detail_blend_factor: 1.0,
            distance_alpha_from_detail: true,
            soft_edges: true,
            edge_softness_start: 0.5,
            edge_softness_end: 0.4,
            outline: true,
            outline_color: [0.9, 0.9, 0.7],
            outline_alpha: 1.0,
            outline_start0: 0.35,
            outline_start1: 0.50,
            outline_end0: 0.60,
            outline_end1: 0.75,
            glow: true,
            glow_color: [0.0, 0.0, 0.0],
            glow_alpha: 0.5,
            glow_start: 0.05,
            glow_end: 0.5,
            ..Default::default()
        };
        let (w, h, out) = surface::evaluate_valve_distance_alpha(3, 1, &base, Some((3, 1, &detail)), &sdf);
        assert_eq!((w, h), (3, 1));
        // Pixel 0 (outside SDF = 0.0): fully transparent!
        assert_eq!(out[3], 0);
        // Pixel 1 (SDF = 0.55): warm outline color `[0.9, 0.9, 0.7]` (~230, 230, 179), opaque!
        assert!(out[4] > 215 && out[5] > 215 && out[6] > 165 && out[7] == 255);
        // Pixel 2 (inside SDF = 1.0): base red `[200, 40, 40]`, opaque!
        assert_eq!((out[8], out[9], out[10], out[11]), (200, 40, 40, 255));
    }

    #[test]
    fn valve_cp_lock_logic_matches_5cp_and_koth() {
        let mut obj = crate::entity::ObjectiveResourceState {
            valid: true,
            num_control_points: 5,
            owner: [3, 3, 0, 2, 2, 0, 0, 0],
            team_can_cap: [0x1F, 0x1F],
            team_can_cap_valid: true,
            ..Default::default()
        };
        // Mid neutral -> only mid (2) unlocked; 0, 1, 3, 4 locked!
        assert_eq!(
            (0..5).map(|i| obj.is_point_locked(i)).collect::<Vec<_>>(),
            vec![true, true, false, true, true]
        );
        // RED owns mid -> BLU 2nd (1) and mid (2) unlocked; 0, 3, 4 locked!
        obj.owner[2] = 2;
        assert_eq!(
            (0..5).map(|i| obj.is_point_locked(i)).collect::<Vec<_>>(),
            vec![true, false, false, true, true]
        );
        // KOTH single point owned by RED -> unlocked for BLU!
        let koth = crate::entity::ObjectiveResourceState {
            valid: true,
            num_control_points: 1,
            owner: [2, 0, 0, 0, 0, 0, 0, 0],
            team_can_cap: [1, 1],
            team_can_cap_valid: true,
            ..Default::default()
        };
        assert!(!koth.is_point_locked(0));
    }

    #[test]
    fn cp_layout_parser_handles_multirow_hadal_and_kill_icon_mapping() {
        let mut obj = crate::entity::ObjectiveResourceState {
            valid: true,
            num_control_points: 4,
            cp_visible: 0x0F,
            cp_in_mini_round: 0x0F,
            ..Default::default()
        };
        let layout = b"3,0 1 2";
        obj.cap_layout[..layout.len()].copy_from_slice(layout);
        obj.cap_layout_len = layout.len() as u8;
        assert_eq!(tf2_hud::parse_cp_layout_rows(&obj), vec![vec![3], vec![0, 1, 2]]);

        assert_eq!(tf2_hud::resolve_kill_icon_key("sniperrifle", 1, 0, false), "headshot");
        assert_eq!(
            tf2_hud::resolve_kill_icon_key("machina", 1, 1, false),
            "headshot_player_penetration"
        );
        assert_eq!(
            tf2_hud::resolve_kill_icon_key("ambassador", 1, 0, false),
            "ambassador_headshot"
        );
        assert_eq!(tf2_hud::resolve_kill_icon_key("knife", 2, 0, false), "backstab");
        assert_eq!(tf2_hud::resolve_kill_icon_key("world", 0, 0, true), "skull_tf");
    }

    #[test]
    fn font_resolution_scales_proportionally_above_highest_yres_band() {
        let mut scheme = VguiScheme::default();
        scheme.fonts.insert(
            "testfont".to_owned(),
            vec![scheme::SchemeFontTier {
                face_name: "TF2 Build".to_owned(),
                tall: 24,
                weight: 700,
                blur: 0,
                scanlines: 0,
                scalex: 1.0,
                scaley: 1.0,
                yres_min: 1000,
                yres_max: 1199,
                flags: scheme::FontFlags {
                    antialias: true,
                    dropshadow: true,
                    ..Default::default()
                },
            }],
        );
        // At 1440p (above 1199), must select the 1000..1199 variant and scale tall proportionally!
        let f1440 = scheme.resolve_font("TestFont", 1440, false);
        assert_eq!(f1440.face_name, "TF2 Build");
        assert!(f1440.tall_px >= 28 && f1440.tall_px <= 30, "got tall_px={}", f1440.tall_px);
    }

    #[test]
    fn live_tf2_loads_both_vanilla_and_custom_technohud_cleanly() {
        let tf_dir = PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".local/share/Steam/steamapps/common/Team Fortress 2/tf");
        if !tf_dir.join("tf2_misc_dir.vpk").is_file() {
            return;
        }

        // 1. Vanilla TF2 HUD
        let vanilla = Tf2VguiHud::load(&tf_dir, HudProfile::Vanilla, false);
        assert!(vanilla.scheme.colors.len() > 50, "vanilla scheme colors");
        assert!(vanilla.scheme.fonts.len() > 30, "vanilla scheme fonts");
        assert!(vanilla.scheme.borders.len() > 10, "vanilla scheme borders");
        assert!(vanilla.surface.fonts.face_count() >= 5, "vanilla TTF fonts loaded");
        assert!(vanilla.anim.sequence_count() > 20, "vanilla hudanimations loaded");
        assert_eq!(
            vanilla.scheme.get_color("TanLight", VguiColor::BLACK),
            VguiColor::rgba(235, 226, 202, 255)
        );

        // 2. Custom `technohud` + `!00_tf2fps_lean_technohud` overlay via `AutoCustom`
        if tf_dir.join("custom/technohud").is_dir() {
            let custom = Tf2VguiHud::load(&tf_dir, HudProfile::AutoCustom, false);
            assert!(
                custom.scheme.colors.contains_key("healthnumbers"),
                "technohud #base th_colors.res loaded"
            );
            assert!(
                custom.scheme.fonts.contains_key("hudfont52bold"),
                "technohud #base th_fonts.res loaded"
            );
            assert!(
                custom.surface.fonts.face_count() > vanilla.surface.fonts.face_count(),
                "technohud custom TTF fonts loaded"
            );
        }
    }

    #[test]
    fn kv_tokenizer_preserves_utf8_escapes_and_parses_large_tables_linearly() {
        let mut big = String::from("\"lang\"\n{\n\"Tokens\"\n{\n");
        for i in 0..8000 {
            big.push_str(&format!(
                "\"TF_Key_{i}\" \"ÜBERCHARGE #{i}: \\\"100%\\\"\\npath\\\\sub\\tval\"\n"
            ));
        }
        big.push_str("}\n}\n");
        let t0 = std::time::Instant::now();
        let root = parse_kv_str(&big).unwrap();
        let elapsed_ms = t0.elapsed().as_millis();
        let toks = root.find("Tokens").unwrap();
        assert_eq!(toks.children().len(), 8000);
        assert_eq!(
            toks.get_str("TF_Key_0"),
            Some("ÜBERCHARGE #0: \"100%\"\npath\\sub\tval")
        );
        // Must stay strictly O(N) — previously O(N^2) took tens of seconds!
        assert!(
            elapsed_ms < 2000,
            "large KV parse regressed to superlinear: {elapsed_ms}ms"
        );
    }
}
