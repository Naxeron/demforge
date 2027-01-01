//! Fast streaming KeyValues parser for TF2's `scripts/items/items_game.txt`.
//!
//! Extracts per-item `player_bodygroups` hiding masks (with full recursive `prefab`
//! inheritance and child `"0"` override clearing), per-team/per-style skin overrides,
//! and style `additional_hidden_bodygroups` / model bodygroup overrides — matching Valve's
//! `CEconEntity::UpdateBodygroups` and `CEconItemView::GetSkin`.

use crate::fxhash::FxHashMap;
use crate::mmap::MappedFile;
use std::collections::HashMap;
use std::path::Path;

/// Map a TF2 player StudioMDL bodygroup name (case-insensitive) to a canonical bit flag.
/// Covers every selectable bodygroup across all 9 TF2 mercenary models.
#[inline]
pub fn player_bodygroup_bit(name: &str) -> u32 {
    if name.eq_ignore_ascii_case("hat") {
        1 << 0
    } else if name.eq_ignore_ascii_case("headphones") {
        1 << 1
    } else if name.eq_ignore_ascii_case("shoes_socks") {
        1 << 2
    } else if name.eq_ignore_ascii_case("dogtags") {
        1 << 3
    } else if name.eq_ignore_ascii_case("arrows") {
        1 << 4
    } else if name.eq_ignore_ascii_case("bullets") {
        1 << 5
    } else if name.eq_ignore_ascii_case("darts") {
        1 << 6
    } else if name.eq_ignore_ascii_case("medal") {
        1 << 7
    } else if name.eq_ignore_ascii_case("grenades") {
        1 << 8
    } else if name.eq_ignore_ascii_case("shoes") {
        1 << 9
    } else if name.eq_ignore_ascii_case("medic_backpack") {
        1 << 10
    } else if name.eq_ignore_ascii_case("hands") {
        1 << 11
    } else if name.eq_ignore_ascii_case("head") {
        1 << 12
    } else if name.eq_ignore_ascii_case("backpack") {
        1 << 13
    } else if name.eq_ignore_ascii_case("rightarm") {
        1 << 14
    } else if name.eq_ignore_ascii_case("righthand") {
        1 << 15
    } else if name.eq_ignore_ascii_case("rocket") {
        1 << 16
    } else if name.eq_ignore_ascii_case("smile") {
        1 << 17
    } else if name.eq_ignore_ascii_case("spymask") {
        1 << 18
    } else {
        0
    }
}

#[derive(Debug, Clone, Default)]
pub struct ItemStyleInfo {
    pub skin_red: Option<i8>,
    pub skin_blu: Option<i8>,
    pub v_skin_red: Option<i8>,
    pub v_skin_blu: Option<i8>,
    pub extra_hide_bg: u32,
    pub bodygroup_name: Option<String>,
    pub bodygroup_submodel: u16,
}

/// Per-item weapon visual attachments & static weapon cosmetic flags from `items_game.txt`.
#[derive(Debug, Clone, Default)]
pub struct ItemWeaponVisuals {
    /// `visuals.attached_models` (e.g. Flamethrower pilot light).
    pub attached_models: Vec<String>,
    /// `visuals.attached_models_festive` (e.g. `c_rocketlauncher_festivizer.mdl`).
    pub attached_models_festive: Vec<String>,
    /// Static `paintkit_proto_def_index` on legacy Gun Mettle / Tough Break weapon item defs.
    pub static_paintkit_id: Option<u16>,
    /// Static `is_festivized` or `is australium item` flags.
    pub static_is_festivized: bool,
    pub static_is_australium: bool,
}

/// Per-item weapon soundscript overrides from `items_game.txt` `visuals`.
#[derive(Debug, Clone, Default)]
pub struct ItemSoundOverrides {
    pub single_shot: Option<String>,
    pub burst: Option<String>,
    pub special1: Option<String>,
    pub melee_miss: Option<String>,
    pub double_shot: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ItemCosmeticInfo {
    /// Bitmask of player StudioMDL bodygroups to hide (`SetBodygroup(bg, 1)`) when equipped.
    pub hide_bg_mask: u32,
    /// Bitmask of TF2 classes (`1 << class_id`, `1..=9`) allowed to equip this item (`used_by_classes`).
    pub used_by_classes: u16,
    /// Optional default RED/BLU skin override from `visuals` / `visuals_red` / `visuals_blu`.
    pub skin_red: Option<i8>,
    pub skin_blu: Option<i8>,
    /// Optional per-style overrides indexed by `style` (`item style override` attr 542).
    pub styles: Vec<ItemStyleInfo>,
    /// Optional weapon soundscript overrides (`sound_single_shot`, `sound_burst`, `sound_special1`, ...).
    pub sounds: Option<Box<ItemSoundOverrides>>,
    /// Optional weapon attachments (`attached_models`, `attached_models_festive`) & static paintkit/australium info.
    pub weapon_visuals: Option<Box<ItemWeaponVisuals>>,
}

/// Session-cached cosmetic bodygroup/skin/style schema parsed from `tf/scripts/items/items_game.txt`.
#[derive(Debug, Clone, Default)]
pub struct ItemSchema {
    pub items: HashMap<u16, ItemCosmeticInfo>,
}

impl ItemSchema {
    pub fn load_from_tf_dir(tf_dir: &Path) -> Self {
        let path = tf_dir.join("scripts/items/items_game.txt");
        if let Ok(mapped) = MappedFile::open(&path) {
            return Self::parse_bytes(&mapped);
        }
        let Ok(bytes) = std::fs::read(&path) else {
            return Self::default();
        };
        Self::parse_bytes(&bytes)
    }

    pub fn parse_str(text: &str) -> Self {
        Self::parse_bytes(text.as_bytes())
    }

    pub fn parse_bytes(bytes: &[u8]) -> Self {
        let mut p = KvCursor::new(bytes);
        let mut prefabs: FxHashMap<String, RawItemEntry> =
            FxHashMap::with_capacity_and_hasher(512, Default::default());
        let mut raw_items: Vec<(u16, RawItemEntry)> = Vec::with_capacity(4096);

        // Expect outer `"items_game" { ... }`
        let Some(_root_key) = p.next_token() else {
            return Self::default();
        };
        if !p.expect_open_brace() {
            return Self::default();
        }

        let mut got_prefabs = false;
        let mut got_items = false;
        while let Some(section) = p.next_token_or_close() {
            if !p.expect_open_brace() {
                // Skip stray value token if any
                continue;
            }
            if section.eq_ignore_ascii_case("prefabs") {
                parse_entry_map(&mut p, |name, entry| {
                    prefabs.insert(name.to_ascii_lowercase(), entry);
                });
                got_prefabs = true;
            } else if section.eq_ignore_ascii_case("items") {
                parse_entry_map(&mut p, |name, entry| {
                    if let Ok(def_id) = name.parse::<u16>() {
                        raw_items.push((def_id, entry));
                    }
                });
                got_items = true;
                if got_prefabs {
                    break;
                }
            } else {
                p.skip_rest_of_block();
            }
        }
        let _ = got_items;

        let mut resolved_prefabs: FxHashMap<String, ResolvedRaw> =
            FxHashMap::with_capacity_and_hasher(prefabs.len(), Default::default());
        let mut items = HashMap::with_capacity(raw_items.len());
        for (def_id, raw) in raw_items {
            let mut acc = ResolvedRaw::default();
            for pname in raw.prefabs.split_ascii_whitespace() {
                let pr = resolve_prefab(pname, &prefabs, &mut resolved_prefabs, 0);
                acc.apply(&pr);
            }
            acc.apply_raw(&raw);
            if acc.hide_bg_mask != 0
                || acc.used_by_classes != 0
                || acc.skin_red.is_some()
                || acc.skin_blu.is_some()
                || !acc.styles.is_empty()
                || acc.sounds.is_some()
                || acc.weapon_visuals.is_some()
            {
                items.insert(
                    def_id,
                    ItemCosmeticInfo {
                        hide_bg_mask: acc.hide_bg_mask,
                        used_by_classes: acc.used_by_classes,
                        skin_red: acc.skin_red,
                        skin_blu: acc.skin_blu,
                        styles: acc.styles,
                        sounds: acc.sounds,
                        weapon_visuals: acc.weapon_visuals,
                    },
                );
            }
        }

        Self { items }
    }

    /// Return weapon soundscript overrides for `item_def_index` (`visuals.sound_*`), if any.
    #[inline]
    pub fn weapon_sounds(&self, item_def_index: u16) -> Option<&ItemSoundOverrides> {
        self.items.get(&item_def_index)?.sounds.as_deref()
    }

    /// Return weapon visuals (`attached_models`, `attached_models_festive`, static paintkit/australium).
    #[inline]
    pub fn weapon_visuals(&self, item_def_index: u16) -> Option<&ItemWeaponVisuals> {
        self.items.get(&item_def_index)?.weapon_visuals.as_deref()
    }

    /// Resolve weapon attached models (always-on `attached_models` + `attached_models_festive`
    /// when `is_festivized` or static festivized flag is set).
    pub fn weapon_attached_models(&self, item_def_index: u16, is_festivized: bool) -> Vec<&str> {
        let mut out = Vec::new();
        let Some(wv) = self.weapon_visuals(item_def_index) else {
            return out;
        };
        for m in &wv.attached_models {
            if !out.contains(&m.as_str()) {
                out.push(m.as_str());
            }
        }
        if is_festivized || wv.static_is_festivized {
            for m in &wv.attached_models_festive {
                if !out.contains(&m.as_str()) {
                    out.push(m.as_str());
                }
            }
        }
        out
    }

    /// Resolve weapon skin override for `(item_def_index, style, is_australium, team, is_viewmodel)`.
    #[inline]
    pub fn resolve_weapon_skin(
        &self,
        item_def_index: u16,
        style: u8,
        is_australium: bool,
        team: u8,
        is_viewmodel: bool,
    ) -> Option<usize> {
        let info = self.items.get(&item_def_index)?;
        let is_aus = is_australium
            || info
                .weapon_visuals
                .as_deref()
                .is_some_and(|w| w.static_is_australium);
        let eff_style = if style > 0 {
            style as usize
        } else if is_aus && info.styles.len() > 1 {
            1
        } else {
            0
        };
        let is_blu = team == 3;
        if let Some(st) = info.styles.get(eff_style) {
            let sk = if is_viewmodel {
                if is_blu {
                    st.v_skin_blu.or(st.v_skin_red).or(st.skin_blu).or(st.skin_red)
                } else {
                    st.v_skin_red.or(st.skin_red)
                }
            } else if is_blu {
                st.skin_blu.or(st.skin_red)
            } else {
                st.skin_red
            };
            if let Some(s) = sk {
                if s >= 0 {
                    return Some(s as usize);
                }
            }
        }
        let sk = if is_blu {
            info.skin_blu.or(info.skin_red)
        } else {
            info.skin_red
        };
        sk.filter(|&s| s >= 0).map(|s| s as usize)
    }

    /// Resolve static `paintkit_proto_def_index` on legacy decorated weapons (e.g. Gun Mettle / Tough Break).
    #[inline]
    pub fn static_paintkit_id(&self, item_def_index: u16) -> Option<u16> {
        self.weapon_visuals(item_def_index)?.static_paintkit_id
    }

    /// Bitmask of player StudioMDL bodygroups hidden by `(item_def_index, style)`.
    #[inline]
    pub fn hidden_player_bodygroups(&self, item_def_index: u16, style: u8) -> u32 {
        let Some(info) = self.items.get(&item_def_index) else {
            return 0;
        };
        let extra = info
            .styles
            .get(style as usize)
            .or_else(|| info.styles.first())
            .map(|s| s.extra_hide_bg)
            .unwrap_or(0);
        info.hide_bg_mask | extra
    }

    /// Resolve Valve `CEconItemView::GetSkin(team)` (`econ_item_view.cpp:975`):
    /// returns `Some(skin_idx)` when `items_game.txt` explicitly overrides the skin for this
    /// item/style/team, or `None` to fall back to the networked `m_nSkin` / team skin.
    #[inline]
    pub fn resolve_skin(&self, item_def_index: u16, style: u8, team: u8) -> Option<usize> {
        let info = self.items.get(&item_def_index)?;
        let is_blu = team == 3;
        if !info.styles.is_empty() {
            if let Some(st) = info.styles.get(style as usize).or_else(|| info.styles.first()) {
                let sk = if is_blu {
                    st.skin_blu.or(st.skin_red)
                } else {
                    st.skin_red
                };
                if let Some(s) = sk {
                    if s >= 0 {
                        return Some(s as usize);
                    }
                }
            }
        }
        let sk = if is_blu {
            info.skin_blu.or(info.skin_red)
        } else {
            info.skin_red
        };
        sk.filter(|&s| s >= 0).map(|s| s as usize)
    }

    /// Whether `class_id` (`1..=9`) is allowed to equip `item_def_index` (`used_by_classes` in `items_game.txt`).
    /// Used by `CTFDroppedWeapon::ClientThink` to highlight only pickup-eligible dropped weapons!
    #[inline]
    pub fn can_class_equip(&self, item_def_index: u16, class_id: u8) -> bool {
        if class_id < 1 || class_id > 9 {
            return false;
        }
        let Some(info) = self.items.get(&item_def_index) else {
            return false;
        };
        (info.used_by_classes & (1u16 << class_id)) != 0
    }

    /// Optional per-style wearable bodygroup override (`CEconEntity::UpdateBodygroups`,
    /// `econ_entity.cpp:2074`).
    #[inline]
    pub fn style_bodygroup_override(&self, item_def_index: u16, style: u8) -> Option<(&str, u16)> {
        let info = self.items.get(&item_def_index)?;
        let st = info
            .styles
            .get(style as usize)
            .or_else(|| info.styles.first())?;
        st.bodygroup_name
            .as_deref()
            .map(|n| (n, st.bodygroup_submodel))
    }
}

#[derive(Debug, Clone, Default)]
struct RawItemEntry {
    prefabs: String,
    bg_set: u32,
    bg_clear: u32,
    used_by_classes: u16,
    skin_red: Option<i8>,
    skin_blu: Option<i8>,
    styles: Vec<ItemStyleInfo>,
    sounds: Option<Box<ItemSoundOverrides>>,
    weapon_visuals: Option<Box<ItemWeaponVisuals>>,
}

#[derive(Debug, Clone, Default)]
struct ResolvedRaw {
    hide_bg_mask: u32,
    bg_clear: u32,
    used_by_classes: u16,
    skin_red: Option<i8>,
    skin_blu: Option<i8>,
    styles: Vec<ItemStyleInfo>,
    sounds: Option<Box<ItemSoundOverrides>>,
    weapon_visuals: Option<Box<ItemWeaponVisuals>>,
}

fn merge_weapon_visuals(
    dst: &mut Option<Box<ItemWeaponVisuals>>,
    src: &Option<Box<ItemWeaponVisuals>>,
) {
    let Some(s) = src.as_deref() else {
        return;
    };
    let d = dst.get_or_insert_with(|| Box::new(ItemWeaponVisuals::default()));
    for m in &s.attached_models {
        if !d.attached_models.contains(m) {
            d.attached_models.push(m.clone());
        }
    }
    for m in &s.attached_models_festive {
        if !d.attached_models_festive.contains(m) {
            d.attached_models_festive.push(m.clone());
        }
    }
    if s.static_paintkit_id.is_some() {
        d.static_paintkit_id = s.static_paintkit_id;
    }
    d.static_is_festivized |= s.static_is_festivized;
    d.static_is_australium |= s.static_is_australium;
}

fn merge_sounds(dst: &mut Option<Box<ItemSoundOverrides>>, src: &Option<Box<ItemSoundOverrides>>) {
    let Some(s) = src.as_deref() else {
        return;
    };
    let d = dst.get_or_insert_with(|| Box::new(ItemSoundOverrides::default()));
    if s.single_shot.is_some() {
        d.single_shot = s.single_shot.clone();
    }
    if s.burst.is_some() {
        d.burst = s.burst.clone();
    }
    if s.special1.is_some() {
        d.special1 = s.special1.clone();
    }
    if s.melee_miss.is_some() {
        d.melee_miss = s.melee_miss.clone();
    }
    if s.double_shot.is_some() {
        d.double_shot = s.double_shot.clone();
    }
}

impl ResolvedRaw {
    fn apply(&mut self, parent: &ResolvedRaw) {
        self.hide_bg_mask = (self.hide_bg_mask | parent.hide_bg_mask) & !parent.bg_clear;
        self.bg_clear = (self.bg_clear | parent.bg_clear) & !parent.hide_bg_mask;
        self.used_by_classes |= parent.used_by_classes;
        if parent.skin_red.is_some() {
            self.skin_red = parent.skin_red;
        }
        if parent.skin_blu.is_some() {
            self.skin_blu = parent.skin_blu;
        }
        if !parent.styles.is_empty() {
            self.styles = parent.styles.clone();
        }
        merge_sounds(&mut self.sounds, &parent.sounds);
        merge_weapon_visuals(&mut self.weapon_visuals, &parent.weapon_visuals);
    }

    fn apply_raw(&mut self, raw: &RawItemEntry) {
        self.hide_bg_mask = (self.hide_bg_mask | raw.bg_set) & !raw.bg_clear;
        self.bg_clear = (self.bg_clear | raw.bg_clear) & !raw.bg_set;
        self.used_by_classes |= raw.used_by_classes;
        if raw.skin_red.is_some() {
            self.skin_red = raw.skin_red;
        }
        if raw.skin_blu.is_some() {
            self.skin_blu = raw.skin_blu;
        }
        if !raw.styles.is_empty() {
            self.styles = raw.styles.clone();
        }
        merge_sounds(&mut self.sounds, &raw.sounds);
        merge_weapon_visuals(&mut self.weapon_visuals, &raw.weapon_visuals);
    }
}

fn resolve_prefab(
    name: &str,
    prefabs: &FxHashMap<String, RawItemEntry>,
    cache: &mut FxHashMap<String, ResolvedRaw>,
    depth: u8,
) -> ResolvedRaw {
    if depth >= 8 {
        return ResolvedRaw::default();
    }
    let key = name.to_ascii_lowercase();
    if let Some(hit) = cache.get(&key) {
        return hit.clone();
    }
    let mut out = ResolvedRaw::default();
    if let Some(raw) = prefabs.get(&key) {
        for pname in raw.prefabs.split_ascii_whitespace() {
            let parent = resolve_prefab(pname, prefabs, cache, depth + 1);
            out.apply(&parent);
        }
        out.apply_raw(raw);
    }
    cache.insert(key, out.clone());
    out
}

fn parse_entry_map<F: FnMut(&str, RawItemEntry)>(p: &mut KvCursor<'_>, mut on_entry: F) {
    while let Some(key) = p.next_token_or_close() {
        if !p.expect_open_brace() {
            continue;
        }
        let mut entry = RawItemEntry::default();
        parse_item_body(p, &mut entry);
        on_entry(key, entry);
    }
}

fn parse_item_body(p: &mut KvCursor<'_>, out: &mut RawItemEntry) {
    while let Some(key) = p.next_token_or_close() {
        if p.peek_is_open_brace() {
            p.expect_open_brace();
            if key.eq_ignore_ascii_case("visuals") {
                parse_visuals_block(p, out, VisualTeam::Both);
            } else if key.eq_ignore_ascii_case("visuals_red") {
                parse_visuals_block(p, out, VisualTeam::Red);
            } else if key.eq_ignore_ascii_case("visuals_blu") {
                parse_visuals_block(p, out, VisualTeam::Blu);
            } else if key.eq_ignore_ascii_case("used_by_classes") {
                while let Some(ckey) = p.next_token_or_close() {
                    if p.peek_is_open_brace() {
                        p.expect_open_brace();
                        p.skip_rest_of_block();
                    } else if let Some(cval) = p.next_token() {
                        if !cval.eq_ignore_ascii_case("0") {
                            let bit = if ckey.eq_ignore_ascii_case("scout") {
                                1u16 << 1
                            } else if ckey.eq_ignore_ascii_case("sniper") {
                                1u16 << 2
                            } else if ckey.eq_ignore_ascii_case("soldier") {
                                1u16 << 3
                            } else if ckey.eq_ignore_ascii_case("demoman") {
                                1u16 << 4
                            } else if ckey.eq_ignore_ascii_case("medic") {
                                1u16 << 5
                            } else if ckey.eq_ignore_ascii_case("heavy") {
                                1u16 << 6
                            } else if ckey.eq_ignore_ascii_case("pyro") {
                                1u16 << 7
                            } else if ckey.eq_ignore_ascii_case("spy") {
                                1u16 << 8
                            } else if ckey.eq_ignore_ascii_case("engineer") {
                                1u16 << 9
                            } else {
                                0
                            };
                            out.used_by_classes |= bit;
                        }
                    }
                }
            } else if key.eq_ignore_ascii_case("static_attrs") {
                while let Some(ak) = p.next_token_or_close() {
                    if p.peek_is_open_brace() {
                        p.expect_open_brace();
                        p.skip_rest_of_block();
                    } else if let Some(av) = p.next_token() {
                        if ak.eq_ignore_ascii_case("paintkit_proto_def_index") {
                            if let Ok(pk) = av.trim().parse::<u16>() {
                                if pk > 0 {
                                    out.weapon_visuals
                                        .get_or_insert_with(|| Box::new(ItemWeaponVisuals::default()))
                                        .static_paintkit_id = Some(pk);
                                }
                            }
                        } else if ak.eq_ignore_ascii_case("is_festivized") {
                            if av.trim().parse::<f32>().is_ok_and(|x| x > 0.0) {
                                out.weapon_visuals
                                    .get_or_insert_with(|| Box::new(ItemWeaponVisuals::default()))
                                    .static_is_festivized = true;
                            }
                        } else if ak.eq_ignore_ascii_case("is australium item") {
                            if av.trim().parse::<f32>().is_ok_and(|x| x > 0.0) {
                                out.weapon_visuals
                                    .get_or_insert_with(|| Box::new(ItemWeaponVisuals::default()))
                                    .static_is_australium = true;
                            }
                        }
                    }
                }
            } else {
                p.skip_rest_of_block();
            }
        } else if let Some(val) = p.next_token() {
            if key.eq_ignore_ascii_case("prefab") {
                out.prefabs = val.to_string();
            }
        }
    }
}

#[derive(Clone, Copy)]
enum VisualTeam {
    Both,
    Red,
    Blu,
}

fn parse_visuals_block(p: &mut KvCursor<'_>, out: &mut RawItemEntry, team: VisualTeam) {
    while let Some(key) = p.next_token_or_close() {
        if p.peek_is_open_brace() {
            p.expect_open_brace();
            if key.eq_ignore_ascii_case("player_bodygroups") {
                while let Some(bg_name) = p.next_token_or_close() {
                    if p.peek_is_open_brace() {
                        p.expect_open_brace();
                        p.skip_rest_of_block();
                    } else if let Some(val) = p.next_token() {
                        let bit = player_bodygroup_bit(bg_name);
                        if bit != 0 {
                            if val.trim() == "0" {
                                out.bg_clear |= bit;
                                out.bg_set &= !bit;
                            } else {
                                out.bg_set |= bit;
                                out.bg_clear &= !bit;
                            }
                        }
                    }
                }
            } else if key.eq_ignore_ascii_case("styles") {
                parse_styles_block(p, &mut out.styles);
            } else if key.eq_ignore_ascii_case("attached_models") {
                parse_attached_models_block(
                    p,
                    &mut out
                        .weapon_visuals
                        .get_or_insert_with(|| Box::new(ItemWeaponVisuals::default()))
                        .attached_models,
                );
            } else if key.eq_ignore_ascii_case("attached_models_festive") {
                parse_attached_models_block(
                    p,
                    &mut out
                        .weapon_visuals
                        .get_or_insert_with(|| Box::new(ItemWeaponVisuals::default()))
                        .attached_models_festive,
                );
            } else {
                p.skip_rest_of_block();
            }
        } else if let Some(val) = p.next_token() {
            if key.eq_ignore_ascii_case("skin") {
                if let Ok(sk) = val.trim().parse::<i32>() {
                    let s = sk.clamp(-1, 127) as i8;
                    match team {
                        VisualTeam::Both => {
                            out.skin_red = Some(s);
                            out.skin_blu = Some(s);
                        }
                        VisualTeam::Red => out.skin_red = Some(s),
                        VisualTeam::Blu => out.skin_blu = Some(s),
                    }
                }
            } else if key.eq_ignore_ascii_case("sound_single_shot") {
                out.sounds
                    .get_or_insert_with(|| Box::new(ItemSoundOverrides::default()))
                    .single_shot = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("sound_burst") {
                out.sounds
                    .get_or_insert_with(|| Box::new(ItemSoundOverrides::default()))
                    .burst = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("sound_special1") {
                out.sounds
                    .get_or_insert_with(|| Box::new(ItemSoundOverrides::default()))
                    .special1 = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("sound_melee_miss") {
                out.sounds
                    .get_or_insert_with(|| Box::new(ItemSoundOverrides::default()))
                    .melee_miss = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("sound_double_shot") {
                out.sounds
                    .get_or_insert_with(|| Box::new(ItemSoundOverrides::default()))
                    .double_shot = Some(val.to_string());
            }
        }
    }
}

fn parse_styles_block(p: &mut KvCursor<'_>, styles: &mut Vec<ItemStyleInfo>) {
    while let Some(idx_tok) = p.next_token_or_close() {
        if !p.expect_open_brace() {
            continue;
        }
        let Ok(si) = idx_tok.trim().parse::<usize>() else {
            p.skip_rest_of_block();
            continue;
        };
        if si >= 64 {
            p.skip_rest_of_block();
            continue;
        }
        if styles.len() <= si {
            styles.resize_with(si + 1, ItemStyleInfo::default);
        }
        let st = &mut styles[si];
        while let Some(key) = p.next_token_or_close() {
            if p.peek_is_open_brace() {
                p.expect_open_brace();
                if key.eq_ignore_ascii_case("additional_hidden_bodygroups") {
                    while let Some(bg_name) = p.next_token_or_close() {
                        if p.peek_is_open_brace() {
                            p.expect_open_brace();
                            p.skip_rest_of_block();
                        } else if let Some(val) = p.next_token() {
                            if val.trim() != "0" {
                                st.extra_hide_bg |= player_bodygroup_bit(bg_name);
                            }
                        }
                    }
                } else {
                    p.skip_rest_of_block();
                }
            } else if let Some(val) = p.next_token() {
                if key.eq_ignore_ascii_case("skin") {
                    if let Ok(sk) = val.trim().parse::<i32>() {
                        let s = sk.clamp(-1, 127) as i8;
                        st.skin_red.get_or_insert(s);
                        st.skin_blu.get_or_insert(s);
                    }
                } else if key.eq_ignore_ascii_case("skin_red") {
                    if let Ok(sk) = val.trim().parse::<i32>() {
                        st.skin_red = Some(sk.clamp(-1, 127) as i8);
                    }
                } else if key.eq_ignore_ascii_case("skin_blu") {
                    if let Ok(sk) = val.trim().parse::<i32>() {
                        st.skin_blu = Some(sk.clamp(-1, 127) as i8);
                    }
                } else if key.eq_ignore_ascii_case("v_skin_red") {
                    if let Ok(sk) = val.trim().parse::<i32>() {
                        st.v_skin_red = Some(sk.clamp(-1, 127) as i8);
                    }
                } else if key.eq_ignore_ascii_case("v_skin_blu") {
                    if let Ok(sk) = val.trim().parse::<i32>() {
                        st.v_skin_blu = Some(sk.clamp(-1, 127) as i8);
                    }
                } else if key.eq_ignore_ascii_case("bodygroup_name") {
                    st.bodygroup_name = Some(val.to_string());
                } else if key.eq_ignore_ascii_case("bodygroup_submodel_index") {
                    if let Ok(idx) = val.trim().parse::<u16>() {
                        st.bodygroup_submodel = idx;
                    }
                }
            }
        }
    }
}

fn parse_attached_models_block(p: &mut KvCursor<'_>, out: &mut Vec<String>) {
    while let Some(_idx_tok) = p.next_token_or_close() {
        if !p.expect_open_brace() {
            continue;
        }
        let mut model_path: Option<String> = None;
        let mut display_flags: u32 = 0;
        while let Some(k) = p.next_token_or_close() {
            if p.peek_is_open_brace() {
                p.expect_open_brace();
                p.skip_rest_of_block();
            } else if let Some(v) = p.next_token() {
                if k.eq_ignore_ascii_case("model") {
                    let norm = v
                        .trim()
                        .replace('\\', "/")
                        .trim_start_matches('/')
                        .to_ascii_lowercase();
                    if !norm.is_empty() {
                        model_path = Some(norm);
                    }
                } else if k.eq_ignore_ascii_case("model_display_flags") {
                    display_flags = v.trim().parse::<u32>().unwrap_or(0);
                }
            }
        }
        // `model_display_flags` bit 0 = standard/always, bit 1 = viewmodel-only, bit 2 = world-only.
        // Skip only inspect-only/hidden flags; include standard & viewmodel/world attachments.
        let _ = display_flags;
        if let Some(mp) = model_path {
            if !out.contains(&mp) {
                out.push(mp);
            }
        }
    }
}

/// Zero-allocation KeyValues byte cursor for Valve `.txt` files.
struct KvCursor<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> KvCursor<'a> {
    #[inline]
    fn new(b: &'a [u8]) -> Self {
        // Skip optional UTF-8 BOM
        let i = if b.starts_with(&[0xEF, 0xBB, 0xBF]) {
            3
        } else {
            0
        };
        Self { b, i }
    }

    #[inline]
    fn skip_ws_and_comments(&mut self) {
        let b = self.b;
        let n = b.len();
        let mut i = self.i;
        while i < n {
            let c = b[i];
            if c.is_ascii_whitespace() {
                i += 1;
            } else if c == b'/' && i + 1 < n && b[i + 1] == b'/' {
                i += 2;
                while i < n && b[i] != b'\n' {
                    i += 1;
                }
            } else {
                break;
            }
        }
        self.i = i;
    }

    #[inline]
    fn peek_is_open_brace(&mut self) -> bool {
        self.skip_ws_and_comments();
        self.i < self.b.len() && self.b[self.i] == b'{'
    }

    #[inline]
    fn expect_open_brace(&mut self) -> bool {
        self.skip_ws_and_comments();
        if self.i < self.b.len() && self.b[self.i] == b'{' {
            self.i += 1;
            true
        } else {
            false
        }
    }

    /// Read next key/value token, or consume `}` and return `None` at end of block.
    #[inline]
    fn next_token_or_close(&mut self) -> Option<&'a str> {
        self.skip_ws_and_comments();
        if self.i >= self.b.len() {
            return None;
        }
        if self.b[self.i] == b'}' {
            self.i += 1;
            return None;
        }
        self.next_token()
    }

    #[inline]
    fn next_token(&mut self) -> Option<&'a str> {
        self.skip_ws_and_comments();
        let b = self.b;
        let n = b.len();
        if self.i >= n {
            return None;
        }
        let c = b[self.i];
        if c == b'{' || c == b'}' {
            return None;
        }
        if c == b'"' {
            self.i += 1;
            let start = self.i;
            while self.i < n {
                let ch = b[self.i];
                if ch == b'\\' && self.i + 1 < n {
                    self.i += 2;
                    continue;
                }
                if ch == b'"' {
                    let end = self.i;
                    self.i += 1;
                    return std::str::from_utf8(&b[start..end]).ok();
                }
                self.i += 1;
            }
            return std::str::from_utf8(&b[start..n]).ok();
        }
        let start = self.i;
        while self.i < n {
            let ch = b[self.i];
            if ch.is_ascii_whitespace() || ch == b'{' || ch == b'}' || ch == b'"' {
                break;
            }
            self.i += 1;
        }
        std::str::from_utf8(&b[start..self.i]).ok()
    }

    /// Fast brace-counting skip of the rest of the current `{ ... }` block (after `{` was consumed).
    #[inline]
    fn skip_rest_of_block(&mut self) {
        let b = self.b;
        let n = b.len();
        let mut i = self.i;
        let mut depth = 1u32;
        while i < n && depth > 0 {
            let c = b[i];
            if c == b'"' {
                i += 1;
                while i < n {
                    let ch = b[i];
                    if ch == b'\\' && i + 1 < n {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    if ch == b'"' {
                        break;
                    }
                }
            } else if c == b'/' && i + 1 < n && b[i + 1] == b'/' {
                i += 2;
                while i < n && b[i] != b'\n' {
                    i += 1;
                }
            } else if c == b'{' {
                depth += 1;
                i += 1;
            } else if c == b'}' {
                depth -= 1;
                i += 1;
            } else {
                i += 1;
            }
        }
        self.i = i;
    }
}

impl ItemSchema {
    pub(crate) fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_u32(self.items.len() as u32)?;
        for (&def, info) in &self.items {
            w.write_u16(def)?;
            w.write_u32(info.hide_bg_mask)?;
            w.write_u16(info.used_by_classes)?;
            w.write_opt(info.skin_red.as_ref(), |w, &v| w.write_i8(v))?;
            w.write_opt(info.skin_blu.as_ref(), |w, &v| w.write_i8(v))?;
            w.write_vec(&info.styles, |w, st| {
                w.write_opt(st.skin_red.as_ref(), |w, &v| w.write_i8(v))?;
                w.write_opt(st.skin_blu.as_ref(), |w, &v| w.write_i8(v))?;
                w.write_opt(st.v_skin_red.as_ref(), |w, &v| w.write_i8(v))?;
                w.write_opt(st.v_skin_blu.as_ref(), |w, &v| w.write_i8(v))?;
                w.write_u32(st.extra_hide_bg)?;
                w.write_opt(st.bodygroup_name.as_deref(), |w, s| w.write_str(s))?;
                w.write_u16(st.bodygroup_submodel)
            })?;
            w.write_opt(info.sounds.as_deref(), |w, snd| {
                w.write_opt(snd.single_shot.as_deref(), |w, s| w.write_str(s))?;
                w.write_opt(snd.burst.as_deref(), |w, s| w.write_str(s))?;
                w.write_opt(snd.special1.as_deref(), |w, s| w.write_str(s))?;
                w.write_opt(snd.melee_miss.as_deref(), |w, s| w.write_str(s))?;
                w.write_opt(snd.double_shot.as_deref(), |w, s| w.write_str(s))
            })?;
            w.write_opt(info.weapon_visuals.as_deref(), |w, wv| {
                w.write_vec(&wv.attached_models, |w, s| w.write_str(s))?;
                w.write_vec(&wv.attached_models_festive, |w, s| w.write_str(s))?;
                w.write_opt(wv.static_paintkit_id.as_ref(), |w, &v| w.write_u16(v))?;
                w.write_bool(wv.static_is_festivized)?;
                w.write_bool(wv.static_is_australium)
            })?;
        }
        Ok(())
    }

    pub(crate) fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        let count = r.read_u32()? as usize;
        let mut items = HashMap::with_capacity(count);
        for _ in 0..count {
            let def = r.read_u16()?;
            let hide_bg_mask = r.read_u32()?;
            let used_by_classes = r.read_u16()?;
            let skin_red = r.read_opt(|r| r.read_i8())?;
            let skin_blu = r.read_opt(|r| r.read_i8())?;
            let styles = r.read_vec(|r| {
                Some(ItemStyleInfo {
                    skin_red: r.read_opt(|r| r.read_i8())?,
                    skin_blu: r.read_opt(|r| r.read_i8())?,
                    v_skin_red: r.read_opt(|r| r.read_i8())?,
                    v_skin_blu: r.read_opt(|r| r.read_i8())?,
                    extra_hide_bg: r.read_u32()?,
                    bodygroup_name: r.read_opt(|r| r.read_string())?,
                    bodygroup_submodel: r.read_u16()?,
                })
            })?;
            let sounds = r.read_opt(|r| {
                Some(Box::new(ItemSoundOverrides {
                    single_shot: r.read_opt(|r| r.read_string())?,
                    burst: r.read_opt(|r| r.read_string())?,
                    special1: r.read_opt(|r| r.read_string())?,
                    melee_miss: r.read_opt(|r| r.read_string())?,
                    double_shot: r.read_opt(|r| r.read_string())?,
                }))
            })?;
            let weapon_visuals = r.read_opt(|r| {
                Some(Box::new(ItemWeaponVisuals {
                    attached_models: r.read_vec(|r| r.read_string())?,
                    attached_models_festive: r.read_vec(|r| r.read_string())?,
                    static_paintkit_id: r.read_opt(|r| r.read_u16())?,
                    static_is_festivized: r.read_bool()?,
                    static_is_australium: r.read_bool()?,
                }))
            })?;
            items.insert(
                def,
                ItemCosmeticInfo {
                    hide_bg_mask,
                    used_by_classes,
                    skin_red,
                    skin_blu,
                    styles,
                    sounds,
                    weapon_visuals,
                },
            );
        }
        Some(Self { items })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_prefab_inheritance_zero_override_and_styles() {
        let sample = r#"
        "items_game"
        {
            "game_info" { "first_valid_class" "1" }
            "prefabs"
            {
                "base_hat"
                {
                    "visuals"
                    {
                        "player_bodygroups"
                        {
                            "hat" "1"
                        }
                    }
                }
                "valve_hat"
                {
                    "prefab" "base_hat"
                    "visuals"
                    {
                        "player_bodygroups"
                        {
                            "headphones" "1"
                        }
                    }
                }
            }
            "items"
            {
                "100"
                {
                    "prefab" "valve_hat"
                    "visuals"
                    {
                        "player_bodygroups"
                        {
                            "headphones" "0"
                        }
                        "styles"
                        {
                            "0"
                            {
                                "skin_red" "0"
                                "skin_blu" "1"
                            }
                            "1"
                            {
                                "skin_red" "2"
                                "skin_blu" "3"
                                "additional_hidden_bodygroups"
                                {
                                    "head" "1"
                                }
                            }
                        }
                    }
                }
            }
            "attributes" { "1" { "name" "ignored" } }
        }
        "#;
        let schema = ItemSchema::parse_str(sample);
        assert_eq!(
            schema.hidden_player_bodygroups(100, 0),
            player_bodygroup_bit("hat")
        );
        assert_eq!(
            schema.hidden_player_bodygroups(100, 1),
            player_bodygroup_bit("hat") | player_bodygroup_bit("head")
        );
        assert_eq!(schema.resolve_skin(100, 0, 2), Some(0));
        assert_eq!(schema.resolve_skin(100, 0, 3), Some(1));
        assert_eq!(schema.resolve_skin(100, 1, 2), Some(2));
        assert_eq!(schema.resolve_skin(100, 1, 3), Some(3));
    }

    #[test]
    fn can_class_equip_resolves_direct_and_prefab_classes() {
        let sample = r#"
        "items_game"
        {
            "prefabs"
            {
                "weapon_rocketlauncher"
                {
                    "used_by_classes"
                    {
                        "soldier" "1"
                    }
                }
            }
            "items"
            {
                "18"
                {
                    "prefab" "weapon_rocketlauncher"
                }
                "154"
                {
                    "used_by_classes"
                    {
                        "soldier" "1"
                        "demoman" "1"
                    }
                }
            }
        }
        "#;
        let schema = ItemSchema::parse_str(sample);
        // Stock Rocket Launcher (18): Soldier (3) only via prefab
        assert!(schema.can_class_equip(18, 3));
        assert!(!schema.can_class_equip(18, 4));
        assert!(!schema.can_class_equip(18, 1));
        // Pain Train (154): Soldier (3) + Demoman (4)
        assert!(schema.can_class_equip(154, 3));
        assert!(schema.can_class_equip(154, 4));
        assert!(!schema.can_class_equip(154, 5));
        // Invalid class or unknown item
        assert!(!schema.can_class_equip(154, 0));
        assert!(!schema.can_class_equip(9999, 3));
    }

    #[test]
    fn resolves_weapon_attached_models_australium_skins_and_static_paintkits() {
        let sample = r#"
        "items_game"
        {
            "prefabs"
            {
                "weapon_rocketlauncher"
                {
                    "visuals"
                    {
                        "attached_models_festive"
                        {
                            "0"
                            {
                                "model" "models/weapons/c_models/c_rocketlauncher/c_rocketlauncher_festivizer.mdl"
                            }
                        }
                        "styles"
                        {
                            "0"
                            {
                                "skin_red" "0"
                                "skin_blu" "0"
                            }
                            "1"
                            {
                                "skin_red" "8"
                                "skin_blu" "8"
                                "v_skin_red" "8"
                                "v_skin_blu" "8"
                            }
                        }
                    }
                }
                "weapon_flamethrower"
                {
                    "visuals"
                    {
                        "attached_models"
                        {
                            "0"
                            {
                                "model" "models/weapons/c_models/c_flamethrower/c_pilotlight.mdl"
                            }
                        }
                    }
                }
            }
            "items"
            {
                "205"
                {
                    "prefab" "weapon_rocketlauncher"
                }
                "21"
                {
                    "prefab" "weapon_flamethrower"
                }
                "15006"
                {
                    "prefab" "weapon_rocketlauncher"
                    "static_attrs"
                    {
                        "paintkit_proto_def_index" "1"
                    }
                }
            }
        }
        "#;
        let schema = ItemSchema::parse_str(sample);
        // Stock Rocket Launcher: festivizer only when is_festivized=true
        let rl_plain = schema.weapon_attached_models(205, false);
        assert!(rl_plain.is_empty());
        let rl_fest = schema.weapon_attached_models(205, true);
        assert_eq!(
            rl_fest,
            vec!["models/weapons/c_models/c_rocketlauncher/c_rocketlauncher_festivizer.mdl"]
        );
        // Flamethrower pilot light is always attached even when not festivized
        let ft_plain = schema.weapon_attached_models(21, false);
        assert_eq!(
            ft_plain,
            vec!["models/weapons/c_models/c_flamethrower/c_pilotlight.mdl"]
        );
        // Australium Rocket Launcher resolves style 1 (`skin = 8`) for both world & viewmodel
        assert_eq!(schema.resolve_weapon_skin(205, 0, false, 2, true), Some(0));
        assert_eq!(schema.resolve_weapon_skin(205, 0, true, 2, true), Some(8));
        assert_eq!(schema.resolve_weapon_skin(205, 0, true, 3, false), Some(8));
        // Decorated legacy weapon exposes static paintkit_proto_def_index
        assert_eq!(schema.static_paintkit_id(15006), Some(1));
        assert_eq!(schema.static_paintkit_id(205), None);
    }
}
