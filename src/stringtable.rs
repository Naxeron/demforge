//! Source Engine string tables (`dem_stringtables`, `svc_CreateStringTable`,
//! `svc_UpdateStringTable`), Source LZSS decompression, `userinfo` (`player_info_t`),
//! and `instancebaseline` storage for entity delta decoding.

use crate::bitreader::{BitReader, PaddedBuf};
use crate::demo::DemoError;
use std::collections::HashMap;

/// Base offset inside unified `u16` model indices for Valve's networked `DynamicModels`
/// string table (`m_nModelIndex <= -2` and even: `netidx = (-2 - raw) >> 1`).
/// - `0` => invalid / no model
/// - `1..4096` => `modelprecache[mi]`
/// - `4096..8192` => `dynamic_models[mi - 4096]`
pub const DYNAMIC_MODEL_INDEX_BASE: u16 = 4096;

/// Encode a signed Source Engine `m_nModelIndex` / `m_iWorldModelIndex` into our
/// unified `u16` index space (`1..4096` precached, `4096..8192` networked dynamic).
/// Mirrors Valve `IVModelInfo` `MODEL_TO_NETDYNAMIC` (`ivmodelinfo.h:98`, `ModelInfo.cpp:181`).
#[inline(always)]
pub fn encode_model_index(raw: i32) -> u16 {
    if raw > 0 && raw < DYNAMIC_MODEL_INDEX_BASE as i32 {
        raw as u16
    } else if raw <= -2 && (raw & 1) == 0 {
        let netidx = (-2 - raw) >> 1;
        if netidx >= 0 && netidx < 4096 {
            DYNAMIC_MODEL_INDEX_BASE + netidx as u16
        } else {
            0
        }
    } else {
        0
    }
}

/// Resolve a unified `u16` model index against `model_precache` (`1..4096`)
/// and `dynamic_models` (`4096..8192`).
#[inline]
pub fn resolve_model_path<'a>(
    model_precache: &'a [String],
    dynamic_models: &'a [String],
    mi: u16,
) -> Option<&'a str> {
    if mi == 0 {
        return None;
    }
    let s = if mi >= DYNAMIC_MODEL_INDEX_BASE {
        dynamic_models.get((mi - DYNAMIC_MODEL_INDEX_BASE) as usize)?
    } else {
        model_precache.get(mi as usize)?
    };
    if s.is_empty() {
        None
    } else {
        Some(s.as_str())
    }
}

#[inline]
fn normalize_dynamic_model_path(raw: &str) -> String {
    if raw.len() >= 7 && raw[..7].eq_ignore_ascii_case("models/") {
        raw.to_string()
    } else if raw.len() >= 4 && raw[raw.len() - 4..].eq_ignore_ascii_case(".mdl") {
        format!("models/{raw}")
    } else {
        raw.to_string()
    }
}

/// Decoded TF2 `player_info_t` from the `userinfo` stringtable.
/// Matches `src/public/cdll_int.h` (`MAX_PLAYER_NAME_LENGTH = 32`, `SIGNED_GUID_LEN = 32`).
#[derive(Debug, Clone)]
pub struct PlayerInfo {
    /// 1-based entity index (`slot + 1`).
    pub entity_id: u16,
    pub name: String,
    pub user_id: u16,
    pub steam_id: String,
    pub friends_id: u32,
    pub is_bot: bool,
    pub is_hltv: bool,
}

#[derive(Debug, Clone)]
pub struct StringTable {
    pub name: String,
    pub max_entries: u16,
    pub user_data_fixed_size: bool,
    pub user_data_size: u16,
    pub user_data_size_bits: u8,
    pub entries: Vec<(String, Vec<u8>)>,
}

#[derive(Debug, Default)]
pub struct StringTableStore {
    pub tables: Vec<StringTable>,
    /// `userinfo` indexed by server `user_id` -> `PlayerInfo`.
    pub players_by_userid: HashMap<u16, PlayerInfo>,
    /// `userinfo` indexed by 1-based entity index (`1..=101`) -> `PlayerInfo`.
    pub players_by_entity: HashMap<u16, PlayerInfo>,
    /// `instancebaseline` raw packed entity bitstreams indexed directly by `class_id`.
    pub instance_baselines: Vec<Option<PaddedBuf>>,
    /// `modelprecache` model paths indexed by `m_nModelIndex` (`.mdl` or `*N` BSP submodels).
    pub model_precache: Vec<String>,
    /// Precomputed flag per `model_precache` index indicating a Pyro flamethrower weapon model
    /// (eliminates millions of per-player per-tick `to_ascii_lowercase()` allocations in `timeline.rs`).
    pub model_is_flamethrower: Vec<bool>,
    /// Precomputed flag per `model_precache` index indicating The Phlogistinator (`c_drg_phlogistinator`).
    pub model_is_phlogistinator: Vec<bool>,
    /// `DynamicModels` streamed cosmetic/item model paths indexed by `(-2 - m_nModelIndex) >> 1`
    /// (stored at unified index `DYNAMIC_MODEL_INDEX_BASE + slot`).
    pub dynamic_models: Vec<String>,
    /// Precomputed flamethrower/Phlogistinator flags parallel to `dynamic_models`.
    pub dynamic_model_is_flamethrower: Vec<bool>,
    pub dynamic_model_is_phlogistinator: Vec<bool>,
    /// Monotonic revision bumped whenever any `dynamic_models` string entry is inserted or updated.
    pub dynamic_models_rev: u32,
    /// `ParticleEffectNames` particle system names indexed by `m_iParticleSystemIndex`.
    pub particle_effect_names: Vec<String>,
    /// `Materials` precached material paths indexed by `GetMaterialNameFromIndex(nIndex)`
    /// (used by `CTFObjectiveResource::m_iTeamIcons` / `m_iTeamOverlays` for map-specific CP icons!).
    pub materials: Vec<String>,
}

impl StringTableStore {
    #[inline]
    pub fn set_instance_baseline(&mut self, class_id: u16, buf: PaddedBuf) {
        let idx = class_id as usize;
        if idx >= self.instance_baselines.len() {
            self.instance_baselines.resize_with(idx + 1, || None);
        }
        self.instance_baselines[idx] = Some(buf);
    }

    #[inline]
    pub fn get_instance_baseline(&self, class_id: u16) -> Option<&PaddedBuf> {
        self.instance_baselines
            .get(class_id as usize)
            .and_then(|o| o.as_ref())
    }

    /// O(1) check whether `model_index` (either `modelprecache` or `DynamicModels`) is a Pyro flamethrower.
    #[inline]
    pub fn is_flamethrower_model(&self, model_index: u16) -> bool {
        if model_index >= DYNAMIC_MODEL_INDEX_BASE {
            self.dynamic_model_is_flamethrower
                .get((model_index - DYNAMIC_MODEL_INDEX_BASE) as usize)
                .copied()
                .unwrap_or(false)
        } else {
            self.model_is_flamethrower
                .get(model_index as usize)
                .copied()
                .unwrap_or(false)
        }
    }

    /// O(1) check whether `model_index` (either `modelprecache` or `DynamicModels`) is The Phlogistinator.
    #[inline]
    pub fn is_phlogistinator_model(&self, model_index: u16) -> bool {
        if model_index >= DYNAMIC_MODEL_INDEX_BASE {
            self.dynamic_model_is_phlogistinator
                .get((model_index - DYNAMIC_MODEL_INDEX_BASE) as usize)
                .copied()
                .unwrap_or(false)
        } else {
            self.model_is_phlogistinator
                .get(model_index as usize)
                .copied()
                .unwrap_or(false)
        }
    }

    /// Parse an outer `dem_stringtables` container frame (which stores a flat
    /// snapshot of all active string tables at demo start).
    pub fn parse_demo_stringtables(&mut self, r: &mut BitReader<'_>) -> Result<(), DemoError> {
        let num_tables = r.read_u8()? as usize;
        for _ in 0..num_tables {
            let name = r.read_cstring()?;
            let is_userinfo = name == "userinfo";
            let is_baseline = name == "instancebaseline";
            let is_models = name == "modelprecache";
            let is_dynamic_models = name.eq_ignore_ascii_case("DynamicModels");
            let is_particles = name == "ParticleEffectNames";
            let is_materials = name == "Materials";
            let keep = is_userinfo
                || is_baseline
                || is_models
                || is_dynamic_models
                || is_particles
                || is_materials;
            let existing_tid = if keep {
                self.tables
                    .iter()
                    .position(|t| t.name.eq_ignore_ascii_case(&name))
            } else {
                None
            };
            let num_entries = r.read_u16()? as usize;
            let mut entries = if keep {
                Vec::with_capacity(num_entries)
            } else {
                Vec::new()
            };
            for slot in 0..num_entries {
                let key = if keep {
                    r.read_cstring()?
                } else {
                    r.skip_cstring()?;
                    String::new()
                };
                let has_data = r.read_bit()?;
                let data = if has_data {
                    let len = r.read_u16()? as usize;
                    if is_userinfo || is_baseline {
                        let mut buf = vec![0u8; len];
                        r.read_bytes_into(&mut buf)?;
                        buf
                    } else {
                        r.skip_bits(len * 8)?;
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                if let Some(tid) = existing_tid {
                    if !key.is_empty() {
                        let tbl = &mut self.tables[tid];
                        if slot >= tbl.entries.len() {
                            tbl.entries.resize(slot + 1, (String::new(), Vec::new()));
                        }
                        tbl.entries[slot].0 = key.clone();
                        if !data.is_empty() {
                            tbl.entries[slot].1 = data.clone();
                        }
                    }
                }
                if is_userinfo && !data.is_empty() {
                    self.ingest_userinfo(slot, &data);
                } else if is_baseline && !data.is_empty() {
                    if let Ok(class_id) = key.parse::<u16>() {
                        self.set_instance_baseline(class_id, PaddedBuf::from_vec(data.clone()));
                    }
                } else if is_models {
                    if slot >= self.model_precache.len() {
                        self.model_precache.resize(slot + 1, String::new());
                        self.model_is_flamethrower.resize(slot + 1, false);
                        self.model_is_phlogistinator.resize(slot + 1, false);
                    }
                    self.model_is_flamethrower[slot] = is_flamethrower_model_path(&key);
                    self.model_is_phlogistinator[slot] = is_phlogistinator_model_path(&key);
                    self.model_precache[slot] = key.clone();
                } else if is_dynamic_models && !key.is_empty() {
                    let norm = normalize_dynamic_model_path(&key);
                    if slot >= self.dynamic_models.len() {
                        self.dynamic_models.resize(slot + 1, String::new());
                        self.dynamic_model_is_flamethrower.resize(slot + 1, false);
                        self.dynamic_model_is_phlogistinator.resize(slot + 1, false);
                    }
                    self.dynamic_model_is_flamethrower[slot] = is_flamethrower_model_path(&norm);
                    self.dynamic_model_is_phlogistinator[slot] =
                        is_phlogistinator_model_path(&norm);
                    if self.dynamic_models[slot] != norm {
                        self.dynamic_models[slot] = norm;
                        self.dynamic_models_rev = self.dynamic_models_rev.wrapping_add(1);
                    }
                } else if is_particles {
                    if slot >= self.particle_effect_names.len() {
                        self.particle_effect_names.resize(slot + 1, String::new());
                    }
                    self.particle_effect_names[slot] = key.clone();
                } else if is_materials {
                    if slot >= self.materials.len() {
                        self.materials.resize(slot + 1, String::new());
                    }
                    self.materials[slot] = key.clone();
                }
                if keep {
                    entries.push((key, data));
                }
            }
            // Optional client-side entries (rare in TF2 demos, still present in format)
            let has_client_entries = r.read_bit()?;
            if has_client_entries {
                let n = r.read_u16()? as usize;
                for _ in 0..n {
                    r.skip_cstring()?;
                    if r.read_bit()? {
                        let len = r.read_u16()? as usize;
                        r.skip_bits(len * 8)?;
                    }
                }
            }
            // Note: `dem_stringtables` does not assign `svc_CreateStringTable` IDs;
            // we only record metadata if not already created via `svc_CreateStringTable`.
            if !entries.is_empty() && !self.tables.iter().any(|t| t.name == name) {
                let _ = entries;
            }
        }
        Ok(())
    }

    /// Handle `svc_CreateStringTable`.
    #[allow(clippy::too_many_arguments)]
    pub fn handle_create(
        &mut self,
        name: String,
        max_entries: u16,
        num_entries: u32,
        user_data_fixed_size: bool,
        user_data_size: u16,
        user_data_size_bits: u8,
        is_compressed: bool,
        mut data: BitReader<'_>,
    ) -> Result<(), DemoError> {
        let track = name == "userinfo"
            || name == "instancebaseline"
            || name == "modelprecache"
            || name.eq_ignore_ascii_case("DynamicModels")
            || name == "ParticleEffectNames"
            || name == "Materials";
        let table_id = self.tables.len();
        self.tables.push(StringTable {
            name,
            max_entries,
            user_data_fixed_size,
            user_data_size,
            user_data_size_bits,
            entries: Vec::new(),
        });

        if !track || num_entries == 0 || data.bits_left() == 0 {
            return Ok(());
        }

        if is_compressed {
            let decompressed = decompress_stringtable(&mut data)?;
            let mut dr = decompressed.bit_reader();
            self.parse_table_entries(table_id, num_entries as usize, &mut dr)?;
        } else {
            self.parse_table_entries(table_id, num_entries as usize, &mut data)?;
        }
        Ok(())
    }

    /// Handle `svc_UpdateStringTable`.
    pub fn handle_update(
        &mut self,
        table_id: u8,
        changed_entries: u16,
        mut data: BitReader<'_>,
    ) -> Result<(), DemoError> {
        let Some(table) = self.tables.get(table_id as usize) else {
            return Ok(());
        };
        if table.name != "userinfo"
            && table.name != "instancebaseline"
            && table.name != "modelprecache"
            && !table.name.eq_ignore_ascii_case("DynamicModels")
            && table.name != "ParticleEffectNames"
            && table.name != "Materials"
        {
            return Ok(());
        }
        let mut peek = data;
        let bits = peek.bits_left();
        let w0 = peek.read_bits_u64(bits.min(56)).unwrap_or(0);
        self.parse_table_entries(table_id as usize, changed_entries as usize, &mut data)
            .map_err(|e| {
                let t = &self.tables[table_id as usize];
                DemoError::Protocol(format!(
                    "update table '{}' (id={table_id} max={} fixed={} changed={changed_entries} bits={bits} first56=0b{w0:056b}): {e}",
                    t.name, t.max_entries, t.user_data_fixed_size
                ))
            })
    }

    fn parse_table_entries(
        &mut self,
        table_id: usize,
        num_entries: usize,
        r: &mut BitReader<'_>,
    ) -> Result<(), DemoError> {
        let (
            max_entries,
            fixed,
            fixed_size_bits,
            is_userinfo,
            is_baseline,
            is_models,
            is_dynamic_models,
            is_particles,
            is_materials,
        ) = {
            let t = &self.tables[table_id];
            (
                t.max_entries,
                t.user_data_fixed_size,
                t.user_data_size_bits as usize,
                t.name == "userinfo",
                t.name == "instancebaseline",
                t.name == "modelprecache",
                t.name.eq_ignore_ascii_case("DynamicModels"),
                t.name == "ParticleEffectNames",
                t.name == "Materials",
            )
        };
        let entry_bits = if max_entries <= 1 {
            1
        } else {
            (max_entries as u32).ilog2() as usize
        };

        let mut history: Vec<String> = Vec::with_capacity(32);
        let mut last_index: i32 = -1;

        for _ in 0..num_entries {
            if r.bits_left() == 0 {
                break;
            }
            let index = if r.read_bit()? {
                last_index + 1
            } else {
                r.read_u32(entry_bits)? as i32
            };
            last_index = index;

            let key = if r.read_bit()? {
                let s = if r.read_bit()? {
                    let hist_idx = r.read_u32(5)? as usize;
                    let bytes_to_copy = r.read_u32(5)? as usize;
                    let suffix = r.read_cstring()?;
                    if let Some(prev) = history.get(hist_idx) {
                        let prefix: String =
                            prev.bytes().take(bytes_to_copy).map(|b| b as char).collect();
                        format!("{prefix}{suffix}")
                    } else {
                        suffix
                    }
                } else {
                    r.read_cstring()?
                };
                Some(s)
            } else {
                None
            };

            let data = if r.read_bit()? {
                if fixed {
                    let byte_len = fixed_size_bits.div_ceil(8);
                    let mut buf = vec![0u8; byte_len];
                    let full_bytes = fixed_size_bits / 8;
                    if full_bytes > 0 {
                        r.read_bytes_into(&mut buf[..full_bytes])?;
                    }
                    let rem = fixed_size_bits % 8;
                    if rem > 0 {
                        buf[full_bytes] = r.read_u32(rem)? as u8;
                    }
                    Some(buf)
                } else {
                    let byte_len = r.read_u32(14)? as usize;
                    let mut buf = vec![0u8; byte_len];
                    r.read_bytes_into(&mut buf)?;
                    Some(buf)
                }
            } else {
                None
            };

            let idx = index as usize;
            let table = &mut self.tables[table_id];
            if idx >= table.entries.len() {
                table.entries.resize(idx + 1, (String::new(), Vec::new()));
            }
            if let Some(k) = key {
                table.entries[idx].0 = k;
            }
            if let Some(d) = data {
                table.entries[idx].1 = d;
            }
            let entry_key = table.entries[idx].0.clone();
            let entry_data = table.entries[idx].1.clone();
            // Exact Valve `CNetworkStringTable::ParseUpdate` (`networkstringtable.cpp:693-719`):
            // EVERY updated entry pushes its resolved string into the 32-entry substring history,
            // including user-data-only updates where `key` was omitted on the wire!
            if history.len() >= 32 {
                history.remove(0);
            }
            history.push(entry_key.clone());

            if is_userinfo && !entry_data.is_empty() {
                self.ingest_userinfo(idx, &entry_data);
            } else if is_baseline && !entry_data.is_empty() {
                if let Ok(class_id) = entry_key.parse::<u16>() {
                    self.set_instance_baseline(class_id, PaddedBuf::from_vec(entry_data));
                }
            } else if is_models && !entry_key.is_empty() {
                if idx >= self.model_precache.len() {
                    self.model_precache.resize(idx + 1, String::new());
                    self.model_is_flamethrower.resize(idx + 1, false);
                    self.model_is_phlogistinator.resize(idx + 1, false);
                }
                self.model_is_flamethrower[idx] = is_flamethrower_model_path(&entry_key);
                self.model_is_phlogistinator[idx] = is_phlogistinator_model_path(&entry_key);
                self.model_precache[idx] = entry_key;
            } else if is_dynamic_models && !entry_key.is_empty() {
                let norm = normalize_dynamic_model_path(&entry_key);
                if idx >= self.dynamic_models.len() {
                    self.dynamic_models.resize(idx + 1, String::new());
                    self.dynamic_model_is_flamethrower.resize(idx + 1, false);
                    self.dynamic_model_is_phlogistinator.resize(idx + 1, false);
                }
                self.dynamic_model_is_flamethrower[idx] = is_flamethrower_model_path(&norm);
                self.dynamic_model_is_phlogistinator[idx] = is_phlogistinator_model_path(&norm);
                if self.dynamic_models[idx] != norm {
                    self.dynamic_models[idx] = norm;
                    self.dynamic_models_rev = self.dynamic_models_rev.wrapping_add(1);
                }
            } else if is_particles && !entry_key.is_empty() {
                if idx >= self.particle_effect_names.len() {
                    self.particle_effect_names.resize(idx + 1, String::new());
                }
                self.particle_effect_names[idx] = entry_key;
            } else if is_materials && !entry_key.is_empty() {
                if idx >= self.materials.len() {
                    self.materials.resize(idx + 1, String::new());
                }
                self.materials[idx] = entry_key;
            }
        }
        Ok(())
    }

    fn ingest_userinfo(&mut self, slot: usize, data: &[u8]) {
        if let Some(info) = parse_player_info(slot, data) {
            self.players_by_userid.insert(info.user_id, info.clone());
            self.players_by_entity.insert(info.entity_id, info);
        }
    }
}

#[inline]
fn contains_ascii_ci(haystack: &str, needle_lower: &[u8]) -> bool {
    let hb = haystack.as_bytes();
    let n = needle_lower.len();
    if n == 0 || hb.len() < n {
        return false;
    }
    let first = needle_lower[0];
    for i in 0..=hb.len() - n {
        if hb[i].to_ascii_lowercase() == first
            && hb[i + 1..i + n]
                .iter()
                .zip(&needle_lower[1..])
                .all(|(&a, &b)| a.to_ascii_lowercase() == b)
        {
            return true;
        }
    }
    false
}

#[inline]
fn is_flamethrower_model_path(path: &str) -> bool {
    contains_ascii_ci(path, b"flamethrower")
        || contains_ascii_ci(path, b"degreaser")
        || contains_ascii_ci(path, b"backburner")
        || contains_ascii_ci(path, b"phlogistinator")
        || contains_ascii_ci(path, b"rainblower")
}

#[inline]
pub fn is_phlogistinator_model_path(path: &str) -> bool {
    contains_ascii_ci(path, b"phlogistinator")
}

/// Parse TF2's `player_info_t` (see `source-sdk-2013/src/public/cdll_int.h`).
///
/// Layout (standard 32-byte `MAX_PLAYER_NAME_LENGTH`, 33-byte `guid`):
/// - `[0..32]`   `char name[32]`
/// - `[32..36]`  `int32 userID` (big-endian on wire in TF2 stringtables? Wait: Source byteswaps
///               `player_info_t` via `LittleDWord`/native x86 little-endian OR big-endian!
///               Wait: TF2 stores `userID` and `friendsID` in **big-endian** on disk/network
///               due to `CByteswap::SwapBufferToTargetEndian` -> we verify on real demos!)
/// - `[36..69]`  `char guid[33]`
/// - `[69..72]`  padding (3 bytes)
/// - `[72..76]`  `uint32 friendsID`
/// - `[76..108]` `char friendsName[32]`
/// - `[108]`     `bool fakeplayer`
/// - `[109]`     `bool ishltv`
pub fn parse_player_info(slot: usize, data: &[u8]) -> Option<PlayerInfo> {
    if data.len() < 110 {
        return None;
    }
    let cstr = |slice: &[u8]| -> String {
        let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        String::from_utf8_lossy(&slice[..end]).into_owned()
    };

    let name = cstr(&data[0..32]);
    // TF2's `DECLARE_BYTESWAP_DATADESC` swaps player_info_t to big-endian when
    // storing in stringtable on x86/x64 (classic Source quirk!). Handle both cleanly
    // by checking whether big-endian yields a plausible userid (< 65536) vs little-endian.
    let uid_be = u32::from_be_bytes(data[32..36].try_into().ok()?);
    let uid_le = u32::from_le_bytes(data[32..36].try_into().ok()?);
    let is_be = uid_be < 65536 && uid_le >= 65536;
    let user_id = if is_be { uid_be as u16 } else { uid_le as u16 };

    let steam_id = cstr(&data[36..69]);
    let friends_id = if is_be {
        u32::from_be_bytes(data[72..76].try_into().ok()?)
    } else {
        u32::from_le_bytes(data[72..76].try_into().ok()?)
    };
    let is_bot = data[108] != 0;
    let is_hltv = data[109] != 0;

    Some(PlayerInfo {
        entity_id: (slot + 1) as u16,
        name,
        user_id,
        steam_id,
        friends_id,
        is_bot,
        is_hltv,
    })
}

/// Decompress a `svc_CreateStringTable` payload when `is_compressed == true`.
/// Supports both Valve's modern `SNAP` (Snappy) and legacy `LZSS` formats.
fn decompress_stringtable(r: &mut BitReader<'_>) -> Result<PaddedBuf, DemoError> {
    let uncompressed_size = r.read_u32(32)? as usize;
    let compressed_size = r.read_u32(32)? as usize;
    let mut comp = vec![0u8; compressed_size];
    r.read_bytes_into(&mut comp)?;
    let out = if comp.len() >= 4 && &comp[0..4] == b"SNAP" {
        decompress_snappy(&comp[4..], uncompressed_size)?
    } else if comp.len() >= 4 && &comp[0..4] == b"LZSS" {
        decompress_lzss(&comp, uncompressed_size)?
    } else {
        return Err(DemoError::Protocol(format!(
            "unsupported stringtable compression magic: {:02x?}",
            &comp[..comp.len().min(4)]
        )));
    };
    Ok(PaddedBuf::from_vec(out))
}

/// Pure-Rust raw Snappy block decompressor (for Valve `"SNAP"`-prefixed string tables).
pub fn decompress_snappy(src: &[u8], expected_len: usize) -> Result<Vec<u8>, DemoError> {
    let mut pos = 0usize;
    let mut declared_len = 0usize;
    let mut shift = 0u32;
    loop {
        if pos >= src.len() || shift >= 35 {
            return Err(DemoError::Protocol("truncated snappy varint".into()));
        }
        let b = src[pos] as usize;
        pos += 1;
        declared_len |= (b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            break;
        }
        shift += 7;
    }

    let mut out = Vec::with_capacity(declared_len.max(expected_len));
    while pos < src.len() {
        let tag = src[pos];
        pos += 1;
        match tag & 0x03 {
            0 => {
                let code = (tag >> 2) as usize;
                let len = if code < 60 {
                    code + 1
                } else {
                    let extra = code - 59;
                    if pos + extra > src.len() {
                        return Err(DemoError::Protocol("truncated snappy literal len".into()));
                    }
                    let mut v = 0usize;
                    for i in 0..extra {
                        v |= (src[pos + i] as usize) << (i * 8);
                    }
                    pos += extra;
                    v + 1
                };
                if pos + len > src.len() {
                    return Err(DemoError::Protocol("truncated snappy literal data".into()));
                }
                out.extend_from_slice(&src[pos..pos + len]);
                pos += len;
            }
            kind => {
                let (len, offset) = match kind {
                    1 => {
                        if pos >= src.len() {
                            return Err(DemoError::Protocol("truncated snappy copy1".into()));
                        }
                        let len = ((tag >> 2) & 0x07) as usize + 4;
                        let off = (((tag as usize) & 0xE0) << 3) | (src[pos] as usize);
                        pos += 1;
                        (len, off)
                    }
                    2 => {
                        if pos + 2 > src.len() {
                            return Err(DemoError::Protocol("truncated snappy copy2".into()));
                        }
                        let len = (tag >> 2) as usize + 1;
                        let off = u16::from_le_bytes([src[pos], src[pos + 1]]) as usize;
                        pos += 2;
                        (len, off)
                    }
                    _ => {
                        if pos + 4 > src.len() {
                            return Err(DemoError::Protocol("truncated snappy copy4".into()));
                        }
                        let len = (tag >> 2) as usize + 1;
                        let off = u32::from_le_bytes([
                            src[pos],
                            src[pos + 1],
                            src[pos + 2],
                            src[pos + 3],
                        ]) as usize;
                        pos += 4;
                        (len, off)
                    }
                };
                if offset == 0 || offset > out.len() {
                    return Err(DemoError::Protocol(format!(
                        "invalid snappy back-reference offset {offset} at out.len() {}",
                        out.len()
                    )));
                }
                let start = out.len() - offset;
                if offset >= len {
                    out.extend_from_within(start..start + len);
                } else {
                    for i in 0..len {
                        let b = out[start + i];
                        out.push(b);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Valve Source Engine LZSS decompressor (`CLZSS::Uncompress`).
pub fn decompress_lzss(src: &[u8], expected_len: usize) -> Result<Vec<u8>, DemoError> {
    if src.len() < 8 || &src[0..4] != b"LZSS" {
        return Err(DemoError::Protocol("stringtable compression is not LZSS".into()));
    }
    let actual_size = u32::from_le_bytes(src[4..8].try_into().unwrap()) as usize;
    let target = actual_size.max(expected_len);
    let mut out = Vec::with_capacity(target);
    let mut pos = 8usize;
    let mut cmd_byte: u8 = 0;
    let mut get_cmd_byte: u32 = 0;

    while pos < src.len() {
        if get_cmd_byte == 0 {
            cmd_byte = src[pos];
            pos += 1;
        }
        get_cmd_byte = (get_cmd_byte + 1) & 7;

        if (cmd_byte & 1) != 0 {
            if pos + 1 >= src.len() {
                break;
            }
            let a = src[pos] as usize;
            let b = src[pos + 1] as usize;
            pos += 2;
            let match_off = (a << 4) | (b >> 4);
            let match_len = (b & 0x0F) + 1;
            if match_len == 1 {
                break;
            }
            let start = out
                .len()
                .checked_sub(match_off + 1)
                .ok_or_else(|| DemoError::Protocol("LZSS invalid back-reference".into()))?;
            for i in 0..match_len {
                let byte = out[start + i];
                out.push(byte);
            }
        } else {
            out.push(src[pos]);
            pos += 1;
        }
        cmd_byte >>= 1;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BitWriter {
        bytes: Vec<u8>,
        bit_pos: usize,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                bit_pos: 0,
            }
        }

        fn write_bits(&mut self, val: u32, n: usize) {
            for i in 0..n {
                let byte_i = self.bit_pos >> 3;
                let bit_i = self.bit_pos & 7;
                if byte_i >= self.bytes.len() {
                    self.bytes.push(0);
                }
                if ((val >> i) & 1) != 0 {
                    self.bytes[byte_i] |= 1u8 << bit_i;
                }
                self.bit_pos += 1;
            }
        }

        fn write_cstring(&mut self, s: &str) {
            for b in s.as_bytes() {
                self.write_bits(*b as u32, 8);
            }
            self.write_bits(0, 8);
        }

        fn finish(self) -> PaddedBuf {
            PaddedBuf::from_vec(self.bytes)
        }
    }

    #[test]
    fn encode_and_resolve_dynamic_model_indices() {
        assert_eq!(encode_model_index(0), 0);
        assert_eq!(encode_model_index(-1), 0);
        assert_eq!(encode_model_index(-3), 0); // client-only odd index
        assert_eq!(encode_model_index(42), 42);
        assert_eq!(encode_model_index(-2), DYNAMIC_MODEL_INDEX_BASE);
        assert_eq!(encode_model_index(-4), DYNAMIC_MODEL_INDEX_BASE + 1);
        assert_eq!(encode_model_index(-200), DYNAMIC_MODEL_INDEX_BASE + 99);
        assert_eq!(encode_model_index(-4096), DYNAMIC_MODEL_INDEX_BASE + 2047);

        let pre = vec![String::new(), "models/weapons/c_models/c_targe.mdl".into()];
        let dynm = vec!["models/player/items/all_class/xms_antlers_Scout.mdl".into()];
        assert_eq!(resolve_model_path(&pre, &dynm, 0), None);
        assert_eq!(
            resolve_model_path(&pre, &dynm, 1),
            Some("models/weapons/c_models/c_targe.mdl")
        );
        assert_eq!(
            resolve_model_path(&pre, &dynm, encode_model_index(-2)),
            Some("models/player/items/all_class/xms_antlers_Scout.mdl")
        );
    }

    #[test]
    fn parse_update_tracks_history_for_userdata_only_entries() {
        let mut store = StringTableStore::default();
        // Create `DynamicModels` (max_entries = 2048 -> 11 entry bits, fixed 1-bit userdata)
        let mut init = BitWriter::new();
        init.write_bits(1, 1); // sequential idx = 0
        init.write_bits(1, 1); // has_string = true
        init.write_bits(0, 1); // substring = false
        init.write_cstring("models/player/items/all_class/ghostly_gibus_Scout.mdl");
        init.write_bits(1, 1); // has_userdata = true
        init.write_bits(0, 1); // nIsLoaded = 0
        let init_buf = init.finish();
        store
            .handle_create(
                "DynamicModels".into(),
                2048,
                1,
                true,
                1,
                1,
                false,
                init_buf.bit_reader(),
            )
            .unwrap();

        // Now send a 2-entry update:
        // Entry 0: idx = 0, userdata-only update (`has_string = false`, flipping nIsLoaded -> 1)
        // Entry 1: idx = 1, `has_string = true`, `substring = true`, referencing history[0][0..31]
        let mut upd = BitWriter::new();
        upd.write_bits(1, 1); // sequential idx = 0
        upd.write_bits(0, 1); // has_string = false (existing entry string MUST still enter history!)
        upd.write_bits(1, 1); // has_userdata = true
        upd.write_bits(1, 1); // nIsLoaded = 1

        upd.write_bits(1, 1); // sequential idx = 1
        upd.write_bits(1, 1); // has_string = true
        upd.write_bits(1, 1); // substring = true
        upd.write_bits(0, 5); // hist_idx = 0
        upd.write_bits(31, 5); // bytes_to_copy = 31 ("models/player/items/all_class/g")
        upd.write_cstring("hostly_gibus_demo.mdl");
        upd.write_bits(1, 1); // has_userdata = true
        upd.write_bits(0, 1); // nIsLoaded = 0
        let upd_buf = upd.finish();
        store.handle_update(0, 2, upd_buf.bit_reader()).unwrap();

        assert_eq!(
            store.dynamic_models.get(1).map(|s| s.as_str()),
            Some("models/player/items/all_class/ghostly_gibus_demo.mdl")
        );
    }
}
