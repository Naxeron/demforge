//! TF2 sound asset filesystem (`tf2_sound_*` / `hl2_sound_*` VPKs, BSP pakfile, `tf/custom/`),
//! Valve soundscript (`scripts/game_sounds*.txt`) parser, zero-crate WAV (PCM/Float/MS-ADPCM/IMA-ADPCM
//! + `cue `/`smpl` loops) & dynamic `libmpg123` MP3 decoders, and non-blocking async LRU clip cache.

use crate::fxhash::{hash_bytes, FxHashMap};
use crate::items_game::ItemSchema;
use crate::timeline::{
    ExplosionEvent, ExplosionKind, CHAN_AUTO, CHAN_BODY, CHAN_ITEM, CHAN_STATIC, CHAN_STREAM,
    CHAN_VOICE, CHAN_VOICE2, CHAN_WEAPON,
};
use crate::vpk::{AssetStore, VpkArchive, ZipPak};
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_double, c_int, c_long, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};

// =============================================================================
// SOURCE SOUND CHARS & PATH NORMALIZATION (`tf2_src/public/soundchars.h`)
// =============================================================================

pub const SFLAG_STREAM: u16 = 1 << 0; // '*'
pub const SFLAG_USERVOX: u16 = 1 << 1; // '?'
pub const SFLAG_SENTENCE: u16 = 1 << 2; // '!'
pub const SFLAG_DRYMIX: u16 = 1 << 3; // '#'
pub const SFLAG_DOPPLER: u16 = 1 << 4; // '>'
pub const SFLAG_DIRECTIONAL: u16 = 1 << 5; // '<'
pub const SFLAG_DISTVARIANT: u16 = 1 << 6; // '^'
pub const SFLAG_OMNI: u16 = 1 << 7; // '@'
pub const SFLAG_SPATIALSTEREO: u16 = 1 << 8; // ')'
pub const SFLAG_FAST_PITCH: u16 = 1 << 9; // '}'

#[derive(Debug, Clone)]
pub struct ParsedSoundPath {
    /// Normalized VPK key, always lowercase forward-slashed with `"sound/"` prefix.
    pub vpk_path: String,
    /// Precomputed FxHash of `vpk_path`.
    pub hash: u64,
    /// Bitmask of `SFLAG_*` parsed from leading Valve sound characters.
    pub char_flags: u16,
    /// Heuristic: `true` for character voicelines / announcer / taunts (`sound/vo/...`).
    pub is_voice: bool,
    /// Heuristic: `true` for music / dry background stingers (`sound/music/...` or `sound/ui/gamestartup*`).
    pub is_music: bool,
}

#[inline]
fn sound_char_bit(b: u8) -> u16 {
    match b {
        b'*' => SFLAG_STREAM,
        b'?' => SFLAG_USERVOX,
        b'!' => SFLAG_SENTENCE,
        b'#' => SFLAG_DRYMIX,
        b'>' => SFLAG_DOPPLER,
        b'<' => SFLAG_DIRECTIONAL,
        b'^' => SFLAG_DISTVARIANT,
        b'@' => SFLAG_OMNI,
        b')' => SFLAG_SPATIALSTEREO,
        b'}' => SFLAG_FAST_PITCH,
        _ => 0,
    }
}

/// Strip Valve sound prefix characters (`*`, `#`, `)`, `^`, `@`, ...) and normalize to
/// lowercase forward-slashed `"sound/..."` VPK lookup key.
pub fn parse_sound_path(raw: &str) -> Option<ParsedSoundPath> {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut char_flags = 0u16;
    while i < bytes.len() {
        let bit = sound_char_bit(bytes[i]);
        if bit != 0 {
            char_flags |= bit;
            i += 1;
        } else {
            break;
        }
    }
    let rest = &raw[i..];
    let trimmed = rest.trim_start_matches(['/', '\\']);
    if trimmed.is_empty() {
        return None;
    }

    let has_sound_prefix = trimmed.len() >= 6
        && trimmed.as_bytes()[..5].eq_ignore_ascii_case(b"sound")
        && matches!(trimmed.as_bytes()[5], b'/' | b'\\');

    let mut vpk_path = String::with_capacity(trimmed.len() + if has_sound_prefix { 0 } else { 6 });
    if !has_sound_prefix {
        vpk_path.push_str("sound/");
    }
    for &b in trimmed.as_bytes() {
        if b == b'\\' {
            vpk_path.push('/');
        } else {
            vpk_path.push(b.to_ascii_lowercase() as char);
        }
    }

    let is_voice = vpk_path.starts_with("sound/vo/");
    let is_music = vpk_path.starts_with("sound/music/")
        || vpk_path.starts_with("sound/ui/gamestartup")
        || ((char_flags & SFLAG_DRYMIX) != 0 && vpk_path.contains("music"));
    let hash = hash_bytes(vpk_path.as_bytes());
    Some(ParsedSoundPath {
        vpk_path,
        hash,
        char_flags,
        is_voice,
        is_music,
    })
}

// =============================================================================
// SOUND VPK BUNDLE & FILESYSTEM OVERLAY
// =============================================================================

/// Process-shared TF2/HL2 sound VPK index + `tf/custom` / loose `sound/` index.
pub struct SoundVpkBundle {
    /// Custom VPK archives under `tf/custom/*_dir.vpk` (highest priority after BSP pak).
    pub custom_vpks: Vec<VpkArchive>,
    /// Loose custom sound files under `tf/custom/*/sound/...`.
    pub custom_loose: FxHashMap<String, PathBuf>,
    /// Loose sound files under `tf/download/sound/...` and `tf/sound/...`.
    pub loose_files: FxHashMap<String, PathBuf>,
    /// Stock TF2 + HL2 sound VPKs (`tf2_sound_misc`, `tf2_sound_vo_english`, `hl2_sound_*`).
    pub stock_vpks: Vec<VpkArchive>,
}

fn index_sound_dir(dir: &Path, rel_prefix: &str, out: &mut FxHashMap<String, PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.filter_map(|e| e.ok()) {
        let p = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let Some(name_os) = p.file_name() else {
            continue;
        };
        let name = name_os.to_string_lossy();
        let key = format!("{rel_prefix}/{}", name.to_ascii_lowercase());
        if ft.is_dir() {
            index_sound_dir(&p, &key, out);
        } else if ft.is_file() && (key.ends_with(".wav") || key.ends_with(".mp3")) {
            out.entry(key).or_insert(p);
        }
    }
}

impl SoundVpkBundle {
    fn open(tf_dir: &Path) -> Self {
        let t0 = std::time::Instant::now();
        let mut stock_paths = Vec::with_capacity(4);
        for name in ["tf2_sound_misc_dir.vpk", "tf2_sound_vo_english_dir.vpk"] {
            let p = tf_dir.join(name);
            if p.is_file() {
                stock_paths.push(p);
            }
        }
        if let Some(parent) = tf_dir.parent() {
            for name in [
                "hl2/hl2_sound_misc_dir.vpk",
                "hl2/hl2_sound_vo_english_dir.vpk",
            ] {
                let p = parent.join(name);
                if p.is_file() {
                    stock_paths.push(p);
                }
            }
        }

        let mut custom_vpk_paths = Vec::new();
        let mut custom_dirs = Vec::new();
        let custom_root = tf_dir.join("custom");
        if let Ok(rd) = std::fs::read_dir(&custom_root) {
            let mut entries: Vec<_> = rd.filter_map(|e| e.ok()).collect();
            entries.sort_by_key(|e| e.file_name());
            for e in entries {
                let p = e.path();
                if p.is_dir() {
                    let sd = p.join("sound");
                    if sd.is_dir() {
                        custom_dirs.push(sd);
                    }
                } else if p.is_file() {
                    let s = p.file_name().unwrap_or_default().to_string_lossy();
                    if s.ends_with("_dir.vpk") {
                        custom_vpk_paths.push(p);
                    }
                }
            }
        }

        let _w_guard = crate::sched::restrict_worker_live();
        let (stock_vpks, custom_vpks, custom_loose, loose_files) = std::thread::scope(|s| {
            let h_custom_loose = s.spawn(|| {
                let _g = crate::sched::restrict_worker_live();
                let mut m = FxHashMap::default();
                for d in &custom_dirs {
                    index_sound_dir(d, "sound", &mut m);
                }
                m
            });
            let h_loose = s.spawn(|| {
                let _g = crate::sched::restrict_worker_live();
                let mut m = FxHashMap::default();
                for root in [tf_dir.join("download"), tf_dir.to_path_buf()] {
                    let sd = root.join("sound");
                    if sd.is_dir() {
                        index_sound_dir(&sd, "sound", &mut m);
                    }
                }
                m
            });
            let h_stock: Vec<_> = stock_paths
                .iter()
                .map(|p| {
                    s.spawn(move || {
                        let _g = crate::sched::restrict_worker_live();
                        VpkArchive::open_audio(p).ok()
                    })
                })
                .collect();
            let h_custom_vpk: Vec<_> = custom_vpk_paths
                .iter()
                .map(|p| {
                    s.spawn(move || {
                        let _g = crate::sched::restrict_worker_live();
                        VpkArchive::open_audio(p).ok()
                    })
                })
                .collect();

            let stock_vpks: Vec<VpkArchive> = h_stock
                .into_iter()
                .filter_map(|h| h.join().ok().flatten())
                .collect();
            let custom_vpks: Vec<VpkArchive> = h_custom_vpk
                .into_iter()
                .filter_map(|h| h.join().ok().flatten())
                .collect();
            let custom_loose = h_custom_loose.join().unwrap_or_default();
            let loose_files = h_loose.join().unwrap_or_default();
            (stock_vpks, custom_vpks, custom_loose, loose_files)
        });

        crate::prof::mark("audio.open_sound_vpks", t0);
        Self {
            custom_vpks,
            custom_loose,
            loose_files,
            stock_vpks,
        }
    }
}

/// Process-cached `Arc<SoundVpkBundle>` per `tf_dir`.
pub fn shared_sound_vpks(tf_dir: &Path) -> Arc<SoundVpkBundle> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<OnceLock<Arc<SoundVpkBundle>>>>>> =
        OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let cell = {
        let mut guard = map.lock().unwrap();
        Arc::clone(
            guard
                .entry(tf_dir.to_path_buf())
                .or_insert_with(|| Arc::new(OnceLock::new())),
        )
    };
    Arc::clone(cell.get_or_init(|| Arc::new(SoundVpkBundle::open(tf_dir))))
}

/// Combined sound filesystem: BSP pakfile -> `tf/custom` -> loose `tf/` -> stock sound VPKs.
#[derive(Clone)]
pub struct SoundAssetStore {
    pub pak: Option<Arc<ZipPak>>,
    pub base: Arc<SoundVpkBundle>,
}

impl SoundAssetStore {
    pub fn open(tf_dir: &Path, pak: Option<Arc<ZipPak>>) -> Self {
        Self {
            pak,
            base: shared_sound_vpks(tf_dir),
        }
    }

    pub fn with_pak(&self, pak: Option<Arc<ZipPak>>) -> Self {
        Self {
            pak,
            base: Arc::clone(&self.base),
        }
    }

    /// Check whether a custom hitsound (`tf/custom/*/sound/ui/hitsound.wav`) exists.
    pub fn has_custom_sound(&self, vpk_path: &str) -> bool {
        if self.base.custom_loose.contains_key(vpk_path) {
            return true;
        }
        self.base.custom_vpks.iter().any(|v| v.contains_key(vpk_path))
    }

    /// Read raw audio file bytes from the highest-priority layer (expecting normalized `"sound/..."`).
    pub fn read_sound(&self, vpk_path: &str, allow_custom: bool) -> Option<Vec<u8>> {
        if let Some(pak) = &self.pak {
            if let Some(b) = pak.read_file(vpk_path) {
                return Some(b);
            }
        }
        if allow_custom {
            if let Some(p) = self.base.custom_loose.get(vpk_path) {
                if let Ok(b) = std::fs::read(p) {
                    return Some(b);
                }
            }
            for vpk in &self.base.custom_vpks {
                if let Some(b) = vpk.read_file(vpk_path) {
                    return Some(b);
                }
            }
        }
        if let Some(p) = self.base.loose_files.get(vpk_path) {
            if let Ok(b) = std::fs::read(p) {
                return Some(b);
            }
        }
        for vpk in &self.base.stock_vpks {
            if let Some(b) = vpk.read_file(vpk_path) {
                return Some(b);
            }
        }
        None
    }
}

// =============================================================================
// VALVE SOUNDSCRIPT PARSER (`scripts/game_sounds*.txt`)
// =============================================================================

#[derive(Debug, Clone)]
pub struct SoundScriptEntry {
    pub channel: u8,
    pub volume: f32,
    pub soundlevel: u16,
    pub pitch_min: u8,
    pub pitch_max: u8,
    pub waves: Vec<String>,
}

impl Default for SoundScriptEntry {
    fn default() -> Self {
        Self {
            channel: CHAN_STATIC,
            volume: 1.0,
            soundlevel: 75,
            pitch_min: 100,
            pitch_max: 100,
            waves: Vec::new(),
        }
    }
}

impl SoundScriptEntry {
    /// Deterministic variant selection for `rndwave` (so scrubbing / replays stay crisp & varied).
    #[inline]
    pub fn pick_wave(&self, seed: u64) -> Option<&str> {
        if self.waves.is_empty() {
            return None;
        }
        let idx = (seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize % self.waves.len();
        Some(self.waves[idx].as_str())
    }

    #[inline]
    pub fn pick_pitch(&self, seed: u64) -> u8 {
        if self.pitch_min >= self.pitch_max {
            return self.pitch_min.max(1);
        }
        let span = (self.pitch_max - self.pitch_min) as u64 + 1;
        let off = (seed.wrapping_mul(0x517c_c1b7_2722_0a95) >> 40) % span;
        (self.pitch_min as u64 + off).clamp(1, 255) as u8
    }
}

/// Parsed TF2/HL2 soundscript database for client-side explosions, POV weapon shots, and hitsounds.
#[derive(Debug, Default)]
pub struct SoundScriptDb {
    entries: FxHashMap<String, SoundScriptEntry>,
}

fn parse_channel_str(s: &str) -> u8 {
    let t = s.trim();
    if let Ok(n) = t.parse::<u8>() {
        return n.min(7);
    }
    if t.eq_ignore_ascii_case("CHAN_AUTO") {
        CHAN_AUTO
    } else if t.eq_ignore_ascii_case("CHAN_WEAPON") {
        CHAN_WEAPON
    } else if t.eq_ignore_ascii_case("CHAN_VOICE") {
        CHAN_VOICE
    } else if t.eq_ignore_ascii_case("CHAN_ITEM") {
        CHAN_ITEM
    } else if t.eq_ignore_ascii_case("CHAN_BODY") {
        CHAN_BODY
    } else if t.eq_ignore_ascii_case("CHAN_STREAM") {
        CHAN_STREAM
    } else if t.eq_ignore_ascii_case("CHAN_VOICE2") {
        CHAN_VOICE2
    } else {
        CHAN_STATIC
    }
}

fn parse_volume_str(s: &str) -> f32 {
    let t = s.trim();
    if t.eq_ignore_ascii_case("VOL_NORM") {
        return 1.0;
    }
    if let Some((a, b)) = t.split_once(',') {
        let va = a.trim().parse::<f32>().unwrap_or(1.0);
        let vb = b.trim().parse::<f32>().unwrap_or(va);
        return ((va + vb) * 0.5).clamp(0.0, 1.0);
    }
    t.parse::<f32>().unwrap_or(1.0).clamp(0.0, 1.0)
}

fn parse_pitch_str(s: &str) -> (u8, u8) {
    let t = s.trim();
    let parse_one = |x: &str| -> u8 {
        let x = x.trim();
        if x.eq_ignore_ascii_case("PITCH_NORM") {
            100
        } else if x.eq_ignore_ascii_case("PITCH_LOW") {
            95
        } else if x.eq_ignore_ascii_case("PITCH_HIGH") {
            120
        } else {
            x.parse::<f32>().unwrap_or(100.0).round().clamp(1.0, 255.0) as u8
        }
    };
    if let Some((a, b)) = t.split_once(',') {
        let lo = parse_one(a);
        let hi = parse_one(b);
        (lo.min(hi), lo.max(hi))
    } else {
        let p = parse_one(t);
        (p, p)
    }
}

fn parse_soundlevel_str(s: &str) -> u16 {
    let t = s.trim();
    if t.eq_ignore_ascii_case("SNDLVL_NONE") || t.eq_ignore_ascii_case("ATTN_NONE") {
        return 0;
    }
    if t.eq_ignore_ascii_case("SNDLVL_NORM") || t.eq_ignore_ascii_case("ATTN_NORM") {
        return 75;
    }
    if t.eq_ignore_ascii_case("SNDLVL_IDLE") || t.eq_ignore_ascii_case("SNDLVL_TALKING") {
        return 60;
    }
    if t.eq_ignore_ascii_case("SNDLVL_STATIC") {
        return 66;
    }
    if t.eq_ignore_ascii_case("SNDLVL_GUNFIRE") {
        return 140;
    }
    if let Some(rest) = t
        .strip_prefix("SNDLVL_")
        .or_else(|| t.strip_prefix("sndlvl_"))
    {
        let digits = rest
            .trim_end_matches("dB")
            .trim_end_matches("db")
            .trim_end_matches("DB");
        if let Ok(db) = digits.parse::<u16>() {
            return db.min(255);
        }
    }
    if let Ok(n) = t.parse::<u16>() {
        return n.min(511);
    }
    75
}

struct ScriptCursor<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> ScriptCursor<'a> {
    fn new(b: &'a [u8]) -> Self {
        let i = if b.starts_with(&[0xEF, 0xBB, 0xBF]) {
            3
        } else {
            0
        };
        Self { b, i }
    }

    fn skip_ws(&mut self) {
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

    fn peek_char(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }

    fn next_token(&mut self) -> Option<&'a str> {
        self.skip_ws();
        if self.i >= self.b.len() {
            return None;
        }
        let c = self.b[self.i];
        if c == b'{' || c == b'}' {
            let s = &self.b[self.i..self.i + 1];
            self.i += 1;
            return std::str::from_utf8(s).ok();
        }
        if c == b'"' {
            self.i += 1;
            let start = self.i;
            while self.i < self.b.len() && self.b[self.i] != b'"' {
                self.i += 1;
            }
            let end = self.i;
            if self.i < self.b.len() {
                self.i += 1;
            }
            return std::str::from_utf8(&self.b[start..end]).ok();
        }
        let start = self.i;
        while self.i < self.b.len() {
            let ch = self.b[self.i];
            if ch.is_ascii_whitespace() || ch == b'{' || ch == b'}' || ch == b'"' {
                break;
            }
            self.i += 1;
        }
        std::str::from_utf8(&self.b[start..self.i]).ok()
    }

    fn skip_block(&mut self) {
        let mut depth = 1i32;
        while depth > 0 {
            let Some(tok) = self.next_token() else {
                break;
            };
            if tok == "{" {
                depth += 1;
            } else if tok == "}" {
                depth -= 1;
            }
        }
    }
}

impl SoundScriptDb {
    pub fn load_from_tf_dir(tf_dir: &Path) -> Self {
        let t0 = std::time::Instant::now();
        let store = AssetStore::with_shared_pak(tf_dir, None);
        let mut db = Self::default();
        // Load HL2 base first (contains `BaseExplosionEffect.Sound`), then TF2 scripts override!
        let files = [
            "scripts/game_sounds.txt",
            "scripts/game_sounds_physics.txt",
            "scripts/game_sounds_player.txt",
            "scripts/game_sounds_weapons.txt",
            "scripts/game_sounds_mvm.txt",
        ];
        // Read directly from each VPK in reverse order (HL2 first, then TF2) so TF2 overrides HL2!
        for vpk in store.base.vpks.iter().rev() {
            for f in &files {
                if let Some(bytes) = vpk.read_file(f) {
                    db.parse_bytes(&bytes);
                }
            }
        }
        for f in &files {
            if let Some(p) = store.base.loose_files.get(*f) {
                if let Ok(bytes) = std::fs::read(p) {
                    db.parse_bytes(&bytes);
                }
            }
        }
        crate::prof::mark("audio.load_soundscripts", t0);
        db
    }

    pub fn parse_bytes(&mut self, bytes: &[u8]) {
        let mut c = ScriptCursor::new(bytes);
        while let Some(name) = c.next_token() {
            if name == "}" || name == "{" {
                continue;
            }
            if c.peek_char() != Some(b'{') {
                continue;
            }
            let _ = c.next_token(); // consume '{'
            let mut entry = SoundScriptEntry::default();
            while let Some(key) = c.next_token() {
                if key == "}" {
                    break;
                }
                if key == "{" {
                    c.skip_block();
                    continue;
                }
                if c.peek_char() == Some(b'{') {
                    let _ = c.next_token(); // consume '{'
                    if key.eq_ignore_ascii_case("rndwave") {
                        while let Some(rk) = c.next_token() {
                            if rk == "}" {
                                break;
                            }
                            if rk == "{" {
                                c.skip_block();
                                continue;
                            }
                            if let Some(rv) = c.next_token() {
                                if rk.eq_ignore_ascii_case("wave") && !rv.is_empty() {
                                    entry.waves.push(rv.to_string());
                                }
                            }
                        }
                    } else {
                        c.skip_block();
                    }
                } else if let Some(val) = c.next_token() {
                    if val == "}" {
                        break;
                    }
                    if key.eq_ignore_ascii_case("channel") {
                        entry.channel = parse_channel_str(val);
                    } else if key.eq_ignore_ascii_case("volume") {
                        entry.volume = parse_volume_str(val);
                    } else if key.eq_ignore_ascii_case("soundlevel") {
                        entry.soundlevel = parse_soundlevel_str(val);
                    } else if key.eq_ignore_ascii_case("attenuation") {
                        let a = val.trim().parse::<f32>().unwrap_or(0.8);
                        entry.soundlevel = if a <= 0.001 {
                            0
                        } else {
                            (50.0 + 20.0 / a).round().clamp(20.0, 180.0) as u16
                        };
                    } else if key.eq_ignore_ascii_case("pitch") {
                        let (lo, hi) = parse_pitch_str(val);
                        entry.pitch_min = lo;
                        entry.pitch_max = hi;
                    } else if key.eq_ignore_ascii_case("wave") && !val.is_empty() {
                        entry.waves.push(val.to_string());
                    }
                }
            }
            if !entry.waves.is_empty() {
                self.entries.insert(name.to_ascii_lowercase(), entry);
            }
        }
    }

    #[inline]
    pub fn get(&self, script_name: &str) -> Option<&SoundScriptEntry> {
        self.entries.get(&script_name.to_ascii_lowercase())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Resolve a `TETFExplosion` event to its authentic TF2 soundscript entry
    /// (matching `tf2_src/game/client/tf/tf_fx_explosions.cpp:TFExplosionCallback`).
    pub fn resolve_explosion(
        &self,
        ev: &ExplosionEvent,
        item_schema: &ItemSchema,
    ) -> Option<&SoundScriptEntry> {
        // 1. Check econ item def override (`sound_special1`, e.g. Black Box, Direct Hit, Air Strike, Iron Bomber)
        if ev.item_def_index >= 0 {
            if let Some(ov) = item_schema.weapon_sounds(ev.item_def_index as u16) {
                if let Some(ref s) = ov.special1 {
                    if let Some(e) = self.get(s) {
                        return Some(e);
                    }
                }
            }
        }
        // 2. Explosion kind / weapon_id fallback
        let script = match ev.kind() {
            ExplosionKind::Jumper => "Weapon_RocketJumper.Explode",
            ExplosionKind::Flare => "Weapon_FlareGun.Detonate",
            ExplosionKind::Building => "Building_Sentrygun.Explode",
            ExplosionKind::Sapper => "Weapon_Sapper.Removed",
            ExplosionKind::MidAir | ExplosionKind::Wall => match ev.weapon_id {
                // TF_WEAPON_ROCKETLAUNCHER / DIRECTHIT / AIRSTRIKE
                22 | 52 | 110 => "BaseExplosionEffect.Sound",
                // TF_WEAPON_GRENADELAUNCHER / PIPEBOMBLAUNCHER / CANNON
                19 | 20 | 99 => "BaseExplosionEffect.Sound",
                _ => "BaseExplosionEffect.Sound",
            },
        };
        self.get(script)
            .or_else(|| self.get("BaseExplosionEffect.Sound"))
            .or_else(|| self.get("Weapon_RPG.Explode"))
    }

    /// Resolve a POV player's predicted weapon shot to its authentic TF2 soundscript entry.
    pub fn resolve_pov_weapon_shot(
        &self,
        item_def_index: u16,
        weapon_model_path: Option<&str>,
        class_id: u8,
        is_crit: bool,
        item_schema: &ItemSchema,
    ) -> Option<&SoundScriptEntry> {
        // 1. Exact `items_game.txt` weapon sound override (covers unlocks like Original,
        //    Direct Hit, Black Box, Iron Bomber, Tomislav, Ambassador, Bazaar Bargain, Machina, etc.)
        if item_def_index > 0 {
            if let Some(ov) = item_schema.weapon_sounds(item_def_index) {
                let name = if is_crit {
                    ov.burst.as_deref().or(ov.single_shot.as_deref())
                } else {
                    ov.single_shot.as_deref()
                };
                if let Some(s) = name {
                    if let Some(e) = self.get(s) {
                        return Some(e);
                    }
                }
            }
        }

        // 2. Model-path based stock/weapon classification
        let base_script: Option<&str> = weapon_model_path.and_then(|mp| {
            let p = mp.to_ascii_lowercase();
            if p.contains("scattergun") || p.contains("doublebarrel") || p.contains("soda_popper") || p.contains("babyface") || p.contains("back_scatter") {
                Some(if is_crit { "Weapon_Scatter_Gun.SingleCrit" } else { "Weapon_Scatter_Gun.Single" })
            } else if p.contains("shortstop") {
                Some(if is_crit { "Weapon_Short_Stop.SingleCrit" } else { "Weapon_Short_Stop.Single" })
            } else if p.contains("rocketlauncher") || p.contains("bet_rocketlauncher") || p.contains("directhit") || p.contains("blackbox") || p.contains("airstrike") {
                Some(if is_crit { "Weapon_RPG.SingleCrit" } else { "Weapon_RPG.Single" })
            } else if p.contains("rocketjumper") {
                Some("Weapon_RocketJumper.Single")
            } else if p.contains("sniperrifle") || p.contains("awp") || p.contains("bazaar") || p.contains("machina") || p.contains("pro_rifle") || p.contains("classic") {
                Some(if is_crit { "Weapon_SniperRifle.SingleCrit" } else { "Weapon_SniperRifle.Single" })
            } else if p.contains("compound_bow") || p.contains("huntsman") {
                Some(if is_crit { "Weapon_CompoundBow.SingleCrit" } else { "Weapon_CompoundBow.Single" })
            } else if p.contains("grenadelauncher") || p.contains("loch") || p.contains("iron_bomber") || p.contains("loose_cannon") {
                Some(if is_crit { "Weapon_GrenadeLauncher.SingleCrit" } else { "Weapon_GrenadeLauncher.Single" })
            } else if p.contains("stickybomb") || p.contains("scottish_resistance") || p.contains("quickiebomb") {
                Some(if is_crit { "Weapon_StickyBombLauncher.SingleCrit" } else { "Weapon_StickyBombLauncher.Single" })
            } else if p.contains("sticky_jumper") {
                Some("Weapon_StickyJumper.Single")
            } else if p.contains("shotgun") || p.contains("frontier_justice") || p.contains("widowmaker") || p.contains("reserve_shooter") || p.contains("family_business") || p.contains("panic_attack") {
                Some(if is_crit { "Weapon_Shotgun.SingleCrit" } else { "Weapon_Shotgun.Single" })
            } else if p.contains("rescue_ranger") {
                Some(if is_crit { "Weapon_RescueRanger.SingleCrit" } else { "Weapon_RescueRanger.Single" })
            } else if p.contains("pistol") || p.contains("winger") || p.contains("pbpp") || p.contains("lugermorph") {
                Some(if is_crit { "Weapon_Pistol.SingleCrit" } else { "Weapon_Pistol.Single" })
            } else if p.contains("smg") || p.contains("carbine") {
                Some(if is_crit { "Weapon_SMG.SingleCrit" } else { "Weapon_SMG.Single" })
            } else if p.contains("revolver") || p.contains("ambassador") || p.contains("letranger") || p.contains("enforcer") || p.contains("diamondback") {
                Some(if is_crit { "Weapon_Revolver.SingleCrit" } else { "Weapon_Revolver.Single" })
            } else if p.contains("minigun") || p.contains("tomislav") || p.contains("natascha") || p.contains("brass_beast") || p.contains("huo_long") {
                Some(if is_crit { "Weapon_Minigun.FireCrit" } else { "Weapon_Minigun.Fire" })
            } else if p.contains("flaregun") || p.contains("detonator") || p.contains("scorch_shot") || p.contains("manmelter") {
                Some(if is_crit { "Weapon_FlareGun.SingleCrit" } else { "Weapon_FlareGun.Single" })
            } else if p.contains("crossbow") {
                Some(if is_crit { "Weapon_CrusadersCrossbow.SingleCrit" } else { "Weapon_CrusadersCrossbow.Single" })
            } else if p.contains("syringegun") || p.contains("blutsauger") || p.contains("overdose") {
                Some(if is_crit { "Weapon_SyringeGun.SingleCrit" } else { "Weapon_SyringeGun.Single" })
            } else if p.contains("flamethrower") || p.contains("degreaser") || p.contains("backburner") || p.contains("phlogistinator") {
                Some(if is_crit { "Weapon_FlameThrower.FireLoopCrit" } else { "Weapon_FlameThrower.FireStart" })
            } else {
                None
            }
        });

        if let Some(sc) = base_script {
            if let Some(e) = self.get(sc) {
                return Some(e);
            }
        }

        // 3. Class-primary fallback if weapon model was unrecognized
        let fallback = match class_id {
            1 => "Weapon_Scatter_Gun.Single",
            2 => "Weapon_SniperRifle.Single",
            3 => "Weapon_RPG.Single",
            4 => "Weapon_GrenadeLauncher.Single",
            5 => "Weapon_SyringeGun.Single",
            6 => "Weapon_Minigun.Fire",
            7 => "Weapon_Shotgun.Single",
            8 => "Weapon_Revolver.Single",
            9 => "Weapon_Shotgun.Single",
            _ => return None,
        };
        self.get(fallback)
    }
}

/// Process-cached `Arc<SoundScriptDb>` per `tf_dir`.
pub fn shared_sound_scripts(tf_dir: &Path) -> Arc<SoundScriptDb> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<OnceLock<Arc<SoundScriptDb>>>>>> =
        OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let cell = {
        let mut guard = map.lock().unwrap();
        Arc::clone(
            guard
                .entry(tf_dir.to_path_buf())
                .or_insert_with(|| Arc::new(OnceLock::new())),
        )
    };
    Arc::clone(cell.get_or_init(|| Arc::new(SoundScriptDb::load_from_tf_dir(tf_dir))))
}

// =============================================================================
// DECODED AUDIO CLIP + PURE-RUST WAV & DYNAMIC `libmpg123` MP3 DECODERS
// =============================================================================

/// Decoded PCM audio clip held in `Arc` so the RT mixer never copies or allocates sample buffers.
#[derive(Debug)]
pub struct DecodedClip {
    /// Interleaved `i16` PCM (`channels == 1` or `2`). Half the cache bandwidth of `f32`!
    pub samples: Box<[i16]>,
    pub sample_rate: u32,
    pub channels: u8,
    /// Optional loop-start frame parsed from RIFF `cue ` or `smpl` chunk (Source Engine loop marker).
    pub loop_start: Option<u32>,
}

impl DecodedClip {
    #[inline]
    pub fn frame_count(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }

    #[inline]
    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frame_count() as f64 / self.sample_rate as f64
        }
    }

    #[inline]
    pub fn byte_size(&self) -> usize {
        self.samples.len() * 2 + std::mem::size_of::<Self>()
    }
}

#[inline]
fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn rd_i16(b: &[u8], o: usize) -> i16 {
    i16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Pure-Rust RIFF/WAVE decoder supporting:
/// - Format 1: PCM 8-bit unsigned, 16-bit signed, 24-bit signed, 32-bit signed
/// - Format 3: IEEE Float 32-bit
/// - Format 2: Microsoft ADPCM (4-bit)
/// - Format 17: IMA / DVI ADPCM (4-bit)
/// - RIFF `cue ` and `smpl` chunks for exact Source Engine loop points
pub fn decode_wav(bytes: &[u8]) -> Option<DecodedClip> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }

    let mut fmt_tag: u16 = 0;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut block_align: u16 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut fmt_extra: &[u8] = &[];
    let mut data_slice: Option<&[u8]> = None;
    let mut cue_loop: Option<u32> = None;
    let mut smpl_loop: Option<u32> = None;

    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = rd_u32(bytes, pos + 4) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(size).min(bytes.len());
        let payload = &bytes[payload_start..payload_end];

        if id == b"fmt " && payload.len() >= 16 {
            fmt_tag = rd_u16(payload, 0);
            channels = rd_u16(payload, 2);
            sample_rate = rd_u32(payload, 4);
            block_align = rd_u16(payload, 12);
            bits_per_sample = rd_u16(payload, 14);
            if fmt_tag == 0xFFFE && payload.len() >= 40 {
                // WAVE_FORMAT_EXTENSIBLE: subformat GUID first 2 bytes give actual tag (1=PCM, 3=Float)
                fmt_tag = rd_u16(payload, 24);
            } else if payload.len() > 16 {
                fmt_extra = &payload[16..];
            }
        } else if id == b"data" && data_slice.is_none() {
            data_slice = Some(payload);
        } else if id == b"cue " && payload.len() >= 28 {
            // Source Engine convention: presence of a `cue ` point marks a looping WAV starting at `dwSampleOffset`.
            let num_cues = rd_u32(payload, 0);
            if num_cues >= 1 {
                let sample_offset = rd_u32(payload, 4 + 20);
                cue_loop = Some(sample_offset);
            }
        } else if id == b"smpl" && payload.len() >= 60 {
            let num_loops = rd_u32(payload, 28);
            if num_loops >= 1 {
                let loop_start = rd_u32(payload, 36 + 8);
                smpl_loop = Some(loop_start);
            }
        }

        // RIFF chunks are word-aligned (pad byte if size is odd).
        let step = size.saturating_add(size & 1);
        pos = payload_start.saturating_add(step);
        if pos <= payload_start && size > 0 {
            break;
        }
    }

    let data = data_slice?;
    if channels == 0 || sample_rate == 0 || data.is_empty() {
        return None;
    }

    let raw_ch = channels as usize;
    let out_ch: u8 = if raw_ch == 1 { 1 } else { 2 };

    let samples: Vec<i16> = match (fmt_tag, bits_per_sample) {
        (1, 16) => {
            let n = data.len() / 2;
            if raw_ch <= 2 {
                let mut out = Vec::with_capacity(n);
                for chunk in data.chunks_exact(2) {
                    out.push(i16::from_le_bytes([chunk[0], chunk[1]]));
                }
                out
            } else {
                let frames = n / raw_ch;
                let mut out = Vec::with_capacity(frames * 2);
                for f in 0..frames {
                    let base = f * raw_ch * 2;
                    out.push(rd_i16(data, base));
                    out.push(rd_i16(data, base + 2));
                }
                out
            }
        }
        (1, 8) => {
            if raw_ch <= 2 {
                data.iter().map(|&b| ((b as i16) - 128) << 8).collect()
            } else {
                let frames = data.len() / raw_ch;
                let mut out = Vec::with_capacity(frames * 2);
                for f in 0..frames {
                    let base = f * raw_ch;
                    out.push(((data[base] as i16) - 128) << 8);
                    out.push(((data[base + 1] as i16) - 128) << 8);
                }
                out
            }
        }
        (1, 24) => {
            let n = data.len() / 3;
            let frames = n / raw_ch;
            let mut out = Vec::with_capacity(frames * out_ch as usize);
            for f in 0..frames {
                for c in 0..out_ch as usize {
                    let o = (f * raw_ch + c) * 3;
                    out.push(i16::from_le_bytes([data[o + 1], data[o + 2]]));
                }
            }
            out
        }
        (1, 32) => {
            let n = data.len() / 4;
            let frames = n / raw_ch;
            let mut out = Vec::with_capacity(frames * out_ch as usize);
            for f in 0..frames {
                for c in 0..out_ch as usize {
                    let o = (f * raw_ch + c) * 4;
                    let v = i32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
                    out.push((v >> 16) as i16);
                }
            }
            out
        }
        (3, 32) => {
            let n = data.len() / 4;
            let frames = n / raw_ch;
            let mut out = Vec::with_capacity(frames * out_ch as usize);
            for f in 0..frames {
                for c in 0..out_ch as usize {
                    let o = (f * raw_ch + c) * 4;
                    let fv = f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
                    out.push((fv.clamp(-1.0, 1.0) * 32767.0) as i16);
                }
            }
            out
        }
        (2, 4) => decode_ms_adpcm(data, raw_ch, block_align as usize, fmt_extra)?,
        (17, 4) => decode_ima_adpcm(data, raw_ch, block_align as usize)?,
        _ => return None,
    };

    let frames = samples.len() / out_ch as usize;
    if frames == 0 {
        return None;
    }
    let loop_start = smpl_loop
        .or(cue_loop)
        .filter(|&ls| (ls as usize) < frames);

    Some(DecodedClip {
        samples: samples.into_boxed_slice(),
        sample_rate,
        channels: out_ch,
        loop_start,
    })
}

/// Exact Microsoft 4-bit ADPCM decoder (`WAVE_FORMAT_ADPCM = 2`, used by 7 TF2/HL2 WAVs).
fn decode_ms_adpcm(
    data: &[u8],
    channels: usize,
    block_align: usize,
    fmt_extra: &[u8],
) -> Option<Vec<i16>> {
    if !(channels == 1 || channels == 2) || block_align < channels * 7 {
        return None;
    }
    const ADAPT: [i32; 16] = [
        230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230,
    ];
    let mut coeffs: Vec<(i32, i32)> = vec![
        (256, 0),
        (512, -256),
        (0, 0),
        (192, 64),
        (240, 0),
        (460, -208),
        (392, -232),
    ];
    if fmt_extra.len() >= 6 {
        let num_coef = rd_u16(fmt_extra, 4) as usize;
        if num_coef >= 7 && fmt_extra.len() >= 6 + num_coef * 4 {
            coeffs.clear();
            for i in 0..num_coef {
                let c1 = rd_i16(fmt_extra, 6 + i * 4) as i32;
                let c2 = rd_i16(fmt_extra, 8 + i * 4) as i32;
                coeffs.push((c1, c2));
            }
        }
    }

    let n_blocks = data.len() / block_align;
    let est_samples = n_blocks * (block_align * 2);
    let mut out = Vec::with_capacity(est_samples);

    for blk in data.chunks(block_align) {
        let hdr_len = channels * 7;
        if blk.len() < hdr_len {
            break;
        }
        let mut pred = [0usize; 2];
        let mut delta = [0i32; 2];
        let mut s1 = [0i32; 2];
        let mut s2 = [0i32; 2];
        for c in 0..channels {
            pred[c] = (blk[c] as usize).min(coeffs.len() - 1);
        }
        for c in 0..channels {
            delta[c] = rd_i16(blk, channels + c * 2) as i32;
        }
        for c in 0..channels {
            s1[c] = rd_i16(blk, channels * 3 + c * 2) as i32;
        }
        for c in 0..channels {
            s2[c] = rd_i16(blk, channels * 5 + c * 2) as i32;
        }
        for c in 0..channels {
            out.push(s2[c] as i16);
        }
        for c in 0..channels {
            out.push(s1[c] as i16);
        }

        let mut ch = 0usize;
        for &byte in &blk[hdr_len..] {
            for nib in [(byte >> 4) & 0x0F, byte & 0x0F] {
                let signed = if nib >= 8 { nib as i32 - 16 } else { nib as i32 };
                let (c1, c2) = coeffs[pred[ch]];
                let mut sample = ((s1[ch] * c1) + (s2[ch] * c2)) / 256 + signed * delta[ch];
                sample = sample.clamp(-32768, 32767);
                out.push(sample as i16);
                s2[ch] = s1[ch];
                s1[ch] = sample;
                delta[ch] = ((ADAPT[nib as usize] * delta[ch]) / 256).max(16);
                if channels == 2 {
                    ch ^= 1;
                }
            }
        }
    }
    Some(out)
}

/// Exact IMA / DVI 4-bit ADPCM decoder (`WAVE_FORMAT_DVI_ADPCM = 17`).
fn decode_ima_adpcm(data: &[u8], channels: usize, block_align: usize) -> Option<Vec<i16>> {
    if !(channels == 1 || channels == 2) || block_align < channels * 4 {
        return None;
    }
    const STEP_TABLE: [i32; 89] = [
        7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60,
        66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371,
        408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707,
        1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132,
        7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623,
        27086, 29794, 32767,
    ];
    const IDX_TABLE: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

    #[inline]
    fn step_nibble(nib: u8, pred: &mut i32, idx: &mut i32) -> i16 {
        let step = STEP_TABLE[*idx as usize];
        let mut diff = step >> 3;
        if (nib & 1) != 0 {
            diff += step >> 2;
        }
        if (nib & 2) != 0 {
            diff += step >> 1;
        }
        if (nib & 4) != 0 {
            diff += step;
        }
        if (nib & 8) != 0 {
            *pred -= diff;
        } else {
            *pred += diff;
        }
        *pred = (*pred).clamp(-32768, 32767);
        *idx = (*idx + IDX_TABLE[nib as usize]).clamp(0, 88);
        *pred as i16
    }

    let mut out = Vec::with_capacity(data.len() * 2);
    for blk in data.chunks(block_align) {
        if blk.len() < channels * 4 {
            break;
        }
        let mut pred = [0i32; 2];
        let mut idx = [0i32; 2];
        for c in 0..channels {
            pred[c] = rd_i16(blk, c * 4) as i32;
            idx[c] = (blk[c * 4 + 2] as i32).clamp(0, 88);
        }
        for c in 0..channels {
            out.push(pred[c] as i16);
        }
        let mut pos = channels * 4;
        if channels == 1 {
            while pos < blk.len() {
                let b = blk[pos];
                out.push(step_nibble(b & 0x0F, &mut pred[0], &mut idx[0]));
                out.push(step_nibble((b >> 4) & 0x0F, &mut pred[0], &mut idx[0]));
                pos += 1;
            }
        } else {
            while pos + 8 <= blk.len() {
                let mut left = [0i16; 8];
                let mut right = [0i16; 8];
                for i in 0..4 {
                    let b = blk[pos + i];
                    left[i * 2] = step_nibble(b & 0x0F, &mut pred[0], &mut idx[0]);
                    left[i * 2 + 1] = step_nibble((b >> 4) & 0x0F, &mut pred[0], &mut idx[0]);
                }
                for i in 0..4 {
                    let b = blk[pos + 4 + i];
                    right[i * 2] = step_nibble(b & 0x0F, &mut pred[1], &mut idx[1]);
                    right[i * 2 + 1] = step_nibble((b >> 4) & 0x0F, &mut pred[1], &mut idx[1]);
                }
                for i in 0..8 {
                    out.push(left[i]);
                    out.push(right[i]);
                }
                pos += 8;
            }
        }
    }
    Some(out)
}

// =============================================================================
// DYNAMIC `libmpg123.so.0` MP3 DECODER (ZERO CARGO CRATES, AVX2-ACCELERATED)
// =============================================================================

#[cfg(unix)]
mod mp3_dl {
    use super::*;

    const RTLD_LAZY: c_int = 1;
    const RTLD_LOCAL: c_int = 0;

    const MPG123_OK: c_int = 0;
    const MPG123_DONE: c_int = -12;
    const MPG123_NEW_FORMAT: c_int = -11;
    const MPG123_NEED_MORE: c_int = -10;
    const MPG123_ADD_FLAGS: c_int = 2;
    const MPG123_QUIET: c_long = 0x20;
    const MPG123_SKIP_ID3V2: c_long = 0x2000;
    const MPG123_ENC_SIGNED_16: c_int = 208;
    const MPG123_ENC_FLOAT_32: c_int = 512;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    struct Mpg123Lib {
        new: unsafe extern "C" fn(*const c_char, *mut c_int) -> *mut c_void,
        delete: unsafe extern "C" fn(*mut c_void),
        param: unsafe extern "C" fn(*mut c_void, c_int, c_long, c_double) -> c_int,
        open_feed: unsafe extern "C" fn(*mut c_void) -> c_int,
        close: unsafe extern "C" fn(*mut c_void) -> c_int,
        feed: unsafe extern "C" fn(*mut c_void, *const u8, usize) -> c_int,
        read: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, *mut usize) -> c_int,
        getformat: unsafe extern "C" fn(*mut c_void, *mut c_long, *mut c_int, *mut c_int) -> c_int,
    }
    // SAFETY: Function pointers loaded from a process-lifetime shared library handle.
    unsafe impl Send for Mpg123Lib {}
    unsafe impl Sync for Mpg123Lib {}

    fn load_lib() -> Option<&'static Mpg123Lib> {
        static LIB: OnceLock<Option<Mpg123Lib>> = OnceLock::new();
        LIB.get_or_init(|| unsafe {
            let names = [c"libmpg123.so.0", c"libmpg123.so"];
            let mut h = std::ptr::null_mut();
            for n in names {
                h = dlopen(n.as_ptr(), RTLD_LAZY | RTLD_LOCAL);
                if !h.is_null() {
                    break;
                }
            }
            if h.is_null() {
                return None;
            }
            macro_rules! sym {
                ($name:literal) => {{
                    let p = dlsym(h, concat!($name, "\0").as_ptr() as *const c_char);
                    if p.is_null() {
                        return None;
                    }
                    std::mem::transmute(p)
                }};
            }
            let init: unsafe extern "C" fn() -> c_int = sym!("mpg123_init");
            if init() != MPG123_OK {
                return None;
            }
            let param_ptr = {
                let p = dlsym(h, c"mpg123_param2".as_ptr());
                if !p.is_null() {
                    p
                } else {
                    dlsym(h, c"mpg123_param".as_ptr())
                }
            };
            if param_ptr.is_null() {
                return None;
            }
            Some(Mpg123Lib {
                new: sym!("mpg123_new"),
                delete: sym!("mpg123_delete"),
                param: std::mem::transmute(param_ptr),
                open_feed: sym!("mpg123_open_feed"),
                close: sym!("mpg123_close"),
                feed: sym!("mpg123_feed"),
                read: sym!("mpg123_read"),
                getformat: sym!("mpg123_getformat"),
            })
        })
        .as_ref()
    }

    struct TlDecoder {
        lib: &'static Mpg123Lib,
        mh: *mut c_void,
    }

    impl Drop for TlDecoder {
        fn drop(&mut self) {
            unsafe {
                (self.lib.delete)(self.mh);
            }
        }
    }

    thread_local! {
        static TL_MPG: std::cell::RefCell<Option<TlDecoder>> = const { std::cell::RefCell::new(None) };
    }

    pub fn decode_mp3(bytes: &[u8]) -> Option<DecodedClip> {
        let lib = load_lib()?;
        if bytes.len() < 4 {
            return None;
        }
        TL_MPG.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_none() {
                let mut err: c_int = 0;
                let mh = unsafe { (lib.new)(std::ptr::null(), &mut err) };
                if mh.is_null() || err != MPG123_OK {
                    return None;
                }
                unsafe {
                    (lib.param)(mh, MPG123_ADD_FLAGS, MPG123_QUIET | MPG123_SKIP_ID3V2, 0.0);
                }
                *slot = Some(TlDecoder { lib, mh });
            }
            let dec = slot.as_ref()?;
            let mh = dec.mh;

            unsafe {
                if (lib.open_feed)(mh) != MPG123_OK {
                    return None;
                }
                let feed_rc = (lib.feed)(mh, bytes.as_ptr(), bytes.len());
                if feed_rc != MPG123_OK && feed_rc != MPG123_NEW_FORMAT {
                    (lib.close)(mh);
                    return None;
                }

                let mut rate: c_long = 0;
                let mut chans: c_int = 0;
                let mut enc: c_int = 0;
                let mut out: Vec<i16> = Vec::with_capacity(bytes.len() * 4);
                let mut chunk = [0u8; 16384];
                let mut got_format = false;

                loop {
                    let mut done: usize = 0;
                    let rc = (lib.read)(mh, chunk.as_mut_ptr() as *mut c_void, chunk.len(), &mut done);
                    if rc == MPG123_NEW_FORMAT || (!got_format && done > 0) {
                        if (lib.getformat)(mh, &mut rate, &mut chans, &mut enc) == MPG123_OK {
                            got_format = true;
                        }
                    }
                    if done > 0 && got_format {
                        if enc == MPG123_ENC_SIGNED_16 {
                            let n = done / 2;
                            out.reserve(n);
                            for c in chunk[..n * 2].chunks_exact(2) {
                                out.push(i16::from_ne_bytes([c[0], c[1]]));
                            }
                        } else if enc == MPG123_ENC_FLOAT_32 {
                            let n = done / 4;
                            out.reserve(n);
                            for c in chunk[..n * 4].chunks_exact(4) {
                                let fv = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                                out.push((fv.clamp(-1.0, 1.0) * 32767.0) as i16);
                            }
                        }
                    }
                    match rc {
                        MPG123_OK | MPG123_NEW_FORMAT => {
                            if rc == MPG123_OK && done == 0 {
                                break;
                            }
                        }
                        MPG123_NEED_MORE | MPG123_DONE => break,
                        _ => break,
                    }
                }
                (lib.close)(mh);

                if !got_format || rate <= 0 || !(chans == 1 || chans == 2) || out.is_empty() {
                    return None;
                }
                Some(DecodedClip {
                    samples: out.into_boxed_slice(),
                    sample_rate: rate as u32,
                    channels: chans as u8,
                    loop_start: None,
                })
            }
        })
    }

    pub fn is_available() -> bool {
        load_lib().is_some()
    }
}

#[cfg(not(unix))]
mod mp3_dl {
    use super::DecodedClip;
    pub fn decode_mp3(_bytes: &[u8]) -> Option<DecodedClip> {
        None
    }
    pub fn is_available() -> bool {
        false
    }
}

pub fn decode_mp3(bytes: &[u8]) -> Option<DecodedClip> {
    mp3_dl::decode_mp3(bytes)
}

pub fn mp3_decoder_available() -> bool {
    mp3_dl::is_available()
}

/// Decode raw audio bytes (`.wav` or `.mp3`) into a compact `DecodedClip`.
pub fn decode_audio_bytes(vpk_path: &str, bytes: &[u8]) -> Option<DecodedClip> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        decode_wav(bytes)
    } else if vpk_path.ends_with(".mp3") {
        decode_mp3(bytes)
    } else if vpk_path.ends_with(".wav") {
        decode_wav(bytes)
    } else {
        decode_wav(bytes).or_else(|| decode_mp3(bytes))
    }
}

// =============================================================================
// NON-BLOCKING ASYNC DECODE POOL + MEMORY-BOUNDED LRU CACHE
// =============================================================================

const CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;
const CACHE_TARGET_BYTES: usize = 96 * 1024 * 1024;

struct DecodeReq {
    hash: u64,
    vpk_path: String,
    allow_custom: bool,
    store: SoundAssetStore,
}

struct DecodeResp {
    hash: u64,
    clip: Option<Arc<DecodedClip>>,
}

enum SlotState {
    InFlight,
    Missing,
    Ready {
        clip: Arc<DecodedClip>,
        last_use: u64,
    },
}

pub enum CacheLookup {
    Hit(Arc<DecodedClip>),
    Pending,
    Missing,
}

/// Main-thread owned LRU cache backed by 2 background decoder threads (ZERO mutex on lookup!).
pub struct SoundClipCache {
    req_tx: Sender<DecodeReq>,
    resp_rx: Receiver<DecodeResp>,
    entries: FxHashMap<u64, SlotState>,
    total_bytes: usize,
    use_clock: u64,
    in_flight: Arc<AtomicUsize>,
    _workers: Vec<std::thread::JoinHandle<()>>,
}

impl SoundClipCache {
    pub fn new() -> Self {
        let (req_tx, req_rx) = mpsc::channel::<DecodeReq>();
        let (resp_tx, resp_rx) = mpsc::channel::<DecodeResp>();
        let shared_rx = Arc::new(Mutex::new(req_rx));
        let in_flight = Arc::new(AtomicUsize::new(0));

        let mut workers = Vec::with_capacity(2);
        for wid in 0..2 {
            let rx = Arc::clone(&shared_rx);
            let tx = resp_tx.clone();
            let inflight = Arc::clone(&in_flight);
            if let Ok(h) = std::thread::Builder::new()
                .name(format!("demforge-snd-{wid}"))
                .spawn(move || {
                    let _g = crate::sched::restrict_worker_live();
                    loop {
                        let req = {
                            let Ok(guard) = rx.lock() else { break };
                            guard.recv()
                        };
                        let Ok(req) = req else { break };
                        let clip = req
                            .store
                            .read_sound(&req.vpk_path, req.allow_custom)
                            .and_then(|raw| decode_audio_bytes(&req.vpk_path, &raw))
                            .map(Arc::new);
                        inflight.fetch_sub(1, Ordering::Relaxed);
                        if tx.send(DecodeResp { hash: req.hash, clip }).is_err() {
                            break;
                        }
                    }
                })
            {
                workers.push(h);
            }
        }

        Self {
            req_tx,
            resp_rx,
            entries: FxHashMap::default(),
            total_bytes: 0,
            use_clock: 1,
            in_flight,
            _workers: workers,
        }
    }

    /// Drain completed background decodes into the main-thread map (call once per frame).
    pub fn poll_completed(&mut self) {
        let mut inserted_any = false;
        while let Ok(resp) = self.resp_rx.try_recv() {
            match resp.clip {
                Some(clip) => {
                    let sz = clip.byte_size();
                    self.use_clock = self.use_clock.wrapping_add(1);
                    if let Some(SlotState::Ready { clip: old, .. }) = self.entries.insert(
                        resp.hash,
                        SlotState::Ready {
                            clip,
                            last_use: self.use_clock,
                        },
                    ) {
                        self.total_bytes = self.total_bytes.saturating_sub(old.byte_size());
                    }
                    self.total_bytes += sz;
                    inserted_any = true;
                }
                None => {
                    self.entries.insert(resp.hash, SlotState::Missing);
                }
            }
        }
        if inserted_any && self.total_bytes > CACHE_MAX_BYTES {
            self.evict_lru();
        }
    }

    fn evict_lru(&mut self) {
        let mut ready: Vec<(u64, u64, usize)> = self
            .entries
            .iter()
            .filter_map(|(&h, st)| match st {
                SlotState::Ready { clip, last_use } => Some((h, *last_use, clip.byte_size())),
                _ => None,
            })
            .collect();
        ready.sort_unstable_by_key(|&(_, last_use, _)| last_use);
        for (h, _, sz) in ready {
            if self.total_bytes <= CACHE_TARGET_BYTES {
                break;
            }
            self.entries.remove(&h);
            self.total_bytes = self.total_bytes.saturating_sub(sz);
        }
    }

    /// Non-blocking cache lookup; on miss, immediately queues an async decode!
    #[inline]
    pub fn get_or_prefetch(
        &mut self,
        hash: u64,
        vpk_path: &str,
        allow_custom: bool,
        store: &SoundAssetStore,
    ) -> CacheLookup {
        let key = if allow_custom { hash } else { hash ^ 0xA5A5_5A5A_1234_5678 };
        if let Some(slot) = self.entries.get_mut(&key) {
            return match slot {
                SlotState::Ready { clip, last_use } => {
                    self.use_clock = self.use_clock.wrapping_add(1);
                    *last_use = self.use_clock;
                    CacheLookup::Hit(Arc::clone(clip))
                }
                SlotState::InFlight => CacheLookup::Pending,
                SlotState::Missing => CacheLookup::Missing,
            };
        }
        self.queue_decode(key, vpk_path, allow_custom, store);
        CacheLookup::Pending
    }

    /// Queue background decode if not already cached or in flight.
    #[inline]
    pub fn prefetch(
        &mut self,
        hash: u64,
        vpk_path: &str,
        allow_custom: bool,
        store: &SoundAssetStore,
    ) {
        let key = if allow_custom { hash } else { hash ^ 0xA5A5_5A5A_1234_5678 };
        if self.entries.contains_key(&key) {
            return;
        }
        // Bound queue depth so fast timeline scrubbing doesn't backlog thousands of stale clips!
        if self.in_flight.load(Ordering::Relaxed) >= 96 {
            return;
        }
        self.queue_decode(key, vpk_path, allow_custom, store);
    }

    fn queue_decode(
        &mut self,
        key: u64,
        vpk_path: &str,
        allow_custom: bool,
        store: &SoundAssetStore,
    ) {
        self.entries.insert(key, SlotState::InFlight);
        self.in_flight.fetch_add(1, Ordering::Relaxed);
        let _ = self.req_tx.send(DecodeReq {
            hash: key,
            vpk_path: vpk_path.to_string(),
            allow_custom,
            store: store.clone(),
        });
    }

    /// Clear Missing flags when the BSP pakfile changes (a map change may supply new packed sounds!).
    pub fn clear_missing(&mut self) {
        self.entries
            .retain(|_, st| !matches!(st, SlotState::Missing));
    }

    #[inline]
    pub fn cached_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub fn cached_count(&self) -> usize {
        self.entries
            .values()
            .filter(|s| matches!(s, SlotState::Ready { .. }))
            .count()
    }
}

/// Small bounded queue of recently-missed sound triggers waiting briefly (<=120ms) for first-time
/// async decode completion so cold-start sounds still play crisply if lookahead wasn't ready yet.
pub struct PendingTriggerQueue<T> {
    q: VecDeque<(std::time::Instant, u64, T)>,
}

impl<T> PendingTriggerQueue<T> {
    pub fn new() -> Self {
        Self {
            q: VecDeque::with_capacity(32),
        }
    }

    pub fn push(&mut self, hash: u64, payload: T) {
        if self.q.len() >= 32 {
            self.q.pop_front();
        }
        self.q.push_back((std::time::Instant::now(), hash, payload));
    }

    pub fn clear(&mut self) {
        self.q.clear();
    }

    pub fn drain_ready<F>(&mut self, mut try_fire: F)
    where
        F: FnMut(u64, &T) -> Option<bool>,
    {
        let now = std::time::Instant::now();
        let mut remaining = self.q.len();
        while remaining > 0 {
            remaining -= 1;
            let Some((ts, hash, item)) = self.q.pop_front() else {
                break;
            };
            if now.duration_since(ts).as_millis() > 140 {
                continue; // too stale, drop cleanly
            }
            match try_fire(hash, &item) {
                Some(_) => {} // fired or missing -> consumed
                None => self.q.push_back((ts, hash, item)), // still decoding
            }
        }
    }
}
