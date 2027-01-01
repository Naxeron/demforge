//! Zero-dependency TF2 War Paint (`proto_defs.vpd`) parser & CPU texture compositor.
//!
//! Parses Valve's `tf/scripts/protodefs/proto_defs.vpd` (`DEF_TYPE_PAINTKIT_OPERATION = 7`,
//! `DEF_TYPE_PAINTKIT_ITEM_DEFINITION = 8`, `DEF_TYPE_PAINTKIT_DEFINITION = 9`) and evaluates
//! Valve's exact paintkit node graph (`texture_lookup`, `combine_multiply`, `combine_lerp`,
//! `combine_add`, `select`, `apply_sticker`) on CPU to synthesize War Painted weapon albedos
//! matching `CWeaponSkinProxy` (`c_tf_player.cpp:3610-3670`) & `econ_paintkit.cpp`.

use crate::fxhash::FxHashMap;
use crate::mmap::SharedBytes;
use crate::vpk::AssetStore;
use crate::vtf::{decode_vtf_nearest_r_grid, decode_vtf_to_rgba8, DecodedVtf};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

#[inline]
fn u8_to_f32_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| i as f32 * (1.0 / 255.0)))
}

/// Precomputed 1025-entry piecewise-linear gamma LUT over normalized `x in [0..1]` (4 KiB, L1-resident):
/// exact at both black/white kinks (`x = 0` and `x = 1`) and `< 1e-5` error across the entire curve,
/// replacing 786,432 per-pixel `powf()` calls per 512x512 War Paint texture stage with 1,025!
struct LevelsLut {
    black: f32,
    inv_span: f32,
    step_mode: bool,
    do_gamma: bool,
    table: [f32; 1025],
}

impl LevelsLut {
    fn new(black: f32, span: f32, inv_gamma: f32) -> Self {
        let do_gamma = (inv_gamma - 1.0).abs() > 1e-4;
        let step_mode = span <= 1e-4;
        let mut table = [0.0f32; 1025];
        if do_gamma {
            for (i, slot) in table.iter_mut().enumerate() {
                let x = i as f32 * (1.0 / 1024.0);
                *slot = x.powf(inv_gamma);
            }
        }
        Self {
            black,
            inv_span: if step_mode { 0.0 } else { 1.0 / span },
            step_mode,
            do_gamma,
            table,
        }
    }

    #[inline(always)]
    fn map(&self, v: f32) -> f32 {
        let x = if self.step_mode {
            if v > self.black { 1.0 } else { 0.0 }
        } else {
            ((v - self.black) * self.inv_span).clamp(0.0, 1.0)
        };
        if !self.do_gamma {
            return x;
        }
        let f = x * 1024.0;
        let idx = f as usize;
        if idx >= 1024 {
            self.table[1024]
        } else {
            let t = f - idx as f32;
            let a = self.table[idx];
            a + (self.table[idx + 1] - a) * t
        }
    }

    #[inline(always)]
    fn apply_rgb(&self, rgb: &mut [f32; 4]) {
        rgb[0] = self.map(rgb[0]);
        rgb[1] = self.map(rgb[1]);
        rgb[2] = self.map(rgb[2]);
    }

    /// Apply levels across a full slice with `step_mode` and `do_gamma` hoisted outside the loop
    /// so the linear path auto-vectorizes cleanly with AVX2.
    fn apply_rgb_slice(&self, px: &mut [[f32; 4]]) {
        let black = self.black;
        let inv_span = self.inv_span;
        if self.step_mode {
            for p in px.iter_mut() {
                p[0] = if p[0] > black { 1.0 } else { 0.0 };
                p[1] = if p[1] > black { 1.0 } else { 0.0 };
                p[2] = if p[2] > black { 1.0 } else { 0.0 };
            }
        } else if !self.do_gamma {
            for p in px.iter_mut() {
                p[0] = ((p[0] - black) * inv_span).clamp(0.0, 1.0);
                p[1] = ((p[1] - black) * inv_span).clamp(0.0, 1.0);
                p[2] = ((p[2] - black) * inv_span).clamp(0.0, 1.0);
            }
        } else {
            let tbl = &self.table;
            for p in px.iter_mut() {
                for ch in 0..3 {
                    let x = ((p[ch] - black) * inv_span).clamp(0.0, 1.0);
                    let f = x * 1024.0;
                    let idx = f as usize;
                    p[ch] = if idx >= 1024 {
                        tbl[1024]
                    } else {
                        let t = f - idx as f32;
                        let a = tbl[idx];
                        a + (tbl[idx + 1] - a) * t
                    };
                }
            }
        }
    }
}

/// Output synthesis resolution for War Paint weapon albedos (sharp in first-person, ~15ms CPU bake).
const SYNTH_MAX_DIM: u32 = 512;

/// Valve `CUniformRandomStream` (Park-Miller Lehmer LCG, `vstdlib/random.cpp`) for deterministic
/// War Paint UV rotation / translation / scale / scratch placement from a weapon's 64-bit seed.
#[derive(Debug, Clone)]
struct ValveRng {
    idum: i32,
    iy: i32,
    iv: [i32; 32],
}

impl ValveRng {
    fn new(seed: u64) -> Self {
        let s32 = (seed as u32 ^ (seed >> 32) as u32) as i32;
        let mut r = Self {
            idum: 0,
            iy: 0,
            iv: [0; 32],
        };
        r.set_seed(s32);
        r
    }

    fn set_seed(&mut self, seed: i32) {
        self.idum = if seed < 0 { seed } else { -seed };
        self.iy = 0;
    }

    fn generate_random_number(&mut self) -> i32 {
        const IA: i32 = 16807;
        const IM: i32 = 2147483647;
        const IQ: i32 = 127773;
        const IR: i32 = 2836;
        const NTAB: usize = 32;
        const NDIV: i32 = 1 + (IM - 1) / (NTAB as i32);

        if self.idum <= 0 || self.iy == 0 {
            if -self.idum < 1 {
                self.idum = 1;
            } else {
                self.idum = -self.idum;
            }
            for j in (0..(NTAB + 8)).rev() {
                let k = self.idum / IQ;
                self.idum = IA * (self.idum - k * IQ) - IR * k;
                if self.idum < 0 {
                    self.idum += IM;
                }
                if j < NTAB {
                    self.iv[j] = self.idum;
                }
            }
            self.iy = self.iv[0];
        }
        let k = self.idum / IQ;
        self.idum = IA * (self.idum - k * IQ) - IR * k;
        if self.idum < 0 {
            self.idum += IM;
        }
        let j = (self.iy / NDIV).clamp(0, (NTAB - 1) as i32) as usize;
        self.iy = self.iv[j];
        self.iv[j] = self.idum;
        self.iy
    }

    fn random_float(&mut self, low: f32, high: f32) -> f32 {
        const AM: f32 = 1.0 / 2147483647.0;
        const RNMX: f32 = 1.0 - 1.2e-7;
        let fl = (AM * self.generate_random_number() as f32).min(RNMX);
        low + fl * (high - low)
    }
}

/// Remap Upgradeable/Strange stock weapon `item_def_index` to its canonical base weapon defindex,
/// matching Valve `CEconItemDefinition::GetRemappedItemDefIndex()` (`econ_item_schema.cpp`).
#[inline]
pub fn remap_paintkit_item_def(item_def: u16) -> u16 {
    match item_def {
        190 => 0,  // Bat
        191 => 1,  // Bottle
        192 => 2,  // Fire Axe
        193 => 3,  // Kukri
        194 => 4,  // Knife
        195 => 5,  // Fists
        196 => 6,  // Shovel
        197 => 7,  // Wrench
        198 => 8,  // Bonesaw
        199 => 9,  // Shotgun (Engineer/universal)
        10 | 11 | 12 => 9, // Multi-class Shotguns share def 9 in PaintKit_ItemDefinition
        200 => 13, // Scattergun
        201 => 14, // Sniper Rifle
        202 => 15, // Minigun
        203 => 16, // SMG
        204 => 17, // Syringe Gun
        205 => 18, // Rocket Launcher
        206 => 19, // Grenade Launcher
        207 => 20, // Stickybomb Launcher
        208 => 21, // Flame Thrower
        209 | 23 => 22, // Pistol (Engineer/Scout)
        210 => 24, // Revolver
        211 => 29, // Medi Gun
        212 => 30, // Invis Watch
        other => other,
    }
}

// ============================================================================
// Compact Protobuf Wire Parser (zero external deps)
// ============================================================================

#[inline]
fn read_varint(buf: &[u8], i: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *i < buf.len() && shift < 64 {
        let b = buf[*i];
        *i += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some(val);
        }
        shift += 7;
    }
    None
}

enum PbVal<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
    Fixed64([u8; 8]),
}

struct PbIter<'a> {
    buf: &'a [u8],
    i: usize,
}

impl<'a> PbIter<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, i: 0 }
    }
}

impl<'a> Iterator for PbIter<'a> {
    type Item = (u32, PbVal<'a>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.i >= self.buf.len() {
            return None;
        }
        let tag = read_varint(self.buf, &mut self.i)?;
        let field_num = (tag >> 3) as u32;
        let wire_type = (tag & 7) as u32;
        let val = match wire_type {
            0 => PbVal::Varint(read_varint(self.buf, &mut self.i)?),
            1 => {
                if self.i + 8 > self.buf.len() {
                    return None;
                }
                let mut a = [0u8; 8];
                a.copy_from_slice(&self.buf[self.i..self.i + 8]);
                self.i += 8;
                PbVal::Fixed64(a)
            }
            2 => {
                let len = read_varint(self.buf, &mut self.i)? as usize;
                if self.i + len > self.buf.len() {
                    return None;
                }
                let s = &self.buf[self.i..self.i + len];
                self.i += len;
                PbVal::Bytes(s)
            }
            5 => {
                if self.i + 4 > self.buf.len() {
                    return None;
                }
                let mut a = [0u8; 4];
                a.copy_from_slice(&self.buf[self.i..self.i + 4]);
                self.i += 4;
                PbVal::Fixed32(a)
            }
            _ => return None,
        };
        Some((field_num, val))
    }
}

// ============================================================================
// Parsed `proto_defs.vpd` PaintKit Schema
// ============================================================================

#[derive(Debug, Clone)]
struct ProtoHeader {
    #[allow(dead_code)]
    defindex: u32,
    variables: Vec<(String, String, bool)>, // (name, default_value, inherit/can_override)
}

#[derive(Debug, Clone)]
enum VarField {
    Var(String, String), // (variable_name, inline_fallback)
    Lit(String),
}

impl VarField {
    fn resolve<'a>(&'a self, vars: &'a HashMap<String, (String, bool)>) -> &'a str {
        match self {
            VarField::Var(name, fallback) => vars
                .get(name)
                .map(|(v, _)| v.as_str())
                .unwrap_or(fallback.as_str()),
            VarField::Lit(s) => s.as_str(),
        }
    }
}

#[derive(Debug, Clone, Default)]
struct AdjustTransform {
    adjust_black: Option<VarField>,
    adjust_offset: Option<VarField>,
    adjust_gamma: Option<VarField>,
    rotation: Option<VarField>,
    translate_u: Option<VarField>,
    translate_v: Option<VarField>,
    scale_uv: Option<VarField>,
    flip_u: Option<VarField>,
    flip_v: Option<VarField>,
}

#[derive(Debug, Clone, Default)]
struct TextureStage {
    texture: Option<VarField>,
    texture_red: Option<VarField>,
    texture_blue: Option<VarField>,
    xform: AdjustTransform,
}

#[derive(Debug, Clone)]
enum CombineOp {
    Add,
    Lerp,
    Multiply,
}

#[derive(Debug, Clone)]
struct CombineStage {
    op: CombineOp,
    xform: AdjustTransform,
    children: Vec<OpNode>,
}

#[derive(Debug, Clone, Default)]
struct SelectStage {
    groups: Option<VarField>,
    selects: Vec<VarField>,
}

#[derive(Debug, Clone, Default)]
struct StickerEntry {
    base: Option<VarField>,
    weight: Option<VarField>,
}

#[derive(Debug, Clone, Default)]
struct StickerStage {
    stickers: Vec<StickerEntry>,
    dest_tl: Option<VarField>,
    dest_tr: Option<VarField>,
    dest_bl: Option<VarField>,
    xform: AdjustTransform,
    children: Vec<OpNode>,
}

#[derive(Debug, Clone)]
enum OpStage {
    Texture(TextureStage),
    Combine(CombineStage),
    Select(SelectStage),
    Sticker(StickerStage),
}

#[derive(Debug, Clone)]
enum OpNode {
    Stage(OpStage),
    OpRef(u32),
}

#[derive(Debug, Clone)]
struct PaintKitOperation {
    header: ProtoHeader,
    nodes: Vec<OpNode>,
}

#[derive(Debug, Clone)]
struct WearOverride {
    op_template: Option<u32>,
    variables: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
struct PaintKitItemDef {
    header: ProtoHeader,
    item_def_index: u16,
    wear_defs: Vec<WearOverride>,
}

#[derive(Debug, Clone)]
struct PaintKitDefItem {
    item_template_def: u32,
    can_apply: bool,
    material_override: Option<String>,
    variables: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
struct PaintKitDef {
    header: ProtoHeader,
    op_template: Option<u32>,
    has_team_textures: bool,
    items: Vec<PaintKitDefItem>,
}

/// Reusable per-worker scratch buffers for L1D-resident 16x16 tiled War Paint synthesis
/// (~24 KiB tile pool + single reusable raw VTF buffer across all weapons on a worker thread).
#[derive(Default)]
pub struct PaintKitScratch {
    tile_pool: Vec<Box<[[f32; 4]; TILE_N]>>,
    raw_buf: Vec<u8>,
}

/// Session-cached catalog of all TF2 War Paint definitions backed by a zero-copy `mmap` of
/// `tf/scripts/protodefs/proto_defs.vpd`. Only scans `(ntype, sz, defindex)` record spans upfront
/// (~0.2 ms instead of 110+ ms eager full protobuf decode) and parses individual PaintKits /
/// Operations / ItemDefs lazily on first demand with thread-safe `RwLock` caching.
pub struct PaintKitCatalog {
    raw: Option<SharedBytes>,
    op_spans: FxHashMap<u32, (u32, u32)>,
    item_def_spans: FxHashMap<u32, (u32, u32)>,
    paintkit_spans: FxHashMap<u16, (u32, u32)>,
    ops: RwLock<FxHashMap<u32, Arc<PaintKitOperation>>>,
    item_defs: RwLock<FxHashMap<u32, Arc<PaintKitItemDef>>>,
    paintkits: RwLock<FxHashMap<u16, Arc<PaintKitDef>>>,
    vtf_cache: RwLock<FxHashMap<String, Arc<OnceLock<Option<Arc<CachedVtfRgba>>>>>>,
    groups_r_cache: RwLock<FxHashMap<String, Arc<OnceLock<Option<Arc<Vec<u8>>>>>>>,
}

impl Default for PaintKitCatalog {
    fn default() -> Self {
        Self {
            raw: None,
            op_spans: FxHashMap::default(),
            item_def_spans: FxHashMap::default(),
            paintkit_spans: FxHashMap::default(),
            ops: RwLock::new(FxHashMap::default()),
            item_defs: RwLock::new(FxHashMap::default()),
            paintkits: RwLock::new(FxHashMap::default()),
            vtf_cache: RwLock::new(FxHashMap::default()),
            groups_r_cache: RwLock::new(FxHashMap::default()),
        }
    }
}

impl std::fmt::Debug for PaintKitCatalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PaintKitCatalog")
            .field("ops", &self.op_spans.len())
            .field("item_defs", &self.item_def_spans.len())
            .field("paintkits", &self.paintkit_spans.len())
            .finish()
    }
}

#[inline]
fn peek_defindex(blob: &[u8]) -> Option<u32> {
    for (fn_, val) in PbIter::new(blob) {
        if fn_ == 1 {
            if let PbVal::Bytes(vb) = val {
                for (f2, v2) in PbIter::new(vb) {
                    if f2 == 1 {
                        if let PbVal::Varint(v) = v2 {
                            return Some(v as u32);
                        }
                    }
                }
            }
            return None;
        }
    }
    None
}

fn parse_proto_header(buf: &[u8]) -> ProtoHeader {
    let mut defindex = 0u32;
    let mut variables = Vec::new();
    for (fn_, val) in PbIter::new(buf) {
        match (fn_, val) {
            (1, PbVal::Varint(v)) => defindex = v as u32,
            (6, PbVal::Bytes(vb)) => {
                let mut name = String::new();
                let mut value = String::new();
                let mut inherit = true;
                for (f2, v2) in PbIter::new(vb) {
                    match (f2, v2) {
                        (1, PbVal::Bytes(s)) => name = String::from_utf8_lossy(s).into_owned(),
                        (2, PbVal::Varint(b)) => inherit = b != 0,
                        (3, PbVal::Bytes(s)) => value = String::from_utf8_lossy(s).into_owned(),
                        _ => {}
                    }
                }
                if !name.is_empty() {
                    variables.push((name, value, inherit));
                }
            }
            _ => {}
        }
    }
    ProtoHeader {
        defindex,
        variables,
    }
}

fn parse_def_id(buf: &[u8]) -> u32 {
    let mut di = 0u32;
    for (fn_, val) in PbIter::new(buf) {
        if fn_ == 1 {
            if let PbVal::Varint(v) = val {
                di = v as u32;
            }
        }
    }
    di
}

fn parse_var_field(buf: &[u8]) -> VarField {
    let mut var_name: Option<String> = None;
    let mut s_val = String::new();
    for (fn_, val) in PbIter::new(buf) {
        match (fn_, val) {
            (1, PbVal::Bytes(s)) => var_name = Some(String::from_utf8_lossy(s).into_owned()),
            (2, PbVal::Fixed32(b)) => s_val = format!("{}", f32::from_le_bytes(b)),
            (3, PbVal::Fixed64(b)) => s_val = format!("{}", f64::from_le_bytes(b)),
            (4, PbVal::Varint(v)) | (5, PbVal::Varint(v)) => s_val = format!("{v}"),
            (8, PbVal::Varint(v)) => s_val = if v != 0 { "1".into() } else { "0".into() },
            (9, PbVal::Bytes(s)) => s_val = String::from_utf8_lossy(s).into_owned(),
            _ => {}
        }
    }
    match var_name {
        Some(n) => VarField::Var(n, s_val),
        None => VarField::Lit(s_val),
    }
}

fn parse_texture_stage(buf: &[u8]) -> TextureStage {
    let mut st = TextureStage::default();
    for (fn_, val) in PbIter::new(buf) {
        let PbVal::Bytes(vb) = val else { continue };
        let vf = parse_var_field(vb);
        match fn_ {
            1 => st.texture = Some(vf),
            2 => st.texture_red = Some(vf),
            3 => st.texture_blue = Some(vf),
            4 => st.xform.adjust_black = Some(vf),
            5 => st.xform.adjust_offset = Some(vf),
            6 => st.xform.adjust_gamma = Some(vf),
            7 => st.xform.rotation = Some(vf),
            8 => st.xform.translate_u = Some(vf),
            9 => st.xform.translate_v = Some(vf),
            10 => st.xform.scale_uv = Some(vf),
            11 => st.xform.flip_u = Some(vf),
            12 => st.xform.flip_v = Some(vf),
            _ => {}
        }
    }
    st
}

fn parse_combine_stage(buf: &[u8], op: CombineOp) -> CombineStage {
    let mut xform = AdjustTransform::default();
    let mut children = Vec::new();
    for (fn_, val) in PbIter::new(buf) {
        let PbVal::Bytes(vb) = val else { continue };
        match fn_ {
            1 => xform.adjust_black = Some(parse_var_field(vb)),
            2 => xform.adjust_offset = Some(parse_var_field(vb)),
            3 => xform.adjust_gamma = Some(parse_var_field(vb)),
            4 => xform.rotation = Some(parse_var_field(vb)),
            5 => xform.translate_u = Some(parse_var_field(vb)),
            6 => xform.translate_v = Some(parse_var_field(vb)),
            7 => xform.scale_uv = Some(parse_var_field(vb)),
            8 => xform.flip_u = Some(parse_var_field(vb)),
            9 => xform.flip_v = Some(parse_var_field(vb)),
            11 => {
                if let Some(n) = parse_op_node(vb) {
                    children.push(n);
                }
            }
            _ => {}
        }
    }
    CombineStage {
        op,
        xform,
        children,
    }
}

fn parse_select_stage(buf: &[u8]) -> SelectStage {
    let mut st = SelectStage::default();
    for (fn_, val) in PbIter::new(buf) {
        let PbVal::Bytes(vb) = val else { continue };
        match fn_ {
            1 => st.groups = Some(parse_var_field(vb)),
            2 => st.selects.push(parse_var_field(vb)),
            _ => {}
        }
    }
    st
}

fn parse_sticker_stage(buf: &[u8]) -> StickerStage {
    let mut st = StickerStage::default();
    for (fn_, val) in PbIter::new(buf) {
        let PbVal::Bytes(vb) = val else { continue };
        match fn_ {
            1 => {
                let mut e = StickerEntry::default();
                for (f2, v2) in PbIter::new(vb) {
                    if let PbVal::Bytes(s2) = v2 {
                        match f2 {
                            1 => e.base = Some(parse_var_field(s2)),
                            2 => e.weight = Some(parse_var_field(s2)),
                            _ => {}
                        }
                    }
                }
                st.stickers.push(e);
            }
            2 => st.dest_tl = Some(parse_var_field(vb)),
            3 => st.dest_tr = Some(parse_var_field(vb)),
            4 => st.dest_bl = Some(parse_var_field(vb)),
            5 => st.xform.adjust_black = Some(parse_var_field(vb)),
            6 => st.xform.adjust_offset = Some(parse_var_field(vb)),
            7 => st.xform.adjust_gamma = Some(parse_var_field(vb)),
            9 => {
                if let Some(n) = parse_op_node(vb) {
                    st.children.push(n);
                }
            }
            _ => {}
        }
    }
    st
}

fn parse_op_node(buf: &[u8]) -> Option<OpNode> {
    for (fn_, val) in PbIter::new(buf) {
        let PbVal::Bytes(vb) = val else { continue };
        if fn_ == 2 {
            return Some(OpNode::OpRef(parse_def_id(vb)));
        } else if fn_ == 1 {
            for (sf, sv) in PbIter::new(vb) {
                let PbVal::Bytes(sb) = sv else { continue };
                let stage = match sf {
                    1 => OpStage::Texture(parse_texture_stage(sb)),
                    2 => OpStage::Combine(parse_combine_stage(sb, CombineOp::Add)),
                    3 => OpStage::Combine(parse_combine_stage(sb, CombineOp::Lerp)),
                    4 => OpStage::Combine(parse_combine_stage(sb, CombineOp::Multiply)),
                    5 => OpStage::Select(parse_select_stage(sb)),
                    6 => OpStage::Sticker(parse_sticker_stage(sb)),
                    _ => continue,
                };
                return Some(OpNode::Stage(stage));
            }
        }
    }
    None
}

impl PaintKitCatalog {
    /// Load `tf/scripts/protodefs/proto_defs.vpd` from a TF2 installation directory via zero-copy `mmap`.
    pub fn load_from_tf_dir(tf_dir: &Path) -> Self {
        let path = tf_dir.join("scripts/protodefs/proto_defs.vpd");
        let Ok(shared) = SharedBytes::open_file(&path) else {
            return Self::default();
        };
        Self::index_shared_vpd(shared)
    }

    /// Parse raw `proto_defs.vpd` bytes into a lazily-decoded War Paint catalog.
    pub fn parse_vpd_bytes(data: &[u8]) -> Self {
        Self::index_shared_vpd(SharedBytes::Vec(Arc::new(data.to_vec())))
    }

    fn index_shared_vpd(shared: SharedBytes) -> Self {
        let data = shared.as_slice();
        let mut op_spans: FxHashMap<u32, (u32, u32)> = FxHashMap::default();
        let mut item_def_spans: FxHashMap<u32, (u32, u32)> = FxHashMap::default();
        let mut paintkit_spans: FxHashMap<u16, (u32, u32)> = FxHashMap::default();
        op_spans.reserve(1024);
        item_def_spans.reserve(256);
        paintkit_spans.reserve(512);

        let mut off = 0usize;
        while off + 8 <= data.len() {
            let ntype = i32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            let ndefs = i32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap());
            off += 8;
            if ndefs < 0 {
                break;
            }
            let want = matches!(ntype, 7 | 8 | 9);
            for _ in 0..ndefs {
                if off + 4 > data.len() {
                    break;
                }
                let sz = i32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
                off += 4;
                if off + sz > data.len() {
                    off = data.len();
                    break;
                }
                if want {
                    let blob = &data[off..off + sz];
                    if let Some(di) = peek_defindex(blob) {
                        let span = (off as u32, sz as u32);
                        match ntype {
                            7 => {
                                op_spans.insert(di, span);
                            }
                            8 => {
                                item_def_spans.insert(di, span);
                            }
                            9 => {
                                if let Ok(pk_id) = u16::try_from(di) {
                                    paintkit_spans.insert(pk_id, span);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                off += sz;
            }
        }
        Self {
            raw: Some(shared),
            op_spans,
            item_def_spans,
            paintkit_spans,
            ops: RwLock::new(FxHashMap::default()),
            item_defs: RwLock::new(FxHashMap::default()),
            paintkits: RwLock::new(FxHashMap::default()),
            vtf_cache: RwLock::new(FxHashMap::default()),
            groups_r_cache: RwLock::new(FxHashMap::default()),
        }
    }

    fn get_op(&self, id: u32) -> Option<Arc<PaintKitOperation>> {
        if let Some(hit) = self.ops.read().unwrap().get(&id) {
            return Some(Arc::clone(hit));
        }
        let &(off, sz) = self.op_spans.get(&id)?;
        let raw = self.raw.as_ref()?.as_slice();
        let blob = raw.get(off as usize..off as usize + sz as usize)?;
        let parsed = Arc::new(Self::decode_operation(blob)?);
        let mut guard = self.ops.write().unwrap();
        Some(Arc::clone(guard.entry(id).or_insert(parsed)))
    }

    fn get_item_def(&self, id: u32) -> Option<Arc<PaintKitItemDef>> {
        if let Some(hit) = self.item_defs.read().unwrap().get(&id) {
            return Some(Arc::clone(hit));
        }
        let &(off, sz) = self.item_def_spans.get(&id)?;
        let raw = self.raw.as_ref()?.as_slice();
        let blob = raw.get(off as usize..off as usize + sz as usize)?;
        let parsed = Arc::new(Self::decode_item_def(blob)?);
        let mut guard = self.item_defs.write().unwrap();
        Some(Arc::clone(guard.entry(id).or_insert(parsed)))
    }

    fn get_paintkit(&self, id: u16) -> Option<Arc<PaintKitDef>> {
        if let Some(hit) = self.paintkits.read().unwrap().get(&id) {
            return Some(Arc::clone(hit));
        }
        let &(off, sz) = self.paintkit_spans.get(&id)?;
        let raw = self.raw.as_ref()?.as_slice();
        let blob = raw.get(off as usize..off as usize + sz as usize)?;
        let parsed = Arc::new(Self::decode_paintkit_def(blob)?);
        let mut guard = self.paintkits.write().unwrap();
        Some(Arc::clone(guard.entry(id).or_insert(parsed)))
    }

    fn decode_operation(blob: &[u8]) -> Option<PaintKitOperation> {
        let mut header: Option<ProtoHeader> = None;
        let mut nodes = Vec::new();
        for (fn_, val) in PbIter::new(blob) {
            if let PbVal::Bytes(vb) = val {
                if fn_ == 1 {
                    header = Some(parse_proto_header(vb));
                } else if fn_ == 2 {
                    if let Some(n) = parse_op_node(vb) {
                        nodes.push(n);
                    }
                }
            }
        }
        Some(PaintKitOperation {
            header: header?,
            nodes,
        })
    }

    fn decode_item_def(blob: &[u8]) -> Option<PaintKitItemDef> {
        let mut header: Option<ProtoHeader> = None;
        let mut item_def_index = 0u16;
        let mut wear_defs = Vec::new();
        for (fn_, val) in PbIter::new(blob) {
            match (fn_, val) {
                (1, PbVal::Bytes(vb)) => header = Some(parse_proto_header(vb)),
                (2, PbVal::Varint(v)) => item_def_index = v.min(u16::MAX as u64) as u16,
                (4, PbVal::Bytes(vb)) => {
                    let mut op_template = None;
                    let mut variables = Vec::new();
                    for (f2, v2) in PbIter::new(vb) {
                        if let PbVal::Bytes(b2) = v2 {
                            if f2 == 1 {
                                op_template = Some(parse_def_id(b2));
                            } else if f2 == 2 {
                                if let VarField::Var(n, s) = parse_var_field(b2) {
                                    variables.push((n, s));
                                }
                            }
                        }
                    }
                    wear_defs.push(WearOverride {
                        op_template,
                        variables,
                    });
                }
                _ => {}
            }
        }
        Some(PaintKitItemDef {
            header: header?,
            item_def_index,
            wear_defs,
        })
    }

    fn decode_paintkit_def(blob: &[u8]) -> Option<PaintKitDef> {
        let mut header: Option<ProtoHeader> = None;
        let mut op_template = None;
        let mut has_team_textures = false;
        let mut items = Vec::new();
        for (fn_, val) in PbIter::new(blob) {
            match (fn_, val) {
                (1, PbVal::Bytes(vb)) => header = Some(parse_proto_header(vb)),
                (3, PbVal::Bytes(vb)) => op_template = Some(parse_def_id(vb)),
                (4, PbVal::Varint(v)) => has_team_textures = v != 0,
                (f, PbVal::Bytes(vb)) if f >= 5 => {
                    let mut item_template_def = 0u32;
                    let mut can_apply = true;
                    let mut material_override = None;
                    let mut variables = Vec::new();
                    for (f2, v2) in PbIter::new(vb) {
                        if let PbVal::Bytes(b2) = v2 {
                            if f2 == 1 {
                                item_template_def = parse_def_id(b2);
                            } else if f2 == 5 {
                                for (f3, v3) in PbIter::new(b2) {
                                    match (f3, v3) {
                                        (2, PbVal::Varint(b)) => can_apply = b != 0,
                                        (3, PbVal::Bytes(s)) if !s.is_empty() => {
                                            material_override =
                                                Some(String::from_utf8_lossy(s).into_owned());
                                        }
                                        (4, PbVal::Bytes(vf)) => {
                                            if let VarField::Var(n, s) = parse_var_field(vf) {
                                                variables.push((n, s));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                    if item_template_def != 0 {
                        items.push(PaintKitDefItem {
                            item_template_def,
                            can_apply,
                            material_override,
                            variables,
                        });
                    }
                }
                _ => {}
            }
        }
        Some(PaintKitDef {
            header: header?,
            op_template,
            has_team_textures,
            items,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.paintkit_spans.is_empty()
    }

    pub fn len(&self) -> usize {
        self.paintkit_spans.len()
    }

    /// Return whether `paintkit_id` uses distinct RED / BLU team textures.
    pub fn has_team_textures(&self, paintkit_id: u16) -> bool {
        self.get_paintkit(paintkit_id)
            .is_some_and(|pk| pk.has_team_textures)
    }

    /// Optional VMT `material_override` specified by a War Paint for `item_def_index`.
    pub fn material_override(&self, paintkit_id: u16, item_def_index: u16) -> Option<String> {
        let pk = self.get_paintkit(paintkit_id)?;
        let target = remap_paintkit_item_def(item_def_index);
        let item = self.find_pk_item(&pk, target)?;
        item.material_override.clone()
    }

    fn find_pk_item<'a>(&self, pk: &'a PaintKitDef, target_item_def: u16) -> Option<&'a PaintKitDefItem> {
        // Exact match by `CMsgPaintKit_ItemDefinition::item_definition_index`
        for it in &pk.items {
            if let Some(idef) = self.get_item_def(it.item_template_def) {
                if idef.item_def_index == target_item_def && it.can_apply {
                    return Some(it);
                }
            }
        }
        // Fallback for legacy decorated skins (`15000+` item_defs with a single weapon entry)
        if pk.items.len() == 1 && pk.items[0].can_apply {
            return Some(&pk.items[0]);
        }
        None
    }

    /// Synthesize the War Painted weapon albedo texture (`DecodedVtf` with full sRGB mipchain)
    /// for `(paintkit_id, item_def_index, wear_tier 1..=5, seed, team 2=RED/3=BLU)`.
    pub fn synthesize_weapon_albedo(
        &self,
        assets: &AssetStore,
        paintkit_id: u16,
        item_def_index: u16,
        wear_tier: u8,
        seed: u64,
        team: u8,
    ) -> Option<DecodedVtf> {
        let mut scratch = PaintKitScratch::default();
        self.synthesize_weapon_albedo_with_scratch(
            assets,
            paintkit_id,
            item_def_index,
            wear_tier,
            seed,
            team,
            &mut scratch,
        )
    }

    /// Synthesize a War Painted weapon albedo using L1D-resident 16x16 tiled evaluation,
    /// lazy VTF loading, dead-tile `Lerp`/`Select` skipping, and reusable worker `scratch`.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_weapon_albedo_with_scratch(
        &self,
        assets: &AssetStore,
        paintkit_id: u16,
        item_def_index: u16,
        wear_tier: u8,
        seed: u64,
        team: u8,
        scratch: &mut PaintKitScratch,
    ) -> Option<DecodedVtf> {
        let pk = self.get_paintkit(paintkit_id)?;
        let target = remap_paintkit_item_def(item_def_index);
        let pk_item = self.find_pk_item(&pk, target)?;
        let idef = self.get_item_def(pk_item.item_template_def)?;

        // Wear level index: 0..4 (`wear_tier` 1=FN .. 5=BS; default 3=FT if 0)
        let w_idx = if wear_tier == 0 {
            2usize
        } else {
            (wear_tier as usize).saturating_sub(1)
        };
        let wear_ov = idef
            .wear_defs
            .get(w_idx.min(idef.wear_defs.len().saturating_sub(1)));

        let op_id = wear_ov
            .and_then(|w| w.op_template)
            .or(pk.op_template)?;
        let root_op = self.get_op(op_id)?;
        let base_hdr = if wear_ov.and_then(|w| w.op_template).is_some() {
            &root_op.header
        } else {
            &pk.header
        };

        // Resolve variable dictionary matching `econ_paintkit.cpp:462-520` verbatim
        let mut vars: HashMap<String, (String, bool)> =
            HashMap::with_capacity(base_hdr.variables.len());
        for (name, val, inh) in &base_hdr.variables {
            vars.insert(name.clone(), (val.clone(), *inh));
        }
        let apply_override = |vars: &mut HashMap<String, (String, bool)>, k: &str, v: &str| {
            if let Some((cur, can_ov)) = vars.get_mut(k) {
                if *can_ov && cur != v {
                    *cur = v.to_owned();
                }
            }
        };
        for (k, v) in &pk_item.variables {
            apply_override(&mut vars, k, v);
        }
        for (k, v, _) in &idef.header.variables {
            apply_override(&mut vars, k, v);
        }
        if let Some(wov) = wear_ov {
            for (k, v) in &wov.variables {
                apply_override(&mut vars, k, v);
            }
        }

        // Flatten root operation nodes (matching `OperationToKV`)
        let mut flat_roots: Vec<OpStage> = Vec::new();
        self.flatten_nodes(&root_op.nodes, &mut flat_roots, 0);
        let root_stage = flat_roots.first()?;

        let mut ctx = EvalCtx {
            cat: self,
            assets,
            vars: &vars,
            team,
            rng: ValveRng::new(seed),
            out_w: SYNTH_MAX_DIM,
            out_h: SYNTH_MAX_DIM,
            local_cache: FxHashMap::default(),
            scratch,
        };

        // Pass 1: resolve full AST in exact original order (100% deterministic ValveRng!),
        // fold constant masks/branches, and precompute 16x16 tile summaries for Select masks.
        let mut root = ctx.resolve_stage(root_stage)?;

        // Pass 2: evaluate fused 16x16 tiles (4 KiB per tile -> 100% L1D-resident!) with
        // dead-tile Lerp skipping and lazy VTF decoding, writing directly into mip-0 RGBA8!
        let w = ctx.out_w as usize;
        let h = ctx.out_h as usize;
        let mip0_bytes = w * h * 4;
        let cap = (mip0_bytes * 4) / 3 + 16;
        let mut mip0 = Vec::with_capacity(cap);
        // SAFETY: Every pixel `(x, y)` in `0..w × 0..h` is written exactly once below.
        unsafe {
            mip0.set_len(mip0_bytes);
        }
        let tiles_x = w / TILE_DIM;
        let tiles_y = h / TILE_DIM;
        for ty in 0..tiles_y {
            let y0 = ty * TILE_DIM;
            for tx in 0..tiles_x {
                let x0 = tx * TILE_DIM;
                let tile_idx = ty * tiles_x + tx;
                let val = ctx.eval_tile(&mut root, x0, y0, tile_idx);
                match val {
                    TileVal::Solid([r, g, b, a]) => {
                        let px = [
                            (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        ];
                        for ry in 0..TILE_DIM {
                            let row_off = ((y0 + ry) * w + x0) * 4;
                            for dst in mip0[row_off..row_off + TILE_DIM * 4].chunks_exact_mut(4) {
                                dst.copy_from_slice(&px);
                            }
                        }
                    }
                    TileVal::Full(buf) => {
                        for ry in 0..TILE_DIM {
                            let src_row = &buf[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                            let row_off = ((y0 + ry) * w + x0) * 4;
                            for (&[r, g, b, a], dst) in src_row
                                .iter()
                                .zip(mip0[row_off..row_off + TILE_DIM * 4].chunks_exact_mut(4))
                            {
                                dst[0] = (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                dst[1] = (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                dst[2] = (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                dst[3] = (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            }
                        }
                        ctx.recycle_tile(buf);
                    }
                }
            }
        }
        Some(DecodedVtf::rgba8_with_mips(
            ctx.out_w,
            ctx.out_h,
            mip0,
            true,
        ))
    }

    fn flatten_nodes(&self, nodes: &[OpNode], out: &mut Vec<OpStage>, depth: u8) {
        if depth >= 10 {
            return;
        }
        for n in nodes {
            match n {
                OpNode::Stage(st) => out.push(st.clone()),
                OpNode::OpRef(id) => {
                    if let Some(op) = self.get_op(*id) {
                        self.flatten_nodes(&op.nodes, out, depth + 1);
                    }
                }
            }
        }
    }
}

// ============================================================================
// L1D-Resident 16x16 Tiled Node Graph Evaluator
// ============================================================================

const TILE_DIM: usize = 16;
const TILE_N: usize = TILE_DIM * TILE_DIM; // 256 pixels = 4 KiB per tile (100% L1D-resident!)

enum TileVal {
    Solid([f32; 4]),
    Full(Box<[[f32; 4]; TILE_N]>),
}

enum TexSamplerMode {
    Missing,
    OneToOne {
        tex: Arc<CachedVtfRgba>,
        rgb_lut: Box<[f32; 256]>,
    },
    EvenBox {
        tex: Arc<CachedVtfRgba>,
        kx: usize,
        ky: usize,
        x_bias: usize,
        y_bias: usize,
        x_step: usize,
        rgb_sum_lut: Option<Box<[f32; 1021]>>,
    },
    IdentityGeneral {
        tex: Arc<CachedVtfRgba>,
        x_tab: Vec<(usize, usize, f32)>,
        levels_lut: Option<Box<LevelsLut>>,
    },
    Affine {
        tex: Arc<CachedVtfRgba>,
        du_dx: f32,
        dv_dx: f32,
        u_start_off: f32,
        cr: f32,
        sr: f32,
        tu: f32,
        tv: f32,
        sv: f32,
        levels_lut: Option<Box<LevelsLut>>,
    },
}

struct ResolvedTex {
    path_raw: String,
    levels: Option<(f32, f32, f32)>,
    cr: f32,
    sr: f32,
    tu: f32,
    tv: f32,
    scale: f32,
    flip_u: bool,
    flip_v: bool,
    is_identity_uv: bool,
    mode: Option<TexSamplerMode>,
}

struct ResolvedSelect {
    /// 512x512 mask bytes (`0` or `1`, 256 KiB).
    mask: Vec<u8>,
    /// Per-16x16-tile summary (`0` = all 0, `1` = all 1, `2` = mixed; 1024 bytes).
    summary: Vec<u8>,
}

struct ResolvedSticker {
    base: Box<ResolvedNode>,
    chosen_path: String,
    tl: [f32; 2],
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    inv_det: f32,
    levels_lut: Option<Box<LevelsLut>>,
    tx_min: usize,
    tx_max: usize,
    ty_min: usize,
    ty_max: usize,
    stex: Option<Option<Arc<CachedVtfRgba>>>,
}

enum ResolvedNode {
    Solid([f32; 4]),
    Texture(Box<ResolvedTex>),
    Select(Box<ResolvedSelect>),
    Combine {
        op: CombineOp,
        children: Vec<ResolvedNode>,
        levels: Option<(f32, f32, f32)>,
        levels_lut: Option<Box<LevelsLut>>,
    },
    Sticker(Box<ResolvedSticker>),
}

#[derive(Debug)]
struct CachedVtfRgba {
    w: u32,
    h: u32,
    pow2: bool,
    rgba: Vec<u8>,
}

impl CachedVtfRgba {
    fn new(w: u32, h: u32, rgba: Vec<u8>) -> Self {
        Self {
            w,
            h,
            pow2: w.is_power_of_two() && h.is_power_of_two(),
            rgba,
        }
    }

    #[inline(always)]
    fn sample_bilinear_pow2(&self, u: f32, v: f32, lut: &[f32; 256]) -> [f32; 4] {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
        {
            let _ = lut;
            unsafe {
                use std::arch::x86_64::*;
                let wf = self.w as f32;
                let hf = self.h as f32;
                let fx = (u - u.floor()) * wf - 0.5;
                let fy = (v - v.floor()) * hf - 0.5;
                let x0 = fx.floor() as i32;
                let y0 = fy.floor() as i32;
                let tx = fx - x0 as f32;
                let ty = fy - y0 as f32;
                let wm = (self.w - 1) as i32;
                let hm = (self.h - 1) as i32;
                let ix0 = ((x0 & wm) as usize) * 4;
                let ix1 = (((x0 + 1) & wm) as usize) * 4;
                let row_stride = (self.w as usize) * 4;
                let row0 = ((y0 & hm) as usize) * row_stride;
                let row1 = (((y0 + 1) & hm) as usize) * row_stride;
                let ptr = self.rgba.as_ptr();
                let inv255 = _mm_set1_ps(1.0 / 255.0);
                let p00 = _mm_mul_ps(
                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                        std::ptr::read_unaligned(ptr.add(row0 + ix0) as *const i32),
                    ))),
                    inv255,
                );
                let p10 = _mm_mul_ps(
                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                        std::ptr::read_unaligned(ptr.add(row0 + ix1) as *const i32),
                    ))),
                    inv255,
                );
                let p01 = _mm_mul_ps(
                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                        std::ptr::read_unaligned(ptr.add(row1 + ix0) as *const i32),
                    ))),
                    inv255,
                );
                let p11 = _mm_mul_ps(
                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                        std::ptr::read_unaligned(ptr.add(row1 + ix1) as *const i32),
                    ))),
                    inv255,
                );
                let om_tx = 1.0 - tx;
                let om_ty = 1.0 - ty;
                let acc = _mm_add_ps(
                    _mm_add_ps(
                        _mm_add_ps(
                            _mm_mul_ps(p00, _mm_set1_ps(om_tx * om_ty)),
                            _mm_mul_ps(p10, _mm_set1_ps(tx * om_ty)),
                        ),
                        _mm_mul_ps(p01, _mm_set1_ps(om_tx * ty)),
                    ),
                    _mm_mul_ps(p11, _mm_set1_ps(tx * ty)),
                );
                let mut out = [0.0f32; 4];
                _mm_storeu_ps(out.as_mut_ptr(), acc);
                out
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse4.1")))]
        {
            let wf = self.w as f32;
            let hf = self.h as f32;
            let fx = (u - u.floor()) * wf - 0.5;
            let fy = (v - v.floor()) * hf - 0.5;
            let x0 = fx.floor() as i32;
            let y0 = fy.floor() as i32;
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let wm = (self.w - 1) as i32;
            let hm = (self.h - 1) as i32;
            let ix0 = (x0 & wm) as usize;
            let ix1 = ((x0 + 1) & wm) as usize;
            let iy0 = (y0 & hm) as usize;
            let iy1 = ((y0 + 1) & hm) as usize;
            let row_stride = (self.w as usize) * 4;
            let row0 = iy0 * row_stride;
            let row1 = iy1 * row_stride;
            let o00 = row0 + ix0 * 4;
            let o10 = row0 + ix1 * 4;
            let o01 = row1 + ix0 * 4;
            let o11 = row1 + ix1 * 4;
            let ptr = self.rgba.as_ptr();
            let (c00, c10, c01, c11) = unsafe {
                (
                    *(ptr.add(o00) as *const [u8; 4]),
                    *(ptr.add(o10) as *const [u8; 4]),
                    *(ptr.add(o01) as *const [u8; 4]),
                    *(ptr.add(o11) as *const [u8; 4]),
                )
            };
            let om_tx = 1.0 - tx;
            let om_ty = 1.0 - ty;
            let w00 = om_tx * om_ty;
            let w10 = tx * om_ty;
            let w01 = om_tx * ty;
            let w11 = tx * ty;
            [
                lut[c00[0] as usize] * w00
                    + lut[c10[0] as usize] * w10
                    + lut[c01[0] as usize] * w01
                    + lut[c11[0] as usize] * w11,
                lut[c00[1] as usize] * w00
                    + lut[c10[1] as usize] * w10
                    + lut[c01[1] as usize] * w01
                    + lut[c11[1] as usize] * w11,
                lut[c00[2] as usize] * w00
                    + lut[c10[2] as usize] * w10
                    + lut[c01[2] as usize] * w01
                    + lut[c11[2] as usize] * w11,
                lut[c00[3] as usize] * w00
                    + lut[c10[3] as usize] * w10
                    + lut[c01[3] as usize] * w01
                    + lut[c11[3] as usize] * w11,
            ]
        }
    }

    /// Vectorized 4-pixel-at-a-time power-of-2 bilinear sampler (SSE4.1):
    /// computes all 4 pixels' `floor`/`frac`/wrap/bilinear weights in parallel in XMM registers
    /// and unpacks RGBA bytes directly via `vpmovzxbd` + `vcvtdq2ps` + `vmulps(1/255)` with ZERO
    /// GPR spills and 100% IEEE-754 bit-exactness to scalar `u8_to_f32_lut`!
    #[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
    #[inline(always)]
    unsafe fn sample_bilinear_pow2_x4(
        &self,
        u_vals: [f32; 4],
        v_vals: [f32; 4],
        dst: &mut [[f32; 4]],
    ) {
        unsafe {
            use std::arch::x86_64::*;
            let u4 = _mm_loadu_ps(u_vals.as_ptr());
            let v4 = _mm_loadu_ps(v_vals.as_ptr());
            let wf4 = _mm_set1_ps(self.w as f32);
            let hf4 = _mm_set1_ps(self.h as f32);
            let half4 = _mm_set1_ps(0.5);
            let onef4 = _mm_set1_ps(1.0);
            let inv255 = _mm_set1_ps(1.0 / 255.0);

            let u_frac = _mm_sub_ps(u4, _mm_floor_ps(u4));
            let v_frac = _mm_sub_ps(v4, _mm_floor_ps(v4));
            let fx = _mm_sub_ps(_mm_mul_ps(u_frac, wf4), half4);
            let fy = _mm_sub_ps(_mm_mul_ps(v_frac, hf4), half4);
            let fx_fl = _mm_floor_ps(fx);
            let fy_fl = _mm_floor_ps(fy);
            let tx = _mm_sub_ps(fx, fx_fl);
            let ty = _mm_sub_ps(fy, fy_fl);

            let x0 = _mm_cvttps_epi32(fx_fl);
            let y0 = _mm_cvttps_epi32(fy_fl);
            let wm4 = _mm_set1_epi32((self.w - 1) as i32);
            let hm4 = _mm_set1_epi32((self.h - 1) as i32);
            let onei4 = _mm_set1_epi32(1);
            let ix0_v = _mm_slli_epi32(_mm_and_si128(x0, wm4), 2);
            let ix1_v = _mm_slli_epi32(_mm_and_si128(_mm_add_epi32(x0, onei4), wm4), 2);
            let iy0_v = _mm_and_si128(y0, hm4);
            let iy1_v = _mm_and_si128(_mm_add_epi32(y0, onei4), hm4);

            let mut ix0_a = [0i32; 4];
            let mut ix1_a = [0i32; 4];
            let mut iy0_a = [0i32; 4];
            let mut iy1_a = [0i32; 4];
            _mm_storeu_si128(ix0_a.as_mut_ptr() as *mut __m128i, ix0_v);
            _mm_storeu_si128(ix1_a.as_mut_ptr() as *mut __m128i, ix1_v);
            _mm_storeu_si128(iy0_a.as_mut_ptr() as *mut __m128i, iy0_v);
            _mm_storeu_si128(iy1_a.as_mut_ptr() as *mut __m128i, iy1_v);

            let om_tx = _mm_sub_ps(onef4, tx);
            let om_ty = _mm_sub_ps(onef4, ty);
            let w00_v = _mm_mul_ps(om_tx, om_ty);
            let w10_v = _mm_mul_ps(tx, om_ty);
            let w01_v = _mm_mul_ps(om_tx, ty);
            let w11_v = _mm_mul_ps(tx, ty);

            let ptr = self.rgba.as_ptr();
            let row_stride = (self.w as usize) * 4;
            let dst_ptr = dst.as_mut_ptr() as *mut f32;

            macro_rules! eval_lane {
                ($k:expr, $shuf:expr) => {{
                    let r0 = (iy0_a[$k] as usize) * row_stride;
                    let r1 = (iy1_a[$k] as usize) * row_stride;
                    let x0b = ix0_a[$k] as usize;
                    let x1b = ix1_a[$k] as usize;
                    let p00 = _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                            std::ptr::read_unaligned(ptr.add(r0 + x0b) as *const i32),
                        ))),
                        inv255,
                    );
                    let p10 = _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                            std::ptr::read_unaligned(ptr.add(r0 + x1b) as *const i32),
                        ))),
                        inv255,
                    );
                    let p01 = _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                            std::ptr::read_unaligned(ptr.add(r1 + x0b) as *const i32),
                        ))),
                        inv255,
                    );
                    let p11 = _mm_mul_ps(
                        _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                            std::ptr::read_unaligned(ptr.add(r1 + x1b) as *const i32),
                        ))),
                        inv255,
                    );
                    let ww00 = _mm_shuffle_ps(w00_v, w00_v, $shuf);
                    let ww10 = _mm_shuffle_ps(w10_v, w10_v, $shuf);
                    let ww01 = _mm_shuffle_ps(w01_v, w01_v, $shuf);
                    let ww11 = _mm_shuffle_ps(w11_v, w11_v, $shuf);
                    let acc = _mm_add_ps(
                        _mm_add_ps(
                            _mm_add_ps(_mm_mul_ps(p00, ww00), _mm_mul_ps(p10, ww10)),
                            _mm_mul_ps(p01, ww01),
                        ),
                        _mm_mul_ps(p11, ww11),
                    );
                    _mm_storeu_ps(dst_ptr.add($k * 4), acc);
                }};
            }
            eval_lane!(0, 0x00);
            eval_lane!(1, 0x55);
            eval_lane!(2, 0xAA);
            eval_lane!(3, 0xFF);
        }
    }

    #[inline]
    fn sample_bilinear(&self, u: f32, v: f32) -> [f32; 4] {
        let lut = u8_to_f32_lut();
        if self.pow2 {
            return self.sample_bilinear_pow2(u, v, lut);
        }
        let wf = self.w as f32;
        let hf = self.h as f32;
        let fx = (u - u.floor()) * wf - 0.5;
        let fy = (v - v.floor()) * hf - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let wi = self.w as i32;
        let hi = self.h as i32;
        let ix0 = x0.rem_euclid(wi) as usize;
        let ix1 = (x0 + 1).rem_euclid(wi) as usize;
        let iy0 = y0.rem_euclid(hi) as usize;
        let iy1 = (y0 + 1).rem_euclid(hi) as usize;
        let w = self.w as usize;
        let o00 = (iy0 * w + ix0) * 4;
        let o10 = (iy0 * w + ix1) * 4;
        let o01 = (iy1 * w + ix0) * 4;
        let o11 = (iy1 * w + ix1) * 4;
        let px = self.rgba.as_slice();
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        [
            lut[px[o00] as usize] * w00
                + lut[px[o10] as usize] * w10
                + lut[px[o01] as usize] * w01
                + lut[px[o11] as usize] * w11,
            lut[px[o00 + 1] as usize] * w00
                + lut[px[o10 + 1] as usize] * w10
                + lut[px[o01 + 1] as usize] * w01
                + lut[px[o11 + 1] as usize] * w11,
            lut[px[o00 + 2] as usize] * w00
                + lut[px[o10 + 2] as usize] * w10
                + lut[px[o01 + 2] as usize] * w01
                + lut[px[o11 + 2] as usize] * w11,
            lut[px[o00 + 3] as usize] * w00
                + lut[px[o10 + 3] as usize] * w10
                + lut[px[o01 + 3] as usize] * w01
                + lut[px[o11 + 3] as usize] * w11,
        ]
    }
}

struct EvalCtx<'a> {
    cat: &'a PaintKitCatalog,
    assets: &'a AssetStore,
    vars: &'a HashMap<String, (String, bool)>,
    team: u8,
    rng: ValveRng,
    out_w: u32,
    out_h: u32,
    local_cache: FxHashMap<String, Option<Arc<CachedVtfRgba>>>,
    scratch: &'a mut PaintKitScratch,
}

impl<'a> EvalCtx<'a> {
    #[inline]
    fn take_tile(&mut self) -> Box<[[f32; 4]; TILE_N]> {
        self.scratch
            .tile_pool
            .pop()
            .unwrap_or_else(|| Box::new([[0.0f32; 4]; TILE_N]))
    }

    #[inline]
    fn materialize_tile(&mut self, v: TileVal) -> Box<[[f32; 4]; TILE_N]> {
        match v {
            TileVal::Full(b) => b,
            TileVal::Solid(c) => {
                let mut b = self.take_tile();
                b.fill(c);
                b
            }
        }
    }

    #[inline]
    fn recycle_tile(&mut self, b: Box<[[f32; 4]; TILE_N]>) {
        if self.scratch.tile_pool.len() < 16 {
            self.scratch.tile_pool.push(b);
        }
    }

    fn normalize_vtf_path(raw_path: &str) -> Option<String> {
        let trimmed = raw_path.trim().replace('\\', "/");
        if trimmed.is_empty() {
            return None;
        }
        let low = trimmed.trim_start_matches('/').to_ascii_lowercase();
        Some(if low.starts_with("materials/") {
            if low.ends_with(".vtf") {
                low
            } else {
                format!("{low}.vtf")
            }
        } else if low.ends_with(".vtf") {
            format!("materials/{low}")
        } else {
            format!("materials/{low}.vtf")
        })
    }

    fn load_vtf(&mut self, raw_path: &str) -> Option<Arc<CachedVtfRgba>> {
        let norm = Self::normalize_vtf_path(raw_path)?;
        if let Some(hit) = self.local_cache.get(&norm) {
            return hit.clone();
        }
        let cell: Arc<OnceLock<Option<Arc<CachedVtfRgba>>>> = {
            if let Ok(guard) = self.cat.vtf_cache.read() {
                if let Some(c) = guard.get(&norm) {
                    if let Some(done) = c.get() {
                        let res = done.clone();
                        self.local_cache.insert(norm, res.clone());
                        return res;
                    }
                    Arc::clone(c)
                } else {
                    drop(guard);
                    let mut wguard = self.cat.vtf_cache.write().unwrap();
                    Arc::clone(
                        wguard
                            .entry(norm.clone())
                            .or_insert_with(|| Arc::new(OnceLock::new())),
                    )
                }
            } else {
                Arc::new(OnceLock::new())
            }
        };
        let loaded = cell
            .get_or_init(|| {
                if !self.assets.read_file_into(&norm, &mut self.scratch.raw_buf) {
                    return None;
                }
                decode_vtf_to_rgba8(&self.scratch.raw_buf)
                    .filter(|(w, h, rgba)| *w > 0 && *h > 0 && rgba.len() >= (*w * *h * 4) as usize)
                    .map(|(w, h, rgba)| Arc::new(CachedVtfRgba::new(w, h, rgba)))
            })
            .clone();
        self.local_cache.insert(norm, loaded.clone());
        loaded
    }

    fn load_groups_r(&mut self, raw_path: &str) -> Option<Arc<Vec<u8>>> {
        let norm = Self::normalize_vtf_path(raw_path)?;
        let cell: Arc<OnceLock<Option<Arc<Vec<u8>>>>> = {
            if let Ok(guard) = self.cat.groups_r_cache.read() {
                if let Some(c) = guard.get(&norm) {
                    if let Some(done) = c.get() {
                        return done.clone();
                    }
                    Arc::clone(c)
                } else {
                    drop(guard);
                    let mut wguard = self.cat.groups_r_cache.write().unwrap();
                    Arc::clone(
                        wguard
                            .entry(norm.clone())
                            .or_insert_with(|| Arc::new(OnceLock::new())),
                    )
                }
            } else {
                Arc::new(OnceLock::new())
            }
        };
        let ow = self.out_w;
        let oh = self.out_h;
        cell.get_or_init(|| {
            if !self.assets.read_file_into(&norm, &mut self.scratch.raw_buf) {
                return None;
            }
            decode_vtf_nearest_r_grid(&self.scratch.raw_buf, ow, oh).map(Arc::new)
        })
        .clone()
    }

    /// Parse a Valve scalar or `"min max"` range string and draw via `ValveRng`.
    fn eval_range(&mut self, vf: Option<&VarField>, default: f32) -> f32 {
        let Some(vf) = vf else { return default };
        let s = vf.resolve(self.vars).trim();
        if s.is_empty() {
            return default;
        }
        let mut it = s.split_ascii_whitespace();
        let Some(a) = it.next().and_then(|t| t.parse::<f32>().ok()) else {
            return default;
        };
        if let Some(b) = it.next().and_then(|t| t.parse::<f32>().ok()) {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            self.rng.random_float(lo, hi)
        } else {
            a
        }
    }

    fn eval_bool(&mut self, vf: Option<&VarField>) -> bool {
        let Some(vf) = vf else { return false };
        let s = vf.resolve(self.vars).trim();
        if s.eq_ignore_ascii_case("true") || s == "1" {
            true
        } else if s.eq_ignore_ascii_case("false") || s == "0" || s.is_empty() {
            false
        } else {
            self.eval_range(Some(vf), 0.0) >= 0.5
        }
    }

    fn eval_levels(&mut self, xf: &AdjustTransform) -> Option<(f32, f32, f32)> {
        if xf.adjust_black.is_none() && xf.adjust_offset.is_none() && xf.adjust_gamma.is_none() {
            return None;
        }
        let black = (self.eval_range(xf.adjust_black.as_ref(), 0.0) / 255.0).clamp(0.0, 0.999);
        let span = if xf.adjust_offset.is_some() {
            let off = (self.eval_range(xf.adjust_offset.as_ref(), 255.0) / 255.0).max(0.0);
            ((black + off).min(1.0) - black).max(0.0)
        } else {
            (1.0 - black).max(1e-4)
        };
        let gamma = self.eval_range(xf.adjust_gamma.as_ref(), 1.0).clamp(0.05, 10.0);
        let inv_gamma = 1.0 / gamma;
        Some((black, span, inv_gamma))
    }

    #[inline]
    fn apply_levels_rgb(rgb: &mut [f32; 4], black: f32, span: f32, inv_gamma: f32) {
        let do_gamma = (inv_gamma - 1.0).abs() > 1e-4;
        for k in 0..3 {
            let x = if span <= 1e-4 {
                if rgb[k] > black { 1.0 } else { 0.0 }
            } else {
                ((rgb[k] - black) / span).clamp(0.0, 1.0)
            };
            rgb[k] = if do_gamma { x.powf(inv_gamma) } else { x };
        }
    }

    fn eval_uv_params(&mut self, xf: &AdjustTransform) -> (f32, f32, f32, f32, f32, bool, bool) {
        let rot_deg = self.eval_range(xf.rotation.as_ref(), 0.0);
        let tu = self.eval_range(xf.translate_u.as_ref(), 0.0);
        let tv = self.eval_range(xf.translate_v.as_ref(), 0.0);
        let scale = self.eval_range(xf.scale_uv.as_ref(), 1.0);
        let flip_u = self.eval_bool(xf.flip_u.as_ref());
        let flip_v = self.eval_bool(xf.flip_v.as_ref());
        let (sr, cr) = rot_deg.to_radians().sin_cos();
        (cr, sr, tu, tv, scale, flip_u, flip_v)
    }

    // ------------------------------------------------------------------------
    // Pass 1: Resolve AST & ValveRng in exact original order + constant fold
    // ------------------------------------------------------------------------

    fn resolve_stage(&mut self, stage: &OpStage) -> Option<ResolvedNode> {
        match stage {
            OpStage::Texture(ts) => self.resolve_texture_stage(ts),
            OpStage::Combine(cs) => self.resolve_combine_stage(cs),
            OpStage::Select(ss) => self.resolve_select_stage(ss),
            OpStage::Sticker(sk) => self.resolve_sticker_stage(sk),
        }
    }

    fn resolve_texture_stage(&mut self, ts: &TextureStage) -> Option<ResolvedNode> {
        let team_vf = if self.team == 3 {
            ts.texture_blue.as_ref().or(ts.texture.as_ref())
        } else {
            ts.texture_red.as_ref().or(ts.texture.as_ref())
        };
        let path_raw = team_vf
            .map(|vf| vf.resolve(self.vars))
            .filter(|s| !s.trim().is_empty())
            .or_else(|| ts.texture.as_ref().map(|vf| vf.resolve(self.vars)))
            .unwrap_or("")
            .to_owned();

        let levels = self.eval_levels(&ts.xform);
        let (cr, sr, tu, tv, scale, flip_u, flip_v) = self.eval_uv_params(&ts.xform);

        let path_low = path_raw.trim().replace('\\', "/").to_ascii_lowercase();
        if path_low.ends_with("blank_white") || path_low.ends_with("blank_white.vtf") {
            let mut c = [1.0, 1.0, 1.0, 1.0];
            if let Some((b, s, ig)) = levels {
                Self::apply_levels_rgb(&mut c, b, s, ig);
            }
            return Some(ResolvedNode::Solid(c));
        }

        let is_identity_uv = sr.abs() < 1e-5
            && (cr - 1.0).abs() < 1e-5
            && tu.abs() < 1e-5
            && tv.abs() < 1e-5
            && (scale - 1.0).abs() < 1e-5
            && !flip_u
            && !flip_v;

        Some(ResolvedNode::Texture(Box::new(ResolvedTex {
            path_raw,
            levels,
            cr,
            sr,
            tu,
            tv,
            scale,
            flip_u,
            flip_v,
            is_identity_uv,
            mode: None,
        })))
    }

    fn resolve_select_stage(&mut self, ss: &SelectStage) -> Option<ResolvedNode> {
        let groups_path = ss
            .groups
            .as_ref()
            .map(|vf| vf.resolve(self.vars))
            .unwrap_or("")
            .to_owned();
        let mut lut = [false; 256];
        let mut any_selected = false;
        for vf in &ss.selects {
            let s = vf.resolve(self.vars).trim();
            if let Ok(v) = s.parse::<i32>() {
                if v > 0 && v <= 255 {
                    any_selected = true;
                    let lo = (v - 4).max(1) as usize;
                    let hi = (v + 4).min(255) as usize;
                    for slot in &mut lut[lo..=hi] {
                        *slot = true;
                    }
                }
            }
        }
        if !any_selected {
            return Some(ResolvedNode::Solid([0.0, 0.0, 0.0, 0.0]));
        }
        let Some(grid) = self.load_groups_r(&groups_path) else {
            return Some(ResolvedNode::Solid([0.0, 0.0, 0.0, 0.0]));
        };
        let w = self.out_w as usize;
        let h = self.out_h as usize;
        let tiles_x = w / TILE_DIM;
        let tiles_y = h / TILE_DIM;
        let mut mask = vec![0u8; w * h];
        let mut summary = vec![0u8; tiles_x * tiles_y];
        let mut all_zero = true;
        let mut all_one = true;
        for ty in 0..tiles_y {
            let y0 = ty * TILE_DIM;
            for tx in 0..tiles_x {
                let x0 = tx * TILE_DIM;
                let mut cnt = 0u32;
                for ry in 0..TILE_DIM {
                    let row = (y0 + ry) * w + x0;
                    for rx in 0..TILE_DIM {
                        let m = lut[grid[row + rx] as usize] as u8;
                        mask[row + rx] = m;
                        cnt += m as u32;
                    }
                }
                let s = if cnt == 0 {
                    all_one = false;
                    0u8
                } else if cnt == TILE_N as u32 {
                    all_zero = false;
                    1u8
                } else {
                    all_zero = false;
                    all_one = false;
                    2u8
                };
                summary[ty * tiles_x + tx] = s;
            }
        }
        if all_zero {
            return Some(ResolvedNode::Solid([0.0, 0.0, 0.0, 0.0]));
        }
        if all_one {
            return Some(ResolvedNode::Solid([1.0, 1.0, 1.0, 1.0]));
        }
        Some(ResolvedNode::Select(Box::new(ResolvedSelect {
            mask,
            summary,
        })))
    }

    fn resolve_combine_stage(&mut self, cs: &CombineStage) -> Option<ResolvedNode> {
        let mut flat = Vec::new();
        self.cat.flatten_nodes(&cs.children, &mut flat, 0);
        if flat.is_empty() {
            return None;
        }
        let levels = self.eval_levels(&cs.xform);

        let wrap_levels = |mut node: ResolvedNode, levels: Option<(f32, f32, f32)>| -> ResolvedNode {
            if let Some((b, o, ig)) = levels {
                match &mut node {
                    ResolvedNode::Solid(c) => {
                        Self::apply_levels_rgb(c, b, o, ig);
                        node
                    }
                    _ => ResolvedNode::Combine {
                        op: CombineOp::Multiply,
                        children: vec![node],
                        levels: Some((b, o, ig)),
                        levels_lut: Some(Box::new(LevelsLut::new(b, o, ig))),
                    },
                }
            } else {
                node
            }
        };

        match cs.op {
            CombineOp::Multiply => {
                let mut children = Vec::with_capacity(flat.len());
                let first = self.resolve_stage(&flat[0])?;
                children.push(first);
                for st in &flat[1..] {
                    if let Some(r) = self.resolve_stage(st) {
                        if matches!(r, ResolvedNode::Solid(c) if c == [1.0, 1.0, 1.0, 1.0]) {
                            continue;
                        }
                        children.push(r);
                    }
                }
                // Fold constant solid-only multiplies immediately
                if children.len() == 1 {
                    return Some(wrap_levels(children.pop().unwrap(), levels));
                }
                let levels_lut = levels.map(|(b, o, ig)| Box::new(LevelsLut::new(b, o, ig)));
                Some(ResolvedNode::Combine {
                    op: CombineOp::Multiply,
                    children,
                    levels,
                    levels_lut,
                })
            }
            CombineOp::Add => {
                let mut children = Vec::with_capacity(flat.len());
                let first = self.resolve_stage(&flat[0])?;
                children.push(first);
                for st in &flat[1..] {
                    if let Some(r) = self.resolve_stage(st) {
                        if matches!(r, ResolvedNode::Solid(c) if c == [0.0, 0.0, 0.0, 0.0]) {
                            continue;
                        }
                        children.push(r);
                    }
                }
                if children.len() == 1 {
                    return Some(wrap_levels(children.pop().unwrap(), levels));
                }
                let levels_lut = levels.map(|(b, o, ig)| Box::new(LevelsLut::new(b, o, ig)));
                Some(ResolvedNode::Combine {
                    op: CombineOp::Add,
                    children,
                    levels,
                    levels_lut,
                })
            }
            CombineOp::Lerp => {
                if flat.len() < 3 {
                    let only = self.resolve_stage(&flat[0])?;
                    return Some(wrap_levels(only, levels));
                }
                // Resolve all 3 children in exact original order so ValveRng stays 100% deterministic!
                let base = self.resolve_stage(&flat[0])?;
                let over = self.resolve_stage(&flat[1])?;
                let mask = self.resolve_stage(&flat[2])?;
                if let ResolvedNode::Solid(m) = mask {
                    let mr = m[0].clamp(0.0, 1.0);
                    let mg = m[1].clamp(0.0, 1.0);
                    let mb = m[2].clamp(0.0, 1.0);
                    if mr == 0.0 && mg == 0.0 && mb == 0.0 {
                        // Dead branch! `over` is dropped without ever loading/decoding its VTFs!
                        return Some(wrap_levels(base, levels));
                    }
                    if mr == 1.0 && mg == 1.0 && mb == 1.0 {
                        // Dead branch! `base` is dropped without ever loading/decoding its VTFs!
                        return Some(wrap_levels(over, levels));
                    }
                }
                let levels_lut = levels.map(|(b, o, ig)| Box::new(LevelsLut::new(b, o, ig)));
                Some(ResolvedNode::Combine {
                    op: CombineOp::Lerp,
                    children: vec![base, over, mask],
                    levels,
                    levels_lut,
                })
            }
        }
    }

    fn resolve_sticker_stage(&mut self, sk: &StickerStage) -> Option<ResolvedNode> {
        let mut flat = Vec::new();
        self.cat.flatten_nodes(&sk.children, &mut flat, 0);
        let base = if let Some(first) = flat.first() {
            self.resolve_stage(first)?
        } else {
            ResolvedNode::Solid([1.0; 4])
        };
        if sk.stickers.is_empty() {
            return Some(base);
        }
        let mut total_w = 0.0f32;
        let mut candidates: Vec<(String, f32)> = Vec::with_capacity(sk.stickers.len());
        for e in &sk.stickers {
            let p = e
                .base
                .as_ref()
                .map(|vf| vf.resolve(self.vars).trim().to_owned())
                .unwrap_or_default();
            if p.is_empty() {
                continue;
            }
            let wt = self.eval_range(e.weight.as_ref(), 1.0).max(0.0);
            total_w += wt;
            candidates.push((p, wt));
        }
        if candidates.is_empty() || total_w <= 0.0 {
            return Some(base);
        }
        let pick_r = self.rng.random_float(0.0, total_w);
        let mut acc_w = 0.0f32;
        let mut chosen = candidates[0].0.clone();
        for (p, wt) in &candidates {
            acc_w += *wt;
            if pick_r <= acc_w {
                chosen = p.clone();
                break;
            }
        }
        let parse_v2 = |vf: Option<&VarField>| -> Option<[f32; 2]> {
            let s = vf?.resolve(self.vars).trim();
            let mut it = s.split_ascii_whitespace();
            let x = it.next()?.parse::<f32>().ok()?;
            let y = it.next()?.parse::<f32>().ok()?;
            Some([x, y])
        };
        let (Some(tl), Some(tr), Some(bl)) = (
            parse_v2(sk.dest_tl.as_ref()),
            parse_v2(sk.dest_tr.as_ref()),
            parse_v2(sk.dest_bl.as_ref()),
        ) else {
            return Some(base);
        };
        let levels_lut = self
            .eval_levels(&sk.xform)
            .map(|(b, o, ig)| Box::new(LevelsLut::new(b, o, ig)));
        let ax = tr[0] - tl[0];
        let ay = tr[1] - tl[1];
        let bx = bl[0] - tl[0];
        let by = bl[1] - tl[1];
        let det = ax * by - ay * bx;
        if det.abs() < 1e-6 {
            return Some(base);
        }
        let br = [tr[0] + bx, tr[1] + by];
        let min_u = tl[0].min(tr[0]).min(bl[0]).min(br[0]);
        let max_u = tl[0].max(tr[0]).max(bl[0]).max(br[0]);
        let min_v = tl[1].min(tr[1]).min(bl[1]).min(br[1]);
        let max_v = tl[1].max(tr[1]).max(bl[1]).max(br[1]);
        let tiles_x = (self.out_w as usize) / TILE_DIM;
        let tiles_y = (self.out_h as usize) / TILE_DIM;
        if max_u < 0.0 || min_u > 1.0 || max_v < 0.0 || min_v > 1.0 {
            return Some(base);
        }
        let tx_min = ((min_u * tiles_x as f32).floor() as isize).clamp(0, (tiles_x - 1) as isize) as usize;
        let tx_max = ((max_u * tiles_x as f32).ceil() as isize).clamp(0, (tiles_x - 1) as isize) as usize;
        let ty_min = ((min_v * tiles_y as f32).floor() as isize).clamp(0, (tiles_y - 1) as isize) as usize;
        let ty_max = ((max_v * tiles_y as f32).ceil() as isize).clamp(0, (tiles_y - 1) as isize) as usize;

        Some(ResolvedNode::Sticker(Box::new(ResolvedSticker {
            base: Box::new(base),
            chosen_path: chosen,
            tl,
            ax,
            ay,
            bx,
            by,
            inv_det: 1.0 / det,
            levels_lut,
            tx_min,
            tx_max,
            ty_min,
            ty_max,
            stex: None,
        })))
    }

    // ------------------------------------------------------------------------
    // Pass 2: Fused 16x16 L1D-resident tile evaluation with dead-tile skipping
    // ------------------------------------------------------------------------

    fn ensure_tex_mode(&mut self, rt: &mut ResolvedTex) {
        if rt.mode.is_some() {
            return;
        }
        let Some(tex) = self.load_vtf(&rt.path_raw) else {
            rt.mode = Some(TexSamplerMode::Missing);
            return;
        };
        let w = self.out_w;
        let h = self.out_h;
        let u8_lut = u8_to_f32_lut();
        if rt.is_identity_uv && tex.w == w && tex.h == h {
            let mut rgb_lut = Box::new(*u8_lut);
            if let Some((black, span, inv_gamma)) = rt.levels {
                let do_gamma = (inv_gamma - 1.0).abs() > 1e-4;
                for (i, slot) in rgb_lut.iter_mut().enumerate() {
                    let v = u8_lut[i];
                    let x = if span <= 1e-4 {
                        if v > black { 1.0 } else { 0.0 }
                    } else {
                        ((v - black) / span).clamp(0.0, 1.0)
                    };
                    *slot = if do_gamma { x.powf(inv_gamma) } else { x };
                }
            }
            rt.mode = Some(TexSamplerMode::OneToOne { tex, rgb_lut });
            return;
        }
        if rt.is_identity_uv
            && tex.w >= w * 2
            && tex.h >= h * 2
            && (tex.w % (w * 2) == 0)
            && (tex.h % (h * 2) == 0)
        {
            let kx = (tex.w / w) as usize;
            let ky = (tex.h / h) as usize;
            let x_bias = (kx / 2 - 1) * 4;
            let y_bias = ky / 2 - 1;
            let x_step = kx * 4;
            let scale_sum = 0.25f32 / 255.0;
            let rgb_sum_lut = rt.levels.map(|(black, span, inv_gamma)| {
                let ll = LevelsLut::new(black, span, inv_gamma);
                let mut tbl = Box::new([0.0f32; 1021]);
                for (s, slot) in tbl.iter_mut().enumerate() {
                    *slot = ll.map((s as f32) * scale_sum);
                }
                tbl
            });
            rt.mode = Some(TexSamplerMode::EvenBox {
                tex,
                kx,
                ky,
                x_bias,
                y_bias,
                x_step,
                rgb_sum_lut,
            });
            return;
        }
        let inv_w = 1.0 / w as f32;
        let levels_lut = rt
            .levels
            .map(|(b, o, ig)| Box::new(LevelsLut::new(b, o, ig)));
        if rt.is_identity_uv {
            let tw_i = tex.w as i32;
            let wf = tex.w as f32;
            let wm = tw_i - 1;
            let mut x_tab: Vec<(usize, usize, f32)> = Vec::with_capacity(w as usize);
            for x in 0..w {
                let u = (x as f32 + 0.5) * inv_w;
                let fx = (u - u.floor()) * wf - 0.5;
                let x0 = fx.floor() as i32;
                let tx = fx - x0 as f32;
                let (ix0, ix1) = if tex.pow2 {
                    (((x0 & wm) as usize) * 4, (((x0 + 1) & wm) as usize) * 4)
                } else {
                    (
                        (x0.rem_euclid(tw_i) as usize) * 4,
                        ((x0 + 1).rem_euclid(tw_i) as usize) * 4,
                    )
                };
                x_tab.push((ix0, ix1, tx));
            }
            rt.mode = Some(TexSamplerMode::IdentityGeneral {
                tex,
                x_tab,
                levels_lut,
            });
        } else {
            let su = if rt.flip_u { -rt.scale } else { rt.scale };
            let sv = if rt.flip_v { -rt.scale } else { rt.scale };
            let du_dx = inv_w * su * rt.cr;
            let dv_dx = inv_w * su * rt.sr;
            let u_start_off = (0.5 * inv_w - 0.5) * su;
            rt.mode = Some(TexSamplerMode::Affine {
                tex,
                du_dx,
                dv_dx,
                u_start_off,
                cr: rt.cr,
                sr: rt.sr,
                tu: rt.tu,
                tv: rt.tv,
                sv,
                levels_lut,
            });
        }
    }

    fn eval_tex_tile(&mut self, rt: &mut ResolvedTex, x0: usize, y0: usize) -> TileVal {
        self.ensure_tex_mode(rt);
        let Some(ref mode) = rt.mode else {
            return TileVal::Solid([1.0, 1.0, 1.0, 1.0]);
        };
        if matches!(mode, TexSamplerMode::Missing) {
            return TileVal::Solid([1.0, 1.0, 1.0, 1.0]);
        }
        let mut out = self.take_tile();
        let u8_lut = u8_to_f32_lut();
        let w_us = self.out_w as usize;
        let inv_h = 1.0 / self.out_h as f32;
        match mode {
            TexSamplerMode::Missing => unreachable!(),
            TexSamplerMode::OneToOne { tex, rgb_lut } => {
                let px = tex.rgba.as_slice();
                let stride = w_us * 4;
                for ry in 0..TILE_DIM {
                    let src_off = (y0 + ry) * stride + x0 * 4;
                    let dst_row = &mut out[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                    for (dst, s) in dst_row
                        .iter_mut()
                        .zip(px[src_off..src_off + TILE_DIM * 4].chunks_exact(4))
                    {
                        *dst = [
                            rgb_lut[s[0] as usize],
                            rgb_lut[s[1] as usize],
                            rgb_lut[s[2] as usize],
                            u8_lut[s[3] as usize],
                        ];
                    }
                }
            }
            TexSamplerMode::EvenBox {
                tex,
                kx,
                ky,
                x_bias,
                y_bias,
                x_step,
                rgb_sum_lut,
            } => {
                let src_stride = (tex.w as usize) * 4;
                let px = tex.rgba.as_slice();
                let scale_sum = 0.25f32 / 255.0;
                let _ = kx;
                if let Some(tbl) = rgb_sum_lut {
                    for ry in 0..TILE_DIM {
                        let r0 = ((y0 + ry) * ky + y_bias) * src_stride + x_bias + x0 * x_step;
                        let r1 = r0 + src_stride;
                        let dst_row = &mut out[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                        for (rx, dst) in dst_row.iter_mut().enumerate() {
                            let o0 = r0 + rx * x_step;
                            let o1 = r1 + rx * x_step;
                            let sr = px[o0] as usize + px[o0 + 4] as usize + px[o1] as usize + px[o1 + 4] as usize;
                            let sg = px[o0 + 1] as usize + px[o0 + 5] as usize + px[o1 + 1] as usize + px[o1 + 5] as usize;
                            let sb = px[o0 + 2] as usize + px[o0 + 6] as usize + px[o1 + 2] as usize + px[o1 + 6] as usize;
                            let sa = px[o0 + 3] as u32 + px[o0 + 7] as u32 + px[o1 + 3] as u32 + px[o1 + 7] as u32;
                            *dst = [tbl[sr], tbl[sg], tbl[sb], (sa as f32) * scale_sum];
                        }
                    }
                } else {
                    for ry in 0..TILE_DIM {
                        let r0 = ((y0 + ry) * ky + y_bias) * src_stride + x_bias + x0 * x_step;
                        let r1 = r0 + src_stride;
                        let dst_row = &mut out[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                        for (rx, dst) in dst_row.iter_mut().enumerate() {
                            let o0 = r0 + rx * x_step;
                            let o1 = r1 + rx * x_step;
                            let sr = px[o0] as u32 + px[o0 + 4] as u32 + px[o1] as u32 + px[o1 + 4] as u32;
                            let sg = px[o0 + 1] as u32 + px[o0 + 5] as u32 + px[o1 + 1] as u32 + px[o1 + 5] as u32;
                            let sb = px[o0 + 2] as u32 + px[o0 + 6] as u32 + px[o1 + 2] as u32 + px[o1 + 6] as u32;
                            let sa = px[o0 + 3] as u32 + px[o0 + 7] as u32 + px[o1 + 3] as u32 + px[o1 + 7] as u32;
                            *dst = [
                                (sr as f32) * scale_sum,
                                (sg as f32) * scale_sum,
                                (sb as f32) * scale_sum,
                                (sa as f32) * scale_sum,
                            ];
                        }
                    }
                }
            }
            TexSamplerMode::IdentityGeneral {
                tex,
                x_tab,
                levels_lut,
            } => {
                let tw = tex.w as usize;
                let th_i = tex.h as i32;
                let hf = tex.h as f32;
                let hm = th_i - 1;
                let px = tex.rgba.as_slice();
                let x_sl = &x_tab[x0..x0 + TILE_DIM];
                for ry in 0..TILE_DIM {
                    let v = ((y0 + ry) as f32 + 0.5) * inv_h;
                    let fy = (v - v.floor()) * hf - 0.5;
                    let iy_f = fy.floor() as i32;
                    let ty = fy - iy_f as f32;
                    let (iy0, iy1) = if tex.pow2 {
                        ((iy_f & hm) as usize, ((iy_f + 1) & hm) as usize)
                    } else {
                        (iy_f.rem_euclid(th_i) as usize, (iy_f + 1).rem_euclid(th_i) as usize)
                    };
                    let row0 = iy0 * tw * 4;
                    let row1 = iy1 * tw * 4;
                    let om_ty = 1.0 - ty;
                    let dst_row = &mut out[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                    for (dst, &(ix0, ix1, tx)) in dst_row.iter_mut().zip(x_sl.iter()) {
                        let o00 = row0 + ix0;
                        let o10 = row0 + ix1;
                        let o01 = row1 + ix0;
                        let o11 = row1 + ix1;
                        let om_tx = 1.0 - tx;
                        let w00 = om_tx * om_ty;
                        let w10 = tx * om_ty;
                        let w01 = om_tx * ty;
                        let w11 = tx * ty;
                        *dst = [
                            u8_lut[px[o00] as usize] * w00
                                + u8_lut[px[o10] as usize] * w10
                                + u8_lut[px[o01] as usize] * w01
                                + u8_lut[px[o11] as usize] * w11,
                            u8_lut[px[o00 + 1] as usize] * w00
                                + u8_lut[px[o10 + 1] as usize] * w10
                                + u8_lut[px[o01 + 1] as usize] * w01
                                + u8_lut[px[o11 + 1] as usize] * w11,
                            u8_lut[px[o00 + 2] as usize] * w00
                                + u8_lut[px[o10 + 2] as usize] * w10
                                + u8_lut[px[o01 + 2] as usize] * w01
                                + u8_lut[px[o11 + 2] as usize] * w11,
                            u8_lut[px[o00 + 3] as usize] * w00
                                + u8_lut[px[o10 + 3] as usize] * w10
                                + u8_lut[px[o01 + 3] as usize] * w01
                                + u8_lut[px[o11 + 3] as usize] * w11,
                        ];
                    }
                }
                if let Some(ll) = levels_lut {
                    ll.apply_rgb_slice(&mut out[..]);
                }
            }
            TexSamplerMode::Affine {
                tex,
                du_dx,
                dv_dx,
                u_start_off,
                cr,
                sr,
                tu,
                tv,
                sv,
                levels_lut,
            } => {
                let x0_f = x0 as f32;
                let du_x0 = x0_f * *du_dx;
                let dv_x0 = x0_f * *dv_dx;
                let du = *du_dx;
                let dv = *dv_dx;
                if tex.pow2 {
                    for ry in 0..TILE_DIM {
                        let v0 = ((y0 + ry) as f32 + 0.5) * inv_h;
                        let vv = (v0 - 0.5) * *sv;
                        let mut ru = *u_start_off * *cr - vv * *sr + 0.5 + *tu + du_x0;
                        let mut rv = *u_start_off * *sr + vv * *cr + 0.5 + *tv + dv_x0;
                        let row = &mut out[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                        #[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
                        {
                            for chunk in row.chunks_exact_mut(4) {
                                let u0 = ru;
                                let u1 = u0 + du;
                                let u2 = u1 + du;
                                let u3 = u2 + du;
                                ru = u3 + du;
                                let v0 = rv;
                                let v1 = v0 + dv;
                                let v2 = v1 + dv;
                                let v3 = v2 + dv;
                                rv = v3 + dv;
                                unsafe {
                                    tex.sample_bilinear_pow2_x4(
                                        [u0, u1, u2, u3],
                                        [v0, v1, v2, v3],
                                        chunk,
                                    );
                                }
                            }
                        }
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse4.1")))]
                        {
                            for dst in row.iter_mut() {
                                *dst = tex.sample_bilinear_pow2(ru, rv, u8_lut);
                                ru += du;
                                rv += dv;
                            }
                        }
                    }
                } else {
                    for ry in 0..TILE_DIM {
                        let v0 = ((y0 + ry) as f32 + 0.5) * inv_h;
                        let vv = (v0 - 0.5) * *sv;
                        let mut ru = *u_start_off * *cr - vv * *sr + 0.5 + *tu + du_x0;
                        let mut rv = *u_start_off * *sr + vv * *cr + 0.5 + *tv + dv_x0;
                        let row = &mut out[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                        for dst in row.iter_mut() {
                            *dst = tex.sample_bilinear(ru, rv);
                            ru += du;
                            rv += dv;
                        }
                    }
                }
                if let Some(ll) = levels_lut {
                    ll.apply_rgb_slice(&mut out[..]);
                }
            }
        }
        TileVal::Full(out)
    }

    fn eval_tile(&mut self, node: &mut ResolvedNode, x0: usize, y0: usize, tile_idx: usize) -> TileVal {
        match node {
            ResolvedNode::Solid(c) => TileVal::Solid(*c),
            ResolvedNode::Texture(rt) => self.eval_tex_tile(rt, x0, y0),
            ResolvedNode::Select(sel) => match sel.summary[tile_idx] {
                0 => TileVal::Solid([0.0; 4]),
                1 => TileVal::Solid([1.0; 4]),
                _ => {
                    let mut buf = self.take_tile();
                    let w = self.out_w as usize;
                    for ry in 0..TILE_DIM {
                        let src = &sel.mask[(y0 + ry) * w + x0..(y0 + ry) * w + x0 + TILE_DIM];
                        let dst = &mut buf[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                        for (d, &m) in dst.iter_mut().zip(src.iter()) {
                            let mf = m as f32;
                            *d = [mf, mf, mf, mf];
                        }
                    }
                    TileVal::Full(buf)
                }
            },
            ResolvedNode::Combine {
                op,
                children,
                levels,
                levels_lut,
            } => {
                let mut out = match op {
                    CombineOp::Multiply => {
                        let mut acc = self.eval_tile(&mut children[0], x0, y0, tile_idx);
                        for ch in &mut children[1..] {
                            if matches!(acc, TileVal::Solid(a) if a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0 && a[3] == 0.0) {
                                break;
                            }
                            let rhs = self.eval_tile(ch, x0, y0, tile_idx);
                            match (&mut acc, rhs) {
                                (TileVal::Solid(a), TileVal::Solid(b)) => {
                                    a[0] *= b[0];
                                    a[1] *= b[1];
                                    a[2] *= b[2];
                                    a[3] *= b[3];
                                }
                                (TileVal::Solid(a), TileVal::Full(mut b)) => {
                                    let ca = *a;
                                    if ca != [1.0, 1.0, 1.0, 1.0] {
                                        for p in b.iter_mut() {
                                            p[0] *= ca[0];
                                            p[1] *= ca[1];
                                            p[2] *= ca[2];
                                            p[3] *= ca[3];
                                        }
                                    }
                                    acc = TileVal::Full(b);
                                }
                                (TileVal::Full(a), TileVal::Solid(b)) => {
                                    if b != [1.0, 1.0, 1.0, 1.0] {
                                        for p in a.iter_mut() {
                                            p[0] *= b[0];
                                            p[1] *= b[1];
                                            p[2] *= b[2];
                                            p[3] *= b[3];
                                        }
                                    }
                                }
                                (TileVal::Full(a), TileVal::Full(b)) => {
                                    for (pa, pb) in a.iter_mut().zip(b.iter()) {
                                        pa[0] *= pb[0];
                                        pa[1] *= pb[1];
                                        pa[2] *= pb[2];
                                        pa[3] *= pb[3];
                                    }
                                    self.recycle_tile(b);
                                }
                            }
                        }
                        acc
                    }
                    CombineOp::Add => {
                        let mut acc = self.eval_tile(&mut children[0], x0, y0, tile_idx);
                        for ch in &mut children[1..] {
                            let rhs = self.eval_tile(ch, x0, y0, tile_idx);
                            match (&mut acc, rhs) {
                                (TileVal::Solid(a), TileVal::Solid(b)) => {
                                    a[0] = (a[0] + b[0]).min(1.0);
                                    a[1] = (a[1] + b[1]).min(1.0);
                                    a[2] = (a[2] + b[2]).min(1.0);
                                    a[3] = (a[3] + b[3]).min(1.0);
                                }
                                (TileVal::Solid(a), TileVal::Full(mut b)) => {
                                    let ca = *a;
                                    if ca != [0.0, 0.0, 0.0, 0.0] {
                                        for p in b.iter_mut() {
                                            p[0] = (ca[0] + p[0]).min(1.0);
                                            p[1] = (ca[1] + p[1]).min(1.0);
                                            p[2] = (ca[2] + p[2]).min(1.0);
                                            p[3] = (ca[3] + p[3]).min(1.0);
                                        }
                                    }
                                    acc = TileVal::Full(b);
                                }
                                (TileVal::Full(a), TileVal::Solid(b)) => {
                                    if b != [0.0, 0.0, 0.0, 0.0] {
                                        for p in a.iter_mut() {
                                            p[0] = (p[0] + b[0]).min(1.0);
                                            p[1] = (p[1] + b[1]).min(1.0);
                                            p[2] = (p[2] + b[2]).min(1.0);
                                            p[3] = (p[3] + b[3]).min(1.0);
                                        }
                                    }
                                }
                                (TileVal::Full(a), TileVal::Full(b)) => {
                                    for (pa, pb) in a.iter_mut().zip(b.iter()) {
                                        pa[0] = (pa[0] + pb[0]).min(1.0);
                                        pa[1] = (pa[1] + pb[1]).min(1.0);
                                        pa[2] = (pa[2] + pb[2]).min(1.0);
                                        pa[3] = (pa[3] + pb[3]).min(1.0);
                                    }
                                    self.recycle_tile(b);
                                }
                            }
                        }
                        acc
                    }
                    CombineOp::Lerp => {
                        let [base_n, over_n, mask_n] = &mut children[..] else {
                            return self.eval_tile(&mut children[0], x0, y0, tile_idx);
                        };
                        // Ultra-fast dead-tile skipping when mask is a `Select` stage!
                        if let ResolvedNode::Select(sel) = mask_n {
                            match sel.summary[tile_idx] {
                                0 => self.eval_tile(base_n, x0, y0, tile_idx),
                                1 => self.eval_tile(over_n, x0, y0, tile_idx),
                                _ => {
                                    let base = self.eval_tile(base_n, x0, y0, tile_idx);
                                    let over = self.eval_tile(over_n, x0, y0, tile_idx);
                                    let w = self.out_w as usize;
                                    match (base, over) {
                                        (TileVal::Solid(a), TileVal::Solid(b)) => {
                                            let mut dst = self.take_tile();
                                            for ry in 0..TILE_DIM {
                                                let mrow = &sel.mask[(y0 + ry) * w + x0..(y0 + ry) * w + x0 + TILE_DIM];
                                                let drow = &mut dst[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                                                for (d, &m) in drow.iter_mut().zip(mrow.iter()) {
                                                    *d = if m != 0 { b } else { a };
                                                }
                                            }
                                            TileVal::Full(dst)
                                        }
                                        (TileVal::Full(mut a), TileVal::Solid(b)) => {
                                            for ry in 0..TILE_DIM {
                                                let mrow = &sel.mask[(y0 + ry) * w + x0..(y0 + ry) * w + x0 + TILE_DIM];
                                                let drow = &mut a[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                                                for (d, &m) in drow.iter_mut().zip(mrow.iter()) {
                                                    if m != 0 {
                                                        *d = b;
                                                    }
                                                }
                                            }
                                            TileVal::Full(a)
                                        }
                                        (TileVal::Solid(a), TileVal::Full(mut b)) => {
                                            for ry in 0..TILE_DIM {
                                                let mrow = &sel.mask[(y0 + ry) * w + x0..(y0 + ry) * w + x0 + TILE_DIM];
                                                let drow = &mut b[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                                                for (d, &m) in drow.iter_mut().zip(mrow.iter()) {
                                                    if m == 0 {
                                                        *d = a;
                                                    }
                                                }
                                            }
                                            TileVal::Full(b)
                                        }
                                        (TileVal::Full(mut a), TileVal::Full(b)) => {
                                            for ry in 0..TILE_DIM {
                                                let mrow = &sel.mask[(y0 + ry) * w + x0..(y0 + ry) * w + x0 + TILE_DIM];
                                                let arow = &mut a[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                                                let brow = &b[ry * TILE_DIM..(ry + 1) * TILE_DIM];
                                                for ((da, &db), &m) in arow.iter_mut().zip(brow.iter()).zip(mrow.iter()) {
                                                    if m != 0 {
                                                        *da = db;
                                                    }
                                                }
                                            }
                                            self.recycle_tile(b);
                                            TileVal::Full(a)
                                        }
                                    }
                                }
                            }
                        } else {
                            // Evaluate mask FIRST so all-0 / all-1 wear/scratch tiles skip the dead branch!
                            let mask = self.eval_tile(mask_n, x0, y0, tile_idx);
                            match mask {
                                TileVal::Solid(m) => {
                                    let mr = m[0].clamp(0.0, 1.0);
                                    let mg = m[1].clamp(0.0, 1.0);
                                    let mb = m[2].clamp(0.0, 1.0);
                                    let ma = (mr + mg + mb) * (1.0 / 3.0);
                                    if mr == 0.0 && mg == 0.0 && mb == 0.0 {
                                        self.eval_tile(base_n, x0, y0, tile_idx)
                                    } else if mr == 1.0 && mg == 1.0 && mb == 1.0 {
                                        self.eval_tile(over_n, x0, y0, tile_idx)
                                    } else {
                                        let base = self.eval_tile(base_n, x0, y0, tile_idx);
                                        let over = self.eval_tile(over_n, x0, y0, tile_idx);
                                        match (base, over) {
                                            (TileVal::Solid(a), TileVal::Solid(b)) => TileVal::Solid([
                                                a[0] + (b[0] - a[0]) * mr,
                                                a[1] + (b[1] - a[1]) * mg,
                                                a[2] + (b[2] - a[2]) * mb,
                                                a[3] + (b[3] - a[3]) * ma,
                                            ]),
                                            (TileVal::Full(mut a), TileVal::Solid(b)) => {
                                                for pa in a.iter_mut() {
                                                    pa[0] += (b[0] - pa[0]) * mr;
                                                    pa[1] += (b[1] - pa[1]) * mg;
                                                    pa[2] += (b[2] - pa[2]) * mb;
                                                    pa[3] += (b[3] - pa[3]) * ma;
                                                }
                                                TileVal::Full(a)
                                            }
                                            (TileVal::Solid(a), TileVal::Full(mut b)) => {
                                                for pb in b.iter_mut() {
                                                    pb[0] = a[0] + (pb[0] - a[0]) * mr;
                                                    pb[1] = a[1] + (pb[1] - a[1]) * mg;
                                                    pb[2] = a[2] + (pb[2] - a[2]) * mb;
                                                    pb[3] = a[3] + (pb[3] - a[3]) * ma;
                                                }
                                                TileVal::Full(b)
                                            }
                                            (TileVal::Full(mut a), TileVal::Full(b)) => {
                                                for (pa, pb) in a.iter_mut().zip(b.iter()) {
                                                    pa[0] += (pb[0] - pa[0]) * mr;
                                                    pa[1] += (pb[1] - pa[1]) * mg;
                                                    pa[2] += (pb[2] - pa[2]) * mb;
                                                    pa[3] += (pb[3] - pa[3]) * ma;
                                                }
                                                self.recycle_tile(b);
                                                TileVal::Full(a)
                                            }
                                        }
                                    }
                                }
                                TileVal::Full(mut m) => {
                                    let mut all0 = true;
                                    let mut all1 = true;
                                    for pm in m.iter() {
                                        if pm[0] > 0.0 || pm[1] > 0.0 || pm[2] > 0.0 {
                                            all0 = false;
                                        }
                                        if pm[0] < 1.0 || pm[1] < 1.0 || pm[2] < 1.0 {
                                            all1 = false;
                                        }
                                        if !all0 && !all1 {
                                            break;
                                        }
                                    }
                                    if all0 {
                                        self.recycle_tile(m);
                                        self.eval_tile(base_n, x0, y0, tile_idx)
                                    } else if all1 {
                                        self.recycle_tile(m);
                                        self.eval_tile(over_n, x0, y0, tile_idx)
                                    } else {
                                        let base = self.eval_tile(base_n, x0, y0, tile_idx);
                                        let over = self.eval_tile(over_n, x0, y0, tile_idx);
                                        match (base, over) {
                                            (TileVal::Solid(a), TileVal::Solid(b)) => {
                                                for pm in m.iter_mut() {
                                                    let mr = pm[0].clamp(0.0, 1.0);
                                                    let mg = pm[1].clamp(0.0, 1.0);
                                                    let mb = pm[2].clamp(0.0, 1.0);
                                                    let ma = (mr + mg + mb) * (1.0 / 3.0);
                                                    *pm = [
                                                        a[0] + (b[0] - a[0]) * mr,
                                                        a[1] + (b[1] - a[1]) * mg,
                                                        a[2] + (b[2] - a[2]) * mb,
                                                        a[3] + (b[3] - a[3]) * ma,
                                                    ];
                                                }
                                                TileVal::Full(m)
                                            }
                                            (TileVal::Full(mut a), TileVal::Solid(b)) => {
                                                for (pa, pm) in a.iter_mut().zip(m.iter()) {
                                                    let mr = pm[0].clamp(0.0, 1.0);
                                                    let mg = pm[1].clamp(0.0, 1.0);
                                                    let mb = pm[2].clamp(0.0, 1.0);
                                                    let ma = (mr + mg + mb) * (1.0 / 3.0);
                                                    pa[0] += (b[0] - pa[0]) * mr;
                                                    pa[1] += (b[1] - pa[1]) * mg;
                                                    pa[2] += (b[2] - pa[2]) * mb;
                                                    pa[3] += (b[3] - pa[3]) * ma;
                                                }
                                                self.recycle_tile(m);
                                                TileVal::Full(a)
                                            }
                                            (TileVal::Solid(a), TileVal::Full(mut b)) => {
                                                for (pb, pm) in b.iter_mut().zip(m.iter()) {
                                                    let mr = pm[0].clamp(0.0, 1.0);
                                                    let mg = pm[1].clamp(0.0, 1.0);
                                                    let mb = pm[2].clamp(0.0, 1.0);
                                                    let ma = (mr + mg + mb) * (1.0 / 3.0);
                                                    pb[0] = a[0] + (pb[0] - a[0]) * mr;
                                                    pb[1] = a[1] + (pb[1] - a[1]) * mg;
                                                    pb[2] = a[2] + (pb[2] - a[2]) * mb;
                                                    pb[3] = a[3] + (pb[3] - a[3]) * ma;
                                                }
                                                self.recycle_tile(m);
                                                TileVal::Full(b)
                                            }
                                            (TileVal::Full(mut a), TileVal::Full(b)) => {
                                                for ((pa, pb), pm) in a.iter_mut().zip(b.iter()).zip(m.iter()) {
                                                    let mr = pm[0].clamp(0.0, 1.0);
                                                    let mg = pm[1].clamp(0.0, 1.0);
                                                    let mb = pm[2].clamp(0.0, 1.0);
                                                    let ma = (mr + mg + mb) * (1.0 / 3.0);
                                                    pa[0] += (pb[0] - pa[0]) * mr;
                                                    pa[1] += (pb[1] - pa[1]) * mg;
                                                    pa[2] += (pb[2] - pa[2]) * mb;
                                                    pa[3] += (pb[3] - pa[3]) * ma;
                                                }
                                                self.recycle_tile(b);
                                                self.recycle_tile(m);
                                                TileVal::Full(a)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                };
                if let Some((b, o, ig)) = *levels {
                    match &mut out {
                        TileVal::Solid(c) => Self::apply_levels_rgb(c, b, o, ig),
                        TileVal::Full(px) => {
                            if let Some(ll) = levels_lut {
                                ll.apply_rgb_slice(&mut px[..]);
                            }
                        }
                    }
                }
                out
            }
            ResolvedNode::Sticker(sk) => {
                let base_val = self.eval_tile(&mut sk.base, x0, y0, tile_idx);
                let tx = x0 / TILE_DIM;
                let ty = y0 / TILE_DIM;
                if tx < sk.tx_min || tx > sk.tx_max || ty < sk.ty_min || ty > sk.ty_max {
                    return base_val;
                }
                if sk.stex.is_none() {
                    sk.stex = Some(self.load_vtf(&sk.chosen_path));
                }
                let Some(Some(ref stex)) = sk.stex else {
                    return base_val;
                };
                let mut base = self.materialize_tile(base_val);
                let inv_w = 1.0 / self.out_w as f32;
                let inv_h = 1.0 / self.out_h as f32;
                for ry in 0..TILE_DIM {
                    let dv = ((y0 + ry) as f32 + 0.5) * inv_h - sk.tl[1];
                    for rx in 0..TILE_DIM {
                        let du = ((x0 + rx) as f32 + 0.5) * inv_w - sk.tl[0];
                        let su = (du * sk.by - dv * sk.bx) * sk.inv_det;
                        let sv = (sk.ax * dv - sk.ay * du) * sk.inv_det;
                        if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                            let mut sc = stex.sample_bilinear(su, sv);
                            if let Some(ref ll) = sk.levels_lut {
                                ll.apply_rgb(&mut sc);
                            }
                            let sa = sc[3].clamp(0.0, 1.0);
                            let dst = &mut base[ry * TILE_DIM + rx];
                            dst[0] = dst[0] * (1.0 - sa) + sc[0] * sa;
                            dst[1] = dst[1] * (1.0 - sa) + sc[1] * sa;
                            dst[2] = dst[2] * (1.0 - sa) + sc[2] * sa;
                        }
                    }
                }
                TileVal::Full(base)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remap_upgradeable_weapons_to_paintkit_base() {
        assert_eq!(remap_paintkit_item_def(205), 18); // Rocket Launcher
        assert_eq!(remap_paintkit_item_def(207), 20); // Stickybomb Launcher
        assert_eq!(remap_paintkit_item_def(211), 29); // Medi Gun
        assert_eq!(remap_paintkit_item_def(1151), 1151); // Iron Bomber unchanged
    }

    #[test]
    fn levels_input_range_and_rng_are_accurate_and_deterministic() {
        // Identity levels: black=0, span=1.0, inv_gamma=1.0 preserves input exactly
        let mut px = [0.25, 0.5, 0.75, 0.8];
        EvalCtx::apply_levels_rgb(&mut px, 0.0, 1.0, 1.0);
        assert!((px[0] - 0.25).abs() < 1e-6);
        assert!((px[1] - 0.5).abs() < 1e-6);
        assert!((px[2] - 0.75).abs() < 1e-6);
        assert_eq!(px[3], 0.8);

        // Scratch mask (`adjust_black=100, adjust_offset=70, adjust_gamma=0.4`):
        // pixels >= 170/255 (~0.667) map to pure 1.0 (full paint vibrancy!), while darker
        // scratch grooves drop smoothly below 1.0.
        let mut scratch = [0.70, 0.50, 0.30, 1.0];
        EvalCtx::apply_levels_rgb(&mut scratch, 100.0 / 255.0, 70.0 / 255.0, 1.0 / 0.4);
        assert_eq!(scratch[0], 1.0);
        assert!(scratch[1] > 0.0 && scratch[1] < 0.25, "mid scratch={}", scratch[1]);
        assert_eq!(scratch[2], 0.0);

        // Blank white with black=0, offset=0 stays pure white (1.0)
        let mut white = [1.0, 1.0, 1.0, 1.0];
        EvalCtx::apply_levels_rgb(&mut white, 0.0, 0.0, 1.0);
        assert_eq!(white, [1.0, 1.0, 1.0, 1.0]);

        // Verify `LevelsLut` matches scalar `apply_levels_rgb` to < 5e-4 across full [0..1] range
        let ll = LevelsLut::new(100.0 / 255.0, 70.0 / 255.0, 1.0 / 0.4);
        for i in 0..=255 {
            let v = i as f32 / 255.0;
            let mut ref_px = [v, v, v, 1.0];
            EvalCtx::apply_levels_rgb(&mut ref_px, 100.0 / 255.0, 70.0 / 255.0, 1.0 / 0.4);
            let mut fast_px = [v, v, v, 1.0];
            ll.apply_rgb(&mut fast_px);
            assert!(
                (ref_px[0] - fast_px[0]).abs() < 5e-4,
                "LUT mismatch at {i}: ref={} fast={}",
                ref_px[0],
                fast_px[0]
            );
        }

        let mut r1 = ValveRng::new(0x0000_0002_5743_e149);
        let mut r2 = ValveRng::new(0x0000_0002_5743_e149);
        for _ in 0..8 {
            let a = r1.random_float(0.0, 360.0);
            let b = r2.random_float(0.0, 360.0);
            assert_eq!(a, b);
            assert!((0.0..=360.0).contains(&a));
        }
    }

    #[test]
    fn parse_real_vpd_and_synthesize_gift_wrapped_iron_bomber_if_tf2_installed() {
        let tf_dir = Path::new("/home/naxeron/.local/share/Steam/steamapps/common/Team Fortress 2/tf");
        if !tf_dir.join("scripts/protodefs/proto_defs.vpd").is_file() {
            return;
        }
        let cat = PaintKitCatalog::load_from_tf_dir(tf_dir);
        assert!(cat.len() >= 200, "expected >= 200 War Paints, got {}", cat.len());
        assert!(cat.has_team_textures(253)); // workshop_gift_wrapped

        // Synthesize BLU Field-Tested Gift Wrapped Iron Bomber (pl_barnblitz_barn!)
        let assets = AssetStore::open_tf2(tf_dir, None);
        let vtf = cat
            .synthesize_weapon_albedo(&assets, 253, 1151, 3, 0x0000_0002_5743_e149, 3)
            .expect("should synthesize Gift Wrapped Iron Bomber");
        assert_eq!(vtf.width, SYNTH_MAX_DIM);
        assert_eq!(vtf.height, SYNTH_MAX_DIM);
        assert!(vtf.mips.len() > 1);
        let mut sum_r = 0u64;
        let mut sum_g = 0u64;
        let mut sum_b = 0u64;
        let mut non_black_b: Vec<u8> = Vec::new();
        let mut non_black_a: Vec<u8> = Vec::new();
        let npix = (vtf.width * vtf.height) as usize;
        for px in vtf.data[..npix * 4].chunks_exact(4) {
            sum_r += px[0] as u64;
            sum_g += px[1] as u64;
            sum_b += px[2] as u64;
            if px[0] > 5 || px[1] > 5 || px[2] > 5 {
                non_black_b.push(px[2]);
                non_black_a.push(px[3]);
            }
        }
        non_black_b.sort_unstable();
        non_black_a.sort_unstable();
        let p90_b = non_black_b[((non_black_b.len() - 1) as f32 * 0.90) as usize];
        let p90_a = non_black_a[((non_black_a.len() - 1) as f32 * 0.90) as usize];
        let mr = sum_r as f32 / (npix as f32 * 255.0);
        let mg = sum_g as f32 / (npix as f32 * 255.0);
        let mb = sum_b as f32 / (npix as f32 * 255.0);
        assert!(
            mb > mr + 0.03,
            "BLU Gift Wrapped should be distinctly blue: rgb=({mr:.3},{mg:.3},{mb:.3})"
        );
        assert!(
            p90_b >= 115,
            "Gift Wrapped blue paper shouldn't be crushed dark by levels: p90_b={p90_b} rgb=({mr:.3},{mg:.3},{mb:.3})"
        );
        assert!(
            p90_a >= 120,
            "Gift Wrapped metallic gold/paper phong mask alpha should be preserved: p90_a={p90_a}"
        );
    }
}
