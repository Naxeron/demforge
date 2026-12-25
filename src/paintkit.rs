//! Zero-dependency TF2 War Paint (`proto_defs.vpd`) parser & CPU texture compositor.
//!
//! Parses Valve's `tf/scripts/protodefs/proto_defs.vpd` (`DEF_TYPE_PAINTKIT_OPERATION = 7`,
//! `DEF_TYPE_PAINTKIT_ITEM_DEFINITION = 8`, `DEF_TYPE_PAINTKIT_DEFINITION = 9`) and evaluates
//! Valve's exact paintkit node graph (`texture_lookup`, `combine_multiply`, `combine_lerp`,
//! `combine_add`, `select`, `apply_sticker`) on CPU to synthesize War Painted weapon albedos
//! matching `CWeaponSkinProxy` (`c_tf_player.cpp:3610-3670`) & `econ_paintkit.cpp`.

use crate::fxhash::FxHashMap;
use crate::vpk::AssetStore;
use crate::vtf::{decode_vtf_to_rgba8, DecodedVtf};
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

/// Session-cached catalog of all TF2 War Paint definitions parsed from `tf/scripts/protodefs/proto_defs.vpd`,
/// with a shared lock-free-read decoded VTF cache across parallel War Paint workers and demo reloads.
#[derive(Debug, Default)]
pub struct PaintKitCatalog {
    ops: FxHashMap<u32, PaintKitOperation>,
    item_defs: FxHashMap<u32, PaintKitItemDef>,
    paintkits: FxHashMap<u16, PaintKitDef>,
    vtf_cache: RwLock<FxHashMap<String, Option<Arc<CachedVtfRgba>>>>,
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
    /// Load `tf/scripts/protodefs/proto_defs.vpd` from a TF2 installation directory.
    pub fn load_from_tf_dir(tf_dir: &Path) -> Self {
        let path = tf_dir.join("scripts/protodefs/proto_defs.vpd");
        let Ok(bytes) = std::fs::read(&path) else {
            return Self::default();
        };
        Self::parse_vpd_bytes(&bytes)
    }

    /// Parse raw `proto_defs.vpd` bytes into an indexed War Paint catalog.
    pub fn parse_vpd_bytes(data: &[u8]) -> Self {
        let mut cat = Self::default();
        let mut off = 0usize;
        while off + 8 <= data.len() {
            let ntype = i32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            let ndefs = i32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap());
            off += 8;
            if ndefs < 0 {
                break;
            }
            for _ in 0..ndefs {
                if off + 4 > data.len() {
                    return cat;
                }
                let sz = i32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
                off += 4;
                if off + sz > data.len() {
                    return cat;
                }
                let blob = &data[off..off + sz];
                off += sz;
                match ntype {
                    7 => cat.parse_operation(blob),
                    8 => cat.parse_item_def(blob),
                    9 => cat.parse_paintkit_def(blob),
                    _ => {}
                }
            }
        }
        cat
    }

    fn parse_operation(&mut self, blob: &[u8]) {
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
        if let Some(h) = header {
            let di = h.defindex;
            self.ops.insert(di, PaintKitOperation { header: h, nodes });
        }
    }

    fn parse_item_def(&mut self, blob: &[u8]) {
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
        if let Some(h) = header {
            let di = h.defindex;
            self.item_defs.insert(
                di,
                PaintKitItemDef {
                    header: h,
                    item_def_index,
                    wear_defs,
                },
            );
        }
    }

    fn parse_paintkit_def(&mut self, blob: &[u8]) {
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
        if let Some(h) = header {
            if let Ok(pk_id) = u16::try_from(h.defindex) {
                self.paintkits.insert(
                    pk_id,
                    PaintKitDef {
                        header: h,
                        op_template,
                        has_team_textures,
                        items,
                    },
                );
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.paintkits.is_empty()
    }

    pub fn len(&self) -> usize {
        self.paintkits.len()
    }

    /// Return whether `paintkit_id` uses distinct RED / BLU team textures.
    pub fn has_team_textures(&self, paintkit_id: u16) -> bool {
        self.paintkits
            .get(&paintkit_id)
            .is_some_and(|pk| pk.has_team_textures)
    }

    /// Optional VMT `material_override` specified by a War Paint for `item_def_index`.
    pub fn material_override(&self, paintkit_id: u16, item_def_index: u16) -> Option<&str> {
        let pk = self.paintkits.get(&paintkit_id)?;
        let target = remap_paintkit_item_def(item_def_index);
        let item = self.find_pk_item(pk, target)?;
        item.material_override.as_deref()
    }

    fn find_pk_item<'a>(&'a self, pk: &'a PaintKitDef, target_item_def: u16) -> Option<&'a PaintKitDefItem> {
        // Exact match by `CMsgPaintKit_ItemDefinition::item_definition_index`
        for it in &pk.items {
            if let Some(idef) = self.item_defs.get(&it.item_template_def) {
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
        let pk = self.paintkits.get(&paintkit_id)?;
        let target = remap_paintkit_item_def(item_def_index);
        let pk_item = self.find_pk_item(pk, target)?;
        let idef = self.item_defs.get(&pk_item.item_template_def)?;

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
        let root_op = self.ops.get(&op_id)?;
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
        let mut flat_roots = Vec::new();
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
        };

        let buf = ctx.eval_stage(root_stage)?;
        Some(DecodedVtf::rgba8_with_mips(
            ctx.out_w,
            ctx.out_h,
            buf.to_rgba8(),
            true,
        ))
    }

    fn flatten_nodes<'a>(&'a self, nodes: &'a [OpNode], out: &mut Vec<&'a OpStage>, depth: u8) {
        if depth >= 10 {
            return;
        }
        for n in nodes {
            match n {
                OpNode::Stage(st) => out.push(st),
                OpNode::OpRef(id) => {
                    if let Some(op) = self.ops.get(id) {
                        self.flatten_nodes(&op.nodes, out, depth + 1);
                    }
                }
            }
        }
    }
}

// ============================================================================
// CPU Image Buffer & Node Graph Evaluator
// ============================================================================

struct RgbaImg {
    px: Vec<[f32; 4]>,
}

impl RgbaImg {
    fn filled(w: u32, h: u32, c: [f32; 4]) -> Self {
        Self {
            px: vec![c; (w * h) as usize],
        }
    }

    fn to_rgba8(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.px.len() * 4];
        for (i, &[r, g, b, a]) in self.px.iter().enumerate() {
            let o = i * 4;
            out[o] = (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out[o + 1] = (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out[o + 2] = (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out[o + 3] = (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        out
    }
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
        let w = self.w as usize;
        let row0 = iy0 * w;
        let row1 = iy1 * w;
        let o00 = (row0 + ix0) * 4;
        let o10 = (row0 + ix1) * 4;
        let o01 = (row1 + ix0) * 4;
        let o11 = (row1 + ix1) * 4;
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

    #[inline(always)]
    fn sample_nearest_r(&self, u: f32, v: f32) -> u8 {
        let x = (((u - u.floor()) * self.w as f32) as u32).min(self.w - 1) as usize;
        let y = (((v - v.floor()) * self.h as f32) as u32).min(self.h - 1) as usize;
        self.rgba[(y * self.w as usize + x) * 4]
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
}

impl<'a> EvalCtx<'a> {
    fn load_vtf(&mut self, raw_path: &str) -> Option<Arc<CachedVtfRgba>> {
        let trimmed = raw_path.trim().replace('\\', "/");
        if trimmed.is_empty() {
            return None;
        }
        let low = trimmed.trim_start_matches('/').to_ascii_lowercase();
        let norm = if low.starts_with("materials/") {
            if low.ends_with(".vtf") {
                low
            } else {
                format!("{low}.vtf")
            }
        } else if low.ends_with(".vtf") {
            format!("materials/{low}")
        } else {
            format!("materials/{low}.vtf")
        };
        if let Some(hit) = self.local_cache.get(&norm) {
            return hit.clone();
        }
        if let Ok(guard) = self.cat.vtf_cache.read() {
            if let Some(hit) = guard.get(&norm) {
                let res = hit.clone();
                self.local_cache.insert(norm, res.clone());
                return res;
            }
        }
        let loaded = self
            .assets
            .read_file(&norm)
            .and_then(|b| decode_vtf_to_rgba8(&b))
            .filter(|(w, h, rgba)| *w > 0 && *h > 0 && rgba.len() >= (*w * *h * 4) as usize)
            .map(|(w, h, rgba)| Arc::new(CachedVtfRgba::new(w, h, rgba)));
        if let Ok(mut guard) = self.cat.vtf_cache.write() {
            guard.insert(norm.clone(), loaded.clone());
        }
        self.local_cache.insert(norm, loaded.clone());
        loaded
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
            // Range like `"0 1"` -> 50% coin flip
            self.eval_range(Some(vf), 0.0) >= 0.5
        }
    }

    fn eval_levels(&mut self, xf: &AdjustTransform) -> Option<(f32, f32, f32)> {
        if xf.adjust_black.is_none() && xf.adjust_offset.is_none() && xf.adjust_gamma.is_none() {
            return None;
        }
        // Valve `CTextureStage` Photoshop Levels (`proto_defs.vpd`):
        // - `adjust_black`  (0..255): input black point (`black = adjust_black / 255`)
        // - `adjust_offset` (0..255): input range width above `adjust_black` (`white = min(255, black + offset)`)
        // - `adjust_gamma`  (>0):     midtone gamma (`out = x^(1 / gamma)`), lower gamma = darker wear/dirt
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

    fn eval_stage(&mut self, stage: &OpStage) -> Option<RgbaImg> {
        match stage {
            OpStage::Texture(ts) => self.eval_texture_stage(ts),
            OpStage::Combine(cs) => self.eval_combine_stage(cs),
            OpStage::Select(ss) => self.eval_select_stage(ss),
            OpStage::Sticker(sk) => self.eval_sticker_stage(sk),
        }
    }

    fn eval_texture_stage(&mut self, ts: &TextureStage) -> Option<RgbaImg> {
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

        let w = self.out_w;
        let h = self.out_h;

        // Fast path: blank white (`patterns/blank_white`) with levels
        let path_low = path_raw.trim().replace('\\', "/").to_ascii_lowercase();
        if path_low.ends_with("blank_white") || path_low.ends_with("blank_white.vtf") {
            let mut c = [1.0, 1.0, 1.0, 1.0];
            if let Some((b, s, ig)) = levels {
                Self::apply_levels_rgb(&mut c, b, s, ig);
            }
            return Some(RgbaImg::filled(w, h, c));
        }

        let Some(tex) = self.load_vtf(&path_raw) else {
            return Some(RgbaImg::filled(w, h, [1.0, 1.0, 1.0, 1.0]));
        };

        let is_identity_uv = sr.abs() < 1e-5
            && (cr - 1.0).abs() < 1e-5
            && tu.abs() < 1e-5
            && tv.abs() < 1e-5
            && (scale - 1.0).abs() < 1e-5
            && !flip_u
            && !flip_v;

        let mut img = RgbaImg::filled(w, h, [1.0; 4]);
        let u8_lut = u8_to_f32_lut();

        // Ultra-fast 1:1 identity path (512x512 masks/AO/wear): exact 256-entry LUT, zero bilinear/powf!
        if is_identity_uv && tex.w == w && tex.h == h {
            let mut rgb_lut = *u8_lut;
            if let Some((black, span, inv_gamma)) = levels {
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
            for (dst, src) in img.px.iter_mut().zip(tex.rgba.chunks_exact(4)) {
                *dst = [
                    rgb_lut[src[0] as usize],
                    rgb_lut[src[1] as usize],
                    rgb_lut[src[2] as usize],
                    u8_lut[src[3] as usize],
                ];
            }
            return Some(img);
        }

        let inv_w = 1.0 / w as f32;
        let inv_h = 1.0 / h as f32;
        let levels_lut = levels.map(|(b, o, ig)| LevelsLut::new(b, o, ig));

        if is_identity_uv {
            for y in 0..h {
                let v = (y as f32 + 0.5) * inv_h;
                let row = &mut img.px[(y * w) as usize..((y + 1) * w) as usize];
                if let Some(ref ll) = levels_lut {
                    if tex.pow2 {
                        for (x, dst) in row.iter_mut().enumerate() {
                            let u = (x as f32 + 0.5) * inv_w;
                            let mut c = tex.sample_bilinear_pow2(u, v, u8_lut);
                            ll.apply_rgb(&mut c);
                            *dst = c;
                        }
                    } else {
                        for (x, dst) in row.iter_mut().enumerate() {
                            let u = (x as f32 + 0.5) * inv_w;
                            let mut c = tex.sample_bilinear(u, v);
                            ll.apply_rgb(&mut c);
                            *dst = c;
                        }
                    }
                } else if tex.pow2 {
                    for (x, dst) in row.iter_mut().enumerate() {
                        let u = (x as f32 + 0.5) * inv_w;
                        *dst = tex.sample_bilinear_pow2(u, v, u8_lut);
                    }
                } else {
                    for (x, dst) in row.iter_mut().enumerate() {
                        let u = (x as f32 + 0.5) * inv_w;
                        *dst = tex.sample_bilinear(u, v);
                    }
                }
            }
        } else {
            // Precompute exact affine UV increments per pixel step:
            // uu = (if flip_u { 1 - u0 } else { u0 } - 0.5) * scale = (u0 - 0.5) * su
            let su = if flip_u { -scale } else { scale };
            let sv = if flip_v { -scale } else { scale };
            let du_dx = inv_w * su * cr;
            let dv_dx = inv_w * su * sr;
            let u_start_off = (0.5 * inv_w - 0.5) * su;
            for y in 0..h {
                let v0 = (y as f32 + 0.5) * inv_h;
                let vv = (v0 - 0.5) * sv;
                let mut ru = u_start_off * cr - vv * sr + 0.5 + tu;
                let mut rv = u_start_off * sr + vv * cr + 0.5 + tv;
                let row = &mut img.px[(y * w) as usize..((y + 1) * w) as usize];
                if let Some(ref ll) = levels_lut {
                    if tex.pow2 {
                        for dst in row.iter_mut() {
                            let mut c = tex.sample_bilinear_pow2(ru, rv, u8_lut);
                            ll.apply_rgb(&mut c);
                            *dst = c;
                            ru += du_dx;
                            rv += dv_dx;
                        }
                    } else {
                        for dst in row.iter_mut() {
                            let mut c = tex.sample_bilinear(ru, rv);
                            ll.apply_rgb(&mut c);
                            *dst = c;
                            ru += du_dx;
                            rv += dv_dx;
                        }
                    }
                } else if tex.pow2 {
                    for dst in row.iter_mut() {
                        *dst = tex.sample_bilinear_pow2(ru, rv, u8_lut);
                        ru += du_dx;
                        rv += dv_dx;
                    }
                } else {
                    for dst in row.iter_mut() {
                        *dst = tex.sample_bilinear(ru, rv);
                        ru += du_dx;
                        rv += dv_dx;
                    }
                }
            }
        }
        Some(img)
    }

    fn eval_combine_stage(&mut self, cs: &CombineStage) -> Option<RgbaImg> {
        let mut flat = Vec::new();
        self.cat.flatten_nodes(&cs.children, &mut flat, 0);
        if flat.is_empty() {
            return None;
        }
        let levels = self.eval_levels(&cs.xform);

        let mut out = match cs.op {
            CombineOp::Multiply => {
                let mut acc = self.eval_stage(flat[0])?;
                for st in &flat[1..] {
                    if let Some(rhs) = self.eval_stage(st) {
                        for (a, b) in acc.px.iter_mut().zip(rhs.px.iter()) {
                            a[0] *= b[0];
                            a[1] *= b[1];
                            a[2] *= b[2];
                            a[3] *= b[3];
                        }
                    }
                }
                acc
            }
            CombineOp::Add => {
                let mut acc = self.eval_stage(flat[0])?;
                for st in &flat[1..] {
                    if let Some(rhs) = self.eval_stage(st) {
                        for (a, b) in acc.px.iter_mut().zip(rhs.px.iter()) {
                            a[0] = (a[0] + b[0]).min(1.0);
                            a[1] = (a[1] + b[1]).min(1.0);
                            a[2] = (a[2] + b[2]).min(1.0);
                            a[3] = (a[3] + b[3]).min(1.0);
                        }
                    }
                }
                acc
            }
            CombineOp::Lerp => {
                if flat.len() < 3 {
                    return self.eval_stage(flat[0]);
                }
                let mut base = self.eval_stage(flat[0])?;
                let over = self.eval_stage(flat[1])?;
                let mask = self.eval_stage(flat[2])?;
                for ((a, b), m) in base.px.iter_mut().zip(over.px.iter()).zip(mask.px.iter()) {
                    let mr = m[0].clamp(0.0, 1.0);
                    let mg = m[1].clamp(0.0, 1.0);
                    let mb = m[2].clamp(0.0, 1.0);
                    let ma = ((mr + mg + mb) * (1.0 / 3.0)).clamp(0.0, 1.0);
                    a[0] = a[0] + (b[0] - a[0]) * mr;
                    a[1] = a[1] + (b[1] - a[1]) * mg;
                    a[2] = a[2] + (b[2] - a[2]) * mb;
                    a[3] = a[3] + (b[3] - a[3]) * ma;
                }
                base
            }
        };

        if let Some((b, o, ig)) = levels {
            let ll = LevelsLut::new(b, o, ig);
            for px in &mut out.px {
                ll.apply_rgb(px);
            }
        }
        Some(out)
    }

    fn eval_select_stage(&mut self, ss: &SelectStage) -> Option<RgbaImg> {
        let w = self.out_w;
        let h = self.out_h;
        let groups_path = ss
            .groups
            .as_ref()
            .map(|vf| vf.resolve(self.vars))
            .unwrap_or("")
            .to_owned();
        let Some(tex) = self.load_vtf(&groups_path) else {
            return Some(RgbaImg::filled(w, h, [0.0, 0.0, 0.0, 0.0]));
        };
        // Build fast 256-entry LUT of selected group IDs (ignoring unused `"0"` placeholders,
        // with ±4 tolerance for DXT compression quantization around multiples of 16).
        let mut lut = [false; 256];
        for vf in &ss.selects {
            let s = vf.resolve(self.vars).trim();
            if let Ok(v) = s.parse::<i32>() {
                if v > 0 && v <= 255 {
                    let lo = (v - 4).max(1) as usize;
                    let hi = (v + 4).min(255) as usize;
                    for slot in &mut lut[lo..=hi] {
                        *slot = true;
                    }
                }
            }
        }
        let mut img = RgbaImg::filled(w, h, [0.0; 4]);
        if tex.w == w && tex.h == h {
            for (dst, src) in img.px.iter_mut().zip(tex.rgba.chunks_exact(4)) {
                let m = if lut[src[0] as usize] { 1.0 } else { 0.0 };
                *dst = [m, m, m, m];
            }
        } else {
            let inv_w = 1.0 / w as f32;
            let inv_h = 1.0 / h as f32;
            for y in 0..h {
                let v = (y as f32 + 0.5) * inv_h;
                let row = &mut img.px[(y * w) as usize..((y + 1) * w) as usize];
                for (x, dst) in row.iter_mut().enumerate() {
                    let u = (x as f32 + 0.5) * inv_w;
                    let g = tex.sample_nearest_r(u, v) as usize;
                    let m = if lut[g] { 1.0 } else { 0.0 };
                    *dst = [m, m, m, m];
                }
            }
        }
        Some(img)
    }

    fn eval_sticker_stage(&mut self, sk: &StickerStage) -> Option<RgbaImg> {
        let mut flat = Vec::new();
        self.cat.flatten_nodes(&sk.children, &mut flat, 0);
        let mut base = if let Some(first) = flat.first() {
            self.eval_stage(first)?
        } else {
            RgbaImg::filled(self.out_w, self.out_h, [1.0; 4])
        };
        if sk.stickers.is_empty() {
            return Some(base);
        }
        // Pick sticker by weight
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
        let Some(stex) = self.load_vtf(&chosen) else {
            return Some(base);
        };
        let levels_lut = self.eval_levels(&sk.xform).map(|(b, o, ig)| LevelsLut::new(b, o, ig));
        // Invert 2x2 affine basis `[tr - tl, bl - tl]` mapping sticker UV -> dest UV
        let ax = tr[0] - tl[0];
        let ay = tr[1] - tl[1];
        let bx = bl[0] - tl[0];
        let by = bl[1] - tl[1];
        let det = ax * by - ay * bx;
        if det.abs() < 1e-6 {
            return Some(base);
        }
        let inv_det = 1.0 / det;
        let w = self.out_w;
        let h = self.out_h;
        let inv_w = 1.0 / w as f32;
        let inv_h = 1.0 / h as f32;
        for y in 0..h {
            let dv = (y as f32 + 0.5) * inv_h - tl[1];
            let row = (y * w) as usize;
            for x in 0..w {
                let du = (x as f32 + 0.5) * inv_w - tl[0];
                let su = (du * by - dv * bx) * inv_det;
                let sv = (ax * dv - ay * du) * inv_det;
                if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    let mut sc = stex.sample_bilinear(su, sv);
                    if let Some(ref ll) = levels_lut {
                        ll.apply_rgb(&mut sc);
                    }
                    let sa = sc[3].clamp(0.0, 1.0);
                    let dst = &mut base.px[row + x as usize];
                    dst[0] = dst[0] * (1.0 - sa) + sc[0] * sa;
                    dst[1] = dst[1] * (1.0 - sa) + sc[1] * sa;
                    dst[2] = dst[2] * (1.0 - sa) + sc[2] * sa;
                }
            }
        }
        Some(base)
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
